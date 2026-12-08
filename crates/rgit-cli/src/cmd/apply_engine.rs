//! Core in-memory patch application engine for `git apply`.
//!
//! Owns path resolution (`-p<n>`, worktree subdir `prefix`, `--directory`,
//! traditional vs `diff --git` path semantics, path-traversal & symlink-ancestor
//! guards), strict boundary context matching, binary literal/delta/full-index
//! application, `--3way` fallback hooks, `--reject` `.rej` generation, and
//! atomic all-or-nothing worktree commit.

use crate::cli_util::{has_symlink_leading_path, CliError};
use crate::cmd::apply_parse::{is_null_hex, BinaryFragment, ParsedHunk, ParsedPatch, PatchLine};
use crate::cmd::apply_ws::{
    is_blank_line, ws_fix_line, ApplyWsContext, WhitespaceAction, WsReport, WsRule,
};
use rgit_index_worktree::Index;
use rgit_object::{hash_object, ObjectId, ObjectKind};
use rgit_odb_pack::{apply_delta, Odb};
use rgit_revwalk_diff::{IndexUpdate, LineKind};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Callback invoked by `apply_resolved_patches` for 3-way fallback merges:
/// `(rel_path, mode, base, ours, theirs) -> (merged_bytes, had_conflicts)`.
///
/// `base` is `Some(bytes)` for modify/modify 3-way merges (producing stages 1/2/3 on conflict)
/// and `None` for add/add 3-way merges (producing stages 2/3 only on conflict).
pub(crate) type ApplyThreeWayFn<'a> =
    &'a dyn Fn(&Path, u32, Option<&[u8]>, &[u8], &[u8]) -> Result<(Vec<u8>, bool), CliError>;

/// Record of a 3-way merge conflict collected during `apply_resolved_patches`.
#[derive(Clone, Debug)]
pub(crate) struct ThreeWayConflict {
    pub path: Vec<u8>,
    pub mode: u32,
    pub base_bytes: Option<Vec<u8>>,
    pub ours_bytes: Vec<u8>,
    pub theirs_bytes: Vec<u8>,
}

/// Outcome of `apply_resolved_patches`, including atomic 3-way conflict/clean records.
#[derive(Clone, Debug, Default)]
pub(crate) struct EngineApplyResult {
    pub applied: Vec<PathBuf>,
    pub rejected: Vec<(PathBuf, String)>,
    pub index_updates: Vec<IndexUpdate>,
    pub three_way_conflicts: Vec<ThreeWayConflict>,
    pub three_way_clean: Vec<Vec<u8>>,
}

impl EngineApplyResult {
    pub fn is_clean(&self) -> bool {
        self.rejected.is_empty()
    }
}

/// Options controlling the CLI patch application engine.
#[derive(Clone, Debug)]
pub struct EngineApplyOpts {
    pub check_only: bool,
    pub cached: bool,
    pub index: bool,
    pub fuzz: usize,
    pub ignore_whitespace: bool,
    pub unidiff_zero: bool,
    pub strip: usize,
    pub p_value_known: bool,
    pub repo_prefix: String,
    pub cli_directory: Option<String>,
    pub reverse: bool,
    pub reject: bool,
    pub allow_outside_paths: bool,
    pub verbose: bool,
    pub quiet: bool,
    pub core_symlinks: bool,
    pub core_filemode: bool,
}

/// Resolved, ready-to-apply representation of a single patch with repository-relative paths.
#[derive(Clone, Debug)]
pub struct ResolvedPatch {
    pub patch: ParsedPatch,
    pub old_rel: Option<PathBuf>,
    pub new_rel: Option<PathBuf>,
}

/// Resolves the raw paths of `patch` according to `-p<n>`, `p_value_known`, `repo_prefix`,
/// and `--directory`.
///
/// Returns `Ok(None)` when the patch should be skipped due to being outside `repo_prefix`
/// (matching upstream `git apply` run from a worktree subdirectory).
pub fn resolve_patch_paths(
    patch: &ParsedPatch,
    strip: usize,
    p_value_known: bool,
    repo_prefix: &str,
    cli_directory: Option<&str>,
    has_explicit_includes: bool,
    allow_outside_paths: bool,
    allow_subdir_skip: bool,
) -> Result<Option<(Option<PathBuf>, Option<PathBuf>)>, CliError> {
    let norm_prefix = normalize_prefix_slash(repo_prefix);

    if patch.is_git_diff {
        let old_rel = match patch.old_path.as_deref() {
            Some(raw) => Some(resolve_one_git_path(
                raw,
                strip,
                p_value_known,
                cli_directory,
                allow_outside_paths,
            )?),
            None => None,
        };
        let new_rel = match patch.new_path.as_deref() {
            Some(raw) => Some(resolve_one_git_path(
                raw,
                strip,
                p_value_known,
                cli_directory,
                allow_outside_paths,
            )?),
            None => None,
        };

        // In Git, `diff --git` patches carry repo-root-relative paths. When run inside a
        // worktree subdir (with no `--directory` and no `--include`), patches targeting files
        // outside `repo_prefix` are skipped rather than prefixed again.
        if allow_subdir_skip
            && !norm_prefix.is_empty()
            && cli_directory.is_none()
            && !has_explicit_includes
        {
            let matches_prefix = |p: &Option<PathBuf>| -> bool {
                p.as_ref().is_some_and(|pb| {
                    let s = path_to_slash_string(pb);
                    s.starts_with(&norm_prefix)
                })
            };
            if !matches_prefix(&old_rel) && !matches_prefix(&new_rel) {
                return Ok(None);
            }
        }

        Ok(Some((old_rel, new_rel)))
    } else {
        // Traditional (non-`diff --git`) patch:
        // Never performs a rename. If both `---` and `+++` exist (e.g. `--- a/file.orig`,
        // `+++ b/file`), the target filename is `+++` (`new_path`).
        let old_raw = patch.old_path.as_deref();
        let new_raw = patch.new_path.as_deref();

        match (old_raw, new_raw) {
            (None, Some(np)) => {
                let nr = resolve_one_traditional_path(
                    np,
                    strip,
                    p_value_known,
                    &norm_prefix,
                    cli_directory,
                    allow_outside_paths,
                )?;
                Ok(Some((None, Some(nr))))
            }
            (Some(op), None) => {
                let or = resolve_one_traditional_path(
                    op,
                    strip,
                    p_value_known,
                    &norm_prefix,
                    cli_directory,
                    allow_outside_paths,
                )?;
                Ok(Some((Some(or), None)))
            }
            (Some(op), Some(np)) => {
                let nr = resolve_one_traditional_path(
                    np,
                    strip,
                    p_value_known,
                    &norm_prefix,
                    cli_directory,
                    allow_outside_paths,
                )?;
                let chosen = if let Ok(or) = resolve_one_traditional_path(
                    op,
                    strip,
                    p_value_known,
                    &norm_prefix,
                    cli_directory,
                    allow_outside_paths,
                ) {
                    let os = path_to_slash_string(&or);
                    let ns = path_to_slash_string(&nr);
                    // Traditional GNU diff output such as `--- file1` / `+++ file1+`
                    // extends the original name as a prefix: select `old` (`t4119.6-11`),
                    // whereas `--- file.orig` / `+++ file` selects `new`.
                    if ns.starts_with(&os) && ns.len() > os.len() {
                        or
                    } else {
                        nr
                    }
                } else {
                    nr
                };
                Ok(Some((Some(chosen.clone()), Some(chosen))))
            }
            (None, None) => Err(CliError::fail("patch has neither old nor new path")),
        }
    }
}

fn normalize_prefix_slash(prefix: &str) -> String {
    let trimmed = prefix.trim_matches('/');
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("{}/", trimmed)
    }
}

fn resolve_one_git_path(
    raw: &[u8],
    strip: usize,
    p_value_known: bool,
    cli_directory: Option<&str>,
    allow_outside_paths: bool,
) -> Result<PathBuf, CliError> {
    if raw.contains(&0) {
        return Err(CliError::fail("patch path contains NUL byte"));
    }
    let s = std::str::from_utf8(raw)
        .map_err(|_| CliError::fail("patch path is not valid UTF-8"))?;

    let stripped = if strip > 0 {
        // Legacy rewrite diffs (`dissimilarity index`) may emit unprefixed `--- foo`
        // under default `-p1`; only reject when `-p` was explicit, > 1, or path has `/`.
        if p_value_known || strip > 1 || s.contains('/') {
            let parts: Vec<&str> = s.split('/').collect();
            if parts.len() <= strip {
                return Err(CliError::fail(format!(
                    "removing {} leading pathname components leaves nothing",
                    strip
                )));
            }
            parts[strip..].join("/")
        } else {
            s.to_string()
        }
    } else {
        s.to_string()
    };

    finalize_resolved_path(&stripped, None, cli_directory, allow_outside_paths)
}

fn resolve_one_traditional_path(
    raw: &[u8],
    strip: usize,
    p_value_known: bool,
    norm_prefix: &str,
    cli_directory: Option<&str>,
    allow_outside_paths: bool,
) -> Result<PathBuf, CliError> {
    if raw.contains(&0) {
        return Err(CliError::fail("patch path contains NUL byte"));
    }
    let s = std::str::from_utf8(raw)
        .map_err(|_| CliError::fail("patch path is not valid UTF-8"))?;

    if p_value_known {
        let stripped = if strip > 0 {
            let parts: Vec<&str> = s.split('/').collect();
            if parts.len() <= strip {
                return Err(CliError::fail(format!(
                    "removing {} leading pathname components leaves nothing",
                    strip
                )));
            }
            parts[strip..].join("/")
        } else {
            s.to_string()
        };
        let extra_prefix = if norm_prefix.is_empty() {
            None
        } else {
            Some(norm_prefix.trim_end_matches('/'))
        };
        return finalize_resolved_path(&stripped, extra_prefix, cli_directory, allow_outside_paths);
    }

    // Default (`p_value_known == false`, implicit `-p1`):
    // 1. If running in a subdir (`norm_prefix = "sub/dir/"`) and raw path already starts with
    //    `norm_prefix` (e.g. `--- sub/dir/file`), keep it as-is without stripping or double-prefixing.
    if !norm_prefix.is_empty() && s.starts_with(norm_prefix) {
        return finalize_resolved_path(s, None, cli_directory, allow_outside_paths);
    }

    // 2. Otherwise strip 1 component ONLY if the path contains a `/` (so unprefixed traditional
    //    filenames like `empty` or `postimage.txt` stay intact).
    let stripped = if let Some(slash) = s.find('/') {
        &s[slash + 1..]
    } else {
        s
    };

    // 3. If running in a subdir and the stripped path already starts with `norm_prefix`
    //    (e.g. `--- a/sub/dir/file` -> `sub/dir/file`), do not double-prefix.
    let extra_prefix = if !norm_prefix.is_empty() && !stripped.starts_with(norm_prefix) {
        Some(norm_prefix.trim_end_matches('/'))
    } else {
        None
    };

    finalize_resolved_path(stripped, extra_prefix, cli_directory, allow_outside_paths)
}

fn finalize_resolved_path(
    stripped: &str,
    repo_prefix: Option<&str>,
    cli_directory: Option<&str>,
    allow_outside_paths: bool,
) -> Result<PathBuf, CliError> {
    if stripped.is_empty() {
        return Err(CliError::fail("empty target path in patch"));
    }

    if allow_outside_paths {
        let mut rel = PathBuf::new();
        if let Some(p) = repo_prefix {
            if !p.is_empty() {
                rel.push(p);
            }
        }
        if let Some(d) = cli_directory {
            let dt = d.trim_matches('/');
            if !dt.is_empty() {
                rel.push(dt);
            }
        }
        rel.push(stripped);
        return Ok(rel);
    }

    if stripped.starts_with('/') {
        return Err(CliError::fail(format!(
            "refused path outside working tree: '{}'",
            stripped
        )));
    }

    let mut rel = PathBuf::new();
    for dir_opt in [repo_prefix, cli_directory] {
        if let Some(dir) = dir_opt {
            for seg in dir.split('/') {
                if seg.is_empty() || seg == "." {
                    continue;
                }
                check_safe_component(seg)?;
                rel.push(seg);
            }
        }
    }

    for seg in stripped.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(CliError::fail(format!(
                "path traversal rejected in patch path: '{}'",
                stripped
            )));
        }
        check_safe_component(seg)?;
        rel.push(seg);
    }

    if rel.as_os_str().is_empty() {
        return Err(CliError::fail(format!("empty target path for '{}'", stripped)));
    }

    Ok(rel)
}

fn check_safe_component(seg: &str) -> Result<(), CliError> {
    if seg == ".." || seg.eq_ignore_ascii_case(".git") {
        return Err(CliError::fail(format!(
            "refused protected path component '{}'",
            seg
        )));
    }
    Ok(())
}

pub fn path_to_slash_bytes(p: &Path) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, comp) in p.components().enumerate() {
        if i > 0 {
            out.push(b'/');
        }
        if let Component::Normal(c) = comp {
            out.extend_from_slice(c.to_string_lossy().as_bytes());
        }
    }
    out
}

pub fn path_to_slash_string(p: &Path) -> String {
    String::from_utf8_lossy(&path_to_slash_bytes(p)).into_owned()
}

/// Computes effective fuzz for `-C<n>` (minimum required context lines).
pub fn compute_fuzz_for_min_context(patches: &[ResolvedPatch], min_ctx: usize) -> usize {
    let mut max_needed = 0usize;
    for rp in patches {
        for h in &rp.patch.hunks {
            let lead = h
                .lines
                .iter()
                .take_while(|l| l.kind == LineKind::Context)
                .count();
            let trail = h
                .lines
                .iter()
                .rev()
                .take_while(|l| l.kind == LineKind::Context)
                .count();
            let trim_lead = lead.saturating_sub(min_ctx);
            let trim_trail = trail.saturating_sub(min_ctx);
            max_needed = max_needed.max(trim_lead.max(trim_trail));
        }
    }
    max_needed
}

// ---------------------------------------------------------------------------
// Text document & strict boundary hunk matching
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct TextDoc {
    lines: Vec<Vec<u8>>,
    trailing_nl: bool,
}

impl TextDoc {
    fn from_bytes(data: &[u8]) -> Self {
        if data.is_empty() {
            return TextDoc {
                lines: Vec::new(),
                trailing_nl: true,
            };
        }
        let trailing_nl = data.ends_with(b"\n");
        let mut lines = Vec::new();
        let mut start = 0usize;
        for (i, &b) in data.iter().enumerate() {
            if b == b'\n' {
                lines.push(data[start..i].to_vec());
                start = i + 1;
            }
        }
        if start < data.len() {
            lines.push(data[start..].to_vec());
        }
        TextDoc { lines, trailing_nl }
    }

    fn to_bytes(&self) -> Vec<u8> {
        if self.lines.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (i, line) in self.lines.iter().enumerate() {
            out.extend_from_slice(line);
            if i + 1 < self.lines.len() || self.trailing_nl {
                out.push(b'\n');
            }
        }
        out
    }
}

fn lines_equal(file_line: &[u8], patch_line: &[u8], ignore_whitespace: bool) -> bool {
    if !ignore_whitespace {
        return file_line == patch_line;
    }
    normalize_ws(file_line) == normalize_ws(patch_line)
}

fn normalize_ws(line: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(line.len());
    let mut in_ws = false;
    for &b in line {
        if matches!(b, b' ' | b'\t' | b'\r') {
            in_ws = true;
        } else {
            if in_ws {
                out.push(b' ');
                in_ws = false;
            }
            out.push(b);
        }
    }
    out
}

#[derive(Clone, Debug)]
struct EffectiveHunk {
    old_start: usize,
    old_count: usize,
    new_start: usize,
    new_count: usize,
    funcname: Option<String>,
    lines: Vec<PatchLine>,
    no_nl_old: bool,
    no_nl_new: bool,
}

impl EffectiveHunk {
    fn from_parsed(h: &ParsedHunk, reverse: bool) -> Self {
        if !reverse {
            EffectiveHunk {
                old_start: h.old_start,
                old_count: h.old_count,
                new_start: h.new_start,
                new_count: h.new_count,
                funcname: h.funcname.clone(),
                lines: h.lines.clone(),
                no_nl_old: h.no_nl_old,
                no_nl_new: h.no_nl_new,
            }
        } else {
            let flipped = h
                .lines
                .iter()
                .map(|l| PatchLine {
                    kind: match l.kind {
                        LineKind::Context => LineKind::Context,
                        LineKind::Added => LineKind::Removed,
                        LineKind::Removed => LineKind::Added,
                    },
                    content: l.content.clone(),
                })
                .collect();
            EffectiveHunk {
                old_start: h.new_start,
                old_count: h.new_count,
                new_start: h.old_start,
                new_count: h.old_count,
                funcname: h.funcname.clone(),
                lines: flipped,
                no_nl_old: h.no_nl_new,
                no_nl_new: h.no_nl_old,
            }
        }
    }

    fn format_rejected(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(
            format!(
                "@@ -{},{} +{},{} @@",
                self.old_start, self.old_count, self.new_start, self.new_count
            )
            .as_bytes(),
        );
        if let Some(fn_ctx) = &self.funcname {
            out.push(b' ');
            out.extend_from_slice(fn_ctx.as_bytes());
        }
        out.push(b'\n');
        let last_old = self
            .lines
            .iter()
            .rposition(|l| matches!(l.kind, LineKind::Context | LineKind::Removed));
        let last_new = self
            .lines
            .iter()
            .rposition(|l| matches!(l.kind, LineKind::Context | LineKind::Added));

        for (i, line) in self.lines.iter().enumerate() {
            let prefix = match line.kind {
                LineKind::Context => b' ',
                LineKind::Removed => b'-',
                LineKind::Added => b'+',
            };
            out.push(prefix);
            out.extend_from_slice(&line.content);
            out.push(b'\n');
            if self.no_nl_old && last_old == Some(i) && line.kind == LineKind::Removed {
                out.extend_from_slice(b"\\ No newline at end of file\n");
            }
            if self.no_nl_new && last_new == Some(i) && line.kind == LineKind::Added {
                out.extend_from_slice(b"\\ No newline at end of file\n");
            }
            if self.no_nl_old
                && self.no_nl_new
                && last_old == Some(i)
                && last_new == Some(i)
                && line.kind == LineKind::Context
            {
                out.extend_from_slice(b"\\ No newline at end of file\n");
            }
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HunkMatchMode {
    Exact,
    MissingBlankEof,
    WsFix,
}

/// Applies a single hunk to `doc` with strict BOF/EOF boundary rules (`t4104`),
/// offset search, optional `fuzz`, whitespace-fix Phase 2/3 matching (`t4124`, `t4125`),
/// blank-at-EOF checking/stripping, and trailing-newline verification.
#[allow(clippy::too_many_arguments)]
fn apply_single_hunk(
    doc: &mut TextDoc,
    hunk: &EffectiveHunk,
    line_offset: isize,
    is_last_hunk: bool,
    opts: &EngineApplyOpts,
    ws_rule: &WsRule,
    ws_action: WhitespaceAction,
    path_disp: &str,
    ws_report: &mut WsReport,
) -> std::result::Result<isize, String> {
    let leading_ctx = hunk
        .lines
        .iter()
        .take_while(|l| l.kind == LineKind::Context)
        .count();
    let trailing_ctx = hunk
        .lines
        .iter()
        .rev()
        .take_while(|l| l.kind == LineKind::Context)
        .count();

    // Pure insertion hunk (`old_count == 0`, no context or removed lines):
    if hunk.old_count == 0
        && !hunk
            .lines
            .iter()
            .any(|l| matches!(l.kind, LineKind::Context | LineKind::Removed))
    {
        let insert_pos = if hunk.old_start == 0 {
            // `@@ -0,0 +1,N @@`:
            // Without `--unidiff-zero`, ONLY matches an empty file (`t4104.23`).
            if !opts.unidiff_zero && !doc.lines.is_empty() {
                return Err(format!(
                    "hunk at line {} failed to apply (non-empty file)",
                    hunk.old_start
                ));
            }
            0usize
        } else {
            // In unified diff, `@@ -K,0 +N,M @@` means "insert AFTER 1-based line K",
            // i.e. at 0-based index `K + line_offset` (`t4104` insert-a / add-z).
            let raw_pos = (hunk.old_start as isize) + line_offset;
            if raw_pos < 0 || (raw_pos as usize) > doc.lines.len() {
                if !opts.unidiff_zero {
                    return Err(format!("hunk at line {} out of range", hunk.old_start));
                }
                raw_pos.clamp(0, doc.lines.len() as isize) as usize
            } else {
                raw_pos as usize
            }
        };

        let mut added: Vec<Vec<u8>> = hunk
            .lines
            .iter()
            .filter(|l| l.kind == LineKind::Added)
            .map(|l| l.content.clone())
            .collect();

        let at_effective_eof = doc.lines[insert_pos..].iter().all(|l| is_blank_line(l));
        let mut stripped_last = false;
        if at_effective_eof && ws_rule.blank_at_eof && ws_action != WhitespaceAction::Nowarn {
            let mut run_start = added.len();
            while run_start > 0 && is_blank_line(&added[run_start - 1]) {
                run_start -= 1;
            }
            if run_start < added.len() {
                if ws_action == WhitespaceAction::Fix {
                    stripped_last = true;
                    added.truncate(run_start);
                } else {
                    ws_report.record(
                        ws_action,
                        opts.quiet,
                        path_disp,
                        insert_pos + run_start + 1,
                        "new blank line at EOF",
                    );
                }
            }
        }

        let inserted_at_eof = insert_pos == doc.lines.len();
        let was_empty = doc.lines.is_empty();
        let new_len = added.len();
        doc.lines.splice(insert_pos..insert_pos, added);

        if (was_empty || inserted_at_eof) && new_len > 0 {
            doc.trailing_nl = if stripped_last {
                true
            } else {
                !hunk.no_nl_new
            };
        }
        return Ok(line_offset + new_len as isize);
    }

    let max_fuzz = opts.fuzz.min(leading_ctx.max(trailing_ctx));

    for fuzz in 0..=max_fuzz {
        let trim_lead = fuzz.min(leading_ctx);
        let trim_trail = fuzz.min(trailing_ctx);
        let end_idx = hunk.lines.len().saturating_sub(trim_trail);
        if trim_lead > end_idx {
            continue;
        }
        let sub_lines = &hunk.lines[trim_lead..end_idx];
        let expected_old: Vec<&[u8]> = sub_lines
            .iter()
            .filter(|l| matches!(l.kind, LineKind::Context | LineKind::Removed))
            .map(|l| l.content.as_slice())
            .collect();

        let base_zero = if hunk.old_start == 0 {
            0isize
        } else {
            (hunk.old_start as isize - 1) + line_offset + (trim_lead as isize)
        };

        // Strict BOF/EOF boundary anchoring when not `--unidiff-zero` and no fuzz trimmed:
        // - If a hunk begins at line 1 with 0 leading context lines, it must anchor at BOF.
        // - If the last hunk ends with 0 trailing context lines (e.g. 3 leading ctx + `+e` at EOF),
        //   it must anchor at EOF (`t4104.24`).
        let match_beginning =
            !opts.unidiff_zero && fuzz == 0 && hunk.old_start <= 1 && leading_ctx == 0;
        let match_end =
            !opts.unidiff_zero && fuzz == 0 && is_last_hunk && trailing_ctx == 0;

        let check_in_bounds = |pos: usize| -> bool {
            if match_beginning && pos != 0 {
                return false;
            }
            if match_end && pos + expected_old.len() != doc.lines.len() {
                return false;
            }
            if trim_trail == 0 && !expected_old.is_empty() {
                let at_eof = pos + expected_old.len() == doc.lines.len();
                if hunk.no_nl_old && !at_eof {
                    return false;
                }
                if at_eof && doc.trailing_nl != !hunk.no_nl_old {
                    return false;
                }
            }
            true
        };

        // Phase 1: exact (or `--ignore-space-change`) in-bounds match.
        let mut found: Option<(usize, HunkMatchMode)> = find_match_position_with(
            &doc.lines,
            &expected_old,
            base_zero,
            |file_line, pat_line| lines_equal(file_line, pat_line, opts.ignore_whitespace),
            check_in_bounds,
        )
        .map(|pos| (pos, HunkMatchMode::Exact));

        // Phase 2: missing blank lines at EOF under `--whitespace=fix` + `blank-at-eof`
        // (`t4124.63-73`), requiring >= 1 non-blank in-bounds matched line and all
        // beyond-EOF preimage lines blank.
        if found.is_none()
            && ws_action == WhitespaceAction::Fix
            && ws_rule.blank_at_eof
            && is_last_hunk
            && trim_trail == 0
            && !expected_old.is_empty()
        {
            found = find_missing_blank_eof_position(
                doc,
                &expected_old,
                base_zero,
                match_beginning,
                hunk.no_nl_old,
                opts.ignore_whitespace,
                ws_rule,
            )
            .map(|pos| (pos, HunkMatchMode::MissingBlankEof));
        }

        // Phase 3: ws-fixed in-bounds preimage fallback under `--whitespace=fix`
        // (`t4124.77`, `t4125.3-4`).
        if found.is_none() && ws_action == WhitespaceAction::Fix {
            found = find_match_position_with(
                &doc.lines,
                &expected_old,
                base_zero,
                |file_line, pat_line| {
                    lines_equal(file_line, pat_line, opts.ignore_whitespace)
                        || ws_fix_line(file_line, ws_rule) == ws_fix_line(pat_line, ws_rule)
                },
                check_in_bounds,
            )
            .map(|pos| (pos, HunkMatchMode::WsFix));
        }

        if let Some((pos, match_mode)) = found {
            let old_end = (pos + expected_old.len()).min(doc.lines.len());
            let old_replaced = old_end - pos;
            let mut tagged: Vec<(bool, Vec<u8>)> = Vec::new();
            let mut old_cursor = pos;

            for l in sub_lines {
                match l.kind {
                    LineKind::Context => {
                        if old_cursor < doc.lines.len() {
                            if match_mode == HunkMatchMode::Exact
                                || lines_equal(
                                    &doc.lines[old_cursor],
                                    &l.content,
                                    opts.ignore_whitespace,
                                )
                            {
                                tagged.push((false, doc.lines[old_cursor].clone()));
                            } else {
                                tagged.push((false, ws_fix_line(&l.content, ws_rule)));
                            }
                        } else if opts.ignore_whitespace {
                            // Beyond-EOF blank context line under `--ignore-space-change`
                            // preserves original whitespace (`t4124.72-73`).
                            tagged.push((false, l.content.clone()));
                        } else {
                            // Beyond-EOF blank context line without `--ignore-space-change`
                            // emits the ws-fixed line (`t4124.71`).
                            tagged.push((false, ws_fix_line(&l.content, ws_rule)));
                        }
                        old_cursor += 1;
                    }
                    LineKind::Removed => {
                        old_cursor += 1;
                    }
                    LineKind::Added => {
                        tagged.push((true, l.content.clone()));
                    }
                }
            }

            let matched_to_eof = old_end == doc.lines.len();
            let at_effective_eof = doc.lines[old_end..].iter().all(|l| is_blank_line(l));
            let mut stripped_last = false;

            if at_effective_eof && ws_rule.blank_at_eof && ws_action != WhitespaceAction::Nowarn {
                let mut run_start = tagged.len();
                while run_start > 0 && is_blank_line(&tagged[run_start - 1].1) {
                    run_start -= 1;
                }
                let first_added_blank = (run_start..tagged.len()).find(|&idx| tagged[idx].0);
                if let Some(first_idx) = first_added_blank {
                    if ws_action == WhitespaceAction::Fix {
                        stripped_last = tagged.last().is_some_and(|(is_add, _)| *is_add);
                        let mut filtered = Vec::with_capacity(tagged.len());
                        for (idx, item) in tagged.into_iter().enumerate() {
                            if idx < run_start || !item.0 {
                                filtered.push(item);
                            }
                        }
                        tagged = filtered;
                    } else {
                        ws_report.record(
                            ws_action,
                            opts.quiet,
                            path_disp,
                            pos + first_idx + 1,
                            "new blank line at EOF",
                        );
                    }
                }
            }

            let replacement: Vec<Vec<u8>> = tagged.into_iter().map(|(_, line)| line).collect();
            let new_len = replacement.len();
            doc.lines.splice(pos..old_end, replacement);

            if matched_to_eof && trim_trail == 0 {
                if stripped_last {
                    doc.trailing_nl = true;
                } else if hunk.no_nl_new {
                    doc.trailing_nl = false;
                } else if hunk.no_nl_old && !hunk.no_nl_new {
                    doc.trailing_nl = true;
                } else if !doc.lines.is_empty() && hunk.old_start == 0 {
                    doc.trailing_nl = !hunk.no_nl_new;
                }
            }

            let delta = new_len as isize - old_replaced as isize;
            let applied_offset = (pos as isize)
                - (if hunk.old_start == 0 {
                    0
                } else {
                    hunk.old_start as isize - 1
                })
                - (trim_lead as isize);
            return Ok(applied_offset + delta);
        }
    }

    Err(format!("hunk at line {} failed to apply", hunk.old_start))
}

fn find_match_position_with<M, F>(
    file_lines: &[Vec<u8>],
    pattern: &[&[u8]],
    ideal: isize,
    line_eq: M,
    extra_check: F,
) -> Option<usize>
where
    M: Fn(&[u8], &[u8]) -> bool,
    F: Fn(usize) -> bool,
{
    if pattern.is_empty() {
        let clamped = ideal.clamp(0, file_lines.len() as isize) as usize;
        return if extra_check(clamped) {
            Some(clamped)
        } else {
            None
        };
    }
    if pattern.len() > file_lines.len() {
        return None;
    }
    let max_start = file_lines.len() - pattern.len();
    let matches_at = |start: usize| -> bool {
        if !extra_check(start) {
            return false;
        }
        for (i, pat) in pattern.iter().enumerate() {
            if !line_eq(&file_lines[start + i], pat) {
                return false;
            }
        }
        true
    };

    let clamped_ideal = ideal.clamp(0, max_start as isize) as usize;
    if ideal >= 0 && (ideal as usize) <= max_start && matches_at(ideal as usize) {
        return Some(ideal as usize);
    }
    for dist in 1..=file_lines.len() {
        let forward = clamped_ideal.checked_add(dist);
        let backward = clamped_ideal.checked_sub(dist);
        if let Some(f) = forward {
            if f <= max_start && matches_at(f) {
                return Some(f);
            }
        }
        if let Some(b) = backward {
            if b <= max_start && matches_at(b) {
                return Some(b);
            }
        }
        if forward.is_none_or(|f| f > max_start) && backward.is_none() {
            break;
        }
    }
    None
}

/// Phase 2 matcher for `--whitespace=fix` + `blank-at-eof`: matches a preimage whose tail
/// extends past `doc.lines.len()` when every beyond-EOF preimage line is blank and at least
/// one in-bounds matched line is non-blank (`t4124.63-73`).
fn find_missing_blank_eof_position(
    doc: &TextDoc,
    pattern: &[&[u8]],
    ideal: isize,
    match_beginning: bool,
    no_nl_old: bool,
    ignore_whitespace: bool,
    ws_rule: &WsRule,
) -> Option<usize> {
    if doc.lines.is_empty() || pattern.is_empty() {
        return None;
    }
    if !doc.trailing_nl && !no_nl_old {
        return None;
    }

    let max_start = doc.lines.len() - 1;
    let matches_at = |start: usize| -> bool {
        if start + pattern.len() <= doc.lines.len() {
            return false;
        }
        if match_beginning && start != 0 {
            return false;
        }
        let mut has_non_blank = false;
        for (i, pat) in pattern.iter().enumerate() {
            let idx = start + i;
            if idx < doc.lines.len() {
                let fl = &doc.lines[idx];
                if !(lines_equal(fl, pat, ignore_whitespace)
                    || ws_fix_line(fl, ws_rule) == ws_fix_line(pat, ws_rule))
                {
                    return false;
                }
                if !is_blank_line(fl) {
                    has_non_blank = true;
                }
            } else if !is_blank_line(pat) {
                return false;
            }
        }
        has_non_blank
    };

    let clamped_ideal = ideal.clamp(0, max_start as isize) as usize;
    if ideal >= 0 && (ideal as usize) <= max_start && matches_at(ideal as usize) {
        return Some(ideal as usize);
    }
    for dist in 1..=doc.lines.len() {
        let forward = clamped_ideal.checked_add(dist);
        let backward = clamped_ideal.checked_sub(dist);
        if let Some(f) = forward {
            if f <= max_start && matches_at(f) {
                return Some(f);
            }
        }
        if let Some(b) = backward {
            if b <= max_start && matches_at(b) {
                return Some(b);
            }
        }
        if forward.is_none_or(|f| f > max_start) && backward.is_none() {
            break;
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Virtual filesystem overlay & atomic application
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct VirtualFile {
    bytes: Vec<u8>,
    mode: u32,
    mode_changed: bool,
    is_binary: bool,
}

#[derive(Clone, Debug)]
struct PlannedReject {
    rej_path: PathBuf,
    display_path: String,
    hunks: Vec<EffectiveHunk>,
}

/// Returns `true` if any proper ancestor of `rel` has been deleted in `virtual_fs`
/// (shadowing whatever file or symlink still sits at that ancestor path on disk until commit).
fn has_deleted_virtual_ancestor(
    rel: &Path,
    virtual_fs: &BTreeMap<PathBuf, Option<VirtualFile>>,
) -> bool {
    let mut prefix = PathBuf::new();
    let comps: Vec<_> = rel.components().collect();
    for comp in comps.iter().take(comps.len().saturating_sub(1)) {
        prefix.push(comp);
        if matches!(virtual_fs.get(&prefix), Some(None)) {
            return true;
        }
    }
    false
}

fn check_no_symlink_ancestors(
    work_tree: &Path,
    rel: &Path,
    virtual_fs: &BTreeMap<PathBuf, Option<VirtualFile>>,
    opts: &EngineApplyOpts,
    index: Option<&Index>,
    is_create: bool,
) -> Result<(), CliError> {
    if opts.allow_outside_paths && !opts.index && !opts.cached {
        return Ok(());
    }
    let comps: Vec<_> = rel.components().collect();
    if comps.len() <= 1 {
        return Ok(());
    }

    let beyond_err = || {
        CliError::fail(format!(
            "affected file '{}' is beyond a symbolic link",
            path_to_slash_string(rel)
        ))
    };

    let mut prefix = PathBuf::new();
    let mut shadowed_by_vfs = false;
    for comp in comps.iter().take(comps.len() - 1) {
        prefix.push(comp);
        if let Some(entry) = virtual_fs.get(&prefix) {
            let was_shadowed = shadowed_by_vfs;
            shadowed_by_vfs = true;
            if let Some(vf) = entry {
                if vf.mode == 0o120000 {
                    if is_create {
                        return Err(beyond_err());
                    }
                    let existed_as_symlink = if was_shadowed {
                        false
                    } else if opts.cached {
                        index.is_some_and(|idx| {
                            idx.get(&path_to_slash_bytes(&prefix), 0)
                                .is_some_and(|e| e.mode() == 0o120000)
                        })
                    } else {
                        let mut slash = path_to_slash_bytes(&prefix);
                        slash.push(b'/');
                        has_symlink_leading_path(work_tree, &slash)
                    };
                    if existed_as_symlink {
                        return Err(beyond_err());
                    }
                }
            }
            // Continue checking deeper `virtual_fs` ancestors even when this prefix
            // was deleted or replaced; `shadowed_by_vfs` only suppresses on-disk / index
            // lookups below the shadowed prefix.
            continue;
        }
        if !shadowed_by_vfs && opts.cached {
            if let Some(idx) = index {
                let git_prefix = path_to_slash_bytes(&prefix);
                if let Some(entry) = idx.get(&git_prefix, 0) {
                    if entry.mode() == 0o120000 {
                        return Err(beyond_err());
                    }
                }
            }
        }
    }

    if !opts.cached && !shadowed_by_vfs {
        let git_rel = path_to_slash_bytes(rel);
        if has_symlink_leading_path(work_tree, &git_rel) {
            return Err(beyond_err());
        }
    } else if !opts.cached && shadowed_by_vfs {
        let mut p = PathBuf::new();
        for comp in comps.iter().take(comps.len() - 1) {
            p.push(comp);
            if virtual_fs.contains_key(&p) {
                break;
            }
            let mut slash = path_to_slash_bytes(&p);
            slash.push(b'/');
            if has_symlink_leading_path(work_tree, &slash) {
                return Err(beyond_err());
            }
        }
    }

    Ok(())
}

/// Verifies across the completed `virtual_fs` (and any planned `.rej` paths) that no
/// surviving entry lies beneath a surviving symlink (`0o120000`) entry in `virtual_fs`.
/// This catches reverse-order patch streams (e.g., create `a/b/file`, then create symlink `a/b`)
/// before Phase 2 commits entries in `BTreeMap` ascending key order.
fn check_virtual_fs_symlink_ancestors(
    virtual_fs: &BTreeMap<PathBuf, Option<VirtualFile>>,
    planned_rejects: &[PlannedReject],
    opts: &EngineApplyOpts,
) -> Result<(), CliError> {
    if opts.allow_outside_paths && !opts.index && !opts.cached {
        return Ok(());
    }

    let check_path = |rel: &Path| -> Result<(), CliError> {
        let comps: Vec<_> = rel.components().collect();
        if comps.len() <= 1 {
            return Ok(());
        }
        let mut prefix = PathBuf::new();
        for comp in comps.iter().take(comps.len() - 1) {
            prefix.push(comp);
            if let Some(Some(vf)) = virtual_fs.get(&prefix) {
                if vf.mode == 0o120000 {
                    return Err(CliError::fail(format!(
                        "affected file '{}' is beyond a symbolic link",
                        path_to_slash_string(rel)
                    )));
                }
            }
        }
        Ok(())
    };

    for (rel, entry) in virtual_fs {
        if entry.is_some() {
            check_path(rel)?;
        }
    }
    for rej in planned_rejects {
        check_path(&rej.rej_path)?;
    }
    Ok(())
}

/// Returns `true` if any later patch in `remaining` vacates `dst` via rename or delete.
fn later_patch_vacates_path(
    dst: &Path,
    resolved: &[ResolvedPatch],
    remaining_indices: &[usize],
    reverse: bool,
) -> bool {
    for &idx in remaining_indices {
        let rp = &resolved[idx];
        let is_copy = rp.patch.is_copy;
        let (j_old, j_new) = if !reverse {
            (rp.old_rel.as_deref(), rp.new_rel.as_deref())
        } else {
            (rp.new_rel.as_deref(), rp.old_rel.as_deref())
        };
        if j_old != Some(dst) {
            continue;
        }
        let j_is_delete = j_new.is_none() || (is_copy && reverse);
        let j_is_rename =
            rp.patch.is_git_diff && !is_copy && j_old.is_some() && j_new.is_some() && j_old != j_new;
        if j_is_delete || j_is_rename {
            return true;
        }
    }
    false
}

/// Returns `true` when `--cached` is active, `rel` has not been touched yet in `virtual_fs`,
/// and the stage-0 index entry at `rel` is an intent-to-add (`git add -N`) placeholder.
fn is_unshadowed_cached_ita(
    rel: &Path,
    virtual_fs: &BTreeMap<PathBuf, Option<VirtualFile>>,
    opts: &EngineApplyOpts,
    index: Option<&Index>,
) -> bool {
    opts.cached
        && !virtual_fs.contains_key(rel)
        && index
            .and_then(|idx| idx.get(&path_to_slash_bytes(rel), 0))
            .is_some_and(|e| e.flags().intent_to_add())
}

/// Applies all `resolved` patches atomically (or partially with `.rej` under `--reject`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_resolved_patches(
    work_tree: &Path,
    resolved: &[ResolvedPatch],
    opts: &EngineApplyOpts,
    index: Option<&Index>,
    odb: Option<&Odb>,
    three_way: Option<ApplyThreeWayFn<'_>>,
    ws_ctx: &ApplyWsContext,
    ws_report: &mut WsReport,
) -> Result<EngineApplyResult, CliError> {
    let mut result = EngineApplyResult::default();
    let mut virtual_fs: BTreeMap<PathBuf, Option<VirtualFile>> = BTreeMap::new();
    let mut original_files: HashMap<PathBuf, Option<VirtualFile>> = HashMap::new();
    let mut stashed_original: HashMap<PathBuf, VirtualFile> = HashMap::new();
    let mut planned_rejects: Vec<PlannedReject> = Vec::new();
    let mut pending_updates: Vec<IndexUpdate> = Vec::new();
    let mut pending_applied: Vec<PathBuf> = Vec::new();
    let mut pending_conflicts: Vec<ThreeWayConflict> = Vec::new();
    let mut pending_clean_3way: Vec<Vec<u8>> = Vec::new();

    let ordered_indices: Vec<usize> = if opts.reverse {
        (0..resolved.len()).rev().collect()
    } else {
        (0..resolved.len()).collect()
    };

    for (step_pos, &rp_idx) in ordered_indices.iter().enumerate() {
        let rp = &resolved[rp_idx];
        let patch = &rp.patch;
        let is_copy = patch.is_copy;

        let (old_rel, new_rel, eff_old_mode, eff_new_mode, eff_old_id, eff_old_hex, eff_new_hex) =
            if !opts.reverse {
                (
                    rp.old_rel.clone(),
                    rp.new_rel.clone(),
                    patch.old_mode,
                    patch.new_mode,
                    patch.old_id,
                    patch.old_hex.as_deref(),
                    patch.new_hex.as_deref(),
                )
            } else {
                (
                    rp.new_rel.clone(),
                    rp.old_rel.clone(),
                    patch.new_mode,
                    patch.old_mode,
                    patch.new_id,
                    patch.new_hex.as_deref(),
                    patch.old_hex.as_deref(),
                )
            };

        let target_rel = new_rel
            .clone()
            .or_else(|| old_rel.clone())
            .ok_or_else(|| CliError::fail("patch has neither old nor new path"))?;

        if opts.verbose && !opts.quiet {
            eprintln!("Checking patch {}...", path_to_slash_string(&target_rel));
        }

        let read_source = |rel: &Path,
                           vfs: &BTreeMap<PathBuf, Option<VirtualFile>>|
         -> Result<Option<VirtualFile>, CliError> {
            if let Some(entry) = vfs.get(rel) {
                return Ok(entry.clone());
            }
            if has_deleted_virtual_ancestor(rel, vfs) {
                return Ok(None);
            }
            read_from_disk_or_index(
                work_tree,
                rel,
                opts,
                index,
                odb,
                ws_ctx,
                patch.is_binary,
            )
        };

        // Determine create / delete / rename semantics.
        let mut is_create = old_rel.is_none() || (is_copy && !opts.reverse);
        let mut is_delete = new_rel.is_none() || (is_copy && opts.reverse);
        let is_rename =
            patch.is_git_diff && !is_copy && old_rel.is_some() && new_rel.is_some() && old_rel != new_rel;

        if let Some(ref p) = old_rel {
            check_no_symlink_ancestors(work_tree, p, &virtual_fs, opts, index, false)?;
        }
        if let Some(ref p) = new_rel {
            check_no_symlink_ancestors(
                work_tree,
                p,
                &virtual_fs,
                opts,
                index,
                is_create || is_rename,
            )?;
        }

        // Traditional patch implicit creation (`t4126.6`, `t4126.7`, `t4135` `add-*.diff`):
        // A traditional patch whose sole hunk has `old_start == 0 && old_count == 0` can either
        // modify an existing empty file (`t4126.2`, `t4126.5`) OR create a non-existent file
        // (`t4126.6`, `t4126.7`, `t4135`).
        let is_traditional_empty_add = !patch.is_git_diff
            && !is_create
            && !is_delete
            && !opts.reverse
            && patch.hunks.len() == 1
            && patch.hunks[0].old_start == 0
            && patch.hunks[0].old_count == 0;
        if is_traditional_empty_add {
            let exists_wt_or_vfs = read_source(&target_rel, &virtual_fs)?.is_some();
            let exists_idx = if opts.index && !opts.cached {
                index.is_some_and(|idx| idx.get(&path_to_slash_bytes(&target_rel), 0).is_some())
            } else {
                false
            };
            if !exists_wt_or_vfs && !exists_idx {
                is_create = true;
                check_no_symlink_ancestors(work_tree, &target_rel, &virtual_fs, opts, index, true)?;
            }
        }
        // Reverse of a traditional creation (`@@ -0,0 +1,N @@` reversed deletes all lines):
        if !patch.is_git_diff
            && !is_create
            && !is_delete
            && opts.reverse
            && patch.hunks.len() == 1
            && patch.hunks[0].old_start == 0
            && patch.hunks[0].old_count == 0
        {
            is_delete = true;
        }

        // Check if `old_rel` was stashed earlier by a criss-cross / cyclic rename (`t4130`).
        let stashed_src = if is_rename || is_delete {
            old_rel.as_ref().and_then(|src| stashed_original.remove(src))
        } else {
            None
        };
        let src_was_stashed = stashed_src.is_some();

        // For `--index` (without `--cached`), verify index existence & worktree parity.
        if opts.index && !opts.cached {
            if let Some(idx) = index {
                if !is_create {
                    if let Some(src_rel) = old_rel.as_deref() {
                        let git_path = path_to_slash_bytes(src_rel);
                        if src_was_stashed {
                            if let (Some(entry), Some(stashed)) =
                                (idx.get(&git_path, 0), stashed_src.as_ref())
                            {
                                let wt_id = hash_object(ObjectKind::Blob, &stashed.bytes);
                                if entry.flags().intent_to_add() || &wt_id != entry.id() {
                                    let msg = format!(
                                        "{}: does not match index",
                                        path_to_slash_string(src_rel)
                                    );
                                    result.rejected.push((target_rel.clone(), msg));
                                    if !opts.reject {
                                        return Ok(result);
                                    }
                                    continue;
                                }
                            } else {
                                let msg = format!(
                                    "{}: does not exist in index",
                                    path_to_slash_string(src_rel)
                                );
                                result.rejected.push((target_rel.clone(), msg));
                                if !opts.reject {
                                    return Ok(result);
                                }
                                continue;
                            }
                        } else if let Some(vfs_entry) = virtual_fs.get(src_rel) {
                            if vfs_entry.is_none() {
                                let msg = format!(
                                    "{}: does not exist in index",
                                    path_to_slash_string(src_rel)
                                );
                                result.rejected.push((target_rel.clone(), msg));
                                if !opts.reject {
                                    return Ok(result);
                                }
                                continue;
                            }
                        } else if let Some(entry) = idx.get(&git_path, 0) {
                            // An intent-to-add (`-N`) entry never matches the worktree under `--index`
                            // (`t4140.5`).
                            if entry.flags().intent_to_add() {
                                let msg = format!(
                                    "{}: does not match index",
                                    path_to_slash_string(src_rel)
                                );
                                result.rejected.push((target_rel.clone(), msg));
                                if !opts.reject {
                                    return Ok(result);
                                }
                                continue;
                            }
                            if let Some(wt_file) = read_source(src_rel, &virtual_fs)? {
                                let wt_id = hash_object(ObjectKind::Blob, &wt_file.bytes);
                                if &wt_id != entry.id() {
                                    let msg = format!(
                                        "{}: does not match index",
                                        path_to_slash_string(src_rel)
                                    );
                                    result.rejected.push((target_rel.clone(), msg));
                                    if !opts.reject {
                                        return Ok(result);
                                    }
                                    continue;
                                }
                            }
                        } else {
                            let msg = format!(
                                "{}: does not exist in index",
                                path_to_slash_string(src_rel)
                            );
                            result.rejected.push((target_rel.clone(), msg));
                            if !opts.reject {
                                return Ok(result);
                            }
                            continue;
                        }
                    }
                } else if !is_copy {
                    let git_path = path_to_slash_bytes(&target_rel);
                    match virtual_fs.get(&target_rel) {
                        Some(Some(_)) => {
                            let msg = format!(
                                "{}: already exists in index",
                                path_to_slash_string(&target_rel)
                            );
                            result.rejected.push((target_rel.clone(), msg));
                            if !opts.reject {
                                return Ok(result);
                            }
                            continue;
                        }
                        Some(None) => {}
                        None => {
                            if let Some(entry) = idx.get(&git_path, 0) {
                                // Creation patch on an ITA entry under `--index` always fails
                                // (`t4140.3`).
                                if entry.flags().intent_to_add() {
                                    let msg = format!(
                                        "{}: does not match index",
                                        path_to_slash_string(&target_rel)
                                    );
                                    result.rejected.push((target_rel.clone(), msg));
                                    if !opts.reject {
                                        return Ok(result);
                                    }
                                    continue;
                                }
                                if three_way.is_none() {
                                    let msg = format!(
                                        "{}: already exists in index",
                                        path_to_slash_string(&target_rel)
                                    );
                                    result.rejected.push((target_rel.clone(), msg));
                                    if !opts.reject {
                                        return Ok(result);
                                    }
                                    continue;
                                }
                                // With `--3way`, defer to add/add 3-way handling below (which also
                                // checks worktree-vs-index parity for dirty-worktree atomic abort).
                            }
                        }
                    }
                }
            }
        }

        // Creation guard & `--3way` add/add detection (`t4108.7,8`, `t4140.2`).
        let mut add_add_ours: Option<VirtualFile> = None;
        if is_create && !is_copy {
            if !is_unshadowed_cached_ita(&target_rel, &virtual_fs, opts, index) {
                let existing = read_source(&target_rel, &virtual_fs)?;
                let existing_idx_entry = if virtual_fs.contains_key(&target_rel) {
                    None
                } else {
                    index
                        .and_then(|idx| idx.get(&path_to_slash_bytes(&target_rel), 0))
                        .filter(|e| !e.flags().intent_to_add())
                };

                if let (Some(_hook), Some(idx_entry)) = (three_way, existing_idx_entry) {
                    let ours_vf = if opts.cached {
                        match existing {
                            Some(vf) => vf,
                            None => {
                                let msg = format!(
                                    "{}: does not exist in index",
                                    path_to_slash_string(&target_rel)
                                );
                                result.rejected.push((target_rel.clone(), msg));
                                return Ok(result);
                            }
                        }
                    } else {
                        // Verify worktree matches the index entry before add/add 3-way merge
                        // so a dirty working tree aborts atomically (`t4108.8`).
                        match existing {
                            Some(wt_file)
                                if hash_object(ObjectKind::Blob, &wt_file.bytes)
                                    == *idx_entry.id() =>
                            {
                                wt_file
                            }
                            _ => {
                                let msg = format!(
                                    "{}: does not match index",
                                    path_to_slash_string(&target_rel)
                                );
                                result.rejected.push((target_rel.clone(), msg));
                                return Ok(result);
                            }
                        }
                    };
                    add_add_ours = Some(ours_vf);
                } else if existing.is_some() {
                    let msg = format!(
                        "{}: already exists in {}",
                        path_to_slash_string(&target_rel),
                        if opts.cached {
                            "index"
                        } else {
                            "working directory"
                        }
                    );
                    result.rejected.push((target_rel.clone(), msg));
                    if !opts.reject {
                        return Ok(result);
                    }
                    continue;
                }
            }
        }
        if is_copy && !opts.reverse {
            if let Some(dst) = &new_rel {
                if !is_unshadowed_cached_ita(dst, &virtual_fs, opts, index) {
                    let dst_in_index = opts.index
                        && !opts.cached
                        && !virtual_fs.contains_key(dst)
                        && index.is_some_and(|idx| idx.get(&path_to_slash_bytes(dst), 0).is_some());
                    if dst_in_index || read_source(dst, &virtual_fs)?.is_some() {
                        let msg = format!(
                            "{}: already exists in {}",
                            path_to_slash_string(dst),
                            if opts.cached || dst_in_index {
                                "index"
                            } else {
                                "working directory"
                            }
                        );
                        result.rejected.push((dst.clone(), msg));
                        if !opts.reject {
                            return Ok(result);
                        }
                        continue;
                    }
                }
            }
        }

        // Rename destination guard & criss-cross/cyclic rename stashing (`t4130`):
        if is_rename {
            if let Some(dst) = &new_rel {
                match virtual_fs.get(dst) {
                    Some(None) => {
                        // Already vacated by an earlier delete/rename in this patch stream.
                    }
                    Some(Some(_)) => {
                        let msg = format!(
                            "{}: already exists in {}",
                            path_to_slash_string(dst),
                            if opts.cached {
                                "index"
                            } else {
                                "working directory"
                            }
                        );
                        result.rejected.push((dst.clone(), msg));
                        if !opts.reject {
                            return Ok(result);
                        }
                        continue;
                    }
                    None => {
                        if !is_unshadowed_cached_ita(dst, &virtual_fs, opts, index) {
                            let existing_dst = read_source(dst, &virtual_fs)?;
                            let exists_in_idx = opts.index
                                && !opts.cached
                                && index.is_some_and(|idx| {
                                    idx.get(&path_to_slash_bytes(dst), 0).is_some()
                                });
                            if existing_dst.is_some() || exists_in_idx {
                                let vacated_later = later_patch_vacates_path(
                                    dst,
                                    resolved,
                                    &ordered_indices[step_pos + 1..],
                                    opts.reverse,
                                );
                                if !vacated_later {
                                    let msg = format!(
                                        "{}: already exists in {}",
                                        path_to_slash_string(dst),
                                        if opts.cached || exists_in_idx {
                                            "index"
                                        } else {
                                            "working directory"
                                        }
                                    );
                                    result.rejected.push((dst.clone(), msg));
                                    if !opts.reject {
                                        return Ok(result);
                                    }
                                    continue;
                                }
                                if let Some(orig_dst) = existing_dst {
                                    stashed_original.insert(dst.clone(), orig_dst);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Load source file (for copies, prefer pre-patch snapshot if the source was modified
        // earlier in the same patch stream; for criss-cross renames, use `stashed_src`).
        let src_file = if let Some(stashed) = stashed_src {
            Some(stashed)
        } else if let Some(src) = &old_rel {
            if is_copy && !opts.reverse {
                if let Some(orig) = original_files.get(src) {
                    orig.clone()
                } else {
                    read_source(src, &virtual_fs)?
                }
            } else {
                let loaded = read_source(src, &virtual_fs)?;
                if !original_files.contains_key(src) {
                    original_files.insert(src.clone(), loaded.clone());
                }
                loaded
            }
        } else {
            None
        };

        if !is_create && src_file.is_none() {
            let msg = format!(
                "{}: No such file or directory",
                path_to_slash_string(&target_rel)
            );
            result.rejected.push((target_rel.clone(), msg));
            if !opts.reject {
                return Ok(result);
            }
            continue;
        }

        // Symlink vs regular-file type mismatch guard: only enforce when `eff_old_mode`
        // is explicitly specified (`t4115.5-7` pure 100% renames have `eff_old_mode == None`).
        if let (Some(ref sf), Some(expected_old_mode)) = (&src_file, eff_old_mode) {
            let target_is_symlink = sf.mode == 0o120000;
            let patch_expects_symlink = expected_old_mode == 0o120000;
            let allow_no_symlinks_compat =
                !opts.core_symlinks && !opts.cached && patch_expects_symlink && !target_is_symlink;
            if target_is_symlink != patch_expects_symlink && !allow_no_symlinks_compat {
                let msg = format!(
                    "{}: file type mismatch (expected {}, found {})",
                    path_to_slash_string(&target_rel),
                    if patch_expects_symlink {
                        "symbolic link"
                    } else {
                        "regular file"
                    },
                    if target_is_symlink {
                        "symbolic link"
                    } else {
                        "regular file"
                    }
                );
                result.rejected.push((target_rel.clone(), msg));
                if !opts.reject {
                    return Ok(result);
                }
                continue;
            }
        }

        let current_bytes = src_file.as_ref().map(|f| f.bytes.as_slice()).unwrap_or(&[]);
        let current_mode = src_file
            .as_ref()
            .map(|f| f.mode)
            .or(eff_old_mode)
            .unwrap_or(0o100644);

        // Compute new file bytes (binary vs text).
        let mut rejected_hunks: Vec<(usize, EffectiveHunk)> = Vec::new();
        let mut had_3way_conflict = false;
        let new_bytes: Vec<u8> = if patch.is_binary {
            match apply_binary_patch(
                patch,
                current_bytes,
                is_create,
                is_delete,
                eff_old_hex,
                eff_new_hex,
                opts.reverse,
                odb,
                &target_rel,
            ) {
                Ok(bytes) => bytes,
                Err(msg) => {
                    result.rejected.push((target_rel.clone(), msg));
                    if !opts.reject {
                        return Ok(result);
                    }
                    continue;
                }
            }
        } else {
            let text_hunks: Vec<EffectiveHunk> = patch
                .hunks
                .iter()
                .map(|h| EffectiveHunk::from_parsed(h, opts.reverse))
                .collect();

            if text_hunks.is_empty() {
                current_bytes.to_vec()
            } else {
                let target_slash_bytes = path_to_slash_bytes(&target_rel);
                let target_disp = path_to_slash_string(&target_rel);
                let ws_rule = ws_ctx.rule_for_path(&target_slash_bytes);

                let mut doc = TextDoc::from_bytes(current_bytes);
                let mut offset: isize = 0;
                let total_hunks = text_hunks.len();
                for (hi, h) in text_hunks.iter().enumerate() {
                    let is_last = hi + 1 == total_hunks;
                    match apply_single_hunk(
                        &mut doc,
                        h,
                        offset,
                        is_last,
                        opts,
                        &ws_rule,
                        ws_ctx.action,
                        &target_disp,
                        ws_report,
                    ) {
                        Ok(new_off) => {
                            offset = new_off;
                        }
                        Err(_) => {
                            rejected_hunks.push((hi + 1, h.clone()));
                        }
                    }
                }

                if !rejected_hunks.is_empty() {
                    let mut resolved_by_3way = None;
                    if let (Some(hook), Some(store), Some(base_id)) = (three_way, odb, eff_old_id) {
                        if let Some(base_obj) = store.read(&base_id)? {
                            let base_bytes = base_obj.into_data();
                            let mut base_doc = TextDoc::from_bytes(&base_bytes);
                            let mut base_ok = true;
                            let mut base_off = 0isize;
                            let mut dummy_report = WsReport::default();
                            for (hi, h) in text_hunks.iter().enumerate() {
                                let is_last = hi + 1 == total_hunks;
                                match apply_single_hunk(
                                    &mut base_doc,
                                    h,
                                    base_off,
                                    is_last,
                                    opts,
                                    &ws_rule,
                                    if ws_ctx.action == WhitespaceAction::Fix {
                                        WhitespaceAction::Fix
                                    } else {
                                        WhitespaceAction::Nowarn
                                    },
                                    &target_disp,
                                    &mut dummy_report,
                                ) {
                                    Ok(o) => base_off = o,
                                    Err(_) => {
                                        base_ok = false;
                                        break;
                                    }
                                }
                            }
                            if base_ok {
                                let theirs_bytes = base_doc.to_bytes();
                                let merge_mode = if eff_old_mode == eff_new_mode {
                                    current_mode
                                } else {
                                    eff_new_mode.unwrap_or(current_mode)
                                };
                                let (merged, had_conflicts) = hook(
                                    &target_rel,
                                    merge_mode,
                                    Some(&base_bytes),
                                    current_bytes,
                                    &theirs_bytes,
                                )?;
                                let git_path = path_to_slash_bytes(&target_rel);
                                if had_conflicts {
                                    had_3way_conflict = true;
                                    result.rejected.push((
                                        target_rel.clone(),
                                        format!(
                                            "3-way merge conflict in {}",
                                            path_to_slash_string(&target_rel)
                                        ),
                                    ));
                                    pending_conflicts.push(ThreeWayConflict {
                                        path: git_path,
                                        mode: merge_mode,
                                        base_bytes: Some(base_bytes),
                                        ours_bytes: current_bytes.to_vec(),
                                        theirs_bytes,
                                    });
                                } else {
                                    pending_clean_3way.push(git_path);
                                }
                                resolved_by_3way = Some(merged);
                            }
                        }
                    }

                    if let Some(merged) = resolved_by_3way {
                        rejected_hunks.clear();
                        merged
                    } else if opts.reject {
                        if !opts.quiet {
                            for &(hunk_no, _) in &rejected_hunks {
                                eprintln!("Rejected hunk #{}.", hunk_no);
                            }
                        }
                        result.rejected.push((
                            target_rel.clone(),
                            format!(
                                "{} hunk(s) rejected in {}",
                                rejected_hunks.len(),
                                path_to_slash_string(&target_rel)
                            ),
                        ));
                        let rej_path = append_rej_extension(&target_rel);
                        planned_rejects.push(PlannedReject {
                            rej_path,
                            display_path: path_to_slash_string(&target_rel),
                            hunks: rejected_hunks.into_iter().map(|(_, h)| h).collect(),
                        });
                        doc.to_bytes()
                    } else {
                        result.rejected.push((
                            target_rel.clone(),
                            format!(
                                "patch failed: {}:{}",
                                path_to_slash_string(&target_rel),
                                rejected_hunks[0].1.old_start
                            ),
                        ));
                        return Ok(result);
                    }
                } else {
                    doc.to_bytes()
                }
            }
        };

        // Guard: a text deletion patch must leave zero remaining file contents (`t4135.20`).
        if is_delete && !patch.is_binary && !new_bytes.is_empty() {
            result.rejected.push((
                target_rel.clone(),
                format!(
                    "removal patch leaves file contents: {}",
                    path_to_slash_string(&target_rel)
                ),
            ));
            if !opts.reject {
                return Ok(result);
            }
            continue;
        }

        // Complete add/add 3-way merge (`base = None` -> stages 2 & 3 only on conflict, `t4108.7`).
        let (final_bytes, final_mode, mode_changed) =
            if let (Some(ours_vf), Some(hook)) = (add_add_ours, three_way) {
                let theirs_bytes = new_bytes;
                let merge_mode = ours_vf.mode;
                let (merged, had_conflicts) =
                    hook(&target_rel, merge_mode, None, &ours_vf.bytes, &theirs_bytes)?;
                let git_path = path_to_slash_bytes(&target_rel);
                if had_conflicts {
                    had_3way_conflict = true;
                    result.rejected.push((
                        target_rel.clone(),
                        format!(
                            "3-way merge conflict in {}",
                            path_to_slash_string(&target_rel)
                        ),
                    ));
                    pending_conflicts.push(ThreeWayConflict {
                        path: git_path,
                        mode: merge_mode,
                        base_bytes: None,
                        ours_bytes: ours_vf.bytes,
                        theirs_bytes,
                    });
                } else {
                    pending_clean_3way.push(git_path);
                }
                (merged, merge_mode, false)
            } else {
                // Preserve existing file mode on same-mode patches (`eff_old_mode == eff_new_mode`, `t4129.2-4`).
                let mc = old_rel.is_none()
                    || (eff_old_mode.is_some()
                        && eff_new_mode.is_some()
                        && eff_old_mode != eff_new_mode);
                let fm = if old_rel.is_none() {
                    eff_new_mode.unwrap_or(0o100644)
                } else if eff_old_mode == eff_new_mode {
                    current_mode
                } else {
                    eff_new_mode.unwrap_or(current_mode)
                };
                (new_bytes, fm, mc)
            };

        // Update virtual filesystem & planned index updates.
        if is_delete {
            if let Some(old_p) = &old_rel {
                if !src_was_stashed {
                    virtual_fs.insert(old_p.clone(), None);
                    if opts.cached || opts.index {
                        pending_updates.push(IndexUpdate {
                            path: path_to_slash_bytes(old_p),
                            mode: None,
                            id: None,
                            remove: true,
                        });
                    }
                }
                pending_applied.push(old_p.clone());
            }
        } else {
            if is_rename {
                if let Some(old_p) = &old_rel {
                    if !src_was_stashed {
                        virtual_fs.insert(old_p.clone(), None);
                        if opts.cached || opts.index {
                            pending_updates.push(IndexUpdate {
                                path: path_to_slash_bytes(old_p),
                                mode: None,
                                id: None,
                                remove: true,
                            });
                        }
                    }
                }
            }
            let blob_id = if (opts.cached || opts.index) && !had_3way_conflict {
                if let Some(store) = odb {
                    if !opts.check_only {
                        store.write(ObjectKind::Blob, &final_bytes)?
                    } else {
                        hash_object(ObjectKind::Blob, &final_bytes)
                    }
                } else {
                    hash_object(ObjectKind::Blob, &final_bytes)
                }
            } else {
                hash_object(ObjectKind::Blob, &final_bytes)
            };

            virtual_fs.insert(
                target_rel.clone(),
                Some(VirtualFile {
                    bytes: final_bytes,
                    mode: final_mode,
                    mode_changed,
                    is_binary: patch.is_binary,
                }),
            );
            if (opts.cached || opts.index) && !had_3way_conflict {
                pending_updates.push(IndexUpdate {
                    path: path_to_slash_bytes(&target_rel),
                    mode: Some(final_mode),
                    id: Some(blob_id),
                    remove: false,
                });
            }
            pending_applied.push(target_rel);
        }
    }

    // Verify across the complete virtual image that no surviving file or `.rej` path
    // lies beneath a surviving virtual symlink (handles out-of-order symlink creation
    // before BTreeMap ascending Phase 2 commit, and under `--check` / `--cached`).
    check_virtual_fs_symlink_ancestors(&virtual_fs, &planned_rejects, opts)?;

    // Enforce fatal whitespace errors (`--whitespace=error` / `--whitespace=error-all`,
    // including `blank-at-eof` errors discovered during hunk application) BEFORE touching
    // the worktree or index (`t4124.3`, `t4124.61`).
    ws_report.finish_summary(ws_ctx.quiet);
    ws_report.into_error_if_fatal(ws_ctx.action)?;

    // Commit phase (skipped under `--check` and `--cached`).
    if !opts.check_only && !opts.cached {
        // Phase 1: commit deletions deepest-first with empty parent directory pruning
        // so file<->directory and symlink<->directory transitions succeed cleanly (`t4114`, `t4122`).
        for (rel, entry) in virtual_fs.iter().rev() {
            if entry.is_none() {
                let abs = work_tree.join(rel);
                match fs::remove_file(&abs) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(CliError::from(e)),
                }
                prune_empty_parent_dirs(work_tree, &abs);
            }
        }
        // Phase 2: commit creations/modifications in deterministic order.
        for (rel, entry) in &virtual_fs {
            if let Some(vf) = entry {
                let abs = work_tree.join(rel);
                if let Some(parent) = abs.parent() {
                    fs::create_dir_all(parent)?;
                }
                if vf.mode == 0o120000 && opts.core_symlinks {
                    write_symlink(&abs, &vf.bytes)?;
                } else {
                    let write_bytes = if vf.is_binary || vf.mode == 0o120000 {
                        vf.bytes.clone()
                    } else {
                        ws_ctx.convert_git_to_worktree(&path_to_slash_bytes(rel), &vf.bytes)
                    };
                    let must_recreate = match fs::symlink_metadata(&abs) {
                        Ok(m) => {
                            m.file_type().is_symlink()
                                || vf.mode_changed
                                || (opts.core_filemode && mode_from_meta(&m) != vf.mode)
                        }
                        Err(_) => true,
                    };
                    if must_recreate {
                        write_new_file_with_umask(&abs, &write_bytes, vf.mode)?;
                    } else {
                        fs::write(&abs, &write_bytes)?;
                    }
                }
            }
        }

        for rej in &planned_rejects {
            let abs_rej = work_tree.join(&rej.rej_path);
            if let Some(parent) = abs_rej.parent() {
                fs::create_dir_all(parent)?;
            }
            // Unlink any pre-existing `.rej` path (including symlinks) before writing (`t4115.8`).
            let _ = fs::remove_file(&abs_rej);
            let mut content = Vec::new();
            content.extend_from_slice(
                format!(
                    "diff a/{p} b/{p}\t(rejected hunks)\n",
                    p = rej.display_path
                )
                .as_bytes(),
            );
            for h in &rej.hunks {
                content.extend_from_slice(&h.format_rejected());
            }
            fs::write(&abs_rej, content)?;
        }
    }

    result.applied = pending_applied;
    result.index_updates = pending_updates;
    result.three_way_conflicts = pending_conflicts;
    result.three_way_clean = pending_clean_3way;
    Ok(result)
}

fn prune_empty_parent_dirs(work_tree: &Path, file_abs: &Path) {
    let mut cur = file_abs.parent();
    while let Some(dir) = cur {
        if dir == work_tree || !dir.starts_with(work_tree) {
            break;
        }
        match fs::remove_dir(dir) {
            Ok(()) => {
                cur = dir.parent();
            }
            Err(_) => break,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_binary_patch(
    patch: &ParsedPatch,
    current_bytes: &[u8],
    is_create: bool,
    is_delete: bool,
    eff_old_hex: Option<&str>,
    eff_new_hex: Option<&str>,
    reverse: bool,
    odb: Option<&Odb>,
    target_rel: &Path,
) -> std::result::Result<Vec<u8>, String> {
    if let Some(bin_data) = &patch.binary_data {
        // Validate binary preimage OID whenever an `index` line accompanies `GIT binary patch`.
        if !is_create {
            if let Some(old_hex) = eff_old_hex {
                if !old_hex.is_empty() && !is_null_hex(old_hex) {
                    let cur_hex = hash_object(ObjectKind::Blob, current_bytes).to_hex();
                    let old_lower = old_hex.to_ascii_lowercase();
                    if !cur_hex.starts_with(&old_lower) {
                        return Err(format!(
                            "the patch applies to '{}' ({}), which does not match the current contents",
                            path_to_slash_string(target_rel),
                            old_hex
                        ));
                    }
                }
            }
        }

        let chosen = if reverse {
            bin_data.reverse.as_ref()
        } else {
            bin_data.forward.as_ref()
        };
        match chosen {
            Some(BinaryFragment::Literal { expected_len, data }) => {
                if data.len() != *expected_len {
                    return Err(format!(
                        "binary literal size mismatch for {}",
                        path_to_slash_string(target_rel)
                    ));
                }
                return Ok(data.clone());
            }
            Some(BinaryFragment::Delta {
                expected_len,
                delta,
            }) => {
                let out = apply_delta(current_bytes, delta).map_err(|e| {
                    format!(
                        "binary delta failed for {}: {}",
                        path_to_slash_string(target_rel),
                        e
                    )
                })?;
                if out.len() != *expected_len {
                    return Err(format!(
                        "binary delta size mismatch for {}",
                        path_to_slash_string(target_rel)
                    ));
                }
                return Ok(out);
            }
            None => {
                return Err(format!(
                    "binary patch for {} has no {} payload",
                    path_to_slash_string(target_rel),
                    if reverse { "reverse" } else { "forward" }
                ));
            }
        }
    }

    // No `GIT binary patch` payload (`Binary files ... differ`):
    // Apply via full 40-char `index <old>..<new>` lookup in the local ODB (`t4103.15-17`).
    if !patch.has_full_index() {
        return Err(format!(
            "cannot apply binary patch to '{}' without full index line",
            path_to_slash_string(target_rel)
        ));
    }

    let old_hex = eff_old_hex.unwrap_or("");
    let new_hex = eff_new_hex.unwrap_or("");

    if !is_create && !is_null_hex(old_hex) {
        let cur_hex = hash_object(ObjectKind::Blob, current_bytes).to_hex();
        if cur_hex != old_hex {
            return Err(format!(
                "the patch applies to '{}' ({}), which does not match the current contents",
                path_to_slash_string(target_rel),
                old_hex
            ));
        }
    }

    if is_delete || is_null_hex(new_hex) {
        return Ok(Vec::new());
    }

    let new_oid = ObjectId::from_hex(new_hex).map_err(|_| {
        format!(
            "invalid full object id '{}' for '{}'",
            new_hex,
            path_to_slash_string(target_rel)
        )
    })?;
    let Some(store) = odb else {
        return Err(format!(
            "cannot apply binary patch to '{}' without a repository",
            path_to_slash_string(target_rel)
        ));
    };
    let obj = store
        .read(&new_oid)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| {
            format!(
                "cannot apply binary patch to '{}' without full index line (missing blob {})",
                path_to_slash_string(target_rel),
                new_hex
            )
        })?;
    if obj.kind() != ObjectKind::Blob {
        return Err(format!(
            "object {} for '{}' is not a blob",
            new_hex,
            path_to_slash_string(target_rel)
        ));
    }
    Ok(obj.into_data())
}

#[allow(clippy::too_many_arguments)]
fn read_from_disk_or_index(
    work_tree: &Path,
    rel: &Path,
    opts: &EngineApplyOpts,
    index: Option<&Index>,
    odb: Option<&Odb>,
    ws_ctx: &ApplyWsContext,
    is_binary: bool,
) -> Result<Option<VirtualFile>, CliError> {
    if opts.cached {
        let Some(idx) = index else {
            return Err(CliError::fail("--cached requires an index"));
        };
        let git_path = path_to_slash_bytes(rel);
        if let Some(entry) = idx.get(&git_path, 0) {
            if entry.flags().intent_to_add() {
                return Ok(Some(VirtualFile {
                    bytes: Vec::new(),
                    mode: entry.mode(),
                    mode_changed: false,
                    is_binary,
                }));
            }
            let Some(store) = odb else {
                return Err(CliError::fail("--cached requires an ODB"));
            };
            let obj = store.read(entry.id())?.ok_or_else(|| {
                CliError::fail(format!(
                    "index blob {} for '{}' missing from ODB",
                    entry.id(),
                    rel.display()
                ))
            })?;
            return Ok(Some(VirtualFile {
                bytes: obj.into_data(),
                mode: entry.mode(),
                mode_changed: false,
                is_binary,
            }));
        }
        return Ok(None);
    }

    let git_path = path_to_slash_bytes(rel);
    if !opts.allow_outside_paths && has_symlink_leading_path(work_tree, &git_path) {
        return Ok(None);
    }

    let abs = work_tree.join(rel);
    match fs::symlink_metadata(&abs) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                let target = fs::read_link(&abs)?;
                Ok(Some(VirtualFile {
                    bytes: target.to_string_lossy().as_bytes().to_vec(),
                    mode: 0o120000,
                    mode_changed: false,
                    is_binary: true,
                }))
            } else if meta.is_file() {
                let raw_bytes = fs::read(&abs)?;
                let bytes = if is_binary {
                    raw_bytes
                } else {
                    ws_ctx.convert_worktree_to_git(&git_path, &raw_bytes, index, odb)
                };
                let mode = if opts.core_filemode {
                    mode_from_meta(&meta)
                } else {
                    index
                        .and_then(|idx| idx.get(&git_path, 0))
                        .map(|e| e.mode())
                        .unwrap_or(0o100644)
                };
                Ok(Some(VirtualFile {
                    bytes,
                    mode,
                    mode_changed: false,
                    is_binary,
                }))
            } else {
                Ok(None)
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound || e.raw_os_error() == Some(20) => {
            Ok(None)
        }
        Err(e) => Err(CliError::from(e)),
    }
}

fn append_rej_extension(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".rej");
    PathBuf::from(os)
}

/// Derives the canonical Git mode (`0o120000`, `0o100755`, or `0o100644`) from filesystem metadata.
#[cfg(unix)]
pub(crate) fn mode_from_meta(meta: &fs::Metadata) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    if meta.file_type().is_symlink() {
        0o120000
    } else if meta.permissions().mode() & 0o111 != 0 {
        0o100755
    } else {
        0o100644
    }
}

/// Derives the canonical Git mode (`0o100644`) on non-Unix platforms.
#[cfg(not(unix))]
pub(crate) fn mode_from_meta(_meta: &fs::Metadata) -> u32 {
    0o100644
}

#[cfg(unix)]
fn write_new_file_with_umask(path: &Path, bytes: &[u8], mode: u32) -> Result<(), CliError> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let _ = fs::remove_file(path);
    let perm = if mode == 0o100755 { 0o777 } else { 0o666 };
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(perm)
        .open(path)?;
    file.write_all(bytes)?;
    Ok(())
}

#[cfg(not(unix))]
fn write_new_file_with_umask(path: &Path, bytes: &[u8], _mode: u32) -> Result<(), CliError> {
    let _ = fs::remove_file(path);
    fs::write(path, bytes)?;
    Ok(())
}

#[cfg(unix)]
fn write_symlink(path: &Path, target_bytes: &[u8]) -> Result<(), CliError> {
    use std::os::unix::fs::symlink;
    let _ = fs::remove_file(path);
    let target = std::str::from_utf8(target_bytes)
        .map_err(|_| CliError::fail("non-UTF-8 symlink target"))?;
    symlink(target, path)?;
    Ok(())
}

#[cfg(not(unix))]
fn write_symlink(path: &Path, target_bytes: &[u8]) -> Result<(), CliError> {
    fs::write(path, target_bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::apply_parse::{parse_patch_stream, ParsePatchOpts};

    fn make_engine_opts(unidiff_zero: bool) -> EngineApplyOpts {
        EngineApplyOpts {
            check_only: false,
            cached: false,
            index: false,
            fuzz: 0,
            ignore_whitespace: false,
            unidiff_zero,
            strip: 1,
            p_value_known: false,
            repo_prefix: String::new(),
            cli_directory: None,
            reverse: false,
            reject: false,
            allow_outside_paths: false,
            verbose: false,
            quiet: true,
            core_symlinks: true,
            core_filemode: true,
        }
    }

    fn run_apply_test(
        dir: &Path,
        resolved: &[ResolvedPatch],
        opts: &EngineApplyOpts,
        index: Option<&Index>,
        odb: Option<&Odb>,
        three_way: Option<ApplyThreeWayFn<'_>>,
    ) -> Result<EngineApplyResult, CliError> {
        let cfg = rgit_refs_config::Config::new();
        let ws_ctx = ApplyWsContext::new(None, &cfg, None, WhitespaceAction::Warn, true);
        let mut ws_report = WsReport::default();
        apply_resolved_patches(dir, resolved, opts, index, odb, three_way, &ws_ctx, &mut ws_report)
    }

    #[test]
    fn boundary_unidiff_zero_insert_after_line_and_nonempty_reject() {
        // `@@ -1,0 +2 @@` inserts after line 1 (index 1), not before line 1.
        let p = b"diff --git a/v b/v\n--- a/v\n+++ b/v\n@@ -1,0 +2 @@\n+a\n";
        let parsed = parse_patch_stream(p, ParsePatchOpts::default()).unwrap();
        let h = EffectiveHunk::from_parsed(&parsed[0].hunks[0], false);
        let mut doc = TextDoc::from_bytes(b"b\nc\ny\n");
        let rule = WsRule::default();
        let mut rep = WsReport::default();
        apply_single_hunk(
            &mut doc,
            &h,
            0,
            true,
            &make_engine_opts(true),
            &rule,
            WhitespaceAction::Warn,
            "v",
            &mut rep,
        )
        .unwrap();
        assert_eq!(doc.to_bytes(), b"b\na\nc\ny\n");

        // `@@ -0,0 +1 @@` without --unidiff-zero rejects a non-empty file.
        let p2 = b"diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -0,0 +1 @@\n+aaa\n";
        let parsed2 = parse_patch_stream(p2, ParsePatchOpts::default()).unwrap();
        let h2 = EffectiveHunk::from_parsed(&parsed2[0].hunks[0], false);
        let mut doc2 = TextDoc::from_bytes(b"bbb\n");
        assert!(apply_single_hunk(
            &mut doc2,
            &h2,
            0,
            true,
            &make_engine_opts(false),
            &rule,
            WhitespaceAction::Warn,
            "f",
            &mut rep,
        )
        .is_err());
    }

    fn make_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rgit_apply_engine_test_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn resolve_all(parsed: &[ParsedPatch], opts: &EngineApplyOpts) -> Vec<ResolvedPatch> {
        parsed
            .iter()
            .filter_map(|p| {
                resolve_patch_paths(
                    p,
                    opts.strip,
                    opts.p_value_known,
                    &opts.repo_prefix,
                    opts.cli_directory.as_deref(),
                    false,
                    opts.allow_outside_paths,
                    false,
                )
                .unwrap()
                .map(|(old_rel, new_rel)| ResolvedPatch {
                    patch: p.clone(),
                    old_rel,
                    new_rel,
                })
            })
            .collect()
    }

    #[test]
    fn criss_cross_rename_stashing_and_non_vacated_rejection() {
        let dir = make_temp_dir("crisscross");
        fs::write(dir.join("a"), b"alpha\n").unwrap();
        fs::write(dir.join("b"), b"beta\n").unwrap();

        // Cyclic swap: a -> b, b -> a
        let swap_patch = b"diff --git a/a b/b\nrename from a\nrename to b\n\
                           diff --git a/b b/a\nrename from b\nrename to a\n";
        let opts = make_engine_opts(false);
        let parsed = parse_patch_stream(swap_patch, ParsePatchOpts::default()).unwrap();
        let resolved = resolve_all(&parsed, &opts);
        let res = run_apply_test(&dir, &resolved, &opts, None, None, None).unwrap();
        assert!(res.rejected.is_empty(), "unexpected rejections: {:?}", res.rejected);
        assert_eq!(fs::read(dir.join("a")).unwrap(), b"beta\n");
        assert_eq!(fs::read(dir.join("b")).unwrap(), b"alpha\n");

        // Non-vacated destination rename (a -> b when b is never renamed/deleted) must reject.
        let overwrite_patch = b"diff --git a/a b/b\nrename from a\nrename to b\n";
        let parsed2 = parse_patch_stream(overwrite_patch, ParsePatchOpts::default()).unwrap();
        let resolved2 = resolve_all(&parsed2, &opts);
        let res2 = run_apply_test(&dir, &resolved2, &opts, None, None, None).unwrap();
        assert!(!res2.rejected.is_empty());
        assert!(res2.rejected[0].1.contains("already exists"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reverse_patch_ordering_and_dir_pruning() {
        let dir = make_temp_dir("reverse_order");
        fs::create_dir_all(dir.join("foo")).unwrap();
        fs::write(dir.join("foo/bar"), b"inside\n").unwrap();

        // Forward patch: delete file `foo`, create `foo/bar`. Reversed: delete `foo/bar` (pruning `foo/`), create file `foo`.
        let patch = b"diff --git a/foo b/foo\ndeleted file mode 100644\n\
                      --- a/foo\n+++ /dev/null\n@@ -1 +0,0 @@\n-file\n\
                      diff --git a/foo/bar b/foo/bar\nnew file mode 100644\n\
                      --- /dev/null\n+++ b/foo/bar\n@@ -0,0 +1 @@\n+inside\n";
        let mut opts = make_engine_opts(false);
        opts.reverse = true;
        let parsed = parse_patch_stream(patch, ParsePatchOpts::default()).unwrap();
        let resolved = resolve_all(&parsed, &opts);
        let res = run_apply_test(&dir, &resolved, &opts, None, None, None).unwrap();
        assert!(res.rejected.is_empty(), "unexpected rejections: {:?}", res.rejected);
        assert_eq!(fs::read(dir.join("foo")).unwrap(), b"file\n");

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn same_mode_patch_preserves_existing_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = make_temp_dir("same_mode");
        let f = dir.join("script.sh");
        fs::write(&f, b"old\n").unwrap();
        fs::set_permissions(&f, fs::Permissions::from_mode(0o755)).unwrap();

        // Patch specifies 100644 on index line (same mode old==new) without mode change.
        let patch = b"diff --git a/script.sh b/script.sh\nindex 1111111..2222222 100644\n\
                      --- a/script.sh\n+++ b/script.sh\n@@ -1 +1 @@\n-old\n+new\n";
        let opts = make_engine_opts(false);
        let parsed = parse_patch_stream(patch, ParsePatchOpts::default()).unwrap();
        let resolved = resolve_all(&parsed, &opts);
        let res = run_apply_test(&dir, &resolved, &opts, None, None, None).unwrap();
        assert!(res.rejected.is_empty());
        assert_eq!(fs::read(&f).unwrap(), b"new\n");
        let mode = fs::symlink_metadata(&f).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o755, "executable bit should be preserved on same-mode patch");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn binary_preimage_oid_validation_rejects_mismatch_and_accepts_match() {
        use crate::cmd::apply_parse::BinaryPatchData;
        let dir = make_temp_dir("bin_oid");
        let pre = b"actual-content";
        let post = b"updated-binary\x00data";
        fs::write(dir.join("bin.dat"), pre).unwrap();

        let make_bin_resolved = |old_hex: &str| {
            vec![ResolvedPatch {
                patch: ParsedPatch {
                    old_path: Some(b"a/bin.dat".to_vec()),
                    new_path: Some(b"b/bin.dat".to_vec()),
                    old_mode: Some(0o100644),
                    new_mode: Some(0o100644),
                    old_id: None,
                    new_id: Some(hash_object(ObjectKind::Blob, post)),
                    old_hex: Some(old_hex.to_string()),
                    new_hex: Some(hash_object(ObjectKind::Blob, post).to_hex()),
                    is_git_diff: true,
                    is_binary: true,
                    is_new: false,
                    is_delete: false,
                    is_rename: false,
                    is_copy: false,
                    similarity_pct: None,
                    dissimilarity_pct: None,
                    hunks: Vec::new(),
                    binary_data: Some(BinaryPatchData {
                        forward: Some(BinaryFragment::Literal {
                            expected_len: post.len(),
                            data: post.to_vec(),
                        }),
                        reverse: None,
                    }),
                },
                old_rel: Some(PathBuf::from("bin.dat")),
                new_rel: Some(PathBuf::from("bin.dat")),
            }]
        };

        let opts = make_engine_opts(false);
        // Mismatched preimage OID must be rejected.
        let bad = make_bin_resolved("1111111111111111111111111111111111111111");
        let res_bad = run_apply_test(&dir, &bad, &opts, None, None, None).unwrap();
        assert!(!res_bad.rejected.is_empty());
        assert!(
            res_bad.rejected[0]
                .1
                .contains("does not match the current contents"),
            "unexpected message: {}",
            res_bad.rejected[0].1
        );
        assert_eq!(fs::read(dir.join("bin.dat")).unwrap(), pre);

        // Matching preimage OID succeeds and writes postimage.
        let real_old = hash_object(ObjectKind::Blob, pre).to_hex();
        let good = make_bin_resolved(&real_old[..12]);
        let res_good = run_apply_test(&dir, &good, &opts, None, None, None).unwrap();
        assert!(
            res_good.rejected.is_empty(),
            "unexpected rejections: {:?}",
            res_good.rejected
        );
        assert_eq!(fs::read(dir.join("bin.dat")).unwrap(), post);

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_ancestor_guard_blocks_deleted_ancestor_then_symlink_then_child() {
        let dir = make_temp_dir("sym_del_anc");
        let outside = make_temp_dir("sym_del_anc_outside");
        fs::write(dir.join("a"), b"old\n").unwrap();

        let patch = format!(
            "diff --git a/a b/a\ndeleted file mode 100644\n\
             --- a/a\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n\
             diff --git a/a/b b/a/b\nnew file mode 120000\n\
             --- /dev/null\n+++ b/a/b\n@@ -0,0 +1 @@\n+{}\n\\ No newline at end of file\n\
             diff --git a/a/b/pwned b/a/b/pwned\nnew file mode 100644\n\
             --- /dev/null\n+++ b/a/b/pwned\n@@ -0,0 +1 @@\n+evil\n",
            outside.display()
        );
        let opts = make_engine_opts(false);
        let parsed = parse_patch_stream(patch.as_bytes(), ParsePatchOpts::default()).unwrap();
        let resolved = resolve_all(&parsed, &opts);
        let err = run_apply_test(&dir, &resolved, &opts, None, None, None)
            .expect_err("must reject write beyond virtual symlink under deleted ancestor");
        assert!(
            err.to_string().contains("beyond a symbolic link"),
            "unexpected error: {err}"
        );
        assert!(
            !outside.join("pwned").exists(),
            "must not write beyond symlink outside worktree"
        );
        assert_eq!(
            fs::read(dir.join("a")).unwrap(),
            b"old\n",
            "worktree must remain untouched on symlink rejection"
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&outside);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_ancestor_guard_blocks_child_created_before_symlink() {
        let dir = make_temp_dir("sym_rev_order");
        let outside = make_temp_dir("sym_rev_order_outside");

        // Create `a/b/pwned` BEFORE creating symlink `a/b -> outside`.
        // Phase 2 iterates `BTreeMap` in ascending key order (`a/b` before `a/b/pwned`),
        // so the virtual-image invariant check must reject this before committing.
        let patch = format!(
            "diff --git a/a/b/pwned b/a/b/pwned\nnew file mode 100644\n\
             --- /dev/null\n+++ b/a/b/pwned\n@@ -0,0 +1 @@\n+evil\n\
             diff --git a/a/b b/a/b\nnew file mode 120000\n\
             --- /dev/null\n+++ b/a/b\n@@ -0,0 +1 @@\n+{}\n\\ No newline at end of file\n",
            outside.display()
        );
        let parsed = parse_patch_stream(patch.as_bytes(), ParsePatchOpts::default()).unwrap();

        for check_only in [true, false] {
            let mut opts = make_engine_opts(false);
            opts.check_only = check_only;
            let resolved = resolve_all(&parsed, &opts);
            let err = run_apply_test(&dir, &resolved, &opts, None, None, None)
                .expect_err("must reject child created before symlink ancestor");
            assert!(
                err.to_string().contains("beyond a symbolic link"),
                "unexpected error (check_only={check_only}): {err}"
            );
            assert!(
                !outside.join("pwned").exists(),
                "must not write beyond symlink outside worktree"
            );
            assert!(
                !dir.join("a").exists(),
                "worktree must remain untouched on symlink rejection"
            );
        }

        // Control: deleting `d/f` then creating symlink `d -> outside` is a valid dir->symlink
        // transition because `d/f` does not survive in `virtual_fs`.
        fs::create_dir_all(dir.join("d")).unwrap();
        fs::write(dir.join("d/f"), b"orig\n").unwrap();
        let valid_patch = format!(
            "diff --git a/d/f b/d/f\ndeleted file mode 100644\n\
             --- a/d/f\n+++ /dev/null\n@@ -1 +0,0 @@\n-orig\n\
             diff --git a/d b/d\nnew file mode 120000\n\
             --- /dev/null\n+++ b/d\n@@ -0,0 +1 @@\n+{}\n\\ No newline at end of file\n",
            outside.display()
        );
        let opts = make_engine_opts(false);
        let parsed_valid =
            parse_patch_stream(valid_patch.as_bytes(), ParsePatchOpts::default()).unwrap();
        let resolved_valid = resolve_all(&parsed_valid, &opts);
        let res = run_apply_test(&dir, &resolved_valid, &opts, None, None, None).unwrap();
        assert!(res.rejected.is_empty(), "unexpected rejections: {:?}", res.rejected);
        assert!(fs::symlink_metadata(dir.join("d")).unwrap().file_type().is_symlink());

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&outside);
    }

    #[test]
    fn three_way_add_add_and_dirty_worktree_atomic_abort() {
        use rgit_index_worktree::{EntryFlags, IndexEntry, StatData};
        use rgit_merge_rebase::{merge_blobs, BlobMergeOptions};

        let dir = make_temp_dir("three_way_add_add");
        let a_orig = b"1\n2\n3\n4\n5\n";
        let b_orig = b"1\n2\n3\n4\n5\n";
        fs::write(dir.join("a"), a_orig).unwrap();
        fs::write(dir.join("b"), b_orig).unwrap();

        let mut idx = Index::new();
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            hash_object(ObjectKind::Blob, a_orig),
            0,
            b"a".to_vec(),
            EntryFlags::default(),
        ));
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            hash_object(ObjectKind::Blob, b_orig),
            0,
            b"b".to_vec(),
            EntryFlags::default(),
        ));

        // Patch creates `a` with conflicting content and `b` with identical content.
        let patch = b"diff --git a/a b/a\nnew file mode 100644\n\
                      --- /dev/null\n+++ b/a\n@@ -0,0 +1,5 @@\n+1\n+2\n+THREE\n+4\n+5\n\
                      diff --git a/b b/b\nnew file mode 100644\n\
                      --- /dev/null\n+++ b/b\n@@ -0,0 +1,5 @@\n+1\n+2\n+3\n+4\n+5\n";
        let mut opts = make_engine_opts(false);
        opts.index = true;
        let parsed = parse_patch_stream(patch, ParsePatchOpts::default()).unwrap();
        let resolved = resolve_all(&parsed, &opts);

        let hook = |_rel: &Path,
                    _mode: u32,
                    base: Option<&[u8]>,
                    ours: &[u8],
                    theirs: &[u8]|
         -> Result<(Vec<u8>, bool), CliError> {
            assert!(base.is_none(), "add/add must pass base = None");
            let m = merge_blobs(b"", ours, theirs, &BlobMergeOptions::default())
                .map_err(|e| CliError::fail(e.to_string()))?;
            Ok((m.content, m.conflicts > 0))
        };

        // 1. Dirty `b` in worktree: patch 1 (`a`) conflicts in 3-way, patch 2 (`b`) fails
        //    worktree-vs-index parity -> atomic abort leaves `a` untouched and zero committed
        //    conflicts/updates.
        fs::write(dir.join("b"), b"1\n2\n3\n4\n5\ndirty\n").unwrap();
        let abort_res =
            run_apply_test(&dir, &resolved, &opts, Some(&idx), None, Some(&hook)).unwrap();
        assert!(!abort_res.is_clean());
        assert!(abort_res.applied.is_empty());
        assert!(abort_res.index_updates.is_empty());
        assert!(abort_res.three_way_conflicts.is_empty());
        assert!(abort_res.three_way_clean.is_empty());
        assert_eq!(fs::read(dir.join("a")).unwrap(), a_orig);

        // 2. Clean `b` in worktree: `a` records add/add conflict (`base_bytes == None`)
        //    and `b` merges cleanly.
        fs::write(dir.join("b"), b_orig).unwrap();
        let ok_res =
            run_apply_test(&dir, &resolved, &opts, Some(&idx), None, Some(&hook)).unwrap();
        assert_eq!(ok_res.three_way_conflicts.len(), 1);
        assert_eq!(ok_res.three_way_conflicts[0].path, b"a");
        assert!(ok_res.three_way_conflicts[0].base_bytes.is_none());
        assert_eq!(ok_res.three_way_clean, vec![b"b".to_vec()]);
        assert!(String::from_utf8_lossy(&fs::read(dir.join("a")).unwrap()).contains("<<<<<<<"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ita_cached_allows_create_and_delete_while_index_rejects() {
        use rgit_index_worktree::{EntryFlags, IndexEntry, StatData};

        let dir = make_temp_dir("ita_apply");
        fs::write(dir.join("test-file"), b"1\n2\n3\n").unwrap();

        let mut ita_flags = EntryFlags::default();
        ita_flags.set_intent_to_add(true);
        let mut idx = Index::new();
        idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            hash_object(ObjectKind::Blob, b""),
            0,
            b"test-file".to_vec(),
            ita_flags,
        ));

        let create_patch = b"diff --git a/test-file b/test-file\nnew file mode 100644\n\
                             --- /dev/null\n+++ b/test-file\n@@ -0,0 +1,3 @@\n+1\n+2\n+3\n";
        let delete_patch = b"diff --git a/test-file b/test-file\ndeleted file mode 100644\n\
                             index e69de29..0000000\n";

        // `--cached` allows creation patch on ITA path.
        let mut cached_opts = make_engine_opts(false);
        cached_opts.cached = true;
        let create_resolved = resolve_all(
            &parse_patch_stream(create_patch, ParsePatchOpts::default()).unwrap(),
            &cached_opts,
        );
        let res_c =
            run_apply_test(&dir, &create_resolved, &cached_opts, Some(&idx), None, None)
                .unwrap();
        assert!(res_c.is_clean(), "unexpected rejections: {:?}", res_c.rejected);
        assert_eq!(res_c.index_updates.len(), 1);
        assert!(!res_c.index_updates[0].remove);
        assert_eq!(
            res_c.index_updates[0].id,
            Some(hash_object(ObjectKind::Blob, b"1\n2\n3\n"))
        );

        // `--cached` allows empty deletion patch on ITA path without ODB blob lookup.
        let delete_resolved = resolve_all(
            &parse_patch_stream(delete_patch, ParsePatchOpts::default()).unwrap(),
            &cached_opts,
        );
        let res_d =
            run_apply_test(&dir, &delete_resolved, &cached_opts, Some(&idx), None, None)
                .unwrap();
        assert!(res_d.is_clean(), "unexpected rejections: {:?}", res_d.rejected);
        assert_eq!(res_d.index_updates.len(), 1);
        assert!(res_d.index_updates[0].remove);

        // `--index` rejects both creation and deletion on ITA path with `does not match index`.
        let mut index_opts = make_engine_opts(false);
        index_opts.index = true;
        let res_ic =
            run_apply_test(&dir, &create_resolved, &index_opts, Some(&idx), None, None)
                .unwrap();
        assert!(!res_ic.is_clean());
        assert!(res_ic.rejected[0].1.contains("does not match index"));

        let res_id =
            run_apply_test(&dir, &delete_resolved, &index_opts, Some(&idx), None, None)
                .unwrap();
        assert!(!res_id.is_clean());
        assert!(res_id.rejected[0].1.contains("does not match index"));

        let _ = fs::remove_dir_all(&dir);
    }
}
