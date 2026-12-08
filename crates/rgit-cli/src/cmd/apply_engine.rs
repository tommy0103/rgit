//! Core in-memory patch application engine for `git apply`.
//!
//! Owns path resolution (`-p<n>`, worktree subdir `prefix`, `--directory`,
//! traditional vs `diff --git` path semantics, path-traversal & symlink-ancestor
//! guards), strict boundary context matching, binary literal/delta/full-index
//! application, `--3way` fallback hooks, `--reject` `.rej` generation, and
//! atomic all-or-nothing worktree commit.

use crate::cli_util::CliError;
use crate::cmd::apply_parse::{is_null_hex, BinaryFragment, ParsedHunk, ParsedPatch, PatchLine};
use rgit_object::{hash_object, ObjectId, ObjectKind};
use rgit_odb_pack::{apply_delta, Odb};
use rgit_revwalk_diff::{ApplyResult, IndexUpdate, IndexView, LineKind, ThreeWayHook};
use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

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
            (Some(_op), Some(np)) => {
                let nr = resolve_one_traditional_path(
                    np,
                    strip,
                    p_value_known,
                    &norm_prefix,
                    cli_directory,
                    allow_outside_paths,
                )?;
                Ok(Some((Some(nr.clone()), Some(nr))))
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
    ws_rewrote_leading_ctx: bool,
    ws_rewrote_trailing_ctx: bool,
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
                ws_rewrote_leading_ctx: h.ws_rewrote_leading_ctx,
                ws_rewrote_trailing_ctx: h.ws_rewrote_trailing_ctx,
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
                ws_rewrote_leading_ctx: h.ws_rewrote_leading_ctx,
                ws_rewrote_trailing_ctx: h.ws_rewrote_trailing_ctx,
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

/// Applies a single hunk to `doc` with strict BOF/EOF boundary rules (`t4104`),
/// offset search, optional `fuzz`, and trailing-newline verification.
fn apply_single_hunk(
    doc: &mut TextDoc,
    hunk: &EffectiveHunk,
    line_offset: isize,
    is_last_hunk: bool,
    opts: &EngineApplyOpts,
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

        let added: Vec<Vec<u8>> = hunk
            .lines
            .iter()
            .filter(|l| l.kind == LineKind::Added)
            .map(|l| l.content.clone())
            .collect();
        let inserted_at_eof = insert_pos == doc.lines.len();
        let was_empty = doc.lines.is_empty();
        let new_len = added.len();
        doc.lines.splice(insert_pos..insert_pos, added);

        if (was_empty || inserted_at_eof) && new_len > 0 {
            doc.trailing_nl = !hunk.no_nl_new;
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
        let match_beginning = !opts.unidiff_zero
            && fuzz == 0
            && hunk.old_start <= 1
            && leading_ctx == 0
            && !hunk.ws_rewrote_leading_ctx;
        let match_end = !opts.unidiff_zero
            && fuzz == 0
            && is_last_hunk
            && trailing_ctx == 0
            && !hunk.ws_rewrote_trailing_ctx;

        let found_pos = find_match_position(
            &doc.lines,
            &expected_old,
            base_zero,
            opts.ignore_whitespace,
            |pos| {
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
            },
        );

        if let Some(pos) = found_pos {
            let old_len = expected_old.len();
            let mut replacement: Vec<Vec<u8>> = Vec::new();
            let mut old_cursor = pos;
            for l in sub_lines {
                match l.kind {
                    LineKind::Context => {
                        replacement.push(doc.lines[old_cursor].clone());
                        old_cursor += 1;
                    }
                    LineKind::Removed => {
                        old_cursor += 1;
                    }
                    LineKind::Added => {
                        replacement.push(l.content.clone());
                    }
                }
            }

            let matched_to_eof = pos + old_len == doc.lines.len();
            let new_len = replacement.len();
            doc.lines.splice(pos..pos + old_len, replacement);

            if matched_to_eof && trim_trail == 0 {
                if hunk.no_nl_new {
                    doc.trailing_nl = false;
                } else if hunk.no_nl_old && !hunk.no_nl_new {
                    doc.trailing_nl = true;
                } else if !doc.lines.is_empty() && hunk.old_start == 0 {
                    doc.trailing_nl = !hunk.no_nl_new;
                }
            }

            let delta = new_len as isize - old_len as isize;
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

fn find_match_position<F>(
    file_lines: &[Vec<u8>],
    pattern: &[&[u8]],
    ideal: isize,
    ignore_whitespace: bool,
    extra_check: F,
) -> Option<usize>
where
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
            if !lines_equal(&file_lines[start + i], pat, ignore_whitespace) {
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

// ---------------------------------------------------------------------------
// Virtual filesystem overlay & atomic application
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct VirtualFile {
    bytes: Vec<u8>,
    mode: u32,
}

#[derive(Clone, Debug)]
struct PlannedReject {
    rej_path: PathBuf,
    display_path: String,
    hunks: Vec<EffectiveHunk>,
}

fn check_no_symlink_ancestors(
    work_tree: &Path,
    rel: &Path,
    virtual_fs: &HashMap<PathBuf, Option<VirtualFile>>,
    opts: &EngineApplyOpts,
    index: Option<&dyn IndexView>,
) -> Result<(), CliError> {
    if opts.allow_outside_paths && !opts.index && !opts.cached {
        return Ok(());
    }
    let mut prefix = PathBuf::new();
    let comps: Vec<_> = rel.components().collect();
    for comp in comps.iter().take(comps.len().saturating_sub(1)) {
        prefix.push(comp);
        if let Some(entry) = virtual_fs.get(&prefix) {
            if let Some(vf) = entry {
                if vf.mode == 0o120000 {
                    return Err(CliError::fail(format!(
                        "affected file '{}' is beyond a symbolic link",
                        rel.display()
                    )));
                }
            }
            continue;
        }
        if opts.cached {
            if let Some(idx_view) = index {
                let git_prefix = path_to_slash_bytes(&prefix);
                if let Some(entry) = idx_view.find(&git_prefix, 0) {
                    if entry.mode == 0o120000 {
                        return Err(CliError::fail(format!(
                            "affected file '{}' is beyond a symbolic link",
                            rel.display()
                        )));
                    }
                }
            }
        } else {
            let abs_prefix = work_tree.join(&prefix);
            if let Ok(meta) = fs::symlink_metadata(&abs_prefix) {
                if meta.file_type().is_symlink() {
                    return Err(CliError::fail(format!(
                        "affected file '{}' is beyond a symbolic link",
                        rel.display()
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Applies all `resolved` patches atomically (or partially with `.rej` under `--reject`).
pub fn apply_resolved_patches(
    work_tree: &Path,
    resolved: &[ResolvedPatch],
    opts: &EngineApplyOpts,
    index: Option<&dyn IndexView>,
    odb: Option<&Odb>,
    three_way: Option<ThreeWayHook<'_>>,
) -> Result<ApplyResult, CliError> {
    let mut result = ApplyResult::default();
    let mut virtual_fs: HashMap<PathBuf, Option<VirtualFile>> = HashMap::new();
    let mut original_files: HashMap<PathBuf, Option<VirtualFile>> = HashMap::new();
    let mut planned_rejects: Vec<PlannedReject> = Vec::new();
    let mut pending_updates: Vec<IndexUpdate> = Vec::new();
    let mut pending_applied: Vec<PathBuf> = Vec::new();

    for rp in resolved {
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

        if let Some(ref p) = old_rel {
            check_no_symlink_ancestors(work_tree, p, &virtual_fs, opts, index)?;
        }
        if let Some(ref p) = new_rel {
            check_no_symlink_ancestors(work_tree, p, &virtual_fs, opts, index)?;
        }

        let target_rel = new_rel
            .clone()
            .or_else(|| old_rel.clone())
            .ok_or_else(|| CliError::fail("patch has neither old nor new path"))?;

        if opts.verbose && !opts.quiet {
            eprintln!("Checking patch {}...", path_to_slash_string(&target_rel));
        }

        let read_source = |rel: &Path,
                           vfs: &HashMap<PathBuf, Option<VirtualFile>>|
         -> Result<Option<VirtualFile>, CliError> {
            if let Some(entry) = vfs.get(rel) {
                return Ok(entry.clone());
            }
            read_from_disk_or_index(work_tree, rel, opts, index, odb)
        };

        // Determine create / delete / rename semantics.
        let mut is_create = old_rel.is_none() || (is_copy && !opts.reverse);
        let mut is_delete = new_rel.is_none() || (is_copy && opts.reverse);
        let is_rename =
            patch.is_git_diff && !is_copy && old_rel.is_some() && new_rel.is_some() && old_rel != new_rel;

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
                index.is_some_and(|iv| iv.find(&path_to_slash_bytes(&target_rel), 0).is_some())
            } else {
                false
            };
            if !exists_wt_or_vfs && !exists_idx {
                is_create = true;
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

        // For `--index` (without `--cached`), verify index matches worktree before modifying.
        if opts.index && !opts.cached {
            if let Some(idx_view) = index {
                if !is_create {
                    if let Some(src_rel) = old_rel.as_deref() {
                        let git_path = path_to_slash_bytes(src_rel);
                        if let Some(entry) = idx_view.find(&git_path, 0) {
                            // Only verify worktree vs index if not already updated in virtual_fs.
                            if !virtual_fs.contains_key(src_rel) {
                                if let Some(wt_file) =
                                    read_from_disk_or_index(work_tree, src_rel, opts, index, odb)?
                                {
                                    let wt_id = hash_object(ObjectKind::Blob, &wt_file.bytes);
                                    if &wt_id != entry.id {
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
                    if idx_view.find(&git_path, 0).is_some()
                        && !matches!(virtual_fs.get(&target_rel), Some(None))
                    {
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
                }
            }
        }

        // Creation guard: destination must not already exist.
        if is_create && !is_copy {
            if read_source(&target_rel, &virtual_fs)?.is_some() {
                let msg = format!(
                    "{}: already exists in working directory",
                    path_to_slash_string(&target_rel)
                );
                result.rejected.push((target_rel.clone(), msg));
                if !opts.reject {
                    return Ok(result);
                }
                continue;
            }
        }
        if is_copy && !opts.reverse {
            if let Some(dst) = &new_rel {
                if read_source(dst, &virtual_fs)?.is_some() {
                    let msg = format!(
                        "{}: already exists in working directory",
                        path_to_slash_string(dst)
                    );
                    result.rejected.push((dst.clone(), msg));
                    if !opts.reject {
                        return Ok(result);
                    }
                    continue;
                }
            }
        }

        // Load source file (for copies, prefer pre-patch snapshot if the source was modified
        // earlier in the same patch stream and the original snapshot matches `eff_old_id`).
        let src_file = if let Some(src) = &old_rel {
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

        // Symlink vs regular-file type mismatch guard.
        if let Some(ref sf) = src_file {
            let target_is_symlink = sf.mode == 0o120000;
            let patch_expects_symlink = eff_old_mode == Some(0o120000);
            if target_is_symlink != patch_expects_symlink {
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
        let mut rejected_hunks: Vec<EffectiveHunk> = Vec::new();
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
                let mut doc = TextDoc::from_bytes(current_bytes);
                let mut offset: isize = 0;
                let total_hunks = text_hunks.len();
                for (hi, h) in text_hunks.iter().enumerate() {
                    let is_last = hi + 1 == total_hunks;
                    match apply_single_hunk(&mut doc, h, offset, is_last, opts) {
                        Ok(new_off) => {
                            offset = new_off;
                        }
                        Err(_) => {
                            rejected_hunks.push(h.clone());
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
                            for (hi, h) in text_hunks.iter().enumerate() {
                                let is_last = hi + 1 == total_hunks;
                                match apply_single_hunk(&mut base_doc, h, base_off, is_last, opts) {
                                    Ok(o) => base_off = o,
                                    Err(_) => {
                                        base_ok = false;
                                        break;
                                    }
                                }
                            }
                            if base_ok {
                                let theirs_bytes = base_doc.to_bytes();
                                let (merged, had_conflicts) =
                                    hook(&target_rel, &base_bytes, current_bytes, &theirs_bytes)
                                        .map_err(|e| CliError::fail(e.to_string()))?;
                                if had_conflicts {
                                    result.rejected.push((
                                        target_rel.clone(),
                                        format!(
                                            "3-way merge conflict in {}",
                                            path_to_slash_string(&target_rel)
                                        ),
                                    ));
                                }
                                resolved_by_3way = Some(merged);
                            }
                        }
                    }

                    if let Some(merged) = resolved_by_3way {
                        rejected_hunks.clear();
                        merged
                    } else if opts.reject {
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
                            hunks: rejected_hunks,
                        });
                        doc.to_bytes()
                    } else {
                        result.rejected.push((
                            target_rel.clone(),
                            format!(
                                "patch failed: {}:{}",
                                path_to_slash_string(&target_rel),
                                rejected_hunks[0].old_start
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

        let final_mode = eff_new_mode.unwrap_or(current_mode);

        // Update virtual filesystem & planned index updates.
        if is_delete {
            if let Some(old_p) = &old_rel {
                virtual_fs.insert(old_p.clone(), None);
                if opts.cached || opts.index {
                    pending_updates.push(IndexUpdate {
                        path: path_to_slash_bytes(old_p),
                        mode: None,
                        id: None,
                        remove: true,
                    });
                }
                pending_applied.push(old_p.clone());
            }
        } else {
            if is_rename {
                if let Some(old_p) = &old_rel {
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
            let blob_id = if opts.cached || opts.index {
                if let Some(store) = odb {
                    if !opts.check_only {
                        store.write(ObjectKind::Blob, &new_bytes)?
                    } else {
                        hash_object(ObjectKind::Blob, &new_bytes)
                    }
                } else {
                    hash_object(ObjectKind::Blob, &new_bytes)
                }
            } else {
                hash_object(ObjectKind::Blob, &new_bytes)
            };

            virtual_fs.insert(
                target_rel.clone(),
                Some(VirtualFile {
                    bytes: new_bytes,
                    mode: final_mode,
                }),
            );
            if opts.cached || opts.index {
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

    // Commit phase (skipped under `--check`).
    if !opts.check_only && !opts.cached {
        // Apply deletions first so delete-then-create transitions succeed cleanly.
        for (rel, entry) in &virtual_fs {
            if entry.is_none() {
                let abs = work_tree.join(rel);
                match fs::remove_file(&abs) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(CliError::from(e)),
                }
            }
        }
        for (rel, entry) in &virtual_fs {
            if let Some(vf) = entry {
                let abs = work_tree.join(rel);
                if let Some(parent) = abs.parent() {
                    fs::create_dir_all(parent)?;
                }
                if vf.mode == 0o120000 {
                    write_symlink(&abs, &vf.bytes)?;
                } else {
                    if let Ok(m) = fs::symlink_metadata(&abs) {
                        if m.file_type().is_symlink() {
                            fs::remove_file(&abs)?;
                        }
                    }
                    fs::write(&abs, &vf.bytes)?;
                    apply_file_mode(&abs, vf.mode)?;
                }
            }
        }

        for rej in &planned_rejects {
            let abs_rej = work_tree.join(&rej.rej_path);
            if let Some(parent) = abs_rej.parent() {
                fs::create_dir_all(parent)?;
            }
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
    Ok(result)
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

fn read_from_disk_or_index(
    work_tree: &Path,
    rel: &Path,
    opts: &EngineApplyOpts,
    index: Option<&dyn IndexView>,
    odb: Option<&Odb>,
) -> Result<Option<VirtualFile>, CliError> {
    if opts.cached {
        let Some(idx_view) = index else {
            return Err(CliError::fail("--cached requires an index"));
        };
        let git_path = path_to_slash_bytes(rel);
        if let Some(entry) = idx_view.find(&git_path, 0) {
            let Some(store) = odb else {
                return Err(CliError::fail("--cached requires an ODB"));
            };
            let obj = store.read(entry.id)?.ok_or_else(|| {
                CliError::fail(format!(
                    "index blob {} for '{}' missing from ODB",
                    entry.id,
                    rel.display()
                ))
            })?;
            return Ok(Some(VirtualFile {
                bytes: obj.into_data(),
                mode: entry.mode,
            }));
        }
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
                }))
            } else if meta.is_file() {
                let bytes = fs::read(&abs)?;
                let mode = read_file_mode(&meta);
                Ok(Some(VirtualFile { bytes, mode }))
            } else {
                Ok(None)
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(CliError::from(e)),
    }
}

fn append_rej_extension(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".rej");
    PathBuf::from(os)
}

#[cfg(unix)]
fn read_file_mode(meta: &fs::Metadata) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    if meta.permissions().mode() & 0o111 != 0 {
        0o100755
    } else {
        0o100644
    }
}

#[cfg(not(unix))]
fn read_file_mode(_meta: &fs::Metadata) -> u32 {
    0o100644
}

#[cfg(unix)]
fn apply_file_mode(path: &Path, mode: u32) -> Result<(), CliError> {
    use std::os::unix::fs::PermissionsExt;
    let unix_mode = if mode == 0o100755 { 0o755 } else { 0o644 };
    fs::set_permissions(path, fs::Permissions::from_mode(unix_mode))?;
    Ok(())
}

#[cfg(not(unix))]
fn apply_file_mode(_path: &Path, _mode: u32) -> Result<(), CliError> {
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
        }
    }

    #[test]
    fn boundary_unidiff_zero_insert_after_line_and_nonempty_reject() {
        // `@@ -1,0 +2 @@` inserts after line 1 (index 1), not before line 1.
        let p = b"diff --git a/v b/v\n--- a/v\n+++ b/v\n@@ -1,0 +2 @@\n+a\n";
        let parsed = parse_patch_stream(p, ParsePatchOpts::default()).unwrap();
        let h = EffectiveHunk::from_parsed(&parsed[0].hunks[0], false);
        let mut doc = TextDoc::from_bytes(b"b\nc\ny\n");
        apply_single_hunk(&mut doc, &h, 0, true, &make_engine_opts(true)).unwrap();
        assert_eq!(doc.to_bytes(), b"b\na\nc\ny\n");

        // `@@ -0,0 +1 @@` without --unidiff-zero rejects a non-empty file.
        let p2 = b"diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -0,0 +1 @@\n+aaa\n";
        let parsed2 = parse_patch_stream(p2, ParsePatchOpts::default()).unwrap();
        let h2 = EffectiveHunk::from_parsed(&parsed2[0].hunks[0], false);
        let mut doc2 = TextDoc::from_bytes(b"bbb\n");
        assert!(apply_single_hunk(&mut doc2, &h2, 0, true, &make_engine_opts(false)).is_err());
    }
}
