//! Patch stream parser and validator for `git apply`.
//!
//! Handles Git diffs (`diff --git`), traditional unified diffs (`---`/`+++`),
//! Subversion-generated diffs, C-quoted and weird filenames (spaces, tabs,
//! backslashes, whitespace-damaged timestamps, colon timezones), `GIT binary patch`
//! base85+zlib payloads, `--recount`, and strict header/hunk validation.

use crate::cli_util::CliError;
use rgit_hash_zlib::inflate_zlib;
use rgit_object::ObjectId;
use rgit_revwalk_diff::LineKind;

/// One line inside a parsed unified-diff hunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchLine {
    pub kind: LineKind,
    pub content: Vec<u8>,
}

/// One parsed unified-diff hunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedHunk {
    pub old_start: usize,
    pub old_count: usize,
    pub new_start: usize,
    pub new_count: usize,
    pub funcname: Option<String>,
    pub lines: Vec<PatchLine>,
    pub no_nl_old: bool,
    pub no_nl_new: bool,
    /// 1-based line number in the patch input where this hunk started.
    pub patch_line_no: usize,
}

/// One decoded fragment inside a `GIT binary patch` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BinaryFragment {
    Literal { expected_len: usize, data: Vec<u8> },
    Delta { expected_len: usize, delta: Vec<u8> },
}

/// Decoded forward and optional reverse payloads of a `GIT binary patch`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BinaryPatchData {
    pub forward: Option<BinaryFragment>,
    pub reverse: Option<BinaryFragment>,
}

/// A single file patch parsed from a patch stream.
#[derive(Clone, Debug, Default)]
pub struct ParsedPatch {
    /// Raw old path (before `-p` / prefix / `--directory`), `None` for `/dev/null` or `new file mode`.
    pub old_path: Option<Vec<u8>>,
    /// Raw new path (before `-p` / prefix / `--directory`), `None` for `/dev/null` or `deleted file mode`.
    pub new_path: Option<Vec<u8>>,
    /// True if introduced by a `diff --git` header.
    pub is_git_diff: bool,
    /// True if explicitly creating a new file (`new file mode` or `--- /dev/null`).
    pub is_new: bool,
    /// True if explicitly deleting a file (`deleted file mode` or `+++ /dev/null`).
    pub is_delete: bool,
    /// True if `rename from` / `rename to` headers were present.
    pub is_rename: bool,
    /// True if `copy from` / `copy to` headers were present.
    pub is_copy: bool,
    pub old_mode: Option<u32>,
    pub new_mode: Option<u32>,
    /// Raw hex prefix strings from `index <old>..<new>` (preserved to detect full 40-char hashes).
    pub old_hex: Option<String>,
    pub new_hex: Option<String>,
    /// Resolved full OIDs (from 40-char hex or later ODB disambiguation).
    pub old_id: Option<ObjectId>,
    pub new_id: Option<ObjectId>,
    pub similarity_pct: Option<u8>,
    pub dissimilarity_pct: Option<u8>,
    pub is_binary: bool,
    pub binary_data: Option<BinaryPatchData>,
    pub hunks: Vec<ParsedHunk>,
}

impl ParsedPatch {
    /// True when the `index` line carried full 40-character hex hashes for both sides.
    pub fn has_full_index(&self) -> bool {
        matches!(
            (&self.old_hex, &self.new_hex),
            (Some(a), Some(b)) if is_full_hex40(a) && is_full_hex40(b)
        )
    }
}

/// Options influencing patch parsing and validation.
#[derive(Clone, Copy, Debug)]
pub struct ParsePatchOpts {
    pub strip: usize,
    pub p_value_known: bool,
    pub recount: bool,
}

impl Default for ParsePatchOpts {
    fn default() -> Self {
        ParsePatchOpts {
            strip: 1,
            p_value_known: false,
            recount: false,
        }
    }
}

pub fn is_full_hex40(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn is_null_hex(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b == b'0')
}

/// Parses a complete patch stream into `Vec<ParsedPatch>`.
pub fn parse_patch_stream(
    raw: &[u8],
    opts: ParsePatchOpts,
) -> Result<Vec<ParsedPatch>, CliError> {
    let mut raw_lines: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    for (i, &b) in raw.iter().enumerate() {
        if b == b'\n' {
            raw_lines.push(&raw[start..i]);
            start = i + 1;
        }
    }
    if start < raw.len() {
        raw_lines.push(&raw[start..]);
    }

    let mut patches: Vec<ParsedPatch> = Vec::new();
    let mut idx = 0usize;

    while idx < raw_lines.len() {
        let line = strip_cr(raw_lines[idx]);

        if let Some(rest) = line.strip_prefix(b"diff --git ") {
            let patch = parse_git_diff_section(&raw_lines, &mut idx, rest, opts)?;
            patches.push(patch);
        } else if line.starts_with(b"--- ")
            && idx + 1 < raw_lines.len()
            && strip_cr(raw_lines[idx + 1]).starts_with(b"+++ ")
        {
            let (mut old_p, old_is_epoch) =
                parse_header_path_with_epoch(&line[4..], false, opts)?;
            let l2 = strip_cr(raw_lines[idx + 1]);
            let (mut new_p, new_is_epoch) =
                parse_header_path_with_epoch(&l2[4..], false, opts)?;
            // GNU `diff -ruN` marks created/removed files using Unix epoch (`t == 0` UTC)
            // timestamps on the absent side (`t4132`).
            if old_p.is_some() && new_p.is_some() {
                if old_is_epoch && !new_is_epoch {
                    old_p = None;
                } else if new_is_epoch && !old_is_epoch {
                    new_p = None;
                }
            }
            idx += 2;
            let mut patch = ParsedPatch {
                old_path: old_p.clone(),
                new_path: new_p.clone(),
                is_git_diff: false,
                is_new: old_p.is_none(),
                is_delete: new_p.is_none(),
                ..ParsedPatch::default()
            };
            parse_hunks(&raw_lines, &mut idx, &mut patch.hunks, opts.recount)?;
            if !patch.hunks.is_empty() {
                patches.push(patch);
            }
        } else {
            idx += 1;
        }
    }

    Ok(patches)
}

fn parse_git_diff_section(
    raw_lines: &[&[u8]],
    idx: &mut usize,
    rest: &[u8],
    opts: ParsePatchOpts,
) -> Result<ParsedPatch, CliError> {
    // Subversion diffs can emit `diff --git a/branches/Makefile` with only one path.
    // Treat single-path `diff --git` as lacking header paths and let `---`/`+++` fill them in.
    let (hdr_old, hdr_new) = match parse_diff_git_paths(rest) {
        Ok((a, b)) => (Some(a), Some(b)),
        Err(_) => (None, None),
    };
    let same_header_names = match (&hdr_old, &hdr_new) {
        (Some(ho), Some(hn)) => {
            let a = ho.strip_prefix(b"a/").unwrap_or(ho);
            let b = hn.strip_prefix(b"b/").unwrap_or(hn);
            a == b
        }
        _ => false,
    };

    let mut patch = ParsedPatch {
        old_path: hdr_old.clone(),
        new_path: hdr_new.clone(),
        is_git_diff: true,
        ..ParsedPatch::default()
    };
    *idx += 1;

    let mut saw_new_file_mode = false;
    let mut saw_deleted_file_mode = false;
    let mut saw_old_mode = false;
    let mut saw_new_mode = false;
    let mut saw_rename_from = false;
    let mut saw_rename_to = false;
    let mut saw_copy_from = false;
    let mut saw_copy_to = false;
    let mut saw_minus = false;
    let mut saw_plus = false;

    while *idx < raw_lines.len() {
        let l = strip_cr(raw_lines[*idx]);
        if l.starts_with(b"diff --git ") {
            break;
        } else if let Some(m) = l.strip_prefix(b"old mode ") {
            patch.old_mode = Some(parse_strict_octal_mode(m, *idx + 1)?);
            saw_old_mode = true;
            *idx += 1;
        } else if let Some(m) = l.strip_prefix(b"new mode ") {
            patch.new_mode = Some(parse_strict_octal_mode(m, *idx + 1)?);
            saw_new_mode = true;
            *idx += 1;
        } else if let Some(m) = l.strip_prefix(b"new file mode ") {
            patch.new_mode = Some(parse_strict_octal_mode(m, *idx + 1)?);
            patch.old_path = None;
            patch.is_new = true;
            saw_new_file_mode = true;
            *idx += 1;
        } else if let Some(m) = l.strip_prefix(b"deleted file mode ") {
            patch.old_mode = Some(parse_strict_octal_mode(m, *idx + 1)?);
            patch.new_path = None;
            patch.is_delete = true;
            saw_deleted_file_mode = true;
            *idx += 1;
        } else if let Some(p) = l.strip_prefix(b"rename from ") {
            let unquoted = unquote_c_path(p)?;
            patch.old_path = Some(preserve_prefix_if_needed(
                hdr_old.as_deref(),
                unquoted,
                b"a/",
            ));
            patch.is_rename = true;
            saw_rename_from = true;
            *idx += 1;
        } else if let Some(p) = l.strip_prefix(b"rename to ") {
            let unquoted = unquote_c_path(p)?;
            patch.new_path = Some(preserve_prefix_if_needed(
                hdr_new.as_deref(),
                unquoted,
                b"b/",
            ));
            patch.is_rename = true;
            saw_rename_to = true;
            *idx += 1;
        } else if let Some(p) = l.strip_prefix(b"copy from ") {
            let unquoted = unquote_c_path(p)?;
            patch.old_path = Some(preserve_prefix_if_needed(
                hdr_old.as_deref(),
                unquoted,
                b"a/",
            ));
            patch.is_copy = true;
            saw_copy_from = true;
            *idx += 1;
        } else if let Some(p) = l.strip_prefix(b"copy to ") {
            let unquoted = unquote_c_path(p)?;
            patch.new_path = Some(preserve_prefix_if_needed(
                hdr_new.as_deref(),
                unquoted,
                b"b/",
            ));
            patch.is_copy = true;
            saw_copy_to = true;
            *idx += 1;
        } else if let Some(pct) = l.strip_prefix(b"similarity index ") {
            patch.similarity_pct = parse_pct(pct);
            *idx += 1;
        } else if let Some(pct) = l.strip_prefix(b"dissimilarity index ") {
            patch.dissimilarity_pct = parse_pct(pct);
            *idx += 1;
        } else if let Some(index_rest) = l.strip_prefix(b"index ") {
            parse_index_header(index_rest, &mut patch);
            *idx += 1;
        } else if l.starts_with(b"--- ") {
            saw_minus = true;
            let old_p = parse_header_path(&l[4..], true, opts)?;
            if let Some(m) = &old_p {
                let expected_old = if saw_rename_from || saw_copy_from {
                    patch.old_path.as_deref()
                } else if saw_deleted_file_mode && same_header_names {
                    hdr_old.as_deref()
                } else {
                    None
                };
                if let Some(ho) = expected_old {
                    if !paths_consistent(ho, m, b"a/") {
                        return Err(CliError::fail(format!(
                            "inconsistent old filename '{}'",
                            String::from_utf8_lossy(m)
                        )));
                    }
                }
            }
            if old_p.is_none() {
                patch.old_path = None;
                patch.is_new = true;
            } else if !saw_new_file_mode {
                patch.old_path = old_p;
            }
            *idx += 1;
            if *idx < raw_lines.len() {
                let l2 = strip_cr(raw_lines[*idx]);
                if let Some(p2) = l2.strip_prefix(b"+++ ") {
                    saw_plus = true;
                    let new_p = parse_header_path(p2, true, opts)?;
                    if let Some(p) = &new_p {
                        let expected_new = if saw_rename_to || saw_copy_to {
                            patch.new_path.as_deref()
                        } else if saw_new_file_mode && same_header_names {
                            hdr_new.as_deref()
                        } else {
                            None
                        };
                        if let Some(hn) = expected_new {
                            if !paths_consistent(hn, p, b"b/") {
                                return Err(CliError::fail(format!(
                                    "inconsistent new filename '{}'",
                                    String::from_utf8_lossy(p)
                                )));
                            }
                        }
                    }
                    if new_p.is_none() {
                        patch.new_path = None;
                        patch.is_delete = true;
                    } else if !saw_deleted_file_mode {
                        patch.new_path = new_p;
                    }
                    *idx += 1;
                }
            }
            parse_hunks(raw_lines, idx, &mut patch.hunks, opts.recount)?;
            break;
        } else if l.starts_with(b"+++ ") || l.starts_with(b"@@ -") {
            // `+++` without a preceding `---`, or a hunk directly under `diff --git`.
            return Err(CliError::fail(
                "git diff header lacks filename information",
            ));
        } else if l == b"GIT binary patch" {
            patch.is_binary = true;
            *idx += 1;
            let bin_data = parse_git_binary_patch(raw_lines, idx)?;
            patch.binary_data = Some(bin_data);
            break;
        } else if l.starts_with(b"Binary files ") && l.ends_with(b" differ") {
            patch.is_binary = true;
            *idx += 1;
            break;
        } else {
            break;
        }
    }

    // Validate mutually exclusive extended headers (`t4136.5`, `t4136.6`).
    let any_rename = saw_rename_from || saw_rename_to;
    let any_copy = saw_copy_from || saw_copy_to;
    if saw_new_file_mode && (any_copy || any_rename || saw_deleted_file_mode || saw_old_mode) {
        return Err(CliError::fail("corrupt patch: invalid new file combination"));
    }
    if saw_deleted_file_mode && (any_copy || any_rename || saw_new_mode) {
        return Err(CliError::fail(
            "corrupt patch: invalid deleted file combination",
        ));
    }
    if any_rename && any_copy {
        return Err(CliError::fail(
            "corrupt patch: cannot both rename and copy",
        ));
    }
    if !patch.hunks.is_empty() && (!saw_minus || !saw_plus) {
        return Err(CliError::fail(
            "git diff header lacks filename information",
        ));
    }

    Ok(patch)
}

fn paths_consistent(hdr: &[u8], line_path: &[u8], default_prefix: &[u8]) -> bool {
    if hdr == line_path {
        return true;
    }
    let h_s = hdr.strip_prefix(default_prefix).unwrap_or(hdr);
    let l_s = line_path.strip_prefix(default_prefix).unwrap_or(line_path);
    h_s == l_s
}

fn parse_index_header(rest: &[u8], patch: &mut ParsedPatch) {
    let Ok(s) = std::str::from_utf8(rest) else {
        return;
    };
    let mut parts = s.trim().split_whitespace();
    if let Some(range) = parts.next() {
        if let Some((old_hex, new_hex)) = range.split_once("..") {
            patch.old_hex = Some(old_hex.to_string());
            patch.new_hex = Some(new_hex.to_string());
            if old_hex.len() == 40 {
                if let Ok(oid) = ObjectId::from_hex(old_hex) {
                    patch.old_id = if oid.is_null() { None } else { Some(oid) };
                }
            }
            if new_hex.len() == 40 {
                if let Ok(oid) = ObjectId::from_hex(new_hex) {
                    patch.new_id = if oid.is_null() { None } else { Some(oid) };
                }
            }
        }
    }
    if let Some(mode_str) = parts.next() {
        if let Ok(m) = u32::from_str_radix(mode_str, 8) {
            if patch.old_mode.is_none() && !patch.is_new {
                patch.old_mode = Some(m);
            }
            if patch.new_mode.is_none() && !patch.is_delete {
                patch.new_mode = Some(m);
            }
        }
    }
}

fn preserve_prefix_if_needed(
    existing: Option<&[u8]>,
    bare: Vec<u8>,
    default_prefix: &[u8],
) -> Vec<u8> {
    if let Some(ex) = existing {
        if ex.starts_with(default_prefix) && !bare.starts_with(default_prefix) {
            let mut prefixed = Vec::with_capacity(default_prefix.len() + bare.len());
            prefixed.extend_from_slice(default_prefix);
            prefixed.extend_from_slice(&bare);
            return prefixed;
        }
    }
    bare
}

fn strip_cr(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r").unwrap_or(line)
}

fn parse_pct(bytes: &[u8]) -> Option<u8> {
    std::str::from_utf8(bytes)
        .ok()?
        .trim()
        .trim_end_matches('%')
        .parse::<u8>()
        .ok()
}

fn parse_strict_octal_mode(bytes: &[u8], line_no: usize) -> Result<u32, CliError> {
    let err = || CliError::fail(format!("invalid mode on line {}", line_no));
    let s = std::str::from_utf8(bytes).map_err(|_| err())?.trim();
    if s.is_empty() || !s.bytes().all(|b| matches!(b, b'0'..=b'7')) {
        return Err(err());
    }
    u32::from_str_radix(s, 8).map_err(|_| err())
}

// ---------------------------------------------------------------------------
// Path parsing: C-quoted, spaces, tabs, backslashes, timestamps, SVN headers
// ---------------------------------------------------------------------------

/// Unescapes a Git C-quoted path (`"..."`), or returns the slice as-is if not quoted.
pub fn unquote_c_path(raw: &[u8]) -> Result<Vec<u8>, CliError> {
    if raw.len() >= 2 && raw[0] == b'"' && raw[raw.len() - 1] == b'"' {
        let inner = &raw[1..raw.len() - 1];
        let mut out = Vec::with_capacity(inner.len());
        let mut i = 0usize;
        while i < inner.len() {
            if inner[i] != b'\\' {
                out.push(inner[i]);
                i += 1;
                continue;
            }
            i += 1;
            if i >= inner.len() {
                return Err(CliError::fail("trailing backslash in C-quoted path"));
            }
            match inner[i] {
                b'a' => {
                    out.push(0x07);
                    i += 1;
                }
                b'b' => {
                    out.push(0x08);
                    i += 1;
                }
                b'f' => {
                    out.push(0x0c);
                    i += 1;
                }
                b'n' => {
                    out.push(b'\n');
                    i += 1;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 1;
                }
                b't' => {
                    out.push(b'\t');
                    i += 1;
                }
                b'v' => {
                    out.push(0x0b);
                    i += 1;
                }
                b'"' => {
                    out.push(b'"');
                    i += 1;
                }
                b'\\' => {
                    out.push(b'\\');
                    i += 1;
                }
                b'0'..=b'7' => {
                    if i + 2 >= inner.len()
                        || !matches!(inner[i + 1], b'0'..=b'7')
                        || !matches!(inner[i + 2], b'0'..=b'7')
                    {
                        return Err(CliError::fail("invalid octal escape in C-quoted path"));
                    }
                    let val = ((inner[i] - b'0') as u16) * 64
                        + ((inner[i + 1] - b'0') as u16) * 8
                        + ((inner[i + 2] - b'0') as u16);
                    if val > 255 {
                        return Err(CliError::fail("octal escape > 255 in C-quoted path"));
                    }
                    out.push(val as u8);
                    i += 3;
                }
                other => {
                    return Err(CliError::fail(format!(
                        "unknown escape '\\{}' in C-quoted path",
                        other as char
                    )));
                }
            }
        }
        Ok(out)
    } else {
        Ok(raw.to_vec())
    }
}

/// Parses a `--- ` or `+++ ` path line, handling:
/// - `/dev/null` (including SVN `/dev/null\t(nonexistent)`)
/// - Full C-quoted paths (`"b/post\timage.txt"`)
/// - Partial-quoted traditional headers (`"a/"sub/file1` under `-p2`, `t4120.4`)
/// - Filenames containing spaces, tabs (`post\timage.txt\t2010-...`), quotes (`a/"postimage".txt`),
///   and backslashes (`a/post\image.txt`)
/// - Trailing ISO timestamps (including colon timezones `-08:00` and whitespace-damaged spaces),
///   `ctime` timestamps, SVN `\t(revision N)` suffixes, and Git trailing `\t`.
fn parse_header_path(
    rest: &[u8],
    is_git_diff: bool,
    opts: ParsePatchOpts,
) -> Result<Option<Vec<u8>>, CliError> {
    Ok(parse_header_path_with_epoch(rest, is_git_diff, opts)?.0)
}

fn parse_header_path_with_epoch(
    rest: &[u8],
    is_git_diff: bool,
    opts: ParsePatchOpts,
) -> Result<(Option<Vec<u8>>, bool), CliError> {
    // Check `/dev/null` first (may be followed by `\t(nonexistent)` or timestamp).
    if rest == b"/dev/null"
        || rest
            .strip_prefix(b"/dev/null")
            .is_some_and(|after| after.first().is_some_and(|&b| b == b'\t' || b == b' '))
    {
        return Ok((None, false));
    }

    if rest.starts_with(b"\"") {
        // Find matching closing quote (respecting backslash escapes).
        let mut i = 1usize;
        let mut escaped = false;
        while i < rest.len() {
            if escaped {
                escaped = false;
            } else if rest[i] == b'\\' {
                escaped = true;
            } else if rest[i] == b'"' {
                break;
            }
            i += 1;
        }
        if i >= rest.len() {
            return Err(CliError::fail("unterminated quoted path in diff header"));
        }
        let unquoted = unquote_c_path(&rest[..=i])?;
        let after_quote = &rest[i + 1..];

        // Match upstream Git's `find_name_gnu` fallback (`t4120.4`):
        // If unquoted text has non-whitespace trailing characters attached directly after `"`
        // (e.g. `"a/"sub/file1`) AND stripping `opts.strip` components from the unquoted piece
        // would leave nothing (too few slashes), fall back to stripping timestamps from the raw
        // line so `-p2` can strip `"a/"` and `sub/` leaving `file1`.
        // Conversely, for `"postimage".txt\t2010-...` with default `p_value_known=false` (`t4135.14`),
        // `unquoted` is `"postimage"` which matches upstream Git's behavior (known breakage).
        if !is_git_diff
            && !after_quote.is_empty()
            && !matches!(after_quote[0], b'\t' | b' ')
            && opts.p_value_known
        {
            let slash_count = unquoted.iter().filter(|&&b| b == b'/').count();
            let non_empty_after_strip = if opts.strip == 0 {
                !unquoted.is_empty()
            } else {
                slash_count >= opts.strip
                    && unquoted
                        .split(|&b| b == b'/')
                        .skip(opts.strip)
                        .any(|seg| !seg.is_empty())
            };
            if !non_empty_after_strip {
                let (raw_name, is_epoch) = strip_header_timestamp_with_epoch(rest, false);
                return Ok((
                    if raw_name == b"/dev/null" {
                        None
                    } else {
                        Some(raw_name.to_vec())
                    },
                    is_epoch,
                ));
            }
        }

        let is_epoch = is_epoch_timestamp_tail(after_quote);
        if unquoted == b"/dev/null" {
            return Ok((None, false));
        }
        return Ok((Some(unquoted), is_epoch));
    }

    let (name, is_epoch) = strip_header_timestamp_with_epoch(rest, is_git_diff);
    if name == b"/dev/null" {
        Ok((None, false))
    } else {
        Ok((Some(name.to_vec()), is_epoch))
    }
}

/// Strips trailing timestamp, SVN `(revision ...)` annotation, or Git trailing `\t`
/// from an unquoted `---`/`+++` header path while preserving tabs and spaces inside
/// the filename itself. Also reports whether a GNU Unix-epoch (`t == 0` UTC) ISO
/// timestamp was detected on the header line.
fn strip_header_timestamp_with_epoch(rest: &[u8], is_git_diff: bool) -> (&[u8], bool) {
    // 1. Git appends a single trailing `\t` when an unquoted filename contains spaces.
    if let Some(before_tab) = rest.strip_suffix(b"\t") {
        return (before_tab, false);
    }

    // 2. SVN annotation after a tab: `\t(revision 13)`, `\t(nonexistent)`, `\t(working copy)`.
    if let Some(tab_pos) = rest.iter().rposition(|&b| b == b'\t') {
        let after = &rest[tab_pos + 1..];
        if after.starts_with(b"(") && after.ends_with(b")") {
            return (&rest[..tab_pos], false);
        }
    }

    // 3. Trailing ISO-like timestamp (e.g. `2010-08-18 20:13:31.616002255 -0500` or
    //    `2005-04-12 02:14:06 -07:00`), preceded by `\t` or spaces (whitespace-damaged).
    if let Some(cut) = find_iso_timestamp_cut(rest) {
        let is_epoch = is_epoch_timestamp_tail(&rest[cut..]);
        return (&rest[..cut], is_epoch);
    }

    // 4. Trailing ctime/asctime timestamp (e.g. `Thu Jan  1 00:00:00 1970`).
    if let Some(cut) = find_ctime_timestamp_cut(rest) {
        return (&rest[..cut], false);
    }

    // 5. Fallback: if there is a `\t`, strip from the last `\t` (or first in git-diff since
    //    git always C-quotes filenames containing tabs).
    if is_git_diff {
        if let Some(pos) = rest.iter().position(|&b| b == b'\t') {
            return (&rest[..pos], false);
        }
    } else if let Some(pos) = rest.iter().rposition(|&b| b == b'\t') {
        return (&rest[..pos], false);
    }

    (rest, false)
}

fn is_epoch_timestamp_tail(tail: &[u8]) -> bool {
    let mut start = 0usize;
    while start < tail.len() && matches!(tail[start], b' ' | b'\t') {
        start += 1;
    }
    let mut end = tail.len();
    while end > start && matches!(tail[end - 1], b' ' | b'\t') {
        end -= 1;
    }
    if start >= end {
        return false;
    }
    parse_iso_timestamp_utc_epoch(&tail[start..end]) == Some(0)
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Parses an ISO timestamp (`YYYY-MM-DD[ T]HH:MM:SS(.frac)?( ([+-]HH:?MM|Z|UTC|GMT))?`)
/// to exact UTC epoch seconds (`i64`).
fn parse_iso_timestamp_utc_epoch(s: &[u8]) -> Option<i64> {
    if !is_iso_datetime_suffix(s) {
        return None;
    }
    let parse_u = |slice: &[u8]| -> Option<i64> {
        std::str::from_utf8(slice).ok()?.parse::<i64>().ok()
    };
    let year = parse_u(&s[0..4])?;
    let month = parse_u(&s[5..7])?;
    let day = parse_u(&s[8..10])?;
    let hour = parse_u(&s[11..13])?;
    let min = parse_u(&s[14..16])?;
    let sec = parse_u(&s[17..19])?;

    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&min)
        || !(0..=60).contains(&sec)
    {
        return None;
    }

    let mut pos = 19usize;
    if pos < s.len() && s[pos] == b'.' {
        pos += 1;
        while pos < s.len() && s[pos].is_ascii_digit() {
            pos += 1;
        }
    }
    while pos < s.len() && s[pos] == b' ' {
        pos += 1;
    }

    let tz_secs: i64 = if pos == s.len() {
        0
    } else {
        let tz = &s[pos..];
        if tz == b"Z" || tz == b"UTC" || tz == b"GMT" {
            0
        } else if matches!(tz[0], b'+' | b'-') {
            let sign: i64 = if tz[0] == b'-' { -1 } else { 1 };
            let (tz_h, tz_m) = if tz.len() == 5 {
                (parse_u(&tz[1..3])?, parse_u(&tz[3..5])?)
            } else if tz.len() == 6 && tz[3] == b':' {
                (parse_u(&tz[1..3])?, parse_u(&tz[4..6])?)
            } else {
                return None;
            };
            sign * ((tz_h * 60 + tz_m) * 60)
        } else {
            return None;
        }
    };

    let days = days_from_civil(year, month, day);
    Some(days * 86_400 + hour * 3600 + min * 60 + sec - tz_secs)
}

/// Matches a trailing ISO unified-diff timestamp of the form:
/// `(\t| +)YYYY-MM-DD[ T]HH:MM:SS(\.\d+)?( ([+-]HH:?MM|Z|[A-Za-z]{2,5}))?`
/// and returns the byte index where the filename ends (before the separating whitespace).
fn find_iso_timestamp_cut(rest: &[u8]) -> Option<usize> {
    // Trim any trailing spaces/tabs when inspecting the timestamp tail.
    let mut end = rest.len();
    while end > 0 && matches!(rest[end - 1], b' ' | b'\t') {
        end -= 1;
    }
    let s = &rest[..end];
    if s.len() < 20 {
        return None;
    }

    // Scan backwards for `YYYY-MM-DD` followed by ` ` or `T` and `HH:MM:SS`.
    // Start searching from the right so a date-like substring inside a filename doesn't fool us.
    let mut i = s.len().saturating_sub(19);
    loop {
        if i > 0
            && matches!(s[i - 1], b'\t' | b' ')
            && is_iso_datetime_suffix(&s[i..])
        {
            // If immediately preceded by `\t`, cut right at that `\t` (preserving any spaces
            // that belong to the filename). Otherwise, strip the contiguous run of spaces
            // (for whitespace-damaged headers like `damaged.diff` / `damaged-tz.diff`).
            if s[i - 1] == b'\t' {
                return Some(i - 1);
            }
            let mut cut = i - 1;
            while cut > 0 && s[cut - 1] == b' ' {
                cut -= 1;
            }
            if cut > 0 && s[cut - 1] == b'\t' {
                cut -= 1;
            }
            if cut > 0 {
                return Some(cut);
            }
        }
        if i == 0 {
            break;
        }
        i -= 1;
    }
    None
}

fn is_iso_datetime_suffix(s: &[u8]) -> bool {
    // Minimum: `YYYY-MM-DD HH:MM:SS` (19 bytes)
    if s.len() < 19 {
        return false;
    }
    let d = |idx: usize| s[idx].is_ascii_digit();
    if !(d(0)
        && d(1)
        && d(2)
        && d(3)
        && s[4] == b'-'
        && d(5)
        && d(6)
        && s[7] == b'-'
        && d(8)
        && d(9)
        && matches!(s[10], b' ' | b'T')
        && d(11)
        && d(12)
        && s[13] == b':'
        && d(14)
        && d(15)
        && s[16] == b':'
        && d(17)
        && d(18))
    {
        return false;
    }
    let mut pos = 19usize;
    // Optional fractional seconds `.NNNNNNNNN`
    if pos < s.len() && s[pos] == b'.' {
        pos += 1;
        let frac_start = pos;
        while pos < s.len() && s[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == frac_start {
            return false;
        }
    }
    if pos == s.len() {
        return true;
    }
    // Optional whitespace before timezone
    while pos < s.len() && s[pos] == b' ' {
        pos += 1;
    }
    if pos == s.len() {
        return true;
    }
    let tz = &s[pos..];
    if tz == b"Z" {
        return true;
    }
    // `[+-]HHMM` (5 bytes) or `[+-]HH:MM` (6 bytes)
    if matches!(tz[0], b'+' | b'-') {
        if tz.len() == 5 && tz[1..].iter().all(|b| b.is_ascii_digit()) {
            return true;
        }
        if tz.len() == 6
            && tz[1].is_ascii_digit()
            && tz[2].is_ascii_digit()
            && tz[3] == b':'
            && tz[4].is_ascii_digit()
            && tz[5].is_ascii_digit()
        {
            return true;
        }
        return false;
    }
    // Alphabetic timezone like `UTC`, `GMT`, `PDT`
    (2..=5).contains(&tz.len()) && tz.iter().all(|b| b.is_ascii_alphabetic())
}

/// Matches a trailing ctime timestamp: `Day Mon DD HH:MM:SS YYYY`.
fn find_ctime_timestamp_cut(rest: &[u8]) -> Option<usize> {
    const DAYS: [&[u8]; 7] = [b"Mon", b"Tue", b"Wed", b"Thu", b"Fri", b"Sat", b"Sun"];
    const MONTHS: [&[u8]; 12] = [
        b"Jan", b"Feb", b"Mar", b"Apr", b"May", b"Jun", b"Jul", b"Aug", b"Sep", b"Oct", b"Nov",
        b"Dec",
    ];
    let mut end = rest.len();
    while end > 0 && matches!(rest[end - 1], b' ' | b'\t') {
        end -= 1;
    }
    let s = &rest[..end];
    // `Thu Jan  1 00:00:00 1970` is 24 bytes (or 23 if single space before 1-digit day).
    if s.len() < 24 {
        return None;
    }
    for len in [24usize, 23usize] {
        if s.len() <= len {
            continue;
        }
        let start = s.len() - len;
        if !matches!(s[start - 1], b'\t' | b' ') {
            continue;
        }
        let tail = &s[start..];
        if !DAYS.contains(&&tail[0..3]) || tail[3] != b' ' || !MONTHS.contains(&&tail[4..7]) {
            continue;
        }
        // Check `HH:MM:SS YYYY` at end (last 13 bytes)
        let hm = &tail[tail.len() - 13..];
        let ok = hm[0].is_ascii_digit()
            && hm[1].is_ascii_digit()
            && hm[2] == b':'
            && hm[3].is_ascii_digit()
            && hm[4].is_ascii_digit()
            && hm[5] == b':'
            && hm[6].is_ascii_digit()
            && hm[7].is_ascii_digit()
            && hm[8] == b' '
            && hm[9..13].iter().all(|b| b.is_ascii_digit());
        if ok {
            if s[start - 1] == b'\t' {
                return Some(start - 1);
            }
            let mut cut = start - 1;
            while cut > 0 && s[cut - 1] == b' ' {
                cut -= 1;
            }
            if cut > 0 {
                return Some(cut);
            }
        }
    }
    None
}

/// Parses the two paths after `diff --git `.
fn parse_diff_git_paths(rest: &[u8]) -> Result<(Vec<u8>, Vec<u8>), CliError> {
    let mut pos = 0usize;
    while pos < rest.len() && rest[pos] == b' ' {
        pos += 1;
    }
    let slice = &rest[pos..];

    if slice.starts_with(b"\"") {
        let (first, next) = parse_one_token_from_diff_git(slice)?;
        let mut p2 = next;
        while p2 < slice.len() && slice[p2] == b' ' {
            p2 += 1;
        }
        if p2 >= slice.len() {
            return Err(CliError::fail("malformed diff --git header"));
        }
        let (second, _) = parse_one_token_from_diff_git(&slice[p2..])?;
        return Ok((first, second));
    }

    if let Some(qpos) = slice.windows(2).position(|w| w == b" \"") {
        let first = slice[..qpos].to_vec();
        let (second, _) = parse_one_token_from_diff_git(&slice[qpos + 1..])?;
        return Ok((first, second));
    }

    let spaces: Vec<usize> = slice
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| if b == b' ' { Some(i) } else { None })
        .collect();

    if spaces.is_empty() {
        return Err(CliError::fail("malformed diff --git header"));
    }
    if spaces.len() == 1 {
        let sp = spaces[0];
        return Ok((slice[..sp].to_vec(), slice[sp + 1..].to_vec()));
    }

    // Multiple spaces (e.g. `a/post image.txt b/post image.txt`): split where post-prefix tails match.
    for &sp in &spaces {
        let left = &slice[..sp];
        let right = &slice[sp + 1..];
        let l_tail = left.iter().position(|&b| b == b'/').map(|i| &left[i + 1..]);
        let r_tail = right
            .iter()
            .position(|&b| b == b'/')
            .map(|i| &right[i + 1..]);
        if l_tail.is_some() && l_tail == r_tail {
            return Ok((left.to_vec(), right.to_vec()));
        }
    }

    let sp = spaces[0];
    Ok((slice[..sp].to_vec(), slice[sp + 1..].to_vec()))
}

fn parse_one_token_from_diff_git(slice: &[u8]) -> Result<(Vec<u8>, usize), CliError> {
    if slice.starts_with(b"\"") {
        let mut i = 1usize;
        let mut escaped = false;
        while i < slice.len() {
            if escaped {
                escaped = false;
            } else if slice[i] == b'\\' {
                escaped = true;
            } else if slice[i] == b'"' {
                let path = unquote_c_path(&slice[..=i])?;
                return Ok((path, i + 1));
            }
            i += 1;
        }
        Err(CliError::fail("unterminated quote in diff --git header"))
    } else {
        let end = slice
            .iter()
            .position(|&b| b == b' ')
            .unwrap_or(slice.len());
        Ok((slice[..end].to_vec(), end))
    }
}

// ---------------------------------------------------------------------------
// Hunk parsing (with exact line-number diagnostics and --recount support)
// ---------------------------------------------------------------------------

fn parse_hunk_header(line: &[u8]) -> Option<(usize, usize, usize, usize, Option<String>)> {
    let after_open = line.strip_prefix(b"@@ ")?;
    let close_pos = after_open.windows(3).position(|w| w == b" @@")?;
    let range_str = std::str::from_utf8(&after_open[..close_pos]).ok()?;
    let mut parts = range_str.split_whitespace();
    let old_part = parts.next()?;
    let new_part = parts.next()?;

    let (old_start, old_count) = parse_range(old_part, '-')?;
    let (new_start, new_count) = parse_range(new_part, '+')?;

    let rest = &after_open[close_pos + 3..];
    let funcname = if rest.is_empty() {
        None
    } else {
        let trimmed = rest.strip_prefix(b" ").unwrap_or(rest);
        if trimmed.is_empty() {
            None
        } else {
            Some(String::from_utf8_lossy(trimmed).into_owned())
        }
    };

    Some((old_start, old_count, new_start, new_count, funcname))
}

fn parse_range(tok: &str, prefix: char) -> Option<(usize, usize)> {
    let body = tok.strip_prefix(prefix)?;
    if let Some((a, b)) = body.split_once(',') {
        Some((a.parse().ok()?, b.parse().ok()?))
    } else {
        Some((body.parse().ok()?, 1))
    }
}

fn parse_hunks(
    raw_lines: &[&[u8]],
    idx: &mut usize,
    hunks: &mut Vec<ParsedHunk>,
    recount: bool,
) -> Result<(), CliError> {
    while *idx < raw_lines.len() {
        let hdr_line = strip_cr(raw_lines[*idx]);
        if !hdr_line.starts_with(b"@@ ") {
            break;
        }
        // Only treat lines matching `@@ -... +... @@` as hunk headers. Non-matching lines
        // such as Subversion's `@@ +1 0,0 @@` end the hunk loop cleanly (`t4135.20`).
        let Some((old_start, old_count, new_start, new_count, funcname)) =
            parse_hunk_header(hdr_line)
        else {
            break;
        };
        let hunk_line_no = *idx + 1;
        *idx += 1;

        let mut lines = Vec::new();
        let mut old_seen = 0usize;
        let mut new_seen = 0usize;
        let mut added_seen = 0usize;
        let mut removed_seen = 0usize;
        let mut no_nl_old = false;
        let mut no_nl_new = false;
        let mut last_kind: Option<LineKind> = None;

        while *idx < raw_lines.len() && (recount || old_seen < old_count || new_seen < new_count) {
            let l = raw_lines[*idx];
            let lt = strip_cr(l);

            if recount
                && (lt.starts_with(b"diff --git ")
                    || lt.starts_with(b"@@ ")
                    || lt.starts_with(b"--- ")
                    || lt.starts_with(b"+++ ")
                    || lt == b"-- ")
            {
                break;
            }

            if l.starts_with(b"\\ ") {
                match last_kind {
                    Some(LineKind::Removed) => no_nl_old = true,
                    Some(LineKind::Added) => no_nl_new = true,
                    Some(LineKind::Context) => {
                        no_nl_old = true;
                        no_nl_new = true;
                    }
                    None => {}
                }
                *idx += 1;
                continue;
            }

            if l.is_empty() {
                if recount {
                    let next_is_header = raw_lines.get(*idx + 1).is_none_or(|nl| {
                        let nlt = strip_cr(nl);
                        nlt.starts_with(b"diff --git ")
                            || nlt.starts_with(b"--- ")
                            || nlt.starts_with(b"Index: ")
                            || nlt == b"-- "
                    });
                    if next_is_header {
                        break;
                    }
                    lines.push(PatchLine {
                        kind: LineKind::Context,
                        content: Vec::new(),
                    });
                    old_seen += 1;
                    new_seen += 1;
                    last_kind = Some(LineKind::Context);
                    *idx += 1;
                    continue;
                }
                if old_seen < old_count && new_seen < new_count {
                    lines.push(PatchLine {
                        kind: LineKind::Context,
                        content: Vec::new(),
                    });
                    old_seen += 1;
                    new_seen += 1;
                    last_kind = Some(LineKind::Context);
                    *idx += 1;
                    continue;
                }
                return Err(CliError::fail(format!(
                    "corrupt patch at line {}",
                    *idx + 1
                )));
            }

            match l[0] {
                b' ' => {
                    if !recount && (old_seen >= old_count || new_seen >= new_count) {
                        return Err(CliError::fail(format!(
                            "corrupt patch at line {}",
                            *idx + 1
                        )));
                    }
                    lines.push(PatchLine {
                        kind: LineKind::Context,
                        content: l[1..].to_vec(),
                    });
                    old_seen += 1;
                    new_seen += 1;
                    last_kind = Some(LineKind::Context);
                    *idx += 1;
                }
                b'-' => {
                    if !recount && old_seen >= old_count {
                        return Err(CliError::fail(format!(
                            "corrupt patch at line {}",
                            *idx + 1
                        )));
                    }
                    lines.push(PatchLine {
                        kind: LineKind::Removed,
                        content: l[1..].to_vec(),
                    });
                    old_seen += 1;
                    removed_seen += 1;
                    last_kind = Some(LineKind::Removed);
                    *idx += 1;
                }
                b'+' => {
                    if !recount && new_seen >= new_count {
                        return Err(CliError::fail(format!(
                            "corrupt patch at line {}",
                            *idx + 1
                        )));
                    }
                    lines.push(PatchLine {
                        kind: LineKind::Added,
                        content: l[1..].to_vec(),
                    });
                    new_seen += 1;
                    added_seen += 1;
                    last_kind = Some(LineKind::Added);
                    *idx += 1;
                }
                _ => {
                    if recount {
                        break;
                    }
                    return Err(CliError::fail(format!(
                        "corrupt patch at line {}",
                        *idx + 1
                    )));
                }
            }
        }

        while *idx < raw_lines.len() && raw_lines[*idx].starts_with(b"\\ ") {
            match last_kind {
                Some(LineKind::Removed) => no_nl_old = true,
                Some(LineKind::Added) => no_nl_new = true,
                Some(LineKind::Context) => {
                    no_nl_old = true;
                    no_nl_new = true;
                }
                None => {}
            }
            *idx += 1;
        }

        if !recount {
            if old_seen != old_count || new_seen != new_count {
                let err_line = (*idx).min(raw_lines.len()).max(hunk_line_no);
                return Err(CliError::fail(format!(
                    "corrupt patch at line {}",
                    err_line
                )));
            }
            // Without `--recount`, a hunk that adds 0 lines and deletes 0 lines (such as
            // `@@ -1,0 +1,0 @@` in `t4111.6` or a context-only hunk in `t4136.3`) is corrupt.
            if added_seen == 0 && removed_seen == 0 {
                let err_line = (*idx + 1).min(raw_lines.len().max(1));
                return Err(CliError::fail(format!(
                    "corrupt patch at line {}",
                    err_line
                )));
            }
        }

        let eff_old_count = if recount { old_seen } else { old_count };
        let eff_new_count = if recount { new_seen } else { new_count };

        hunks.push(ParsedHunk {
            old_start,
            old_count: eff_old_count,
            new_start,
            new_count: eff_new_count,
            funcname,
            lines,
            no_nl_old,
            no_nl_new,
            patch_line_no: hunk_line_no,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `GIT binary patch` base85 + zlib parsing
// ---------------------------------------------------------------------------

const BASE85_ALPHABET: &[u8; 85] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~";

fn base85_val(b: u8) -> Option<u32> {
    BASE85_ALPHABET.iter().position(|&c| c == b).map(|i| i as u32)
}

fn decode_base85_line(line: &[u8]) -> Result<Vec<u8>, CliError> {
    if line.is_empty() {
        return Err(CliError::fail("empty base85 line in binary patch"));
    }
    let expected_bytes = match line[0] {
        b'A'..=b'Z' => (line[0] - b'A' + 1) as usize,
        b'a'..=b'z' => (line[0] - b'a' + 27) as usize,
        _ => {
            return Err(CliError::fail(format!(
                "invalid base85 length prefix '{}'",
                line[0] as char
            )));
        }
    };
    let body = &line[1..];
    let groups = expected_bytes.div_ceil(4);
    if body.len() != groups * 5 {
        return Err(CliError::fail("corrupt base85 line length in binary patch"));
    }
    let mut out = Vec::with_capacity(groups * 4);
    for chunk in body.chunks_exact(5) {
        let mut acc: u64 = 0;
        for &c in chunk {
            let v = base85_val(c)
                .ok_or_else(|| CliError::fail("invalid base85 character in binary patch"))?;
            acc = acc * 85 + v as u64;
        }
        if acc > u32::MAX as u64 {
            return Err(CliError::fail("base85 group overflow in binary patch"));
        }
        out.extend_from_slice(&(acc as u32).to_be_bytes());
    }
    out.truncate(expected_bytes);
    Ok(out)
}

fn parse_git_binary_patch(
    raw_lines: &[&[u8]],
    idx: &mut usize,
) -> Result<BinaryPatchData, CliError> {
    let mut data = BinaryPatchData::default();
    let mut slot = 0usize;

    while *idx < raw_lines.len() && slot < 2 {
        let l = strip_cr(raw_lines[*idx]);
        if l.is_empty() {
            *idx += 1;
            continue;
        }
        let is_literal = l.starts_with(b"literal ");
        let is_delta = l.starts_with(b"delta ");
        if !is_literal && !is_delta {
            break;
        }
        let num_bytes = if is_literal { &l[8..] } else { &l[6..] };
        let expected_len = std::str::from_utf8(num_bytes)
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .ok_or_else(|| CliError::fail("corrupt binary patch length"))?;
        *idx += 1;

        let mut compressed = Vec::new();
        while *idx < raw_lines.len() {
            let bl = strip_cr(raw_lines[*idx]);
            if bl.is_empty() {
                *idx += 1;
                break;
            }
            compressed.extend_from_slice(&decode_base85_line(bl)?);
            *idx += 1;
        }

        if compressed.is_empty() {
            return Err(CliError::fail("truncated binary patch"));
        }

        let inflated = inflate_zlib(&compressed, Some(expected_len))
            .map_err(|e| CliError::fail(format!("corrupt binary patch: {}", e)))?;
        if inflated.len() != expected_len {
            return Err(CliError::fail(format!(
                "binary patch inflated size mismatch: expected {}, got {}",
                expected_len,
                inflated.len()
            )));
        }

        let frag = if is_literal {
            BinaryFragment::Literal {
                expected_len,
                data: inflated,
            }
        } else {
            BinaryFragment::Delta {
                expected_len,
                delta: inflated,
            }
        };
        if slot == 0 {
            data.forward = Some(frag);
        } else {
            data.reverse = Some(frag);
        }
        slot += 1;
    }

    if data.forward.is_none() {
        return Err(CliError::fail("corrupt binary patch: missing payload"));
    }

    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weird_traditional_and_svn_headers() {
        // Tab inside filename + timestamp
        let p = b"--- post\timage.txt.orig\t2010-08-18 20:13:31.616002255 -0500\n\
                  +++ post\timage.txt\t2010-08-18 20:13:31.616002255 -0500\n\
                  @@ -1 +1 @@\n-pre\n+post\n";
        let parsed = parse_patch_stream(p, ParsePatchOpts::default()).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].new_path.as_deref(), Some(&b"post\timage.txt"[..]));

        // Whitespace-damaged header with colon in timezone
        let p2 = b"--- linux-vanilla/post image.txt 1969-12-31 16:00:00 -08:00\n\
                   +++ linux-new/post image.txt 2005-04-12 02:14:06 -07:00\n\
                   @@ -0,0 +1 @@\n+postimage\n";
        let parsed2 = parse_patch_stream(p2, ParsePatchOpts::default()).unwrap();
        assert_eq!(
            parsed2[0].new_path.as_deref(),
            Some(&b"linux-new/post image.txt"[..])
        );

        // Subversion diff with single-path `diff --git` and `@@ +1 0,0 @@`
        let svn = b"Index: Makefile\n===\ndiff --git a/branches/Makefile\n\
                    deleted file mode 100644\n\
                    --- a/branches/Makefile\t(revision 13)\n\
                    +++ /dev/null\t(nonexistent)\n\
                    @@ +1 0,0 @@\n-\n";
        let parsed_svn = parse_patch_stream(
            svn,
            ParsePatchOpts {
                strip: 2,
                p_value_known: true,
                recount: false,
            },
        )
        .unwrap();
        assert_eq!(parsed_svn.len(), 1);
        assert!(parsed_svn[0].is_delete);
        assert_eq!(
            parsed_svn[0].old_path.as_deref(),
            Some(&b"a/branches/Makefile"[..])
        );
        assert!(parsed_svn[0].new_path.is_none());
        assert!(parsed_svn[0].hunks.is_empty());
    }

    #[test]
    fn noop_hunk_rejected_without_recount_and_allowed_with_recount() {
        let p = b"diff --get a/1 b/1\nindex 6696ea4..606eddd 100644\n--- a/1\n+++ b/1\n@@ -1,1 +1,1 @@\n 1\n";
        assert!(parse_patch_stream(p, ParsePatchOpts::default()).is_err());
        let ok = parse_patch_stream(
            p,
            ParsePatchOpts {
                recount: true,
                ..ParsePatchOpts::default()
            },
        )
        .unwrap();
        assert_eq!(ok.len(), 1);
    }

    #[test]
    fn invalid_header_combinations_rejected() {
        let create_copy = b"diff --git a/1 b/2\nnew file mode 100644\ncopy from 1\ncopy to 2\n";
        assert!(parse_patch_stream(create_copy, ParsePatchOpts::default()).is_err());

        let create_rename =
            b"diff --git a/1 b/2\nnew file mode 100644\nrename from 1\nrename to 2\n";
        assert!(parse_patch_stream(create_rename, ParsePatchOpts::default()).is_err());
    }

    #[test]
    fn strict_octal_mode_validation() {
        let bogus_old = b"diff --git a/f b/f\nold mode 100888\nnew mode 100755\n";
        let err = parse_patch_stream(bogus_old, ParsePatchOpts::default()).unwrap_err();
        assert!(
            err.message.contains("invalid mode on line 2"),
            "unexpected error: {}",
            err.message
        );

        let empty_new = b"diff --git a/f b/f\nnew file mode \n";
        let err = parse_patch_stream(empty_new, ParsePatchOpts::default()).unwrap_err();
        assert!(
            err.message.contains("invalid mode on line 2"),
            "unexpected error: {}",
            err.message
        );

        let bogus_del = b"diff --git a/f b/f\ndeleted file mode abc\n";
        let err = parse_patch_stream(bogus_del, ParsePatchOpts::default()).unwrap_err();
        assert!(
            err.message.contains("invalid mode on line 2"),
            "unexpected error: {}",
            err.message
        );
    }

    #[test]
    fn gnu_epoch_timestamp_creation_and_deletion() {
        // Epoch on `---` marks file creation (`old_path == None`)
        let create_patch = b"--- a/new.txt\t1970-01-01 00:00:00.000000000 +0000\n\
                             +++ b/new.txt\t2024-01-02 03:04:05.000000000 +0000\n\
                             @@ -0,0 +1 @@\n+hello\n";
        let parsed = parse_patch_stream(create_patch, ParsePatchOpts::default()).unwrap();
        assert_eq!(parsed.len(), 1);
        assert!(parsed[0].old_path.is_none());
        assert_eq!(parsed[0].new_path.as_deref(), Some(&b"b/new.txt"[..]));

        // Non-UTC timezone equivalent to Unix epoch (`t == 0`) on `+++` marks deletion
        let del_patch = b"--- a/old.txt\t2024-01-02 03:04:05.000000000 +0000\n\
                          +++ b/old.txt\t1969-12-31 19:00:00.000000000 -0500\n\
                          @@ -1 +0,0 @@\n-bye\n";
        let parsed_del = parse_patch_stream(del_patch, ParsePatchOpts::default()).unwrap();
        assert_eq!(parsed_del.len(), 1);
        assert_eq!(parsed_del[0].old_path.as_deref(), Some(&b"a/old.txt"[..]));
        assert!(parsed_del[0].new_path.is_none());
    }

    #[test]
    fn header_filename_consistency_matches_git() {
        // `sed 's|\([ab]\)/file|\1/target|'` (without /g) produces `diff --git a/target b/file`
        // with `--- a/target` / `+++ b/target`: upstream git accepts it and uses `---`/`+++`.
        let sed_patch = b"diff --git a/target b/file\n\
                          index e69de29..1111111 100644\n\
                          --- a/target\n\
                          +++ b/target\n\
                          @@ -0,0 +1 @@\n\
                          +hi\n";
        let parsed = parse_patch_stream(sed_patch, ParsePatchOpts::default()).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].old_path.as_deref(), Some(&b"a/target"[..]));
        assert_eq!(parsed[0].new_path.as_deref(), Some(&b"b/target"[..]));

        // `new file mode` + matching `diff --git a/f b/f` enforces `+++` consistency.
        let bad_new = b"diff --git a/f b/f\n\
                        new file mode 100644\n\
                        --- /dev/null\n\
                        +++ b/f-blah\n\
                        @@ -0,0 +1 @@\n\
                        +1\n";
        let err = parse_patch_stream(bad_new, ParsePatchOpts::default()).unwrap_err();
        assert!(err.message.contains("inconsistent new filename"));

        // `deleted file mode` + matching `diff --git a/f b/f` enforces `---` consistency.
        let bad_del = b"diff --git a/f b/f\n\
                        deleted file mode 100644\n\
                        --- a/f-blah\n\
                        +++ /dev/null\n\
                        @@ -1 +0,0 @@\n\
                        -1\n";
        let err = parse_patch_stream(bad_del, ParsePatchOpts::default()).unwrap_err();
        assert!(err.message.contains("inconsistent old filename"));

        // `rename from`/`rename to` enforce `---`/`+++` consistency.
        let bad_ren = b"diff --git a/a b/b\n\
                        rename from a\n\
                        rename to b\n\
                        --- a/x\n\
                        +++ b/b\n\
                        @@ -1 +1 @@\n\
                        -1\n\
                        +2\n";
        let err = parse_patch_stream(bad_ren, ParsePatchOpts::default()).unwrap_err();
        assert!(err.message.contains("inconsistent old filename"));
    }
}
