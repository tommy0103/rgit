//! Diff output formatters (`--patch`, `--raw`, `--stat`, `--numstat`, `--shortstat`,
//! `--dirstat`, `--summary`, `--name-only`, `--name-status`, `--check`, `--binary`, ANSI colors,
//! and whitespace error analysis).
//!
//! Extracted from `cmd::diff` to keep all `DiffFile` rendering formats, `DiffColors`, base85
//! binary patch encoding, whitespace rule checking, and Git 2.39.5 `--dirstat` directory damage
//! aggregation in one focused formatting module consumed by `cmd::diff` and `cmd::diff_word`.

use crate::cli_util::{abbrev_oid, quote_path, CliError};
use crate::cmd::diff_algo::{compute_blob_hunks, split_raw_lines};
use crate::cmd::diff_opts::{
    is_gitlink_mode, is_tree_mode, DiffCliOpts, DiffExtra, DirstatOpts, ExternalDiffContext,
    ExternalNewSide, WordDiffMode,
};
use crate::cmd::diff_userdiff::{
    resolve_funcname_matcher, resolve_word_regex, FuncnameMatcher, PosixRegex,
};
use crate::cmd::diff_word::emit_word_diff_hunk;
use rgit_hash_zlib::{deflate_zlib, CompressionLevel};
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, AttributeValue, Config};
use rgit_revwalk_diff::{
    format_numstat, format_rename_path, format_shortstat, format_stat_width, is_binary_blob,
    DiffFile, DiffStatus, Hunk, Line, LineKind,
};
use rgit_transport::{ProgramEnv, ProgramIo};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Formatting & Rendering (`render_diff_files`, `render_tree_diff`, `render_commit_diff`)
// ---------------------------------------------------------------------------

/// Git's RFC 1924-style base85 alphabet used by `GIT binary patch`.
const BASE85_ALPHABET: &[u8; 85] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~";

/// Encodes `data` into Git's `GIT binary patch` base85 lines (up to 52 raw bytes per line).
fn encode_git_base85_lines(data: &[u8], out: &mut Vec<u8>) {
    for chunk in data.chunks(52) {
        let len = chunk.len();
        let len_char = if len <= 26 {
            b'A' + (len as u8) - 1
        } else {
            b'a' + (len as u8) - 27
        };
        out.push(len_char);
        let mut i = 0;
        while i < len {
            let b0 = chunk[i] as u32;
            let b1 = *chunk.get(i + 1).unwrap_or(&0) as u32;
            let b2 = *chunk.get(i + 2).unwrap_or(&0) as u32;
            let b3 = *chunk.get(i + 3).unwrap_or(&0) as u32;
            let mut acc = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3;
            let mut buf = [0u8; 5];
            for slot in (0..5).rev() {
                buf[slot] = BASE85_ALPHABET[(acc % 85) as usize];
                acc /= 85;
            }
            out.extend_from_slice(&buf);
            i += 4;
        }
        out.push(b'\n');
    }
}

/// Emits one `literal <size>` zlib+base85 hunk for `GIT binary patch`.
fn emit_binary_literal_hunk(data: &[u8], out: &mut Vec<u8>) -> Result<(), CliError> {
    let compressed = deflate_zlib(data, CompressionLevel::Default)
        .map_err(|e| CliError::fatal(format!("binary deflate failed: {}", e)))?;
    out.extend_from_slice(format!("literal {}\n", data.len()).as_bytes());
    encode_git_base85_lines(&compressed, out);
    out.push(b'\n');
    Ok(())
}

fn git_print_sha1_ellipsis() -> bool {
    std::env::var("GIT_PRINT_SHA1_ELLIPSIS")
        .map(|v| v.eq_ignore_ascii_case("yes"))
        .unwrap_or(false)
}

/// Formats an OID for diff headers (`index a..b`) or `--raw`, honouring `--full-index`,
/// `--no-abbrev`, `--abbrev=<n>`, `GIT_PRINT_SHA1_ELLIPSIS=yes`, and ODB unique abbreviation.
pub(crate) fn format_oid_for_diff(
    id: Option<&ObjectId>,
    odb: Option<&Odb>,
    config: Option<&Config>,
    opts: &DiffCliOpts,
    is_raw: bool,
) -> String {
    format_oid_for_diff_inner(id, odb, config, opts, is_raw, git_print_sha1_ellipsis())
}

fn format_oid_for_diff_inner(
    id: Option<&ObjectId>,
    odb: Option<&Odb>,
    config: Option<&Config>,
    opts: &DiffCliOpts,
    is_raw: bool,
    print_ellipsis: bool,
) -> String {
    let full_len = if opts.full_index {
        true
    } else if opts.no_abbrev {
        true
    } else if is_raw && opts.plumbing && opts.abbrev.is_none() {
        true
    } else {
        false
    };

    let mut out = match id {
        None => {
            if full_len {
                return "0".repeat(40);
            }
            let n = opts.abbrev.unwrap_or_else(|| {
                config
                    .and_then(|c| c.get("core.abbrev"))
                    .and_then(|v| {
                        let l = v.trim().to_ascii_lowercase();
                        if l == "no" || l == "false" {
                            Some(40)
                        } else {
                            l.parse::<usize>().ok().map(|x| x.clamp(4, 40))
                        }
                    })
                    .unwrap_or(7)
            });
            "0".repeat(n.min(40))
        }
        Some(oid) => {
            if full_len {
                return oid.to_hex();
            }
            if let (Some(odb), Some(cfg)) = (odb, config) {
                abbrev_oid(odb, cfg, oid, opts.abbrev)
            } else {
                let n = opts
                    .abbrev
                    .unwrap_or_else(|| {
                        config
                            .and_then(|c| c.get("core.abbrev"))
                            .and_then(|v| {
                                let l = v.trim().to_ascii_lowercase();
                                if l == "no" || l == "false" {
                                    Some(40)
                                } else {
                                    l.parse::<usize>().ok().map(|x| x.clamp(4, 40))
                                }
                            })
                            .unwrap_or(7)
                    })
                    .min(40);
                oid.to_hex()[..n].to_string()
            }
        }
    };
    if is_raw && !full_len && out.len() < 40 && print_ellipsis {
        out.push_str("...");
    }
    out
}

pub(crate) fn fmt_path(path: &[u8], opts: &DiffCliOpts) -> String {
    if opts.nul_terminated {
        String::from_utf8_lossy(path).into_owned()
    } else {
        quote_path(path, opts.quote_non_ascii)
    }
}

fn fmt_prefixed_path(prefix: &str, path: &[u8], opts: &DiffCliOpts) -> String {
    let mut full = Vec::with_capacity(prefix.len() + path.len());
    full.extend_from_slice(prefix.as_bytes());
    full.extend_from_slice(path);
    quote_path(&full, opts.quote_non_ascii)
}

pub(crate) fn fmt_header_prefixed_path(prefix: &str, path: &[u8], opts: &DiffCliOpts) -> String {
    let mut full = Vec::with_capacity(prefix.len() + path.len());
    full.extend_from_slice(prefix.as_bytes());
    full.extend_from_slice(path);
    let quoted = quote_path(&full, opts.quote_non_ascii);
    if !quoted.starts_with('"') && full.contains(&b' ') {
        format!("{}\t", quoted)
    } else {
        quoted
    }
}

fn count_file_ins_del(f: &DiffFile) -> (usize, usize) {
    let mut ins = 0usize;
    let mut del = 0usize;
    for h in &f.hunks {
        for l in &h.lines {
            match l.kind {
                LineKind::Added => ins += 1,
                LineKind::Removed => del += 1,
                LineKind::Context => {}
            }
        }
    }
    (ins, del)
}

pub(crate) fn write_line_prefixed(out: &mut dyn Write, line_prefix: &str, data: &[u8]) -> Result<(), CliError> {
    if line_prefix.is_empty() {
        out.write_all(data)?;
        return Ok(());
    }
    let lp = line_prefix.as_bytes();
    let mut start = 0;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            out.write_all(lp)?;
            out.write_all(&data[start..=i])?;
            start = i + 1;
        }
    }
    if start < data.len() {
        out.write_all(lp)?;
        out.write_all(&data[start..])?;
    }
    Ok(())
}

/// Renders a list of [`DiffFile`]s into `out` according to `opts`.
///
/// Returns `Ok(true)` if any difference was present (or `Err(CliError::silent(2))` if `--check`
/// found whitespace errors).
pub fn render_diff_files(
    files: &[DiffFile],
    odb: Option<&Odb>,
    config: Option<&Config>,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    let extra = DiffExtra::default();
    render_diff_files_internal(files, odb, config, &extra, opts, !opts.plumbing, out)
}

fn is_ignored_empty_modification(f: &DiffFile, extra: &DiffExtra, opts: &DiffCliOpts) -> bool {
    if !opts.has_hunk_ignore() {
        return false;
    }
    let old_p = f
        .old_path
        .as_deref()
        .or(f.new_path.as_deref())
        .unwrap_or(b"");
    let new_p = f
        .new_path
        .as_deref()
        .or(f.old_path.as_deref())
        .unwrap_or(b"");
    f.status == DiffStatus::Modified
        && !f.binary
        && f.hunks.is_empty()
        && f.old_mode == f.new_mode
        && !extra.broken_rewrites.contains_key(new_p)
        && !extra.remerge_headers.contains_key(old_p)
}

pub(crate) fn render_diff_files_internal(
    files: &[DiffFile],
    odb: Option<&Odb>,
    config: Option<&Config>,
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    default_patch: bool,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    let (show_patch, show_raw) = opts.effective_formats(default_patch);
    let has_diff = if opts.has_hunk_ignore() && (opts.quiet || show_patch || opts.exit_code) {
        files.iter().any(|f| {
            f.status != DiffStatus::Modified
                || f.old_mode != f.new_mode
                || f.binary
                || !f.hunks.is_empty()
        })
    } else {
        !files.is_empty()
    };

    if opts.quiet {
        return Ok(has_diff);
    }

    if opts.check {
        let errs = run_whitespace_check(files, odb, config, extra, opts, out)?;
        if errs > 0 {
            let code = if opts.exit_code && has_diff { 3 } else { 2 };
            return Err(CliError::silent(code));
        }
        return Ok(has_diff);
    }

    let mut emitted_pre_patch = false;
    let filtered_stat_owned;
    let stat_files: &[DiffFile] = if opts.has_hunk_ignore()
        && (opts.numstat || opts.stat || opts.shortstat)
    {
        filtered_stat_owned = files
            .iter()
            .filter(|f| !is_ignored_empty_modification(f, extra, opts))
            .cloned()
            .collect::<Vec<_>>();
        &filtered_stat_owned
    } else {
        files
    };

    if show_raw {
        emit_raw(files, odb, config, extra, opts, out)?;
        emitted_pre_patch = !files.is_empty();
    }

    if opts.name_only {
        emit_name_only(files, opts, out)?;
        emitted_pre_patch = !files.is_empty();
    }

    if opts.name_status {
        emit_name_status(files, opts, out)?;
        emitted_pre_patch = !files.is_empty();
    }

    if opts.numstat {
        emit_numstat(stat_files, opts, out)?;
        emitted_pre_patch = !stat_files.is_empty();
    }

    if opts.stat {
        emit_stat(stat_files, odb, extra, opts, out)?;
        emitted_pre_patch = !stat_files.is_empty();
    }

    if let Some(ds) = opts.dirstat {
        emit_dirstat(files, odb, extra, ds, opts, out)?;
        emitted_pre_patch = !files.is_empty();
    }

    if opts.shortstat && !opts.stat {
        let s = format_shortstat(stat_files);
        if !s.is_empty() {
            write_line_prefixed(out, &opts.line_prefix, s.as_bytes())?;
            emitted_pre_patch = true;
        }
    }

    if opts.summary {
        emit_summary(files, extra, opts, out)?;
        emitted_pre_patch = !files.is_empty();
    }

    if show_patch && !files.is_empty() {
        let any_patch = files
            .iter()
            .any(|f| !is_ignored_empty_modification(f, extra, opts));
        if any_patch {
            if emitted_pre_patch {
                write_line_prefixed(out, &opts.line_prefix, b"\n")?;
            }
            if let Some(ctx) = extra.external_diff.as_ref() {
                if let Some(command) = external_diff_command(config) {
                    run_external_diffs(&command, files, odb, extra, opts, ctx, out)?;
                    return Ok(has_diff);
                }
            }
            emit_patch(files, odb, config, extra, opts, out)?;
        }
    }

    Ok(has_diff)
}

// ---------------------------------------------------------------------------
// `GIT_EXTERNAL_DIFF` / `diff.external`
// ---------------------------------------------------------------------------

/// Repository-configured external diff command (`GIT_EXTERNAL_DIFF` wins over `diff.external`).
fn external_diff_command(config: Option<&Config>) -> Option<String> {
    match std::env::var("GIT_EXTERNAL_DIFF") {
        Ok(cmd) if !cmd.is_empty() => return Some(cmd),
        _ => {}
    }
    config
        .and_then(|c| c.get("diff.external"))
        .filter(|cmd| !cmd.is_empty())
}

/// Temporary directory holding legacy-side blobs for an external diff run.
struct ExternalDiffTempDir {
    path: PathBuf,
}

impl ExternalDiffTempDir {
    fn new() -> Result<Self, CliError> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rgit-external-diff-{}-{}",
            std::process::id(),
            seq
        ));
        std::fs::create_dir_all(&path).map_err(CliError::from)?;
        Ok(Self { path })
    }

    fn write(&self, seq: usize, hint: &[u8], data: &[u8]) -> Result<PathBuf, CliError> {
        let hint = String::from_utf8_lossy(hint);
        let base = Path::new(hint.as_ref())
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("blob");
        let path = self.path.join(format!("{}-{}", seq, base));
        std::fs::write(&path, data).map_err(CliError::from)?;
        Ok(path)
    }
}

impl Drop for ExternalDiffTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn external_mode(mode: Option<u32>) -> String {
    match mode {
        Some(m) if (m & 0o170000) != 0 => format!("{:06o}", m),
        _ => ".".to_string(),
    }
}

fn external_zero_hex() -> String {
    "0".repeat(40)
}

fn external_id_hex(id: Option<&ObjectId>) -> String {
    id.map(|oid| oid.to_hex()).unwrap_or_else(|| ".".to_string())
}

fn external_worktree_path(ctx: &ExternalDiffContext, display: &[u8]) -> String {
    let display = String::from_utf8_lossy(display);
    if ctx.relative_prefix.is_empty() {
        display.into_owned()
    } else {
        format!(
            "{}/{}",
            ctx.relative_prefix.trim_end_matches('/'),
            display.trim_start_matches('/')
        )
    }
}

/// Runs `command` once per file with Git's seven-argument external-diff contract:
/// `path old-file old-hex old-mode new-file new-hex new-mode`.
fn run_external_diffs(
    command: &str,
    files: &[DiffFile],
    odb: Option<&Odb>,
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    ctx: &ExternalDiffContext,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let pending: Vec<&DiffFile> = files
        .iter()
        .filter(|f| !is_ignored_empty_modification(f, extra, opts))
        .filter(|f| !is_tree_mode(f.old_mode) && !is_tree_mode(f.new_mode))
        .collect();
    let total = pending.len();
    if total == 0 {
        return Ok(());
    }
    let tmp = ExternalDiffTempDir::new()?;

    for (idx, f) in pending.iter().enumerate() {
        let old_display = f.old_path.as_deref().unwrap_or(b"");
        let new_display = f.new_path.as_deref().unwrap_or(b"");
        let path_bytes = if f.status == DiffStatus::Deleted || new_display.is_empty() {
            old_display
        } else {
            new_display
        };
        let path = String::from_utf8_lossy(path_bytes).into_owned();

        let old_missing = f.status == DiffStatus::Added
            || f.old_id.is_none()
            || old_display.is_empty()
            || old_display == b"/dev/null";
        let new_missing = f.status == DiffStatus::Deleted
            || f.new_id.is_none()
            || new_display.is_empty()
            || new_display == b"/dev/null";

        let (old_file, old_hex, old_mode) = if ctx.no_index {
            if old_missing {
                ("/dev/null".to_string(), ".".to_string(), ".".to_string())
            } else {
                (
                    String::from_utf8_lossy(old_display).into_owned(),
                    external_zero_hex(),
                    external_mode(f.old_mode),
                )
            }
        } else if old_missing {
            ("/dev/null".to_string(), ".".to_string(), ".".to_string())
        } else {
            let data = extra
                .read_payload(odb, f.old_mode, f.old_id.as_ref())
                .unwrap_or_default();
            let file = tmp.write(idx * 2, old_display, &data)?;
            (
                file.to_string_lossy().into_owned(),
                external_id_hex(f.old_id.as_ref()),
                external_mode(f.old_mode),
            )
        };

        let (new_file, new_hex, new_mode) = if ctx.no_index {
            if new_missing {
                ("/dev/null".to_string(), ".".to_string(), ".".to_string())
            } else {
                (
                    String::from_utf8_lossy(new_display).into_owned(),
                    external_zero_hex(),
                    external_mode(f.new_mode),
                )
            }
        } else if new_missing {
            ("/dev/null".to_string(), ".".to_string(), ".".to_string())
        } else {
            match ctx.new_side {
                ExternalNewSide::Worktree => (
                    external_worktree_path(ctx, new_display),
                    external_zero_hex(),
                    external_mode(f.new_mode),
                ),
                ExternalNewSide::Odb => {
                    let data = extra
                        .read_payload(odb, f.new_mode, f.new_id.as_ref())
                        .unwrap_or_default();
                    let file = tmp.write(idx * 2 + 1, new_display, &data)?;
                    (
                        file.to_string_lossy().into_owned(),
                        external_id_hex(f.new_id.as_ref()),
                        external_mode(f.new_mode),
                    )
                }
            }
        };

        let mut env = ProgramEnv::default();
        env.with("GIT_PREFIX", ctx.prefix.clone());
        env.with("GIT_DIFF_PATH_COUNTER", (idx + 1).to_string());
        env.with("GIT_DIFF_PATH_TOTAL", total.to_string());
        let args = vec![
            path.clone(),
            old_file,
            old_hex,
            old_mode,
            new_file,
            new_hex,
            new_mode,
        ];
        let (code, stdout) = crate::cmd::exec::run_shell_line_capture(
            command,
            &args,
            Some(&ctx.cwd),
            &env,
            ProgramIo::INHERIT,
        )?;
        out.write_all(&stdout)?;
        if code != 0 {
            return Err(CliError::fatal(format!(
                "external diff died, stopping at {}",
                path
            )));
        }
    }
    Ok(())
}

fn emit_raw(
    files: &[DiffFile],
    odb: Option<&Odb>,
    config: Option<&Config>,
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let mut buf = Vec::new();
    let sep = if opts.nul_terminated { '\0' } else { '\t' };
    let eol = if opts.nul_terminated { '\0' } else { '\n' };

    for f in files {
        let old_mode = f.old_mode.unwrap_or(0);
        let new_mode = f.new_mode.unwrap_or(0);
        let raw_old_id = if extra.no_index {
            None
        } else {
            f.old_id.as_ref()
        };
        let old_hex = format_oid_for_diff(raw_old_id, odb, config, opts, true);
        let p_key = f
            .new_path
            .as_deref()
            .or(f.old_path.as_deref())
            .unwrap_or(b"");
        let raw_new_id = if extra.no_index || extra.dirty_worktree_new.contains(p_key) {
            None
        } else {
            f.new_id.as_ref()
        };
        let new_hex = format_oid_for_diff(raw_new_id, odb, config, opts, true);

        match f.status {
            DiffStatus::Renamed => {
                let sim = f.similarity.unwrap_or(100);
                let op = fmt_path(f.old_path.as_deref().unwrap_or(b""), opts);
                let np = fmt_path(f.new_path.as_deref().unwrap_or(b""), opts);
                buf.extend_from_slice(
                    format!(
                        ":{:06o} {:06o} {} {} R{:03}{}{}{}{}",
                        old_mode, new_mode, old_hex, new_hex, sim, sep, op, sep, np
                    )
                    .as_bytes(),
                );
                buf.push(eol as u8);
            }
            DiffStatus::Copied => {
                let sim = f.similarity.unwrap_or(100);
                let op = fmt_path(f.old_path.as_deref().unwrap_or(b""), opts);
                let np = fmt_path(f.new_path.as_deref().unwrap_or(b""), opts);
                buf.extend_from_slice(
                    format!(
                        ":{:06o} {:06o} {} {} C{:03}{}{}{}{}",
                        old_mode, new_mode, old_hex, new_hex, sim, sep, op, sep, np
                    )
                    .as_bytes(),
                );
                buf.push(eol as u8);
            }
            other => {
                let status_str = if let Some(&dissim) = extra.broken_rewrites.get(p_key) {
                    let letter = if other == DiffStatus::TypeChanged {
                        'T'
                    } else {
                        'M'
                    };
                    format!("{}{:03}", letter, dissim)
                } else {
                    match other {
                        DiffStatus::Added => "A".to_string(),
                        DiffStatus::Deleted => "D".to_string(),
                        DiffStatus::Modified => "M".to_string(),
                        DiffStatus::TypeChanged => "T".to_string(),
                        DiffStatus::Unmerged => "U".to_string(),
                        DiffStatus::Renamed | DiffStatus::Copied => unreachable!(),
                    }
                };
                let p = fmt_path(p_key, opts);
                buf.extend_from_slice(
                    format!(
                        ":{:06o} {:06o} {} {} {}{}{}",
                        old_mode, new_mode, old_hex, new_hex, status_str, sep, p
                    )
                    .as_bytes(),
                );
                buf.push(eol as u8);
            }
        }
    }
    write_line_prefixed(out, &opts.line_prefix, &buf)
}

fn emit_name_only(files: &[DiffFile], opts: &DiffCliOpts, out: &mut dyn Write) -> Result<(), CliError> {
    let mut buf = Vec::new();
    let eol = if opts.nul_terminated { b'\0' } else { b'\n' };
    for f in files {
        let p = f
            .new_path
            .as_deref()
            .or(f.old_path.as_deref())
            .unwrap_or(b"");
        buf.extend_from_slice(fmt_path(p, opts).as_bytes());
        buf.push(eol);
    }
    write_line_prefixed(out, &opts.line_prefix, &buf)
}

fn emit_name_status(files: &[DiffFile], opts: &DiffCliOpts, out: &mut dyn Write) -> Result<(), CliError> {
    let mut buf = Vec::new();
    let sep = if opts.nul_terminated { '\0' } else { '\t' };
    let eol = if opts.nul_terminated { '\0' } else { '\n' };
    for f in files {
        match f.status {
            DiffStatus::Renamed => {
                let sim = f.similarity.unwrap_or(100);
                let op = fmt_path(f.old_path.as_deref().unwrap_or(b""), opts);
                let np = fmt_path(f.new_path.as_deref().unwrap_or(b""), opts);
                buf.extend_from_slice(format!("R{:03}{}{}{}{}", sim, sep, op, sep, np).as_bytes());
                buf.push(eol as u8);
            }
            DiffStatus::Copied => {
                let sim = f.similarity.unwrap_or(100);
                let op = fmt_path(f.old_path.as_deref().unwrap_or(b""), opts);
                let np = fmt_path(f.new_path.as_deref().unwrap_or(b""), opts);
                buf.extend_from_slice(format!("C{:03}{}{}{}{}", sim, sep, op, sep, np).as_bytes());
                buf.push(eol as u8);
            }
            other => {
                let code = match other {
                    DiffStatus::Added => 'A',
                    DiffStatus::Deleted => 'D',
                    DiffStatus::Modified => 'M',
                    DiffStatus::TypeChanged => 'T',
                    DiffStatus::Unmerged => 'U',
                    DiffStatus::Renamed | DiffStatus::Copied => unreachable!(),
                };
                let status_str = match (other, f.similarity) {
                    (DiffStatus::Modified | DiffStatus::TypeChanged, Some(score)) => {
                        format!("{}{:03}", code, score)
                    }
                    _ => code.to_string(),
                };
                let p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                buf.extend_from_slice(
                    format!("{}{}{}", status_str, sep, fmt_path(p, opts)).as_bytes(),
                );
                buf.push(eol as u8);
            }
        }
    }
    write_line_prefixed(out, &opts.line_prefix, &buf)
}

fn emit_numstat(files: &[DiffFile], opts: &DiffCliOpts, out: &mut dyn Write) -> Result<(), CliError> {
    let any_pair_rename = files.iter().any(|f| {
        matches!(f.status, DiffStatus::Renamed | DiffStatus::Copied)
            || (f.old_path.is_some() && f.new_path.is_some() && f.old_path != f.new_path)
    });
    if !opts.nul_terminated && opts.quote_non_ascii && !any_pair_rename {
        let s = format_numstat(files);
        return write_line_prefixed(out, &opts.line_prefix, s.as_bytes());
    }
    let mut buf = Vec::new();
    for f in files {
        let counts = if f.binary {
            "-\t-".to_string()
        } else if f.status == DiffStatus::Unmerged {
            "0\t0".to_string()
        } else {
            let (ins, del) = count_file_ins_del(f);
            format!("{}\t{}", ins, del)
        };
        let is_pair = matches!(f.status, DiffStatus::Renamed | DiffStatus::Copied)
            || (f.old_path.is_some() && f.new_path.is_some() && f.old_path != f.new_path);
        if opts.nul_terminated {
            if is_pair {
                let op = String::from_utf8_lossy(f.old_path.as_deref().unwrap_or(b""));
                let np = String::from_utf8_lossy(f.new_path.as_deref().unwrap_or(b""));
                buf.extend_from_slice(format!("{}\t\0{}\0{}\0", counts, op, np).as_bytes());
            } else {
                let p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                buf.extend_from_slice(
                    format!("{}\t{}\0", counts, String::from_utf8_lossy(p)).as_bytes(),
                );
            }
        } else {
            let disp = if is_pair {
                format_rename_path(
                    f.old_path.as_deref().unwrap_or(b""),
                    f.new_path.as_deref().unwrap_or(b""),
                )
            } else {
                let p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                quote_path(p, opts.quote_non_ascii)
            };
            buf.extend_from_slice(format!("{}\t{}\n", counts, disp).as_bytes());
        }
    }
    write_line_prefixed(out, &opts.line_prefix, &buf)
}

fn truncate_stat_name(name: &str, max_w: usize) -> String {
    if crate::cmd::pretty::display_width(name) <= max_w {
        return name.to_string();
    }
    if max_w <= 3 {
        return ".".repeat(max_w);
    }
    let budget = max_w - 3;
    let mut kept_w = 0usize;
    let mut start_byte = name.len();
    for (idx, ch) in name.char_indices().rev() {
        let mut tmp = [0u8; 4];
        let cw = crate::cmd::pretty::display_width(ch.encode_utf8(&mut tmp));
        if kept_w + cw > budget {
            break;
        }
        kept_w += cw;
        start_byte = idx;
    }
    format!("...{}", &name[start_byte..])
}

fn emit_stat(
    files: &[DiffFile],
    odb: Option<&Odb>,
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    if files.is_empty() {
        return Ok(());
    }
    let width = opts.stat_opts.width.unwrap_or(80);
    // Delegate directly to rgit_revwalk_diff::format_stat_width only when no custom stat
    // sub-options, extra-blob binary sizes, or unquoted non-ASCII paths apply.
    let has_extra_bin = !extra.blobs.is_empty() && files.iter().any(|f| f.binary);
    let has_non_ascii = !opts.quote_non_ascii
        || files.iter().any(|f| {
            f.old_path
                .as_deref()
                .map_or(false, |p| p.iter().any(|&b| b >= 0x80))
                || f.new_path
                    .as_deref()
                    .map_or(false, |p| p.iter().any(|&b| b >= 0x80))
        });
    if opts.stat_opts.name_width.is_none()
        && opts.stat_opts.graph_width.is_none()
        && opts.stat_opts.count.is_none()
        && !opts.stat_opts.compact_summary
        && !has_extra_bin
        && !has_non_ascii
    {
        let s = format_stat_width(files, odb, width);
        return write_line_prefixed(out, &opts.line_prefix, s.as_bytes());
    }

    // Extended stat formatter supporting `--stat-count`, `--stat-name-width`,
    // `--stat-graph-width`, `--compact-summary`, UTF-8 display widths, and worktree binary sizes.
    let mut rows = Vec::with_capacity(files.len());
    let mut total_changed = 0usize;
    let mut total_ins = 0usize;
    let mut total_del = 0usize;

    for f in files {
        let mut name = match f.status {
            DiffStatus::Renamed | DiffStatus::Copied => format_rename_path(
                f.old_path.as_deref().unwrap_or(b""),
                f.new_path.as_deref().unwrap_or(b""),
            ),
            _ => {
                let p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                quote_path(p, opts.quote_non_ascii)
            }
        };
        if opts.stat_opts.compact_summary {
            let tag = match f.status {
                DiffStatus::Added => match f.new_mode {
                    Some(0o100755) => " (new +x)",
                    Some(0o120000) => " (new +l)",
                    _ => " (new)",
                },
                DiffStatus::Deleted => " (gone)",
                DiffStatus::Modified => match (f.old_mode, f.new_mode) {
                    (Some(0o100644), Some(0o100755)) => " (mode +x)",
                    (Some(0o100755), Some(0o100644)) => " (mode -x)",
                    _ => "",
                },
                _ => "",
            };
            name.push_str(tag);
        }

        if f.status == DiffStatus::Unmerged {
            rows.push((name, f.status, false, false, 0usize, 0usize, None, None));
            continue;
        }
        total_changed += 1;
        if f.binary {
            let same = f.old_id == f.new_id;
            let os = if same {
                None
            } else if f.old_id.is_none() {
                Some(0)
            } else {
                extra.payload_size(odb, f.old_mode, f.old_id.as_ref())
            };
            let ns = if same {
                None
            } else if f.new_id.is_none() {
                Some(0)
            } else {
                extra.payload_size(odb, f.new_mode, f.new_id.as_ref())
            };
            rows.push((name, f.status, true, same, 0, 0, os, ns));
        } else {
            let (ins, del) = count_file_ins_del(f);
            total_ins += ins;
            total_del += del;
            rows.push((name, f.status, false, f.old_id == f.new_id, ins, del, None, None));
        }
    }

    let display_limit = opts.stat_opts.count.unwrap_or(rows.len());
    let mut max_name = 0usize;
    let mut max_change = 0usize;
    let mut has_binary = false;
    for (name, status, binary, _, ins, del, _, _) in rows.iter().take(display_limit) {
        max_name = max_name.max(crate::cmd::pretty::display_width(name));
        if *status != DiffStatus::Unmerged {
            if *binary {
                has_binary = true;
            } else {
                max_change = max_change.max(ins + del);
            }
        }
    }

    let num_w = max_change.to_string().len().max(if has_binary { 3 } else { 1 });
    let avail = width.saturating_sub(num_w + 6).max(2);
    let name_w = match opts.stat_opts.name_width {
        Some(nw) => max_name.min(nw),
        None => max_name.min(avail.saturating_sub(max_change.min(avail / 2)).max(1)),
    };
    let mut graph_w = avail.saturating_sub(name_w).min(max_change);
    if let Some(gw) = opts.stat_opts.graph_width {
        graph_w = graph_w.min(gw);
    }

    let mut buf = String::new();
    for (idx, (name, status, binary, same, ins, del, os, ns)) in rows.iter().enumerate() {
        if idx >= display_limit {
            break;
        }
        let disp = truncate_stat_name(name, name_w);
        let disp_w = crate::cmd::pretty::display_width(&disp);
        buf.push(' ');
        buf.push_str(&disp);
        for _ in 0..name_w.saturating_sub(disp_w) {
            buf.push(' ');
        }
        buf.push_str(" | ");
        if *status == DiffStatus::Unmerged {
            buf.push_str("Unmerged\n");
            continue;
        }
        if *binary {
            for _ in 0..num_w.saturating_sub(3) {
                buf.push(' ');
            }
            if *same {
                buf.push_str("Bin\n");
            } else if let (Some(o), Some(n)) = (os, ns) {
                buf.push_str(&format!("Bin {} -> {} bytes\n", o, n));
            } else {
                buf.push_str("Bin\n");
            }
            continue;
        }
        let tot = ins + del;
        buf.push_str(&format!("{:>w$}", tot, w = num_w));
        if tot > 0 && graph_w > 0 {
            buf.push(' ');
            let (p, m) = if max_change <= graph_w {
                (*ins, *del)
            } else {
                let scale = |v: usize| -> usize {
                    if v == 0 {
                        0
                    } else {
                        1 + (v * (graph_w - 1)) / max_change
                    }
                };
                let t = scale(tot).max(if *ins > 0 && *del > 0 { 2 } else { 1 });
                if ins < del {
                    let a = scale(*ins);
                    (a, t.saturating_sub(a))
                } else {
                    let d = scale(*del);
                    (t.saturating_sub(d), d)
                }
            };
            for _ in 0..p {
                buf.push('+');
            }
            for _ in 0..m {
                buf.push('-');
            }
        }
        buf.push('\n');
    }
    if rows.len() > display_limit {
        buf.push_str(" ...\n");
    }

    // Summary line matching format_shortstat.
    if total_changed == 1 {
        buf.push_str(" 1 file changed");
    } else {
        buf.push_str(&format!(" {} files changed", total_changed));
    }
    if total_changed > 0 && total_ins == 0 && total_del == 0 {
        buf.push_str(", 0 insertions(+), 0 deletions(-)");
    } else {
        if total_ins == 1 {
            buf.push_str(", 1 insertion(+)");
        } else if total_ins > 1 {
            buf.push_str(&format!(", {} insertions(+)", total_ins));
        }
        if total_del == 1 {
            buf.push_str(", 1 deletion(-)");
        } else if total_del > 1 {
            buf.push_str(&format!(", {} deletions(-)", total_del));
        }
    }
    buf.push('\n');
    write_line_prefixed(out, &opts.line_prefix, buf.as_bytes())
}

/// Prime modulus matching Git's `HASHBASE` in `diffcore-delta.c`.
const DIRSTAT_HASHBASE: u32 = 107_927;

/// Computes Git's `diffcore-delta.c::hash_chars` 64-byte/line chunk multiset over `data`.
fn hash_dirstat_chunks(data: &[u8]) -> HashMap<u32, u64> {
    let mut counts: HashMap<u32, u64> = HashMap::new();
    let mut acc1: u32 = 0;
    let mut acc2: u32 = 0;
    let mut n: u32 = 0;
    let mut i = 0usize;
    let len = data.len();

    while i < len {
        let c = data[i];
        i += 1;
        if c == b'\r' && i < len && data[i] == b'\n' {
            continue;
        }
        let old1 = acc1;
        acc1 = (acc1 << 7) ^ (acc2 >> 25);
        acc2 = (acc2 << 7) ^ (old1 >> 25);
        acc1 = acc1.wrapping_add(c as u32);
        n += 1;
        if n < 64 && c != b'\n' {
            continue;
        }
        let h = acc1.wrapping_add(acc2.wrapping_mul(0x61)) % DIRSTAT_HASHBASE;
        *counts.entry(h).or_insert(0) += n as u64;
        acc1 = 0;
        acc2 = 0;
        n = 0;
    }

    counts
}

/// Computes Git 2.39.5's `diffcore_count_changes` byte damage (`src_removed + literal_added`)
/// between two differing blob payloads, clamping pure line-rearrangements to a minimum of `1`.
fn dirstat_count_changes(src: &[u8], dst: &[u8]) -> u64 {
    let src_map = hash_dirstat_chunks(src);
    let dst_map = hash_dirstat_chunks(dst);
    let mut src_copied: u64 = 0;
    let mut literal_added: u64 = 0;

    for (&h, &d) in &dst_map {
        let s = src_map.get(&h).copied().unwrap_or(0);
        if s <= d {
            src_copied += s;
            literal_added += d - s;
        } else {
            src_copied += d;
        }
    }

    let src_removed = (src.len() as u64).saturating_sub(src_copied);
    (src_removed + literal_added).max(1)
}

/// Computes byte-level content damage for `f` (used by `--dirstat=changes` and binary fallback
/// under `--dirstat=lines`).
fn dirstat_byte_damage(f: &DiffFile, odb: Option<&Odb>, extra: &DiffExtra) -> u64 {
    match f.status {
        DiffStatus::Added => {
            if let Some(new_b) = extra.read_payload(odb, f.new_mode, f.new_id.as_ref()) {
                return (new_b.len() as u64).max(1);
            }
        }
        DiffStatus::Deleted => {
            if let Some(old_b) = extra.read_payload(odb, f.old_mode, f.old_id.as_ref()) {
                return (old_b.len() as u64).max(1);
            }
        }
        DiffStatus::Unmerged => return 0,
        _ => {
            if let (Some(old_b), Some(new_b)) = (
                extra.read_payload(odb, f.old_mode, f.old_id.as_ref()),
                extra.read_payload(odb, f.new_mode, f.new_id.as_ref()),
            ) {
                if old_b == new_b {
                    return 0;
                }
                return dirstat_count_changes(&old_b, &new_b);
            }
        }
    }

    // Fallback when blob payloads are unavailable (e.g. synthetic DiffFile without ODB).
    let mut bytes = 0u64;
    for h in &f.hunks {
        for l in &h.lines {
            if matches!(l.kind, LineKind::Added | LineKind::Removed) {
                bytes += (l.content.len() as u64) + 1;
            }
        }
    }
    bytes.max(1)
}

/// Computes per-file dirstat damage matching Git 2.39.5's `show_dirstat`:
/// - Unmerged entries and exact zero-change renames/copies/mode-only edits return `0` and are
///   excluded from totals.
/// - `files` mode returns `1` per changed/added/deleted file.
/// - `lines` mode returns `added + deleted` lines (or `byte_damage.div_ceil(64)` for binaries).
/// - `changes` mode uses `diffcore_count_changes` byte-level line-matching damage.
fn dirstat_file_damage(f: &DiffFile, odb: Option<&Odb>, extra: &DiffExtra, ds: DirstatOpts) -> u64 {
    if f.status == DiffStatus::Unmerged {
        return 0;
    }
    if f.old_id.is_some() && f.old_id == f.new_id {
        return 0;
    }
    if !matches!(f.status, DiffStatus::Added | DiffStatus::Deleted)
        && f.old_id.is_none()
        && f.new_id.is_none()
        && f.hunks.is_empty()
        && !f.binary
    {
        return 0;
    }

    if ds.by_files {
        1
    } else if ds.by_lines {
        if f.binary {
            dirstat_byte_damage(f, odb, extra).div_ceil(64)
        } else {
            let (ins, del) = count_file_ins_del(f);
            (ins + del) as u64
        }
    } else {
        dirstat_byte_damage(f, odb, extra)
    }
}

/// Recursive directory aggregation matching Git 2.39.5's `diff.c::gather_dirstat`.
///
/// Consumes all entries in `entries[*pos..]` sharing prefix `base` (either `b""` for root or
/// ending with `'/'`), recursively emits qualifying subdirectories before their parent, and
/// suppresses redundant single-child parent directories (`sources == 1`).
fn gather_dirstat(
    entries: &[(&[u8], u64)],
    pos: &mut usize,
    base: &[u8],
    total: u64,
    ds: DirstatOpts,
    opts: &DiffCliOpts,
    buf: &mut String,
) -> u64 {
    let mut this_dir: u64 = 0;
    let mut sources: u32 = 0;
    let baselen = base.len();

    while *pos < entries.len() {
        let (name, file_damage) = entries[*pos];
        if name.len() < baselen || &name[..baselen] != base {
            break;
        }
        let rest = &name[baselen..];
        let damage = if let Some(slash) = rest.iter().position(|&b| b == b'/') {
            let new_base = &name[..baselen + slash + 1];
            sources += 1;
            gather_dirstat(entries, pos, new_base, total, ds, opts, buf)
        } else {
            *pos += 1;
            sources += 2;
            file_damage
        };
        this_dir += damage;
    }

    if baselen > 0 && sources != 1 && this_dir > 0 && total > 0 {
        let permille = ((this_dir as u128) * 1000 / (total as u128)) as u64;
        if permille >= ds.permille as u64 {
            let disp = quote_path(base, opts.quote_non_ascii);
            buf.push_str(&format!("{:4}.{}% {}\n", permille / 10, permille % 10, disp));
            if !ds.cumulative {
                return 0;
            }
        }
    }

    this_dir
}

fn emit_dirstat(
    files: &[DiffFile],
    odb: Option<&Odb>,
    extra: &DiffExtra,
    ds: DirstatOpts,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    if files.is_empty() {
        return Ok(());
    }

    let mut entries: Vec<(&[u8], u64)> = Vec::with_capacity(files.len());
    let mut total: u64 = 0;

    for f in files {
        let dmg = dirstat_file_damage(f, odb, extra, ds);
        if dmg == 0 {
            continue;
        }
        let p = f
            .new_path
            .as_deref()
            .or(f.old_path.as_deref())
            .unwrap_or(b"");
        total += dmg;
        entries.push((p, dmg));
    }

    if total == 0 || entries.is_empty() {
        return Ok(());
    }

    entries.sort_by(|a, b| a.0.cmp(b.0));

    let mut buf = String::new();
    let mut pos = 0;
    gather_dirstat(&entries, &mut pos, b"", total, ds, opts, &mut buf);

    write_line_prefixed(out, &opts.line_prefix, buf.as_bytes())
}

fn emit_summary(
    files: &[DiffFile],
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let mut buf = String::new();
    for f in files {
        match f.status {
            DiffStatus::Added => {
                if let Some(m) = f.new_mode {
                    let p = quote_path(
                        f.new_path.as_deref().unwrap_or(b""),
                        opts.quote_non_ascii,
                    );
                    buf.push_str(&format!(" create mode {:06o} {}\n", m, p));
                }
            }
            DiffStatus::Deleted => {
                if let Some(m) = f.old_mode {
                    let p = quote_path(
                        f.old_path.as_deref().unwrap_or(b""),
                        opts.quote_non_ascii,
                    );
                    buf.push_str(&format!(" delete mode {:06o} {}\n", m, p));
                }
            }
            DiffStatus::Renamed => {
                let sim = f.similarity.unwrap_or(100);
                let rp = format_rename_path(
                    f.old_path.as_deref().unwrap_or(b""),
                    f.new_path.as_deref().unwrap_or(b""),
                );
                buf.push_str(&format!(" rename {} ({}%)\n", rp, sim));
                if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                    if om != nm {
                        let p = quote_path(
                            f.new_path.as_deref().unwrap_or(b""),
                            opts.quote_non_ascii,
                        );
                        buf.push_str(&format!(" mode change {:06o} => {:06o} {}\n", om, nm, p));
                    }
                }
            }
            DiffStatus::Copied => {
                let sim = f.similarity.unwrap_or(100);
                let rp = format_rename_path(
                    f.old_path.as_deref().unwrap_or(b""),
                    f.new_path.as_deref().unwrap_or(b""),
                );
                buf.push_str(&format!(" copy {} ({}%)\n", rp, sim));
                if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                    if om != nm {
                        let p = quote_path(
                            f.new_path.as_deref().unwrap_or(b""),
                            opts.quote_non_ascii,
                        );
                        buf.push_str(&format!(" mode change {:06o} => {:06o} {}\n", om, nm, p));
                    }
                }
            }
            DiffStatus::Modified => {
                let p_bytes = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                let p = quote_path(p_bytes, opts.quote_non_ascii);
                if let Some(&dissim) = extra.broken_rewrites.get(p_bytes) {
                    buf.push_str(&format!(" rewrite {} ({}%)\n", p, dissim));
                }
                if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                    if om != nm {
                        buf.push_str(&format!(" mode change {:06o} => {:06o} {}\n", om, nm, p));
                    }
                }
            }
            DiffStatus::TypeChanged => {
                let p = quote_path(
                    f.new_path
                        .as_deref()
                        .or(f.old_path.as_deref())
                        .unwrap_or(b""),
                    opts.quote_non_ascii,
                );
                if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                    buf.push_str(&format!(" mode change {:06o} => {:06o} {}\n", om, nm, p));
                }
            }
            DiffStatus::Unmerged => {}
        }
    }
    write_line_prefixed(out, &opts.line_prefix, buf.as_bytes())
}

#[derive(Clone, Copy, Debug)]
struct WhitespaceRule {
    blank_at_eol: bool,
    space_before_tab: bool,
    indent_with_non_tab: bool,
    tab_in_indent: bool,
    blank_at_eof: bool,
    cr_at_eol: bool,
    tabwidth: usize,
}

impl WhitespaceRule {
    fn default_rule() -> Self {
        WhitespaceRule {
            blank_at_eol: true,
            space_before_tab: true,
            indent_with_non_tab: false,
            tab_in_indent: false,
            blank_at_eof: true,
            cr_at_eol: false,
            tabwidth: 8,
        }
    }

    fn disabled(tabwidth: usize) -> Self {
        WhitespaceRule {
            blank_at_eol: false,
            space_before_tab: false,
            indent_with_non_tab: false,
            tab_in_indent: false,
            blank_at_eof: false,
            cr_at_eol: false,
            tabwidth,
        }
    }

    fn apply_spec(&mut self, spec: &str) {
        for raw in spec.split(',') {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            let (neg, name) = match tok.strip_prefix('-') {
                Some(rest) => (true, rest.trim()),
                None => (false, tok),
            };
            match name {
                "blank-at-eol" => self.blank_at_eol = !neg,
                "trailing-space" | "trailing" | "trail" => {
                    self.blank_at_eol = !neg;
                    self.blank_at_eof = !neg;
                }
                "space-before-tab" | "space" => self.space_before_tab = !neg,
                "indent-with-non-tab" | "indent" => self.indent_with_non_tab = !neg,
                "tab-in-indent" => self.tab_in_indent = !neg,
                "blank-at-eof" => self.blank_at_eof = !neg,
                "cr-at-eol" => self.cr_at_eol = !neg,
                other => {
                    if let Some(tw) = other.strip_prefix("tabwidth=") {
                        if let Ok(n) = tw.trim().parse::<usize>() {
                            if (1..=64).contains(&n) {
                                self.tabwidth = n;
                            }
                        }
                    }
                }
            }
        }
    }

    fn for_path(config: Option<&Config>, attrs: Option<&AttributeStack>, path: &[u8]) -> Self {
        let mut base = Self::default_rule();
        if let Some(spec) = config.and_then(|c| c.get("core.whitespace")) {
            base.apply_spec(&spec);
        }
        if let Some(stack) = attrs {
            match stack.get(path, "whitespace") {
                AttributeValue::Unspecified => {}
                AttributeValue::Unset => return Self::disabled(base.tabwidth),
                AttributeValue::Set => {
                    return WhitespaceRule {
                        blank_at_eol: true,
                        space_before_tab: true,
                        indent_with_non_tab: true,
                        tab_in_indent: false,
                        blank_at_eof: true,
                        cr_at_eol: false,
                        tabwidth: base.tabwidth,
                    };
                }
                AttributeValue::Value(spec) => {
                    let mut r = Self::default_rule();
                    r.tabwidth = base.tabwidth;
                    r.apply_spec(&spec);
                    return r;
                }
            }
        }
        base
    }
}

pub(crate) struct DiffColors {
    pub(crate) meta: String,
    pub(crate) frag: String,
    pub(crate) func: String,
    pub(crate) old: String,
    pub(crate) new: String,
    pub(crate) ws: String,
    pub(crate) reset: &'static str,
}

impl DiffColors {
    pub(crate) fn from_config(config: Option<&Config>) -> Self {
        let get = |k1: &str, k2: &str, default: &str| -> String {
            config
                .and_then(|c| c.get(k1).or_else(|| c.get(k2)))
                .map(|s| parse_git_color(&s))
                .unwrap_or_else(|| default.to_string())
        };
        DiffColors {
            meta: get("color.diff.meta", "diff.color.meta", "\x1b[1m"),
            frag: get("color.diff.frag", "diff.color.frag", "\x1b[36m"),
            func: get("color.diff.func", "diff.color.func", ""),
            old: get("color.diff.old", "diff.color.old", "\x1b[31m"),
            new: get("color.diff.new", "diff.color.new", "\x1b[32m"),
            ws: get("color.diff.whitespace", "diff.color.whitespace", "\x1b[41m"),
            reset: "\x1b[m",
        }
    }
}

fn emit_meta_line(out: &mut Vec<u8>, colors: Option<&DiffColors>, line: &str) {
    if let Some(c) = colors {
        out.extend_from_slice(c.meta.as_bytes());
        out.extend_from_slice(line.as_bytes());
        out.extend_from_slice(c.reset.as_bytes());
        out.push(b'\n');
    } else {
        out.extend_from_slice(line.as_bytes());
        out.push(b'\n');
    }
}

fn parse_git_color(spec: &str) -> String {
    let mut attrs: Vec<&str> = Vec::new();
    let mut fg: Option<u8> = None;
    let mut bg: Option<u8> = None;
    for raw in spec.split_whitespace() {
        let tok = raw.to_ascii_lowercase();
        match tok.as_str() {
            "bold" => attrs.push("1"),
            "dim" => attrs.push("2"),
            "italic" => attrs.push("3"),
            "ul" => attrs.push("4"),
            "blink" => attrs.push("5"),
            "reverse" => attrs.push("7"),
            "strike" => attrs.push("9"),
            "normal" | "reset" => {}
            "black" | "red" | "green" | "yellow" | "blue" | "magenta" | "cyan" | "white" => {
                let code = match tok.as_str() {
                    "black" => 30,
                    "red" => 31,
                    "green" => 32,
                    "yellow" => 33,
                    "blue" => 34,
                    "magenta" => 35,
                    "cyan" => 36,
                    "white" => 37,
                    _ => unreachable!(),
                };
                if fg.is_none() {
                    fg = Some(code);
                } else if bg.is_none() {
                    bg = Some(code + 10);
                }
            }
            _ => {}
        }
    }
    let mut parts: Vec<String> = attrs.into_iter().map(String::from).collect();
    if let Some(c) = fg {
        parts.push(c.to_string());
    }
    if let Some(c) = bg {
        parts.push(c.to_string());
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("\x1b[{}m", parts.join(";"))
    }
}

fn is_blank_line_ws(line: &[u8]) -> bool {
    line.iter().all(|&b| b == b' ' || b == b'\t' || b == b'\r')
}

/// Returns the 0-based index of the first line in the trailing blank-line block at EOF of `bytes`.
/// If there are no trailing blank lines, returns `num_lines`.
fn trailing_blank_eof_start(bytes: &[u8]) -> usize {
    let ls = split_raw_lines(bytes);
    let mut idx = ls.len();
    while idx > 0 && is_blank_line_ws(ls[idx - 1].0) {
        idx -= 1;
    }
    idx
}

/// Checks one added line for whitespace issues under `rule`.
/// Returns `(issue_names, trailing_ws_start, bad_indent_end)`.
fn analyze_line_whitespace(line: &[u8], rule: WhitespaceRule) -> (Vec<&'static str>, usize, usize) {
    let mut issues = Vec::new();
    let len = line.len();
    let effective_len = if rule.cr_at_eol && line.ends_with(b"\r") {
        len - 1
    } else {
        len
    };

    // 1. Trailing whitespace (`blank_at_eol`).
    let mut trailing_start = effective_len;
    if rule.blank_at_eol {
        let mut i = effective_len;
        while i > 0 {
            let b = line[i - 1];
            if b == b' ' || b == b'\t' || (b == b'\r' && !rule.cr_at_eol) {
                i -= 1;
            } else {
                break;
            }
        }
        if i < effective_len {
            trailing_start = i;
            issues.push("trailing whitespace");
        }
    }

    // 2. Leading indentation checks (`space-before-tab`, `indent-with-non-tab`, `tab-in-indent`).
    let mut indent_end = 0;
    while indent_end < trailing_start && (line[indent_end] == b' ' || line[indent_end] == b'\t') {
        indent_end += 1;
    }
    let mut bad_indent_end = 0;
    if indent_end > 0 {
        let mut seen_space = false;
        let mut space_before_tab_found = false;
        let mut consec_spaces = 0usize;
        let mut indent_non_tab_found = false;
        let mut tab_in_indent_found = false;

        for &b in &line[..indent_end] {
            if b == b' ' {
                seen_space = true;
                consec_spaces += 1;
                if rule.indent_with_non_tab && consec_spaces >= rule.tabwidth {
                    indent_non_tab_found = true;
                }
            } else if b == b'\t' {
                consec_spaces = 0;
                if rule.tab_in_indent {
                    tab_in_indent_found = true;
                }
                if rule.space_before_tab && seen_space {
                    space_before_tab_found = true;
                }
            }
        }
        if space_before_tab_found {
            issues.push("space before tab in indent");
            bad_indent_end = indent_end;
        }
        if indent_non_tab_found {
            issues.push("indent with spaces");
            bad_indent_end = indent_end;
        }
        if tab_in_indent_found {
            issues.push("tab in indent");
            bad_indent_end = indent_end;
        }
    }

    (issues, trailing_start, bad_indent_end)
}

fn conflict_marker_size_for_path(attrs: Option<&AttributeStack>, raw_path: &[u8]) -> usize {
    if let Some(stack) = attrs {
        if let AttributeValue::Value(val) = stack.get(raw_path, "conflict-marker-size") {
            if let Ok(n) = val.parse::<usize>() {
                if n > 0 {
                    return n;
                }
            }
        }
    }
    7
}

fn is_conflict_marker(line: &[u8], marker_size: usize) -> bool {
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    if line.len() < marker_size {
        return false;
    }
    let first = line[0];
    if !matches!(first, b'<' | b'|' | b'=' | b'>') {
        return false;
    }
    if !line[..marker_size].iter().all(|&b| b == first) {
        return false;
    }
    if first == b'=' {
        line.len() == marker_size
    } else {
        line.len() == marker_size || line[marker_size] == b' '
    }
}

fn run_whitespace_check(
    files: &[DiffFile],
    odb: Option<&Odb>,
    config: Option<&Config>,
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<usize, CliError> {
    let mut errors = 0usize;
    let mut buf = Vec::new();

    for f in files {
        if f.binary || f.status == DiffStatus::Unmerged {
            continue;
        }
        let raw_path = f
            .new_path
            .as_deref()
            .or(f.old_path.as_deref())
            .unwrap_or(b"");
        let path = quote_path(raw_path, opts.quote_non_ascii);
        let rule = WhitespaceRule::for_path(config, extra.attrs.as_ref(), raw_path);
        let marker_size = conflict_marker_size_for_path(extra.attrs.as_ref(), raw_path);

        let new_bytes = extra.read_payload(odb, f.new_mode, f.new_id.as_ref());
        let eof_blank_start = new_bytes
            .as_deref()
            .map(trailing_blank_eof_start)
            .unwrap_or(usize::MAX);
        let mut first_new_eof_blank: Option<usize> = None;

        for h in &f.hunks {
            let mut new_lineno = h.new_start;
            for l in &h.lines {
                match l.kind {
                    LineKind::Context => {
                        new_lineno += 1;
                    }
                    LineKind::Removed => {}
                    LineKind::Added => {
                        let line = &l.content;
                        if is_conflict_marker(line, marker_size) {
                            errors += 1;
                            buf.extend_from_slice(
                                format!("{}:{}: leftover conflict marker\n", path, new_lineno)
                                    .as_bytes(),
                            );
                        } else {
                            let (issues, _, _) = analyze_line_whitespace(line, rule);
                            if !issues.is_empty() {
                                errors += 1;
                                buf.extend_from_slice(
                                    format!("{}:{}: {}.\n+", path, new_lineno, issues.join(", "))
                                        .as_bytes(),
                                );
                                buf.extend_from_slice(line);
                                buf.push(b'\n');
                            }
                        }
                        if rule.blank_at_eof
                            && new_lineno > eof_blank_start
                            && is_blank_line_ws(line)
                            && first_new_eof_blank.is_none()
                        {
                            first_new_eof_blank = Some(new_lineno);
                        }
                        new_lineno += 1;
                    }
                }
            }
        }

        if let Some(lineno) = first_new_eof_blank {
            errors += 1;
            buf.extend_from_slice(
                format!("{}:{}: new blank line at EOF.\n", path, lineno).as_bytes(),
            );
        }
    }

    if !buf.is_empty() {
        write_line_prefixed(out, &opts.line_prefix, &buf)?;
    }
    Ok(errors)
}

/// Emits unified patch output (`-p`), supporting custom prefixes, `--full-index`/`--abbrev`,
/// `--binary` (`GIT binary patch`), `--word-diff` (`plain`/`porcelain`/`color`), `\ No newline
/// at end of file`, and `TypeChanged` split delete+create.
fn emit_patch(
    files: &[DiffFile],
    odb: Option<&Odb>,
    config: Option<&Config>,
    extra: &DiffExtra,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let mut buf = Vec::new();
    let default_diff_opts = opts.to_diff_options(None);
    let colors = if opts.color {
        Some(DiffColors::from_config(config))
    } else {
        None
    };

    for f in files {
        match f.status {
            DiffStatus::Unmerged => {
                let p = f
                    .old_path
                    .as_deref()
                    .or(f.new_path.as_deref())
                    .unwrap_or(b"");
                if let Some(combined) = extra.unmerged_combined.get(p) {
                    buf.extend_from_slice(combined);
                } else if let Some(headers) = extra.remerge_headers.get(p) {
                    let a_path = fmt_prefixed_path(&opts.src_prefix, p, opts);
                    let b_path = fmt_prefixed_path(&opts.dst_prefix, p, opts);
                    emit_meta_line(
                        &mut buf,
                        colors.as_ref(),
                        &format!("diff --git {} {}", a_path, b_path),
                    );
                    for hdr in headers {
                        emit_meta_line(&mut buf, colors.as_ref(), hdr);
                    }
                } else {
                    buf.extend_from_slice(b"* Unmerged path ");
                    buf.extend_from_slice(quote_path(p, opts.quote_non_ascii).as_bytes());
                    buf.push(b'\n');
                }
            }
            DiffStatus::TypeChanged => {
                let old_p = f
                    .old_path
                    .as_deref()
                    .or(f.new_path.as_deref())
                    .unwrap_or(b"");
                let new_p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                let old_a_path = fmt_prefixed_path(&opts.src_prefix, old_p, opts);
                let old_b_path = fmt_prefixed_path(&opts.dst_prefix, old_p, opts);
                let new_a_path = fmt_prefixed_path(&opts.src_prefix, new_p, opts);
                let new_b_path = fmt_prefixed_path(&opts.dst_prefix, new_p, opts);
                let zero_hex = format_oid_for_diff(None, odb, config, opts, false);

                // Part 1: Deleted old type
                emit_meta_line(
                    &mut buf,
                    colors.as_ref(),
                    &format!("diff --git {} {}", old_a_path, old_b_path),
                );
                if let Some(om) = f.old_mode {
                    emit_meta_line(
                        &mut buf,
                        colors.as_ref(),
                        &format!("deleted file mode {:06o}", om),
                    );
                }
                if let Some(headers) = extra.remerge_headers.get(old_p) {
                    for hdr in headers {
                        emit_meta_line(&mut buf, colors.as_ref(), hdr);
                    }
                }
                let old_hex = format_oid_for_diff(f.old_id.as_ref(), odb, config, opts, false);
                emit_meta_line(
                    &mut buf,
                    colors.as_ref(),
                    &format!("index {}..{}", old_hex, zero_hex),
                );
                if !opts.irreversible_delete {
                    if let Some(old_bytes) = extra.read_payload(odb, f.old_mode, f.old_id.as_ref()) {
                        let old_bin =
                            !opts.text && !is_gitlink_mode(f.old_mode) && is_binary_blob(&old_bytes);
                        if old_bin {
                            if opts.binary {
                                buf.extend_from_slice(b"GIT binary patch\n");
                                emit_binary_literal_hunk(b"", &mut buf)?;
                                emit_binary_literal_hunk(&old_bytes, &mut buf)?;
                            } else {
                                buf.extend_from_slice(
                                    format!("Binary files {} and /dev/null differ\n", old_a_path)
                                        .as_bytes(),
                                );
                            }
                        } else if !old_bytes.is_empty() {
                            emit_meta_line(
                                &mut buf,
                                colors.as_ref(),
                                &format!(
                                    "--- {}",
                                    fmt_header_prefixed_path(&opts.src_prefix, old_p, opts)
                                ),
                            );
                            emit_meta_line(&mut buf, colors.as_ref(), "+++ /dev/null");
                            let hunks =
                                compute_blob_hunks(&old_bytes, b"", opts, &default_diff_opts)?;
                            let meta = line_meta_from_bytes(&old_bytes);
                            let wd_regex = if opts
                                .word_diff
                                .is_some_and(|m| m != WordDiffMode::None)
                            {
                                resolve_word_regex(
                                    config,
                                    extra.attrs.as_ref(),
                                    old_p,
                                    opts.word_diff_regex.as_deref(),
                                )?
                            } else {
                                None
                            };
                            emit_hunks_colored(
                                &mut buf,
                                &hunks,
                                Some(meta),
                                Some((0, true)),
                                usize::MAX,
                                None,
                                colors.as_ref(),
                                None,
                                wd_regex.as_ref(),
                                opts,
                            );
                        }
                    }
                }

                // Part 2: New type
                emit_meta_line(
                    &mut buf,
                    colors.as_ref(),
                    &format!("diff --git {} {}", new_a_path, new_b_path),
                );
                if let Some(nm) = f.new_mode {
                    emit_meta_line(
                        &mut buf,
                        colors.as_ref(),
                        &format!("new file mode {:06o}", nm),
                    );
                }
                let new_hex = format_oid_for_diff(f.new_id.as_ref(), odb, config, opts, false);
                emit_meta_line(
                    &mut buf,
                    colors.as_ref(),
                    &format!("index {}..{}", zero_hex, new_hex),
                );
                if let Some(new_bytes) = extra.read_payload(odb, f.new_mode, f.new_id.as_ref()) {
                    let new_bin = !opts.text && !is_gitlink_mode(f.new_mode) && is_binary_blob(&new_bytes);
                    if new_bin {
                        if opts.binary {
                            buf.extend_from_slice(b"GIT binary patch\n");
                            emit_binary_literal_hunk(&new_bytes, &mut buf)?;
                            emit_binary_literal_hunk(b"", &mut buf)?;
                        } else {
                            buf.extend_from_slice(
                                format!("Binary files /dev/null and {} differ\n", new_b_path)
                                    .as_bytes(),
                            );
                        }
                    } else if !new_bytes.is_empty() {
                        emit_meta_line(&mut buf, colors.as_ref(), "--- /dev/null");
                        emit_meta_line(
                            &mut buf,
                            colors.as_ref(),
                            &format!(
                                "+++ {}",
                                fmt_header_prefixed_path(&opts.dst_prefix, new_p, opts)
                            ),
                        );
                        let hunks = compute_blob_hunks(b"", &new_bytes, opts, &default_diff_opts)?;
                        let meta = line_meta_from_bytes(&new_bytes);
                        let wd_regex = if opts
                            .word_diff
                            .is_some_and(|m| m != WordDiffMode::None)
                        {
                            resolve_word_regex(
                                config,
                                extra.attrs.as_ref(),
                                new_p,
                                opts.word_diff_regex.as_deref(),
                            )?
                        } else {
                            None
                        };
                        emit_hunks_colored(
                            &mut buf,
                            &hunks,
                            Some((0, true)),
                            Some(meta),
                            usize::MAX,
                            None,
                            colors.as_ref(),
                            None,
                            wd_regex.as_ref(),
                            opts,
                        );
                    }
                }
            }
            _ => {
                let old_p = f
                    .old_path
                    .as_deref()
                    .or(f.new_path.as_deref())
                    .unwrap_or(b"");
                let new_p = f
                    .new_path
                    .as_deref()
                    .or(f.old_path.as_deref())
                    .unwrap_or(b"");
                // When whitespace/blank-line ignore flags eliminate every hunk of an ordinary
                // same-mode modification, Git suppresses the empty `diff --git` header in `-p`
                // unless `--remerge-diff` attached conflict headers to this path.
                if f.status == DiffStatus::Modified
                    && !f.binary
                    && f.hunks.is_empty()
                    && f.old_mode == f.new_mode
                    && !extra.broken_rewrites.contains_key(new_p)
                    && !extra.remerge_headers.contains_key(old_p)
                {
                    continue;
                }
                let a_path = fmt_prefixed_path(&opts.src_prefix, old_p, opts);
                let b_path = fmt_prefixed_path(&opts.dst_prefix, new_p, opts);

                emit_meta_line(
                    &mut buf,
                    colors.as_ref(),
                    &format!("diff --git {} {}", a_path, b_path),
                );

                match f.status {
                    DiffStatus::Added => {
                        if let Some(nm) = f.new_mode {
                            emit_meta_line(
                                &mut buf,
                                colors.as_ref(),
                                &format!("new file mode {:06o}", nm),
                            );
                        }
                    }
                    DiffStatus::Deleted => {
                        if let Some(om) = f.old_mode {
                            emit_meta_line(
                                &mut buf,
                                colors.as_ref(),
                                &format!("deleted file mode {:06o}", om),
                            );
                        }
                    }
                    DiffStatus::Modified => {
                        if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                            if om != nm {
                                emit_meta_line(
                                    &mut buf,
                                    colors.as_ref(),
                                    &format!("old mode {:06o}", om),
                                );
                                emit_meta_line(
                                    &mut buf,
                                    colors.as_ref(),
                                    &format!("new mode {:06o}", nm),
                                );
                            }
                        }
                        if let Some(&dissim) = extra.broken_rewrites.get(new_p) {
                            emit_meta_line(
                                &mut buf,
                                colors.as_ref(),
                                &format!("dissimilarity index {}%", dissim),
                            );
                        }
                    }
                    DiffStatus::Renamed => {
                        if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                            if om != nm {
                                emit_meta_line(
                                    &mut buf,
                                    colors.as_ref(),
                                    &format!("old mode {:06o}", om),
                                );
                                emit_meta_line(
                                    &mut buf,
                                    colors.as_ref(),
                                    &format!("new mode {:06o}", nm),
                                );
                            }
                        }
                        if let Some(sim) = f.similarity {
                            emit_meta_line(
                                &mut buf,
                                colors.as_ref(),
                                &format!("similarity index {}%", sim),
                            );
                        }
                        emit_meta_line(
                            &mut buf,
                            colors.as_ref(),
                            &format!("rename from {}", quote_path(old_p, opts.quote_non_ascii)),
                        );
                        emit_meta_line(
                            &mut buf,
                            colors.as_ref(),
                            &format!("rename to {}", quote_path(new_p, opts.quote_non_ascii)),
                        );
                    }
                    DiffStatus::Copied => {
                        if let (Some(om), Some(nm)) = (f.old_mode, f.new_mode) {
                            if om != nm {
                                emit_meta_line(
                                    &mut buf,
                                    colors.as_ref(),
                                    &format!("old mode {:06o}", om),
                                );
                                emit_meta_line(
                                    &mut buf,
                                    colors.as_ref(),
                                    &format!("new mode {:06o}", nm),
                                );
                            }
                        }
                        if let Some(sim) = f.similarity {
                            emit_meta_line(
                                &mut buf,
                                colors.as_ref(),
                                &format!("similarity index {}%", sim),
                            );
                        }
                        emit_meta_line(
                            &mut buf,
                            colors.as_ref(),
                            &format!("copy from {}", quote_path(old_p, opts.quote_non_ascii)),
                        );
                        emit_meta_line(
                            &mut buf,
                            colors.as_ref(),
                            &format!("copy to {}", quote_path(new_p, opts.quote_non_ascii)),
                        );
                    }
                    DiffStatus::TypeChanged | DiffStatus::Unmerged => unreachable!(),
                }

                if let Some(headers) = extra.remerge_headers.get(old_p) {
                    for hdr in headers {
                        emit_meta_line(&mut buf, colors.as_ref(), hdr);
                    }
                }

                let ids_differ = f.old_id != f.new_id;
                if ids_differ {
                    let old_hex = format_oid_for_diff(f.old_id.as_ref(), odb, config, opts, false);
                    let new_hex = format_oid_for_diff(f.new_id.as_ref(), odb, config, opts, false);
                    let same_mode = match (f.status, f.old_mode, f.new_mode) {
                        (DiffStatus::Added, _, _) | (DiffStatus::Deleted, _, _) => None,
                        (_, Some(om), Some(nm)) if om == nm => Some(om),
                        _ => None,
                    };
                    if let Some(m) = same_mode {
                        emit_meta_line(
                            &mut buf,
                            colors.as_ref(),
                            &format!("index {}..{} {:06o}", old_hex, new_hex, m),
                        );
                    } else {
                        emit_meta_line(
                            &mut buf,
                            colors.as_ref(),
                            &format!("index {}..{}", old_hex, new_hex),
                        );
                    }
                }

                if f.status == DiffStatus::Deleted && opts.irreversible_delete {
                    continue;
                }

                if f.binary {
                    if ids_differ {
                        if opts.binary {
                            let old_bytes = extra
                                .read_payload(odb, f.old_mode, f.old_id.as_ref())
                                .unwrap_or_default();
                            let new_bytes = extra
                                .read_payload(odb, f.new_mode, f.new_id.as_ref())
                                .unwrap_or_default();
                            buf.extend_from_slice(b"GIT binary patch\n");
                            emit_binary_literal_hunk(&new_bytes, &mut buf)?;
                            emit_binary_literal_hunk(&old_bytes, &mut buf)?;
                        } else {
                            let left = if f.status == DiffStatus::Added {
                                "/dev/null".to_string()
                            } else {
                                a_path.clone()
                            };
                            let right = if f.status == DiffStatus::Deleted {
                                "/dev/null".to_string()
                            } else {
                                b_path.clone()
                            };
                            buf.extend_from_slice(
                                format!("Binary files {} and {} differ\n", left, right).as_bytes(),
                            );
                        }
                    }
                } else if !f.hunks.is_empty() {
                    let funcname_matcher =
                        resolve_funcname_matcher(config, extra.attrs.as_ref(), old_p)?;
                    let word_regex = if opts
                        .word_diff
                        .is_some_and(|m| m != WordDiffMode::None)
                    {
                        resolve_word_regex(
                            config,
                            extra.attrs.as_ref(),
                            old_p,
                            opts.word_diff_regex.as_deref(),
                        )?
                    } else {
                        None
                    };

                    let left_hdr = if f.status == DiffStatus::Added {
                        "/dev/null".to_string()
                    } else {
                        fmt_header_prefixed_path(&opts.src_prefix, old_p, opts)
                    };
                    let right_hdr = if f.status == DiffStatus::Deleted {
                        "/dev/null".to_string()
                    } else {
                        fmt_header_prefixed_path(&opts.dst_prefix, new_p, opts)
                    };
                    emit_meta_line(&mut buf, colors.as_ref(), &format!("--- {}", left_hdr));
                    emit_meta_line(&mut buf, colors.as_ref(), &format!("+++ {}", right_hdr));

                    let ws_rule = if opts.color {
                        Some(WhitespaceRule::for_path(config, extra.attrs.as_ref(), new_p))
                    } else {
                        None
                    };

                    // If this file is a broken rewrite (`-B`), emit full delete + full add hunk
                    // (or omit the preimage lines under `-B -D` / `--irreversible-delete`).
                    if extra.broken_rewrites.contains_key(new_p) {
                        let old_b = extra
                            .read_payload(odb, f.old_mode, f.old_id.as_ref())
                            .unwrap_or_default();
                        let new_b = extra
                            .read_payload(odb, f.new_mode, f.new_id.as_ref())
                            .unwrap_or_default();
                        let old_ls = split_raw_lines(&old_b);
                        let new_ls = split_raw_lines(&new_b);
                        if opts.irreversible_delete {
                            let new_range = match new_ls.len() {
                                0 => "0,0".to_string(),
                                1 => "1".to_string(),
                                n => format!("1,{}", n),
                            };
                            buf.extend_from_slice(
                                format!("@@ -?,? +{} @@\n", new_range).as_bytes(),
                            );
                            for (i, &(line, has_nl)) in new_ls.iter().enumerate() {
                                buf.push(b'+');
                                buf.extend_from_slice(line);
                                buf.push(b'\n');
                                if i + 1 == new_ls.len() && !has_nl {
                                    buf.extend_from_slice(b"\\ No newline at end of file\n");
                                }
                            }
                        } else {
                            let eof_blank_start = trailing_blank_eof_start(&new_b);
                            let mut lines = Vec::with_capacity(old_ls.len() + new_ls.len());
                            for (l, _) in &old_ls {
                                lines.push(Line {
                                    kind: LineKind::Removed,
                                    content: l.to_vec(),
                                });
                            }
                            for (l, _) in &new_ls {
                                lines.push(Line {
                                    kind: LineKind::Added,
                                    content: l.to_vec(),
                                });
                            }
                            let rw_hunk = Hunk {
                                old_start: if old_ls.is_empty() { 0 } else { 1 },
                                old_count: old_ls.len(),
                                new_start: if new_ls.is_empty() { 0 } else { 1 },
                                new_count: new_ls.len(),
                                funcname: None,
                                lines,
                            };
                            emit_hunks_colored(
                                &mut buf,
                                &[rw_hunk],
                                Some(line_meta_from_bytes(&old_b)),
                                Some(line_meta_from_bytes(&new_b)),
                                eof_blank_start,
                                ws_rule,
                                colors.as_ref(),
                                Some((&funcname_matcher, &old_ls)),
                                word_regex.as_ref(),
                                opts,
                            );
                        }
                    } else {
                        let old_bytes = extra.read_payload(odb, f.old_mode, f.old_id.as_ref());
                        let new_bytes = extra.read_payload(odb, f.new_mode, f.new_id.as_ref());
                        let old_lines = old_bytes.as_deref().map(split_raw_lines);
                        let old_meta = old_lines.as_deref().map(|ls| {
                            let last_nl = ls.last().map_or(true, |&(_, nl)| nl);
                            (ls.len(), last_nl)
                        });
                        let new_meta = new_bytes.as_deref().map(line_meta_from_bytes);
                        let eof_blank_start = new_bytes
                            .as_deref()
                            .map(trailing_blank_eof_start)
                            .unwrap_or(usize::MAX);
                        emit_hunks_colored(
                            &mut buf,
                            &f.hunks,
                            old_meta,
                            new_meta,
                            eof_blank_start,
                            ws_rule,
                            colors.as_ref(),
                            old_lines.as_deref().map(|ls| (&funcname_matcher, ls)),
                            word_regex.as_ref(),
                            opts,
                        );
                    }
                }
            }
        }
    }

    write_line_prefixed(out, &opts.line_prefix, &buf)
}

fn line_meta_from_bytes(bytes: &[u8]) -> (usize, bool) {
    let ls = split_raw_lines(bytes);
    let last_nl = ls.last().map_or(true, |&(_, nl)| nl);
    (ls.len(), last_nl)
}

#[allow(clippy::too_many_arguments)]
fn emit_hunks_colored(
    out: &mut Vec<u8>,
    hunks: &[Hunk],
    old_meta: Option<(usize, bool)>,
    new_meta: Option<(usize, bool)>,
    eof_blank_start: usize,
    ws_rule: Option<WhitespaceRule>,
    colors: Option<&DiffColors>,
    funcname_ctx: Option<(&FuncnameMatcher, &[(&[u8], bool)])>,
    word_regex: Option<&PosixRegex>,
    opts: &DiffCliOpts,
) {
    let wd_mode = opts.word_diff.filter(|&m| m != WordDiffMode::None);

    for h in hunks {
        if let Some(c) = colors {
            out.extend_from_slice(c.frag.as_bytes());
        }
        out.extend_from_slice(b"@@ -");
        if h.old_count == 1 {
            out.extend_from_slice(h.old_start.to_string().as_bytes());
        } else {
            out.extend_from_slice(format!("{},{}", h.old_start, h.old_count).as_bytes());
        }
        out.extend_from_slice(b" +");
        if h.new_count == 1 {
            out.extend_from_slice(h.new_start.to_string().as_bytes());
        } else {
            out.extend_from_slice(format!("{},{}", h.new_start, h.new_count).as_bytes());
        }
        out.extend_from_slice(b" @@");
        if let Some(c) = colors {
            out.extend_from_slice(c.reset.as_bytes());
        }
        let computed_fn = funcname_ctx.map(|(matcher, old_ls)| {
            let start_idx = if h.old_count == 0 {
                h.old_start
            } else {
                h.old_start.saturating_sub(1)
            };
            matcher.find_funcname_before(old_ls, start_idx)
        });
        let hunk_fn: Option<&str> = match &computed_fn {
            Some(opt) => opt.as_deref(),
            None => h.funcname.as_deref(),
        };
        if let Some(f) = hunk_fn {
            out.push(b' ');
            if let Some(c) = colors {
                out.extend_from_slice(c.reset.as_bytes());
                out.extend_from_slice(c.func.as_bytes());
                out.extend_from_slice(f.as_bytes());
                out.extend_from_slice(c.reset.as_bytes());
            } else {
                out.extend_from_slice(f.as_bytes());
            }
        }
        out.push(b'\n');

        if let Some(mode) = wd_mode {
            emit_word_diff_hunk(out, h, mode, word_regex, colors, opts.suppress_blank_empty);
            continue;
        }

        let mut old_idx = if h.old_count == 0 {
            h.old_start
        } else {
            h.old_start - 1
        };
        let mut new_idx = if h.new_count == 0 {
            h.new_start
        } else {
            h.new_start - 1
        };

        for l in &h.lines {
            match l.kind {
                LineKind::Context => {
                    if let Some(c) = colors {
                        if !(opts.suppress_blank_empty && l.content.is_empty()) {
                            out.push(b' ');
                            if let Some(body) = l.content.strip_suffix(b"\r") {
                                out.extend_from_slice(body);
                                out.extend_from_slice(c.reset.as_bytes());
                                out.push(b'\r');
                            } else {
                                out.extend_from_slice(&l.content);
                                out.extend_from_slice(c.reset.as_bytes());
                            }
                        }
                        out.push(b'\n');
                    } else {
                        if !(opts.suppress_blank_empty && l.content.is_empty()) {
                            out.push(b' ');
                            out.extend_from_slice(&l.content);
                        }
                        out.push(b'\n');
                    }
                    old_idx += 1;
                    new_idx += 1;
                    if let Some((n_new, last_has_nl)) = new_meta {
                        if new_idx == n_new && !last_has_nl {
                            out.extend_from_slice(b"\\ No newline at end of file\n");
                        }
                    }
                }
                LineKind::Removed => {
                    if let Some(c) = colors {
                        out.extend_from_slice(c.old.as_bytes());
                        out.push(b'-');
                        if let Some(body) = l.content.strip_suffix(b"\r") {
                            out.extend_from_slice(body);
                            out.extend_from_slice(c.reset.as_bytes());
                            out.push(b'\r');
                        } else {
                            out.extend_from_slice(&l.content);
                            out.extend_from_slice(c.reset.as_bytes());
                        }
                        out.push(b'\n');
                    } else {
                        out.push(b'-');
                        out.extend_from_slice(&l.content);
                        out.push(b'\n');
                    }
                    old_idx += 1;
                    if let Some((n_old, last_has_nl)) = old_meta {
                        if old_idx == n_old && !last_has_nl {
                            out.extend_from_slice(b"\\ No newline at end of file\n");
                        }
                    }
                }
                LineKind::Added => {
                    new_idx += 1;
                    if let Some(c) = colors {
                        let rule = ws_rule.unwrap_or_else(WhitespaceRule::default_rule);
                        let is_eof_blank =
                            rule.blank_at_eof && new_idx > eof_blank_start && is_blank_line_ws(&l.content);
                        if is_eof_blank && l.content.is_empty() {
                            out.extend_from_slice(c.ws.as_bytes());
                            out.push(b'+');
                            out.extend_from_slice(c.reset.as_bytes());
                            out.push(b'\n');
                        } else {
                            let (issues, trail_start, bad_indent_end) =
                                analyze_line_whitespace(&l.content, rule);
                            if issues.is_empty() && !is_eof_blank {
                                out.extend_from_slice(c.new.as_bytes());
                                out.push(b'+');
                                if let Some(body) = l.content.strip_suffix(b"\r") {
                                    out.extend_from_slice(body);
                                    out.extend_from_slice(c.reset.as_bytes());
                                    out.push(b'\r');
                                } else {
                                    out.extend_from_slice(&l.content);
                                    out.extend_from_slice(c.reset.as_bytes());
                                }
                                out.push(b'\n');
                            } else if is_eof_blank {
                                out.extend_from_slice(c.ws.as_bytes());
                                out.push(b'+');
                                out.extend_from_slice(&l.content);
                                out.extend_from_slice(c.reset.as_bytes());
                                out.push(b'\n');
                            } else {
                                out.extend_from_slice(c.new.as_bytes());
                                out.push(b'+');
                                out.extend_from_slice(c.reset.as_bytes());
                                let effective_len =
                                    if rule.cr_at_eol && l.content.ends_with(b"\r") {
                                        l.content.len() - 1
                                    } else {
                                        l.content.len()
                                    };
                                let mut pos = 0;
                                if bad_indent_end > 0 {
                                    let end = bad_indent_end.min(trail_start);
                                    out.extend_from_slice(c.ws.as_bytes());
                                    out.extend_from_slice(&l.content[..end]);
                                    out.extend_from_slice(c.reset.as_bytes());
                                    pos = end;
                                }
                                if pos < trail_start {
                                    out.extend_from_slice(c.new.as_bytes());
                                    out.extend_from_slice(&l.content[pos..trail_start]);
                                    out.extend_from_slice(c.reset.as_bytes());
                                    pos = trail_start;
                                }
                                if pos < effective_len {
                                    out.extend_from_slice(c.ws.as_bytes());
                                    out.extend_from_slice(&l.content[pos..effective_len]);
                                    out.extend_from_slice(c.reset.as_bytes());
                                }
                                if effective_len < l.content.len() {
                                    out.extend_from_slice(&l.content[effective_len..]);
                                }
                                out.push(b'\n');
                            }
                        }
                    } else {
                        out.push(b'+');
                        out.extend_from_slice(&l.content);
                        out.push(b'\n');
                    }
                    if let Some((n_new, last_has_nl)) = new_meta {
                        if new_idx == n_new && !last_has_nl {
                            out.extend_from_slice(b"\\ No newline at end of file\n");
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::diff_opts::{parse_diff_cli_opts, parse_dirstat_params_collect};
    use rgit_refs_config::Config;

    #[test]
    fn dirstat_count_changes_rearranged_vs_modified() {
        let a = b"rearranged      line #0\nrearranged      line #1\nrearranged      line #2\n";
        let swapped =
            b"rearranged      line #1\nrearranged      line #0\nrearranged      line #2\n";
        assert_eq!(dirstat_count_changes(a, swapped), 1);

        let modified =
            b"CHANGED XXXXXXX line #0\nrearranged      line #1\nrearranged      line #2\n";
        assert_eq!(dirstat_count_changes(a, modified), 48);
    }

    #[test]
    fn gather_dirstat_rollup_and_single_child_suppression() {
        let entries: Vec<(&[u8], u64)> = vec![
            (b"a/b/c/f1", 1),
            (b"a/b/d/f2", 1),
            (b"p/f4", 1),
            (b"p/q/f5", 1),
            (b"rootfile", 1),
            (b"x/y/z/f3", 1),
        ];
        let opts = DiffCliOpts::default();

        // Cumulative at 0%: `a/b/` and `p/` appear, while single-child `a/`, `x/y/`, `x/` are suppressed.
        let ds_cum = DirstatOpts {
            cumulative: true,
            by_files: true,
            by_lines: false,
            permille: 0,
        };
        let mut out_cum = String::new();
        let mut pos = 0;
        gather_dirstat(&entries, &mut pos, b"", 6, ds_cum, &opts, &mut out_cum);
        assert_eq!(
            out_cum,
            "  16.6% a/b/c/\n  16.6% a/b/d/\n  33.3% a/b/\n  16.6% p/q/\n  33.3% p/\n  16.6% x/y/z/\n"
        );

        // Non-cumulative at 20%: `a/b/c/` and `a/b/d/` (16.6% each) roll up into `a/b/` (33.3%).
        let ds_noncum = DirstatOpts {
            cumulative: false,
            by_files: true,
            by_lines: false,
            permille: 200,
        };
        let mut out_noncum = String::new();
        let mut pos = 0;
        gather_dirstat(&entries, &mut pos, b"", 6, ds_noncum, &opts, &mut out_noncum);
        assert_eq!(out_noncum, "  33.3% a/b/\n  33.3% p/\n");
    }

    #[test]
    fn dirstat_option_and_config_precedence() {
        // Reject misspellings and report all invalid CLI parameters.
        let err = parse_diff_cli_opts(&["--dirstat=dummy1,cumulative,2dummy".to_string()])
            .unwrap_err()
            .to_string();
        assert!(err.contains("dummy1"));
        assert!(err.contains("2dummy"));
        assert!(err.contains("--dirstat"));

        assert!(parse_diff_cli_opts(&["-X=20".to_string()]).is_err());
        assert!(parse_diff_cli_opts(&["--dirstat10".to_string()]).is_err());

        // Fixed-point permille cutoff parsing matches Git 2.39.5.
        let (ds, errs) = parse_dirstat_params_collect("16.70,files", DirstatOpts::default());
        assert!(errs.is_empty());
        assert_eq!(ds.permille, 167);
        assert!(ds.by_files);

        let (ds2, errs2) = parse_dirstat_params_collect("27.09", DirstatOpts::default());
        assert!(errs2.is_empty());
        assert_eq!(ds2.permille, 270);

        // Config defaults merged with CLI overrides in order.
        let cfg = Config::parse("[diff]\n\tdirstat = 0,files\n").unwrap();
        let (mut opts, _) = parse_diff_cli_opts(&["-Xcumulative".to_string()]).unwrap();
        opts.apply_config(&cfg, true).unwrap();
        let merged = opts.dirstat.unwrap();
        assert_eq!(merged.permille, 0);
        assert!(merged.by_files);
        assert!(merged.cumulative);
    }

    #[test]
    fn ignore_matching_lines_option_validation_and_bare_u_flag() {
        let args: Vec<String> = [
            "-IA",
            "-I",
            "B+",
            "--ignore-matching-lines=^C",
            "--ignore-matching-lines",
            "D$",
            "-U",
            "initial..side",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let (opts, rem) = parse_diff_cli_opts(&args).unwrap();
        assert_eq!(
            opts.ignore_matching_lines,
            vec!["A", "B+", "^C", "D$"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        );
        // Bare `-U` sets default context=3 without swallowing `initial..side`.
        assert_eq!(opts.context, 3);
        assert!(opts.patch);
        assert_eq!(rem, vec!["initial..side".to_string()]);

        // Invalid ERE fails eagerly with usage exit code 129 and Git's exact diagnostic prefix.
        let err = parse_diff_cli_opts(&["-I*".to_string()]).unwrap_err();
        assert_eq!(err.code, 129);
        assert!(err.to_string().contains("invalid regex given to -I: "));

        let err2 = parse_diff_cli_opts(&["--ignore-matching-lines=[unterminated".to_string()])
            .unwrap_err();
        assert_eq!(err2.code, 129);
        assert!(err2.to_string().contains("invalid regex given to -I: "));
    }

    #[test]
    fn ignore_matching_lines_suppresses_empty_modified_but_keeps_added_and_mode_change() {
        let oid1 = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let oid2 = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();
        let files = vec![
            // Same-mode Modified whose hunks were all filtered out by `-I` -> suppressed.
            DiffFile {
                old_path: Some(b"ignored_mod.txt".to_vec()),
                new_path: Some(b"ignored_mod.txt".to_vec()),
                old_mode: Some(0o100644),
                new_mode: Some(0o100644),
                old_id: Some(oid1),
                new_id: Some(oid2),
                status: DiffStatus::Modified,
                similarity: None,
                hunks: Vec::new(),
                binary: false,
            },
            // Added file whose hunks were filtered out by `-I` -> header retained.
            DiffFile {
                old_path: None,
                new_path: Some(b"added_ignored.txt".to_vec()),
                old_mode: None,
                new_mode: Some(0o100644),
                old_id: None,
                new_id: Some(oid2),
                status: DiffStatus::Added,
                similarity: None,
                hunks: Vec::new(),
                binary: false,
            },
            // Mode-changed Modified file with no hunks -> header retained.
            DiffFile {
                old_path: Some(b"chmod_only.txt".to_vec()),
                new_path: Some(b"chmod_only.txt".to_vec()),
                old_mode: Some(0o100644),
                new_mode: Some(0o100755),
                old_id: Some(oid1),
                new_id: Some(oid2),
                status: DiffStatus::Modified,
                similarity: None,
                hunks: Vec::new(),
                binary: false,
            },
        ];

        let mut opts = DiffCliOpts::default();
        opts.ignore_matching_lines = vec!["^ignored".to_string()];
        opts.patch = true;
        opts.stat = true;
        opts.any_format_explicit = true;

        let extra = DiffExtra::default();
        let mut out = Vec::new();
        let has_diff = render_diff_files_internal(&files, None, None, &extra, &opts, true, &mut out)
            .unwrap();
        assert!(has_diff);
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("ignored_mod.txt"));
        assert!(text.contains("added_ignored.txt"));
        assert!(text.contains("new file mode 100644"));
        assert!(text.contains("chmod_only.txt"));
        assert!(text.contains("old mode 100644\nnew mode 100755\n"));
        assert!(text.contains("2 files changed, 0 insertions(+), 0 deletions(-)"));

        // `--numstat` also omits `ignored_mod.txt` while keeping the other two.
        let mut opts_num = DiffCliOpts::default();
        opts_num.ignore_matching_lines = vec!["^ignored".to_string()];
        opts_num.numstat = true;
        opts_num.any_format_explicit = true;
        let mut out_num = Vec::new();
        render_diff_files_internal(&files, None, None, &extra, &opts_num, false, &mut out_num)
            .unwrap();
        let num_text = String::from_utf8(out_num).unwrap();
        assert!(!num_text.contains("ignored_mod.txt"));
        assert!(num_text.contains("0\t0\tadded_ignored.txt\n"));
        assert!(num_text.contains("0\t0\tchmod_only.txt\n"));
    }

    #[test]
    fn sha1_ellipsis_appends_only_to_abbreviated_raw_oids() {
        let oid = ObjectId::from_hex("abcdef0123456789abcdef0123456789abcdef01").unwrap();
        let mut opts = DiffCliOpts::default();
        opts.abbrev = Some(4);

        // Abbreviated `--raw` with ellipsis enabled appends `...` (both non-zero and zero OIDs).
        assert_eq!(
            format_oid_for_diff_inner(Some(&oid), None, None, &opts, true, true),
            "abcd..."
        );
        assert_eq!(
            format_oid_for_diff_inner(None, None, None, &opts, true, true),
            "0000..."
        );
        // Without ellipsis (`noellipses`), no suffix is appended.
        assert_eq!(
            format_oid_for_diff_inner(Some(&oid), None, None, &opts, true, false),
            "abcd"
        );
        // Patch `index a..b` (`is_raw = false`) never appends `...`.
        assert_eq!(
            format_oid_for_diff_inner(Some(&oid), None, None, &opts, false, true),
            "abcd"
        );
        // Full 40-char OIDs (`--no-abbrev`) never append `...`.
        opts.no_abbrev = true;
        assert_eq!(
            format_oid_for_diff_inner(Some(&oid), None, None, &opts, true, true),
            oid.to_hex()
        );
    }
}
