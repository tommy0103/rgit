//! Object database plumbing subcommands:
//! `hash-object`, `mktree`, `mktag`, `write-tree`, `commit-tree`, `ls-tree`,
//! `unpack-file`, `count-objects`, `fast-export`, `fast-import`, `notes`.

use crate::cli_util::{
    abbrev_oid, adjust_shared_perm_repo, emit_odb_permission_denied, freshen_file,
    freshen_tree_objects, is_odb_permission_denied_idx, peel_to_commit, peel_to_tree, quote_path,
    quote_path_for_config, unquote_c_style, write_object_and_freshen, CliError, IdentResolver,
};
use crate::cmd::cat_file::{lookup_path_in_tree, resolve_object_fast, TreeLookup};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_hash_zlib::{deflate_zlib, CompressionLevel, Sha1};
use rgit_index_worktree::{Index, IndexWriteOptions};
use rgit_object::{
    hash_object, Commit, FileMode, ObjectId, ObjectKind, Signature, Tag, Timestamp, Tree,
    TreeEntry,
};
use rgit_odb_pack::{Odb, PackFile};
use rgit_refs_config::refname::CheckRefFormatOptions;
use rgit_refs_config::{AttributeStack, AttributeValue, Config, RefName, RefValue};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static UNPACK_SEQ: AtomicU64 = AtomicU64::new(0);

/// Dispatches object database plumbing subcommands.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "hash-object" => cmd_hash_object(opts, args),
        "mktree" => cmd_mktree(opts, args),
        "mktag" => cmd_mktag(opts, args),
        "write-tree" => cmd_write_tree(opts, args),
        "commit-tree" => cmd_commit_tree(opts, args),
        "ls-tree" => cmd_ls_tree(opts, args),
        "unpack-file" => cmd_unpack_file(opts, args),
        "count-objects" => cmd_count_objects(opts, args),
        "notes" => cmd_notes(opts, args),
        "fast-export" => cmd_fast_export(opts, args),
        "fast-import" => cmd_fast_import(opts, args),
        _ => Err(CliError::usage(format!(
            "git: '{}' is not a git command. See 'git --help'.",
            command
        ))),
    }
}

/// Returns true when `oid` is a valid loose object readable through its path even when
/// the fanout directory or object file is a symlink.
///
/// Directory enumeration (`LooseStore::for_each_id`) intentionally does not follow
/// symlinks, but host Git's `fsck` still resolves objects through symlinked prefixes.
/// This probe lets `fsck` avoid false `missing object`/`broken ref` diagnostics.
pub(crate) fn loose_object_visible_through_symlink(odb: &Odb, oid: &ObjectId) -> bool {
    matches!(odb.loose().read_verified(oid), Ok(Some(_)))
}

// ============================================================================
// Raw object helpers (supports `--literally`)
// ============================================================================

fn hash_raw_object(type_name: &str, payload: &[u8]) -> ObjectId {
    let mut sha = Sha1::new();
    let header = format!("{} {}\0", type_name, payload.len());
    sha.update(header.as_bytes());
    sha.update(payload);
    ObjectId::from_bytes(sha.finish())
}

fn write_raw_loose_object(odb: &Odb, type_name: &str, payload: &[u8]) -> Result<ObjectId, CliError> {
    if let Ok(kind) = ObjectKind::from_name(type_name) {
        return write_object_and_freshen(odb, kind, payload);
    }
    let id = hash_raw_object(type_name, payload);
    let dest = odb.loose().path_for(&id);
    if dest.exists() {
        freshen_file(&dest);
        return Ok(id);
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut raw = Vec::with_capacity(type_name.len() + 32 + payload.len());
    raw.extend_from_slice(type_name.as_bytes());
    raw.push(b' ');
    raw.extend_from_slice(payload.len().to_string().as_bytes());
    raw.push(0);
    raw.extend_from_slice(payload);
    let compressed = deflate_zlib(&raw, CompressionLevel::Default)
        .map_err(|e| CliError::fatal(format!("failed to compress object: {}", e)))?;
    let tmp = dest.with_extension(format!(
        "tmp.{}.{}",
        std::process::id(),
        UNPACK_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&tmp, &compressed)?;
    if let Err(e) = fs::rename(&tmp, &dest) {
        let _ = fs::remove_file(&tmp);
        if !dest.exists() {
            return Err(CliError::from(e));
        }
    }
    Ok(id)
}

fn parse_octal_mode(s: &str) -> Option<FileMode> {
    let val = u32::from_str_radix(s.trim(), 8).ok()?;
    FileMode::from_octal(val).or_else(|| FileMode::from_tree_octal(val))
}

fn format_mode_octal(mode: FileMode) -> &'static str {
    match mode {
        FileMode::Tree => "040000",
        FileMode::Regular => "100644",
        FileMode::Executable => "100755",
        FileMode::Symlink => "120000",
        FileMode::Gitlink => "160000",
    }
}

fn mode_object_type(mode: FileMode) -> &'static str {
    match mode {
        FileMode::Tree => "tree",
        FileMode::Gitlink => "commit",
        _ => "blob",
    }
}

// ============================================================================
// `git hash-object`
// ============================================================================

fn cmd_hash_object(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    hash_object_with_io(opts, args, stdin.lock(), &mut out)?;
    out.flush()?;
    Ok(0)
}

fn hash_object_with_io<R: BufRead, W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    mut stdin: R,
    out: &mut W,
) -> Result<(), CliError> {
    let mut obj_type = "blob".to_string();
    let mut write_obj = false;
    let mut stdin_count = 0usize;
    let mut stdin_paths = false;
    let mut literally = false;
    let mut no_filters = false;
    let mut path_hint: Option<String> = None;
    let mut files: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-t" => {
                obj_type = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `-t' requires a value"))?
                    .clone();
                i += 2;
            }
            "-w" => {
                write_obj = true;
                i += 1;
            }
            "--stdin" => {
                stdin_count += 1;
                i += 1;
            }
            "--stdin-paths" => {
                stdin_paths = true;
                i += 1;
            }
            "--literally" => {
                literally = true;
                i += 1;
            }
            "--no-filters" => {
                no_filters = true;
                i += 1;
            }
            "--path" => {
                path_hint = Some(
                    args.get(i + 1)
                        .ok_or_else(|| CliError::usage("option `--path' requires a value"))?
                        .clone(),
                );
                i += 2;
            }
            "-h" | "--help" => {
                writeln!(
                    out,
                    "usage: git hash-object [-t <type>] [-w] [--path=<file> | --no-filters]\n\
                     \t\t[--stdin [--literally]] [--] <file>...\n\
                     \t\tor: git hash-object [--stdin-paths]"
                )?;
                return Ok(());
            }
            "--" => {
                files.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with("-t") && other.len() > 2 => {
                obj_type = other[2..].to_string();
                i += 1;
            }
            other if other.starts_with("--path=") => {
                path_hint = Some(other["--path=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                files.push(args[i].clone());
                i += 1;
            }
        }
    }

    if stdin_count > 1 {
        return Err(CliError::usage(
            "Multiple --stdin arguments are not supported",
        ));
    }
    let from_stdin = stdin_count > 0;
    if from_stdin && stdin_paths {
        return Err(CliError::fatal("Can't use --stdin-paths with --stdin"));
    }
    if stdin_paths && !files.is_empty() {
        return Err(CliError::fatal("Can't specify files with --stdin-paths"));
    }
    if stdin_paths && path_hint.is_some() {
        return Err(CliError::fatal("Can't use --path with --stdin-paths"));
    }
    if no_filters && path_hint.is_some() {
        return Err(CliError::fatal("Can't use --path with --no-filters"));
    }

    if !literally && ObjectKind::from_name(&obj_type).is_err() {
        return Err(CliError::fatal(format!(
            "invalid object type \"{}\"",
            obj_type
        )));
    }

    // Open repo if `-w` is requested; otherwise discover optionally for `.gitattributes`/config.
    let repo = if write_obj {
        Some(Repo::open(opts)?)
    } else {
        match Repo::discover_optional(opts) {
            Ok(r) => r,
            Err(e) => {
                // If repository paths exist (e.g., ODB contains a v1 or corrupt `.idx`), still
                // allow read-only hashing without opening the ODB.
                let mut no_chdir = opts.clone();
                no_chdir.chdirs.clear();
                if Repo::open_paths_for_inspection(&no_chdir).is_ok() {
                    None
                } else {
                    return Err(e);
                }
            }
        }
    };

    let process_bytes =
        |raw_data: &[u8], filter_path: Option<&str>, out: &mut W| -> Result<(), CliError> {
            let filtered_buf: Vec<u8>;
            let data: &[u8] = if !literally && !no_filters && obj_type == "blob" {
                if let (Some(ref r), Some(fp)) = (&repo, filter_path) {
                    if let Some(cleaned) = clean_blob_for_checkin(r, fp, raw_data) {
                        filtered_buf = cleaned;
                        &filtered_buf
                    } else {
                        raw_data
                    }
                } else {
                    raw_data
                }
            } else {
                raw_data
            };

            if !literally {
                let kind = ObjectKind::from_name(&obj_type)?;
                validate_object_for_hash_object(kind, data)?;
            }

            let oid = if write_obj {
                let r = repo.as_ref().unwrap();
                if literally {
                    write_raw_loose_object(r.odb(), &obj_type, data)?
                } else {
                    let kind = ObjectKind::from_name(&obj_type)?;
                    write_object_and_freshen(r.odb(), kind, data)?
                }
            } else if literally {
                hash_raw_object(&obj_type, data)
            } else {
                let kind = ObjectKind::from_name(&obj_type)?;
                hash_object(kind, data)
            };
            writeln!(out, "{}", oid)?;
            Ok(())
        };

    if from_stdin {
        let mut buf = Vec::new();
        stdin.read_to_end(&mut buf)?;
        process_bytes(&buf, path_hint.as_deref(), out)?;
    }

    if stdin_paths {
        let mut line = String::new();
        loop {
            line.clear();
            let n = stdin.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                continue;
            }
            let path_bytes = if trimmed.starts_with('"') {
                unquote_c_style(trimmed)?
            } else {
                trimmed.as_bytes().to_vec()
            };
            let path_str = String::from_utf8_lossy(&path_bytes);
            let data = fs::read(Path::new(path_str.as_ref())).map_err(|e| {
                CliError::fatal(format!("Cannot open '{}': {}", path_str, e))
            })?;
            process_bytes(&data, Some(path_str.as_ref()), out)?;
        }
    }

    for f in &files {
        let data = fs::read(f)
            .map_err(|e| CliError::fatal(format!("Cannot open '{}': {}", f, e)))?;
        let eff_path = path_hint.as_deref().unwrap_or(f.as_str());
        process_bytes(&data, Some(eff_path), out)?;
    }

    Ok(())
}

fn validate_object_for_hash_object(kind: ObjectKind, data: &[u8]) -> Result<(), CliError> {
    match kind {
        ObjectKind::Blob => Ok(()),
        ObjectKind::Tree => {
            let mut pos = 0;
            while pos < data.len() {
                let Some(sp_rel) = data[pos..].iter().position(|&b| b == b' ') else {
                    return Err(CliError::fatal("too-short tree object"));
                };
                let mode_bytes = &data[pos..pos + sp_rel];
                if mode_bytes.is_empty() || !mode_bytes.iter().all(|b| (b'0'..=b'7').contains(b)) {
                    return Err(CliError::fatal("malformed mode in tree entry"));
                }
                let mode_str = std::str::from_utf8(mode_bytes)
                    .map_err(|_| CliError::fatal("malformed mode in tree entry"))?;
                let mode_val = u32::from_str_radix(mode_str, 8)
                    .map_err(|_| CliError::fatal("malformed mode in tree entry"))?;
                if FileMode::from_tree_octal(mode_val).is_none()
                    && FileMode::from_octal(mode_val).is_none()
                {
                    return Err(CliError::fatal("malformed mode in tree entry"));
                }
                let name_start = pos + sp_rel + 1;
                let Some(nul_rel) = data[name_start..].iter().position(|&b| b == 0) else {
                    return Err(CliError::fatal("too-short tree object"));
                };
                if nul_rel == 0 {
                    return Err(CliError::fatal("empty filename in tree entry"));
                }
                let oid_start = name_start + nul_rel + 1;
                if oid_start + 20 > data.len() {
                    return Err(CliError::fatal("too-short tree object"));
                }
                pos = oid_start + 20;
            }
            Ok(())
        }
        ObjectKind::Commit => {
            // Match upstream Git's `parse_commit_buffer` used by `hash-object -t commit`:
            // require a valid `tree <40-hex>\n` header and valid `parent <40-hex>\n` headers,
            // while tolerating corrupt `author`/`committer` dates/emails (`t4212`).
            if data.len() < 46 || !data.starts_with(b"tree ") || data[45] != b'\n' {
                return Err(CliError::fatal("corrupt commit"));
            }
            let tree_hex = std::str::from_utf8(&data[5..45])
                .map_err(|_| CliError::fatal("corrupt commit"))?;
            ObjectId::from_hex(tree_hex).map_err(|_| CliError::fatal("corrupt commit"))?;
            let mut cursor = 46usize;
            while data[cursor..].starts_with(b"parent ") {
                if cursor + 48 > data.len() || data[cursor + 47] != b'\n' {
                    return Err(CliError::fatal("corrupt commit"));
                }
                let p_hex = std::str::from_utf8(&data[cursor + 7..cursor + 47])
                    .map_err(|_| CliError::fatal("corrupt commit"))?;
                ObjectId::from_hex(p_hex).map_err(|_| CliError::fatal("corrupt commit"))?;
                cursor += 48;
            }
            Ok(())
        }
        ObjectKind::Tag => {
            Tag::parse(data).map_err(|e| CliError::fatal(format!("corrupt tag: {}", e)))?;
            Ok(())
        }
    }
}

/// Applies Git's CRLF checkin clean filter (`text`, `crlf`, `eol`, `core.autocrlf`) to `data`
/// for `user_path`. Returns `Some(converted)` if any bytes changed, or `None` if unchanged.
fn clean_blob_for_checkin(repo: &Repo, user_path: &str, data: &[u8]) -> Option<Vec<u8>> {
    let rel = repo.rel_path(user_path).ok()?;
    let mut stack = AttributeStack::new();
    let _ = stack.load_global(repo.config());
    if let Ok(wt) = repo.work_tree() {
        let mut dir_prefixes: Vec<String> = vec![String::new()];
        let parts: Vec<&str> = rel.split('/').collect();
        if parts.len() > 1 {
            let mut cur = String::new();
            for p in &parts[..parts.len() - 1] {
                if !cur.is_empty() {
                    cur.push('/');
                }
                cur.push_str(p);
                dir_prefixes.push(cur.clone());
            }
        }
        for dir in &dir_prefixes {
            let attr_path = if dir.is_empty() {
                wt.join(".gitattributes")
            } else {
                wt.join(dir).join(".gitattributes")
            };
            if attr_path.is_file() {
                let _ = stack.add_file(Path::new(dir), &attr_path);
            }
        }
    }
    let _ = stack.add_info_attributes(repo.paths());

    let text_attr = stack.get(rel.as_bytes(), "text");
    let crlf_attr = stack.get(rel.as_bytes(), "crlf");
    let eol_attr = stack.get(rel.as_bytes(), "eol");

    let is_binary = |buf: &[u8]| buf[..buf.len().min(8000)].contains(&0);

    let should_convert = match (&text_attr, &crlf_attr, &eol_attr) {
        (AttributeValue::Unset, _, _) => false,
        (AttributeValue::Unspecified, AttributeValue::Unset, _) => false,
        (AttributeValue::Set, _, _) | (_, AttributeValue::Set, _) => true,
        (_, _, AttributeValue::Value(v)) if v.eq_ignore_ascii_case("lf") || v.eq_ignore_ascii_case("crlf") => true,
        (AttributeValue::Value(v), _, _) if v.eq_ignore_ascii_case("auto") => !is_binary(data),
        (_, AttributeValue::Value(v), _) if v.eq_ignore_ascii_case("auto") => !is_binary(data),
        _ => {
            let autocrlf = repo.config().get("core.autocrlf").unwrap_or_default();
            if autocrlf.eq_ignore_ascii_case("true") || autocrlf.eq_ignore_ascii_case("input") {
                !is_binary(data)
            } else {
                false
            }
        }
    };

    if !should_convert {
        return None;
    }

    // Check if any `\r\n` exists before allocating.
    if !data.windows(2).any(|w| w == b"\r\n") {
        return None;
    }
    let mut out = Vec::with_capacity(data.len());
    let mut idx = 0;
    while idx < data.len() {
        if idx + 1 < data.len() && data[idx] == b'\r' && data[idx + 1] == b'\n' {
            out.push(b'\n');
            idx += 2;
        } else {
            out.push(data[idx]);
            idx += 1;
        }
    }
    Some(out)
}

// ============================================================================
// `git mktree`
// ============================================================================

fn cmd_mktree(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    mktree_with_io(opts, args, stdin.lock(), &mut out)?;
    out.flush()?;
    Ok(0)
}

fn mktree_with_io<R: BufRead, W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    mut stdin: R,
    out: &mut W,
) -> Result<(), CliError> {
    let mut nul_term = false;
    let mut allow_missing = false;
    let mut batch = false;

    for arg in args {
        match arg.as_str() {
            "-z" => nul_term = true,
            "--missing" => allow_missing = true,
            "--batch" => batch = true,
            "-h" | "--help" => {
                writeln!(out, "usage: git mktree [-z] [--missing] [--batch]")?;
                return Ok(());
            }
            "--" => break,
            other => return Err(CliError::usage(format!("unknown option: {}", other))),
        }
    }

    let repo = Repo::open(opts)?;
    let delim = if nul_term { b'\0' } else { b'\n' };

    loop {
        let mut tree = Tree::new();
        let mut saw_any_record = false;
        let mut hit_eof = false;
        let mut buf = Vec::new();

        loop {
            buf.clear();
            let n = stdin.read_until(delim, &mut buf)?;
            if n == 0 {
                hit_eof = true;
                break;
            }
            if buf.last() == Some(&delim) {
                buf.pop();
            }
            if !nul_term && buf.last() == Some(&b'\r') {
                buf.pop();
            }
            if buf.is_empty() {
                if batch {
                    saw_any_record = true;
                    break;
                } else {
                    continue;
                }
            }
            saw_any_record = true;
            let entry = parse_mktree_line(&buf, nul_term, allow_missing, repo.odb())?;
            tree.insert(entry);
        }

        if batch && hit_eof && !saw_any_record {
            break;
        }
        let payload = tree.serialize();
        let oid = write_object_and_freshen(repo.odb(), ObjectKind::Tree, &payload)?;
        writeln!(out, "{}", oid)?;

        if !batch || hit_eof {
            break;
        }
    }
    Ok(())
}

fn parse_mktree_line(
    line: &[u8],
    nul_term: bool,
    allow_missing: bool,
    odb: &Odb,
) -> Result<TreeEntry, CliError> {
    let tab_pos = line
        .iter()
        .position(|&b| b == b'\t')
        .ok_or_else(|| CliError::fatal("input format error: missing tab"))?;
    let meta = std::str::from_utf8(&line[..tab_pos])
        .map_err(|_| CliError::fatal("input format error: invalid UTF-8 metadata"))?;
    let mut parts = meta.split_whitespace();
    let mode_str = parts
        .next()
        .ok_or_else(|| CliError::fatal("input format error: missing mode"))?;
    let type_str = parts
        .next()
        .ok_or_else(|| CliError::fatal("input format error: missing type"))?;
    let oid_str = parts
        .next()
        .ok_or_else(|| CliError::fatal("input format error: missing object id"))?;
    // Allow optional size column (from `ls-tree -l`).
    let mode = parse_octal_mode(mode_str)
        .ok_or_else(|| CliError::fatal(format!("input format error: invalid mode {}", mode_str)))?;
    let expected_type = mode_object_type(mode);
    if type_str != expected_type {
        return Err(CliError::fatal(format!(
            "entry mode {} does not match type {}",
            mode_str, type_str
        )));
    }
    let oid = ObjectId::from_hex(oid_str)
        .map_err(|_| CliError::fatal(format!("input format error: invalid sha1 {}", oid_str)))?;

    let raw_name = &line[tab_pos + 1..];
    let name_bytes = if !nul_term && raw_name.first() == Some(&b'"') {
        let s = std::str::from_utf8(raw_name)
            .map_err(|_| CliError::fatal("input format error: invalid UTF-8 quoted path"))?;
        unquote_c_style(s)?
    } else {
        raw_name.to_vec()
    };

    if name_bytes.contains(&b'/') {
        return Err(CliError::fatal(format!(
            "path {} contains slash",
            String::from_utf8_lossy(&name_bytes)
        )));
    }
    if name_bytes.is_empty() || name_bytes.contains(&0) {
        return Err(CliError::fatal(format!(
            "invalid tree entry name '{}'",
            String::from_utf8_lossy(&name_bytes)
        )));
    }

    // Validate referenced object exists & matches type unless `--missing` or gitlink (`160000`).
    if !allow_missing && mode != FileMode::Gitlink {
        let Some((actual_kind, _)) = odb.read_header(&oid)? else {
            return Err(CliError::fatal(format!(
                "entry {} ({}) not found in object database",
                String::from_utf8_lossy(&name_bytes),
                oid
            )));
        };
        if actual_kind.as_str() != expected_type {
            return Err(CliError::fatal(format!(
                "entry {} has type {} but object {} is {}",
                String::from_utf8_lossy(&name_bytes),
                expected_type,
                oid,
                actual_kind.as_str()
            )));
        }
    }

    Ok(TreeEntry::new(mode, name_bytes, oid))
}

// ============================================================================
// `git mktag`
// ============================================================================

fn cmd_mktag(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    mktag_with_io(opts, args, stdin.lock(), &mut out)?;
    out.flush()?;
    Ok(0)
}

fn mktag_with_io<R: BufRead, W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    mut stdin: R,
    out: &mut W,
) -> Result<(), CliError> {
    let mut strict = true;
    for arg in args {
        match arg.as_str() {
            "--strict" => strict = true,
            "--no-strict" => strict = false,
            "-h" | "--help" => {
                writeln!(out, "usage: git mktag [--strict | --no-strict]")?;
                return Ok(());
            }
            "--" => break,
            other => return Err(CliError::usage(format!("unknown option: {}", other))),
        }
    }

    let repo = Repo::open(opts)?;
    let mut raw = Vec::new();
    stdin.read_to_end(&mut raw)?;

    validate_mktag_payload(&raw, strict, repo.odb())?;
    let oid = write_object_and_freshen(repo.odb(), ObjectKind::Tag, &raw)?;
    writeln!(out, "{}", oid)?;
    Ok(())
}

fn validate_mktag_payload(raw: &[u8], strict: bool, odb: &Odb) -> Result<(), CliError> {
    if raw.contains(&0) {
        return Err(CliError::fatal("tag contains NUL byte"));
    }

    let tag = Tag::parse(raw)
        .map_err(|e| CliError::fatal(format!("error: invalid tag format: {}", e)))?;

    // Check target object exists and matches declared type.
    if strict {
        let Some((actual_kind, _)) = odb.read_header(tag.object())? else {
            return Err(CliError::fatal(format!(
                "error: object {} does not exist",
                tag.object()
            )));
        };
        if actual_kind != tag.target_kind() {
            return Err(CliError::fatal(format!(
                "error: object {} is a {}, not a {}",
                tag.object(),
                actual_kind.as_str(),
                tag.target_kind().as_str()
            )));
        }

        // Strict header ordering and refname check (`object`, `type`, `tag`, optional `tagger`).
        let header_end = raw
            .windows(2)
            .position(|w| w == b"\n\n")
            .unwrap_or(raw.len());
        let header_bytes = &raw[..header_end];
        let lines: Vec<&[u8]> = header_bytes.split(|&b| b == b'\n').collect();
        if lines.len() < 3 {
            return Err(CliError::fatal("error: incomplete tag header"));
        }
        if !lines[0].starts_with(b"object ") || lines[0].len() != 7 + 40 {
            return Err(CliError::fatal("error: bad object line in tag"));
        }
        if !lines[1].starts_with(b"type ") {
            return Err(CliError::fatal("error: bad type line in tag"));
        }
        if !lines[2].starts_with(b"tag ") {
            return Err(CliError::fatal("error: bad tag line in tag"));
        }
        let tag_name = std::str::from_utf8(tag.name_bytes())
            .map_err(|_| CliError::fatal("error: invalid UTF-8 tag name"))?;
        if tag_name.is_empty()
            || tag_name.starts_with(' ')
            || tag_name.ends_with(' ')
            || RefName::check_format(
                &format!("refs/tags/{}", tag_name),
                CheckRefFormatOptions::default(),
            )
            .is_err()
        {
            return Err(CliError::fatal(format!(
                "error: bad tag name '{}'",
                tag_name
            )));
        }
        if lines.len() >= 4 {
            if !lines[3].starts_with(b"tagger ") {
                return Err(CliError::fatal("error: unexpected header line in tag"));
            }
            if tag.tagger().is_none() {
                return Err(CliError::fatal("error: malformed tagger line"));
            }
        }
        if lines.len() > 4 {
            return Err(CliError::fatal("error: extra header lines in tag"));
        }
    }

    Ok(())
}

// ============================================================================
// `git write-tree`
// ============================================================================

fn cmd_write_tree(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    write_tree_with_io(opts, args, &mut out)?;
    out.flush()?;
    Ok(0)
}

fn write_tree_with_io<W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    out: &mut W,
) -> Result<(), CliError> {
    let mut missing_ok = false;
    let mut prefix: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--missing-ok" => {
                missing_ok = true;
                i += 1;
            }
            "--prefix" => {
                prefix = Some(
                    args.get(i + 1)
                        .ok_or_else(|| CliError::usage("option `--prefix' requires a value"))?
                        .clone(),
                );
                i += 2;
            }
            "-h" | "--help" => {
                writeln!(
                    out,
                    "usage: git write-tree [--missing-ok] [--prefix=<prefix>/]"
                )?;
                return Ok(());
            }
            "--" => break,
            other if other.starts_with("--prefix=") => {
                prefix = Some(other["--prefix=".len()..].to_string());
                i += 1;
            }
            other => return Err(CliError::usage(format!("unknown option: {}", other))),
        }
    }

    let repo = Repo::open(opts)?;
    let mut index = if repo.index_path().exists() {
        repo.index()?
    } else {
        Index::new()
    };

    if index.has_conflicts() {
        for p in index.unmerged_paths() {
            eprintln!("{}: needs merge", String::from_utf8_lossy(&p));
        }
        return Err(CliError::fatal("git-write-tree: error building trees"));
    }

    for entry in index.entries() {
        if entry.flags().intent_to_add() {
            continue;
        }
        if *entry.id() == ObjectId::null() {
            return Err(CliError::fatal(format!(
                "invalid object {} for '{}'",
                entry.id(),
                String::from_utf8_lossy(entry.path())
            )));
        }
        if !missing_ok && entry.mode() != FileMode::Gitlink.to_octal() && !repo.odb().exists(entry.id())? {
            return Err(CliError::fatal(format!(
                "invalid object {} for '{}'",
                entry.id(),
                String::from_utf8_lossy(entry.path())
            )));
        }
    }

    let root_tree_oid = match crate::cmd::index::write_tree_and_cache_ignoring_ita(&mut index, repo.odb()) {
        Ok(oid) => oid,
        Err(e) if is_odb_permission_denied_idx(&e) => {
            emit_odb_permission_denied(&repo);
            return Err(CliError::fatal("git-write-tree: error building trees"));
        }
        Err(e) => return Err(CliError::from(e)),
    };
    freshen_tree_objects(repo.odb(), &root_tree_oid);
    if !repo.no_optional_locks() && repo.index_path().exists() {
        let _ = index.write(repo.index_path(), &IndexWriteOptions::default());
    }
    adjust_shared_perm_repo(&repo)?;

    let result_oid = if let Some(ref pfx) = prefix {
        let trimmed = pfx.trim_matches('/');
        if trimmed.is_empty() {
            root_tree_oid
        } else {
            let parts: Vec<String> = trimmed.split('/').map(str::to_string).collect();
            match lookup_path_in_tree(repo.odb(), &root_tree_oid, &parts)? {
                TreeLookup::Entry(FileMode::Tree, oid) => oid,
                _ => {
                    return Err(CliError::fatal(format!(
                        "git-write-tree: prefix {} not found",
                        pfx
                    )));
                }
            }
        }
    } else {
        root_tree_oid
    };

    writeln!(out, "{}", result_oid)?;
    Ok(())
}

// ============================================================================
// `git commit-tree`
// ============================================================================

fn cmd_commit_tree(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    commit_tree_with_io(opts, args, stdin.lock(), &mut out)?;
    out.flush()?;
    Ok(0)
}

fn commit_tree_with_io<R: BufRead, W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    mut stdin: R,
    out: &mut W,
) -> Result<(), CliError> {
    let mut parent_specs: Vec<String> = Vec::new();
    let mut message_parts: Vec<String> = Vec::new();
    let mut saw_message_opt = false;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-p" => {
                let p = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `-p' requires a value"))?;
                parent_specs.push(p.clone());
                i += 2;
            }
            "-m" => {
                let m = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `-m' requires a value"))?;
                saw_message_opt = true;
                message_parts.push(m.clone());
                i += 2;
            }
            "-F" => {
                let f = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `-F' requires a value"))?;
                saw_message_opt = true;
                let text = if f == "-" {
                    let mut buf = String::new();
                    stdin.read_to_string(&mut buf)?;
                    buf
                } else {
                    fs::read_to_string(f).map_err(|e| {
                        CliError::fatal(format!("cannot read message file '{}': {}", f, e))
                    })?
                };
                message_parts.push(text);
                i += 2;
            }
            "--no-gpg-sign" => {
                i += 1;
            }
            "-h" | "--help" => {
                writeln!(
                    out,
                    "usage: git commit-tree [(-p <parent>)...] [(-m <message>)...] [(-F <file>)...] <tree>"
                )?;
                return Ok(());
            }
            "--" => {
                positional.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with("-p") && other.len() > 2 => {
                parent_specs.push(other[2..].to_string());
                i += 1;
            }
            other if other.starts_with("-m") && other.len() > 2 => {
                saw_message_opt = true;
                message_parts.push(other[2..].to_string());
                i += 1;
            }
            other if other.starts_with("-F") && other.len() > 2 => {
                let f = &other[2..];
                saw_message_opt = true;
                let text = if f == "-" {
                    let mut buf = String::new();
                    stdin.read_to_string(&mut buf)?;
                    buf
                } else {
                    fs::read_to_string(f).map_err(|e| {
                        CliError::fatal(format!("cannot read message file '{}': {}", f, e))
                    })?
                };
                message_parts.push(text);
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                positional.push(args[i].clone());
                i += 1;
            }
        }
    }

    if positional.len() != 1 {
        return Err(CliError::usage("must give exactly one tree"));
    }

    let repo = Repo::open(opts)?;
    let tree_ref = crate::cmd::rev_parse::resolve_rev_with_hint(
        &repo,
        None,
        &positional[0],
        crate::cmd::rev_parse::DisambiguateHint::Tree,
    )?;
    let tree_oid = peel_to_tree(repo.odb(), &tree_ref)?;

    let mut parents: Vec<ObjectId> = Vec::new();
    for ps in &parent_specs {
        let p_ref = crate::cmd::rev_parse::resolve_rev_with_hint(
            &repo,
            None,
            ps,
            crate::cmd::rev_parse::DisambiguateHint::Commit,
        )?;
        let p_oid = peel_to_commit(repo.odb(), &p_ref)?;
        if parents.contains(&p_oid) {
            eprintln!("duplicate parent {} ignored", p_oid);
        } else {
            parents.push(p_oid);
        }
    }

    let message = if saw_message_opt {
        let mut combined = String::new();
        for part in message_parts {
            if !combined.is_empty() {
                combined.push('\n');
            }
            combined.push_str(&part);
            if !combined.ends_with('\n') {
                combined.push('\n');
            }
        }
        combined
    } else {
        let mut buf = String::new();
        stdin.read_to_string(&mut buf)?;
        buf
    };

    let resolver = IdentResolver::new(repo.config());
    let author = resolver.resolve_author(None, None)?;
    let committer = resolver.resolve_committer(None)?;

    let mut extra_headers: Vec<(String, String)> = Vec::new();
    if let Some(enc) = repo.config().get("i18n.commitencoding") {
        let trimmed = enc.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("utf-8") {
            extra_headers.push(("encoding".to_string(), trimmed.to_string()));
        }
    }

    let commit = Commit::new(tree_oid, parents, author, committer, extra_headers, message);
    let oid = write_object_and_freshen(repo.odb(), ObjectKind::Commit, &commit.serialize())?;
    writeln!(out, "{}", oid)?;
    Ok(())
}

// ============================================================================
// `git ls-tree`
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
enum LsTreeFormat {
    Default,
    Long,
    NameOnly,
    NameStatus,
    ObjectOnly,
    Custom(String),
}

fn cmd_ls_tree(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    ls_tree_with_io(opts, args, &mut out)?;
    out.flush()?;
    Ok(0)
}

fn ls_tree_with_io<W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    out: &mut W,
) -> Result<(), CliError> {
    let mut show_tree_only = false; // -d
    let mut recurse = false; // -r
    let mut show_trees_in_recurse = false; // -t
    let mut nul_term = false; // -z
    let mut full_name = false; // --full-name
    let mut full_tree = false; // --full-tree
    let mut abbrev: Option<Option<usize>> = None; // Some(None) => default abbrev, Some(Some(n)) => n
    let mut format = LsTreeFormat::Default;
    let mut saw_fmt_opt = false;
    let mut positional: Vec<String> = Vec::new();

    let set_fmt = |slot: &mut LsTreeFormat,
                   saw: &mut bool,
                   new_fmt: LsTreeFormat|
     -> Result<(), CliError> {
        if *saw && *slot != new_fmt {
            return Err(CliError::usage(
                "options `--long', `--name-only', `--object-only', and `--format' cannot be used together",
            ));
        }
        *slot = new_fmt;
        *saw = true;
        Ok(())
    };

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-d" => {
                show_tree_only = true;
                i += 1;
            }
            "-r" => {
                recurse = true;
                i += 1;
            }
            "-t" => {
                show_trees_in_recurse = true;
                i += 1;
            }
            "-l" | "--long" => {
                set_fmt(&mut format, &mut saw_fmt_opt, LsTreeFormat::Long)?;
                i += 1;
            }
            "-z" => {
                nul_term = true;
                i += 1;
            }
            "--name-only" => {
                set_fmt(&mut format, &mut saw_fmt_opt, LsTreeFormat::NameOnly)?;
                i += 1;
            }
            "--name-status" => {
                set_fmt(&mut format, &mut saw_fmt_opt, LsTreeFormat::NameStatus)?;
                i += 1;
            }
            "--object-only" => {
                set_fmt(&mut format, &mut saw_fmt_opt, LsTreeFormat::ObjectOnly)?;
                i += 1;
            }
            "--full-name" => {
                full_name = true;
                i += 1;
            }
            "--full-tree" => {
                full_tree = true;
                full_name = true;
                i += 1;
            }
            "--abbrev" => {
                abbrev = Some(None);
                i += 1;
            }
            "--no-abbrev" => {
                abbrev = None;
                i += 1;
            }
            "--format" => {
                let f = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--format' requires a value"))?
                    .clone();
                set_fmt(&mut format, &mut saw_fmt_opt, LsTreeFormat::Custom(f))?;
                i += 2;
            }
            "-h" | "--help" => {
                writeln!(
                    out,
                    "usage: git ls-tree [<options>] <tree-ish> [<path>...]"
                )?;
                return Ok(());
            }
            "--" => {
                positional.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with("--abbrev=") => {
                let val = &other["--abbrev=".len()..];
                let n: usize = val
                    .parse()
                    .map_err(|_| CliError::usage(format!("invalid --abbrev value '{}'", val)))?;
                abbrev = Some(Some(n));
                i += 1;
            }
            other if other.starts_with("--format=") => {
                let f = other["--format=".len()..].to_string();
                set_fmt(&mut format, &mut saw_fmt_opt, LsTreeFormat::Custom(f))?;
                i += 1;
            }
            // Combined short flags like `-rt`, `-rl`, `-rdz`, `-rz`
            other
                if other.starts_with('-')
                    && !other.starts_with("--")
                    && other.len() > 2
                    && other[1..].bytes().all(|b| matches!(b, b'd' | b'r' | b't' | b'l' | b'z')) =>
            {
                for b in other[1..].bytes() {
                    match b {
                        b'd' => show_tree_only = true,
                        b'r' => recurse = true,
                        b't' => show_trees_in_recurse = true,
                        b'l' => set_fmt(&mut format, &mut saw_fmt_opt, LsTreeFormat::Long)?,
                        b'z' => nul_term = true,
                        _ => unreachable!(),
                    }
                }
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                positional.push(args[i].clone());
                i += 1;
            }
        }
    }

    if positional.is_empty() {
        return Err(CliError::usage(
            "usage: git ls-tree [<options>] <tree-ish> [<path>...]",
        ));
    }

    let repo = Repo::open(opts)?;
    let tree_ref = resolve_object_fast(&repo, &positional[0])?;
    let root_tree_oid = peel_to_tree(repo.odb(), &tree_ref)?;
    let raw_paths = &positional[1..];

    // Determine effective prefix and path filter patterns.
    let prefix = if full_tree { "" } else { repo.prefix() };
    let display_prefix = if full_name || full_tree {
        ""
    } else {
        repo.prefix()
    };

    // Build literal pathspecs (preserving trailing slash semantics: `dir/` means descend into `dir`).
    let mut filter_specs: Vec<LsTreePattern> = Vec::new();
    if raw_paths.is_empty() {
        if !prefix.is_empty() {
            filter_specs.push(LsTreePattern::from_raw(prefix, "")?);
        }
    } else {
        for p in raw_paths {
            filter_specs.push(LsTreePattern::from_raw(p, prefix)?);
        }
    }

    let mut ctx = LsTreeCtx {
        repo: &repo,
        show_tree_only,
        recurse,
        show_trees_in_recurse,
        nul_term,
        abbrev,
        format: &format,
        display_prefix,
        filters: &filter_specs,
    };

    walk_ls_tree(&mut ctx, &root_tree_oid, "", out)?;
    Ok(())
}

struct LsTreePattern {
    /// Normalized repo-relative path without trailing slash (empty means root).
    norm: String,
    /// True if user supplied a trailing `/` (meaning list contents inside directory).
    trailing_slash: bool,
}

impl LsTreePattern {
    /// Parses an `ls-tree` pathspec literally (matching Git's `PATHSPEC_LITERAL_PATH`),
    /// permitting only `:/` / `:(top)` / `:(literal)` magic and rejecting unsupported magic.
    fn from_raw(raw: &str, prefix: &str) -> Result<Self, CliError> {
        let mut eff_prefix = prefix;
        let body: &str = if let Some(rest) = raw.strip_prefix(":/") {
            eff_prefix = "";
            rest
        } else if let Some(rest) = raw.strip_prefix(":(") {
            let close = rest.find(')').ok_or_else(|| {
                CliError::fatal(format!("Invalid pathspec magic on '{}'", raw))
            })?;
            let magic_list = &rest[..close];
            let tail = &rest[close + 1..];
            for item in magic_list.split(',').filter(|s| !s.is_empty()) {
                match item {
                    "top" => eff_prefix = "",
                    "literal" => {}
                    other => {
                        return Err(CliError::fatal(format!(
                            "{}: pathspec magic not supported by this command: '{}'",
                            raw, other
                        )));
                    }
                }
            }
            tail
        } else if raw.starts_with(":!") || raw.starts_with(":^") {
            return Err(CliError::fatal(format!(
                "{}: pathspec magic not supported by this command: 'exclude' (mnemonic: '!')",
                raw
            )));
        } else {
            raw
        };

        let trailing_slash = body.is_empty()
            || body.ends_with('/')
            || body == "."
            || body == ".."
            || body.ends_with("/.")
            || body.ends_with("/..");

        let trimmed = body.trim_end_matches('/');
        let norm = if trimmed.is_empty() || trimmed == "." {
            eff_prefix.trim_matches('/').to_string()
        } else {
            crate::cli_util::adjust_path_for_prefix(eff_prefix, trimmed)?
        };

        Ok(LsTreePattern {
            norm,
            trailing_slash,
        })
    }

    /// True if this pattern directly matches `entry_path` (a repo-relative path).
    fn matches_entry(&self, entry_path: &str, _is_dir: bool) -> bool {
        if self.norm.is_empty() {
            return true;
        }
        if entry_path == self.norm {
            // Trailing slash requires a directory whose contents are listed (never emit the
            // matching entry itself, and never match a non-directory such as `1.txt/`).
            return !self.trailing_slash;
        }
        entry_path.starts_with(&format!("{}/", self.norm))
    }

    /// True if we need to descend into directory `dir_path` to find matches for this pattern.
    fn should_descend(&self, dir_path: &str) -> bool {
        if self.norm.is_empty() {
            return false;
        }
        if dir_path == self.norm {
            return self.trailing_slash;
        }
        self.norm.starts_with(&format!("{}/", dir_path))
    }

    /// True if `dir_path` is strictly inside `self.norm` (already matched an ancestor).
    fn is_inside(&self, dir_path: &str) -> bool {
        if self.norm.is_empty() {
            return true;
        }
        dir_path.starts_with(&format!("{}/", self.norm))
    }
}

struct LsTreeCtx<'a> {
    repo: &'a Repo,
    show_tree_only: bool,
    recurse: bool,
    show_trees_in_recurse: bool,
    nul_term: bool,
    abbrev: Option<Option<usize>>,
    format: &'a LsTreeFormat,
    display_prefix: &'a str,
    filters: &'a [LsTreePattern],
}

fn walk_ls_tree<W: Write>(
    ctx: &mut LsTreeCtx<'_>,
    tree_oid: &ObjectId,
    base_path: &str,
    out: &mut W,
) -> Result<(), CliError> {
    let obj = ctx
        .repo
        .odb()
        .read(tree_oid)?
        .ok_or_else(|| CliError::fatal(format!("missing tree object {}", tree_oid)))?;
    let tree = Tree::parse(obj.data())?;

    for entry in tree.entries() {
        let name = String::from_utf8_lossy(entry.name());
        let full_path = if base_path.is_empty() {
            name.into_owned()
        } else {
            format!("{}/{}", base_path, name)
        };
        let is_dir = entry.mode() == FileMode::Tree;

        if ctx.filters.is_empty() {
            // No path filter: emit / recurse directly according to -d / -r / -t.
            if is_dir {
                if ctx.show_tree_only {
                    emit_ls_tree_entry(ctx, entry, &full_path, out)?;
                    if ctx.recurse {
                        walk_ls_tree(ctx, entry.id(), &full_path, out)?;
                    }
                } else if ctx.recurse {
                    if ctx.show_trees_in_recurse {
                        emit_ls_tree_entry(ctx, entry, &full_path, out)?;
                    }
                    walk_ls_tree(ctx, entry.id(), &full_path, out)?;
                } else {
                    emit_ls_tree_entry(ctx, entry, &full_path, out)?;
                }
            } else if !ctx.show_tree_only {
                emit_ls_tree_entry(ctx, entry, &full_path, out)?;
            }
        } else {
            let matched = ctx.filters.iter().any(|f| f.matches_entry(&full_path, is_dir));
            let need_descend = is_dir
                && (ctx.filters.iter().any(|f| f.should_descend(&full_path))
                    || (ctx.recurse && (matched || ctx.filters.iter().any(|f| f.is_inside(&full_path)))));

            if is_dir {
                if matched {
                    let emit_self = if ctx.show_tree_only {
                        true
                    } else if ctx.recurse {
                        ctx.show_trees_in_recurse
                    } else {
                        !need_descend || ctx.show_trees_in_recurse
                    };
                    if emit_self {
                        emit_ls_tree_entry(ctx, entry, &full_path, out)?;
                    }
                }
                if need_descend && (!ctx.show_tree_only || !matched || ctx.recurse) {
                    walk_ls_tree(ctx, entry.id(), &full_path, out)?;
                }
            } else if matched && !ctx.show_tree_only {
                emit_ls_tree_entry(ctx, entry, &full_path, out)?;
            }
        }
    }
    Ok(())
}

fn emit_ls_tree_entry<W: Write>(
    ctx: &LsTreeCtx<'_>,
    entry: &TreeEntry,
    full_path: &str,
    out: &mut W,
) -> Result<(), CliError> {
    let rel_display = if ctx.display_prefix.is_empty() {
        full_path.to_string()
    } else {
        crate::repo::relative_to_prefix(ctx.display_prefix, full_path)
    };
    let rendered_path = if ctx.nul_term {
        rel_display
    } else {
        quote_path_for_config(rel_display.as_bytes(), ctx.repo.config())
    };
    let oid_str = match ctx.abbrev {
        None => entry.id().to_hex(),
        Some(req_len) => abbrev_oid(ctx.repo.odb(), ctx.repo.config(), entry.id(), req_len),
    };
    let mode_str = format_mode_octal(entry.mode());
    let type_str = mode_object_type(entry.mode());
    let term = if ctx.nul_term { b'\0' } else { b'\n' };

    let blob_size = || -> Result<Option<u64>, CliError> {
        if entry.mode() == FileMode::Tree || entry.mode() == FileMode::Gitlink {
            return Ok(None);
        }
        let sz = ctx
            .repo
            .odb()
            .read_header(entry.id())?
            .map(|(_, s)| s)
            .unwrap_or(0);
        Ok(Some(sz))
    };

    match ctx.format {
        LsTreeFormat::Default => {
            write!(out, "{} {} {}\t{}", mode_str, type_str, oid_str, rendered_path)?;
        }
        LsTreeFormat::Long => {
            let sz_str = match blob_size()? {
                Some(sz) => format!("{:>7}", sz),
                None => format!("{:>7}", "-"),
            };
            write!(
                out,
                "{} {} {} {}\t{}",
                mode_str, type_str, oid_str, sz_str, rendered_path
            )?;
        }
        LsTreeFormat::NameOnly | LsTreeFormat::NameStatus => {
            out.write_all(rendered_path.as_bytes())?;
        }
        LsTreeFormat::ObjectOnly => {
            out.write_all(oid_str.as_bytes())?;
        }
        LsTreeFormat::Custom(fmt) => {
            let expanded = format_ls_tree_custom(
                fmt,
                mode_str,
                type_str,
                &oid_str,
                &rendered_path,
                &blob_size,
            )?;
            out.write_all(&expanded)?;
        }
    }
    out.write_all(&[term])?;
    Ok(())
}

fn format_ls_tree_custom<F>(
    fmt: &str,
    mode_str: &str,
    type_str: &str,
    oid_str: &str,
    rendered_path: &str,
    blob_size: &F,
) -> Result<Vec<u8>, CliError>
where
    F: Fn() -> Result<Option<u64>, CliError>,
{
    let mut out: Vec<u8> = Vec::with_capacity(fmt.len() + 64);
    let bytes = fmt.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'%' {
                out.push(b'%');
                i += 2;
                continue;
            }
            if i + 3 < bytes.len() && bytes[i + 1] == b'x' {
                if let Ok(hex_str) = std::str::from_utf8(&bytes[i + 2..i + 4]) {
                    if let Ok(val) = u8::from_str_radix(hex_str, 16) {
                        out.push(val);
                        i += 4;
                        continue;
                    }
                }
            }
            if i + 1 < bytes.len() && bytes[i + 1] == b'(' {
                if let Some(end_rel) = fmt[i + 2..].find(')') {
                    let atom = &fmt[i + 2..i + 2 + end_rel];
                    match atom {
                        "objectmode" => out.extend_from_slice(mode_str.as_bytes()),
                        "objecttype" => out.extend_from_slice(type_str.as_bytes()),
                        "objectname" => out.extend_from_slice(oid_str.as_bytes()),
                        "objectsize" => {
                            let s = match blob_size()? {
                                Some(sz) => sz.to_string(),
                                None => "-".to_string(),
                            };
                            out.extend_from_slice(s.as_bytes());
                        }
                        "objectsize:padded" => {
                            let s = match blob_size()? {
                                Some(sz) => format!("{:>7}", sz),
                                None => format!("{:>7}", "-"),
                            };
                            out.extend_from_slice(s.as_bytes());
                        }
                        "path" => out.extend_from_slice(rendered_path.as_bytes()),
                        other => {
                            return Err(CliError::fatal(format!(
                                "bad ls-tree format: element '{}' does not exist",
                                other
                            )));
                        }
                    }
                    i += 2 + end_rel + 1;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    Ok(out)
}

// ============================================================================
// `git unpack-file`
// ============================================================================

fn cmd_unpack_file(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    unpack_file_with_io(opts, args, &mut out)?;
    out.flush()?;
    Ok(0)
}

fn unpack_file_with_io<W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    out: &mut W,
) -> Result<(), CliError> {
    if args.len() != 1 || args[0] == "-h" || args[0] == "--help" {
        return Err(CliError::usage("usage: git unpack-file <blob>"));
    }
    let repo = Repo::open(opts)?;
    let oid = resolve_object_fast(&repo, &args[0])?;
    let obj = repo
        .odb()
        .read(&oid)?
        .ok_or_else(|| CliError::fatal(format!("Not a valid object name {}", args[0])))?;
    if obj.kind() != ObjectKind::Blob {
        return Err(CliError::fatal(format!(
            "Not a valid blob object: {}",
            args[0]
        )));
    }

    let pid = std::process::id();
    let base_dir = repo.cwd();
    for attempt in 0..1000u64 {
        let seq = UNPACK_SEQ.fetch_add(1, Ordering::Relaxed);
        let suffix = encode_base36((pid as u64).wrapping_mul(2654435761) ^ seq ^ attempt);
        let fname = format!(".merge_file_{}", &suffix[..6]);
        let path = base_dir.join(&fname);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut f) => {
                f.write_all(obj.data())?;
                writeln!(out, "{}", fname)?;
                return Ok(());
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(CliError::from(e)),
        }
    }
    Err(CliError::fatal("unable to create temporary merge file"))
}

fn encode_base36(mut v: u64) -> String {
    const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut out = String::with_capacity(8);
    for _ in 0..8 {
        out.push(CHARS[(v as usize) % CHARS.len()] as char);
        v = v.wrapping_div(CHARS.len() as u64).wrapping_add(17);
    }
    out
}

// ============================================================================
// `git count-objects`
// ============================================================================

fn cmd_count_objects(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    count_objects_with_io(opts, args, &mut out)?;
    out.flush()?;
    Ok(0)
}

fn count_objects_with_io<W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    out: &mut W,
) -> Result<(), CliError> {
    let mut verbose = false;
    let mut human = false;

    for arg in args {
        match arg.as_str() {
            "-v" | "--verbose" => verbose = true,
            "-H" | "--human-readable" => human = true,
            "-vH" | "-Hv" => {
                verbose = true;
                human = true;
            }
            "-h" | "--help" => {
                writeln!(
                    out,
                    "usage: git count-objects [-v | --verbose] [-H | --human-readable]"
                )?;
                return Ok(());
            }
            "--" => break,
            other => return Err(CliError::usage(format!("unknown option: {}", other))),
        }
    }

    let (_paths, cwd, obj_dir) = Repo::open_paths_for_inspection(opts)?;

    let mut loose_count: u64 = 0;
    let mut loose_bytes: u64 = 0;
    let mut prune_packable: u64 = 0;
    let mut garbage_count: u64 = 0;
    let mut garbage_bytes: u64 = 0;

    // Collect packed OIDs to compute `prune-packable` (tolerating corrupt `.idx` files so
    // `count-objects -v` can report them instead of aborting).
    let mut packed_oids: HashSet<ObjectId> = HashSet::new();
    let mut in_pack: u64 = 0;
    let mut pack_count: u64 = 0;
    let mut pack_bytes: u64 = 0;
    let mut alternate_dirs: Vec<PathBuf> = Vec::new();

    match Odb::open(&obj_dir) {
        Ok(odb) => {
            for pack in odb.packs() {
                pack_count += 1;
                let idx = pack.index();
                let n = idx.object_count();
                in_pack += n as u64;
                for j in 0..n {
                    if let Ok(id) = idx.id_at(j) {
                        packed_oids.insert(id);
                    }
                }
                if let Ok(m) = fs::metadata(pack.pack_path()) {
                    pack_bytes += m.len();
                }
                if let Ok(m) = fs::metadata(idx.path()) {
                    pack_bytes += m.len();
                }
            }
            for alt in odb.alternates() {
                alternate_dirs.push(alt.objects_dir().to_path_buf());
            }
        }
        Err(_) => {
            let pack_dir = obj_dir.join("pack");
            if let Ok(rd) = fs::read_dir(&pack_dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|e| e.to_str()) != Some("pack") {
                        continue;
                    }
                    let idx_p = p.with_extension("idx");
                    if let Ok(pack) = PackFile::open(&p) {
                        pack_count += 1;
                        let idx = pack.index();
                        let n = idx.object_count();
                        in_pack += n as u64;
                        for j in 0..n {
                            if let Ok(id) = idx.id_at(j) {
                                packed_oids.insert(id);
                            }
                        }
                        if let Ok(m) = fs::metadata(pack.pack_path()) {
                            pack_bytes += m.len();
                        }
                        if let Ok(m) = fs::metadata(idx.path()) {
                            pack_bytes += m.len();
                        }
                    } else if let Ok(idx) = crate::cmd::pack_idx::CliPackIndex::open(&idx_p) {
                        pack_count += 1;
                        let n = idx.object_count();
                        in_pack += n as u64;
                        for j in 0..n {
                            if let Ok(id) = idx.id_at(j) {
                                packed_oids.insert(id);
                            }
                        }
                        if let Ok(m) = fs::metadata(&p) {
                            pack_bytes += m.len();
                        }
                        if let Ok(m) = fs::metadata(&idx_p) {
                            pack_bytes += m.len();
                        }
                    }
                }
            }
            let alt_file = obj_dir.join("info/alternates");
            if let Ok(text) = fs::read_to_string(&alt_file) {
                for line in text.lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() || trimmed.starts_with('#') {
                        continue;
                    }
                    let alt_path = Path::new(trimmed);
                    let resolved = if alt_path.is_absolute() {
                        alt_path.to_path_buf()
                    } else {
                        obj_dir.join(alt_path)
                    };
                    alternate_dirs.push(resolved);
                }
            }
        }
    }

    let canon_cwd = fs::canonicalize(&cwd).unwrap_or_else(|_| cwd.clone());
    let format_disp = |path: &Path| -> String {
        if let Ok(rel) = path.strip_prefix(&cwd) {
            return rel.display().to_string();
        }
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if let Ok(rel) = canon.strip_prefix(&canon_cwd) {
            return rel.display().to_string();
        }
        path.display().to_string()
    };

    // Scan 2-hex fanout directories for loose objects and garbage.
    if let Ok(rd) = fs::read_dir(&obj_dir) {
        for entry_res in rd {
            let Ok(entry) = entry_res else { continue };
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if name_str.len() == 2 && name_str.bytes().all(|b| b.is_ascii_hexdigit()) {
                let sub = entry.path();
                if let Ok(sub_rd) = fs::read_dir(&sub) {
                    for sub_res in sub_rd {
                        let Ok(sub_entry) = sub_res else { continue };
                        let sub_name = sub_entry.file_name();
                        let sub_path = sub_entry.path();
                        let Ok(meta) = fs::metadata(&sub_path) else {
                            continue;
                        };
                        let file_size = disk_bytes(&meta);
                        if let Some(s) = sub_name.to_str() {
                            if s.len() == 38 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
                                let hex = format!("{}{}", name_str, s);
                                if let Ok(oid) = ObjectId::from_hex(&hex) {
                                    loose_count += 1;
                                    loose_bytes += file_size;
                                    if packed_oids.contains(&oid) {
                                        prune_packable += 1;
                                    }
                                    continue;
                                }
                            }
                        }
                        if meta.is_file() {
                            garbage_count += 1;
                            garbage_bytes += file_size;
                            if verbose {
                                eprintln!("warning: garbage found: {}", format_disp(&sub_path));
                            }
                        }
                    }
                }
            } else if name_str == "pack" {
                let pack_dir = entry.path();
                let mut pack_entries: Vec<(String, PathBuf, fs::Metadata)> = Vec::new();
                let mut pack_stems: HashSet<String> = HashSet::new();
                let mut idx_stems: HashSet<String> = HashSet::new();
                if let Ok(pack_rd) = fs::read_dir(&pack_dir) {
                    for p_res in pack_rd {
                        let Ok(p_entry) = p_res else { continue };
                        let p_name = p_entry.file_name();
                        let Some(ps) = p_name.to_str() else { continue };
                        let p_path = p_entry.path();
                        let Ok(meta) = fs::metadata(&p_path) else {
                            continue;
                        };
                        if !meta.is_file() {
                            continue;
                        }
                        if let Some(stem) = ps.strip_suffix(".pack") {
                            pack_stems.insert(stem.to_string());
                        } else if let Some(stem) = ps.strip_suffix(".idx") {
                            idx_stems.insert(stem.to_string());
                        }
                        pack_entries.push((ps.to_string(), p_path, meta));
                    }
                }
                pack_entries.sort_by(|a, b| a.0.cmp(&b.0));

                const KNOWN_PACK_EXTS: &[&str] = &[
                    ".pack",
                    ".idx",
                    ".keep",
                    ".bitmap",
                    ".rev",
                    ".promisor",
                    ".mtimes",
                ];

                for (ps, p_path, meta) in pack_entries {
                    if ps == "multi-pack-index"
                        || (ps.starts_with("multi-pack-index-")
                            && (ps.ends_with(".bitmap") || ps.ends_with(".rev")))
                    {
                        continue;
                    }
                    let matched_ext = KNOWN_PACK_EXTS
                        .iter()
                        .find_map(|ext| ps.strip_suffix(ext).map(|stem| (stem, *ext)));
                    let disp = format_disp(&p_path);
                    match matched_ext {
                        None => {
                            garbage_count += 1;
                            garbage_bytes += disk_bytes(&meta);
                            if verbose {
                                eprintln!("warning: garbage found: {}", disp);
                            }
                        }
                        Some((stem, ".idx")) => {
                            if !pack_stems.contains(stem) {
                                garbage_count += 1;
                                garbage_bytes += disk_bytes(&meta);
                                if verbose {
                                    eprintln!("warning: no corresponding .pack: {}", disp);
                                }
                            } else if meta.len() < 1064 && verbose {
                                eprintln!("error: index file {} is too small", disp);
                            }
                        }
                        Some((stem, ".pack")) => {
                            if !idx_stems.contains(stem) {
                                garbage_count += 1;
                                garbage_bytes += disk_bytes(&meta);
                                if verbose {
                                    eprintln!("warning: no corresponding .idx: {}", disp);
                                }
                            }
                        }
                        Some((stem, _companion)) => {
                            let has_idx = idx_stems.contains(stem);
                            let has_pack = pack_stems.contains(stem);
                            if !has_idx && !has_pack {
                                garbage_count += 1;
                                garbage_bytes += disk_bytes(&meta);
                                if verbose {
                                    eprintln!("warning: no corresponding .idx or .pack: {}", disp);
                                }
                            } else if !has_idx {
                                garbage_count += 1;
                                garbage_bytes += disk_bytes(&meta);
                                if verbose {
                                    eprintln!("warning: no corresponding .idx: {}", disp);
                                }
                            } else if !has_pack {
                                garbage_count += 1;
                                garbage_bytes += disk_bytes(&meta);
                                if verbose {
                                    eprintln!("warning: no corresponding .pack: {}", disp);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let fmt_size = |bytes: u64| -> String {
        if human {
            human_bytes(bytes)
        } else {
            ((bytes + 1023) / 1024).to_string()
        }
    };

    if verbose {
        writeln!(out, "count: {}", loose_count)?;
        writeln!(out, "size: {}", fmt_size(loose_bytes))?;
        writeln!(out, "in-pack: {}", in_pack)?;
        writeln!(out, "packs: {}", pack_count)?;
        writeln!(out, "size-pack: {}", fmt_size(pack_bytes))?;
        writeln!(out, "prune-packable: {}", prune_packable)?;
        writeln!(out, "garbage: {}", garbage_count)?;
        writeln!(out, "size-garbage: {}", fmt_size(garbage_bytes))?;
        for alt in &alternate_dirs {
            writeln!(out, "alternate: {}", alt.display())?;
        }
    } else if human {
        writeln!(
            out,
            "{} objects, {}",
            loose_count,
            human_bytes(loose_bytes)
        )?;
    } else {
        writeln!(
            out,
            "{} objects, {} kilobytes",
            loose_count,
            (loose_bytes + 1023) / 1024
        )?;
    }
    Ok(())
}

fn disk_bytes(meta: &fs::Metadata) -> u64 {
    let blocks = meta.blocks();
    if blocks > 0 {
        blocks * 512
    } else {
        meta.len()
    }
}

fn human_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.2} KiB", b / KIB)
    } else {
        format!("{} bytes", bytes)
    }
}

// ============================================================================
// `git notes`
// ============================================================================

fn cmd_notes(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let code = notes_with_io(opts, args, stdin.lock(), &mut out)?;
    out.flush()?;
    Ok(code)
}

fn notes_with_io<R: BufRead, W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    mut stdin: R,
    out: &mut W,
) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let mut notes_ref_opt: Option<String> = None;
    let mut i = 0;

    // Parse leading `notes` options (`--ref`).
    while i < args.len() {
        match args[i].as_str() {
            "--ref" => {
                notes_ref_opt = Some(
                    args.get(i + 1)
                        .ok_or_else(|| CliError::usage("option `--ref' requires a value"))?
                        .clone(),
                );
                i += 2;
            }
            other if other.starts_with("--ref=") => {
                notes_ref_opt = Some(other["--ref=".len()..].to_string());
                i += 1;
            }
            "-h" | "--help" => {
                writeln!(
                    out,
                    "usage: git notes [--ref <notes-ref>] (list | add | append | copy | show | remove | prune | get-ref) [<args>]"
                )?;
                return Ok(0);
            }
            _ => break,
        }
    }

    let notes_ref = resolve_notes_ref(repo.config(), notes_ref_opt.as_deref());
    let subcmd = args.get(i).map(|s| s.as_str()).unwrap_or("list");
    let sub_args = if i < args.len() { &args[i + 1..] } else { &[] };

    match subcmd {
        "get-ref" => {
            writeln!(out, "{}", notes_ref)?;
            Ok(0)
        }
        "list" => {
            let notes_map = load_notes_map(&repo, &notes_ref)?;
            if let Some(target_spec) = sub_args.first() {
                let target = resolve_object_fast(&repo, target_spec)?;
                if let Some(note_oid) = notes_map.get(&target) {
                    writeln!(out, "{}", note_oid)?;
                    Ok(0)
                } else {
                    Err(CliError::fail(format!(
                        "no note found for object {}.",
                        target
                    )))
                }
            } else {
                for (target, note_oid) in &notes_map {
                    writeln!(out, "{} {}", note_oid, target)?;
                }
                Ok(0)
            }
        }
        "show" => {
            let target_spec = sub_args.first().map(|s| s.as_str()).unwrap_or("HEAD");
            let target = resolve_object_fast(&repo, target_spec)?;
            let notes_map = load_notes_map(&repo, &notes_ref)?;
            if let Some(note_oid) = notes_map.get(&target) {
                let obj = repo
                    .odb()
                    .read(note_oid)?
                    .ok_or_else(|| CliError::fatal(format!("missing note blob {}", note_oid)))?;
                out.write_all(obj.data())?;
                Ok(0)
            } else {
                Err(CliError::fail(format!(
                    "no note found for object {}.",
                    target
                )))
            }
        }
        "add" | "append" => {
            let is_append = subcmd == "append";
            let mut force = false;
            let mut allow_empty = false;
            let mut msg_parts: Vec<Vec<u8>> = Vec::new();
            let mut target_spec: Option<String> = None;

            let mut j = 0;
            while j < sub_args.len() {
                match sub_args[j].as_str() {
                    "-f" | "--force" => {
                        force = true;
                        j += 1;
                    }
                    "--allow-empty" => {
                        allow_empty = true;
                        j += 1;
                    }
                    "-m" | "--message" => {
                        let m = sub_args
                            .get(j + 1)
                            .ok_or_else(|| CliError::usage("option `-m' requires a value"))?;
                        msg_parts.push(m.as_bytes().to_vec());
                        j += 2;
                    }
                    "-F" | "--file" => {
                        let f = sub_args
                            .get(j + 1)
                            .ok_or_else(|| CliError::usage("option `-F' requires a value"))?;
                        let data = if f == "-" {
                            let mut buf = Vec::new();
                            stdin.read_to_end(&mut buf)?;
                            buf
                        } else {
                            fs::read(f).map_err(|e| {
                                CliError::fatal(format!("cannot read '{}': {}", f, e))
                            })?
                        };
                        msg_parts.push(data);
                        j += 2;
                    }
                    "-C" | "--reuse-message" | "-c" | "--reedit-message" => {
                        let spec = sub_args
                            .get(j + 1)
                            .ok_or_else(|| CliError::usage("option `-C' requires a value"))?;
                        let oid = resolve_object_fast(&repo, spec)?;
                        let obj = repo
                            .odb()
                            .read(&oid)?
                            .ok_or_else(|| CliError::fatal(format!("missing object {}", oid)))?;
                        msg_parts.push(obj.into_data());
                        j += 2;
                    }
                    "--" => {
                        if let Some(t) = sub_args.get(j + 1) {
                            target_spec = Some(t.clone());
                        }
                        break;
                    }
                    other if other.starts_with("-m") && other.len() > 2 => {
                        msg_parts.push(other[2..].as_bytes().to_vec());
                        j += 1;
                    }
                    other if other.starts_with("--message=") => {
                        msg_parts.push(other["--message=".len()..].as_bytes().to_vec());
                        j += 1;
                    }
                    other if other.starts_with("--file=") => {
                        let f = &other["--file=".len()..];
                        let data = if f == "-" {
                            let mut buf = Vec::new();
                            stdin.read_to_end(&mut buf)?;
                            buf
                        } else {
                            fs::read(f).map_err(|e| {
                                CliError::fatal(format!("cannot read '{}': {}", f, e))
                            })?
                        };
                        msg_parts.push(data);
                        j += 1;
                    }
                    other if other.starts_with('-') => {
                        return Err(CliError::usage(format!("unknown option: {}", other)));
                    }
                    other => {
                        target_spec = Some(other.to_string());
                        j += 1;
                    }
                }
            }

            let target = resolve_object_fast(&repo, target_spec.as_deref().unwrap_or("HEAD"))?;
            let mut notes_map = load_notes_map(&repo, &notes_ref)?;

            if !is_append && !force && notes_map.contains_key(&target) {
                return Err(CliError::fail(format!(
                    "Cannot add notes. Found existing notes for object {}. Use '-f' to overwrite existing notes",
                    target
                )));
            }

            let mut new_body: Vec<u8> = Vec::new();
            for part in msg_parts {
                if !new_body.is_empty() {
                    if !new_body.ends_with(b"\n") {
                        new_body.push(b'\n');
                    }
                    new_body.push(b'\n');
                }
                new_body.extend_from_slice(&part);
            }
            if !new_body.is_empty() && !new_body.ends_with(b"\n") {
                new_body.push(b'\n');
            }

            if is_append {
                if let Some(existing_oid) = notes_map.get(&target) {
                    if let Some(existing_obj) = repo.odb().read(existing_oid)? {
                        let mut combined = existing_obj.into_data();
                        if !new_body.is_empty() {
                            if !combined.is_empty() {
                                if !combined.ends_with(b"\n") {
                                    combined.push(b'\n');
                                }
                                combined.push(b'\n');
                            }
                            combined.extend_from_slice(&new_body);
                        }
                        new_body = combined;
                    }
                }
            }

            if new_body.is_empty() && !allow_empty {
                if notes_map.remove(&target).is_some() {
                    save_notes_map(
                        &repo,
                        &notes_ref,
                        &notes_map,
                        &format!("Notes removed by 'git notes {}'", subcmd),
                    )?;
                }
            } else {
                let blob_oid = write_object_and_freshen(repo.odb(), ObjectKind::Blob, &new_body)?;
                notes_map.insert(target, blob_oid);
                save_notes_map(
                    &repo,
                    &notes_ref,
                    &notes_map,
                    &format!("Notes added by 'git notes {}'", subcmd),
                )?;
            }
            Ok(0)
        }
        "remove" => {
            let mut ignore_missing = false;
            let mut from_stdin = false;
            let mut specs: Vec<String> = Vec::new();
            for arg in sub_args {
                match arg.as_str() {
                    "--ignore-missing" => ignore_missing = true,
                    "--stdin" => from_stdin = true,
                    "--" => {}
                    other if other.starts_with('-') => {
                        return Err(CliError::usage(format!("unknown option: {}", other)));
                    }
                    other => specs.push(other.to_string()),
                }
            }
            if from_stdin {
                let mut line = String::new();
                loop {
                    line.clear();
                    if stdin.read_line(&mut line)? == 0 {
                        break;
                    }
                    let t = line.trim();
                    if !t.is_empty() {
                        specs.push(t.to_string());
                    }
                }
            }
            if specs.is_empty() && !from_stdin {
                specs.push("HEAD".to_string());
            }

            let mut notes_map = load_notes_map(&repo, &notes_ref)?;
            let mut changed = false;
            let mut exit_code = 0;
            for spec in specs {
                let target = resolve_object_fast(&repo, &spec)?;
                if notes_map.remove(&target).is_some() {
                    changed = true;
                } else if !ignore_missing {
                    eprintln!("Object {} has no note", target);
                    exit_code = 1;
                }
            }
            if changed {
                save_notes_map(&repo, &notes_ref, &notes_map, "Notes removed by 'git notes'")?;
            }
            Ok(exit_code)
        }
        "copy" => {
            let mut force = false;
            let mut from_stdin = false;
            let mut specs: Vec<String> = Vec::new();
            for arg in sub_args {
                match arg.as_str() {
                    "-f" | "--force" => force = true,
                    "--stdin" => from_stdin = true,
                    "--" => {}
                    other if other.starts_with('-') => {
                        return Err(CliError::usage(format!("unknown option: {}", other)));
                    }
                    other => specs.push(other.to_string()),
                }
            }
            let mut pairs: Vec<(String, String)> = Vec::new();
            if from_stdin {
                let mut line = String::new();
                loop {
                    line.clear();
                    if stdin.read_line(&mut line)? == 0 {
                        break;
                    }
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 2 {
                        pairs.push((parts[0].to_string(), parts[1].to_string()));
                    }
                }
            } else {
                if specs.is_empty() || specs.len() > 2 {
                    return Err(CliError::usage(
                        "usage: git notes copy [-f] <from-object> [<to-object>]",
                    ));
                }
                let from_s = specs[0].clone();
                let to_s = specs.get(1).cloned().unwrap_or_else(|| "HEAD".to_string());
                pairs.push((from_s, to_s));
            }

            let mut notes_map = load_notes_map(&repo, &notes_ref)?;
            let mut changed = false;
            for (from_s, to_s) in pairs {
                let from_oid = resolve_object_fast(&repo, &from_s)?;
                let to_oid = resolve_object_fast(&repo, &to_s)?;
                if from_oid == to_oid {
                    continue;
                }
                let Some(&note_oid) = notes_map.get(&from_oid) else {
                    if !from_stdin {
                        return Err(CliError::fail(format!(
                            "Cannot copy notes. Found no notes for object {}",
                            from_oid
                        )));
                    }
                    continue;
                };
                if notes_map.contains_key(&to_oid) && !force {
                    return Err(CliError::fail(format!(
                        "Cannot copy notes. Found existing notes for object {}. Use '-f' to overwrite existing notes",
                        to_oid
                    )));
                }
                notes_map.insert(to_oid, note_oid);
                changed = true;
            }
            if changed {
                save_notes_map(&repo, &notes_ref, &notes_map, "Notes added by 'git notes copy'")?;
            }
            Ok(0)
        }
        "prune" => {
            let mut dry_run = false;
            let mut verbose = false;
            for arg in sub_args {
                match arg.as_str() {
                    "-n" | "--dry-run" => dry_run = true,
                    "-v" | "--verbose" => verbose = true,
                    other => return Err(CliError::usage(format!("unknown option: {}", other))),
                }
            }
            let mut notes_map = load_notes_map(&repo, &notes_ref)?;
            let mut to_remove = Vec::new();
            for &target in notes_map.keys() {
                if !repo.odb().exists(&target)? {
                    to_remove.push(target);
                }
            }
            for target in &to_remove {
                if dry_run || verbose {
                    writeln!(out, "{}", target)?;
                }
                if !dry_run {
                    notes_map.remove(target);
                }
            }
            if !dry_run && !to_remove.is_empty() {
                save_notes_map(&repo, &notes_ref, &notes_map, "Notes removed by 'git notes prune'")?;
            }
            Ok(0)
        }
        other => Err(CliError::usage(format!(
            "unknown notes subcommand '{}'",
            other
        ))),
    }
}

fn resolve_notes_ref(config: &Config, cli_ref: Option<&str>) -> String {
    let raw = cli_ref
        .map(str::to_string)
        .or_else(|| std::env::var("GIT_NOTES_REF").ok().filter(|s| !s.is_empty()))
        .or_else(|| config.get("core.notesref"))
        .unwrap_or_else(|| "refs/notes/commits".to_string());
    expand_notes_ref(&raw)
}

fn expand_notes_ref(raw: &str) -> String {
    if raw.starts_with("refs/") {
        raw.to_string()
    } else if raw.starts_with("notes/") {
        format!("refs/{}", raw)
    } else {
        format!("refs/notes/{}", raw)
    }
}

/// Copies git notes from `old_oid` to `new_oid` across configured `notes.rewriteRef`
/// refs when `notes.rewrite.<rewrite_cmd>` is enabled (default `true`).
pub(crate) fn copy_notes_on_rewrite(
    repo: &Repo,
    rewrite_cmd: &str,
    old_oid: &ObjectId,
    new_oid: &ObjectId,
) -> Result<(), CliError> {
    if old_oid == new_oid {
        return Ok(());
    }
    let enabled = repo
        .config()
        .get_bool(&format!("notes.rewrite.{}", rewrite_cmd))
        .and_then(|r| r.ok())
        .unwrap_or(true);
    if !enabled {
        return Ok(());
    }

    let mut patterns: Vec<String> = repo.config().get_all("notes.rewriteref");
    if let Ok(env_refs) = std::env::var("GIT_NOTES_REWRITE_REF") {
        for part in env_refs.split(':') {
            if !part.is_empty() {
                patterns.push(part.to_string());
            }
        }
    }
    if patterns.is_empty() {
        return Ok(());
    }

    let mode = std::env::var("GIT_NOTES_REWRITE_MODE")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| repo.config().get("notes.rewritemode"))
        .unwrap_or_else(|| "concatenate".to_string())
        .to_ascii_lowercase();
    if mode == "ignore" {
        return Ok(());
    }

    let all_notes_refs = repo.refs().list("refs/notes/")?;
    let mut target_refs: Vec<String> = Vec::new();
    for entry in all_notes_refs {
        let name = entry.name().as_str();
        let matched = patterns.iter().any(|pat| {
            let expanded = expand_notes_ref(pat);
            if expanded.contains('*') || expanded.contains('?') || expanded.contains('[') {
                notes_ref_glob_match(expanded.as_bytes(), name.as_bytes())
            } else {
                expanded == name
            }
        });
        if matched && !target_refs.iter().any(|r| r == name) {
            target_refs.push(name.to_string());
        }
    }

    for notes_ref in target_refs {
        let mut notes_map = load_notes_map(repo, &notes_ref)?;
        let Some(&old_note_oid) = notes_map.get(old_oid) else {
            continue;
        };
        let new_note_oid = match notes_map.get(new_oid).copied() {
            None => old_note_oid,
            Some(_) if mode == "overwrite" => old_note_oid,
            Some(existing_oid) => {
                if existing_oid == old_note_oid {
                    continue;
                }
                let old_bytes = repo
                    .odb()
                    .read(&old_note_oid)?
                    .map(|o| o.into_data())
                    .unwrap_or_default();
                let mut combined = repo
                    .odb()
                    .read(&existing_oid)?
                    .map(|o| o.into_data())
                    .unwrap_or_default();
                if !combined.is_empty() && !combined.ends_with(b"\n") {
                    combined.push(b'\n');
                }
                combined.push(b'\n');
                combined.extend_from_slice(&old_bytes);
                write_object_and_freshen(repo.odb(), ObjectKind::Blob, &combined)?
            }
        };
        notes_map.insert(*new_oid, new_note_oid);
        save_notes_map(
            repo,
            &notes_ref,
            &notes_map,
            &format!("Notes added by 'git notes copy' ({})", rewrite_cmd),
        )?;
    }
    Ok(())
}

fn notes_ref_glob_match(pat: &[u8], txt: &[u8]) -> bool {
    let (mut p, mut t) = (0usize, 0usize);
    let mut star_p: Option<usize> = None;
    let mut star_t = 0usize;
    while t < txt.len() {
        if p < pat.len() && pat[p] == b'*' {
            star_p = Some(p);
            p += 1;
            star_t = t;
        } else if p < pat.len() && (pat[p] == b'?' || pat[p] == txt[t]) {
            p += 1;
            t += 1;
        } else if let Some(sp) = star_p {
            p = sp + 1;
            star_t += 1;
            t = star_t;
        } else {
            return false;
        }
    }
    while p < pat.len() && pat[p] == b'*' {
        p += 1;
    }
    p == pat.len()
}

fn load_notes_map(repo: &Repo, notes_ref: &str) -> Result<BTreeMap<ObjectId, ObjectId>, CliError> {
    let mut map = BTreeMap::new();
    let Some(commit_oid) = repo.refs().resolve(notes_ref)? else {
        return Ok(map);
    };
    let tree_oid = peel_to_tree(repo.odb(), &commit_oid)?;
    collect_notes_tree(repo.odb(), &tree_oid, "", &mut map)?;
    Ok(map)
}

fn collect_notes_tree(
    odb: &Odb,
    tree_oid: &ObjectId,
    prefix: &str,
    out: &mut BTreeMap<ObjectId, ObjectId>,
) -> Result<(), CliError> {
    let Some(obj) = odb.read(tree_oid)? else {
        return Ok(());
    };
    let tree = Tree::parse(obj.data())?;
    for entry in tree.entries() {
        let name = String::from_utf8_lossy(entry.name());
        let joined = format!("{}{}", prefix, name);
        if entry.mode() == FileMode::Tree {
            collect_notes_tree(odb, entry.id(), &joined, out)?;
        } else if joined.len() == 40 {
            if let Ok(target_oid) = ObjectId::from_hex(&joined) {
                out.insert(target_oid, *entry.id());
            }
        }
    }
    Ok(())
}

fn save_notes_map(
    repo: &Repo,
    notes_ref: &str,
    notes_map: &BTreeMap<ObjectId, ObjectId>,
    message: &str,
) -> Result<ObjectId, CliError> {
    let mut tree = Tree::new();
    for (target, note_oid) in notes_map {
        tree.insert(TreeEntry::new(
            FileMode::Regular,
            target.to_hex().into_bytes(),
            *note_oid,
        ));
    }
    let tree_oid = write_object_and_freshen(repo.odb(), ObjectKind::Tree, &tree.serialize())?;
    let parent = repo.refs().resolve(notes_ref)?;
    let parents = parent.into_iter().collect::<Vec<_>>();
    let resolver = IdentResolver::new(repo.config());
    let author = resolver.resolve_author(None, None)?;
    let committer = resolver.resolve_committer(None)?;
    let commit = Commit::new(
        tree_oid,
        parents,
        author,
        committer,
        Vec::new(),
        format!("{}\n", message),
    );
    let commit_oid =
        write_object_and_freshen(repo.odb(), ObjectKind::Commit, &commit.serialize())?;
    let rname = RefName::new(notes_ref)?;
    repo.refs()
        .update(&rname, &commit_oid, parent.as_ref(), Some(message))?;
    Ok(commit_oid)
}

// ============================================================================
// `git fast-import`
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FiDateFormat {
    Raw,
    RawPermissive,
    Rfc2822,
    Now,
}

#[derive(Clone, Debug)]
struct FiOptions {
    force: bool,
    quiet: bool,
    stats: bool,
    require_done: bool,
    date_format: FiDateFormat,
    export_marks: Option<PathBuf>,
    import_marks: Option<PathBuf>,
    import_marks_if_exists: Option<PathBuf>,
    relative_marks: bool,
}

impl Default for FiOptions {
    fn default() -> Self {
        FiOptions {
            force: false,
            quiet: false,
            stats: false,
            require_done: false,
            date_format: FiDateFormat::Raw,
            export_marks: None,
            import_marks: None,
            import_marks_if_exists: None,
            relative_marks: false,
        }
    }
}

/// Recursive in-memory tree used by `fast-import` for `M`, `D`, `R`, `C`, `deleteall`, `ls`.
#[derive(Clone, Debug, Default)]
enum FiNode {
    #[default]
    Empty,
    Leaf {
        mode: FileMode,
        oid: ObjectId,
    },
    Dir(BTreeMap<Vec<u8>, FiNode>),
}

impl FiNode {
    fn new_dir() -> Self {
        FiNode::Dir(BTreeMap::new())
    }

    fn from_odb_tree(odb: &Odb, tree_oid: &ObjectId) -> Result<Self, CliError> {
        let obj = odb
            .read(tree_oid)?
            .ok_or_else(|| CliError::fatal(format!("missing tree {}", tree_oid)))?;
        let tree = Tree::parse(obj.data())?;
        let mut map = BTreeMap::new();
        for entry in tree.entries() {
            if entry.mode() == FileMode::Tree {
                map.insert(
                    entry.name().to_vec(),
                    FiNode::from_odb_tree(odb, entry.id())?,
                );
            } else {
                map.insert(
                    entry.name().to_vec(),
                    FiNode::Leaf {
                        mode: entry.mode(),
                        oid: *entry.id(),
                    },
                );
            }
        }
        Ok(FiNode::Dir(map))
    }

    fn write_to_odb(&self, odb: &Odb) -> Result<ObjectId, CliError> {
        match self {
            FiNode::Empty => {
                let empty = Tree::new();
                write_object_and_freshen(odb, ObjectKind::Tree, &empty.serialize())
            }
            FiNode::Leaf { oid, .. } => Ok(*oid),
            FiNode::Dir(entries) => {
                let mut tree = Tree::new();
                for (name, child) in entries {
                    match child {
                        FiNode::Empty => {}
                        FiNode::Leaf { mode, oid } => {
                            tree.insert(TreeEntry::new(*mode, name.clone(), *oid));
                        }
                        FiNode::Dir(sub) if sub.is_empty() => {}
                        FiNode::Dir(_) => {
                            let sub_oid = child.write_to_odb(odb)?;
                            tree.insert(TreeEntry::new(FileMode::Tree, name.clone(), sub_oid));
                        }
                    }
                }
                write_object_and_freshen(odb, ObjectKind::Tree, &tree.serialize())
            }
        }
    }

    fn insert_path(&mut self, parts: &[Vec<u8>], node: FiNode) {
        if parts.is_empty() {
            *self = node;
            return;
        }
        if !matches!(self, FiNode::Dir(_)) {
            *self = FiNode::new_dir();
        }
        if let FiNode::Dir(map) = self {
            if parts.len() == 1 {
                map.insert(parts[0].clone(), node);
            } else {
                let child = map
                    .entry(parts[0].clone())
                    .or_insert_with(FiNode::new_dir);
                child.insert_path(&parts[1..], node);
            }
        }
    }

    fn remove_path(&mut self, parts: &[Vec<u8>]) -> Option<FiNode> {
        if parts.is_empty() {
            let old = std::mem::replace(self, FiNode::new_dir());
            return Some(old);
        }
        let FiNode::Dir(map) = self else {
            return None;
        };
        if parts.len() == 1 {
            return map.remove(&parts[0]);
        }
        let removed = map
            .get_mut(&parts[0])
            .and_then(|child| child.remove_path(&parts[1..]));
        if let Some(FiNode::Dir(sub)) = map.get(&parts[0]) {
            if sub.is_empty() {
                map.remove(&parts[0]);
            }
        }
        removed
    }

    fn get_path(&self, parts: &[Vec<u8>]) -> Option<&FiNode> {
        if parts.is_empty() {
            return Some(self);
        }
        let FiNode::Dir(map) = self else {
            return None;
        };
        let child = map.get(&parts[0])?;
        if parts.len() == 1 {
            Some(child)
        } else {
            child.get_path(&parts[1..])
        }
    }
}

fn split_fi_path(raw: &[u8]) -> Vec<Vec<u8>> {
    raw.split(|&b| b == b'/')
        .filter(|p| !p.is_empty())
        .map(|p| p.to_vec())
        .collect()
}

struct FiReader<R: BufRead> {
    inner: R,
    peeked: Option<Vec<u8>>,
}

impl<R: BufRead> FiReader<R> {
    fn new(inner: R) -> Self {
        FiReader {
            inner,
            peeked: None,
        }
    }

    fn read_line_bytes(&mut self) -> Result<Option<Vec<u8>>, CliError> {
        if let Some(line) = self.peeked.take() {
            return Ok(Some(line));
        }
        let mut buf = Vec::new();
        let n = self.inner.read_until(b'\n', &mut buf)?;
        if n == 0 {
            return Ok(None);
        }
        if buf.last() == Some(&b'\n') {
            buf.pop();
        }
        Ok(Some(buf))
    }

    fn unread_line(&mut self, line: Vec<u8>) {
        self.peeked = Some(line);
    }

    /// Reads a `data <count>` or `data <<DELIM` payload after the `data ` prefix has been matched.
    fn read_data_payload(&mut self, spec: &str) -> Result<Vec<u8>, CliError> {
        let trimmed = spec.trim();
        if let Some(delim) = trimmed.strip_prefix("<<") {
            let delim_bytes = delim.as_bytes();
            let mut payload = Vec::new();
            loop {
                let mut line = Vec::new();
                let n = self.inner.read_until(b'\n', &mut line)?;
                if n == 0 {
                    return Err(CliError::fatal(format!(
                        "EOF in delimited data block (expected '{}')",
                        delim
                    )));
                }
                let stripped = line.strip_suffix(b"\n").unwrap_or(&line);
                if stripped == delim_bytes {
                    break;
                }
                payload.extend_from_slice(&line);
            }
            Ok(payload)
        } else {
            let len: usize = trimmed.parse().map_err(|_| {
                CliError::fatal(format!("invalid data length '{}'", trimmed))
            })?;
            let mut buf = vec![0u8; len];
            self.inner.read_exact(&mut buf)?;
            // Consume optional single trailing LF if present.
            let fill = self.inner.fill_buf()?;
            if fill.first() == Some(&b'\n') {
                self.inner.consume(1);
            }
            Ok(buf)
        }
    }
}

fn cmd_fast_import(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    fast_import_with_io(opts, args, stdin.lock(), &mut out)?;
    out.flush()?;
    Ok(0)
}

fn fast_import_with_io<R: BufRead, W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    stdin: R,
    out: &mut W,
) -> Result<(), CliError> {
    let mut fi_opts = FiOptions::default();
    for arg in args {
        parse_fi_option(arg, &mut fi_opts)?;
    }

    let repo = Repo::open(opts)?;
    let mut marks: BTreeMap<u64, ObjectId> = BTreeMap::new();
    let mut branches: HashMap<String, (ObjectId, FiNode)> = HashMap::new();
    let mut updated_refs: BTreeMap<String, Option<ObjectId>> = BTreeMap::new();

    // Load marks if requested.
    if let Some(ref p) = fi_opts.import_marks {
        let resolved = resolve_marks_path(&repo, p, fi_opts.relative_marks);
        load_marks_file(&resolved, &mut marks)?;
    }
    if let Some(ref p) = fi_opts.import_marks_if_exists {
        let resolved = resolve_marks_path(&repo, p, fi_opts.relative_marks);
        if resolved.exists() {
            load_marks_file(&resolved, &mut marks)?;
        }
    }

    let mut reader = FiReader::new(stdin);
    let mut saw_done = false;
    let mut blobs_written: u64 = 0;
    let mut commits_written: u64 = 0;
    let mut tags_written: u64 = 0;

    while let Some(raw_line) = reader.read_line_bytes()? {
        let line = String::from_utf8_lossy(&raw_line).into_owned();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        if line == "done" {
            saw_done = true;
            break;
        } else if line == "checkpoint" {
            flush_fi_refs(&repo, &mut updated_refs, fi_opts.force)?;
            if let Some(ref p) = fi_opts.export_marks {
                let resolved = resolve_marks_path(&repo, p, fi_opts.relative_marks);
                save_marks_file(&resolved, &marks)?;
            }
        } else if let Some(msg) = line.strip_prefix("progress ") {
            writeln!(out, "progress {}", msg)?;
            out.flush()?;
        } else if let Some(feat) = line.strip_prefix("feature ") {
            handle_fi_feature(&repo, feat.trim(), &mut fi_opts, &mut marks)?;
        } else if let Some(opt_rest) = line.strip_prefix("option ") {
            let trimmed = opt_rest.trim();
            let git_opt = trimmed.strip_prefix("git ").unwrap_or(trimmed);
            let flag = if git_opt.starts_with("--") {
                git_opt.to_string()
            } else {
                format!("--{}", git_opt)
            };
            parse_fi_option(&flag, &mut fi_opts)?;
        } else if line == "blob" {
            let mut mark_id: Option<u64> = None;
            let data: Vec<u8>;
            loop {
                let Some(sub_raw) = reader.read_line_bytes()? else {
                    return Err(CliError::fatal("EOF in blob command before data"));
                };
                let sub = String::from_utf8_lossy(&sub_raw).into_owned();
                if let Some(m) = sub.strip_prefix("mark :") {
                    mark_id = Some(parse_mark_num(m.trim())?);
                } else if sub.starts_with("original-oid ") {
                    // Accepted and ignored.
                } else if let Some(spec) = sub.strip_prefix("data ") {
                    data = reader.read_data_payload(spec)?;
                    break;
                } else {
                    return Err(CliError::fatal(format!(
                        "unexpected line in blob command: {}",
                        sub
                    )));
                }
            }
            let oid = write_object_and_freshen(repo.odb(), ObjectKind::Blob, &data)?;
            blobs_written += 1;
            if let Some(m) = mark_id {
                marks.insert(m, oid);
            }
        } else if let Some(ref_name) = line.strip_prefix("commit ") {
            let ref_name = ref_name.trim().to_string();
            let mut mark_id: Option<u64> = None;
            let mut author_sig: Option<Signature> = None;
            let mut committer_sig: Option<Signature> = None;
            let mut encoding: Option<String> = None;
            let mut msg_bytes: Vec<u8> = Vec::new();
            let mut from_spec: Option<String> = None;
            let mut merge_specs: Vec<String> = Vec::new();
            let mut file_ops: Vec<FiFileOp> = Vec::new();

            loop {
                let Some(sub_raw) = reader.read_line_bytes()? else {
                    break;
                };
                if sub_raw.is_empty() {
                    break;
                }
                let sub = String::from_utf8_lossy(&sub_raw).into_owned();
                if let Some(m) = sub.strip_prefix("mark :") {
                    mark_id = Some(parse_mark_num(m.trim())?);
                } else if sub.starts_with("original-oid ") {
                    // ignored
                } else if let Some(a) = sub.strip_prefix("author ") {
                    author_sig = Some(parse_fi_ident(a, fi_opts.date_format)?);
                } else if let Some(c) = sub.strip_prefix("committer ") {
                    committer_sig = Some(parse_fi_ident(c, fi_opts.date_format)?);
                } else if let Some(enc) = sub.strip_prefix("encoding ") {
                    encoding = Some(enc.trim().to_string());
                } else if let Some(spec) = sub.strip_prefix("data ") {
                    msg_bytes = reader.read_data_payload(spec)?;
                } else if let Some(f) = sub.strip_prefix("from ") {
                    from_spec = Some(f.trim().to_string());
                } else if let Some(mg) = sub.strip_prefix("merge ") {
                    merge_specs.push(mg.trim().to_string());
                } else if sub == "deleteall" {
                    file_ops.push(FiFileOp::DeleteAll);
                } else if let Some(rest) = sub.strip_prefix("M ") {
                    let op = parse_fi_modify(rest, &mut reader, repo.odb(), &marks)?;
                    file_ops.push(op);
                } else if let Some(rest) = sub.strip_prefix("D ") {
                    let p = parse_fi_single_path(rest)?;
                    file_ops.push(FiFileOp::Delete(p));
                } else if let Some(rest) = sub.strip_prefix("R ") {
                    let (src, dst) = parse_fi_two_paths(rest)?;
                    file_ops.push(FiFileOp::Rename(src, dst));
                } else if let Some(rest) = sub.strip_prefix("C ") {
                    let (src, dst) = parse_fi_two_paths(rest)?;
                    file_ops.push(FiFileOp::Copy(src, dst));
                } else if let Some(rest) = sub.strip_prefix("N ") {
                    let op = parse_fi_note(rest, &mut reader, repo.odb(), &marks)?;
                    file_ops.push(op);
                } else {
                    reader.unread_line(sub_raw);
                    break;
                }
            }

            let committer = committer_sig
                .ok_or_else(|| CliError::fatal("commit command missing committer"))?;
            let author = author_sig.unwrap_or_else(|| committer.clone());

            let mut parents: Vec<ObjectId> = Vec::new();
            let mut tree_node = if let Some(ref fspec) = from_spec {
                if fspec.chars().all(|c| c == '0') && fspec.len() == 40 {
                    FiNode::new_dir()
                } else {
                    let parent_oid = resolve_fi_committish(&repo, &marks, &branches, fspec)?;
                    parents.push(parent_oid);
                    let parent_tree = peel_to_tree(repo.odb(), &parent_oid)?;
                    FiNode::from_odb_tree(repo.odb(), &parent_tree)?
                }
            } else if let Some((prev_oid, prev_tree)) = branches.get(&ref_name) {
                if !prev_oid.is_null() {
                    parents.push(*prev_oid);
                }
                prev_tree.clone()
            } else if let Some(existing_oid) = repo.refs().resolve(&ref_name)? {
                parents.push(existing_oid);
                let existing_tree = peel_to_tree(repo.odb(), &existing_oid)?;
                FiNode::from_odb_tree(repo.odb(), &existing_tree)?
            } else {
                FiNode::new_dir()
            };

            for mspec in &merge_specs {
                let m_oid = resolve_fi_committish(&repo, &marks, &branches, mspec)?;
                parents.push(m_oid);
            }

            for op in file_ops {
                match op {
                    FiFileOp::DeleteAll => {
                        tree_node = FiNode::new_dir();
                    }
                    FiFileOp::Modify { mode, oid, path } => {
                        let parts = split_fi_path(&path);
                        if mode == FileMode::Tree {
                            let sub = FiNode::from_odb_tree(repo.odb(), &oid)?;
                            tree_node.insert_path(&parts, sub);
                        } else {
                            tree_node.insert_path(&parts, FiNode::Leaf { mode, oid });
                        }
                    }
                    FiFileOp::Delete(path) => {
                        let parts = split_fi_path(&path);
                        tree_node.remove_path(&parts);
                    }
                    FiFileOp::Rename(src, dst) => {
                        let sp = split_fi_path(&src);
                        let dp = split_fi_path(&dst);
                        if let Some(node) = tree_node.remove_path(&sp) {
                            tree_node.insert_path(&dp, node);
                        } else {
                            return Err(CliError::fatal(format!(
                                "path {} not in branch for R",
                                String::from_utf8_lossy(&src)
                            )));
                        }
                    }
                    FiFileOp::Copy(src, dst) => {
                        let sp = split_fi_path(&src);
                        let dp = split_fi_path(&dst);
                        if let Some(node) = tree_node.get_path(&sp).cloned() {
                            tree_node.insert_path(&dp, node);
                        } else {
                            return Err(CliError::fatal(format!(
                                "path {} not in branch for C",
                                String::from_utf8_lossy(&src)
                            )));
                        }
                    }
                    FiFileOp::Note { note_oid, target_oid } => {
                        let path_parts = vec![target_oid.to_hex().into_bytes()];
                        if let Some(noid) = note_oid {
                            tree_node.insert_path(
                                &path_parts,
                                FiNode::Leaf {
                                    mode: FileMode::Regular,
                                    oid: noid,
                                },
                            );
                        } else {
                            tree_node.remove_path(&path_parts);
                        }
                    }
                }
            }

            let tree_oid = tree_node.write_to_odb(repo.odb())?;
            let mut extra = Vec::new();
            if let Some(enc) = encoding {
                extra.push(("encoding".to_string(), enc));
            }
            let message = String::from_utf8_lossy(&msg_bytes).into_owned();
            let commit = Commit::new(tree_oid, parents, author, committer, extra, message);
            let commit_oid =
                write_object_and_freshen(repo.odb(), ObjectKind::Commit, &commit.serialize())?;
            commits_written += 1;

            if let Some(m) = mark_id {
                marks.insert(m, commit_oid);
            }
            branches.insert(ref_name.clone(), (commit_oid, tree_node));
            updated_refs.insert(ref_name, Some(commit_oid));
        } else if let Some(tag_name) = line.strip_prefix("tag ") {
            let tag_name = tag_name.trim().to_string();
            let mut from_spec: Option<String> = None;
            let mut tagger_sig: Option<Signature> = None;
            let mut msg_bytes: Vec<u8> = Vec::new();

            loop {
                let Some(sub_raw) = reader.read_line_bytes()? else {
                    break;
                };
                if sub_raw.is_empty() {
                    break;
                }
                let sub = String::from_utf8_lossy(&sub_raw).into_owned();
                if let Some(f) = sub.strip_prefix("from ") {
                    from_spec = Some(f.trim().to_string());
                } else if sub.starts_with("original-oid ") {
                    // ignored
                } else if let Some(t) = sub.strip_prefix("tagger ") {
                    tagger_sig = Some(parse_fi_ident(t, fi_opts.date_format)?);
                } else if let Some(spec) = sub.strip_prefix("data ") {
                    msg_bytes = reader.read_data_payload(spec)?;
                    break;
                } else {
                    reader.unread_line(sub_raw);
                    break;
                }
            }

            let fspec = from_spec.ok_or_else(|| CliError::fatal("tag command missing from"))?;
            let target_oid = resolve_fi_committish(&repo, &marks, &branches, &fspec)?;
            let (target_kind, _) = repo
                .odb()
                .read_header(&target_oid)?
                .ok_or_else(|| CliError::fatal(format!("missing tag target {}", target_oid)))?;
            let msg = String::from_utf8_lossy(&msg_bytes).into_owned();
            let tag = Tag::new(target_oid, target_kind, tag_name.clone(), tagger_sig, msg);
            let tag_oid = write_object_and_freshen(repo.odb(), ObjectKind::Tag, &tag.serialize())?;
            tags_written += 1;

            let full_ref = if tag_name.starts_with("refs/") {
                tag_name
            } else {
                format!("refs/tags/{}", tag_name)
            };
            updated_refs.insert(full_ref, Some(tag_oid));
        } else if let Some(ref_name) = line.strip_prefix("reset ") {
            let ref_name = ref_name.trim().to_string();
            let mut from_spec: Option<String> = None;
            if let Some(sub_raw) = reader.read_line_bytes()? {
                let sub = String::from_utf8_lossy(&sub_raw).into_owned();
                if let Some(f) = sub.strip_prefix("from ") {
                    from_spec = Some(f.trim().to_string());
                } else if !sub.is_empty() {
                    reader.unread_line(sub_raw);
                }
            }
            if let Some(fspec) = from_spec {
                if fspec.chars().all(|c| c == '0') && fspec.len() == 40 {
                    branches.remove(&ref_name);
                    updated_refs.insert(ref_name, None);
                } else {
                    let target_oid = resolve_fi_committish(&repo, &marks, &branches, &fspec)?;
                    let tree_oid = peel_to_tree(repo.odb(), &target_oid)?;
                    let tree_node = FiNode::from_odb_tree(repo.odb(), &tree_oid)?;
                    branches.insert(ref_name.clone(), (target_oid, tree_node));
                    updated_refs.insert(ref_name, Some(target_oid));
                }
            } else {
                branches.insert(ref_name.clone(), (ObjectId::null(), FiNode::new_dir()));
            }
        } else if let Some(spec) = line.strip_prefix("get-mark :") {
            let m = parse_mark_num(spec.trim())?;
            let oid = marks
                .get(&m)
                .ok_or_else(|| CliError::fatal(format!("mark :{} not declared", m)))?;
            writeln!(out, "{}", oid)?;
            out.flush()?;
        } else if let Some(spec) = line.strip_prefix("cat-blob ") {
            let oid = resolve_fi_dataref(&repo, &marks, spec.trim())?;
            let obj = repo
                .odb()
                .read(&oid)?
                .ok_or_else(|| CliError::fatal(format!("missing blob {}", oid)))?;
            writeln!(out, "{} {} {}", oid, obj.kind().as_str(), obj.len())?;
            out.write_all(obj.data())?;
            writeln!(out)?;
            out.flush()?;
        } else if let Some(rest) = line.strip_prefix("ls ") {
            handle_fi_ls(&repo, &marks, &branches, rest.trim(), out)?;
        } else if line == "alias" {
            let mut mark_id: Option<u64> = None;
            let mut to_spec: Option<String> = None;
            loop {
                let Some(sub_raw) = reader.read_line_bytes()? else {
                    break;
                };
                if sub_raw.is_empty() {
                    break;
                }
                let sub = String::from_utf8_lossy(&sub_raw).into_owned();
                if let Some(m) = sub.strip_prefix("mark :") {
                    mark_id = Some(parse_mark_num(m.trim())?);
                } else if let Some(t) = sub.strip_prefix("to ") {
                    to_spec = Some(t.trim().to_string());
                } else {
                    reader.unread_line(sub_raw);
                    break;
                }
            }
            if let (Some(m), Some(ts)) = (mark_id, to_spec) {
                let oid = resolve_fi_committish(&repo, &marks, &branches, &ts)?;
                marks.insert(m, oid);
            }
        } else {
            return Err(CliError::fatal(format!(
                "Unsupported fast-import command: {}",
                line
            )));
        }
    }

    if fi_opts.require_done && !saw_done {
        return Err(CliError::fatal(
            "stream ended prematurely without 'done' command",
        ));
    }

    flush_fi_refs(&repo, &mut updated_refs, fi_opts.force)?;

    if let Some(ref p) = fi_opts.export_marks {
        let resolved = resolve_marks_path(&repo, p, fi_opts.relative_marks);
        save_marks_file(&resolved, &marks)?;
    }

    if fi_opts.stats && !fi_opts.quiet {
        eprintln!(
            "git-fast-import statistics:\n\
             blobs:   {}\n\
             commits: {}\n\
             tags:    {}",
            blobs_written, commits_written, tags_written
        );
    }

    Ok(())
}

enum FiFileOp {
    DeleteAll,
    Modify {
        mode: FileMode,
        oid: ObjectId,
        path: Vec<u8>,
    },
    Delete(Vec<u8>),
    Rename(Vec<u8>, Vec<u8>),
    Copy(Vec<u8>, Vec<u8>),
    Note {
        note_oid: Option<ObjectId>,
        target_oid: ObjectId,
    },
}

fn parse_fi_option(arg: &str, opts: &mut FiOptions) -> Result<(), CliError> {
    match arg {
        "--force" => opts.force = true,
        "--quiet" => opts.quiet = true,
        "--stats" => opts.stats = true,
        "--done" => opts.require_done = true,
        "--relative-marks" => opts.relative_marks = true,
        "--no-relative-marks" => opts.relative_marks = false,
        other if other.starts_with("--date-format=") => {
            let val = &other["--date-format=".len()..];
            opts.date_format = match val {
                "raw" => FiDateFormat::Raw,
                "raw-permissive" => FiDateFormat::RawPermissive,
                "rfc2822" => FiDateFormat::Rfc2822,
                "now" => FiDateFormat::Now,
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown --date-format '{}'",
                        val
                    )));
                }
            };
        }
        other if other.starts_with("--export-marks=") => {
            opts.export_marks = Some(PathBuf::from(&other["--export-marks=".len()..]));
        }
        other if other.starts_with("--import-marks=") => {
            opts.import_marks = Some(PathBuf::from(&other["--import-marks=".len()..]));
        }
        other if other.starts_with("--import-marks-if-exists=") => {
            opts.import_marks_if_exists =
                Some(PathBuf::from(&other["--import-marks-if-exists=".len()..]));
        }
        other
            if other.starts_with("--max-pack-size=")
                || other.starts_with("--big-file-threshold=")
                || other.starts_with("--depth=")
                || other.starts_with("--active-branches=")
                || other.starts_with("--cat-blob-fd=")
                || other.starts_with("--export-pack-edges=")
                || other.starts_with("--rewrite-submodules-from=")
                || other.starts_with("--rewrite-submodules-to=")
                || other.starts_with("--signed-tags=")
                || other.starts_with("--tag-of-filtered-object=") => {}
        other => return Err(CliError::usage(format!("unknown option: {}", other))),
    }
    Ok(())
}

fn handle_fi_feature(
    repo: &Repo,
    feat: &str,
    opts: &mut FiOptions,
    marks: &mut BTreeMap<u64, ObjectId>,
) -> Result<(), CliError> {
    if let Some((name, val)) = feat.split_once('=') {
        match name {
            "date-format" => parse_fi_option(&format!("--date-format={}", val), opts)?,
            "import-marks" => {
                let p = resolve_marks_path(repo, Path::new(val), opts.relative_marks);
                load_marks_file(&p, marks)?;
            }
            "import-marks-if-exists" => {
                let p = resolve_marks_path(repo, Path::new(val), opts.relative_marks);
                if p.exists() {
                    load_marks_file(&p, marks)?;
                }
            }
            "export-marks" => opts.export_marks = Some(PathBuf::from(val)),
            _ => {}
        }
    } else {
        match feat {
            "force" => opts.force = true,
            "done" => opts.require_done = true,
            "relative-marks" => opts.relative_marks = true,
            "no-relative-marks" => opts.relative_marks = false,
            "notes" | "ls" | "cat-blob" | "get-mark" | "alias" => {}
            other => {
                return Err(CliError::fatal(format!(
                    "This version of fast-import does not support feature {}",
                    other
                )));
            }
        }
    }
    Ok(())
}

fn parse_mark_num(s: &str) -> Result<u64, CliError> {
    s.parse::<u64>()
        .map_err(|_| CliError::fatal(format!("invalid mark ':{}'", s)))
}

fn parse_fi_ident(s: &str, date_format: FiDateFormat) -> Result<Signature, CliError> {
    let lt = s
        .find('<')
        .ok_or_else(|| CliError::fatal(format!("malformed ident '{}'", s)))?;
    let gt = s[lt + 1..]
        .find('>')
        .map(|i| lt + 1 + i)
        .ok_or_else(|| CliError::fatal(format!("malformed ident '{}'", s)))?;
    let name = s[..lt].trim().to_string();
    let email = s[lt + 1..gt].trim().to_string();
    let when_str = s[gt + 1..].trim();

    let ts = match date_format {
        FiDateFormat::Now => {
            let now = crate::cli_util::current_unix_seconds();
            let tz = crate::cli_util::local_tz_offset_minutes(now);
            Timestamp::new(now, tz)
        }
        FiDateFormat::Raw | FiDateFormat::RawPermissive => Timestamp::parse(when_str)
            .map_err(|_| CliError::fatal(format!("invalid raw date '{}'", when_str)))?,
        FiDateFormat::Rfc2822 => crate::cli_util::parse_git_date_now(when_str)?,
    };
    Ok(Signature::new(name, email, ts))
}

fn parse_fi_modify<R: BufRead>(
    rest: &str,
    reader: &mut FiReader<R>,
    odb: &Odb,
    marks: &BTreeMap<u64, ObjectId>,
) -> Result<FiFileOp, CliError> {
    let sp1 = rest
        .find(' ')
        .ok_or_else(|| CliError::fatal(format!("malformed M command: {}", rest)))?;
    let mode_str = &rest[..sp1];
    let after_mode = &rest[sp1 + 1..];
    let sp2 = after_mode
        .find(' ')
        .ok_or_else(|| CliError::fatal(format!("malformed M command: {}", rest)))?;
    let dataref = &after_mode[..sp2];
    let path_str = &after_mode[sp2 + 1..];

    let mode = match mode_str {
        "644" | "100644" => FileMode::Regular,
        "755" | "100755" => FileMode::Executable,
        "120000" => FileMode::Symlink,
        "160000" => FileMode::Gitlink,
        "040000" | "40000" => FileMode::Tree,
        _ => {
            return Err(CliError::fatal(format!(
                "invalid mode '{}' in M command",
                mode_str
            )));
        }
    };
    let path = parse_fi_single_path(path_str)?;

    let oid = if dataref == "inline" {
        let Some(data_line_raw) = reader.read_line_bytes()? else {
            return Err(CliError::fatal("EOF expecting inline data for M"));
        };
        let data_line = String::from_utf8_lossy(&data_line_raw);
        let spec = data_line
            .strip_prefix("data ")
            .ok_or_else(|| CliError::fatal("expected 'data' after M ... inline"))?;
        let payload = reader.read_data_payload(spec)?;
        write_object_and_freshen(odb, ObjectKind::Blob, &payload)?
    } else if let Some(m) = dataref.strip_prefix(':') {
        let num = parse_mark_num(m)?;
        *marks
            .get(&num)
            .ok_or_else(|| CliError::fatal(format!("unknown mark :{}", num)))?
    } else {
        ObjectId::from_hex(dataref)
            .map_err(|_| CliError::fatal(format!("invalid object id '{}'", dataref)))?
    };

    Ok(FiFileOp::Modify { mode, oid, path })
}

fn parse_fi_note<R: BufRead>(
    rest: &str,
    reader: &mut FiReader<R>,
    odb: &Odb,
    marks: &BTreeMap<u64, ObjectId>,
) -> Result<FiFileOp, CliError> {
    let sp = rest
        .find(' ')
        .ok_or_else(|| CliError::fatal(format!("malformed N command: {}", rest)))?;
    let dataref = &rest[..sp];
    let target_str = rest[sp + 1..].trim();

    let note_oid = if dataref == "inline" {
        let Some(data_line_raw) = reader.read_line_bytes()? else {
            return Err(CliError::fatal("EOF expecting inline data for N"));
        };
        let data_line = String::from_utf8_lossy(&data_line_raw);
        let spec = data_line
            .strip_prefix("data ")
            .ok_or_else(|| CliError::fatal("expected 'data' after N inline"))?;
        let payload = reader.read_data_payload(spec)?;
        Some(write_object_and_freshen(odb, ObjectKind::Blob, &payload)?)
    } else if dataref.chars().all(|c| c == '0') && dataref.len() == 40 {
        None
    } else if let Some(m) = dataref.strip_prefix(':') {
        let num = parse_mark_num(m)?;
        Some(
            *marks
                .get(&num)
                .ok_or_else(|| CliError::fatal(format!("unknown mark :{}", num)))?,
        )
    } else {
        Some(
            ObjectId::from_hex(dataref)
                .map_err(|_| CliError::fatal(format!("invalid object id '{}'", dataref)))?,
        )
    };

    let target_oid = if let Some(m) = target_str.strip_prefix(':') {
        let num = parse_mark_num(m)?;
        *marks
            .get(&num)
            .ok_or_else(|| CliError::fatal(format!("unknown mark :{}", num)))?
    } else {
        ObjectId::from_hex(target_str)
            .map_err(|_| CliError::fatal(format!("invalid note target '{}'", target_str)))?
    };

    Ok(FiFileOp::Note {
        note_oid,
        target_oid,
    })
}

fn parse_fi_single_path(s: &str) -> Result<Vec<u8>, CliError> {
    if s.starts_with('"') {
        unquote_c_style(s)
    } else {
        Ok(s.as_bytes().to_vec())
    }
}

fn parse_fi_two_paths(s: &str) -> Result<(Vec<u8>, Vec<u8>), CliError> {
    if s.starts_with('"') {
        // Find closing unescaped quote.
        let bytes = s.as_bytes();
        let mut i = 1;
        while i < bytes.len() {
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                let first = unquote_c_style(&s[..=i])?;
                let rest = s[i + 1..].trim_start();
                let second = parse_fi_single_path(rest)?;
                return Ok((first, second));
            }
            i += 1;
        }
        Err(CliError::fatal(format!("unclosed quote in '{}'", s)))
    } else {
        let (a, b) = s
            .split_once(' ')
            .ok_or_else(|| CliError::fatal(format!("expected two paths in '{}'", s)))?;
        Ok((a.as_bytes().to_vec(), parse_fi_single_path(b)?))
    }
}

fn resolve_fi_dataref(
    repo: &Repo,
    marks: &BTreeMap<u64, ObjectId>,
    spec: &str,
) -> Result<ObjectId, CliError> {
    if let Some(m) = spec.strip_prefix(':') {
        let num = parse_mark_num(m)?;
        return marks
            .get(&num)
            .copied()
            .ok_or_else(|| CliError::fatal(format!("unknown mark :{}", num)));
    }
    resolve_object_fast(repo, spec)
}

fn resolve_fi_committish(
    repo: &Repo,
    marks: &BTreeMap<u64, ObjectId>,
    branches: &HashMap<String, (ObjectId, FiNode)>,
    spec: &str,
) -> Result<ObjectId, CliError> {
    if let Some(m) = spec.strip_prefix(':') {
        let num = parse_mark_num(m)?;
        return marks
            .get(&num)
            .copied()
            .ok_or_else(|| CliError::fatal(format!("unknown mark :{}", num)));
    }
    if let Some((oid, _)) = branches.get(spec) {
        if !oid.is_null() {
            return Ok(*oid);
        }
    }
    resolve_object_fast(repo, spec)
}

fn handle_fi_ls<W: Write>(
    repo: &Repo,
    marks: &BTreeMap<u64, ObjectId>,
    branches: &HashMap<String, (ObjectId, FiNode)>,
    rest: &str,
    out: &mut W,
) -> Result<(), CliError> {
    let (dataref, path_str) = rest
        .split_once(' ')
        .ok_or_else(|| CliError::fatal(format!("malformed ls command: {}", rest)))?;
    let path_bytes = parse_fi_single_path(path_str)?;
    let root_oid = resolve_fi_committish(repo, marks, branches, dataref)?;
    let tree_oid = peel_to_tree(repo.odb(), &root_oid)?;
    let parts: Vec<String> = split_fi_path(&path_bytes)
        .into_iter()
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .collect();
    if parts.is_empty() {
        writeln!(out, "040000 tree {}\t", tree_oid)?;
    } else {
        match lookup_path_in_tree(repo.odb(), &tree_oid, &parts)? {
            TreeLookup::Entry(mode, oid) => {
                let q = quote_path(&path_bytes, true);
                writeln!(
                    out,
                    "{} {} {}\t{}",
                    format_mode_octal(mode),
                    mode_object_type(mode),
                    oid,
                    q
                )?;
            }
            TreeLookup::Missing => {
                writeln!(out, "missing {}", String::from_utf8_lossy(&path_bytes))?;
            }
        }
    }
    out.flush()?;
    Ok(())
}

fn flush_fi_refs(
    repo: &Repo,
    updated_refs: &mut BTreeMap<String, Option<ObjectId>>,
    force: bool,
) -> Result<(), CliError> {
    let pending = std::mem::take(updated_refs);
    for (ref_name, target_opt) in pending {
        let rname = RefName::new(&ref_name)?;
        let old = repo.refs().resolve(&ref_name)?;
        match target_opt {
            Some(new_oid) => {
                if !force {
                    if let Some(old_oid) = old {
                        if old_oid != new_oid {
                            let is_ff =
                                rgit_revwalk_diff::is_ancestor(repo.odb(), &old_oid, &new_oid)
                                    .unwrap_or(false);
                            if !is_ff {
                                return Err(CliError::fatal(format!(
                                    "Not updating {} (new tip {} does not contain {})",
                                    ref_name, new_oid, old_oid
                                )));
                            }
                        }
                    }
                }
                let log_msg = if crate::cli_util::should_log_ref(repo, &ref_name, false) {
                    Some("fast-import")
                } else {
                    None
                };
                repo.refs()
                    .update(&rname, &new_oid, old.as_ref(), log_msg)?;
            }
            None => {
                if old.is_some() {
                    repo.refs().delete(&rname, old.as_ref())?;
                }
            }
        }
    }
    Ok(())
}

fn resolve_marks_path(repo: &Repo, p: &Path, relative: bool) -> PathBuf {
    if relative && !p.is_absolute() {
        repo.paths().git_dir().join("info/fast-import").join(p)
    } else {
        p.to_path_buf()
    }
}

fn load_marks_file(path: &Path, marks: &mut BTreeMap<u64, ObjectId>) -> Result<(), CliError> {
    let f = fs::File::open(path).map_err(|e| {
        CliError::fatal(format!("cannot open marks file '{}': {}", path.display(), e))
    })?;
    for line_res in BufReader::new(f).lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((m_str, oid_str)) = trimmed.split_once(' ') else {
            return Err(CliError::fatal(format!("corrupt mark line '{}'", trimmed)));
        };
        let num = parse_mark_num(m_str.trim_start_matches(':'))?;
        let oid = ObjectId::from_hex(oid_str.trim())
            .map_err(|_| CliError::fatal(format!("corrupt mark oid '{}'", oid_str)))?;
        marks.insert(num, oid);
    }
    Ok(())
}

fn save_marks_file(path: &Path, marks: &BTreeMap<u64, ObjectId>) -> Result<(), CliError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut out = String::new();
    for (num, oid) in marks {
        out.push_str(&format!(":{} {}\n", num, oid));
    }
    fs::write(path, out)?;
    Ok(())
}

// ============================================================================
// `git fast-export`
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FeSignedTagsMode {
    Abort,
    Verbatim,
    WarnVerbatim,
    WarnStrip,
    Strip,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FeTagOfFilteredMode {
    Abort,
    Drop,
    Rewrite,
}

struct FeOptions {
    all: bool,
    branches_glob: Option<String>,
    tags_glob: Option<String>,
    remotes_glob: Option<String>,
    no_data: bool,
    full_tree: bool,
    signed_tags: FeSignedTagsMode,
    tag_of_filtered: FeTagOfFilteredMode,
    export_marks: Option<PathBuf>,
    import_marks: Option<PathBuf>,
    import_marks_if_exists: Option<PathBuf>,
    fake_missing_tagger: bool,
    show_original_ids: bool,
    reference_excluded_parents: bool,
    progress: Option<u64>,
    rev_args: Vec<(bool, String)>,
    pathspecs: Vec<Vec<u8>>,
}

impl Default for FeOptions {
    fn default() -> Self {
        FeOptions {
            all: false,
            branches_glob: None,
            tags_glob: None,
            remotes_glob: None,
            no_data: false,
            full_tree: false,
            signed_tags: FeSignedTagsMode::Abort,
            tag_of_filtered: FeTagOfFilteredMode::Abort,
            export_marks: None,
            import_marks: None,
            import_marks_if_exists: None,
            fake_missing_tagger: false,
            show_original_ids: false,
            reference_excluded_parents: false,
            progress: None,
            rev_args: Vec::new(),
            pathspecs: Vec::new(),
        }
    }
}

fn cmd_fast_export(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    fast_export_with_io(opts, args, &mut out)?;
    out.flush()?;
    Ok(0)
}

fn fast_export_with_io<W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    out: &mut W,
) -> Result<(), CliError> {
    let fe_opts = parse_fe_options(args)?;
    let repo = Repo::open(opts)?;

    // Load imported marks if requested (mapping ObjectId <-> mark number).
    let mut id_to_mark: HashMap<ObjectId, u64> = HashMap::new();
    let mut mark_to_id: BTreeMap<u64, ObjectId> = BTreeMap::new();
    if let Some(ref p) = fe_opts.import_marks {
        load_marks_file(p, &mut mark_to_id)?;
    }
    if let Some(ref p) = fe_opts.import_marks_if_exists {
        if p.exists() {
            load_marks_file(p, &mut mark_to_id)?;
        }
    }
    for (&m, &oid) in &mark_to_id {
        id_to_mark.insert(oid, m);
    }
    let mut next_mark: u64 = mark_to_id.keys().next_back().copied().unwrap_or(0) + 1;

    // Resolve positive and negative ref specs.
    let mut commit_refs: Vec<(String, ObjectId)> = Vec::new();
    let mut annotated_tags: Vec<(String, ObjectId, Tag)> = Vec::new();
    let mut negative_tips: Vec<ObjectId> = Vec::new();
    let mut seen_commit_ref: HashSet<String> = HashSet::new();
    let mut seen_tag_ref: HashSet<String> = HashSet::new();

    if fe_opts.all {
        for entry in repo.refs().list("refs/")? {
            if matches!(entry.value(), RefValue::Symbolic(_)) {
                continue;
            }
            let rname = entry.name().as_str().to_string();
            if let Some(oid) = repo.refs().resolve(&rname)? {
                classify_fe_positive_ref(
                    &repo,
                    rname,
                    oid,
                    &mut commit_refs,
                    &mut annotated_tags,
                    &mut seen_commit_ref,
                    &mut seen_tag_ref,
                )?;
            }
        }
    }

    for (prefix, glob_opt) in [
        ("refs/heads/", &fe_opts.branches_glob),
        ("refs/tags/", &fe_opts.tags_glob),
        ("refs/remotes/", &fe_opts.remotes_glob),
    ] {
        if let Some(glob) = glob_opt {
            for entry in repo.refs().list(prefix)? {
                if matches!(entry.value(), RefValue::Symbolic(_)) {
                    continue;
                }
                let rname = entry.name().as_str().to_string();
                let short = rname.strip_prefix(prefix).unwrap_or(&rname);
                if glob.is_empty() || notes_ref_glob_match(glob.as_bytes(), short.as_bytes()) {
                    if let Some(oid) = repo.refs().resolve(&rname)? {
                        classify_fe_positive_ref(
                            &repo,
                            rname,
                            oid,
                            &mut commit_refs,
                            &mut annotated_tags,
                            &mut seen_commit_ref,
                            &mut seen_tag_ref,
                        )?;
                    }
                }
            }
        }
    }

    for (is_neg, spec) in &fe_opts.rev_args {
        if let Some((lhs, rhs)) = spec.split_once("...") {
            let l_spec = if lhs.is_empty() { "HEAD" } else { lhs };
            let r_spec = if rhs.is_empty() { "HEAD" } else { rhs };
            let l_oid = resolve_fe_spec_oid(&repo, l_spec)?;
            let r_oid = resolve_fe_spec_oid(&repo, r_spec)?;
            let l_cid = peel_to_commit(repo.odb(), &l_oid)?;
            let r_cid = peel_to_commit(repo.odb(), &r_oid)?;
            for mb in rgit_revwalk_diff::merge_base_all(repo.odb(), &l_cid, &r_cid)? {
                negative_tips.push(mb);
            }
            for (sp, oid) in [(l_spec, l_oid), (r_spec, r_oid)] {
                let rname = expand_fe_refname(&repo, sp);
                classify_fe_positive_ref(
                    &repo,
                    rname,
                    oid,
                    &mut commit_refs,
                    &mut annotated_tags,
                    &mut seen_commit_ref,
                    &mut seen_tag_ref,
                )?;
            }
        } else if let Some((lhs, rhs)) = spec.split_once("..") {
            let l_spec = if lhs.is_empty() { "HEAD" } else { lhs };
            let r_spec = if rhs.is_empty() { "HEAD" } else { rhs };
            let l_oid = resolve_fe_spec_oid(&repo, l_spec)?;
            let l_cid = peel_to_commit(repo.odb(), &l_oid)?;
            negative_tips.push(l_cid);
            let r_oid = resolve_fe_spec_oid(&repo, r_spec)?;
            let rname = expand_fe_refname(&repo, r_spec);
            classify_fe_positive_ref(
                &repo,
                rname,
                r_oid,
                &mut commit_refs,
                &mut annotated_tags,
                &mut seen_commit_ref,
                &mut seen_tag_ref,
            )?;
        } else if *is_neg {
            let oid = resolve_fe_spec_oid(&repo, spec)?;
            let cid = peel_to_commit(repo.odb(), &oid)?;
            negative_tips.push(cid);
        } else {
            let oid = resolve_fe_spec_oid(&repo, spec)?;
            let rname = expand_fe_refname(&repo, spec);
            classify_fe_positive_ref(
                &repo,
                rname,
                oid,
                &mut commit_refs,
                &mut annotated_tags,
                &mut seen_commit_ref,
                &mut seen_tag_ref,
            )?;
        }
    }

    // Collect excluded ancestor commits.
    let mut excluded: HashSet<ObjectId> = HashSet::new();
    {
        let mut stack = negative_tips.clone();
        while let Some(cid) = stack.pop() {
            if !excluded.insert(cid) {
                continue;
            }
            if let Ok(Some(obj)) = repo.odb().read(&cid) {
                if obj.kind() == ObjectKind::Commit {
                    if let Ok(c) = Commit::parse(obj.data()) {
                        for &p in c.parents() {
                            if !excluded.contains(&p) {
                                stack.push(p);
                            }
                        }
                    }
                }
            }
        }
    }

    // Parse pathspec if provided (used for both history simplification and tree filtering).
    let pathspec: Option<rgit_refs_config::Pathspec> = if fe_opts.pathspecs.is_empty() {
        None
    } else {
        let ps_strings: Vec<String> = fe_opts
            .pathspecs
            .iter()
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .collect();
        Some(rgit_refs_config::Pathspec::parse(
            &ps_strings,
            &rgit_refs_config::PathspecOptions::default(),
            Path::new(repo.prefix()),
        )?)
    };

    // Collect commits to export and topological order (parents strictly before children).
    // When pathspecs are given, apply Git TREESAME history simplification & parent rewriting.
    let mut commits_map: HashMap<ObjectId, Commit> = HashMap::new();
    let mut rewritten_parents: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
    let topo_commits: Vec<ObjectId>;

    if let Some(ref ps) = pathspec {
        let mut walk_opts = crate::cmd::rev_list::WalkOpts::default();
        for (_, cid) in &commit_refs {
            walk_opts.include.push(*cid);
        }
        for (_, _, tag) in &annotated_tags {
            if let Ok(cid) = peel_to_commit(repo.odb(), tag.object()) {
                walk_opts.include.push(cid);
            }
        }
        walk_opts.exclude = negative_tips;
        walk_opts.parents = true;
        walk_opts.order_explicit = true;
        walk_opts.sort_mode = crate::cmd::rev_simplify::SortMode::Topo;
        walk_opts.reverse = true;

        let simplified =
            crate::cmd::rev_simplify::run_simplified_walk(repo.odb(), &walk_opts, Some(ps))?;
        for &cid in &simplified.commits {
            let obj = repo
                .odb()
                .read(&cid)?
                .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;
            if obj.kind() == ObjectKind::Commit {
                commits_map.insert(cid, Commit::parse(obj.data())?);
            }
        }
        rewritten_parents = simplified.rewritten_parents;
        topo_commits = simplified
            .commits
            .into_iter()
            .filter(|cid| commits_map.contains_key(cid))
            .collect();

        // Remap ref tips to their simplified commit targets (dropping refs with no matching commits).
        let mut remapped_refs: Vec<(String, ObjectId)> = Vec::with_capacity(commit_refs.len());
        for (rname, orig_tip) in commit_refs {
            match simplified.simplified_to.get(&orig_tip) {
                Some(Some(new_tip)) => remapped_refs.push((rname, *new_tip)),
                Some(None) => {}
                None => {
                    if commits_map.contains_key(&orig_tip) {
                        remapped_refs.push((rname, orig_tip));
                    }
                }
            }
        }
        commit_refs = remapped_refs;
    } else {
        let mut walk_stack: Vec<ObjectId> = Vec::new();
        for (_, cid) in &commit_refs {
            walk_stack.push(*cid);
        }
        for (_, _, tag) in &annotated_tags {
            if let Ok(cid) = peel_to_commit(repo.odb(), tag.object()) {
                walk_stack.push(cid);
            }
        }
        while let Some(cid) = walk_stack.pop() {
            if excluded.contains(&cid) || commits_map.contains_key(&cid) {
                continue;
            }
            let obj = repo
                .odb()
                .read(&cid)?
                .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;
            if obj.kind() != ObjectKind::Commit {
                continue;
            }
            let c = Commit::parse(obj.data())?;
            for &p in c.parents() {
                if !excluded.contains(&p) && !commits_map.contains_key(&p) {
                    walk_stack.push(p);
                }
            }
            commits_map.insert(cid, c);
        }
        topo_commits = fe_topo_sort(&commits_map);
    }

    // Assign an emitting refname to every commit in `commits_map`.
    // Prefer `refs/heads/*`, then other refs, then `refs/tags/*`.
    let mut sorted_commit_refs = commit_refs.clone();
    sorted_commit_refs.sort_by(|a, b| {
        fe_ref_priority(&a.0)
            .cmp(&fe_ref_priority(&b.0))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut commit_owner: HashMap<ObjectId, String> = HashMap::new();
    for (rname, tip) in &sorted_commit_refs {
        let mut cur = *tip;
        while commits_map.contains_key(&cur) && !commit_owner.contains_key(&cur) {
            commit_owner.insert(cur, rname.clone());
            let first_parent = rewritten_parents
                .get(&cur)
                .and_then(|ps| ps.first().copied())
                .or_else(|| commits_map.get(&cur).and_then(|c| c.parents().first().copied()));
            if let Some(p0) = first_parent {
                cur = p0;
            } else {
                break;
            }
        }
    }
    // Second pass: assign any remaining unowned commits (e.g. non-first-parent ancestry or
    // commits only reachable via annotated tags).
    let mut owner_seeds: Vec<(String, ObjectId)> = sorted_commit_refs.clone();
    for (rname, _, tag) in &annotated_tags {
        if let Ok(cid) = peel_to_commit(repo.odb(), tag.object()) {
            owner_seeds.push((rname.clone(), cid));
        }
    }
    for (rname, seed) in &owner_seeds {
        let mut stack = vec![*seed];
        let mut visited: HashSet<ObjectId> = HashSet::new();
        while let Some(cid) = stack.pop() {
            if !commits_map.contains_key(&cid) || !visited.insert(cid) {
                continue;
            }
            commit_owner.entry(cid).or_insert_with(|| rname.clone());
            let parents_slice: &[ObjectId] = rewritten_parents
                .get(&cid)
                .map(|v| v.as_slice())
                .or_else(|| commits_map.get(&cid).map(|c| c.parents()))
                .unwrap_or(&[]);
            for &p in parents_slice {
                if commits_map.contains_key(&p) && !commit_owner.contains_key(&p) {
                    stack.push(p);
                }
            }
        }
    }

    // Track current ref tips in the fast-import stream + flattened tree cache.
    let mut branch_tip: HashMap<String, ObjectId> = HashMap::new();
    let mut tree_cache: HashMap<ObjectId, BTreeMap<Vec<u8>, (FileMode, ObjectId)>> = HashMap::new();
    let mut emitted_commits: u64 = 0;

    for cid in &topo_commits {
        let c = &commits_map[cid];
        let ref_name = commit_owner
            .get(cid)
            .cloned()
            .unwrap_or_else(|| "HEAD".to_string());

        let raw_parents: &[ObjectId] = rewritten_parents
            .get(cid)
            .map(|v| v.as_slice())
            .unwrap_or_else(|| c.parents());
        let mut filtered_parents: Vec<ObjectId> = Vec::with_capacity(raw_parents.len());
        for &p in raw_parents {
            if (commits_map.contains_key(&p)
                || id_to_mark.contains_key(&p)
                || fe_opts.reference_excluded_parents)
                && !filtered_parents.contains(&p)
            {
                filtered_parents.push(p);
            }
        }

        let cur_leaves = fe_flatten_tree_filtered(
            repo.odb(),
            c.tree(),
            pathspec.as_ref(),
            &mut tree_cache,
        )?;
        let parent_leaves: BTreeMap<Vec<u8>, (FileMode, ObjectId)> = if fe_opts.full_tree {
            BTreeMap::new()
        } else if let Some(&p0) = filtered_parents.first() {
            let p0_tree = if let Some(pc) = commits_map.get(&p0) {
                *pc.tree()
            } else {
                peel_to_tree(repo.odb(), &p0)?
            };
            fe_flatten_tree_filtered(repo.odb(), &p0_tree, pathspec.as_ref(), &mut tree_cache)?
        } else {
            BTreeMap::new()
        };

        // Determine deleted and modified/added paths.
        let mut deletions: Vec<&[u8]> = Vec::new();
        let mut modifications: Vec<(&[u8], FileMode, ObjectId)> = Vec::new();
        let use_deleteall = fe_opts.full_tree
            || (filtered_parents.is_empty() && branch_tip.contains_key(&ref_name));

        if use_deleteall {
            for (path, &(mode, oid)) in &cur_leaves {
                modifications.push((path.as_slice(), mode, oid));
            }
        } else {
            for path in parent_leaves.keys() {
                if !cur_leaves.contains_key(path) {
                    deletions.push(path.as_slice());
                }
            }
            for (path, &(mode, oid)) in &cur_leaves {
                if parent_leaves.get(path) != Some(&(mode, oid)) {
                    modifications.push((path.as_slice(), mode, oid));
                }
            }
        }

        // Emit any required blobs BEFORE the commit command (unless `--no-data`).
        if !fe_opts.no_data {
            for &(_, mode, oid) in &modifications {
                if mode == FileMode::Gitlink || id_to_mark.contains_key(&oid) {
                    continue;
                }
                let obj = repo
                    .odb()
                    .read(&oid)?
                    .ok_or_else(|| CliError::fatal(format!("missing blob {}", oid)))?;
                let bmark = next_mark;
                next_mark += 1;
                id_to_mark.insert(oid, bmark);
                mark_to_id.insert(bmark, oid);
                writeln!(out, "blob")?;
                writeln!(out, "mark :{}", bmark)?;
                if fe_opts.show_original_ids {
                    writeln!(out, "original-oid {}", oid)?;
                }
                writeln!(out, "data {}", obj.data().len())?;
                out.write_all(obj.data())?;
                writeln!(out)?;
            }
        }

        // Emit `reset <ref>` before a root commit so fast-import clears any pre-existing ref.
        if filtered_parents.is_empty() {
            writeln!(out, "reset {}", ref_name)?;
        }

        let cmark = *id_to_mark.entry(*cid).or_insert_with(|| {
            let m = next_mark;
            next_mark += 1;
            mark_to_id.insert(m, *cid);
            m
        });

        writeln!(out, "commit {}", ref_name)?;
        writeln!(out, "mark :{}", cmark)?;
        if fe_opts.show_original_ids {
            writeln!(out, "original-oid {}", cid)?;
        }
        writeln!(out, "author {}", c.author().format())?;
        writeln!(out, "committer {}", c.committer().format())?;
        if let Some(enc) = c.encoding() {
            writeln!(out, "encoding {}", enc)?;
        }
        let msg = c.message_bytes();
        writeln!(out, "data {}", msg.len())?;
        out.write_all(msg)?;
        if !msg.is_empty() && !msg.ends_with(b"\n") {
            writeln!(out)?;
        }

        if let Some(&p0) = filtered_parents.first() {
            if let Some(&pm) = id_to_mark.get(&p0) {
                writeln!(out, "from :{}", pm)?;
            } else {
                writeln!(out, "from {}", p0)?;
            }
            for &pm_oid in &filtered_parents[1..] {
                if let Some(&mm) = id_to_mark.get(&pm_oid) {
                    writeln!(out, "merge :{}", mm)?;
                } else {
                    writeln!(out, "merge {}", pm_oid)?;
                }
            }
        }

        if use_deleteall {
            writeln!(out, "deleteall")?;
        }
        for path in deletions {
            writeln!(out, "D {}", format_fe_path(path))?;
        }
        for (path, mode, oid) in modifications {
            let mode_str = format_mode_octal(mode);
            if fe_opts.no_data || mode == FileMode::Gitlink {
                writeln!(out, "M {} {} {}", mode_str, oid, format_fe_path(path))?;
            } else if let Some(&bm) = id_to_mark.get(&oid) {
                writeln!(out, "M {} :{} {}", mode_str, bm, format_fe_path(path))?;
            } else {
                writeln!(out, "M {} {} {}", mode_str, oid, format_fe_path(path))?;
            }
        }
        writeln!(out)?;

        branch_tip.insert(ref_name, *cid);
        emitted_commits += 1;
        if let Some(step) = fe_opts.progress {
            if step > 0 && emitted_commits % step == 0 {
                writeln!(out, "progress {} objects", emitted_commits)?;
            }
        }
    }

    // Emit `reset <ref>\nfrom <target>\n\n` for any branch or lightweight tag whose final tip
    // differs from `branch_tip`.
    for (rname, target_oid) in &sorted_commit_refs {
        if branch_tip.get(rname) == Some(target_oid) {
            continue;
        }
        if excluded.contains(target_oid) && !id_to_mark.contains_key(target_oid) {
            continue;
        }
        writeln!(out, "reset {}", rname)?;
        if let Some(&m) = id_to_mark.get(target_oid) {
            writeln!(out, "from :{}", m)?;
        } else {
            writeln!(out, "from {}", target_oid)?;
        }
        writeln!(out)?;
    }

    // Emit annotated tags (tags targeting non-tags first, then nested tags).
    annotated_tags.sort_by(|a, b| {
        let a_nested = a.2.target_kind() == ObjectKind::Tag;
        let b_nested = b.2.target_kind() == ObjectKind::Tag;
        a_nested.cmp(&b_nested).then_with(|| a.0.cmp(&b.0))
    });

    for (rname, tag_oid, tag) in &annotated_tags {
        let short_name = rname.strip_prefix("refs/tags/").unwrap_or(rname);
        let target_oid = *tag.object();

        // Check if target object was exported or filtered out.
        let resolved_target = if id_to_mark.contains_key(&target_oid)
            || tag.target_kind() != ObjectKind::Commit
        {
            Some(target_oid)
        } else {
            match fe_opts.tag_of_filtered {
                FeTagOfFilteredMode::Drop => continue,
                FeTagOfFilteredMode::Abort => {
                    return Err(CliError::fatal(format!(
                        "Tag {} points to filtered/unexported object {}",
                        short_name, target_oid
                    )));
                }
                FeTagOfFilteredMode::Rewrite => {
                    // Walk first-parent chain to nearest exported ancestor.
                    let mut cur = target_oid;
                    let mut found = None;
                    let mut guard = 0usize;
                    while guard < 10_000 {
                        guard += 1;
                        if id_to_mark.contains_key(&cur) {
                            found = Some(cur);
                            break;
                        }
                        match repo.odb().read(&cur)? {
                            Some(obj) if obj.kind() == ObjectKind::Commit => {
                                let c = Commit::parse(obj.data())?;
                                match c.parents().first().copied() {
                                    Some(p) => cur = p,
                                    None => break,
                                }
                            }
                            _ => break,
                        }
                    }
                    match found {
                        Some(oid) => Some(oid),
                        None => continue,
                    }
                }
            }
        };

        let Some(final_target) = resolved_target else {
            continue;
        };

        // Handle `--signed-tags=...`.
        let raw_msg = tag.message_bytes();
        let sig_marker = b"-----BEGIN PGP SIGNATURE-----";
        let msg_bytes: Vec<u8> = if let Some(pos) = find_subslice(raw_msg, sig_marker) {
            match fe_opts.signed_tags {
                FeSignedTagsMode::Abort => {
                    return Err(CliError::fatal(format!(
                        "encountered signed tag {}; use --signed-tags=<mode> to handle it",
                        tag_oid
                    )));
                }
                FeSignedTagsMode::Verbatim => raw_msg.to_vec(),
                FeSignedTagsMode::WarnVerbatim => {
                    eprintln!("warning: exporting signed tag {}", short_name);
                    raw_msg.to_vec()
                }
                FeSignedTagsMode::WarnStrip => {
                    eprintln!("warning: stripping signature from tag {}", short_name);
                    raw_msg[..pos].to_vec()
                }
                FeSignedTagsMode::Strip => raw_msg[..pos].to_vec(),
            }
        } else {
            raw_msg.to_vec()
        };

        writeln!(out, "tag {}", short_name)?;
        if let Some(&m) = id_to_mark.get(&final_target) {
            writeln!(out, "from :{}", m)?;
        } else {
            writeln!(out, "from {}", final_target)?;
        }
        if fe_opts.show_original_ids {
            writeln!(out, "original-oid {}", tag_oid)?;
        }
        if let Some(tagger) = tag.tagger() {
            writeln!(out, "tagger {}", tagger.format())?;
        } else if fe_opts.fake_missing_tagger {
            writeln!(
                out,
                "tagger Unspecified Tagger <unspecified-tagger> 0 +0000"
            )?;
        }
        writeln!(out, "data {}", msg_bytes.len())?;
        out.write_all(&msg_bytes)?;
        if !msg_bytes.is_empty() && !msg_bytes.ends_with(b"\n") {
            writeln!(out)?;
        }
        writeln!(out)?;
    }

    if let Some(ref p) = fe_opts.export_marks {
        save_marks_file(p, &mark_to_id)?;
    }

    Ok(())
}

fn parse_fe_options(args: &[String]) -> Result<FeOptions, CliError> {
    let mut opts = FeOptions::default();
    let mut i = 0;
    let mut after_dd = false;
    let mut negate = false;

    while i < args.len() {
        let arg = &args[i];
        if after_dd {
            opts.pathspecs.push(arg.as_bytes().to_vec());
            i += 1;
            continue;
        }
        if arg == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        match arg.as_str() {
            "--all" => opts.all = true,
            "--branches" => opts.branches_glob = Some(String::new()),
            "--tags" => opts.tags_glob = Some(String::new()),
            "--remotes" => opts.remotes_glob = Some(String::new()),
            "--no-data" => opts.no_data = true,
            "--data" => opts.no_data = false,
            "--full-tree" => opts.full_tree = true,
            "--no-full-tree" => opts.full_tree = false,
            "--fake-missing-tagger" => opts.fake_missing_tagger = true,
            "--show-original-ids" => opts.show_original_ids = true,
            "--reference-excluded-parents" => opts.reference_excluded_parents = true,
            "--not" => negate = !negate,
            "--use-done-feature" | "--mark-tags" => {}
            _ if arg.starts_with("--branches=") => {
                opts.branches_glob = Some(arg["--branches=".len()..].to_string());
            }
            _ if arg.starts_with("--tags=") => {
                opts.tags_glob = Some(arg["--tags=".len()..].to_string());
            }
            _ if arg.starts_with("--remotes=") => {
                opts.remotes_glob = Some(arg["--remotes=".len()..].to_string());
            }
            _ if arg.starts_with("--signed-tags=") => {
                opts.signed_tags = parse_fe_signed_tags(&arg["--signed-tags=".len()..])?;
            }
            "--signed-tags" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--signed-tags requires a value"))?;
                opts.signed_tags = parse_fe_signed_tags(val)?;
            }
            _ if arg.starts_with("--tag-of-filtered-object=") => {
                opts.tag_of_filtered =
                    parse_fe_tag_of_filtered(&arg["--tag-of-filtered-object=".len()..])?;
            }
            "--tag-of-filtered-object" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--tag-of-filtered-object requires a value"))?;
                opts.tag_of_filtered = parse_fe_tag_of_filtered(val)?;
            }
            _ if arg.starts_with("--export-marks=") => {
                opts.export_marks = Some(PathBuf::from(&arg["--export-marks=".len()..]));
            }
            "--export-marks" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--export-marks requires a path"))?;
                opts.export_marks = Some(PathBuf::from(val));
            }
            _ if arg.starts_with("--import-marks=") => {
                opts.import_marks = Some(PathBuf::from(&arg["--import-marks=".len()..]));
            }
            "--import-marks" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--import-marks requires a path"))?;
                opts.import_marks = Some(PathBuf::from(val));
            }
            _ if arg.starts_with("--import-marks-if-exists=") => {
                opts.import_marks_if_exists =
                    Some(PathBuf::from(&arg["--import-marks-if-exists=".len()..]));
            }
            _ if arg.starts_with("--progress=") => {
                let n = arg["--progress=".len()..]
                    .parse::<u64>()
                    .map_err(|_| CliError::usage(format!("invalid --progress '{}'", arg)))?;
                opts.progress = Some(n);
            }
            _ if arg.starts_with("--reencode=") || arg.starts_with("--date-format=") => {}
            _ if arg.starts_with("--") => {
                return Err(CliError::usage(format!("unknown option '{}'", arg)));
            }
            _ => {
                if let Some(stripped) = arg.strip_prefix('^') {
                    opts.rev_args.push((!negate, stripped.to_string()));
                } else {
                    opts.rev_args.push((negate, arg.clone()));
                }
            }
        }
        i += 1;
    }

    Ok(opts)
}

fn parse_fe_signed_tags(val: &str) -> Result<FeSignedTagsMode, CliError> {
    match val {
        "abort" => Ok(FeSignedTagsMode::Abort),
        "verbatim" | "ignore" => Ok(FeSignedTagsMode::Verbatim),
        "warn" | "warn-verbatim" => Ok(FeSignedTagsMode::WarnVerbatim),
        "warn-strip" => Ok(FeSignedTagsMode::WarnStrip),
        "strip" => Ok(FeSignedTagsMode::Strip),
        other => Err(CliError::usage(format!(
            "unknown --signed-tags mode '{}'",
            other
        ))),
    }
}

fn parse_fe_tag_of_filtered(val: &str) -> Result<FeTagOfFilteredMode, CliError> {
    match val {
        "abort" => Ok(FeTagOfFilteredMode::Abort),
        "drop" => Ok(FeTagOfFilteredMode::Drop),
        "rewrite" => Ok(FeTagOfFilteredMode::Rewrite),
        other => Err(CliError::usage(format!(
            "unknown --tag-of-filtered-object mode '{}'",
            other
        ))),
    }
}

fn resolve_fe_spec_oid(repo: &Repo, spec: &str) -> Result<ObjectId, CliError> {
    crate::cli_util::resolve_rev(repo, spec)
}

fn expand_fe_refname(repo: &Repo, spec: &str) -> String {
    if spec == "HEAD" || spec == "@" {
        let mut cur = "HEAD".to_string();
        for _ in 0..8 {
            match repo.refs().read(&cur) {
                Ok(Some(RefValue::Symbolic(target))) => cur = target,
                _ => break,
            }
        }
        return cur;
    }
    if spec.starts_with("refs/") {
        return spec.to_string();
    }
    for prefix in ["refs/heads/", "refs/tags/", "refs/remotes/"] {
        let cand = format!("{}{}", prefix, spec);
        if repo.refs().resolve(&cand).ok().flatten().is_some() {
            return cand;
        }
    }
    spec.to_string()
}

fn classify_fe_positive_ref(
    repo: &Repo,
    ref_name: String,
    oid: ObjectId,
    commit_refs: &mut Vec<(String, ObjectId)>,
    annotated_tags: &mut Vec<(String, ObjectId, Tag)>,
    seen_commit_ref: &mut HashSet<String>,
    seen_tag_ref: &mut HashSet<String>,
) -> Result<(), CliError> {
    let Some(obj) = repo.odb().read(&oid)? else {
        return Err(CliError::fatal(format!("missing object {} for {}", oid, ref_name)));
    };
    match obj.kind() {
        ObjectKind::Commit => {
            if seen_commit_ref.insert(ref_name.clone()) {
                commit_refs.push((ref_name, oid));
            }
        }
        ObjectKind::Tag => {
            if seen_tag_ref.insert(ref_name.clone()) {
                let tag = Tag::parse(obj.data())?;
                annotated_tags.push((ref_name, oid, tag));
            }
        }
        _ => {}
    }
    Ok(())
}

fn fe_ref_priority(ref_name: &str) -> u8 {
    if ref_name.starts_with("refs/heads/") {
        0
    } else if ref_name.starts_with("refs/tags/") {
        2
    } else {
        1
    }
}

fn fe_topo_sort(commits: &HashMap<ObjectId, Commit>) -> Vec<ObjectId> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let mut in_deg: HashMap<ObjectId, usize> = HashMap::with_capacity(commits.len());
    let mut children: HashMap<ObjectId, Vec<ObjectId>> = HashMap::with_capacity(commits.len());

    for (&cid, c) in commits {
        let mut deg = 0usize;
        let mut seen_p: HashSet<ObjectId> = HashSet::new();
        for &p in c.parents() {
            if commits.contains_key(&p) && seen_p.insert(p) {
                deg += 1;
                children.entry(p).or_default().push(cid);
            }
        }
        in_deg.insert(cid, deg);
    }

    let mut heap: BinaryHeap<Reverse<(i64, ObjectId)>> = BinaryHeap::new();
    for (&cid, &deg) in &in_deg {
        if deg == 0 {
            let t = commits[&cid].committer().when().seconds();
            heap.push(Reverse((t, cid)));
        }
    }

    let mut order = Vec::with_capacity(commits.len());
    while let Some(Reverse((_, cid))) = heap.pop() {
        order.push(cid);
        if let Some(ch_list) = children.get(&cid) {
            for &ch in ch_list {
                if let Some(d) = in_deg.get_mut(&ch) {
                    *d -= 1;
                    if *d == 0 {
                        let t = commits[&ch].committer().when().seconds();
                        heap.push(Reverse((t, ch)));
                    }
                }
            }
        }
    }
    order
}

fn fe_flatten_tree_filtered(
    odb: &Odb,
    tree_oid: &ObjectId,
    pathspec: Option<&rgit_refs_config::Pathspec>,
    cache: &mut HashMap<ObjectId, BTreeMap<Vec<u8>, (FileMode, ObjectId)>>,
) -> Result<BTreeMap<Vec<u8>, (FileMode, ObjectId)>, CliError> {
    if !cache.contains_key(tree_oid) {
        let all = crate::cmd::merge::flatten_tree_leaves(odb, tree_oid)?;
        let filtered = match pathspec {
            None => all,
            Some(ps) => all
                .into_iter()
                .filter(|(p, _)| ps.matches(p, false))
                .collect(),
        };
        cache.insert(*tree_oid, filtered);
    }
    Ok(cache.get(tree_oid).expect("just inserted").clone())
}

fn format_fe_path(path: &[u8]) -> String {
    let needs_quote = path.starts_with(b"\"")
        || path
            .iter()
            .any(|&b| b < 0x20 || b == b'\\' || b == b'"' || b >= 0x80);
    if needs_quote {
        quote_path(path, true)
    } else {
        String::from_utf8_lossy(path).into_owned()
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::cat_file::cat_file_with_io;
    use std::io::Cursor;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempRepo {
        root: PathBuf,
    }

    impl TempRepo {
        fn new(tag: &str) -> Self {
            let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "rgit-cli-odb-test-{}-{}-{}",
                std::process::id(),
                tag,
                n
            ));
            let _ = fs::remove_dir_all(&root);
            let gd = root.join(".git");
            fs::create_dir_all(gd.join("objects/pack")).unwrap();
            fs::create_dir_all(gd.join("refs/heads")).unwrap();
            fs::create_dir_all(gd.join("refs/tags")).unwrap();
            fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
            fs::write(
                gd.join("config"),
                "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\
                 [user]\n\tname = Test User\n\temail = test@example.com\n",
            )
            .unwrap();
            TempRepo { root }
        }

        fn opts(&self) -> GlobalOpts {
            GlobalOpts {
                git_dir: Some(self.root.join(".git")),
                work_tree: Some(self.root.clone()),
                ..GlobalOpts::default()
            }
        }
    }

    impl Drop for TempRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn hash_object_and_cat_file_modes_including_literally_and_batch() {
        let tr = TempRepo::new("hash_cat");
        let opts = tr.opts();

        // hash-object -w --stdin
        let mut out = Vec::new();
        hash_object_with_io(
            &opts,
            &s(&["-w", "--stdin"]),
            Cursor::new(b"hello world\n".as_slice()),
            &mut out,
        )
        .unwrap();
        let blob_hex = String::from_utf8(out).unwrap().trim().to_string();
        assert_eq!(blob_hex, "3b18e512dba79e4c8300dd08aeb37f8e728b8dad");

        // cat-file -t, -s, -e, -p, blob
        for (flag, expected) in [
            ("-t", "blob\n"),
            ("-s", "12\n"),
            ("-p", "hello world\n"),
        ] {
            let mut buf = Vec::new();
            let code =
                cat_file_with_io(&opts, &s(&[flag, &blob_hex]), Cursor::new(b""), &mut buf)
                    .unwrap();
            assert_eq!(code, 0);
            assert_eq!(String::from_utf8(buf).unwrap(), expected);
        }
        let mut buf = Vec::new();
        assert_eq!(
            cat_file_with_io(&opts, &s(&["-e", &blob_hex]), Cursor::new(b""), &mut buf).unwrap(),
            0
        );
        assert_eq!(
            cat_file_with_io(
                &opts,
                &s(&["-e", "0000000000000000000000000000000000000001"]),
                Cursor::new(b""),
                &mut buf
            )
            .unwrap(),
            1
        );

        // --literally with bogus type + cat-file --allow-unknown-type
        let mut lit_out = Vec::new();
        hash_object_with_io(
            &opts,
            &s(&["-w", "--literally", "-t", "bogus", "--stdin"]),
            Cursor::new(b"custom payload".as_slice()),
            &mut lit_out,
        )
        .unwrap();
        let bogus_hex = String::from_utf8(lit_out).unwrap().trim().to_string();
        let mut type_out = Vec::new();
        cat_file_with_io(
            &opts,
            &s(&["--allow-unknown-type", "-t", &bogus_hex]),
            Cursor::new(b""),
            &mut type_out,
        )
        .unwrap();
        assert_eq!(String::from_utf8(type_out).unwrap(), "bogus\n");

        // --batch-check, --batch, --batch-command
        let mut bc_out = Vec::new();
        let input = format!("{} extra\n0000000000000000000000000000000000000001\n", blob_hex);
        cat_file_with_io(
            &opts,
            &s(&["--batch-check=%(objectname) %(objecttype) %(objectsize) %(rest)"]),
            Cursor::new(input.as_bytes()),
            &mut bc_out,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(bc_out).unwrap(),
            format!(
                "{} blob 12 extra\n0000000000000000000000000000000000000001 missing\n",
                blob_hex
            )
        );

        let mut cmd_out = Vec::new();
        let cmd_in = format!("info {}\ncontents {}\nflush\n", blob_hex, blob_hex);
        cat_file_with_io(
            &opts,
            &s(&["--batch-command", "--buffer"]),
            Cursor::new(cmd_in.as_bytes()),
            &mut cmd_out,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(cmd_out).unwrap(),
            format!("{} blob 12\n{} blob 12\nhello world\n\n", blob_hex, blob_hex)
        );

        let mut flush_err_out = Vec::new();
        assert!(cat_file_with_io(
            &opts,
            &s(&["--batch-command"]),
            Cursor::new(b"flush\n".as_slice()),
            &mut flush_err_out,
        )
        .is_err());
    }

    #[test]
    fn mktree_ls_tree_commit_tree_mktag_and_write_tree() {
        let tr = TempRepo::new("tree_commit_tag");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();

        let b1 = repo.odb().write(ObjectKind::Blob, b"alpha\n").unwrap();
        let b2 = repo.odb().write(ObjectKind::Blob, b"beta!\n").unwrap();

        // mktree for sub/
        let mut sub_out = Vec::new();
        let sub_in = format!("100644 blob {}\tfile2.txt\n", b2);
        mktree_with_io(&opts, &[], Cursor::new(sub_in.as_bytes()), &mut sub_out).unwrap();
        let sub_tree_hex = String::from_utf8(sub_out).unwrap().trim().to_string();

        // mktree for root tree
        let mut root_out = Vec::new();
        let root_in = format!(
            "100644 blob {}\tfile1.txt\n040000 tree {}\tsub\n",
            b1, sub_tree_hex
        );
        mktree_with_io(&opts, &[], Cursor::new(root_in.as_bytes()), &mut root_out).unwrap();
        let root_tree_hex = String::from_utf8(root_out).unwrap().trim().to_string();

        // ls-tree -r -l and --format
        let mut ls_out = Vec::new();
        ls_tree_with_io(&opts, &s(&["-r", "-l", &root_tree_hex]), &mut ls_out).unwrap();
        let ls_text = String::from_utf8(ls_out).unwrap();
        assert!(ls_text.contains("file1.txt"));
        assert!(ls_text.contains("sub/file2.txt"));
        assert!(ls_text.contains("      6\t"));

        let mut fmt_out = Vec::new();
        ls_tree_with_io(
            &opts,
            &s(&["-r", "--format=%(objectmode):%(objecttype):%(path)", &root_tree_hex]),
            &mut fmt_out,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(fmt_out).unwrap(),
            "100644:blob:file1.txt\n100644:blob:sub/file2.txt\n"
        );

        // commit-tree
        let mut c_out = Vec::new();
        commit_tree_with_io(
            &opts,
            &s(&[&root_tree_hex, "-m", "initial commit"]),
            Cursor::new(b""),
            &mut c_out,
        )
        .unwrap();
        let commit_hex = String::from_utf8(c_out).unwrap().trim().to_string();
        let commit_oid = ObjectId::from_hex(&commit_hex).unwrap();
        repo.refs()
            .update(&RefName::new("refs/heads/main").unwrap(), &commit_oid, None, None)
            .unwrap();

        // mktag
        let tag_in = format!(
            "object {}\ntype commit\ntag v1.0\ntagger Test User <test@example.com> 1700000000 +0000\n\nrelease 1.0\n",
            commit_hex
        );
        let mut tag_out = Vec::new();
        mktag_with_io(&opts, &[], Cursor::new(tag_in.as_bytes()), &mut tag_out).unwrap();
        let tag_hex = String::from_utf8(tag_out).unwrap().trim().to_string();
        let (kind, _) = repo
            .odb()
            .read_header(&ObjectId::from_hex(&tag_hex).unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(kind, ObjectKind::Tag);

        // write-tree with index populated via read_tree
        let mut idx = rgit_index_worktree::Index::new();
        idx.read_tree(
            repo.odb(),
            &rgit_index_worktree::ReadTreeOptions {
                trees: vec![ObjectId::from_hex(&root_tree_hex).unwrap()],
                ..Default::default()
            },
        )
        .unwrap();
        idx.write(repo.index_path(), &IndexWriteOptions::default())
            .unwrap();
        let mut wt_out = Vec::new();
        write_tree_with_io(&opts, &[], &mut wt_out).unwrap();
        assert_eq!(String::from_utf8(wt_out).unwrap().trim(), root_tree_hex);

        let mut wt_pfx_out = Vec::new();
        write_tree_with_io(&opts, &s(&["--prefix=sub/"]), &mut wt_pfx_out).unwrap();
        assert_eq!(String::from_utf8(wt_pfx_out).unwrap().trim(), sub_tree_hex);
    }

    #[test]
    fn fast_import_and_notes_roundtrip() {
        let tr = TempRepo::new("fi_notes");
        let opts = tr.opts();

        let stream = "\
blob
mark :1
data 6
hello

commit refs/heads/main
mark :2
author Alice <alice@example.com> 1700000000 +0000
committer Alice <alice@example.com> 1700000000 +0000
data 12
first commit
M 100644 :1 a.txt
M 100644 inline dir/b.txt
data 6
world

commit refs/heads/main
mark :3
committer Alice <alice@example.com> 1700000100 +0000
data 13
second commit
from :2
R a.txt renamed.txt
C dir/b.txt dir/c.txt
D dir/b.txt

tag v1
from :3
tagger Alice <alice@example.com> 1700000200 +0000
data 4
tag

done
";
        let mut fi_out = Vec::new();
        fast_import_with_io(
            &opts,
            &s(&["--done"]),
            Cursor::new(stream.as_bytes()),
            &mut fi_out,
        )
        .unwrap();

        // Verify refs and tree contents via ls-tree.
        let mut ls_out = Vec::new();
        ls_tree_with_io(&opts, &s(&["-r", "--name-only", "refs/heads/main"]), &mut ls_out)
            .unwrap();
        assert_eq!(
            String::from_utf8(ls_out).unwrap(),
            "dir/c.txt\nrenamed.txt\n"
        );

        // Test notes add, show, append, list, remove.
        let mut n_out = Vec::new();
        assert_eq!(
            notes_with_io(
                &opts,
                &s(&["add", "-m", "note line 1", "refs/heads/main"]),
                Cursor::new(b""),
                &mut n_out
            )
            .unwrap(),
            0
        );
        assert_eq!(
            notes_with_io(
                &opts,
                &s(&["append", "-m", "note line 2", "refs/heads/main"]),
                Cursor::new(b""),
                &mut n_out
            )
            .unwrap(),
            0
        );
        let mut show_out = Vec::new();
        assert_eq!(
            notes_with_io(
                &opts,
                &s(&["show", "refs/heads/main"]),
                Cursor::new(b""),
                &mut show_out
            )
            .unwrap(),
            0
        );
        assert_eq!(
            String::from_utf8(show_out).unwrap(),
            "note line 1\n\nnote line 2\n"
        );
    }

    #[test]
    fn hash_object_filters_validation_and_write_tree_empty_index() {
        let tr = TempRepo::new("ho_filters");
        let opts = tr.opts();

        // `.gitattributes` marking `*.txt text` normalizes CRLF -> LF on checkin.
        fs::write(tr.root.join(".gitattributes"), "*.txt text\n").unwrap();
        let lf_oid = rgit_object::hash_object(ObjectKind::Blob, b"line1\nline2\n");
        let crlf_oid = rgit_object::hash_object(ObjectKind::Blob, b"line1\r\nline2\r\n");

        let mut filtered_out = Vec::new();
        hash_object_with_io(
            &opts,
            &s(&["--stdin", "--path=doc.txt"]),
            Cursor::new(b"line1\r\nline2\r\n".as_slice()),
            &mut filtered_out,
        )
        .unwrap();
        assert_eq!(String::from_utf8(filtered_out).unwrap().trim(), lf_oid.to_hex());

        let doc_path = tr.root.join("doc.txt");
        fs::write(&doc_path, b"line1\r\nline2\r\n").unwrap();

        let mut raw_out = Vec::new();
        hash_object_with_io(
            &opts,
            &s(&["--no-filters", doc_path.to_str().unwrap()]),
            Cursor::new(b""),
            &mut raw_out,
        )
        .unwrap();
        assert_eq!(String::from_utf8(raw_out).unwrap().trim(), crlf_oid.to_hex());

        // `--path` combined with `--no-filters` is rejected.
        let mut bad_combo = Vec::new();
        assert!(hash_object_with_io(
            &opts,
            &s(&["--stdin", "--no-filters", "--path=doc.txt"]),
            Cursor::new(b"line1\r\nline2\r\n".as_slice()),
            &mut bad_combo,
        )
        .is_err());

        // Multiple `--stdin` flags are rejected.
        let mut dup_out = Vec::new();
        assert!(hash_object_with_io(
            &opts,
            &s(&["--stdin", "--stdin"]),
            Cursor::new(b"x".as_slice()),
            &mut dup_out,
        )
        .is_err());

        // Malformed commit/tag/tree rejected without `--literally`, accepted with `--literally`.
        for ty in ["commit", "tag", "tree"] {
            let mut err_out = Vec::new();
            assert!(hash_object_with_io(
                &opts,
                &s(&["-t", ty, "--stdin"]),
                Cursor::new(b"not a valid git object\n".as_slice()),
                &mut err_out,
            )
            .is_err());

            let mut lit_out = Vec::new();
            hash_object_with_io(
                &opts,
                &s(&["-t", ty, "--literally", "--stdin"]),
                Cursor::new(b"not a valid git object\n".as_slice()),
                &mut lit_out,
            )
            .unwrap();
            assert_eq!(String::from_utf8(lit_out).unwrap().trim().len(), 40);
        }

        // `write-tree` with no `.git/index` produces the canonical empty tree.
        let mut empty_wt = Vec::new();
        write_tree_with_io(&opts, &[], &mut empty_wt).unwrap();
        assert_eq!(
            String::from_utf8(empty_wt).unwrap().trim(),
            "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
        );
    }

    #[test]
    fn cat_file_usage_deltabase_and_large_pack_bounded_lookup() {
        let tr = TempRepo::new("cf_pack");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();

        // Usage incompatibilities exit with 129.
        for bad in [&["-t", "-s"][..], &["--batch", "-p"][..], &["--batch-check", "-e"][..]] {
            let mut sink = Vec::new();
            let err = cat_file_with_io(&opts, &s(bad), Cursor::new(b""), &mut sink).unwrap_err();
            assert_eq!(err.code, 129, "expected usage 129 for {:?}", bad);
        }

        // Leading whitespace before batch-command verb is rejected.
        let mut sink = Vec::new();
        assert!(cat_file_with_io(
            &opts,
            &s(&["--batch-command"]),
            Cursor::new(b" info HEAD\n".as_slice()),
            &mut sink,
        )
        .is_err());

        // Build a multi-MiB delta-compressed packfile directly in `.git/objects/pack/`.
        let pack_dir = tr.root.join(".git/objects/pack");
        let mut writer = rgit_odb_pack::PackWriter::new(
            &pack_dir,
            rgit_odb_pack::PackWriterOptions {
                window: 10,
                depth: 10,
                use_ofs_delta: true,
                ..rgit_odb_pack::PackWriterOptions::default()
            },
        );
        // Base blob + similar delta-able blob + several 64 KiB blobs to exceed 2 MiB pack payload.
        let mut base_data = Vec::with_capacity(8192);
        for i in 0..512u32 {
            base_data.extend_from_slice(format!("record-{:04}-payload-data\n", i).as_bytes());
        }
        let mut derived_data = base_data.clone();
        derived_data.extend_from_slice(b"tail-edit-line\n");
        let base_oid = rgit_object::hash_object(ObjectKind::Blob, &base_data);
        let derived_oid = rgit_object::hash_object(ObjectKind::Blob, &derived_data);
        writer
            .add_with_path_hint(ObjectKind::Blob, base_oid, &base_data, Some(b"data.txt"))
            .unwrap();
        writer
            .add_with_path_hint(
                ObjectKind::Blob,
                derived_oid,
                &derived_data,
                Some(b"data.txt"),
            )
            .unwrap();

        let mut target_oid = base_oid;
        let mut target_payload = Vec::new();
        for idx in 0..48u32 {
            // Incompressible-ish deterministic payload per object so the pack is multi-MiB.
            let mut buf = vec![0u8; 64 * 1024];
            let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ ((idx as u64 + 1) << 32);
            for chunk in buf.chunks_exact_mut(8) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                chunk.copy_from_slice(&state.to_le_bytes());
            }
            let oid = rgit_object::hash_object(ObjectKind::Blob, &buf);
            writer.add(ObjectKind::Blob, oid, &buf).unwrap();
            if idx == 23 {
                target_oid = oid;
                target_payload = buf;
            }
        }
        let res = writer.finish().unwrap();
        assert!(res.pack_bytes > 2 * 1024 * 1024);
        drop(repo);

        // Single `cat-file -p <sha>` retrieves exact 64 KiB object via `.idx` v2 fanout lookup.
        let mut out = Vec::new();
        cat_file_with_io(&opts, &s(&["-p", &target_oid.to_hex()]), Cursor::new(b""), &mut out)
            .unwrap();
        assert_eq!(out, target_payload);

        // `%(deltabase)` reports the delta base OID for the delta-compressed blob.
        let mut db_out = Vec::new();
        let query = format!("{}\n{}\n", base_oid, derived_oid);
        cat_file_with_io(
            &opts,
            &s(&["--batch-check=%(deltabase)"]),
            Cursor::new(query.as_bytes()),
            &mut db_out,
        )
        .unwrap();
        let db_lines: Vec<String> = String::from_utf8(db_out)
            .unwrap()
            .lines()
            .map(|l| l.to_string())
            .collect();
        assert_eq!(db_lines.len(), 2);
        // One of the pair is the base (null OID) and the other is a delta pointing to its partner.
        let zero = "0".repeat(40);
        assert!(
            (db_lines[0] == zero && db_lines[1] == base_oid.to_hex())
                || (db_lines[1] == zero && db_lines[0] == derived_oid.to_hex()),
            "expected one delta base pair, got {:?}",
            db_lines
        );
    }

    #[test]
    fn ls_tree_trailing_slash_literal_wildcards_prefix_and_flag_conflicts() {
        let tr = TempRepo::new("ls_tree_edge");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();
        let empty_blob = repo.odb().write(ObjectKind::Blob, b"").unwrap();
        let b1 = repo.odb().write(ObjectKind::Blob, b"111\n").unwrap();
        let b2 = repo.odb().write(ObjectKind::Blob, b"222\n").unwrap();

        let write_tree = |entries: Vec<TreeEntry>| {
            let mut t = Tree::new();
            for e in entries {
                t.insert(e);
            }
            repo.odb().write(ObjectKind::Tree, &t.serialize()).unwrap()
        };

        // Build tree with: 1.txt, path3/1.txt, path3/2.txt, a/one, aa/two, a[a]/three
        let path3_oid = write_tree(vec![
            TreeEntry::new(FileMode::Regular, b"1.txt".to_vec(), b1),
            TreeEntry::new(FileMode::Regular, b"2.txt".to_vec(), b2),
        ]);
        let a_oid = write_tree(vec![TreeEntry::new(
            FileMode::Regular,
            b"one".to_vec(),
            empty_blob,
        )]);
        let aa_oid = write_tree(vec![TreeEntry::new(
            FileMode::Regular,
            b"two".to_vec(),
            empty_blob,
        )]);
        let bracket_oid = write_tree(vec![TreeEntry::new(
            FileMode::Regular,
            b"three".to_vec(),
            empty_blob,
        )]);
        let root_oid = write_tree(vec![
            TreeEntry::new(FileMode::Regular, b"1.txt".to_vec(), b1),
            TreeEntry::new(FileMode::Tree, b"a".to_vec(), a_oid),
            TreeEntry::new(FileMode::Tree, b"a[a]".to_vec(), bracket_oid),
            TreeEntry::new(FileMode::Tree, b"aa".to_vec(), aa_oid),
            TreeEntry::new(FileMode::Tree, b"path3".to_vec(), path3_oid),
        ]);
        let root_hex = root_oid.to_hex();
        drop(repo);

        // 1. Trailing slashes on non-directory/missing files produce empty output (t3101.9).
        let mut out = Vec::new();
        ls_tree_with_io(
            &opts,
            &s(&[&root_hex, "1.txt/", "abc.txt", "path3//23.txt", "path3/2.txt///"]),
            &mut out,
        )
        .unwrap();
        assert!(out.is_empty(), "expected empty output, got {:?}", String::from_utf8_lossy(&out));

        // 2. Literal matching for wildcard metacharacters `a[a]` (t3102.2).
        let mut out = Vec::new();
        ls_tree_with_io(&opts, &s(&["-r", &root_hex, "a[a]"]), &mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            format!("100644 blob {}\ta[a]/three\n", empty_blob)
        );

        // 3. Relative path outside subdir prefix `../a[a]` from `aa/` (t3102.3) — tested without
        //    mutating process-global cwd so parallel tests remain isolated.
        let pat = LsTreePattern::from_raw("../a[a]", "aa/").unwrap();
        assert_eq!(pat.norm, "a[a]");
        assert!(!pat.trailing_slash);
        let repo = Repo::open(&opts).unwrap();
        let filters = vec![pat];
        let fmt = LsTreeFormat::Default;
        let mut ctx = LsTreeCtx {
            repo: &repo,
            show_tree_only: false,
            recurse: true,
            show_trees_in_recurse: false,
            nul_term: false,
            abbrev: None,
            format: &fmt,
            display_prefix: "aa/",
            filters: &filters,
        };
        let mut out = Vec::new();
        walk_ls_tree(&mut ctx, &root_oid, "", &mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            format!("100644 blob {}\t../a[a]/three\n", empty_blob)
        );
        drop(repo);

        // 4. Unsupported pathspec magic like `:(exclude)a` fails with exit 128 (t3102.4).
        let mut sink = Vec::new();
        let err = ls_tree_with_io(
            &opts,
            &s(&["--name-only", "-r", &root_hex, ":(exclude)a", "a*"]),
            &mut sink,
        )
        .unwrap_err();
        assert_eq!(err.code, 128);

        // 5. Incompatible format flags exit 129, including `--name-only --name-status` (t3103).
        for bad in [
            &["--long", "--name-only", &root_hex][..],
            &["--name-only", "--name-status", &root_hex][..],
            &["--name-status", "--object-only", &root_hex][..],
            &["--object-only", "--long", &root_hex][..],
            &["--name-only", "--format=fmt", &root_hex][..],
            &["--name-status", "--format=fmt", &root_hex][..],
        ] {
            let mut sink = Vec::new();
            let err = ls_tree_with_io(&opts, &s(bad), &mut sink).unwrap_err();
            assert_eq!(err.code, 129, "expected usage 129 for {:?}", bad);
        }

        // Repeated identical `--name-only --name-only` remains allowed.
        let mut out = Vec::new();
        ls_tree_with_io(
            &opts,
            &s(&["--name-only", "--name-only", &root_hex, "1.txt"]),
            &mut out,
        )
        .unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "1.txt\n");
    }

    #[test]
    fn fast_export_and_fast_import_roundtrip_all_nodata_and_tags() {
        let src = TempRepo::new("fe_src");
        let src_opts = src.opts();
        let src_repo = Repo::open(&src_opts).unwrap();
        let odb = src_repo.odb();

        let b1 = odb.write(ObjectKind::Blob, b"hello world\n").unwrap();
        let b2 = odb.write(ObjectKind::Blob, b"updated line\n").unwrap();
        let b3 = odb.write(ObjectKind::Blob, b"side branch\n").unwrap();

        let mk_tree = |entries: &[(&[u8], FileMode, ObjectId)]| -> ObjectId {
            let mut t = Tree::new();
            for &(name, mode, oid) in entries {
                t.insert(TreeEntry::new(mode, name.to_vec(), oid));
            }
            odb.write(ObjectKind::Tree, &t.serialize()).unwrap()
        };
        let mk_sig = |ts: i64| {
            Signature::new(
                "Test Author",
                "author@example.com",
                Timestamp::new(ts, 0),
            )
        };
        let mk_commit = |tree: ObjectId, parents: Vec<ObjectId>, ts: i64, msg: &str| -> ObjectId {
            let sig = mk_sig(ts);
            let c = Commit::new(
                tree,
                parents,
                sig.clone(),
                sig,
                Vec::new(),
                format!("{}\n", msg),
            );
            odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        };

        let t1 = mk_tree(&[(b"a.txt", FileMode::Regular, b1)]);
        let c1 = mk_commit(t1, vec![], 1_112_911_993, "first");
        let t2 = mk_tree(&[(b"a.txt", FileMode::Regular, b2)]);
        let c2 = mk_commit(t2, vec![c1], 1_112_912_053, "second");
        let t3 = mk_tree(&[
            (b"a.txt", FileMode::Regular, b1),
            (b"b.txt", FileMode::Regular, b3),
        ]);
        let c3 = mk_commit(t3, vec![c1], 1_112_912_113, "side");
        let t4 = mk_tree(&[(b"b.txt", FileMode::Regular, b3)]);
        let c4 = mk_commit(t4, vec![c2, c3], 1_112_912_173, "merge drop a");

        src_repo
            .refs()
            .update(&RefName::new("refs/heads/main").unwrap(), &c4, None, None)
            .unwrap();
        src_repo
            .refs()
            .update(&RefName::new("refs/heads/side").unwrap(), &c3, None, None)
            .unwrap();
        src_repo
            .refs()
            .update(&RefName::new("refs/tags/light").unwrap(), &c1, None, None)
            .unwrap();

        let tag_obj = Tag::new(
            c4,
            ObjectKind::Commit,
            "v1.0",
            Some(mk_sig(1_112_912_200)),
            "Release 1.0\n",
        );
        let tag_oid = odb.write(ObjectKind::Tag, &tag_obj.serialize()).unwrap();
        src_repo
            .refs()
            .update(&RefName::new("refs/tags/v1.0").unwrap(), &tag_oid, None, None)
            .unwrap();
        drop(src_repo);

        // 1. Full export (`--all`) -> import into a brand-new repo preserves exact OIDs.
        let mut full_stream = Vec::new();
        fast_export_with_io(&src_opts, &s(&["--all"]), &mut full_stream).unwrap();
        let stream_text = String::from_utf8(full_stream.clone()).unwrap();
        assert!(stream_text.contains("blob\n"), "missing blob commands");
        assert!(stream_text.contains("commit refs/heads/main\n"));
        assert!(stream_text.contains("tag v1.0\n"));
        assert!(stream_text.contains("D a.txt\n"), "missing delete op in merge");

        let dst = TempRepo::new("fe_dst");
        let dst_opts = dst.opts();
        let mut fi_out = Vec::new();
        fast_import_with_io(
            &dst_opts,
            &s(&["--quiet"]),
            io::Cursor::new(&full_stream),
            &mut fi_out,
        )
        .unwrap();
        let dst_repo = Repo::open(&dst_opts).unwrap();
        assert_eq!(
            dst_repo.refs().resolve("refs/heads/main").unwrap(),
            Some(c4)
        );
        assert_eq!(
            dst_repo.refs().resolve("refs/heads/side").unwrap(),
            Some(c3)
        );
        assert_eq!(
            dst_repo.refs().resolve("refs/tags/light").unwrap(),
            Some(c1)
        );
        assert_eq!(
            dst_repo.refs().resolve("refs/tags/v1.0").unwrap(),
            Some(tag_oid)
        );
        drop(dst_repo);

        // 2. `--no-data --all` + timestamp swap + `fast-import --force --quiet` (`t6416` #7 flow).
        let mut nodata_stream = Vec::new();
        fast_export_with_io(&src_opts, &s(&["--no-data", "--all"]), &mut nodata_stream).unwrap();
        let nodata_text = String::from_utf8(nodata_stream).unwrap();
        assert!(!nodata_text.contains("\nblob\n"), "--no-data must omit blobs");
        assert!(nodata_text.contains(&format!("M 100644 {} a.txt\n", b1.to_hex())));

        let rewritten = nodata_text
            .replace("1112912053", "1112912999")
            .replace("1112912113", "1112912000");
        let mut fi_out2 = Vec::new();
        fast_import_with_io(
            &src_opts,
            &s(&["--force", "--quiet"]),
            io::Cursor::new(rewritten.as_bytes()),
            &mut fi_out2,
        )
        .unwrap();
        let src_repo = Repo::open(&src_opts).unwrap();
        let new_side = src_repo.refs().resolve("refs/heads/side").unwrap().unwrap();
        assert_ne!(new_side, c3);
        let side_raw = src_repo.odb().read(&new_side).unwrap().unwrap();
        let side_commit = Commit::parse(side_raw.data()).unwrap();
        assert_eq!(side_commit.committer().when().seconds(), 1_112_912_000);
    }

    #[test]
    fn fast_export_pathspec_simplifies_history_and_resolves_symbolic_head() {
        let tr = TempRepo::new("fe_pathspec");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();
        let odb = repo.odb();

        let b_readme = odb.write(ObjectKind::Blob, b"readme\n").unwrap();
        let b_readme2 = odb.write(ObjectKind::Blob, b"readme2\n").unwrap();
        let b_sub1 = odb.write(ObjectKind::Blob, b"sub1\n").unwrap();
        let b_sub2 = odb.write(ObjectKind::Blob, b"sub2\n").unwrap();

        let mk_tree = |entries: &[(&[u8], FileMode, ObjectId)]| -> ObjectId {
            let mut t = Tree::new();
            for &(name, mode, id) in entries {
                t.insert(TreeEntry::new(mode, name.to_vec(), id));
            }
            odb.write(ObjectKind::Tree, &t.serialize()).unwrap()
        };
        let mk_commit = |tree: ObjectId, parents: Vec<ObjectId>, ts: i64, msg: &str| -> ObjectId {
            let sig = Signature::new("Test", "test@example.com", Timestamp::new(ts, 0));
            let c = Commit::new(tree, parents, sig.clone(), sig, Vec::new(), format!("{}\n", msg));
            odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        };

        // Unrelated root commit touching only README, merged with unrelated branch into sub/
        let t_readme = mk_tree(&[(b"README", FileMode::Regular, b_readme)]);
        let c_readme = mk_commit(t_readme, vec![], 1_700_000_001, "README");

        let t_side = mk_tree(&[(b"topic.t", FileMode::Regular, b_sub1)]);
        let c_side = mk_commit(t_side, vec![], 1_700_000_002, "side_root");

        let sub_tree1 = mk_tree(&[(b"topic.t", FileMode::Regular, b_sub1)]);
        let t_merge = mk_tree(&[
            (b"README", FileMode::Regular, b_readme),
            (b"sub", FileMode::Tree, sub_tree1),
        ]);
        let c_merge = mk_commit(t_merge, vec![c_readme, c_side], 1_700_000_003, "Add subtree");

        let sub_tree2 = mk_tree(&[
            (b"topic.t", FileMode::Regular, b_sub1),
            (b"topic2.t", FileMode::Regular, b_sub2),
        ]);
        let t_sub2 = mk_tree(&[
            (b"README", FileMode::Regular, b_readme),
            (b"sub", FileMode::Tree, sub_tree2),
        ]);
        let c_sub2 = mk_commit(t_sub2, vec![c_merge], 1_700_000_004, "Touch sub");

        let t_tail = mk_tree(&[
            (b"README", FileMode::Regular, b_readme2),
            (b"sub", FileMode::Tree, sub_tree2),
        ]);
        let c_tail = mk_commit(t_tail, vec![c_sub2], 1_700_000_005, "Touch README only");

        repo.refs()
            .update(&RefName::new("refs/heads/main").unwrap(), &c_tail, None, None)
            .unwrap();
        drop(repo);

        let mut stream = Vec::new();
        fast_export_with_io(&opts, &s(&["--no-data", "HEAD", "--", "sub/"]), &mut stream).unwrap();
        let text = String::from_utf8(stream).unwrap();

        // Symbolic HEAD resolves to refs/heads/main, never literal "commit HEAD".
        assert!(text.contains("reset refs/heads/main\n"), "got:\n{}", text);
        assert!(text.contains("commit refs/heads/main\n"), "got:\n{}", text);
        assert!(!text.contains("commit HEAD\n"), "got:\n{}", text);

        // Only the 2 commits touching sub/ are emitted; Add subtree is simplified to a root commit.
        assert_eq!(text.matches("commit refs/heads/main\n").count(), 2, "got:\n{}", text);
        assert!(text.contains("Add subtree\n"), "got:\n{}", text);
        assert!(text.contains("Touch sub\n"), "got:\n{}", text);
        assert!(!text.contains("README\n"), "got:\n{}", text);
        assert!(!text.contains("side_root\n"), "got:\n{}", text);
        assert!(!text.contains("Touch README only\n"), "got:\n{}", text);
        assert!(!text.contains("merge :"), "simplified merge must become root:\n{}", text);
    }
}


