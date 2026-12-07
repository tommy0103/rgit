//! `git cat-file` and `git replace` object inspection and replacement plumbing.
//!
//! Hidden invariants:
//! - Single-object 40-hex lookups (`cat-file -p <sha>`, `-t`, `-s`, `-e`) take a direct O(1)
//!   fast path against `.idx`/`.pack` and loose storage without loading `.git/index` or
//!   scanning packfiles linearly.
//! - Loose-object header errors are inspected lazily only on the error path so valid reads
//!   incur zero extra I/O while matching upstream Git's 32-byte `MAX_HEADER_LEN` and
//!   unknown-type diagnostics byte-for-byte.
//! - Replacement refs (`refs/replace/<oid>`) are resolved unless disabled by
//!   `--no-replace-objects`, `GIT_NO_REPLACE_OBJECTS`, or `--batch-all-objects`. In batch
//!   modes, `%(objectname)` always reports the requested OID while type, size, disk size,
//!   deltabase, and payload come from the replacement object.

use crate::cli_util::{
    peel_to_tree, quote_path_for_config, resolve_rev_with_index, CliError,
};
use crate::cmd::pack_idx::TolerantPackStore;
use crate::global::{env_bool, GlobalOpts};
use crate::repo::Repo;
use rgit_hash_zlib::{inflate_zlib, InflateStream};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{RefName, RefStore, RepoPaths};
use rgit_revwalk_diff::peel;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufWriter, Read, Write};
use std::path::PathBuf;

const DEFAULT_BATCH_FORMAT: &str = "%(objectname) %(objecttype) %(objectsize)";
/// Upstream Git `MAX_HEADER_LEN` (32 bytes including NUL) for loose object headers when
/// `--allow-unknown-type` is not specified.
const UPSTREAM_MAX_HEADER_LEN: usize = 32;
/// Upper bound on loose header length even under `--allow-unknown-type`.
const UNKNOWN_HEADER_CAP: usize = 64 * 1024;
/// Maximum replacement-ref indirection depth before reporting a loop (matches Git `MAXDEPTH`).
const MAX_REPLACE_DEPTH: usize = 5;
/// Maximum symlink dereferences before reporting a loop (matches Git `GET_TREE_ENTRY_FOLLOW_SYMLINKS`).
const MAX_SYMLINK_DEPTH: usize = 40;
/// Streaming buffer threshold for `--buffer` when not holding until explicit flush.
const BATCH_BUFFER_FLUSH_THRESHOLD: usize = 64 * 1024;

/// Dispatches `cat-file` and `replace` subcommands.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "cat-file" => cmd_cat_file(opts, args),
        "replace" => cmd_replace(opts, args),
        _ => Err(CliError::usage(format!(
            "git: '{}' is not a git command. See 'git --help'.",
            command
        ))),
    }
}

// ============================================================================
// Shared OID / mode / replace helpers
// ============================================================================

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

/// Fast-path OID resolution: parses exact 40-hex strings directly when the object (or a
/// replace ref for it, or Git's virtual empty tree) exists, falling back to full revision
/// parsing with index support.
pub(crate) fn resolve_object_fast(repo: &Repo, spec: &str) -> Result<ObjectId, CliError> {
    if spec.len() == 40 {
        if let Ok(oid) = ObjectId::from_hex(spec) {
            if oid == crate::cli_util::empty_tree_oid() || repo.odb().exists(&oid)? {
                return Ok(oid);
            }
        }
    }
    let idx = repo.index().ok();
    let idx_ref = idx
        .as_ref()
        .map(|i| i as &dyn rgit_revwalk_diff::IndexView);
    resolve_rev_with_index(repo, idx_ref, spec)
}

enum ResolvedSpec {
    /// Exact 40-hex OID (may or may not exist in ODB yet).
    FullOid(ObjectId),
    /// Resolved non-40-hex revision / short OID / `<rev>:<path>`.
    Resolved(ObjectId),
    /// Failed to resolve a non-40-hex revision.
    NotFound,
}

fn resolve_spec_for_cat_file(repo: &Repo, spec: &str) -> ResolvedSpec {
    if spec.len() == 40 {
        if let Ok(oid) = ObjectId::from_hex(spec) {
            return ResolvedSpec::FullOid(oid);
        }
    }
    let idx = repo.index().ok();
    let idx_ref = idx
        .as_ref()
        .map(|i| i as &dyn rgit_revwalk_diff::IndexView);
    match resolve_rev_with_index(repo, idx_ref, spec) {
        Ok(oid) => ResolvedSpec::Resolved(oid),
        Err(_) => ResolvedSpec::NotFound,
    }
}

/// Follows `refs/replace/<oid>` chains for a single OID unless replacement is disabled.
fn resolve_replace_oid(
    repo: &Repo,
    opts: &GlobalOpts,
    oid: &ObjectId,
) -> Result<ObjectId, CliError> {
    if opts.effective_no_replace_objects() {
        return Ok(*oid);
    }
    let mut cur = *oid;
    for _ in 0..MAX_REPLACE_DEPTH {
        let ref_name = format!("refs/replace/{}", cur.to_hex());
        match repo.refs().resolve(&ref_name)? {
            Some(next) if next != cur => cur = next,
            _ => return Ok(cur),
        }
    }
    Err(CliError::fatal(format!(
        "replace depth too high for object {}",
        oid
    )))
}

/// Preloads `refs/replace/*` once for batch operations so large batch streams avoid
/// per-object filesystem lookups.
fn load_replace_map(
    repo: &Repo,
    opts: &GlobalOpts,
    disable_replace: bool,
) -> Result<HashMap<ObjectId, ObjectId>, CliError> {
    let mut map = HashMap::new();
    if disable_replace || opts.effective_no_replace_objects() {
        return Ok(map);
    }
    for entry in repo.refs().list("refs/replace/")? {
        let name_str = entry.name().as_str();
        if let Some(hex) = name_str.strip_prefix("refs/replace/") {
            if hex.len() == 40 {
                if let Ok(orig) = ObjectId::from_hex(hex) {
                    if let Some(target) = repo.refs().resolve(name_str)? {
                        map.insert(orig, target);
                    }
                }
            }
        }
    }
    Ok(map)
}

fn lookup_replace_in_map(
    replace_map: &HashMap<ObjectId, ObjectId>,
    oid: &ObjectId,
) -> Result<ObjectId, CliError> {
    if replace_map.is_empty() {
        return Ok(*oid);
    }
    let mut cur = *oid;
    for _ in 0..MAX_REPLACE_DEPTH {
        match replace_map.get(&cur) {
            Some(&next) if next != cur => cur = next,
            _ => return Ok(cur),
        }
    }
    Err(CliError::fatal(format!(
        "replace depth too high for object {}",
        oid
    )))
}

// ============================================================================
// Loose object error inspection (32-byte header cap & unknown types)
// ============================================================================

enum ObjectReadError {
    HeaderTooLong(ObjectId),
    InvalidType,
    Other(CliError),
}

enum LooseInspect {
    HeaderTooLong,
    InvalidType,
    OkHeader(String, u64),
    OkObject(String, Vec<u8>),
    NotLoose,
    Corrupt(String),
}

fn find_loose_path(odb: &Odb, id: &ObjectId) -> Option<PathBuf> {
    let p = odb.loose().path_for(id);
    if p.is_file() {
        return Some(p);
    }
    for alt in odb.alternates() {
        if let Some(found) = find_loose_path(alt, id) {
            return Some(found);
        }
    }
    None
}

fn inspect_loose_object(
    odb: &Odb,
    id: &ObjectId,
    allow_unknown: bool,
    need_payload: bool,
) -> Result<LooseInspect, CliError> {
    let Some(path) = find_loose_path(odb, id) else {
        return Ok(LooseInspect::NotLoose);
    };

    if allow_unknown && need_payload {
        let compressed = fs::read(&path)?;
        let inflated = match inflate_zlib(&compressed, None) {
            Ok(data) => data,
            Err(e) => return Ok(LooseInspect::Corrupt(format!("failed to inflate object {}: {}", id, e))),
        };
        let Some(nul) = inflated.iter().position(|&b| b == 0) else {
            return Ok(LooseInspect::Corrupt(format!("corrupt loose object {}: missing NUL header", id)));
        };
        let Ok(hdr) = std::str::from_utf8(&inflated[..nul]) else {
            return Ok(LooseInspect::Corrupt(format!("corrupt loose object {}: invalid UTF-8 header", id)));
        };
        let Some((kind_str, size_str)) = hdr.split_once(' ') else {
            return Ok(LooseInspect::Corrupt(format!("corrupt loose object {}: malformed header", id)));
        };
        let Ok(declared_size) = size_str.parse::<usize>() else {
            return Ok(LooseInspect::Corrupt(format!("corrupt loose object {}: invalid size", id)));
        };
        let payload = inflated[nul + 1..].to_vec();
        if payload.len() != declared_size {
            return Ok(LooseInspect::Corrupt(format!("corrupt loose object {}: size mismatch", id)));
        }
        return Ok(LooseInspect::OkObject(kind_str.to_string(), payload));
    }

    // Stream-inflate only the header prefix so oversized/corrupt headers do not buffer whole files.
    let mut file = File::open(&path)?;
    let mut read_buf = [0u8; 512];
    let mut header_buf = Vec::with_capacity(64);
    let mut scratch = Vec::with_capacity(256);
    let mut inflate = InflateStream::new();
    let max_len = if allow_unknown {
        UNKNOWN_HEADER_CAP
    } else {
        UPSTREAM_MAX_HEADER_LEN
    };

    loop {
        let n = file.read(&mut read_buf)?;
        if n == 0 {
            return Ok(LooseInspect::Corrupt(format!(
                "truncated loose object header for {}",
                id
            )));
        }
        for sub in read_buf[..n].chunks(32) {
            scratch.clear();
            let consumed = match inflate.update_into(sub, &mut scratch) {
                Ok(c) => c,
                Err(e) => {
                    return Ok(LooseInspect::Corrupt(format!(
                        "corrupt zlib stream in loose object {}: {}",
                        id, e
                    )));
                }
            };
            if let Some(nul_pos) = scratch.iter().position(|&b| b == 0) {
                if !allow_unknown && header_buf.len() + nul_pos + 1 > UPSTREAM_MAX_HEADER_LEN {
                    return Ok(LooseInspect::HeaderTooLong);
                }
                header_buf.extend_from_slice(&scratch[..nul_pos]);
                let Ok(hdr_str) = std::str::from_utf8(&header_buf) else {
                    return Ok(LooseInspect::Corrupt(format!(
                        "corrupt loose object {}: invalid UTF-8 header",
                        id
                    )));
                };
                let Some((kind_str, size_str)) = hdr_str.split_once(' ') else {
                    return Ok(LooseInspect::Corrupt(format!(
                        "corrupt loose object {}: malformed header",
                        id
                    )));
                };
                let Ok(size) = size_str.parse::<u64>() else {
                    return Ok(LooseInspect::Corrupt(format!(
                        "corrupt loose object {}: invalid size",
                        id
                    )));
                };
                if !allow_unknown && ObjectKind::from_name(kind_str).is_err() {
                    return Ok(LooseInspect::InvalidType);
                }
                return Ok(LooseInspect::OkHeader(kind_str.to_string(), size));
            }
            header_buf.extend_from_slice(&scratch);
            if header_buf.len() >= max_len {
                if !allow_unknown {
                    return Ok(LooseInspect::HeaderTooLong);
                }
                return Ok(LooseInspect::Corrupt(format!(
                    "loose object header exceeds {} bytes in {}",
                    max_len, id
                )));
            }
            if inflate.is_finished() || consumed < sub.len() {
                return Ok(LooseInspect::Corrupt(format!(
                    "loose object {} ended before header NUL terminator",
                    id
                )));
            }
        }
    }
}

fn read_header_for_cat_file(
    odb: &Odb,
    id: &ObjectId,
    allow_unknown: bool,
) -> Result<Option<(String, u64)>, ObjectReadError> {
    match odb.read_header(id) {
        Ok(Some((kind, size))) => Ok(Some((kind.as_str().to_string(), size))),
        Ok(None) => Ok(None),
        Err(orig_err) => match inspect_loose_object(odb, id, allow_unknown, false) {
            Ok(LooseInspect::OkHeader(k, sz)) => Ok(Some((k, sz))),
            Ok(LooseInspect::HeaderTooLong) => Err(ObjectReadError::HeaderTooLong(*id)),
            Ok(LooseInspect::InvalidType) => Err(ObjectReadError::InvalidType),
            Ok(LooseInspect::Corrupt(msg)) => Err(ObjectReadError::Other(CliError::fatal(msg))),
            Ok(LooseInspect::NotLoose) | Ok(LooseInspect::OkObject(_, _)) => {
                Err(ObjectReadError::Other(CliError::from(orig_err)))
            }
            Err(e) => Err(ObjectReadError::Other(e)),
        },
    }
}

fn read_object_for_cat_file(
    odb: &Odb,
    id: &ObjectId,
    allow_unknown: bool,
) -> Result<Option<(String, Vec<u8>)>, ObjectReadError> {
    match odb.read(id) {
        Ok(Some(obj)) => Ok(Some((obj.kind().as_str().to_string(), obj.into_data()))),
        Ok(None) => Ok(None),
        Err(orig_err) => match inspect_loose_object(odb, id, allow_unknown, true) {
            Ok(LooseInspect::OkObject(k, data)) => Ok(Some((k, data))),
            Ok(LooseInspect::HeaderTooLong) => Err(ObjectReadError::HeaderTooLong(*id)),
            Ok(LooseInspect::InvalidType) => Err(ObjectReadError::InvalidType),
            Ok(LooseInspect::Corrupt(msg)) => Err(ObjectReadError::Other(CliError::fatal(msg))),
            Ok(LooseInspect::NotLoose) | Ok(LooseInspect::OkHeader(_, _)) => {
                Err(ObjectReadError::Other(CliError::from(orig_err)))
            }
            Err(e) => Err(ObjectReadError::Other(e)),
        },
    }
}

fn map_object_read_error(
    err: ObjectReadError,
    pretty_spec: Option<&str>,
) -> CliError {
    match err {
        ObjectReadError::HeaderTooLong(oid) => {
            eprintln!("error: header for {} too long, exceeds 32 bytes", oid);
            if let Some(spec) = pretty_spec {
                CliError::fatal(format!("Not a valid object name {}", spec))
            } else {
                CliError::fatal("git cat-file: could not get object info")
            }
        }
        ObjectReadError::InvalidType => CliError::fatal("invalid object type"),
        ObjectReadError::Other(e) => e,
    }
}

// ============================================================================
// `git cat-file`
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
enum CatFileMode {
    Type,
    Size,
    Exists,
    Pretty,
    Textconv,
    Filters,
    RawType(String),
    Batch(String),
    BatchCheck(String),
    BatchCommand(String),
}

impl CatFileMode {
    fn flag_name(&self) -> &'static str {
        match self {
            CatFileMode::Type => "-t",
            CatFileMode::Size => "-s",
            CatFileMode::Exists => "-e",
            CatFileMode::Pretty => "-p",
            CatFileMode::Textconv => "--textconv",
            CatFileMode::Filters => "--filters",
            CatFileMode::RawType(_) => "<type>",
            CatFileMode::Batch(_) => "--batch",
            CatFileMode::BatchCheck(_) => "--batch-check",
            CatFileMode::BatchCommand(_) => "--batch-command",
        }
    }
}

fn cmd_cat_file(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let code = cat_file_with_io(opts, args, stdin.lock(), &mut out)?;
    out.flush()?;
    Ok(code)
}

pub(crate) fn cat_file_with_io<R: BufRead, W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    mut stdin: R,
    out: &mut W,
) -> Result<i32, CliError> {
    let mut mode: Option<CatFileMode> = None;
    let mut batch_all_objects = false;
    let mut buffer_output = false;
    let mut saw_buffer_flag = false;
    let mut unordered = false;
    let mut follow_symlinks = false;
    let mut allow_unknown_type = false;
    let mut nul_input = false;
    let mut nul_both = false;
    let mut path_opt: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();

    let set_mode = |slot: &mut Option<CatFileMode>, m: CatFileMode| -> Result<(), CliError> {
        if let Some(prev) = slot.as_ref() {
            return Err(CliError::usage(format!(
                "error: option `{}' is incompatible with `{}'",
                m.flag_name(),
                prev.flag_name()
            )));
        }
        *slot = Some(m);
        Ok(())
    };

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-t" => {
                set_mode(&mut mode, CatFileMode::Type)?;
                i += 1;
            }
            "-s" => {
                set_mode(&mut mode, CatFileMode::Size)?;
                i += 1;
            }
            "-e" => {
                set_mode(&mut mode, CatFileMode::Exists)?;
                i += 1;
            }
            "-p" => {
                set_mode(&mut mode, CatFileMode::Pretty)?;
                i += 1;
            }
            "--batch" => {
                set_mode(&mut mode, CatFileMode::Batch(DEFAULT_BATCH_FORMAT.to_string()))?;
                i += 1;
            }
            "--batch-check" => {
                set_mode(
                    &mut mode,
                    CatFileMode::BatchCheck(DEFAULT_BATCH_FORMAT.to_string()),
                )?;
                i += 1;
            }
            "--batch-command" => {
                set_mode(
                    &mut mode,
                    CatFileMode::BatchCommand(DEFAULT_BATCH_FORMAT.to_string()),
                )?;
                i += 1;
            }
            "--batch-all-objects" => {
                batch_all_objects = true;
                i += 1;
            }
            "--buffer" => {
                buffer_output = true;
                saw_buffer_flag = true;
                i += 1;
            }
            "--no-buffer" => {
                buffer_output = false;
                saw_buffer_flag = true;
                i += 1;
            }
            "--unordered" => {
                unordered = true;
                i += 1;
            }
            "--follow-symlinks" => {
                follow_symlinks = true;
                i += 1;
            }
            "--allow-unknown-type" => {
                allow_unknown_type = true;
                i += 1;
            }
            "-z" => {
                nul_input = true;
                i += 1;
            }
            "-Z" => {
                nul_input = true;
                nul_both = true;
                i += 1;
            }
            "--textconv" => {
                set_mode(&mut mode, CatFileMode::Textconv)?;
                i += 1;
            }
            "--filters" => {
                set_mode(&mut mode, CatFileMode::Filters)?;
                i += 1;
            }
            "--path" => {
                path_opt = Some(
                    args.get(i + 1)
                        .ok_or_else(|| CliError::usage("option `--path' requires a value"))?
                        .clone(),
                );
                i += 2;
            }
            "-h" | "--help" => {
                writeln!(
                    out,
                    "usage: git cat-file (-t | -s | -e | -p | <type>) <object>\n\
                     \t\tor: git cat-file (--batch[=<format>] | --batch-check[=<format>] | --batch-command)"
                )?;
                return Ok(0);
            }
            "--" => {
                positional.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with("--batch=") => {
                let fmt = other["--batch=".len()..].to_string();
                set_mode(&mut mode, CatFileMode::Batch(fmt))?;
                i += 1;
            }
            other if other.starts_with("--batch-check=") => {
                let fmt = other["--batch-check=".len()..].to_string();
                set_mode(&mut mode, CatFileMode::BatchCheck(fmt))?;
                i += 1;
            }
            other if other.starts_with("--batch-command=") => {
                let fmt = other["--batch-command=".len()..].to_string();
                set_mode(&mut mode, CatFileMode::BatchCommand(fmt))?;
                i += 1;
            }
            other if other.starts_with("--path=") => {
                path_opt = Some(other["--path=".len()..].to_string());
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

    let is_batch = matches!(
        mode,
        Some(CatFileMode::Batch(_) | CatFileMode::BatchCheck(_) | CatFileMode::BatchCommand(_))
    );

    if batch_all_objects && !is_batch {
        if let Some(ref m) = mode {
            return Err(CliError::usage(format!(
                "error: option `--batch-all-objects' is incompatible with `{}'",
                m.flag_name()
            )));
        }
        return Err(CliError::usage(
            "error: option `--batch-all-objects' requires batch mode",
        ));
    }

    if let Some(ref _p) = path_opt {
        match mode {
            Some(CatFileMode::Textconv | CatFileMode::Filters) => {}
            Some(ref m) => {
                return Err(CliError::usage(format!(
                    "error: option `--path' is incompatible with `{}'",
                    m.flag_name()
                )));
            }
            None => {
                return Err(CliError::usage(
                    "error: option `--path' requires `--textconv' or `--filters'",
                ));
            }
        }
    }

    if !is_batch {
        if saw_buffer_flag {
            return Err(CliError::usage(
                "error: option `--buffer' requires batch mode",
            ));
        }
        if nul_input {
            return Err(CliError::usage("error: option `-z' requires batch mode"));
        }
        if unordered {
            return Err(CliError::usage(
                "error: option `--unordered' requires `--batch-all-objects'",
            ));
        }
        if follow_symlinks {
            return Err(CliError::usage(
                "error: option `--follow-symlinks' requires `--batch' or `--batch-check'",
            ));
        }
    }

    // Validate positional argument counts BEFORE opening repo (matches Git's parse_options).
    match mode {
        Some(
            CatFileMode::Type
            | CatFileMode::Size
            | CatFileMode::Exists
            | CatFileMode::Pretty
            | CatFileMode::Textconv
            | CatFileMode::Filters,
        ) => {
            if positional.is_empty() {
                return Err(CliError::new(129, "fatal: <object> required"));
            }
            if positional.len() > 1 {
                return Err(CliError::new(129, "fatal: too many arguments"));
            }
        }
        Some(CatFileMode::Batch(_) | CatFileMode::BatchCheck(_) | CatFileMode::BatchCommand(_)) => {
            if !positional.is_empty() {
                return Err(CliError::usage(format!(
                    "error: option `{}' takes no positional arguments",
                    mode.as_ref().unwrap().flag_name()
                )));
            }
        }
        None => {
            if positional.len() < 2 {
                return Err(CliError::new(129, "fatal: <type> and <object> required"));
            }
            if positional.len() > 2 {
                return Err(CliError::new(129, "fatal: too many arguments"));
            }
        }
        Some(CatFileMode::RawType(_)) => {}
    }

    if allow_unknown_type && !matches!(mode, Some(CatFileMode::Type | CatFileMode::Size)) {
        return Err(CliError::fatal(
            "cat-file --allow-unknown-type is only supported with -t or -s",
        ));
    }

    let repo = match Repo::open(opts) {
        Ok(r) => r,
        Err(open_err) => {
            let mut no_chdir = opts.clone();
            no_chdir.chdirs.clear();
            if let Ok((paths, _cwd, object_dir)) = Repo::open_paths_for_inspection(&no_chdir) {
                return cat_file_with_tolerant_store(
                    &paths,
                    &object_dir,
                    mode,
                    batch_all_objects,
                    unordered,
                    buffer_output,
                    nul_input,
                    nul_both,
                    positional,
                    &mut stdin,
                    out,
                );
            }
            return Err(open_err);
        }
    };

    // Determine effective mode when positional args supply `<type> <object>`.
    let effective_mode = match mode {
        Some(m) => m,
        None => {
            let type_arg = positional.remove(0);
            CatFileMode::RawType(type_arg)
        }
    };

    match effective_mode {
        CatFileMode::Type => {
            let spec = &positional[0];
            let oid = match resolve_spec_for_cat_file(&repo, spec) {
                ResolvedSpec::FullOid(id) | ResolvedSpec::Resolved(id) => id,
                ResolvedSpec::NotFound => {
                    return Err(CliError::fatal(format!("Not a valid object name {}", spec)));
                }
            };
            let lookup_oid = resolve_replace_oid(&repo, opts, &oid)?;
            let (kind_str, _) = read_header_for_cat_file(repo.odb(), &lookup_oid, allow_unknown_type)
                .map_err(|e| map_object_read_error(e, None))?
                .ok_or_else(|| CliError::fatal("git cat-file: could not get object info"))?;
            writeln!(out, "{}", kind_str)?;
            Ok(0)
        }
        CatFileMode::Size => {
            let spec = &positional[0];
            let oid = match resolve_spec_for_cat_file(&repo, spec) {
                ResolvedSpec::FullOid(id) | ResolvedSpec::Resolved(id) => id,
                ResolvedSpec::NotFound => {
                    return Err(CliError::fatal(format!("Not a valid object name {}", spec)));
                }
            };
            let lookup_oid = resolve_replace_oid(&repo, opts, &oid)?;
            let (_, size) = read_header_for_cat_file(repo.odb(), &lookup_oid, allow_unknown_type)
                .map_err(|e| map_object_read_error(e, None))?
                .ok_or_else(|| CliError::fatal("git cat-file: could not get object info"))?;
            writeln!(out, "{}", size)?;
            Ok(0)
        }
        CatFileMode::Exists => {
            let spec = &positional[0];
            let oid = match resolve_spec_for_cat_file(&repo, spec) {
                ResolvedSpec::FullOid(id) | ResolvedSpec::Resolved(id) => id,
                ResolvedSpec::NotFound => return Ok(1),
            };
            let lookup_oid = resolve_replace_oid(&repo, opts, &oid)?;
            // `-e` succeeds if the object exists in ODB (even with an unknown loose type).
            match read_header_for_cat_file(repo.odb(), &lookup_oid, true) {
                Ok(Some(_)) => Ok(0),
                _ => Ok(1),
            }
        }
        CatFileMode::Pretty => {
            let spec = &positional[0];
            let oid = match resolve_spec_for_cat_file(&repo, spec) {
                ResolvedSpec::FullOid(id) | ResolvedSpec::Resolved(id) => id,
                ResolvedSpec::NotFound => {
                    return Err(CliError::fatal(format!("Not a valid object name {}", spec)));
                }
            };
            let lookup_oid = resolve_replace_oid(&repo, opts, &oid)?;
            let (kind_str, payload) = read_object_for_cat_file(repo.odb(), &lookup_oid, false)
                .map_err(|e| map_object_read_error(e, Some(spec)))?
                .ok_or_else(|| CliError::fatal(format!("Not a valid object name {}", spec)))?;
            if kind_str == "tree" {
                let tree = Tree::parse(&payload)?;
                for entry in tree.entries() {
                    let quoted = quote_path_for_config(entry.name(), repo.config());
                    writeln!(
                        out,
                        "{} {} {}\t{}",
                        format_mode_octal(entry.mode()),
                        mode_object_type(entry.mode()),
                        entry.id(),
                        quoted
                    )?;
                }
            } else {
                out.write_all(&payload)?;
            }
            Ok(0)
        }
        CatFileMode::Textconv | CatFileMode::Filters => {
            let spec = &positional[0];
            let oid = match resolve_spec_for_cat_file(&repo, spec) {
                ResolvedSpec::FullOid(id) | ResolvedSpec::Resolved(id) => id,
                ResolvedSpec::NotFound => {
                    return Err(CliError::fatal(format!("Not a valid object name {}", spec)));
                }
            };
            let lookup_oid = resolve_replace_oid(&repo, opts, &oid)?;
            let obj = repo.odb().read(&lookup_oid)?.ok_or_else(|| {
                CliError::fatal(format!("git cat-file {}: bad file", spec))
            })?;
            out.write_all(obj.data())?;
            Ok(0)
        }
        CatFileMode::RawType(req_type) => {
            if positional.len() != 1 {
                return Err(CliError::usage("usage: git cat-file <type> <object>"));
            }
            let spec = &positional[0];
            let req_kind = ObjectKind::from_name(&req_type).map_err(|_| {
                CliError::fatal(format!("invalid object type \"{}\"", req_type))
            })?;
            let oid = match resolve_spec_for_cat_file(&repo, spec) {
                ResolvedSpec::FullOid(id) | ResolvedSpec::Resolved(id) => id,
                ResolvedSpec::NotFound => {
                    return Err(CliError::fatal(format!("Not a valid object name {}", spec)));
                }
            };
            let lookup_oid = resolve_replace_oid(&repo, opts, &oid)?;
            let peeled = match peel(repo.odb(), &lookup_oid, req_kind)? {
                Some(target) => target,
                None => {
                    return Err(CliError::fatal(format!("git cat-file {}: bad file", spec)));
                }
            };
            let final_oid = resolve_replace_oid(&repo, opts, &peeled)?;
            let obj = repo.odb().read(&final_oid)?.ok_or_else(|| {
                CliError::fatal(format!("git cat-file {}: bad file", spec))
            })?;
            if obj.kind() != req_kind {
                return Err(CliError::fatal(format!("git cat-file {}: bad file", spec)));
            }
            out.write_all(obj.data())?;
            Ok(0)
        }
        CatFileMode::Batch(fmt) => {
            run_cat_file_batch(
                &repo,
                opts,
                &fmt,
                true,
                batch_all_objects,
                unordered,
                buffer_output,
                follow_symlinks,
                allow_unknown_type,
                nul_input,
                nul_both,
                &mut stdin,
                out,
            )?;
            Ok(0)
        }
        CatFileMode::BatchCheck(fmt) => {
            run_cat_file_batch(
                &repo,
                opts,
                &fmt,
                false,
                batch_all_objects,
                unordered,
                buffer_output,
                follow_symlinks,
                allow_unknown_type,
                nul_input,
                nul_both,
                &mut stdin,
                out,
            )?;
            Ok(0)
        }
        CatFileMode::BatchCommand(fmt) => {
            run_cat_file_batch_command(
                &repo,
                opts,
                &fmt,
                buffer_output,
                follow_symlinks,
                allow_unknown_type,
                nul_input,
                nul_both,
                &mut stdin,
                out,
            )?;
            Ok(0)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_cat_file_batch<R: BufRead, W: Write>(
    repo: &Repo,
    opts: &GlobalOpts,
    fmt: &str,
    include_contents: bool,
    batch_all_objects: bool,
    unordered: bool,
    buffer_output: bool,
    follow_symlinks: bool,
    allow_unknown_type: bool,
    nul_input: bool,
    nul_both: bool,
    stdin: &mut R,
    out: &mut W,
) -> Result<(), CliError> {
    let delim = if nul_both { b'\0' } else { b'\n' };
    // `--batch-all-objects` explicitly ignores replace refs (t1006.238-.239).
    let replace_map = load_replace_map(repo, opts, batch_all_objects)?;
    let no_flush_on_exit =
        buffer_output && matches!(env_bool("GIT_TEST_CAT_FILE_NO_FLUSH_ON_EXIT"), Some(true));
    let mut pending: Vec<u8> = Vec::new();

    if batch_all_objects {
        let mut ids: Vec<ObjectId> = Vec::new();
        repo.odb().for_each_id(&mut |id| {
            ids.push(id);
            Ok(())
        })?;
        if !unordered {
            ids.sort();
            ids.dedup();
        }
        for id in ids {
            if buffer_output {
                emit_batch_object(
                    repo,
                    &replace_map,
                    fmt,
                    &id,
                    "",
                    include_contents,
                    allow_unknown_type,
                    delim,
                    &mut pending,
                )?;
                if !no_flush_on_exit && pending.len() >= BATCH_BUFFER_FLUSH_THRESHOLD {
                    out.write_all(&pending)?;
                    pending.clear();
                }
            } else {
                emit_batch_object(
                    repo,
                    &replace_map,
                    fmt,
                    &id,
                    "",
                    include_contents,
                    allow_unknown_type,
                    delim,
                    out,
                )?;
                out.flush()?;
            }
        }
        if buffer_output && !no_flush_on_exit && !pending.is_empty() {
            out.write_all(&pending)?;
            out.flush()?;
        }
        return Ok(());
    }

    let in_delim = if nul_input { b'\0' } else { b'\n' };
    let mut raw = Vec::new();
    let has_rest = fmt.contains("%(rest)");
    loop {
        raw.clear();
        let n = stdin.read_until(in_delim, &mut raw)?;
        if n == 0 {
            break;
        }
        if raw.last() == Some(&in_delim) {
            raw.pop();
        }
        if !nul_input && raw.last() == Some(&b'\r') {
            raw.pop();
        }
        let line = String::from_utf8_lossy(&raw);
        let (obj_spec, rest) = split_batch_input(&line, has_rest);
        if buffer_output {
            emit_batch_spec(
                repo,
                &replace_map,
                fmt,
                obj_spec,
                rest,
                include_contents,
                follow_symlinks,
                allow_unknown_type,
                delim,
                &mut pending,
            )?;
            if !no_flush_on_exit && pending.len() >= BATCH_BUFFER_FLUSH_THRESHOLD {
                out.write_all(&pending)?;
                pending.clear();
            }
        } else {
            emit_batch_spec(
                repo,
                &replace_map,
                fmt,
                obj_spec,
                rest,
                include_contents,
                follow_symlinks,
                allow_unknown_type,
                delim,
                out,
            )?;
            out.flush()?;
        }
    }
    if buffer_output && !no_flush_on_exit && !pending.is_empty() {
        out.write_all(&pending)?;
        out.flush()?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_cat_file_batch_command<R: BufRead, W: Write>(
    repo: &Repo,
    opts: &GlobalOpts,
    fmt: &str,
    buffer_output: bool,
    follow_symlinks: bool,
    allow_unknown_type: bool,
    nul_input: bool,
    nul_both: bool,
    stdin: &mut R,
    out: &mut W,
) -> Result<(), CliError> {
    let in_delim = if nul_input { b'\0' } else { b'\n' };
    let out_delim = if nul_both { b'\0' } else { b'\n' };
    let replace_map = load_replace_map(repo, opts, false)?;
    let no_flush_on_exit =
        buffer_output && matches!(env_bool("GIT_TEST_CAT_FILE_NO_FLUSH_ON_EXIT"), Some(true));
    let mut pending: Vec<u8> = Vec::new();
    let mut raw = Vec::new();
    let has_rest = fmt.contains("%(rest)");

    loop {
        raw.clear();
        let n = stdin.read_until(in_delim, &mut raw)?;
        if n == 0 {
            break;
        }
        if raw.last() == Some(&in_delim) {
            raw.pop();
        }
        if !nul_input && raw.last() == Some(&b'\r') {
            raw.pop();
        }
        let line = String::from_utf8_lossy(&raw);
        if line.is_empty() {
            return Err(CliError::fatal("empty command in input"));
        }
        if line.as_bytes()[0].is_ascii_whitespace() {
            return Err(CliError::fatal(format!(
                "whitespace before command: '{}'",
                line
            )));
        }
        let (cmd, remainder) = match line.find(|c: char| c.is_ascii_whitespace()) {
            Some(pos) => (&line[..pos], line[pos + 1..].trim_start_matches([' ', '\t'])),
            None => (line.as_ref(), ""),
        };
        match cmd {
            "contents" => {
                if remainder.is_empty() {
                    return Err(CliError::fatal("contents requires arguments"));
                }
                let (obj_spec, rest) = split_batch_input(remainder, has_rest);
                if buffer_output {
                    emit_batch_spec(
                        repo,
                        &replace_map,
                        fmt,
                        obj_spec,
                        rest,
                        true,
                        follow_symlinks,
                        allow_unknown_type,
                        out_delim,
                        &mut pending,
                    )?;
                    if !no_flush_on_exit && pending.len() >= BATCH_BUFFER_FLUSH_THRESHOLD {
                        out.write_all(&pending)?;
                        pending.clear();
                    }
                } else {
                    emit_batch_spec(
                        repo,
                        &replace_map,
                        fmt,
                        obj_spec,
                        rest,
                        true,
                        follow_symlinks,
                        allow_unknown_type,
                        out_delim,
                        out,
                    )?;
                    out.flush()?;
                }
            }
            "info" => {
                if remainder.is_empty() {
                    return Err(CliError::fatal("info requires arguments"));
                }
                let (obj_spec, rest) = split_batch_input(remainder, has_rest);
                if buffer_output {
                    emit_batch_spec(
                        repo,
                        &replace_map,
                        fmt,
                        obj_spec,
                        rest,
                        false,
                        follow_symlinks,
                        allow_unknown_type,
                        out_delim,
                        &mut pending,
                    )?;
                    if !no_flush_on_exit && pending.len() >= BATCH_BUFFER_FLUSH_THRESHOLD {
                        out.write_all(&pending)?;
                        pending.clear();
                    }
                } else {
                    emit_batch_spec(
                        repo,
                        &replace_map,
                        fmt,
                        obj_spec,
                        rest,
                        false,
                        follow_symlinks,
                        allow_unknown_type,
                        out_delim,
                        out,
                    )?;
                    out.flush()?;
                }
            }
            "flush" => {
                if !remainder.is_empty() {
                    return Err(CliError::fatal("flush takes no arguments"));
                }
                if !buffer_output {
                    return Err(CliError::fatal("flush is only for --buffer mode"));
                }
                if !pending.is_empty() {
                    out.write_all(&pending)?;
                    pending.clear();
                }
                out.flush()?;
            }
            other => {
                return Err(CliError::fatal(format!("unknown command: {}", other)));
            }
        }
    }
    if buffer_output && !no_flush_on_exit && !pending.is_empty() {
        out.write_all(&pending)?;
        out.flush()?;
    }
    Ok(())
}

/// Splits `<object>[<spaces/tabs><rest>]` when the batch format uses `%(rest)`.
fn split_batch_input(line: &str, split_rest: bool) -> (&str, &str) {
    if !split_rest {
        return (line, "");
    }
    match line.find(|c: char| c == ' ' || c == '\t') {
        Some(pos) => (&line[..pos], line[pos..].trim_start_matches([' ', '\t'])),
        None => (line, ""),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_batch_spec<W: Write>(
    repo: &Repo,
    replace_map: &HashMap<ObjectId, ObjectId>,
    fmt: &str,
    obj_spec: &str,
    rest: &str,
    include_contents: bool,
    follow_symlinks: bool,
    allow_unknown_type: bool,
    delim: u8,
    out: &mut W,
) -> Result<(), CliError> {
    if obj_spec.is_empty() {
        out.write_all(b" missing")?;
        out.write_all(&[delim])?;
        return Ok(());
    }

    if follow_symlinks {
        if let Some((rev_part, path_part)) = obj_spec.split_once(':') {
            if !rev_part.is_empty() {
                match resolve_follow_symlink(repo, rev_part, path_part)? {
                    SymlinkOutcome::Found(oid) => {
                        return emit_batch_object(
                            repo,
                            replace_map,
                            fmt,
                            &oid,
                            rest,
                            include_contents,
                            allow_unknown_type,
                            delim,
                            out,
                        );
                    }
                    SymlinkOutcome::Dangling => {
                        write!(out, "dangling {}", obj_spec.len())?;
                        out.write_all(&[delim])?;
                        out.write_all(obj_spec.as_bytes())?;
                        out.write_all(&[delim])?;
                        return Ok(());
                    }
                    SymlinkOutcome::Loop => {
                        write!(out, "loop {}", obj_spec.len())?;
                        out.write_all(&[delim])?;
                        out.write_all(obj_spec.as_bytes())?;
                        out.write_all(&[delim])?;
                        return Ok(());
                    }
                    SymlinkOutcome::Outside(target) => {
                        write!(out, "symlink {}", target.len())?;
                        out.write_all(&[delim])?;
                        out.write_all(target.as_bytes())?;
                        out.write_all(&[delim])?;
                        return Ok(());
                    }
                    SymlinkOutcome::NotDir => {
                        write!(out, "notdir {}", obj_spec.len())?;
                        out.write_all(&[delim])?;
                        out.write_all(obj_spec.as_bytes())?;
                        out.write_all(&[delim])?;
                        return Ok(());
                    }
                    SymlinkOutcome::Missing => {
                        write!(out, "{} missing", obj_spec)?;
                        out.write_all(&[delim])?;
                        return Ok(());
                    }
                }
            }
        }
    }

    // Check for ambiguous hex prefix explicitly when short hex string given (and not a ref).
    if (4..40).contains(&obj_spec.len())
        && obj_spec.bytes().all(|b| b.is_ascii_hexdigit())
        && crate::cmd::rev_parse::resolve_full_refname(repo, obj_spec)
            .ok()
            .flatten()
            .is_none()
    {
        match crate::cmd::rev_parse::disambiguate_prefix(
            repo,
            obj_spec,
            crate::cmd::rev_parse::DisambiguateHint::None,
            true,
        ) {
            Ok(crate::cmd::rev_parse::DisambiguateResult::Ambiguous) => {
                write!(out, "{} ambiguous", obj_spec)?;
                out.write_all(&[delim])?;
                return Ok(());
            }
            Ok(crate::cmd::rev_parse::DisambiguateResult::Unique(oid)) => {
                return emit_batch_object(
                    repo,
                    replace_map,
                    fmt,
                    &oid,
                    rest,
                    include_contents,
                    allow_unknown_type,
                    delim,
                    out,
                );
            }
            _ => {}
        }
    }

    match resolve_object_fast(repo, obj_spec) {
        Ok(oid) => emit_batch_object(
            repo,
            replace_map,
            fmt,
            &oid,
            rest,
            include_contents,
            allow_unknown_type,
            delim,
            out,
        ),
        Err(_) => {
            write!(out, "{} missing", obj_spec)?;
            out.write_all(&[delim])?;
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_batch_object<W: Write>(
    repo: &Repo,
    replace_map: &HashMap<ObjectId, ObjectId>,
    fmt: &str,
    oid: &ObjectId,
    rest: &str,
    include_contents: bool,
    allow_unknown_type: bool,
    delim: u8,
    out: &mut W,
) -> Result<(), CliError> {
    let lookup_oid = lookup_replace_in_map(replace_map, oid)?;
    let (kind_str, size, payload_opt) = if include_contents {
        match read_object_for_cat_file(repo.odb(), &lookup_oid, allow_unknown_type)
            .map_err(|e| map_object_read_error(e, None))?
        {
            Some((k, data)) => {
                let sz = data.len() as u64;
                (k, sz, Some(data))
            }
            None => {
                write!(out, "{} missing", oid)?;
                out.write_all(&[delim])?;
                return Ok(());
            }
        }
    } else {
        match read_header_for_cat_file(repo.odb(), &lookup_oid, allow_unknown_type)
            .map_err(|e| map_object_read_error(e, None))?
        {
            Some((k, sz)) => (k, sz, None),
            None => {
                write!(out, "{} missing", oid)?;
                out.write_all(&[delim])?;
                return Ok(());
            }
        }
    };

    let formatted = format_batch_header(repo.odb(), fmt, oid, &lookup_oid, &kind_str, size, rest);
    out.write_all(formatted.as_bytes())?;
    out.write_all(&[delim])?;
    if let Some(payload) = payload_opt {
        out.write_all(&payload)?;
        out.write_all(&[delim])?;
    }
    Ok(())
}

fn format_batch_header(
    odb: &Odb,
    fmt: &str,
    display_oid: &ObjectId,
    lookup_oid: &ObjectId,
    kind_str: &str,
    size: u64,
    rest: &str,
) -> String {
    let mut out = String::with_capacity(fmt.len() + 48);
    let bytes = fmt.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'%' {
                out.push('%');
                i += 2;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i + 1] == b'(' {
                if let Some(end_rel) = fmt[i + 2..].find(')') {
                    let atom = &fmt[i + 2..i + 2 + end_rel];
                    match atom {
                        "objectname" => out.push_str(&display_oid.to_hex()),
                        "objecttype" => out.push_str(kind_str),
                        "objectsize" => out.push_str(&size.to_string()),
                        "objectsize:disk" => {
                            let disk = object_disk_size(odb, lookup_oid).unwrap_or(size);
                            out.push_str(&disk.to_string());
                        }
                        "deltabase" => {
                            let base =
                                object_delta_base(odb, lookup_oid).unwrap_or_else(ObjectId::null);
                            out.push_str(&base.to_hex());
                        }
                        "rest" => out.push_str(rest),
                        _ => {
                            out.push_str(&fmt[i..i + 2 + end_rel + 1]);
                        }
                    }
                    i += 2 + end_rel + 1;
                    continue;
                }
            }
        }
        let ch = fmt[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn object_disk_size(odb: &Odb, oid: &ObjectId) -> Option<u64> {
    for pack in odb.packs() {
        if let Ok(Some(off)) = pack.index().offset_of(oid) {
            let idx = pack.index();
            let count = idx.object_count();
            let mut next_off = pack.file_len().saturating_sub(20);
            for n in 0..count {
                if let Ok(o) = idx.offset_at(n) {
                    if o > off && o < next_off {
                        next_off = o;
                    }
                }
            }
            return Some(next_off.saturating_sub(off));
        }
    }
    let loose_path = odb.loose().path_for(oid);
    if let Ok(meta) = fs::metadata(&loose_path) {
        return Some(meta.len());
    }
    for alt in odb.alternates() {
        if let Some(sz) = object_disk_size(alt, oid) {
            return Some(sz);
        }
    }
    None
}

fn object_delta_base(odb: &Odb, oid: &ObjectId) -> Option<ObjectId> {
    use std::io::{Seek, SeekFrom};
    for pack in odb.packs() {
        if let Ok(Some(off)) = pack.index().offset_of(oid) {
            let mut f = fs::File::open(pack.pack_path()).ok()?;
            f.seek(SeekFrom::Start(off)).ok()?;
            let mut hdr = [0u8; 40];
            let n = f.read(&mut hdr).ok()?;
            if n == 0 {
                return Some(ObjectId::null());
            }
            let obj_type = (hdr[0] >> 4) & 0x07;
            let mut pos = 1usize;
            let mut b = hdr[0];
            while (b & 0x80) != 0 && pos < n {
                b = hdr[pos];
                pos += 1;
            }
            if obj_type == 6 {
                if pos >= n {
                    return Some(ObjectId::null());
                }
                let mut c = hdr[pos];
                pos += 1;
                let mut dist: u64 = (c & 0x7f) as u64;
                while (c & 0x80) != 0 && pos < n {
                    c = hdr[pos];
                    pos += 1;
                    dist = ((dist + 1) << 7) | ((c & 0x7f) as u64);
                }
                let base_off = off.checked_sub(dist)?;
                let idx = pack.index();
                for k in 0..idx.object_count() {
                    if idx.offset_at(k).ok() == Some(base_off) {
                        return idx.id_at(k).ok();
                    }
                }
                return Some(ObjectId::null());
            } else if obj_type == 7 {
                if pos + 20 <= n {
                    let mut raw = [0u8; 20];
                    raw.copy_from_slice(&hdr[pos..pos + 20]);
                    return Some(ObjectId::from_bytes(raw));
                }
            }
            return Some(ObjectId::null());
        }
    }
    for alt in odb.alternates() {
        if let Some(base) = object_delta_base(alt, oid) {
            return Some(base);
        }
    }
    None
}

// ============================================================================
// `--follow-symlinks` tree traversal (upstream `get_tree_entry_follow_symlinks`)
// ============================================================================

enum SymlinkOutcome {
    Found(ObjectId),
    Dangling,
    Loop,
    Outside(String),
    NotDir,
    Missing,
}

fn resolve_follow_symlink(
    repo: &Repo,
    rev_part: &str,
    path_part: &str,
) -> Result<SymlinkOutcome, CliError> {
    let root_oid = match resolve_object_fast(repo, rev_part) {
        Ok(id) => id,
        Err(_) => return Ok(SymlinkOutcome::Missing),
    };
    let root_tree_oid = match peel_to_tree(repo.odb(), &root_oid) {
        Ok(t) => t,
        Err(_) => return Ok(SymlinkOutcome::Missing),
    };

    let mut remaining = path_part.to_string();
    if remaining.is_empty() {
        return Ok(SymlinkOutcome::Found(root_tree_oid));
    }

    let mut cur_parts: Vec<String> = Vec::new();
    let mut symlinks_followed = 0usize;

    loop {
        if remaining.is_empty() {
            break;
        }
        // Split off the next path component while preserving any trailing slashes for
        // exact out-of-repo symlink reporting (e.g. `../../../` -> `../`).
        let (comp, tail, had_slash) = match remaining.find('/') {
            Some(pos) => (
                remaining[..pos].to_string(),
                remaining[pos + 1..].to_string(),
                true,
            ),
            None => (remaining.clone(), String::new(), false),
        };

        if comp.is_empty() || comp == "." {
            if !had_slash || tail.is_empty() {
                break;
            }
            remaining = tail;
            continue;
        }

        if comp == ".." {
            if cur_parts.pop().is_none() {
                // Escaped above repository root: report remaining relative path verbatim.
                return Ok(SymlinkOutcome::Outside(remaining));
            }
            remaining = tail;
            continue;
        }

        cur_parts.push(comp);
        match lookup_path_in_tree(repo.odb(), &root_tree_oid, &cur_parts)? {
            TreeLookup::Missing => {
                if symlinks_followed > 0 {
                    return Ok(SymlinkOutcome::Dangling);
                }
                return Ok(SymlinkOutcome::Missing);
            }
            TreeLookup::Entry(mode, oid) => {
                if mode == FileMode::Symlink {
                    symlinks_followed += 1;
                    if symlinks_followed > MAX_SYMLINK_DEPTH {
                        return Ok(SymlinkOutcome::Loop);
                    }
                    let obj = repo.odb().read(&oid)?.ok_or_else(|| {
                        CliError::fatal(format!("missing symlink blob {}", oid))
                    })?;
                    let target = String::from_utf8_lossy(obj.data()).into_owned();
                    // Symlink resolves relative to its containing directory.
                    cur_parts.pop();
                    let next_remaining = if !tail.is_empty() {
                        if target.ends_with('/') {
                            format!("{}{}", target, tail)
                        } else {
                            format!("{}/{}", target, tail)
                        }
                    } else if had_slash && !target.ends_with('/') {
                        format!("{}/", target)
                    } else {
                        target
                    };
                    if next_remaining.starts_with('/') {
                        return Ok(SymlinkOutcome::Outside(next_remaining));
                    }
                    remaining = next_remaining;
                } else if !tail.is_empty() || (had_slash && mode != FileMode::Tree) {
                    if mode != FileMode::Tree {
                        return Ok(SymlinkOutcome::NotDir);
                    }
                    remaining = tail;
                } else {
                    return Ok(SymlinkOutcome::Found(oid));
                }
            }
        }
    }

    if cur_parts.is_empty() {
        return Ok(SymlinkOutcome::Found(root_tree_oid));
    }
    match lookup_path_in_tree(repo.odb(), &root_tree_oid, &cur_parts)? {
        TreeLookup::Entry(_, oid) => Ok(SymlinkOutcome::Found(oid)),
        TreeLookup::Missing => {
            if symlinks_followed > 0 {
                Ok(SymlinkOutcome::Dangling)
            } else {
                Ok(SymlinkOutcome::Missing)
            }
        }
    }
}

pub(crate) enum TreeLookup {
    Missing,
    Entry(FileMode, ObjectId),
}

pub(crate) fn lookup_path_in_tree(
    odb: &Odb,
    root_tree: &ObjectId,
    parts: &[String],
) -> Result<TreeLookup, CliError> {
    let mut cur_tree_id = *root_tree;
    for (i, comp) in parts.iter().enumerate() {
        let obj = odb
            .read(&cur_tree_id)?
            .ok_or_else(|| CliError::fatal(format!("missing tree {}", cur_tree_id)))?;
        if obj.kind() != ObjectKind::Tree {
            return Ok(TreeLookup::Missing);
        }
        let tree = Tree::parse(obj.data())?;
        let Some(entry) = tree.get(comp.as_bytes()) else {
            return Ok(TreeLookup::Missing);
        };
        if i + 1 == parts.len() {
            return Ok(TreeLookup::Entry(entry.mode(), *entry.id()));
        }
        if entry.mode() != FileMode::Tree {
            return Ok(TreeLookup::Entry(entry.mode(), *entry.id()));
        }
        cur_tree_id = *entry.id();
    }
    Ok(TreeLookup::Entry(FileMode::Tree, *root_tree))
}

// ============================================================================
// `git replace`
// ============================================================================
// Tolerant fallback path (`TolerantPackStore`) for v1 / corrupt `.idx`/`.pack`
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn cat_file_with_tolerant_store<R: BufRead, W: Write>(
    paths: &RepoPaths,
    object_dir: &std::path::Path,
    mode: Option<CatFileMode>,
    batch_all_objects: bool,
    unordered: bool,
    buffer_output: bool,
    nul_input: bool,
    nul_both: bool,
    mut positional: Vec<String>,
    stdin: &mut R,
    out: &mut W,
) -> Result<i32, CliError> {
    let store = TolerantPackStore::open(object_dir)?;
    let refs = RefStore::open(paths).ok();
    let effective_mode = match mode {
        Some(m) => m,
        None => {
            let type_arg = positional.remove(0);
            CatFileMode::RawType(type_arg)
        }
    };

    let resolve_spec = |spec: &str| -> Option<ObjectId> {
        if spec.len() == 40 {
            if let Ok(id) = ObjectId::from_hex(spec) {
                return Some(id);
            }
        }
        if (4..40).contains(&spec.len()) && spec.bytes().all(|b| b.is_ascii_hexdigit()) {
            if let Ok(matches) = store.resolve_prefix(spec) {
                if matches.len() == 1 {
                    return Some(matches[0]);
                }
            }
        }
        if let Some(ref r) = refs {
            if let Ok(Some(id)) = r.resolve(spec) {
                return Some(id);
            }
            for prefix in &["refs/heads/", "refs/tags/", "refs/remotes/"] {
                let full = format!("{}{}", prefix, spec);
                if let Ok(Some(id)) = r.resolve(&full) {
                    return Some(id);
                }
            }
        }
        None
    };

    match effective_mode {
        CatFileMode::Type => {
            let spec = &positional[0];
            let oid = resolve_spec(spec)
                .ok_or_else(|| CliError::fatal(format!("Not a valid object name {}", spec)))?;
            let (kind, _) = store
                .read_header(&oid)?
                .ok_or_else(|| CliError::fatal("git cat-file: could not get object info"))?;
            writeln!(out, "{}", kind.as_str())?;
            Ok(0)
        }
        CatFileMode::Size => {
            let spec = &positional[0];
            let oid = resolve_spec(spec)
                .ok_or_else(|| CliError::fatal(format!("Not a valid object name {}", spec)))?;
            let (_, size) = store
                .read_header(&oid)?
                .ok_or_else(|| CliError::fatal("git cat-file: could not get object info"))?;
            writeln!(out, "{}", size)?;
            Ok(0)
        }
        CatFileMode::Exists => {
            let spec = &positional[0];
            let Some(oid) = resolve_spec(spec) else {
                return Ok(1);
            };
            match store.read_header(&oid) {
                Ok(Some(_)) => Ok(0),
                _ => Ok(1),
            }
        }
        CatFileMode::Pretty => {
            let spec = &positional[0];
            let oid = resolve_spec(spec)
                .ok_or_else(|| CliError::fatal(format!("Not a valid object name {}", spec)))?;
            let (kind, data) = store
                .read(&oid)?
                .ok_or_else(|| CliError::fatal(format!("Not a valid object name {}", spec)))?;
            if kind == ObjectKind::Tree {
                let tree = Tree::parse(&data)?;
                for entry in tree.entries() {
                    writeln!(
                        out,
                        "{} {} {}\t{}",
                        format_mode_octal(entry.mode()),
                        mode_object_type(entry.mode()),
                        entry.id(),
                        String::from_utf8_lossy(entry.name())
                    )?;
                }
            } else {
                out.write_all(&data)?;
            }
            Ok(0)
        }
        CatFileMode::Textconv | CatFileMode::Filters => {
            let spec = &positional[0];
            let oid = resolve_spec(spec)
                .ok_or_else(|| CliError::fatal(format!("Not a valid object name {}", spec)))?;
            let (_, data) = store
                .read(&oid)?
                .ok_or_else(|| CliError::fatal(format!("git cat-file {}: bad file", spec)))?;
            out.write_all(&data)?;
            Ok(0)
        }
        CatFileMode::RawType(req_type) => {
            if positional.len() != 1 {
                return Err(CliError::usage("usage: git cat-file <type> <object>"));
            }
            let spec = &positional[0];
            let req_kind = ObjectKind::from_name(&req_type)
                .map_err(|_| CliError::fatal(format!("invalid object type \"{}\"", req_type)))?;
            let mut cur_oid = resolve_spec(spec)
                .ok_or_else(|| CliError::fatal(format!("Not a valid object name {}", spec)))?;
            for _ in 0..32 {
                let (kind, data) = store
                    .read(&cur_oid)?
                    .ok_or_else(|| CliError::fatal(format!("git cat-file {}: bad file", spec)))?;
                if kind == req_kind {
                    out.write_all(&data)?;
                    return Ok(0);
                }
                if kind == ObjectKind::Tag {
                    let tag = Tag::parse(&data)?;
                    cur_oid = *tag.object();
                    continue;
                }
                if kind == ObjectKind::Commit && req_kind == ObjectKind::Tree {
                    let commit = Commit::parse(&data)?;
                    cur_oid = *commit.tree();
                    continue;
                }
                break;
            }
            Err(CliError::fatal(format!("git cat-file {}: bad file", spec)))
        }
        CatFileMode::Batch(ref fmt) | CatFileMode::BatchCheck(ref fmt) => {
            let include_contents = matches!(effective_mode, CatFileMode::Batch(_));
            let delim = if nul_both { b'\0' } else { b'\n' };
            let mut pending: Vec<u8> = Vec::new();
            let emit_one = |id: &ObjectId, rest: &str, dst: &mut dyn Write| -> Result<(), CliError> {
                let res = if include_contents {
                    match store.read(id) {
                        Ok(Some((k, d))) => Some((k, d.len() as u64, Some(d))),
                        _ => None,
                    }
                } else {
                    match store.read_header(id) {
                        Ok(Some((k, sz))) => Some((k, sz, None)),
                        _ => None,
                    }
                };
                match res {
                    Some((kind, size, data_opt)) => {
                        let line = format_tolerant_batch_line(
                            &store,
                            &fmt,
                            id,
                            kind.as_str(),
                            size,
                            rest,
                        );
                        dst.write_all(line.as_bytes())?;
                        dst.write_all(&[delim])?;
                        if let Some(data) = data_opt {
                            dst.write_all(&data)?;
                            dst.write_all(&[delim])?;
                        }
                    }
                    None => {
                        write!(dst, "{} missing", id)?;
                        dst.write_all(&[delim])?;
                    }
                }
                Ok(())
            };

            if batch_all_objects {
                let mut ids: Vec<ObjectId> = Vec::new();
                store.for_each_id(&mut |id| {
                    ids.push(id);
                    Ok(())
                })?;
                if !unordered {
                    ids.sort();
                    ids.dedup();
                }
                for id in ids {
                    if buffer_output {
                        emit_one(&id, "", &mut pending)?;
                    } else {
                        emit_one(&id, "", out)?;
                        out.flush()?;
                    }
                }
                if buffer_output && !pending.is_empty() {
                    out.write_all(&pending)?;
                    out.flush()?;
                }
                return Ok(0);
            }

            let in_delim = if nul_input { b'\0' } else { b'\n' };
            let mut raw = Vec::new();
            let has_rest = fmt.contains("%(rest)");
            loop {
                raw.clear();
                let n = stdin.read_until(in_delim, &mut raw)?;
                if n == 0 {
                    break;
                }
                if raw.last() == Some(&in_delim) {
                    raw.pop();
                }
                if !nul_input && raw.last() == Some(&b'\r') {
                    raw.pop();
                }
                let line = String::from_utf8_lossy(&raw);
                let (obj_spec, rest) = split_batch_input(&line, has_rest);
                let dst: &mut dyn Write = if buffer_output { &mut pending } else { out };
                if let Some(oid) = resolve_spec(obj_spec) {
                    emit_one(&oid, rest, dst)?;
                } else {
                    write!(dst, "{} missing", obj_spec)?;
                    dst.write_all(&[delim])?;
                }
                if !buffer_output {
                    out.flush()?;
                }
            }
            if buffer_output && !pending.is_empty() {
                out.write_all(&pending)?;
                out.flush()?;
            }
            Ok(0)
        }
        CatFileMode::BatchCommand(_) => Err(CliError::fatal(
            "cat-file --batch-command cannot operate on corrupt pack index",
        )),
    }
}

fn format_tolerant_batch_line(
    store: &TolerantPackStore,
    fmt: &str,
    oid: &ObjectId,
    kind_str: &str,
    size: u64,
    rest: &str,
) -> String {
    let mut out = String::with_capacity(fmt.len() + 48);
    let bytes = fmt.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'%' {
                out.push('%');
                i += 2;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i + 1] == b'(' {
                if let Some(end_rel) = fmt[i + 2..].find(')') {
                    let atom = &fmt[i + 2..i + 2 + end_rel];
                    match atom {
                        "objectname" => out.push_str(&oid.to_hex()),
                        "objecttype" => out.push_str(kind_str),
                        "objectsize" => out.push_str(&size.to_string()),
                        "objectsize:disk" => {
                            let disk = store
                                .read_disk_info(oid)
                                .ok()
                                .flatten()
                                .map(|(sz, _)| sz)
                                .unwrap_or(size);
                            out.push_str(&disk.to_string());
                        }
                        "deltabase" => {
                            let base = store
                                .read_disk_info(oid)
                                .ok()
                                .flatten()
                                .and_then(|(_, b)| b)
                                .unwrap_or_else(ObjectId::null);
                            out.push_str(&base.to_hex());
                        }
                        "rest" => out.push_str(rest),
                        _ => out.push_str(&fmt[i..i + 2 + end_rel + 1]),
                    }
                    i += 2 + end_rel + 1;
                    continue;
                }
            }
        }
        let ch = fmt[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReplaceMode {
    List,
    Delete,
    Replace,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReplaceListFormat {
    Short,
    Medium,
    Long,
}

fn cmd_replace(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let code = replace_with_io(opts, args, &mut out)?;
    out.flush()?;
    Ok(code)
}

pub(crate) fn replace_with_io<W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    out: &mut W,
) -> Result<i32, CliError> {
    let mut mode: Option<ReplaceMode> = None;
    let mut force = false;
    let mut list_format = ReplaceListFormat::Short;
    let mut positional: Vec<String> = Vec::new();

    let set_mode = |slot: &mut Option<ReplaceMode>, m: ReplaceMode| -> Result<(), CliError> {
        if let Some(prev) = *slot {
            if prev != m {
                return Err(CliError::usage("only one replace mode may be specified"));
            }
        }
        *slot = Some(m);
        Ok(())
    };

    let parse_format = |v: &str| -> Result<ReplaceListFormat, CliError> {
        match v {
            "short" => Ok(ReplaceListFormat::Short),
            "medium" => Ok(ReplaceListFormat::Medium),
            "long" => Ok(ReplaceListFormat::Long),
            other => Err(CliError::fatal(format!(
                "invalid replace format '{}'\nvalid formats are 'short', 'medium' and 'long'",
                other
            ))),
        }
    };

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-l" | "--list" => {
                set_mode(&mut mode, ReplaceMode::List)?;
                i += 1;
            }
            "-d" | "--delete" => {
                set_mode(&mut mode, ReplaceMode::Delete)?;
                i += 1;
            }
            "-f" | "--force" => {
                force = true;
                i += 1;
            }
            "--format" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--format' requires a value"))?;
                list_format = parse_format(val)?;
                i += 2;
            }
            "-h" | "--help" => {
                writeln!(
                    out,
                    "usage: git replace [-f] <object> <replacement>\n\
                     \t\tor: git replace -d <object>...\n\
                     \t\tor: git replace [-l [<pattern>]] [--format=<format>]"
                )?;
                return Ok(0);
            }
            "--" => {
                positional.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with("--format=") => {
                list_format = parse_format(&other["--format=".len()..])?;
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

    let effective_mode = match mode {
        Some(m) => m,
        None => {
            if positional.is_empty() {
                ReplaceMode::List
            } else {
                ReplaceMode::Replace
            }
        }
    };

    let repo = Repo::open(opts)?;

    match effective_mode {
        ReplaceMode::List => {
            if positional.len() > 1 {
                return Err(CliError::usage("too many arguments for --list"));
            }
            let pattern = positional.first().map(String::as_str);
            for entry in repo.refs().list("refs/replace/")? {
                let name_str = entry.name().as_str();
                let Some(hex) = name_str.strip_prefix("refs/replace/") else {
                    continue;
                };
                if let Some(pat) = pattern {
                    if !wildmatch_simple(pat, hex) {
                        continue;
                    }
                }
                match list_format {
                    ReplaceListFormat::Short => {
                        writeln!(out, "{}", hex)?;
                    }
                    ReplaceListFormat::Medium => {
                        let repl = repo
                            .refs()
                            .resolve(name_str)?
                            .unwrap_or_else(ObjectId::null);
                        writeln!(out, "{} -> {}", hex, repl)?;
                    }
                    ReplaceListFormat::Long => {
                        let orig_oid = ObjectId::from_hex(hex).unwrap_or_else(|_| ObjectId::null());
                        let repl_oid = repo
                            .refs()
                            .resolve(name_str)?
                            .unwrap_or_else(ObjectId::null);
                        let orig_type = repo
                            .odb()
                            .read_header(&orig_oid)
                            .ok()
                            .flatten()
                            .map(|(k, _)| k.as_str())
                            .unwrap_or("missing");
                        let repl_type = repo
                            .odb()
                            .read_header(&repl_oid)
                            .ok()
                            .flatten()
                            .map(|(k, _)| k.as_str())
                            .unwrap_or("missing");
                        writeln!(
                            out,
                            "{} ({}) -> {} ({})",
                            hex, orig_type, repl_oid, repl_type
                        )?;
                    }
                }
            }
            Ok(0)
        }
        ReplaceMode::Delete => {
            if positional.is_empty() {
                return Err(CliError::usage("need at least one object name to delete"));
            }
            for spec in &positional {
                let oid = match resolve_spec_for_cat_file(&repo, spec) {
                    ResolvedSpec::FullOid(id) | ResolvedSpec::Resolved(id) => id,
                    ResolvedSpec::NotFound => {
                        return Err(CliError::fatal(format!(
                            "replace ref '{}' not found",
                            spec
                        )));
                    }
                };
                let hex = oid.to_hex();
                let ref_str = format!("refs/replace/{}", hex);
                if repo.refs().resolve(&ref_str)?.is_none() {
                    return Err(CliError::fatal(format!("replace ref '{}' not found", hex)));
                }
                let ref_name = RefName::new(&ref_str)?;
                repo.refs().delete(&ref_name, None)?;
                writeln!(out, "Deleted replace ref '{}'", hex)?;
            }
            Ok(0)
        }
        ReplaceMode::Replace => {
            if positional.len() != 2 {
                return Err(CliError::usage(
                    "usage: git replace [-f] <object> <replacement>",
                ));
            }
            let obj_oid = resolve_object_fast(&repo, &positional[0])?;
            let repl_oid = resolve_object_fast(&repo, &positional[1])?;
            if obj_oid == repl_oid {
                return Err(CliError::fatal(format!(
                    "Cannot replace {} with itself",
                    obj_oid
                )));
            }
            let (obj_kind, _) = repo.odb().read_header(&obj_oid)?.ok_or_else(|| {
                CliError::fatal(format!("Not a valid object name: '{}'", positional[0]))
            })?;
            let (repl_kind, _) = repo.odb().read_header(&repl_oid)?.ok_or_else(|| {
                CliError::fatal(format!("Not a valid object name: '{}'", positional[1]))
            })?;
            if obj_kind != repl_kind {
                return Err(CliError::fatal(format!(
                    "Objects must be of the same type.\n'{}' points to a replaced object of type '{}'\nwhile '{}' points to a replacement object of type '{}'.",
                    positional[0],
                    obj_kind.as_str(),
                    positional[1],
                    repl_kind.as_str()
                )));
            }
            let ref_str = format!("refs/replace/{}", obj_oid.to_hex());
            if !force && repo.refs().resolve(&ref_str)?.is_some() {
                return Err(CliError::fatal(format!(
                    "replace ref '{}' already exists",
                    ref_str
                )));
            }
            let ref_name = RefName::new(&ref_str)?;
            repo.refs().update(&ref_name, &repl_oid, None, None)?;
            Ok(0)
        }
    }
}

/// Simple `*` / `?` fnmatch matcher for `git replace -l <pattern>`.
fn wildmatch_simple(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Commit, Signature, Timestamp, TreeEntry};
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
                "rgit-cli-catfile-test-{}-{}-{}",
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
    fn split_batch_input_strips_multiple_spaces_and_tabs() {
        assert_eq!(
            split_batch_input("abc123    this is extra", true),
            ("abc123", "this is extra")
        );
        assert_eq!(
            split_batch_input("abc123\t  \trest here", true),
            ("abc123", "rest here")
        );
        assert_eq!(
            split_batch_input(":white space", false),
            (":white space", "")
        );
    }

    #[test]
    fn cat_file_missing_and_bogus_object_diagnostics() {
        let tr = TempRepo::new("diag");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();

        // Missing full OID vs short OID for -t, -s, -p.
        let full_missing = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef";
        let short_missing = "deadbeef";
        for flag in ["-t", "-s"] {
            let mut out = Vec::new();
            let err =
                cat_file_with_io(&opts, &s(&[flag, full_missing]), Cursor::new(b""), &mut out)
                    .unwrap_err();
            assert_eq!(err.message, "git cat-file: could not get object info");
            assert!(out.is_empty());

            let err_short =
                cat_file_with_io(&opts, &s(&[flag, short_missing]), Cursor::new(b""), &mut out)
                    .unwrap_err();
            assert_eq!(
                err_short.message,
                format!("Not a valid object name {}", short_missing)
            );
        }
        for spec in [full_missing, short_missing] {
            let mut out = Vec::new();
            let err =
                cat_file_with_io(&opts, &s(&["-p", spec]), Cursor::new(b""), &mut out).unwrap_err();
            assert_eq!(err.message, format!("Not a valid object name {}", spec));
        }

        // Write bogus short-type and long-type loose objects directly.
        let write_bogus = |ty: &str, payload: &[u8]| -> ObjectId {
            let mut raw = Vec::new();
            raw.extend_from_slice(format!("{} {}\0", ty, payload.len()).as_bytes());
            raw.extend_from_slice(payload);
            let id = ObjectId::from_bytes(rgit_hash_zlib::sha1(&raw));
            let path = repo.odb().loose().path_for(&id);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            let comp =
                rgit_hash_zlib::deflate_zlib(&raw, rgit_hash_zlib::CompressionLevel::Default)
                    .unwrap();
            fs::write(&path, comp).unwrap();
            id
        };

        let bogus_short = write_bogus("bogus", b"bogus");
        let bogus_long = write_bogus("abcdefghijklmnopqrstuvwxyz1234679", b"bogus");

        for flag in ["-s", "-t", "-p"] {
            let mut out = Vec::new();
            let err = cat_file_with_io(
                &opts,
                &s(&[flag, &bogus_short.to_hex()]),
                Cursor::new(b""),
                &mut out,
            )
            .unwrap_err();
            assert_eq!(err.message, "invalid object type");
        }

        // Long header (> 32 bytes) without --allow-unknown-type fails appropriately.
        let mut out = Vec::new();
        let err_s = cat_file_with_io(
            &opts,
            &s(&["-s", &bogus_long.to_hex()]),
            Cursor::new(b""),
            &mut out,
        )
        .unwrap_err();
        assert_eq!(err_s.message, "git cat-file: could not get object info");

        let err_p = cat_file_with_io(
            &opts,
            &s(&["-p", &bogus_long.to_hex()]),
            Cursor::new(b""),
            &mut out,
        )
        .unwrap_err();
        assert_eq!(
            err_p.message,
            format!("Not a valid object name {}", bogus_long.to_hex())
        );

        // --allow-unknown-type reads both short and long bogus types for -t and -s.
        let mut t_out = Vec::new();
        cat_file_with_io(
            &opts,
            &s(&["--allow-unknown-type", "-t", &bogus_long.to_hex()]),
            Cursor::new(b""),
            &mut t_out,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(t_out).unwrap(),
            "abcdefghijklmnopqrstuvwxyz1234679\n"
        );

        // Broken type in --batch and --batch-check fails with `invalid object type`.
        let batch_in = format!("{}\n", bogus_short.to_hex());
        for mode_flag in ["--batch", "--batch-check"] {
            let mut b_out = Vec::new();
            let err = cat_file_with_io(
                &opts,
                &s(&[mode_flag]),
                Cursor::new(batch_in.as_bytes()),
                &mut b_out,
            )
            .unwrap_err();
            assert_eq!(err.message, "invalid object type");
        }
    }

    #[test]
    fn cat_file_follow_symlinks_complete_matrix() {
        let tr = TempRepo::new("symlinks");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();

        let morx_oid = repo.odb().write(ObjectKind::Blob, b"Hello World").unwrap();
        let write_sym = |t: &str| repo.odb().write(ObjectKind::Blob, t.as_bytes()).unwrap();
        let write_tree = |entries: Vec<TreeEntry>| {
            let mut t = Tree::new();
            for e in entries {
                t.insert(e);
            }
            repo.odb().write(ObjectKind::Tree, &t.serialize()).unwrap()
        };

        let subdir_tree = write_tree(vec![
            TreeEntry::new(FileMode::Regular, b"ind2".to_vec(), morx_oid),
            TreeEntry::new(
                FileMode::Symlink,
                b"out-of-repo-trailing".to_vec(),
                write_sym("../../../"),
            ),
            TreeEntry::new(
                FileMode::Symlink,
                b"out-of-repo".to_vec(),
                write_sym("../../../great-escape"),
            ),
        ]);
        let dir_tree = write_tree(vec![
            TreeEntry::new(FileMode::Regular, b"ind1".to_vec(), morx_oid),
            TreeEntry::new(
                FileMode::Symlink,
                b"parent-link".to_vec(),
                write_sym("../morx"),
            ),
            TreeEntry::new(FileMode::Symlink, b"link-dir".to_vec(), write_sym("..")),
            TreeEntry::new(FileMode::Tree, b"subdir".to_vec(), subdir_tree),
        ]);
        let root_tree = write_tree(vec![
            TreeEntry::new(FileMode::Regular, b"morx".to_vec(), morx_oid),
            TreeEntry::new(FileMode::Tree, b"dir".to_vec(), dir_tree),
            TreeEntry::new(
                FileMode::Symlink,
                b"broken".to_vec(),
                write_sym("nope"),
            ),
            TreeEntry::new(
                FileMode::Symlink,
                b"loop1".to_vec(),
                write_sym("loop2"),
            ),
            TreeEntry::new(
                FileMode::Symlink,
                b"loop2".to_vec(),
                write_sym("loop1"),
            ),
            TreeEntry::new(
                FileMode::Symlink,
                b"up-down".to_vec(),
                write_sym("dir/.."),
            ),
        ]);

        let sig = Signature::new("Test", "t@example.com", Timestamp::new(1000, 0));
        let commit = Commit::new(root_tree, vec![], sig.clone(), sig, vec![], "init\n");
        let commit_oid = repo
            .odb()
            .write(ObjectKind::Commit, &commit.serialize())
            .unwrap();
        let head_ref = RefName::new("refs/heads/main").unwrap();
        repo.refs().update(&head_ref, &commit_oid, None, None).unwrap();

        let query = "\
HEAD:broken\n\
HEAD:dir/parent-link/nope\n\
HEAD:dir/link-dir/nope\n\
HEAD:dir/subdir/out-of-repo\n\
HEAD:dir/subdir/out-of-repo-trailing\n\
HEAD:loop1\n\
HEAD:up-down\n";
        let mut out = Vec::new();
        cat_file_with_io(
            &opts,
            &s(&["--batch-check", "--follow-symlinks"]),
            Cursor::new(query.as_bytes()),
            &mut out,
        )
        .unwrap();
        let got = String::from_utf8(out).unwrap();
        let root_tree_size = repo.odb().read_header(&root_tree).unwrap().unwrap().1;
        let expected = format!(
            "dangling 11\nHEAD:broken\n\
             notdir 25\nHEAD:dir/parent-link/nope\n\
             dangling 22\nHEAD:dir/link-dir/nope\n\
             symlink 15\n../great-escape\n\
             symlink 3\n../\n\
             loop 10\nHEAD:loop1\n\
             {} tree {}\n",
            root_tree, root_tree_size
        );
        assert_eq!(got, expected);
    }

    #[test]
    fn replace_command_and_cat_file_replace_integration() {
        let tr = TempRepo::new("replace");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();

        let orig = repo.odb().write(ObjectKind::Blob, b"original").unwrap();
        let fake = repo
            .odb()
            .write(ObjectKind::Blob, b"replacement payload")
            .unwrap();

        // Create replacement ref via `git replace`.
        let mut rep_out = Vec::new();
        replace_with_io(&opts, &s(&[&orig.to_hex(), &fake.to_hex()]), &mut rep_out).unwrap();

        // List short and long.
        let mut list_out = Vec::new();
        replace_with_io(&opts, &s(&["-l", "--format=medium"]), &mut list_out).unwrap();
        assert_eq!(
            String::from_utf8(list_out).unwrap(),
            format!("{} -> {}\n", orig, fake)
        );

        // `cat-file --batch` and `--batch-check` report `orig` OID with `fake` size/content.
        let mut batch_out = Vec::new();
        let input = format!("{}\n", orig);
        cat_file_with_io(
            &opts,
            &s(&["--batch"]),
            Cursor::new(input.as_bytes()),
            &mut batch_out,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(batch_out).unwrap(),
            format!("{} blob 19\nreplacement payload\n", orig)
        );

        // `--no-replace-objects` ignores replacement.
        let mut no_rep_opts = opts.clone();
        no_rep_opts.no_replace_objects = true;
        let mut s_out = Vec::new();
        cat_file_with_io(
            &no_rep_opts,
            &s(&["-s", &orig.to_hex()]),
            Cursor::new(b""),
            &mut s_out,
        )
        .unwrap();
        assert_eq!(String::from_utf8(s_out).unwrap(), "8\n");

        // `--batch-all-objects --batch-check` ignores replacement.
        let mut all_out = Vec::new();
        cat_file_with_io(
            &opts,
            &s(&["--batch-all-objects", "--batch-check"]),
            Cursor::new(b""),
            &mut all_out,
        )
        .unwrap();
        let all_str = String::from_utf8(all_out).unwrap();
        assert!(all_str.contains(&format!("{} blob 8\n", orig)));

        // Delete replacement ref.
        let mut del_out = Vec::new();
        replace_with_io(&opts, &s(&["-d", &orig.to_hex()]), &mut del_out).unwrap();
        assert_eq!(
            String::from_utf8(del_out).unwrap(),
            format!("Deleted replace ref '{}'\n", orig)
        );
    }

    #[test]
    fn cat_file_usage_deltabase_and_large_pack_bounded_lookup() {
        let tr = TempRepo::new("cf_pack");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();

        for bad in [
            &["-t", "-s"][..],
            &["--batch", "-p"][..],
            &["--batch-check", "-e"][..],
        ] {
            let mut sink = Vec::new();
            let err = cat_file_with_io(&opts, &s(bad), Cursor::new(b""), &mut sink).unwrap_err();
            assert_eq!(err.code, 129, "expected usage 129 for {:?}", bad);
        }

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
        cat_file_with_io(
            &opts,
            &s(&["-p", &target_oid.to_hex()]),
            Cursor::new(b""),
            &mut out,
        )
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
        let zero = "0".repeat(40);
        assert!(
            (db_lines[0] == zero && db_lines[1] == base_oid.to_hex())
                || (db_lines[1] == zero && db_lines[0] == derived_oid.to_hex()),
            "expected one delta base pair, got {:?}",
            db_lines
        );
    }
}
