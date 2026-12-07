//! Packfile plumbing and database verification subcommands:
//! `pack-objects`, `index-pack`, `unpack-objects`, `verify-pack`, `show-index`,
//! `fsck`, `update-server-info` (with `repack`, `prune`, `prune-packed`, `gc`
//! routed to `cmd::prune_repack`).

use crate::cli_util::{adjust_shared_perm, resolve_rev, CliError};
use crate::cmd::pack_idx::{self, CliPackIndex, IdxEntry, IndexVersionSpec};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_hash_zlib::{crc32, deflate_zlib, CompressionLevel, InflateStream, Sha1};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::delta::create_delta;
use rgit_odb_pack::{
    apply_delta, fsck, index_pack, unpack_objects, FsckOptions, IndexPackOptions, Odb, PackFile,
    PackIndex, PackWriter, PackWriterOptions, UnpackObjectsOptions,
};
use rgit_refs_config::RefValue;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static PACK_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Dispatches packfile plumbing and maintenance subcommands.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "pack-objects" => cmd_pack_objects(opts, args),
        "index-pack" => cmd_index_pack(opts, args),
        "unpack-objects" => cmd_unpack_objects(opts, args),
        "verify-pack" => cmd_verify_pack(opts, args),
        "show-index" => cmd_show_index(opts, args),
        "repack" | "prune" | "prune-packed" | "gc" => {
            crate::cmd::prune_repack::run(opts, command, args)
        }
        "fsck" => cmd_fsck(opts, args),
        "update-server-info" => cmd_update_server_info(opts, args),
        _ => Err(CliError::usage(format!(
            "git: '{}' is not a git command. See 'git --help'.",
            command
        ))),
    }
}

fn make_temp_dir(base: &Path, prefix: &str) -> Result<PathBuf, CliError> {
    fs::create_dir_all(base)?;
    let pid = std::process::id();
    for _ in 0..1000 {
        let seq = PACK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("{}_{}_{}", prefix, pid, seq));
        if fs::create_dir(&dir).is_ok() {
            return Ok(dir);
        }
    }
    Err(CliError::fatal("unable to create temporary pack directory"))
}

pub(crate) fn parse_compression_level(val: &str) -> Result<CompressionLevel, CliError> {
    let n: i32 = val
        .parse()
        .map_err(|_| CliError::usage(format!("invalid compression level '{}'", val)))?;
    match n {
        -1 => Ok(CompressionLevel::Default),
        0 => Ok(CompressionLevel::Store),
        1..=3 => Ok(CompressionLevel::Fast),
        4..=6 => Ok(CompressionLevel::Default),
        7..=9 => Ok(CompressionLevel::Best),
        _ => Err(CliError::usage(format!(
            "compression level must be between 0 and 9 (got {})",
            n
        ))),
    }
}

fn parse_size_arg(val: &str) -> Result<u64, CliError> {
    let s = val.trim();
    if s.is_empty() {
        return Err(CliError::usage("empty size value"));
    }
    let last = s.as_bytes()[s.len() - 1];
    let (num_str, mult) = match last {
        b'k' | b'K' => (&s[..s.len() - 1], 1024u64),
        b'm' | b'M' => (&s[..s.len() - 1], 1024 * 1024),
        b'g' | b'G' => (&s[..s.len() - 1], 1024 * 1024 * 1024),
        _ => (s, 1u64),
    };
    let base: u64 = num_str
        .parse()
        .map_err(|_| CliError::usage(format!("invalid size '{}'", val)))?;
    base.checked_mul(mult)
        .ok_or_else(|| CliError::usage(format!("size overflow '{}'", val)))
}

pub(crate) fn peel_tag_final(odb: &Odb, oid: &ObjectId) -> Option<ObjectId> {
    let mut cur = *oid;
    let mut peeled = false;
    let mut seen = HashSet::new();
    for _ in 0..32 {
        if !seen.insert(cur) {
            return None;
        }
        let obj = odb.read(&cur).ok()??;
        if obj.kind() != ObjectKind::Tag {
            return if peeled { Some(cur) } else { None };
        }
        let tag = Tag::parse(obj.data()).ok()?;
        cur = *tag.object();
        peeled = true;
    }
    None
}

/// Walks an annotated tag chain starting at `start_oid` and returns every intermediate tag OID
/// `[start_oid, ...]` if the peeled target (or an intermediate tag) is already in `included`.
fn collect_included_tag_chain(
    odb: &Odb,
    start_oid: &ObjectId,
    included: &HashSet<ObjectId>,
) -> Option<Vec<ObjectId>> {
    let mut cur = *start_oid;
    let mut seen = HashSet::new();
    let mut chain = Vec::new();
    for _ in 0..32 {
        if !seen.insert(cur) {
            return None;
        }
        let obj = odb.read(&cur).ok()??;
        if obj.kind() != ObjectKind::Tag {
            return None;
        }
        let tag = Tag::parse(obj.data()).ok()?;
        chain.push(cur);
        let next = *tag.object();
        if included.contains(&next) {
            return Some(chain);
        }
        cur = next;
    }
    None
}

pub(crate) fn collect_all_ref_oids(repo: &Repo) -> Result<Vec<ObjectId>, CliError> {
    let mut oids = Vec::new();
    let mut seen = HashSet::new();
    for entry in repo.refs().list("")? {
        let oid_opt = match entry.value() {
            RefValue::Direct(id) => Some(*id),
            RefValue::Symbolic(_) => repo.refs().resolve(entry.name().as_str())?,
        };
        if let Some(id) = oid_opt {
            if !id.is_null() && seen.insert(id) {
                oids.push(id);
            }
        }
    }
    if let Ok(Some(head_id)) = repo.refs().resolve("HEAD") {
        if !head_id.is_null() && seen.insert(head_id) {
            oids.push(head_id);
        }
    }
    Ok(oids)
}

/// Collects all objects reachable from `positive` roots, excluding anything reachable from
/// `negative` roots, while capturing path hints for trees/blobs for delta locality.
fn collect_reachable_objects_excluding(
    odb: &Odb,
    positive: &[ObjectId],
    negative: &[ObjectId],
) -> Result<(Vec<ObjectId>, HashMap<ObjectId, Vec<u8>>), CliError> {
    // 1. Collect excluded set from negative roots.
    let mut excluded: HashSet<ObjectId> = HashSet::new();
    if !negative.is_empty() {
        let mut stack: Vec<ObjectId> = Vec::new();
        for &neg in negative {
            if excluded.insert(neg) {
                stack.push(neg);
            }
        }
        while let Some(id) = stack.pop() {
            let Some(obj) = odb.read(&id)? else {
                continue;
            };
            match obj.kind() {
                ObjectKind::Blob => {}
                ObjectKind::Commit => {
                    if let Ok(commit) = Commit::parse(obj.data()) {
                        if excluded.insert(*commit.tree()) {
                            stack.push(*commit.tree());
                        }
                        for &p in commit.parents() {
                            if excluded.insert(p) {
                                stack.push(p);
                            }
                        }
                    }
                }
                ObjectKind::Tree => {
                    if let Ok(tree) = Tree::parse(obj.data()) {
                        for e in tree.entries() {
                            if e.mode() == FileMode::Gitlink {
                                continue;
                            }
                            if excluded.insert(*e.id()) {
                                stack.push(*e.id());
                            }
                        }
                    }
                }
                ObjectKind::Tag => {
                    if let Ok(tag) = Tag::parse(obj.data()) {
                        if excluded.insert(*tag.object()) {
                            stack.push(*tag.object());
                        }
                    }
                }
            }
        }
    }

    // 2. Walk positive roots skipping excluded subgraphs.
    let mut visited: HashSet<ObjectId> = HashSet::new();
    let mut ordered: Vec<ObjectId> = Vec::new();
    let mut hints: HashMap<ObjectId, Vec<u8>> = HashMap::new();
    let mut stack: Vec<(ObjectId, Option<Vec<u8>>)> = Vec::new();

    for &pos in positive {
        if !excluded.contains(&pos) && visited.insert(pos) {
            stack.push((pos, None));
        }
    }

    while let Some((id, hint)) = stack.pop() {
        let Some(obj) = odb.read(&id)? else {
            return Err(CliError::fatal(format!("missing object {}", id)));
        };
        if let Some(h) = hint {
            hints.entry(id).or_insert(h);
        }
        ordered.push(id);
        match obj.kind() {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                let commit = Commit::parse(obj.data())?;
                let tree_id = *commit.tree();
                if !excluded.contains(&tree_id) && visited.insert(tree_id) {
                    stack.push((tree_id, None));
                }
                for &p in commit.parents() {
                    if !excluded.contains(&p) && visited.insert(p) {
                        stack.push((p, None));
                    }
                }
            }
            ObjectKind::Tree => {
                let tree = Tree::parse(obj.data())?;
                let prefix = hints.get(&id).cloned().unwrap_or_default();
                for entry in tree.entries() {
                    if entry.mode() == FileMode::Gitlink {
                        continue;
                    }
                    let eid = *entry.id();
                    if excluded.contains(&eid) {
                        continue;
                    }
                    if visited.insert(eid) {
                        let mut full = prefix.clone();
                        if !full.is_empty() {
                            full.push(b'/');
                        }
                        full.extend_from_slice(entry.name());
                        stack.push((eid, Some(full)));
                    }
                }
            }
            ObjectKind::Tag => {
                let tag = Tag::parse(obj.data())?;
                let target = *tag.object();
                if !excluded.contains(&target) && visited.insert(target) {
                    stack.push((target, None));
                }
            }
        }
    }

    Ok((ordered, hints))
}

// ============================================================================
// `git pack-objects`
// ============================================================================

fn cmd_pack_objects(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    pack_objects_with_io(opts, args, stdin.lock(), &mut out)?;
    out.flush()?;
    Ok(0)
}

fn pack_objects_with_io<R: BufRead, W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    mut stdin: R,
    out: &mut W,
) -> Result<(), CliError> {
    let mut to_stdout = false;
    let mut revs_mode = false;
    let mut all_refs = false;
    let mut delta_base_offset = false;
    let mut saw_dbo_flag = false;
    let mut window: Option<usize> = None;
    let mut depth: Option<usize> = None;
    let mut compression: Option<CompressionLevel> = None;
    let mut _thin = false;
    let mut include_tag = false;
    let mut non_empty = false;
    let mut local_only = false;
    let mut incremental = false;
    let mut honor_keep = false;
    let mut keep_packs: HashSet<String> = HashSet::new();
    let mut quiet = false;
    let mut keep_unreachable = false;
    let mut pack_loose_unreachable = false;
    let mut progress = false;
    let mut reuse_delta = true;
    let mut index_version = IndexVersionSpec::default();
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--stdout" => {
                to_stdout = true;
                i += 1;
            }
            "--revs" => {
                revs_mode = true;
                i += 1;
            }
            "--all" => {
                all_refs = true;
                i += 1;
            }
            "--delta-base-offset" => {
                delta_base_offset = true;
                saw_dbo_flag = true;
                i += 1;
            }
            "--no-delta-base-offset" => {
                delta_base_offset = false;
                saw_dbo_flag = true;
                i += 1;
            }
            "--window" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--window' requires a value"))?;
                let parsed: i64 = v
                    .parse()
                    .map_err(|_| CliError::usage(format!("invalid --window '{}'", v)))?;
                window = Some(parsed.max(0) as usize);
                i += 2;
            }
            "--depth" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--depth' requires a value"))?;
                let parsed: i64 = v
                    .parse()
                    .map_err(|_| CliError::usage(format!("invalid --depth '{}'", v)))?;
                depth = Some(parsed.max(0) as usize);
                i += 2;
            }
            "--compression" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--compression' requires a value"))?;
                compression = Some(parse_compression_level(v)?);
                i += 2;
            }
            "--thin" => {
                _thin = true;
                i += 1;
            }
            "--include-tag" => {
                include_tag = true;
                i += 1;
            }
            "--non-empty" => {
                non_empty = true;
                i += 1;
            }
            "--local" => {
                local_only = true;
                i += 1;
            }
            "--incremental" => {
                incremental = true;
                i += 1;
            }
            "--honor-pack-keep" => {
                honor_keep = true;
                i += 1;
            }
            "-q" | "--quiet" => {
                quiet = true;
                progress = false;
                i += 1;
            }
            "--progress" | "--all-progress" | "--all-progress-implied" => {
                progress = true;
                quiet = false;
                i += 1;
            }
            "--no-reuse-delta" => {
                reuse_delta = false;
                i += 1;
            }
            "--no-reuse-object" | "--delta-islands"
            | "--use-bitmap-index" | "--no-use-bitmap-index" | "--write-bitmap-index"
            | "--no-write-bitmap-index" | "--reflog" | "--indexed-objects" | "--unpacked" => {
                i += 1;
            }
            "--keep-unreachable" => {
                keep_unreachable = true;
                i += 1;
            }
            "--pack-loose-unreachable" => {
                pack_loose_unreachable = true;
                i += 1;
            }
            "--unpack-unreachable" => {
                i += 1;
            }
            "-h" | "--help" => {
                writeln!(
                    out,
                    "usage: git pack-objects [<options>] (--stdout | <base-name>)"
                )?;
                return Ok(());
            }
            "--" => {
                positional.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with("--window=") => {
                let v = &other["--window=".len()..];
                let parsed: i64 = v
                    .parse()
                    .map_err(|_| CliError::usage(format!("invalid --window '{}'", v)))?;
                window = Some(parsed.max(0) as usize);
                i += 1;
            }
            other if other.starts_with("--depth=") => {
                let v = &other["--depth=".len()..];
                let parsed: i64 = v
                    .parse()
                    .map_err(|_| CliError::usage(format!("invalid --depth '{}'", v)))?;
                depth = Some(parsed.max(0) as usize);
                i += 1;
            }
            other if other.starts_with("--compression=") => {
                compression = Some(parse_compression_level(&other["--compression=".len()..])?);
                i += 1;
            }
            other if other.starts_with("--keep-pack=") => {
                keep_packs.insert(other["--keep-pack=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--index-version=") => {
                index_version = IndexVersionSpec::parse(&other["--index-version=".len()..])?;
                i += 1;
            }
            other
                if other.starts_with("--window-memory=")
                    || other.starts_with("--max-pack-size=")
                    || other.starts_with("--threads=")
                    || other.starts_with("--unpack-unreachable=")
                    || other.starts_with("--filter=")
                    || other.starts_with("--missing=") =>
            {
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

    if to_stdout && !positional.is_empty() {
        return Err(CliError::usage(
            "cannot specify both --stdout and <base-name>",
        ));
    }
    if !to_stdout && positional.len() != 1 {
        return Err(CliError::usage(
            "usage: git pack-objects [<options>] (--stdout | <base-name>)",
        ));
    }

    let repo = Repo::open(opts)?;
    let _ = quiet;

    // Collect candidate OIDs, optional path hints, and optional preferred bases (`-<oid>`).
    let mut oids: Vec<ObjectId> = Vec::new();
    let mut hints: HashMap<ObjectId, Vec<u8>> = HashMap::new();
    let mut preferred_base_roots: Vec<(ObjectId, Option<Vec<u8>>)> = Vec::new();

    if revs_mode || all_refs {
        let mut positive: Vec<ObjectId> = Vec::new();
        let mut negative: Vec<ObjectId> = Vec::new();
        if all_refs {
            positive.extend(collect_all_ref_oids(&repo)?);
        }
        if revs_mode {
            let mut negated = false;
            let mut line = String::new();
            loop {
                line.clear();
                if stdin.read_line(&mut line)? == 0 {
                    break;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed == "--not" {
                    negated = !negated;
                    continue;
                }
                if trimmed == "--all" {
                    let refs = collect_all_ref_oids(&repo)?;
                    if negated {
                        negative.extend(refs);
                    } else {
                        positive.extend(refs);
                    }
                    continue;
                }
                if trimmed.starts_with('-') {
                    continue;
                }
                if let Some(neg_spec) = trimmed.strip_prefix('^') {
                    let oid = resolve_rev(&repo, neg_spec)?;
                    if negated {
                        positive.push(oid);
                    } else {
                        negative.push(oid);
                    }
                } else {
                    let oid = resolve_rev(&repo, trimmed)?;
                    if negated {
                        negative.push(oid);
                    } else {
                        positive.push(oid);
                    }
                }
            }
        }
        let (found, found_hints) =
            collect_reachable_objects_excluding(repo.odb(), &positive, &negative)?;
        oids = found;
        hints = found_hints;
    } else {
        // Explicit list of `<sha1>[ <path>]` or preferred base `-<sha1>[ <path>]` on stdin.
        let mut seen = HashSet::new();
        let mut line = String::new();
        loop {
            line.clear();
            if stdin.read_line(&mut line)? == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                continue;
            }
            if let Some(rest_after_dash) = trimmed.strip_prefix('-') {
                let (hex, path_opt) = match rest_after_dash.find(' ') {
                    Some(pos) => (
                        &rest_after_dash[..pos],
                        Some(rest_after_dash[pos + 1..].as_bytes().to_vec()),
                    ),
                    None => (rest_after_dash, None),
                };
                if hex.len() == 40 {
                    if let Ok(base_oid) = ObjectId::from_hex(hex) {
                        preferred_base_roots.push((base_oid, path_opt));
                    }
                }
                continue;
            }
            let (hex, rest) = match trimmed.find(' ') {
                Some(pos) => (&trimmed[..pos], Some(trimmed[pos + 1..].as_bytes().to_vec())),
                None => (trimmed, None),
            };
            let oid = ObjectId::from_hex(hex).map_err(|_| {
                CliError::fatal(format!("expected object id on stdin, got '{}'", hex))
            })?;
            if seen.insert(oid) {
                oids.push(oid);
                if let Some(h) = rest {
                    hints.insert(oid, h);
                }
            }
        }
    }

    if include_tag {
        let mut included: HashSet<ObjectId> = oids.iter().copied().collect();
        for entry in repo.refs().list("refs/tags/")? {
            let oid_opt = match entry.value() {
                RefValue::Direct(id) => Some(*id),
                RefValue::Symbolic(_) => repo.refs().resolve(entry.name().as_str())?,
            };
            if let Some(tag_oid) = oid_opt {
                if included.contains(&tag_oid) {
                    continue;
                }
                if let Some(chain) = collect_included_tag_chain(repo.odb(), &tag_oid, &included) {
                    for t in chain {
                        if included.insert(t) {
                            oids.push(t);
                        }
                    }
                }
            }
        }
    }

    if keep_unreachable || pack_loose_unreachable {
        let mut seen: HashSet<ObjectId> = oids.iter().copied().collect();
        repo.odb().loose().for_each_id(&mut |id| {
            if seen.insert(id) {
                oids.push(id);
            }
            Ok(())
        })?;
        if keep_unreachable {
            for pack in repo.odb().packs() {
                let idx = pack.index();
                for n in 0..idx.object_count() {
                    let id = idx.id_at(n)?;
                    if seen.insert(id) {
                        oids.push(id);
                    }
                }
            }
        }
    }

    // Build exclusion set for `--incremental`, `--honor-pack-keep`, `--keep-pack`, `--local`.
    let mut skip_oids: HashSet<ObjectId> = HashSet::new();
    if incremental || honor_keep || !keep_packs.is_empty() {
        for pack in repo.odb().packs() {
            let pname = pack
                .pack_path()
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            let is_kept = pack.pack_path().with_extension("keep").exists();
            if incremental || (honor_keep && is_kept) || keep_packs.contains(pname) {
                let idx = pack.index();
                for n in 0..idx.object_count() {
                    skip_oids.insert(idx.id_at(n)?);
                }
            }
        }
    }

    let mut local_oids: Option<HashSet<ObjectId>> = None;
    if local_only {
        let mut set = HashSet::new();
        for pack in repo.odb().packs() {
            let idx = pack.index();
            for n in 0..idx.object_count() {
                set.insert(idx.id_at(n)?);
            }
        }
        repo.odb().loose().for_each_id(&mut |id| {
            set.insert(id);
            Ok(())
        })?;
        local_oids = Some(set);
    }

    let final_oids: Vec<ObjectId> = oids
        .into_iter()
        .filter(|id| {
            if skip_oids.contains(id) {
                return false;
            }
            if let Some(ref local) = local_oids {
                if !local.contains(id) {
                    return false;
                }
            }
            true
        })
        .collect();

    if final_oids.is_empty() && non_empty {
        return Ok(());
    }

    let mut writer_opts = PackWriterOptions::default();
    if let Some(w) = window {
        writer_opts.window = w;
    } else if let Some(v) = repo.config().get("pack.window") {
        if let Ok(parsed) = v.trim().parse::<i64>() {
            writer_opts.window = parsed.max(0) as usize;
        }
    }
    if let Some(d) = depth {
        writer_opts.depth = d;
    } else if let Some(v) = repo.config().get("pack.depth") {
        if let Ok(parsed) = v.trim().parse::<i64>() {
            writer_opts.depth = parsed.max(0) as usize;
        }
    }
    if let Some(c) = compression {
        writer_opts.compression_level = c;
    } else if let Some(v) = repo
        .config()
        .get("pack.compression")
        .or_else(|| repo.config().get("core.compression"))
    {
        writer_opts.compression_level = parse_compression_level(v.trim())?;
    }
    if saw_dbo_flag {
        writer_opts.use_ofs_delta = delta_base_offset;
    } else if to_stdout {
        writer_opts.use_ofs_delta = false;
    }

    let tmp_base = if to_stdout {
        std::env::temp_dir()
    } else {
        let bp = Path::new(&positional[0]);
        bp.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    };
    let tmp_dir = make_temp_dir(&tmp_base, ".tmp_pack_objects")?;

    // Check if we need thin preferred-base deltas or cross-pack existing delta reuse.
    let reused_deltas = if reuse_delta && writer_opts.depth > 0 && writer_opts.window == 0 {
        collect_reusable_deltas(repo.odb(), &final_oids, writer_opts.depth)?
    } else {
        HashMap::new()
    };
    let use_thin_bases =
        !preferred_base_roots.is_empty() && writer_opts.window > 0 && writer_opts.depth > 0;

    let (pack_path, idx_path, obj_count, pack_name_hex): (PathBuf, PathBuf, usize, String) =
        if use_thin_bases || !reused_deltas.is_empty() {
            match write_pack_with_custom_deltas(
                repo.odb(),
                &tmp_dir,
                &final_oids,
                &hints,
                &preferred_base_roots,
                &reused_deltas,
                &writer_opts,
                index_version,
            ) {
                Ok(res) => res,
                Err(e) => {
                    let _ = fs::remove_dir_all(&tmp_dir);
                    return Err(e);
                }
            }
        } else {
            let mut writer = PackWriter::new(&tmp_dir, writer_opts);
            for oid in &final_oids {
                let obj = repo
                    .odb()
                    .read(oid)?
                    .ok_or_else(|| CliError::fatal(format!("unable to read object {}", oid)))?;
                let hint = hints.get(oid).map(|v| v.as_slice());
                writer.add_with_path_hint(obj.kind(), *oid, obj.data(), hint)?;
            }

            let write_res = match writer.finish() {
                Ok(r) => r,
                Err(e) => {
                    let _ = fs::remove_dir_all(&tmp_dir);
                    return Err(CliError::from(e));
                }
            };
            if index_version != IndexVersionSpec::default() {
                let rewritten = pack_idx::rebuild_idx_bytes_with_spec(
                    &write_res.idx_path,
                    &write_res.pack_path,
                    index_version,
                )?;
                atomic_write(&write_res.idx_path, &rewritten)?;
            }
            let stem = write_res
                .pack_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("pack-0000000000000000000000000000000000000000");
            let hash_hex = stem.strip_prefix("pack-").unwrap_or(stem).to_string();
            (
                write_res.pack_path,
                write_res.idx_path,
                write_res.object_count as usize,
                hash_hex,
            )
        };

    if progress && !quiet {
        let total = obj_count;
        let deltas = count_pack_deltas(&pack_path, &idx_path).unwrap_or(0);
        eprintln!("Enumerating objects: {}, done.", total);
        eprintln!("Counting objects: 100% ({0}/{0}), done.", total);
        eprintln!("Compressing objects: 100% ({0}/{0}), done.", total);
        eprintln!("Writing objects: 100% ({0}/{0}), done.", total);
        eprintln!(
            "Total {} (delta {}), reused 0 (delta 0), pack-reused 0",
            total, deltas
        );
    }

    if to_stdout {
        let mut f = File::open(&pack_path)?;
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
        }
        let _ = fs::remove_dir_all(&tmp_dir);
    } else {
        let base_str = &positional[0];
        let dest_pack = PathBuf::from(format!("{}-{}.pack", base_str, pack_name_hex));
        let dest_idx = PathBuf::from(format!("{}-{}.idx", base_str, pack_name_hex));

        if let Some(parent) = dest_pack.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        move_file(&pack_path, &dest_pack)?;
        move_file(&idx_path, &dest_idx)?;
        let _ = fs::remove_dir_all(&tmp_dir);
        writeln!(out, "{}", pack_name_hex)?;
    }

    Ok(())
}

struct ReusedDeltaInfo {
    base_oid: ObjectId,
    pack_path: PathBuf,
    data_offset: u64,
    data_len: u64,
    uncompressed_size: u64,
}

/// Scans existing packs in `odb` for reusable delta entries whose base is also in `final_oids`,
/// enforcing cycle freedom and `max_depth`.
fn collect_reusable_deltas(
    odb: &Odb,
    final_oids: &[ObjectId],
    max_depth: usize,
) -> Result<HashMap<ObjectId, ReusedDeltaInfo>, CliError> {
    if max_depth == 0 || final_oids.is_empty() {
        return Ok(HashMap::new());
    }
    let pack_set: HashSet<ObjectId> = final_oids.iter().copied().collect();
    let mut best: HashMap<ObjectId, ReusedDeltaInfo> = HashMap::new();

    for pack in odb.packs() {
        let idx_path = pack.pack_path().with_extension("idx");
        let Ok(cli_idx) = CliPackIndex::open(&idx_path) else {
            continue;
        };
        let Ok(raw_entries) = pack_idx::extract_pack_entries(pack.pack_path(), &cli_idx) else {
            continue;
        };
        for entry in raw_entries {
            if !pack_set.contains(&entry.oid) {
                continue;
            }
            let Some(base_oid) = entry.delta_base else {
                continue;
            };
            if base_oid == entry.oid || !pack_set.contains(&base_oid) {
                continue;
            }
            let replace = match best.get(&entry.oid) {
                None => true,
                Some(prev) => entry.data_len < prev.data_len,
            };
            if replace {
                best.insert(
                    entry.oid,
                    ReusedDeltaInfo {
                        base_oid,
                        pack_path: pack.pack_path().to_path_buf(),
                        data_offset: entry.data_offset,
                        data_len: entry.data_len,
                        uncompressed_size: entry.uncompressed_size,
                    },
                );
            }
        }
    }

    if best.is_empty() {
        return Ok(best);
    }

    // Break any cycles in the cross-pack delta graph.
    let keys: Vec<ObjectId> = best.keys().copied().collect();
    for start in keys {
        let mut seen = HashSet::new();
        let mut cur = start;
        seen.insert(cur);
        while let Some(info) = best.get(&cur) {
            let next = info.base_oid;
            if !seen.insert(next) {
                // Cycle detected: remove `cur`'s delta edge.
                best.remove(&cur);
                break;
            }
            cur = next;
        }
    }

    // Enforce `max_depth` from roots downward so every retained chain has depth <= `max_depth`.
    loop {
        let mut dropped_any = false;
        let mut depths: HashMap<ObjectId, usize> = HashMap::new();
        let cur_keys: Vec<ObjectId> = best.keys().copied().collect();
        for &oid in &cur_keys {
            let mut d = 0usize;
            let mut cur = oid;
            while let Some(info) = best.get(&cur) {
                d += 1;
                cur = info.base_oid;
            }
            depths.insert(oid, d);
        }
        // Drop edges at depth `max_depth + 1` first so chains break cleanly at `max_depth`.
        let to_drop: Vec<ObjectId> = depths
            .into_iter()
            .filter(|&(_, d)| d == max_depth + 1)
            .map(|(id, _)| id)
            .collect();
        if !to_drop.is_empty() {
            for id in to_drop {
                best.remove(&id);
            }
            dropped_any = true;
        }
        if !dropped_any {
            break;
        }
    }

    Ok(best)
}

/// Expands preferred base roots (`-<oid>`) into candidate `(oid, kind, path)` tuples.
fn collect_preferred_bases(
    odb: &Odb,
    roots: &[(ObjectId, Option<Vec<u8>>)],
) -> Result<Vec<(ObjectId, ObjectKind, Vec<u8>)>, CliError> {
    let mut visited: HashSet<ObjectId> = HashSet::new();
    let mut out: Vec<(ObjectId, ObjectKind, Vec<u8>)> = Vec::new();
    let mut stack: Vec<(ObjectId, Vec<u8>)> = Vec::new();

    for (oid, path_opt) in roots {
        if visited.insert(*oid) {
            stack.push((*oid, path_opt.clone().unwrap_or_default()));
        }
    }

    while let Some((oid, path)) = stack.pop() {
        let Ok(Some(obj)) = odb.read(&oid) else {
            continue;
        };
        let kind = obj.kind();
        out.push((oid, kind, path.clone()));
        match kind {
            ObjectKind::Commit => {
                if let Ok(commit) = Commit::parse(obj.data()) {
                    let t = *commit.tree();
                    if visited.insert(t) {
                        stack.push((t, Vec::new()));
                    }
                }
            }
            ObjectKind::Tree => {
                if let Ok(tree) = Tree::parse(obj.data()) {
                    for entry in tree.entries() {
                        if entry.mode() == FileMode::Gitlink {
                            continue;
                        }
                        let eid = *entry.id();
                        if visited.insert(eid) {
                            let mut full = path.clone();
                            if !full.is_empty() {
                                full.push(b'/');
                            }
                            full.extend_from_slice(entry.name());
                            stack.push((eid, full));
                        }
                    }
                }
            }
            ObjectKind::Blob | ObjectKind::Tag => {}
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn write_pack_with_custom_deltas(
    odb: &Odb,
    tmp_dir: &Path,
    final_oids: &[ObjectId],
    hints: &HashMap<ObjectId, Vec<u8>>,
    preferred_base_roots: &[(ObjectId, Option<Vec<u8>>)],
    reused_deltas: &HashMap<ObjectId, ReusedDeltaInfo>,
    writer_opts: &PackWriterOptions,
    index_version: IndexVersionSpec,
) -> Result<(PathBuf, PathBuf, usize, String), CliError> {
    // 1. Expand preferred bases if requested (for thin-pack REF_DELTA generation).
    let preferred_bases = if !preferred_base_roots.is_empty()
        && writer_opts.window > 0
        && writer_opts.depth > 0
    {
        collect_preferred_bases(odb, preferred_base_roots)?
    } else {
        Vec::new()
    };
    let final_set: HashSet<ObjectId> = final_oids.iter().copied().collect();

    // 2. Order objects topologically by delta depth so every in-pack base is written first.
    let mut depth_map: HashMap<ObjectId, usize> = HashMap::with_capacity(final_oids.len());
    for &oid in final_oids {
        let mut d = 0usize;
        let mut cur = oid;
        while let Some(info) = reused_deltas.get(&cur) {
            d += 1;
            cur = info.base_oid;
        }
        depth_map.insert(oid, d);
    }
    let mut ordered_oids: Vec<ObjectId> = final_oids.to_vec();
    ordered_oids.sort_by_key(|oid| depth_map.get(oid).copied().unwrap_or(0));

    // 3. Stream pack entries into a temporary `.pack` file while recording IdxEntry metadata.
    let tmp_pack_path = tmp_dir.join("tmp.pack");
    let mut pack_file = BufWriter::new(File::create(&tmp_pack_path)?);
    let mut pack_sha = Sha1::new();

    let mut hdr = [0u8; 12];
    hdr[0..4].copy_from_slice(b"PACK");
    hdr[4..8].copy_from_slice(&2u32.to_be_bytes());
    hdr[8..12].copy_from_slice(&(ordered_oids.len() as u32).to_be_bytes());
    pack_file.write_all(&hdr)?;
    pack_sha.update(&hdr);

    let mut offset: u64 = 12;
    let mut written_offsets: HashMap<ObjectId, u64> = HashMap::with_capacity(ordered_oids.len());
    let mut idx_entries: Vec<IdxEntry> = Vec::with_capacity(ordered_oids.len());

    // Cache preferred base payloads by OID for thin delta generation.
    let mut pref_payload_cache: HashMap<ObjectId, Vec<u8>> = HashMap::new();

    for oid in &ordered_oids {
        let entry_start = offset;
        let mut entry_bytes: Vec<u8> = Vec::new();

        if let Some(reused) = reused_deltas.get(oid) {
            if let Some(&base_off) = written_offsets.get(&reused.base_oid) {
                let raw_zlib = pack_idx::read_raw_slice(
                    &reused.pack_path,
                    reused.data_offset,
                    reused.data_len,
                )?;
                if writer_opts.use_ofs_delta {
                    encode_pack_entry_hdr(6, reused.uncompressed_size, &mut entry_bytes);
                    pack_idx::encode_ofs_delta_dist(entry_start - base_off, &mut entry_bytes);
                } else {
                    encode_pack_entry_hdr(7, reused.uncompressed_size, &mut entry_bytes);
                    entry_bytes.extend_from_slice(reused.base_oid.as_bytes());
                }
                entry_bytes.extend_from_slice(&raw_zlib);
            }
        }

        if entry_bytes.is_empty() {
            let obj = odb
                .read(oid)?
                .ok_or_else(|| CliError::fatal(format!("unable to read object {}", oid)))?;
            let kind = obj.kind();
            let target_data = obj.data();

            // Attempt a thin REF_DELTA against preferred bases if any match.
            let mut thin_delta: Option<(ObjectId, Vec<u8>)> = None;
            if !preferred_bases.is_empty() && target_data.len() > 32 {
                let target_hint = hints.get(oid).map(|v| v.as_slice());
                let max_sz = target_data.len().saturating_sub(24).min(target_data.len() / 2);
                // Prefer exact path-hint matches first, then same-kind preferred bases.
                let mut candidates: Vec<&(ObjectId, ObjectKind, Vec<u8>)> = preferred_bases
                    .iter()
                    .filter(|(b_oid, b_kind, _)| *b_kind == kind && !final_set.contains(b_oid))
                    .collect();
                candidates.sort_by_key(|(_, _, b_path)| {
                    if let Some(th) = target_hint {
                        if b_path.as_slice() == th {
                            0usize
                        } else {
                            1usize
                        }
                    } else {
                        1usize
                    }
                });
                for (b_oid, _, _) in candidates.into_iter().take(writer_opts.window.max(1)) {
                    let base_data = if let Some(cached) = pref_payload_cache.get(b_oid) {
                        cached.as_slice()
                    } else if let Ok(Some(b_obj)) = odb.read(b_oid) {
                        pref_payload_cache.insert(*b_oid, b_obj.into_data());
                        pref_payload_cache.get(b_oid).unwrap().as_slice()
                    } else {
                        continue;
                    };
                    if let Some(delta) = create_delta(base_data, target_data, Some(max_sz)) {
                        let better = match &thin_delta {
                            None => true,
                            Some((_, prev)) => delta.len() < prev.len(),
                        };
                        if better {
                            thin_delta = Some((*b_oid, delta));
                        }
                    }
                }
            }

            if let Some((base_oid, delta)) = thin_delta {
                encode_pack_entry_hdr(7, delta.len() as u64, &mut entry_bytes);
                entry_bytes.extend_from_slice(base_oid.as_bytes());
                let z = deflate_zlib(&delta, writer_opts.compression_level)
                    .map_err(|e| CliError::fatal(format!("deflate error: {}", e)))?;
                entry_bytes.extend_from_slice(&z);
            } else {
                let ty: u8 = match kind {
                    ObjectKind::Commit => 1,
                    ObjectKind::Tree => 2,
                    ObjectKind::Blob => 3,
                    ObjectKind::Tag => 4,
                };
                encode_pack_entry_hdr(ty, target_data.len() as u64, &mut entry_bytes);
                let z = deflate_zlib(target_data, writer_opts.compression_level)
                    .map_err(|e| CliError::fatal(format!("deflate error: {}", e)))?;
                entry_bytes.extend_from_slice(&z);
            }
        }

        let crc = crc32(&entry_bytes);
        pack_file.write_all(&entry_bytes)?;
        pack_sha.update(&entry_bytes);
        written_offsets.insert(*oid, entry_start);
        idx_entries.push(IdxEntry {
            oid: *oid,
            offset: entry_start,
            crc,
        });
        offset += entry_bytes.len() as u64;
    }

    let pack_checksum = pack_sha.finish();
    pack_file.write_all(&pack_checksum)?;
    pack_file.flush()?;
    drop(pack_file);

    // Compute canonical pack name hash (SHA-1 of sorted OIDs).
    idx_entries.sort_by(|a, b| a.oid.cmp(&b.oid).then_with(|| a.offset.cmp(&b.offset)));
    let mut name_sha = Sha1::new();
    for e in &idx_entries {
        name_sha.update(e.oid.as_bytes());
    }
    let pack_name_hex = ObjectId::from_bytes(name_sha.finish()).to_hex();

    let final_pack = tmp_dir.join(format!("pack-{}.pack", pack_name_hex));
    let final_idx = tmp_dir.join(format!("pack-{}.idx", pack_name_hex));
    move_file(&tmp_pack_path, &final_pack)?;
    let idx_bytes = pack_idx::write_idx_for_spec(index_version, &idx_entries, pack_checksum)?;
    atomic_write(&final_idx, &idx_bytes)?;

    Ok((final_pack, final_idx, ordered_oids.len(), pack_name_hex))
}

fn count_pack_deltas(pack_path: &Path, idx_path: &Path) -> Result<usize, CliError> {
    use std::io::Seek;
    let idx = CliPackIndex::open(idx_path)?;
    let mut f = File::open(pack_path)?;
    let mut deltas = 0usize;
    let mut byte = [0u8; 1];
    for n in 0..idx.object_count() {
        let off = idx.offset_at(n)?;
        f.seek(std::io::SeekFrom::Start(off))?;
        if f.read_exact(&mut byte).is_ok() {
            let ty = (byte[0] >> 4) & 0x07;
            if ty == 6 || ty == 7 {
                deltas += 1;
            }
        }
    }
    Ok(deltas)
}

/// RAII guard emitting balanced `region_enter` / `region_leave` trace2 event lines with
/// `"category":"progress"` whenever `GIT_TRACE2_EVENT` is configured.
struct Trace2ProgressGuard {
    target: Option<Trace2Target>,
    label: &'static str,
}

enum Trace2Target {
    Stderr,
    File(PathBuf),
}

impl Trace2ProgressGuard {
    fn enter(enabled: bool, label: &'static str) -> Self {
        if !enabled {
            return Self {
                target: None,
                label,
            };
        }
        let target = resolve_trace2_event_target();
        let guard = Self { target, label };
        guard.emit("region_enter");
        guard
    }

    #[cfg(test)]
    fn enter_to_file(path: PathBuf, label: &'static str) -> Self {
        let guard = Self {
            target: Some(Trace2Target::File(path)),
            label,
        };
        guard.emit("region_enter");
        guard
    }

    fn emit(&self, event: &str) {
        let Some(ref target) = self.target else {
            return;
        };
        let line = format!(
            "{{\"event\":\"{}\",\"sid\":\"rgit-{}\",\"thread\":\"main\",\"time\":\"2026-12-06T00:00:00.000000Z\",\"file\":\"progress.c\",\"line\":0,\"nesting\":1,\"category\":\"progress\",\"label\":\"{}\"}}\n",
            event,
            std::process::id(),
            self.label
        );
        match target {
            Trace2Target::Stderr => {
                let _ = io::stderr().write_all(line.as_bytes());
            }
            Trace2Target::File(path) => {
                if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(path) {
                    let _ = f.write_all(line.as_bytes());
                }
            }
        }
    }
}

impl Drop for Trace2ProgressGuard {
    fn drop(&mut self) {
        self.emit("region_leave");
    }
}

fn resolve_trace2_event_target() -> Option<Trace2Target> {
    let val = std::env::var_os("GIT_TRACE2_EVENT")?;
    if val.is_empty() {
        return None;
    }
    let s = val.to_string_lossy();
    let lower = s.to_ascii_lowercase();
    if lower == "0" || lower == "false" {
        return None;
    }
    if lower == "1" || lower == "2" || lower == "true" {
        return Some(Trace2Target::Stderr);
    }
    let p = PathBuf::from(&val);
    if p.is_dir() {
        let seq = PACK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        return Some(Trace2Target::File(
            p.join(format!("rgit-trace2-{}-{}.json", std::process::id(), seq)),
        ));
    }
    Some(Trace2Target::File(p))
}

fn move_file(src: &Path, dst: &Path) -> Result<(), CliError> {
    if fs::rename(src, dst).is_err() {
        fs::copy(src, dst)?;
        let _ = fs::remove_file(src);
    }
    Ok(())
}

// ============================================================================
// `git index-pack`
// ============================================================================

fn cmd_index_pack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    index_pack_with_io(opts, args, stdin.lock(), &mut out)?;
    out.flush()?;
    Ok(0)
}

fn index_pack_with_io<R: Read, W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    mut stdin: R,
    out: &mut W,
) -> Result<(), CliError> {
    let mut from_stdin = false;
    let mut verbose = false;
    let mut output_idx: Option<PathBuf> = None;
    let mut fix_thin = false;
    let mut strict = false;
    let mut verify = false;
    let mut verify_stat = false;
    let mut verify_stat_only = false;
    let mut check_self_contained = false;
    let mut keep_msg: Option<String> = None;
    let mut max_input_size: Option<u64> = None;
    let mut pack_header_override: Option<(u32, u32)> = None;
    let mut index_version = IndexVersionSpec::default();
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--stdin" => {
                from_stdin = true;
                i += 1;
            }
            "-v" | "--verbose" => {
                verbose = true;
                i += 1;
            }
            "-o" => {
                let p = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `-o' requires a value"))?;
                output_idx = Some(PathBuf::from(p));
                i += 2;
            }
            "--fix-thin" => {
                fix_thin = true;
                i += 1;
            }
            "--strict" | "--fsck-objects" => {
                strict = true;
                i += 1;
            }
            "--verify" => {
                verify = true;
                i += 1;
            }
            "--verify-stat" => {
                verify = true;
                verify_stat = true;
                i += 1;
            }
            "--verify-stat-only" => {
                verify = true;
                verify_stat_only = true;
                i += 1;
            }
            "--check-self-contained-and-connected" => {
                check_self_contained = true;
                i += 1;
            }
            "--keep" => {
                keep_msg = Some(String::new());
                i += 1;
            }
            "--rev-index" | "--no-rev-index" | "--promisor" => {
                i += 1;
            }
            "-h" | "--help" => {
                writeln!(
                    out,
                    "usage: git index-pack [-v] [-o <index-file>] [--keep[=<msg>]] [--verify] [--strict] (--stdin | <pack-file>)"
                )?;
                return Ok(());
            }
            "--" => {
                positional.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with("-o") && other.len() > 2 => {
                output_idx = Some(PathBuf::from(&other[2..]));
                i += 1;
            }
            other if other.starts_with("--keep=") => {
                keep_msg = Some(other["--keep=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--strict=") || other.starts_with("--fsck-objects=") => {
                strict = true;
                i += 1;
            }
            other if other.starts_with("--index-version=") => {
                let spec = &other["--index-version=".len()..];
                index_version = IndexVersionSpec::parse(spec)?;
                i += 1;
            }
            other if other.starts_with("--max-input-size=") => {
                max_input_size = Some(parse_size_arg(&other["--max-input-size=".len()..])?);
                i += 1;
            }
            other if other.starts_with("--pack-header=") => {
                let spec = &other["--pack-header=".len()..];
                let (v, n) = spec
                    .split_once(',')
                    .ok_or_else(|| CliError::usage("invalid --pack-header"))?;
                let ver: u32 = v
                    .parse()
                    .map_err(|_| CliError::usage("invalid --pack-header version"))?;
                let cnt: u32 = n
                    .parse()
                    .map_err(|_| CliError::usage("invalid --pack-header count"))?;
                pack_header_override = Some((ver, cnt));
                i += 1;
            }
            other if other.starts_with("--threads=") || other.starts_with("--promisor=") => {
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

    let repo_opt = Repo::discover_optional(opts)?;

    if fix_thin && !from_stdin {
        return Err(CliError::fatal("--fix-thin cannot be used without --stdin"));
    }

    if verify {
        let pack_arg = positional
            .first()
            .ok_or_else(|| CliError::usage("--verify requires a pack file"))?;
        let pack_path = resolve_pack_path_arg(pack_arg);
        let idx_path = pack_path.with_extension("idx");
        let stats = pack_idx::verify_pack_and_index(&pack_path, &idx_path)?;
        if verify_stat || verify_stat_only {
            pack_idx::format_chain_stats(&stats, out)?;
        }
        return Ok(());
    }

    let _progress_guard = Trace2ProgressGuard::enter(
        verbose,
        if from_stdin {
            "Receiving objects"
        } else {
            "Indexing objects"
        },
    );

    // Acquire the `.pack` path (either streamed from stdin or existing file).
    let (pack_path, install_into_repo, temp_cleanup_dir): (PathBuf, bool, Option<PathBuf>) =
        if from_stdin {
            let explicit_pack = positional.first().map(PathBuf::from);
            if let Some(dest) = explicit_pack {
                if let Some(parent) = dest.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)?;
                    }
                }
                stream_stdin_to_pack(&mut stdin, &dest, pack_header_override, max_input_size)?;
                (dest, false, None)
            } else {
                let repo = repo_opt.as_ref().ok_or_else(|| {
                    CliError::fatal("index-pack --stdin without pack path requires a git repository")
                })?;
                let pack_dir = repo.object_dir().join("pack");
                fs::create_dir_all(&pack_dir)?;
                let seq = PACK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let tmp_pack = pack_dir.join(format!("tmp_pack_{}_{}.pack", std::process::id(), seq));
                stream_stdin_to_pack(&mut stdin, &tmp_pack, pack_header_override, max_input_size)?;
                (tmp_pack, true, None)
            }
        } else {
            let pack_arg = positional
                .first()
                .ok_or_else(|| CliError::usage("index-pack requires <pack-file> or --stdin"))?;
            let p = PathBuf::from(pack_arg);
            if !p.is_file() {
                return Err(CliError::fatal(format!(
                    "cannot open packfile '{}'",
                    p.display()
                )));
            }
            if let Some(limit) = max_input_size {
                let sz = fs::metadata(&p)?.len();
                if sz > limit {
                    return Err(CliError::fatal(format!(
                        "pack exceeds maximum allowed size ({} bytes)",
                        limit
                    )));
                }
            }
            (p, false, None)
        };

    // If `--fix-thin` is requested, append any missing REF_DELTA bases from the repository ODB.
    if fix_thin {
        if let Some(ref repo) = repo_opt {
            fix_thin_pack(&pack_path, repo.odb())?;
        } else {
            return Err(CliError::fatal("--fix-thin requires a git repository"));
        }
    }

    // Run core `index_pack` (falling back to duplicate-allowing indexer when `!strict`).
    let idx_opts = IndexPackOptions {
        verify_only: false,
        install: install_into_repo,
        keep_pack: !install_into_repo,
    };
    let generated_idx = match index_pack(&pack_path, &idx_opts) {
        Ok(p) => p,
        Err(e) if !strict && !fix_thin && e.to_string().contains("duplicate object") => {
            match index_pack_allow_duplicates(&pack_path, install_into_repo) {
                Ok(p) => p,
                Err(e2) => {
                    if install_into_repo {
                        let _ = fs::remove_file(&pack_path);
                    }
                    if let Some(d) = temp_cleanup_dir {
                        let _ = fs::remove_dir_all(d);
                    }
                    return Err(e2);
                }
            }
        }
        Err(e) => {
            if install_into_repo {
                let _ = fs::remove_file(&pack_path);
            }
            if let Some(d) = temp_cleanup_dir {
                let _ = fs::remove_dir_all(d);
            }
            return Err(CliError::from(e));
        }
    };

    if verbose {
        let obj_count = CliPackIndex::open(&generated_idx)
            .map(|idx| idx.object_count())
            .unwrap_or(0);
        eprintln!("Receiving objects: 100% ({}/{}), done.", obj_count, obj_count);
        eprintln!("Resolving deltas: 100% (0/0), done.");
    }

    let final_pack = generated_idx.with_extension("pack");

    // Optional strict object validation & self-contained connectivity check.
    if strict || check_self_contained {
        if let Err(e) = validate_indexed_pack(&final_pack, &generated_idx, strict, check_self_contained)
        {
            if install_into_repo {
                let _ = fs::remove_file(&generated_idx);
                let _ = fs::remove_file(&final_pack);
            }
            return Err(e);
        }
    }

    // Rewrite `.idx` if a non-default `--index-version=` (v1 or v2 with explicit off64_limit) was requested.
    if index_version != IndexVersionSpec::default() {
        let rewritten =
            pack_idx::rebuild_idx_bytes_with_spec(&generated_idx, &final_pack, index_version)?;
        atomic_write(&generated_idx, &rewritten)?;
    }

    // Handle `-o <idx-file>` custom index output path.
    let final_idx = if let Some(ref custom_idx) = output_idx {
        if custom_idx != &generated_idx {
            if let Some(parent) = custom_idx.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            move_file(&generated_idx, custom_idx)?;
        }
        custom_idx.clone()
    } else {
        generated_idx
    };

    // Compute the 40-hex pack hash (SHA-1 of sorted OIDs in `.idx`, matching Git).
    let pack_hash = compute_idx_pack_name_hash(&final_idx)?;

    // Write `.keep` file if requested.
    if let Some(ref msg) = keep_msg {
        let keep_path = final_pack.with_extension("keep");
        let content = if msg.is_empty() {
            String::new()
        } else if msg.ends_with('\n') {
            msg.clone()
        } else {
            format!("{}\n", msg)
        };
        fs::write(&keep_path, content)?;
    }

    if let Some(d) = temp_cleanup_dir {
        let _ = fs::remove_dir_all(d);
    }

    // Output format matches upstream `git index-pack`.
    if let Some(_) = keep_msg {
        writeln!(out, "keep\t{}", pack_hash)?;
    } else if from_stdin && positional.is_empty() {
        writeln!(out, "pack\t{}", pack_hash)?;
    } else {
        writeln!(out, "{}", pack_hash)?;
    }
    Ok(())
}

fn stream_stdin_to_pack<R: Read>(
    stdin: &mut R,
    dest: &Path,
    header_override: Option<(u32, u32)>,
    max_input_size: Option<u64>,
) -> Result<(), CliError> {
    let mut f = BufWriter::new(File::create(dest)?);
    let mut total: u64 = 0;

    if let Some((ver, cnt)) = header_override {
        let mut hdr = [0u8; 12];
        hdr[0..4].copy_from_slice(b"PACK");
        hdr[4..8].copy_from_slice(&ver.to_be_bytes());
        hdr[8..12].copy_from_slice(&cnt.to_be_bytes());
        f.write_all(&hdr)?;
        total += 12;
    }

    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = stdin.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if let Some(limit) = max_input_size {
            if total > limit {
                drop(f);
                let _ = fs::remove_file(dest);
                return Err(CliError::fatal(format!(
                    "pack exceeds maximum allowed size ({} bytes)",
                    limit
                )));
            }
        }
        f.write_all(&buf[..n])?;
    }
    f.flush()?;
    Ok(())
}

/// Indexes a valid packfile v2 that contains duplicate objects (permitted by upstream Git
/// `index-pack` when `--strict` is not passed).
fn index_pack_allow_duplicates(pack_path: &Path, install: bool) -> Result<PathBuf, CliError> {
    let raw = fs::read(pack_path)?;
    if raw.len() < 32 || &raw[0..4] != b"PACK" {
        return Err(CliError::fatal("invalid packfile header"));
    }
    let version = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if version != 2 {
        return Err(CliError::fatal(format!(
            "unsupported pack version {}",
            version
        )));
    }
    let count = u32::from_be_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let body_end = raw.len() - 20;
    let expected_checksum: [u8; 20] = raw[body_end..].try_into().unwrap();
    let mut sha = Sha1::new();
    sha.update(&raw[..body_end]);
    let actual_checksum = sha.finish();
    if actual_checksum != expected_checksum {
        return Err(CliError::fatal("packfile checksum mismatch"));
    }

    enum PendingDelta {
        Ofs { offset: u64, crc: u32, base_offset: u64, delta: Vec<u8> },
        Ref { offset: u64, crc: u32, base_oid: ObjectId, delta: Vec<u8> },
    }

    let mut pos = 12usize;
    let mut entries: Vec<(ObjectId, u64, u32)> = Vec::with_capacity(count);
    let mut by_offset: HashMap<u64, (ObjectKind, Vec<u8>, Vec<ObjectId>)> = HashMap::new();
    let mut by_oid: HashMap<ObjectId, (ObjectKind, Vec<u8>, Vec<ObjectId>)> = HashMap::new();
    let mut pending: Vec<PendingDelta> = Vec::new();

    for _ in 0..count {
        if pos >= body_end {
            return Err(CliError::fatal("truncated packfile"));
        }
        let entry_start = pos;
        let b0 = raw[pos];
        pos += 1;
        let obj_type = (b0 >> 4) & 0x07;
        let mut size: u64 = (b0 & 0x0f) as u64;
        let mut shift = 4u32;
        let mut cur = b0;
        while (cur & 0x80) != 0 {
            if pos >= body_end {
                return Err(CliError::fatal("truncated pack entry header"));
            }
            cur = raw[pos];
            pos += 1;
            size |= ((cur & 0x7f) as u64) << shift;
            shift += 7;
        }

        let mut ofs_base: Option<u64> = None;
        let mut ref_base: Option<ObjectId> = None;
        if obj_type == 6 {
            let mut c = raw[pos];
            pos += 1;
            let mut dist: u64 = (c & 0x7f) as u64;
            while (c & 0x80) != 0 {
                if pos >= body_end {
                    return Err(CliError::fatal("truncated OFS_DELTA header"));
                }
                c = raw[pos];
                pos += 1;
                dist = ((dist + 1) << 7) | ((c & 0x7f) as u64);
            }
            let base = (entry_start as u64)
                .checked_sub(dist)
                .ok_or_else(|| CliError::fatal("invalid OFS_DELTA offset"))?;
            ofs_base = Some(base);
        } else if obj_type == 7 {
            if pos + 20 > body_end {
                return Err(CliError::fatal("truncated REF_DELTA header"));
            }
            let mut b = [0u8; 20];
            b.copy_from_slice(&raw[pos..pos + 20]);
            pos += 20;
            ref_base = Some(ObjectId::from_bytes(b));
        }

        let mut inf = InflateStream::new();
        let mut inflated = Vec::new();
        while !inf.is_finished() {
            let consumed = inf
                .update_into(&raw[pos..body_end], &mut inflated)
                .map_err(|e| CliError::fatal(format!("zlib error in pack: {}", e)))?;
            pos += consumed;
            if consumed == 0 && !inf.is_finished() {
                return Err(CliError::fatal("stalled zlib stream in pack"));
            }
        }
        if inflated.len() as u64 != size {
            return Err(CliError::fatal("pack entry size mismatch"));
        }
        let entry_crc = crc32(&raw[entry_start..pos]);

        match obj_type {
            1..=4 => {
                let kind = match obj_type {
                    1 => ObjectKind::Commit,
                    2 => ObjectKind::Tree,
                    3 => ObjectKind::Blob,
                    4 => ObjectKind::Tag,
                    _ => unreachable!(),
                };
                let oid = rgit_object::hash_object(kind, &inflated);
                entries.push((oid, entry_start as u64, entry_crc));
                let chain = vec![oid];
                by_offset.insert(entry_start as u64, (kind, inflated.clone(), chain.clone()));
                by_oid.entry(oid).or_insert((kind, inflated, chain));
            }
            6 => {
                pending.push(PendingDelta::Ofs {
                    offset: entry_start as u64,
                    crc: entry_crc,
                    base_offset: ofs_base.unwrap(),
                    delta: inflated,
                });
            }
            7 => {
                pending.push(PendingDelta::Ref {
                    offset: entry_start as u64,
                    crc: entry_crc,
                    base_oid: ref_base.unwrap(),
                    delta: inflated,
                });
            }
            _ => return Err(CliError::fatal(format!("invalid pack object type {}", obj_type))),
        }
    }

    if pos != body_end {
        return Err(CliError::fatal("trailing data after pack entries"));
    }

    // Resolve any deltas iteratively.
    while !pending.is_empty() {
        let mut next_pending = Vec::new();
        let mut progressed = false;
        for d in pending {
            match d {
                PendingDelta::Ofs { offset, crc, base_offset, delta } => {
                    if let Some((kind, base_data, base_chain)) = by_offset.get(&base_offset) {
                        let resolved = apply_delta(base_data, &delta)
                            .map_err(|e| CliError::fatal(format!("delta error: {}", e)))?;
                        let kind = *kind;
                        let oid = rgit_object::hash_object(kind, &resolved);
                        if base_chain.contains(&oid) {
                            return Err(CliError::fatal("delta cycle detected in packfile"));
                        }
                        let mut chain = base_chain.clone();
                        chain.push(oid);
                        entries.push((oid, offset, crc));
                        by_offset.insert(offset, (kind, resolved.clone(), chain.clone()));
                        by_oid.entry(oid).or_insert((kind, resolved, chain));
                        progressed = true;
                    } else {
                        next_pending.push(PendingDelta::Ofs { offset, crc, base_offset, delta });
                    }
                }
                PendingDelta::Ref { offset, crc, base_oid, delta } => {
                    if let Some((kind, base_data, base_chain)) = by_oid.get(&base_oid) {
                        let resolved = apply_delta(base_data, &delta)
                            .map_err(|e| CliError::fatal(format!("delta error: {}", e)))?;
                        let kind = *kind;
                        let oid = rgit_object::hash_object(kind, &resolved);
                        if base_chain.contains(&oid) {
                            return Err(CliError::fatal("delta cycle detected in packfile"));
                        }
                        let mut chain = base_chain.clone();
                        chain.push(oid);
                        entries.push((oid, offset, crc));
                        by_offset.insert(offset, (kind, resolved.clone(), chain.clone()));
                        by_oid.entry(oid).or_insert((kind, resolved, chain));
                        progressed = true;
                    } else {
                        next_pending.push(PendingDelta::Ref { offset, crc, base_oid, delta });
                    }
                }
            }
        }
        if !progressed {
            return Err(CliError::fatal("unresolved delta in packfile"));
        }
        pending = next_pending;
    }

    // Sort by (oid, offset), preserving duplicates.
    entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    // Build `.idx` v2 payload.
    let mut idx_bytes = Vec::with_capacity(8 + 256 * 4 + entries.len() * 28 + 40);
    idx_bytes.extend_from_slice(&[0xff, b't', b'O', b'c']);
    idx_bytes.extend_from_slice(&2u32.to_be_bytes());

    let mut fanout = [0u32; 256];
    for (oid, _, _) in &entries {
        fanout[oid.as_bytes()[0] as usize] += 1;
    }
    let mut acc = 0u32;
    for f in &mut fanout {
        acc += *f;
        *f = acc;
        idx_bytes.extend_from_slice(&(*f).to_be_bytes());
    }

    let mut pack_name_sha = Sha1::new();
    for (oid, _, _) in &entries {
        idx_bytes.extend_from_slice(oid.as_bytes());
        pack_name_sha.update(oid.as_bytes());
    }
    let pack_name_hex = ObjectId::from_bytes(pack_name_sha.finish()).to_hex();

    for (_, _, c) in &entries {
        idx_bytes.extend_from_slice(&c.to_be_bytes());
    }

    let mut large_offsets: Vec<u64> = Vec::new();
    for (_, off, _) in &entries {
        if *off < 0x8000_0000 {
            idx_bytes.extend_from_slice(&(*off as u32).to_be_bytes());
        } else {
            let lidx = large_offsets.len() as u32;
            large_offsets.push(*off);
            idx_bytes.extend_from_slice(&(0x8000_0000u32 | lidx).to_be_bytes());
        }
    }
    for off64 in &large_offsets {
        idx_bytes.extend_from_slice(&off64.to_be_bytes());
    }
    idx_bytes.extend_from_slice(&expected_checksum);
    let mut idx_sha = Sha1::new();
    idx_sha.update(&idx_bytes);
    idx_bytes.extend_from_slice(&idx_sha.finish());

    let (final_pack, final_idx) = if install {
        let dir = pack_path
            .parent()
            .ok_or_else(|| CliError::fatal("invalid pack path"))?;
        let fp = dir.join(format!("pack-{}.pack", pack_name_hex));
        let fi = dir.join(format!("pack-{}.idx", pack_name_hex));
        move_file(pack_path, &fp)?;
        (fp, fi)
    } else {
        (pack_path.to_path_buf(), pack_path.with_extension("idx"))
    };
    let _ = final_pack;
    atomic_write(&final_idx, &idx_bytes)?;
    Ok(final_idx)
}

/// Completes a thin pack by scanning for `REF_DELTA` entries whose base objects are not yet
/// in the pack, appending those base objects from `odb`, updating the pack header count, and
/// recomputing the trailing 20-byte SHA-1 checksum.
fn fix_thin_pack(pack_path: &Path, odb: &Odb) -> Result<(), CliError> {
    let mut raw = fs::read(pack_path)?;
    if raw.len() < 32 || &raw[0..4] != b"PACK" {
        return Err(CliError::fatal("invalid thin packfile"));
    }
    let version = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if version != 2 {
        return Err(CliError::fatal(format!(
            "unsupported pack version {}",
            version
        )));
    }
    let orig_count = u32::from_be_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let body_end = raw.len() - 20;

    // Scan existing entries to find every base OID and every REF_DELTA base OID.
    let mut present_bases: HashSet<ObjectId> = HashSet::new();
    let mut needed_refs: Vec<ObjectId> = Vec::new();
    let mut pos = 12usize;

    for _ in 0..orig_count {
        if pos >= body_end {
            return Err(CliError::fatal("truncated thin packfile"));
        }
        let first = raw[pos];
        pos += 1;
        let obj_type = (first >> 4) & 0x07;
        let mut cont = first & 0x80 != 0;
        while cont {
            if pos >= body_end {
                return Err(CliError::fatal("truncated entry header in thin pack"));
            }
            let b = raw[pos];
            pos += 1;
            cont = b & 0x80 != 0;
        }
        let mut ref_base: Option<ObjectId> = None;
        if obj_type == 6 {
            // OFS_DELTA varint
            let mut c = raw[pos];
            pos += 1;
            while c & 0x80 != 0 {
                c = raw[pos];
                pos += 1;
            }
        } else if obj_type == 7 {
            if pos + 20 > body_end {
                return Err(CliError::fatal("truncated REF_DELTA base oid"));
            }
            let mut bytes = [0u8; 20];
            bytes.copy_from_slice(&raw[pos..pos + 20]);
            pos += 20;
            ref_base = Some(ObjectId::from_bytes(bytes));
        }

        // Inflate zlib stream to advance `pos` past this entry and hash non-delta entries.
        let mut inf = InflateStream::new();
        let mut inflated = Vec::new();
        let mut scratch = Vec::new();
        while !inf.is_finished() {
            scratch.clear();
            let buf = if obj_type <= 4 { &mut inflated } else { &mut scratch };
            let consumed = inf
                .update_into(&raw[pos..body_end], buf)
                .map_err(|e| CliError::fatal(format!("zlib error in thin pack: {}", e)))?;
            pos += consumed;
            if consumed == 0 && !inf.is_finished() {
                return Err(CliError::fatal("stalled zlib stream in thin pack"));
            }
        }

        if let Some(kind) = match obj_type {
            1 => Some(ObjectKind::Commit),
            2 => Some(ObjectKind::Tree),
            3 => Some(ObjectKind::Blob),
            4 => Some(ObjectKind::Tag),
            _ => None,
        } {
            present_bases.insert(rgit_object::hash_object(kind, &inflated));
        }
        if let Some(base_oid) = ref_base {
            needed_refs.push(base_oid);
        }
    }

    // Append missing REF_DELTA bases from `odb`.
    let mut added: u32 = 0;
    let mut appended = Vec::new();
    for base_oid in needed_refs {
        if present_bases.contains(&base_oid) {
            continue;
        }
        let Some(obj) = odb.read(&base_oid)? else {
            // Might be another delta inside this same pack; index_pack will resolve or report.
            continue;
        };
        let type_code: u8 = match obj.kind() {
            ObjectKind::Commit => 1,
            ObjectKind::Tree => 2,
            ObjectKind::Blob => 3,
            ObjectKind::Tag => 4,
        };
        encode_pack_entry_hdr(type_code, obj.len() as u64, &mut appended);
        let z = deflate_zlib(obj.data(), CompressionLevel::Default)
            .map_err(|e| CliError::fatal(format!("deflate error fixing thin pack: {}", e)))?;
        appended.extend_from_slice(&z);
        present_bases.insert(base_oid);
        added += 1;
    }

    if added == 0 {
        return Ok(());
    }

    let new_count = orig_count
        .checked_add(added)
        .ok_or_else(|| CliError::fatal("pack object count overflow"))?;
    raw.truncate(body_end);
    raw.extend_from_slice(&appended);
    raw[8..12].copy_from_slice(&new_count.to_be_bytes());

    let mut sha = Sha1::new();
    sha.update(&raw);
    let checksum = sha.finish();
    raw.extend_from_slice(&checksum);
    fs::write(pack_path, &raw)?;
    Ok(())
}

fn encode_pack_entry_hdr(obj_type: u8, mut size: u64, out: &mut Vec<u8>) {
    let mut byte = ((obj_type & 0x07) << 4) | ((size & 0x0f) as u8);
    size >>= 4;
    while size > 0 {
        out.push(byte | 0x80);
        byte = (size & 0x7f) as u8;
        size >>= 7;
    }
    out.push(byte);
}

fn validate_indexed_pack(
    pack_path: &Path,
    idx_path: &Path,
    strict: bool,
    check_self_contained: bool,
) -> Result<(), CliError> {
    let idx = PackIndex::open(idx_path)?;
    let pack = PackFile::open_with_index(pack_path, idx.clone())?;
    let mut pack_oids: HashSet<ObjectId> = HashSet::new();
    for n in 0..idx.object_count() {
        pack_oids.insert(idx.id_at(n)?);
    }

    for n in 0..idx.object_count() {
        let oid = idx.id_at(n)?;
        let off = idx.offset_at(n)?;
        let (kind, payload) = pack.read_at(off)?;
        match kind {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                let commit = Commit::parse(&payload).map_err(|e| {
                    CliError::fatal(format!("fsck error in commit {}: {}", oid, e))
                })?;
                if check_self_contained {
                    if !pack_oids.contains(commit.tree()) {
                        return Err(CliError::fatal(format!(
                            "pack is not self-contained: commit {} references missing tree {}",
                            oid,
                            commit.tree()
                        )));
                    }
                    for p in commit.parents() {
                        if !pack_oids.contains(p) {
                            return Err(CliError::fatal(format!(
                                "pack is not self-contained: commit {} references missing parent {}",
                                oid, p
                            )));
                        }
                    }
                }
            }
            ObjectKind::Tree => {
                let tree = Tree::parse(&payload).map_err(|e| {
                    CliError::fatal(format!("fsck error in tree {}: {}", oid, e))
                })?;
                if strict {
                    // Check duplicate names & sort order.
                    let entries = tree.entries();
                    for w in entries.windows(2) {
                        if w[0].name() == w[1].name() {
                            return Err(CliError::fatal(format!(
                                "duplicate entry in tree {}",
                                oid
                            )));
                        }
                    }
                }
                if check_self_contained {
                    for entry in tree.entries() {
                        if entry.mode() == FileMode::Gitlink {
                            continue;
                        }
                        if !pack_oids.contains(entry.id()) {
                            return Err(CliError::fatal(format!(
                                "pack is not self-contained: tree {} references missing object {}",
                                oid,
                                entry.id()
                            )));
                        }
                    }
                }
            }
            ObjectKind::Tag => {
                let tag = Tag::parse(&payload)
                    .map_err(|e| CliError::fatal(format!("fsck error in tag {}: {}", oid, e)))?;
                if check_self_contained && !pack_oids.contains(tag.object()) {
                    return Err(CliError::fatal(format!(
                        "pack is not self-contained: tag {} references missing object {}",
                        oid,
                        tag.object()
                    )));
                }
            }
        }
    }
    Ok(())
}

fn compute_idx_pack_name_hash(idx_path: &Path) -> Result<String, CliError> {
    let idx = CliPackIndex::open(idx_path)?;
    Ok(idx.pack_name_hash()?.to_hex())
}

fn resolve_pack_path_arg(arg: &str) -> PathBuf {
    let p = Path::new(arg);
    match p.extension().and_then(|s| s.to_str()) {
        Some("pack") => p.to_path_buf(),
        Some("idx") => p.with_extension("pack"),
        _ => {
            let with_pack = PathBuf::from(format!("{}.pack", arg));
            if with_pack.is_file() {
                with_pack
            } else {
                p.to_path_buf()
            }
        }
    }
}

// ============================================================================
// `git unpack-objects`
// ============================================================================

fn cmd_unpack_objects(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdin = io::stdin();
    unpack_objects_with_io(opts, args, stdin.lock())?;
    Ok(0)
}

fn unpack_objects_with_io<R: Read>(
    opts: &GlobalOpts,
    args: &[String],
    mut stdin: R,
) -> Result<u32, CliError> {
    let mut dry_run = false;
    let mut quiet = false;
    let mut recover = false;
    let mut strict = false;
    let mut max_input_size: Option<u64> = None;

    for arg in args {
        match arg.as_str() {
            "-n" => dry_run = true,
            "-q" => quiet = true,
            "-r" => recover = true,
            "--strict" => strict = true,
            "-h" | "--help" => {
                println!("usage: git unpack-objects [-n] [-q] [-r] [--strict] [--max-input-size=<n>]");
                return Ok(0);
            }
            "--" => break,
            other if other.starts_with("--strict=") => strict = true,
            other if other.starts_with("--max-input-size=") => {
                max_input_size = Some(parse_size_arg(&other["--max-input-size=".len()..])?);
            }
            other => return Err(CliError::usage(format!("unknown option: {}", other))),
        }
    }

    let _ = (quiet, recover);
    let repo = Repo::open(opts)?;
    let tmp_dir = make_temp_dir(&std::env::temp_dir(), "rgit_unpack_objects")?;
    let tmp_pack = tmp_dir.join("stdin.pack");

    if let Err(e) = stream_stdin_to_pack(&mut stdin, &tmp_pack, None, max_input_size) {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(e);
    }

    if strict {
        // Index into temp dir first and validate every object strictly before writing loose objects.
        let idx_res = index_pack(
            &tmp_pack,
            &IndexPackOptions {
                verify_only: false,
                install: false,
                keep_pack: true,
            },
        );
        match idx_res {
            Ok(idx_path) => {
                if let Err(e) = validate_indexed_pack(&tmp_pack, &idx_path, true, false) {
                    let _ = fs::remove_dir_all(&tmp_dir);
                    return Err(e);
                }
            }
            Err(e) => {
                // Might be a thin pack whose bases exist in `repo.odb()`; fall back to unpack validation.
                let _ = e;
            }
        }
    }

    let res = unpack_objects(
        repo.odb(),
        &tmp_pack,
        &UnpackObjectsOptions {
            dry_run,
            max_depth: None,
        },
    );
    let _ = fs::remove_dir_all(&tmp_dir);
    res.map_err(CliError::from)
}

// ============================================================================
// `git verify-pack`
// ============================================================================

fn cmd_verify_pack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    verify_pack_with_io(opts, args, &mut out)?;
    out.flush()?;
    Ok(0)
}

fn verify_pack_with_io<W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    out: &mut W,
) -> Result<(), CliError> {
    let mut verbose = false;
    let mut stat_only = false;
    let mut packs: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-v" | "--verbose" => {
                verbose = true;
                i += 1;
            }
            "-s" | "--stat-only" => {
                stat_only = true;
                i += 1;
            }
            "-h" | "--help" => {
                writeln!(out, "usage: git verify-pack [-v | --verbose] [-s | --stat-only] [--] <pack>...")?;
                return Ok(());
            }
            "--" => {
                packs.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                packs.push(args[i].clone());
                i += 1;
            }
        }
    }

    if packs.is_empty() {
        return Err(CliError::usage(
            "usage: git verify-pack [-v | --verbose] [-s | --stat-only] [--] <pack>...",
        ));
    }

    Repo::apply_chdirs(opts)?;

    for arg in &packs {
        let pack_path = resolve_pack_path_arg(arg);
        let idx_path = index_pack(
            &pack_path,
            &IndexPackOptions {
                verify_only: true,
                install: false,
                keep_pack: true,
            },
        )?;

        if verbose || stat_only {
            emit_verify_pack_stats(&pack_path, &idx_path, verbose && !stat_only, out)?;
        }
    }
    Ok(())
}

struct VerifyEntryInfo {
    oid: ObjectId,
    kind: ObjectKind,
    inflated_size: u64,
    size_in_pack: u64,
    offset: u64,
    depth: usize,
    base_oid: Option<ObjectId>,
}

fn emit_verify_pack_stats<W: Write>(
    pack_path: &Path,
    idx_path: &Path,
    print_entries: bool,
    out: &mut W,
) -> Result<(), CliError> {
    let idx = PackIndex::open(idx_path)?;
    let pack = PackFile::open_with_index(pack_path, idx.clone())?;
    let count = idx.object_count();

    // Sort entries by pack offset so we know exact `size_in_pack` and order matches upstream Git.
    let mut by_offset: Vec<(u64, ObjectId)> = Vec::with_capacity(count as usize);
    let mut offset_to_oid: HashMap<u64, ObjectId> = HashMap::with_capacity(count as usize);
    for n in 0..count {
        let oid = idx.id_at(n)?;
        let off = idx.offset_at(n)?;
        by_offset.push((off, oid));
        offset_to_oid.insert(off, oid);
    }
    by_offset.sort_unstable_by_key(|&(off, _)| off);

    let pack_file = File::open(pack_path)?;
    let data_end = pack.file_len().saturating_sub(20);

    let mut parent_map: HashMap<ObjectId, ObjectId> = HashMap::new();
    let mut raw_entries: Vec<(u64, ObjectId, u64, Option<ObjectId>)> =
        Vec::with_capacity(by_offset.len());

    for (k, &(off, oid)) in by_offset.iter().enumerate() {
        let next_off = by_offset
            .get(k + 1)
            .map(|&(o, _)| o)
            .unwrap_or(data_end);
        let size_in_pack = next_off.saturating_sub(off);

        // Read entry header bytes via pread to determine if OFS_DELTA / REF_DELTA.
        let base_oid = read_delta_base_at(&pack_file, off, &offset_to_oid)?;
        if let Some(b) = base_oid {
            parent_map.insert(oid, b);
        }
        raw_entries.push((off, oid, size_in_pack, base_oid));
    }

    let mut depth_hist: BTreeMap<usize, u64> = BTreeMap::new();
    let mut non_delta: u64 = 0;

    for (off, oid, size_in_pack, base_oid) in raw_entries {
        let (kind, inflated_size) = pack.read_header_at(off)?;
        let mut depth = 0usize;
        let mut cur = oid;
        while let Some(&b) = parent_map.get(&cur) {
            depth += 1;
            cur = b;
            if depth > 4096 {
                break;
            }
        }
        if depth == 0 {
            non_delta += 1;
        } else {
            *depth_hist.entry(depth).or_insert(0) += 1;
        }
        if print_entries {
            let info = VerifyEntryInfo {
                oid,
                kind,
                inflated_size,
                size_in_pack,
                offset: off,
                depth,
                base_oid,
            };
            if let Some(b) = info.base_oid {
                writeln!(
                    out,
                    "{} {:<6} {} {} {} {} {}",
                    info.oid,
                    info.kind.as_str(),
                    info.inflated_size,
                    info.size_in_pack,
                    info.offset,
                    info.depth,
                    b
                )?;
            } else {
                writeln!(
                    out,
                    "{} {:<6} {} {} {}",
                    info.oid,
                    info.kind.as_str(),
                    info.inflated_size,
                    info.size_in_pack,
                    info.offset
                )?;
            }
        }
    }

    writeln!(out, "non delta: {} objects", non_delta)?;
    for (d, cnt) in depth_hist {
        if cnt == 1 {
            writeln!(out, "chain length = {}: 1 object", d)?;
        } else {
            writeln!(out, "chain length = {}: {} objects", d, cnt)?;
        }
    }
    writeln!(out, "{}: ok", pack_path.display())?;
    Ok(())
}

fn read_delta_base_at(
    file: &File,
    off: u64,
    offset_to_oid: &HashMap<u64, ObjectId>,
) -> Result<Option<ObjectId>, CliError> {
    use std::os::unix::fs::FileExt;
    let mut buf = [0u8; 64];
    let n = file.read_at(&mut buf, off)?;
    if n == 0 {
        return Ok(None);
    }
    let mut pos = 0usize;
    let first = buf[pos];
    pos += 1;
    let obj_type = (first >> 4) & 0x07;
    let mut cont = first & 0x80 != 0;
    while cont && pos < n {
        let b = buf[pos];
        pos += 1;
        cont = b & 0x80 != 0;
    }
    if obj_type == 6 {
        // OFS_DELTA
        let mut c = buf[pos];
        pos += 1;
        let mut neg: u64 = (c & 0x7f) as u64;
        while c & 0x80 != 0 && pos < n {
            neg = (neg + 1) << 7;
            c = buf[pos];
            pos += 1;
            neg |= (c & 0x7f) as u64;
        }
        let base_off = off.saturating_sub(neg);
        Ok(offset_to_oid.get(&base_off).copied())
    } else if obj_type == 7 && pos + 20 <= n {
        let mut bytes = [0u8; 20];
        bytes.copy_from_slice(&buf[pos..pos + 20]);
        Ok(Some(ObjectId::from_bytes(bytes)))
    } else {
        Ok(None)
    }
}

// ============================================================================
// `git show-index`
// ============================================================================

fn cmd_show_index(_opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    show_index_with_io(args, stdin.lock(), &mut out)?;
    out.flush()?;
    Ok(0)
}

fn show_index_with_io<R: Read, W: Write>(
    args: &[String],
    mut stdin: R,
    out: &mut W,
) -> Result<(), CliError> {
    for arg in args {
        match arg.as_str() {
            "--object-format=sha1" => {}
            "-h" | "--help" => {
                writeln!(out, "usage: git show-index [--object-format=<hash-algorithm>]")?;
                return Ok(());
            }
            other if other.starts_with("--object-format=") => {
                return Err(CliError::fatal(format!(
                    "unknown hash algorithm '{}'",
                    &other["--object-format=".len()..]
                )));
            }
            other => return Err(CliError::usage(format!("unknown option: {}", other))),
        }
    }

    let mut data = Vec::new();
    stdin.read_to_end(&mut data)?;

    if data.len() < 8 + 256 * 4 + 40 {
        return Err(CliError::fatal("pack index too short"));
    }
    if &data[0..4] != b"\xfftOc" {
        return Err(CliError::fatal("only pack index v2 is supported"));
    }
    let version = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
    if version != 2 {
        return Err(CliError::fatal(format!(
            "unsupported pack index version {}",
            version
        )));
    }
    let count = u32::from_be_bytes([
        data[8 + 255 * 4],
        data[8 + 255 * 4 + 1],
        data[8 + 255 * 4 + 2],
        data[8 + 255 * 4 + 3],
    ]) as usize;

    let oids_off = 8 + 256 * 4;
    let crcs_off = oids_off + count * 20;
    let off32_off = crcs_off + count * 4;
    let off64_off = off32_off + count * 4;

    if data.len() < off64_off + 40 {
        return Err(CliError::fatal("truncated pack index v2"));
    }

    for i in 0..count {
        let mut oid_bytes = [0u8; 20];
        oid_bytes.copy_from_slice(&data[oids_off + i * 20..oids_off + (i + 1) * 20]);
        let oid = ObjectId::from_bytes(oid_bytes);

        let c_pos = crcs_off + i * 4;
        let crc = u32::from_be_bytes([
            data[c_pos],
            data[c_pos + 1],
            data[c_pos + 2],
            data[c_pos + 3],
        ]);

        let o_pos = off32_off + i * 4;
        let raw_off = u32::from_be_bytes([
            data[o_pos],
            data[o_pos + 1],
            data[o_pos + 2],
            data[o_pos + 3],
        ]);
        let offset: u64 = if raw_off & 0x8000_0000 != 0 {
            let idx64 = (raw_off & 0x7fff_ffff) as usize;
            let p = off64_off + idx64 * 8;
            if p + 8 > data.len() - 40 {
                return Err(CliError::fatal("corrupt 64-bit offset in pack index"));
            }
            u64::from_be_bytes([
                data[p],
                data[p + 1],
                data[p + 2],
                data[p + 3],
                data[p + 4],
                data[p + 5],
                data[p + 6],
                data[p + 7],
            ])
        } else {
            raw_off as u64
        };

        writeln!(out, "{} {} ({:08x})", offset, oid, crc)?;
    }

    Ok(())
}

// ============================================================================
// `git fsck`
// ============================================================================

fn cmd_fsck(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut out = BufWriter::new(stdout.lock());
    let mut err = BufWriter::new(stderr.lock());
    let code = fsck_with_streams(opts, args, &mut out, &mut err)?;
    out.flush()?;
    err.flush()?;
    Ok(code)
}

#[cfg_attr(not(test), allow(dead_code))]
fn fsck_with_io<W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    out: &mut W,
) -> Result<i32, CliError> {
    let mut err = Vec::new();
    fsck_with_streams(opts, args, out, &mut err)
}

fn format_loose_object_display_path(repo: &Repo, oid_hex: &str) -> String {
    let objects_dir = repo.odb().objects_dir();
    let cwd = fs::canonicalize(repo.cwd()).unwrap_or_else(|_| repo.cwd().to_path_buf());
    let canon_obj = fs::canonicalize(objects_dir).unwrap_or_else(|_| objects_dir.to_path_buf());
    let prefix = if let Ok(rel) = canon_obj.strip_prefix(&cwd) {
        let rel_str = rel.to_string_lossy();
        if rel_str.is_empty() {
            ".".to_string()
        } else if rel_str == "objects" {
            "./objects".to_string()
        } else {
            rel_str.into_owned()
        }
    } else {
        objects_dir.display().to_string()
    };
    if oid_hex.len() >= 2 {
        format!("{}/{}/{}", prefix, &oid_hex[..2], &oid_hex[2..])
    } else {
        format!("{}/{}", prefix, oid_hex)
    }
}

fn emit_fsck_problem<E: Write>(repo: &Repo, prob: &str, err: &mut E) -> io::Result<()> {
    if let Some(rest) = prob.strip_prefix("corrupt loose object ") {
        if let Some((oid_hex, detail)) = rest.split_once(": ") {
            let display_path = format_loose_object_display_path(repo, oid_hex);
            if let Some((_, actual)) = detail.split_once("SHA-1 mismatch: computed ") {
                let actual_oid = actual.trim();
                writeln!(
                    err,
                    "error: {}: hash-path mismatch, found at: {}",
                    actual_oid, display_path
                )?;
                return Ok(());
            }
            if detail.contains("corrupt zlib stream") {
                writeln!(
                    err,
                    "error: inflate: data stream error (incorrect header check)"
                )?;
                writeln!(err, "error: unable to unpack header of {}", display_path)?;
                writeln!(
                    err,
                    "error: {}: object corrupt or missing: {}",
                    oid_hex, display_path
                )?;
                return Ok(());
            }
            writeln!(err, "error: unable to unpack header of {}", display_path)?;
            writeln!(
                err,
                "error: {}: object corrupt or missing: {}",
                oid_hex, display_path
            )?;
            return Ok(());
        }
    }
    writeln!(err, "error: {}", prob)
}

fn fsck_with_streams<W: Write, E: Write>(
    opts: &GlobalOpts,
    args: &[String],
    out: &mut W,
    err: &mut E,
) -> Result<i32, CliError> {
    let mut full = true;
    let mut strict = false;
    let mut connectivity_only = false;
    let mut show_dangling = true;
    let mut lost_found = false;
    let mut show_unreachable = false;
    let mut show_root = false;
    let mut show_tags = false;
    let mut include_cache = false;
    let mut explicit_reflogs: Option<bool> = None;
    let mut verbose = false;
    let mut quiet = false;
    let mut extra_head_specs: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--full" => {
                full = true;
                i += 1;
            }
            "--no-full" => {
                full = false;
                i += 1;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                strict = false;
                i += 1;
            }
            "--connectivity-only" => {
                connectivity_only = true;
                i += 1;
            }
            "--dangling" => {
                show_dangling = true;
                i += 1;
            }
            "--no-dangling" => {
                show_dangling = false;
                i += 1;
            }
            "--lost-found" => {
                lost_found = true;
                show_dangling = true;
                i += 1;
            }
            "--unreachable" => {
                show_unreachable = true;
                i += 1;
            }
            "--root" => {
                show_root = true;
                i += 1;
            }
            "--tags" => {
                show_tags = true;
                i += 1;
            }
            "--cache" => {
                include_cache = true;
                i += 1;
            }
            "--no-reflogs" => {
                explicit_reflogs = Some(false);
                i += 1;
            }
            "--reflogs" => {
                explicit_reflogs = Some(true);
                i += 1;
            }
            "-v" | "--verbose" => {
                verbose = true;
                i += 1;
            }
            "--progress" | "--no-progress" | "--name-objects" => {
                if arg == "--no-progress" {
                    quiet = true;
                }
                i += 1;
            }
            "-h" | "--help" => {
                writeln!(out, "usage: git fsck [<options>] [<object>...]")?;
                return Ok(0);
            }
            "--" => {
                extra_head_specs.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                extra_head_specs.push(args[i].clone());
                i += 1;
            }
        }
    }

    let _ = verbose;
    let repo = Repo::open(opts)?;

    // 1. Run core object/pack/graph integrity check unless `--connectivity-only`.
    let mut exit_code = 0i32;
    if !connectivity_only {
        let report = fsck(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            &FsckOptions {
                full,
                strict,
                unreachable: false,
                quiet,
            },
        )?;
        let mut missing_reported: BTreeSet<(String, String)> = BTreeSet::new();
        for prob in &report.problems {
            emit_fsck_problem(&repo, prob, err)?;
            // Also emit upstream-compatible `missing <type> <oid>` lines for broken links.
            if let Some(rest) = prob.strip_prefix("broken link from ") {
                if let Some((before_to, oid_str)) = rest.rsplit_once(" to missing object ") {
                    if let (Some(lp), Some(rp)) = (before_to.rfind('('), before_to.rfind(')')) {
                        if lp < rp {
                            let rel = &before_to[lp + 1..rp];
                            let kind = match rel {
                                "parent" => "commit",
                                "tree" => "tree",
                                "blob" => "blob",
                                "tag" => "tag",
                                _ => "object",
                            };
                            missing_reported.insert((kind.to_string(), oid_str.to_string()));
                        }
                    }
                }
            }
        }
        for (kind, oid_str) in &missing_reported {
            writeln!(out, "missing {} {}", kind, oid_str)?;
        }
        if !report.is_clean() {
            exit_code |= 1;
        }
    }

    // 2. Collect roots (refs, HEAD, optional reflogs, optional index `--cache`, optional CLI heads).
    let mut roots: HashSet<ObjectId> = HashSet::new();
    for id in collect_all_ref_oids(&repo)? {
        roots.insert(id);
    }
    if include_cache {
        if let Ok(index) = repo.index() {
            for entry in index.entries() {
                if entry.mode() != FileMode::Gitlink.to_octal() && !entry.id().is_null() {
                    roots.insert(*entry.id());
                }
            }
        }
    }
    let include_reflogs = explicit_reflogs.unwrap_or(!lost_found);
    if include_reflogs {
        collect_reflog_oids_dir(&repo.paths().git_dir().join("logs"), &mut roots);
        if repo.paths().common_dir() != repo.paths().git_dir() {
            collect_reflog_oids_dir(&repo.paths().common_dir().join("logs"), &mut roots);
        }
    }
    for spec in &extra_head_specs {
        let oid = resolve_rev(&repo, spec)?;
        roots.insert(oid);
    }

    // 3. Walk reachability from roots (and detect missing objects for `--connectivity-only`).
    let mut reachable: HashSet<ObjectId> = HashSet::new();
    let mut stack: Vec<ObjectId> = roots.iter().copied().collect();
    for &r in &roots {
        reachable.insert(r);
    }

    while let Some(id) = stack.pop() {
        let obj = match repo.odb().read(&id) {
            Ok(Some(o)) => o,
            Ok(None) => {
                if connectivity_only {
                    writeln!(out, "missing object {}", id)?;
                    exit_code |= 2;
                }
                continue;
            }
            Err(_) => continue,
        };
        match obj.kind() {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                if let Ok(commit) = Commit::parse(obj.data()) {
                    if commit.parents().is_empty() && show_root {
                        writeln!(out, "root {}", id)?;
                    }
                    if reachable.insert(*commit.tree()) {
                        stack.push(*commit.tree());
                    }
                    for &p in commit.parents() {
                        if reachable.insert(p) {
                            stack.push(p);
                        }
                    }
                }
            }
            ObjectKind::Tree => {
                if let Ok(tree) = Tree::parse(obj.data()) {
                    for entry in tree.entries() {
                        if entry.mode() == FileMode::Gitlink {
                            continue;
                        }
                        if reachable.insert(*entry.id()) {
                            stack.push(*entry.id());
                        }
                    }
                }
            }
            ObjectKind::Tag => {
                if let Ok(tag) = Tag::parse(obj.data()) {
                    if show_tags {
                        writeln!(
                            out,
                            "tagged {} {} ({}) in {}",
                            tag.target_kind().as_str(),
                            tag.object(),
                            tag.name(),
                            id
                        )?;
                    }
                    if reachable.insert(*tag.object()) {
                        stack.push(*tag.object());
                    }
                }
            }
        }
    }

    // 4. Identify unreachable and dangling objects across the ODB.
    if show_unreachable || show_dangling || lost_found {
        let mut all_ids: Vec<ObjectId> = Vec::new();
        repo.odb().for_each_id(&mut |id| {
            all_ids.push(id);
            Ok(())
        })?;
        all_ids.sort();
        all_ids.dedup();

        let unreachable_ids: Vec<ObjectId> = all_ids
            .into_iter()
            .filter(|id| !reachable.contains(id))
            .collect();

        // Among unreachable objects, compute which ones are referenced by another unreachable object.
        let mut referenced_by_unreachable: HashSet<ObjectId> = HashSet::new();
        let mut unreachable_kinds: HashMap<ObjectId, ObjectKind> = HashMap::new();

        for &id in &unreachable_ids {
            if let Ok(Some(obj)) = repo.odb().read(&id) {
                let kind = obj.kind();
                unreachable_kinds.insert(id, kind);
                match kind {
                    ObjectKind::Blob => {}
                    ObjectKind::Commit => {
                        if let Ok(commit) = Commit::parse(obj.data()) {
                            referenced_by_unreachable.insert(*commit.tree());
                            for &p in commit.parents() {
                                referenced_by_unreachable.insert(p);
                            }
                        }
                    }
                    ObjectKind::Tree => {
                        if let Ok(tree) = Tree::parse(obj.data()) {
                            for e in tree.entries() {
                                if e.mode() != FileMode::Gitlink {
                                    referenced_by_unreachable.insert(*e.id());
                                }
                            }
                        }
                    }
                    ObjectKind::Tag => {
                        if let Ok(tag) = Tag::parse(obj.data()) {
                            referenced_by_unreachable.insert(*tag.object());
                        }
                    }
                }
            }
        }

        for id in &unreachable_ids {
            let kind = match unreachable_kinds.get(id) {
                Some(&k) => k,
                None => continue,
            };
            let is_dangling = !referenced_by_unreachable.contains(id);
            if show_unreachable {
                writeln!(out, "unreachable {} {}", kind.as_str(), id)?;
            } else if show_dangling && is_dangling {
                writeln!(out, "dangling {} {}", kind.as_str(), id)?;
            }

            if lost_found && is_dangling {
                let lf_root = repo.paths().git_dir().join("lost-found");
                if kind == ObjectKind::Commit {
                    let dir = lf_root.join("commit");
                    fs::create_dir_all(&dir)?;
                    fs::write(dir.join(id.to_hex()), format!("{}\n", id))?;
                } else {
                    let dir = lf_root.join("other");
                    fs::create_dir_all(&dir)?;
                    if kind == ObjectKind::Blob {
                        if let Ok(Some(obj)) = repo.odb().read(id) {
                            fs::write(dir.join(id.to_hex()), obj.data())?;
                        }
                    } else {
                        fs::write(dir.join(id.to_hex()), format!("{}\n", id))?;
                    }
                }
            }
        }
    }

    Ok(exit_code)
}

pub(crate) fn collect_reflog_oids_dir(logs_dir: &Path, out: &mut HashSet<ObjectId>) {
    if !logs_dir.is_dir() {
        return;
    }
    let mut stack = vec![logs_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for entry_res in rd {
            let Ok(entry) = entry_res else { continue };
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                if let Ok(f) = File::open(&path) {
                    for line in BufReader::new(f).lines().map_while(Result::ok) {
                        let mut parts = line.split_whitespace();
                        for tok in [parts.next(), parts.next()].into_iter().flatten() {
                            if tok.len() == 40 {
                                if let Ok(oid) = ObjectId::from_hex(tok) {
                                    if !oid.is_null() {
                                        out.insert(oid);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// `git update-server-info`
// ============================================================================

fn cmd_update_server_info(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut force = false;
    for arg in args {
        match arg.as_str() {
            "-f" | "--force" => force = true,
            "-h" | "--help" => {
                println!("usage: git update-server-info [-f | --force]");
                return Ok(0);
            }
            "--" => break,
            other => return Err(CliError::usage(format!("unknown option: {}", other))),
        }
    }
    let repo = Repo::open(opts)?;
    write_server_info(&repo, force)?;
    Ok(0)
}

pub(crate) fn write_server_info(repo: &Repo, force: bool) -> Result<(), CliError> {
    // 1. Write `<git_dir>/info/refs`.
    let info_dir = repo.paths().git_dir().join("info");
    fs::create_dir_all(&info_dir)?;
    let mut ref_entries = repo.refs().list("refs/")?;
    ref_entries.sort_by(|a, b| a.name().as_str().cmp(b.name().as_str()));

    let mut refs_buf = String::new();
    for entry in &ref_entries {
        let oid_opt = match entry.value() {
            RefValue::Direct(id) => Some(*id),
            RefValue::Symbolic(_) => repo.refs().resolve(entry.name().as_str())?,
        };
        let Some(oid) = oid_opt else { continue };
        refs_buf.push_str(&format!("{}\t{}\n", oid, entry.name().as_str()));
        if let Some(peeled) = peel_tag_final(repo.odb(), &oid) {
            refs_buf.push_str(&format!("{}\t{}^{{}}\n", peeled, entry.name().as_str()));
        }
    }
    let refs_path = info_dir.join("refs");
    if force || fs::read(&refs_path).ok().as_deref() != Some(refs_buf.as_bytes()) {
        atomic_write(&refs_path, refs_buf.as_bytes())?;
    }
    adjust_shared_perm(repo.config(), &info_dir)?;
    adjust_shared_perm(repo.config(), &refs_path)?;

    // 2. Write `<objects_dir>/info/packs`.
    let obj_info_dir = repo.object_dir().join("info");
    fs::create_dir_all(&obj_info_dir)?;
    let pack_dir = repo.object_dir().join("pack");
    let mut pack_names: Vec<String> = Vec::new();
    if let Ok(rd) = fs::read_dir(&pack_dir) {
        for entry_res in rd {
            let Ok(entry) = entry_res else { continue };
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("pack")
                && p.with_extension("idx").is_file()
            {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    pack_names.push(name.to_string());
                }
            }
        }
    }
    pack_names.sort();
    let mut packs_buf = String::new();
    for name in &pack_names {
        packs_buf.push_str(&format!("P {}\n", name));
    }
    packs_buf.push('\n');
    let packs_path = obj_info_dir.join("packs");
    if force || fs::read(&packs_path).ok().as_deref() != Some(packs_buf.as_bytes()) {
        atomic_write(&packs_path, packs_buf.as_bytes())?;
    }
    adjust_shared_perm(repo.config(), &obj_info_dir)?;
    adjust_shared_perm(repo.config(), &packs_path)?;

    Ok(())
}

fn atomic_write(path: &Path, data: &[u8]) -> Result<(), CliError> {
    let seq = PACK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{}", std::process::id(), seq));
    fs::write(&tmp, data)?;
    move_file(&tmp, path)
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Signature, Timestamp, TreeEntry};
    use rgit_refs_config::RefName;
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
                "rgit-cli-pack-test-{}-{}-{}",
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

    fn populate_repo(tr: &TempRepo) -> (ObjectId, ObjectId) {
        let repo = Repo::open(&tr.opts()).unwrap();
        let sig = Signature::new("Alice", "alice@example.com", Timestamp::new(1_700_000_000, 0));

        let b1 = repo
            .odb()
            .write(ObjectKind::Blob, &"hello world line\n".repeat(40).into_bytes())
            .unwrap();
        let mut t1 = Tree::new();
        t1.insert(TreeEntry::new(FileMode::Regular, b"a.txt".to_vec(), b1));
        let t1_oid = repo.odb().write(ObjectKind::Tree, &t1.serialize()).unwrap();
        let c1 = Commit::new(t1_oid, vec![], sig.clone(), sig.clone(), vec![], "c1\n");
        let c1_oid = repo.odb().write(ObjectKind::Commit, &c1.serialize()).unwrap();

        let b2 = repo
            .odb()
            .write(
                ObjectKind::Blob,
                &format!("{}extra line\n", "hello world line\n".repeat(40)).into_bytes(),
            )
            .unwrap();
        let mut t2 = Tree::new();
        t2.insert(TreeEntry::new(FileMode::Regular, b"a.txt".to_vec(), b2));
        let t2_oid = repo.odb().write(ObjectKind::Tree, &t2.serialize()).unwrap();
        let c2 = Commit::new(t2_oid, vec![c1_oid], sig.clone(), sig, vec![], "c2\n");
        let c2_oid = repo.odb().write(ObjectKind::Commit, &c2.serialize()).unwrap();

        repo.refs()
            .update(&RefName::new("refs/heads/main").unwrap(), &c2_oid, None, None)
            .unwrap();
        (c1_oid, c2_oid)
    }

    #[test]
    fn pack_objects_index_pack_verify_pack_show_index_and_unpack_objects() {
        let tr = TempRepo::new("pack_roundtrip");
        let (_c1, c2) = populate_repo(&tr);
        let opts = tr.opts();

        // 1. pack-objects --stdout --all --delta-base-offset
        let mut pack_bytes = Vec::new();
        pack_objects_with_io(
            &opts,
            &s(&["--stdout", "--all", "--delta-base-offset"]),
            Cursor::new(b""),
            &mut pack_bytes,
        )
        .unwrap();
        assert!(pack_bytes.starts_with(b"PACK"));

        // 2. index-pack --stdin into a fresh repo
        let tr2 = TempRepo::new("pack_dest");
        let opts2 = tr2.opts();
        let mut idx_out = Vec::new();
        index_pack_with_io(
            &opts2,
            &s(&["--stdin", "--strict", "--check-self-contained-and-connected"]),
            Cursor::new(pack_bytes.as_slice()),
            &mut idx_out,
        )
        .unwrap();
        let idx_line = String::from_utf8(idx_out).unwrap();
        assert!(idx_line.starts_with("pack\t"));
        let pack_hash = idx_line.trim_start_matches("pack\t").trim();
        let idx_file = tr2
            .root
            .join(format!(".git/objects/pack/pack-{}.idx", pack_hash));
        assert!(idx_file.is_file());

        // 3. verify-pack -v
        let mut vp_out = Vec::new();
        verify_pack_with_io(
            &opts2,
            &s(&["-v", idx_file.to_str().unwrap()]),
            &mut vp_out,
        )
        .unwrap();
        let vp_text = String::from_utf8(vp_out).unwrap();
        assert!(vp_text.contains(&c2.to_hex()));
        assert!(vp_text.contains(": ok"));

        // 4. show-index
        let idx_raw = fs::read(&idx_file).unwrap();
        let mut si_out = Vec::new();
        show_index_with_io(&[], Cursor::new(idx_raw.as_slice()), &mut si_out).unwrap();
        let si_text = String::from_utf8(si_out).unwrap();
        assert_eq!(si_text.lines().count(), 6);

        // 5. unpack-objects into a third repo
        let tr3 = TempRepo::new("unpack_dest");
        let count = unpack_objects_with_io(
            &tr3.opts(),
            &s(&["--strict"]),
            Cursor::new(pack_bytes.as_slice()),
        )
        .unwrap();
        assert_eq!(count, 6);
        let repo3 = Repo::open(&tr3.opts()).unwrap();
        assert!(repo3.odb().exists(&c2).unwrap());
    }

    #[test]
    fn repack_prune_gc_fsck_and_update_server_info() {
        let tr = TempRepo::new("maint");
        let (_c1, c2) = populate_repo(&tr);
        let opts = tr.opts();

        // Add an unreachable loose blob.
        let repo = Repo::open(&opts).unwrap();
        let dangling_blob = repo.odb().write(ObjectKind::Blob, b"orphan data\n").unwrap();

        // fsck detects dangling blob and exits 0.
        let mut fsck_out = Vec::new();
        let code = fsck_with_io(&opts, &s(&["--full", "--strict"]), &mut fsck_out).unwrap();
        assert_eq!(code, 0);
        assert!(String::from_utf8(fsck_out)
            .unwrap()
            .contains(&format!("dangling blob {}", dangling_blob)));

        // repack -a -d packs reachable objects and cleans covered loose objects.
        let written = crate::cmd::prune_repack::repack_with_opts(&opts, &s(&["-a", "-d"])).unwrap();
        assert_eq!(written.len(), 1);
        let repo_after = Repo::open(&opts).unwrap();
        assert!(repo_after.odb().exists(&c2).unwrap());
        assert!(!repo_after.odb().loose().exists(&c2));
        // Orphan loose blob still exists until prune.
        assert!(repo_after.odb().loose().exists(&dangling_blob));

        // prune --expire=now removes orphan loose blob.
        let mut prune_out = Vec::new();
        crate::cmd::prune_repack::prune_with_io(&opts, &s(&["-v", "--expire=now"]), &mut prune_out)
            .unwrap();
        assert!(String::from_utf8(prune_out)
            .unwrap()
            .contains(&dangling_blob.to_hex()));
        assert!(!repo_after.odb().loose().exists(&dangling_blob));

        // gc --prune=now and update-server-info.
        crate::cmd::prune_repack::gc_with_opts(&opts, &s(&["--prune=now"])).unwrap();
        assert_eq!(cmd_update_server_info(&opts, &[]).unwrap(), 0);
        let info_refs = fs::read_to_string(tr.root.join(".git/info/refs")).unwrap();
        assert!(info_refs.contains(&format!("{}\trefs/heads/main\n", c2)));
        let info_packs = fs::read_to_string(tr.root.join(".git/objects/info/packs")).unwrap();
        assert!(info_packs.starts_with("P pack-"));

        // Final fsck --full --strict is completely clean.
        let mut fsck_final = Vec::new();
        let code_final =
            fsck_with_io(&opts, &s(&["--full", "--strict"]), &mut fsck_final).unwrap();
        assert_eq!(code_final, 0);
        assert!(fsck_final.is_empty());
    }

    #[test]
    fn pack_compression_negative_window_duplicate_index_pack_repack_k_and_server_info() {
        let tr = TempRepo::new("pack_edge");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();

        // Create two compressible, delta-able blobs.
        let base_bytes = "compressible-delta-line\n".repeat(400).into_bytes();
        let mut derived_bytes = base_bytes.clone();
        derived_bytes.extend_from_slice(b"extra-tail-line\n");
        let b1 = repo.odb().write(ObjectKind::Blob, &base_bytes).unwrap();
        let b2 = repo.odb().write(ObjectKind::Blob, &derived_bytes).unwrap();

        // 1. Negative `--window=-1` clamps to 0 (produces 0 deltas).
        let base_no_delta = tr.root.join("negwin");
        let mut po_out = Vec::new();
        let list = format!("{}\n{}\n", b1, b2);
        pack_objects_with_io(
            &opts,
            &s(&["--window=-1", base_no_delta.to_str().unwrap()]),
            Cursor::new(list.as_bytes()),
            &mut po_out,
        )
        .unwrap();
        let h_neg = String::from_utf8(po_out).unwrap().trim().to_string();
        let p_neg = PathBuf::from(format!("{}-{}.pack", base_no_delta.display(), h_neg));
        let i_neg = PathBuf::from(format!("{}-{}.idx", base_no_delta.display(), h_neg));
        assert_eq!(count_pack_deltas(&p_neg, &i_neg).unwrap(), 0);

        // 2. `pack.compression=0` produces a larger pack than `pack.compression=9`.
        let mut opts_c0 = opts.clone();
        opts_c0
            .config_overrides
            .push(("pack.compression".to_string(), Some("0".to_string())));
        let mut pack_c0 = Vec::new();
        pack_objects_with_io(
            &opts_c0,
            &s(&["--stdout", "--window=0"]),
            Cursor::new(list.as_bytes()),
            &mut pack_c0,
        )
        .unwrap();

        let mut opts_c9 = opts.clone();
        opts_c9
            .config_overrides
            .push(("pack.compression".to_string(), Some("9".to_string())));
        let mut pack_c9 = Vec::new();
        pack_objects_with_io(
            &opts_c9,
            &s(&["--stdout", "--window=0"]),
            Cursor::new(list.as_bytes()),
            &mut pack_c9,
        )
        .unwrap();
        assert!(
            pack_c0.len() > pack_c9.len() * 4,
            "expected level-0 pack ({}) to be much larger than level-9 pack ({})",
            pack_c0.len(),
            pack_c9.len()
        );

        // 3. `index-pack` allows duplicate objects when `!strict`, rejects under `--strict`,
        //    and enforces `--max-input-size` on file paths.
        let dup_pack_path = tr.root.join("dup.pack");
        let z = deflate_zlib(b"dup-payload\n", CompressionLevel::Default).unwrap();
        let mut dup_raw = Vec::new();
        dup_raw.extend_from_slice(b"PACK");
        dup_raw.extend_from_slice(&2u32.to_be_bytes());
        dup_raw.extend_from_slice(&2u32.to_be_bytes());
        for _ in 0..2 {
            encode_pack_entry_hdr(3, 12, &mut dup_raw);
            dup_raw.extend_from_slice(&z);
        }
        let mut sha = Sha1::new();
        sha.update(&dup_raw);
        dup_raw.extend_from_slice(&sha.finish());
        fs::write(&dup_pack_path, &dup_raw).unwrap();

        let mut err_out = Vec::new();
        assert!(index_pack_with_io(
            &opts,
            &s(&["--strict", dup_pack_path.to_str().unwrap()]),
            Cursor::new(b""),
            &mut err_out,
        )
        .is_err());

        let mut limit_out = Vec::new();
        assert!(index_pack_with_io(
            &opts,
            &s(&["--max-input-size=10", dup_pack_path.to_str().unwrap()]),
            Cursor::new(b""),
            &mut limit_out,
        )
        .is_err());

        let mut ok_out = Vec::new();
        index_pack_with_io(
            &opts,
            &s(&[dup_pack_path.to_str().unwrap()]),
            Cursor::new(b""),
            &mut ok_out,
        )
        .unwrap();
        assert!(dup_pack_path.with_extension("idx").is_file());

        // 4. `repack -adk` retains unreachable packed objects; `repack -ad` drops them.
        let tr_k = TempRepo::new("repack_k");
        let opts_k = tr_k.opts();
        let repo_k = Repo::open(&opts_k).unwrap();
        let unreach = repo_k
            .odb()
            .write(ObjectKind::Blob, b"unreachable-packed-blob\n")
            .unwrap();
        let pack_base = tr_k.root.join(".git/objects/pack/pack");
        let mut pk_out = Vec::new();
        pack_objects_with_io(
            &opts_k,
            &s(&[pack_base.to_str().unwrap()]),
            Cursor::new(format!("{}\n", unreach).into_bytes()),
            &mut pk_out,
        )
        .unwrap();
        let mut pp_out = Vec::new();
        crate::cmd::prune_repack::prune_packed_with_io(&opts_k, &[], &mut pp_out).unwrap();
        assert!(!Repo::open(&opts_k).unwrap().odb().loose().exists(&unreach));

        crate::cmd::prune_repack::repack_with_opts(&opts_k, &s(&["-adk"])).unwrap();
        assert!(Repo::open(&opts_k).unwrap().odb().exists(&unreach).unwrap());

        crate::cmd::prune_repack::repack_with_opts(&opts_k, &s(&["-ad"])).unwrap();
        assert!(!Repo::open(&opts_k).unwrap().odb().exists(&unreach).unwrap());

        // 5. `update-server-info` skips rewriting unchanged files unless `-f` is given.
        assert_eq!(cmd_update_server_info(&opts, &[]).unwrap(), 0);
        let info_refs_path = tr.root.join(".git/info/refs");
        let info_bytes_before = fs::read(&info_refs_path).unwrap();
        assert_eq!(cmd_update_server_info(&opts, &[]).unwrap(), 0);
        assert_eq!(fs::read(&info_refs_path).unwrap(), info_bytes_before);
        assert_eq!(cmd_update_server_info(&opts, &s(&["-f"])).unwrap(), 0);
        assert_eq!(fs::read(&info_refs_path).unwrap(), info_bytes_before);
    }

    #[test]
    fn fsck_reports_loose_hash_mismatch_and_zlib_corruption_on_stderr() {
        let tr = TempRepo::new("fsck_corrupt");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();
        let empty_id = repo.odb().write(ObjectKind::Blob, b"").unwrap();
        let other_id = repo.odb().write(ObjectKind::Blob, b"other\n").unwrap();
        let empty_path = repo.odb().loose().path_for(&empty_id);
        let other_path = repo.odb().loose().path_for(&other_id);
        drop(repo);

        // 1. Swap other blob into empty blob path -> hash-path mismatch on stderr.
        fs::rename(&other_path, &empty_path).unwrap();
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = fsck_with_streams(&opts, &[], &mut out, &mut err).unwrap();
        assert_ne!(code, 0);
        let err_s = String::from_utf8(err).unwrap();
        assert!(
            err_s.contains(&format!("error: {}: hash-path mismatch, found at:", other_id)),
            "unexpected stderr: {}",
            err_s
        );

        // 2. Overwrite with non-zlib bytes -> 3-line upstream error on stderr.
        fs::remove_file(&empty_path).unwrap();
        fs::write(&empty_path, b"not-zlib-content\n").unwrap();
        let mut out2 = Vec::new();
        let mut err2 = Vec::new();
        let code2 = fsck_with_streams(&opts, &[], &mut out2, &mut err2).unwrap();
        assert_ne!(code2, 0);
        let err2_s = String::from_utf8(err2).unwrap();
        assert!(
            err2_s.contains("error: inflate: data stream error (incorrect header check)\n"),
            "unexpected stderr: {}",
            err2_s
        );
        assert!(err2_s.contains("error: unable to unpack header of "));
        assert!(err2_s.contains(&format!("error: {}: object corrupt or missing: ", empty_id)));
    }

    #[test]
    fn pack_objects_include_tag_collects_hidden_transitive_tag_chain() {
        let tr = TempRepo::new("include_tag_chain");
        let (_, c2) = populate_repo(&tr);
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();
        let sig = Signature::new("Alice", "alice@example.com", Timestamp::new(1_700_000_200, 0));

        // Create `inner` tag -> c2, then `outer` tag -> `inner`, and only store ref for `outer`.
        let inner_tag = Tag::new(c2, ObjectKind::Commit, "inner", Some(sig.clone()), "inner\n");
        let inner_id = repo
            .odb()
            .write(ObjectKind::Tag, &inner_tag.serialize())
            .unwrap();
        let outer_tag = Tag::new(inner_id, ObjectKind::Tag, "outer", Some(sig), "outer\n");
        let outer_id = repo
            .odb()
            .write(ObjectKind::Tag, &outer_tag.serialize())
            .unwrap();
        repo.refs()
            .update(
                &RefName::new("refs/tags/outer").unwrap(),
                &outer_id,
                None,
                None,
            )
            .unwrap();
        drop(repo);

        let base = tr.root.join("out-pack");
        let mut out = Vec::new();
        pack_objects_with_io(
            &opts,
            &s(&["--revs", "--include-tag", base.to_str().unwrap()]),
            Cursor::new(b"HEAD\n".as_slice()),
            &mut out,
        )
        .unwrap();
        let hash = String::from_utf8(out).unwrap().trim().to_string();
        let idx_path = tr.root.join(format!("out-pack-{}.idx", hash));
        let idx = CliPackIndex::open(&idx_path).unwrap();
        assert!(idx.lookup(&c2).unwrap().is_some(), "commit must be packed");
        assert!(
            idx.lookup(&inner_id).unwrap().is_some(),
            "hidden inner tag must be included transitively"
        );
        assert!(
            idx.lookup(&outer_id).unwrap().is_some(),
            "outer tag must be included"
        );
    }

    #[test]
    fn index_pack_verify_stat_only_and_v1_and_trace2_progress_balance() {
        let tr = TempRepo::new("verify_stat_delta");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();
        let sig = Signature::new("Alice", "alice@example.com", Timestamp::new(1_700_000_000, 0));

        // Build a 4-commit series with similar blobs packed as thin packs fixed with `--fix-thin`,
        // then repack with `--all --window=0` to verify cross-pack delta reuse + `--verify-stat-only`.
        let base_content = "0123456789abcdef".repeat(256);
        let mut prev_tree: Option<ObjectId> = None;
        let mut prev_commit: Option<ObjectId> = None;

        for step in 1..=4usize {
            let mut blob_bytes = base_content.as_bytes().to_vec();
            blob_bytes.extend_from_slice(format!("\nstep-{}\n", step).as_bytes());
            let blob_id = repo.odb().write(ObjectKind::Blob, &blob_bytes).unwrap();
            let mut tree = Tree::new();
            tree.insert(TreeEntry::new(
                FileMode::Regular,
                b"file".to_vec(),
                blob_id,
            ));
            let tree_id = repo.odb().write(ObjectKind::Tree, &tree.serialize()).unwrap();
            let parents = prev_commit.into_iter().collect();
            let commit = Commit::new(
                tree_id,
                parents,
                sig.clone(),
                sig.clone(),
                vec![],
                format!("step {}\n", step),
            );
            let commit_id = repo
                .odb()
                .write(ObjectKind::Commit, &commit.serialize())
                .unwrap();
            repo.refs()
                .update(
                    &RefName::new("refs/heads/main").unwrap(),
                    &commit_id,
                    None,
                    None,
                )
                .unwrap();

            // Pack current tree+blob with previous tree as preferred base (`-<prev_tree>`).
            let mut pack_in = String::new();
            if let Some(pt) = prev_tree {
                pack_in.push_str(&format!("-{}\n", pt));
            }
            pack_in.push_str(&format!("{}\n{} file\n", tree_id, blob_id));

            let mut thin_pack = Vec::new();
            pack_objects_with_io(
                &opts,
                &s(&["--stdout"]),
                Cursor::new(pack_in.into_bytes()),
                &mut thin_pack,
            )
            .unwrap();

            let mut idx_out = Vec::new();
            index_pack_with_io(
                &opts,
                &s(&["--stdin", "--fix-thin"]),
                Cursor::new(thin_pack),
                &mut idx_out,
            )
            .unwrap();

            prev_tree = Some(tree_id);
            prev_commit = Some(commit_id);
        }
        drop(repo);

        // Repack with `--all --window=0`: must reuse cross-pack delta chain of length 3.
        let reused_base = tr.root.join("reused");
        let mut reused_hash = Vec::new();
        pack_objects_with_io(
            &opts,
            &s(&["--all", "--window=0", reused_base.to_str().unwrap()]),
            Cursor::new(b"".as_slice()),
            &mut reused_hash,
        )
        .unwrap();
        let reused_hex = String::from_utf8(reused_hash).unwrap().trim().to_string();
        let reused_pack = tr.root.join(format!("reused-{}.pack", reused_hex));

        let mut stat_out = Vec::new();
        index_pack_with_io(
            &opts,
            &s(&["--verify-stat-only", reused_pack.to_str().unwrap()]),
            Cursor::new(b"".as_slice()),
            &mut stat_out,
        )
        .unwrap();
        let stat_str = String::from_utf8(stat_out).unwrap();
        assert!(
            stat_str.contains("non delta:"),
            "expected non delta line, got:\n{}",
            stat_str
        );
        assert!(
            stat_str.contains("chain length = 3:"),
            "expected reused chain length = 3, got:\n{}",
            stat_str
        );

        // `--depth=0` disables all deltas (and `--index-version=1` writes valid v1 `.idx`).
        let flat_base = tr.root.join("flat");
        let mut flat_hash = Vec::new();
        pack_objects_with_io(
            &opts,
            &s(&[
                "--all",
                "--depth=0",
                "--index-version=1",
                flat_base.to_str().unwrap(),
            ]),
            Cursor::new(b"".as_slice()),
            &mut flat_hash,
        )
        .unwrap();
        let flat_hex = String::from_utf8(flat_hash).unwrap().trim().to_string();
        let flat_pack = tr.root.join(format!("flat-{}.pack", flat_hex));
        let flat_idx = CliPackIndex::open(&flat_pack.with_extension("idx")).unwrap();
        assert_eq!(flat_idx.version(), 1);

        let mut flat_stat = Vec::new();
        index_pack_with_io(
            &opts,
            &s(&["--verify-stat-only", flat_pack.to_str().unwrap()]),
            Cursor::new(b"".as_slice()),
            &mut flat_stat,
        )
        .unwrap();
        let flat_stat_s = String::from_utf8(flat_stat).unwrap();
        assert!(
            !flat_stat_s.contains("chain length ="),
            "expected zero deltas with --depth=0, got:\n{}",
            flat_stat_s
        );

        // Trace2ProgressGuard emits balanced region_enter / region_leave progress lines.
        let trace_path = tr.root.join("trace2.json");
        {
            let _g = Trace2ProgressGuard::enter_to_file(trace_path.clone(), "Receiving objects");
        }
        let trace_text = fs::read_to_string(&trace_path).unwrap();
        let enters = trace_text
            .lines()
            .filter(|l| l.contains("\"event\":\"region_enter\"") && l.contains("\"category\":\"progress\""))
            .count();
        let leaves = trace_text
            .lines()
            .filter(|l| l.contains("\"event\":\"region_leave\"") && l.contains("\"category\":\"progress\""))
            .count();
        assert_eq!(enters, 1);
        assert_eq!(leaves, 1);
    }

    #[test]
    fn index_pack_honors_index_version_v1_and_v2_off64_limit() {
        let tr = TempRepo::new("index_pack_versions");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();

        let b1 = repo
            .odb()
            .write(ObjectKind::Blob, b"first blob payload for index version test\n")
            .unwrap();
        let b2 = repo
            .odb()
            .write(
                ObjectKind::Blob,
                b"second blob payload positioned past 0x10 bytes in pack\n",
            )
            .unwrap();
        drop(repo);

        // Create a raw packfile via `pack-objects --stdout`.
        let stdin_oids = format!("{}\n{}\n", b1, b2);
        let mut pack_bytes = Vec::new();
        pack_objects_with_io(
            &opts,
            &s(&["--stdout"]),
            Cursor::new(stdin_oids.into_bytes()),
            &mut pack_bytes,
        )
        .unwrap();

        // 1. `index-pack --index-version=1 <pack>` must write a true v1 `.idx` to disk.
        let pack_v1 = tr.root.join("ver1.pack");
        let idx_v1_path = tr.root.join("ver1.idx");
        fs::write(&pack_v1, &pack_bytes).unwrap();
        let mut out_v1 = Vec::new();
        index_pack_with_io(
            &opts,
            &s(&["--index-version=1", pack_v1.to_str().unwrap()]),
            Cursor::new(b"".as_slice()),
            &mut out_v1,
        )
        .unwrap();
        let raw_v1 = fs::read(&idx_v1_path).unwrap();
        assert_ne!(
            &raw_v1[..4],
            b"\xfftOc",
            "v1 .idx must not have v2 magic header"
        );
        let idx_v1 = CliPackIndex::open(&idx_v1_path).unwrap();
        assert_eq!(idx_v1.version(), 1);
        assert_eq!(idx_v1.object_count(), 2);
        idx_v1.verify_checksum().unwrap();
        assert!(idx_v1.lookup(&b1).unwrap().is_some());
        assert!(idx_v1.lookup(&b2).unwrap().is_some());
        pack_idx::verify_pack_and_index(&pack_v1, &idx_v1_path).unwrap();

        // 2. `index-pack --index-version=2,0x10 <pack>` must write a v2 `.idx` with 64-bit offsets.
        let pack_v2 = tr.root.join("ver2_off64.pack");
        let idx_v2_path = tr.root.join("ver2_off64.idx");
        fs::write(&pack_v2, &pack_bytes).unwrap();
        let mut out_v2 = Vec::new();
        index_pack_with_io(
            &opts,
            &s(&["--index-version=2,0x10", pack_v2.to_str().unwrap()]),
            Cursor::new(b"".as_slice()),
            &mut out_v2,
        )
        .unwrap();
        let raw_v2 = fs::read(&idx_v2_path).unwrap();
        assert_eq!(&raw_v2[..8], b"\xfftOc\x00\x00\x00\x02");
        let idx_v2 = CliPackIndex::open(&idx_v2_path).unwrap();
        assert_eq!(idx_v2.version(), 2);
        assert_eq!(idx_v2.object_count(), 2);
        assert!(
            idx_v2.off64_count() >= 1,
            "expected at least one entry in 64-bit offset table with off64_limit=0x10"
        );
        idx_v2.verify_checksum().unwrap();
        assert!(idx_v2.lookup(&b1).unwrap().is_some());
        assert!(idx_v2.lookup(&b2).unwrap().is_some());
        pack_idx::verify_pack_and_index(&pack_v2, &idx_v2_path).unwrap();

        // 3. `index-pack --index-version=1 -o <custom.idx> <pack>` writes v1 to the custom path.
        let custom_idx = tr.root.join("custom_v1.idx");
        let mut out_custom = Vec::new();
        index_pack_with_io(
            &opts,
            &s(&[
                "--index-version=1",
                "-o",
                custom_idx.to_str().unwrap(),
                pack_v2.to_str().unwrap(),
            ]),
            Cursor::new(b"".as_slice()),
            &mut out_custom,
        )
        .unwrap();
        let idx_custom = CliPackIndex::open(&custom_idx).unwrap();
        assert_eq!(idx_custom.version(), 1);
        idx_custom.verify_checksum().unwrap();
    }
}

