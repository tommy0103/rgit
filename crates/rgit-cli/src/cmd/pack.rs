//! Packfile plumbing and database verification subcommands:
//! `pack-objects`, `index-pack`, `unpack-objects`, `verify-pack`, `show-index`,
//! `fsck`, `update-server-info` (with `repack`, `prune`, `prune-packed`, `gc`
//! routed to `cmd::prune_repack`).
//!
//! The `pack-objects` positive reachability walk reads through
//! [`PackObjectSource::read_reachable_object`]: on the healthy `Repo` path a missing object
//! is handed once to `rgit_transport::lazy_fetch_objects` (client `GIT_NO_LAZY_FETCH`
//! policy) and retried, while the tolerant `.idx` v1 fallback remains a pure local read.

use crate::cli_util::{adjust_shared_perm, resolve_rev, CliError};
use crate::cmd::pack_idx::{self, CliPackIndex, IdxEntry, IndexVersionSpec, TolerantPackStore};
use crate::cmd::transport::{
    extract_fsck_msg_id, FsckMode, FsckSeverity, ObjectIssue, TransferFsckPolicy,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_hash_zlib::{crc32, deflate_zlib, CompressionLevel, InflateStream, Sha1};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::delta::{create_delta, DeltaIndex};
use rgit_odb_pack::{
    fsck, unpack_objects, FsckOptions, Odb, PackWriter, PackWriterOptions, UnpackObjectsOptions,
};
use rgit_refs_config::{Config, RefStore, RefValue, RepoPaths};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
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

fn opts_without_chdirs(opts: &GlobalOpts) -> GlobalOpts {
    let mut cloned = opts.clone();
    cloned.chdirs.clear();
    cloned
}

/// Unified object/pack source for `pack-objects` that uses the fast `Repo` path on healthy v2
/// repositories and transparently falls back to `TolerantPackStore` when `.idx` v1 packs exist.
enum PackObjectSource {
    Normal(Repo),
    Tolerant {
        config: Config,
        refs: RefStore,
        store: TolerantPackStore,
    },
}

impl PackObjectSource {
    fn open(opts: &GlobalOpts) -> Result<Self, CliError> {
        match Repo::open(opts) {
            Ok(repo) => Ok(Self::Normal(repo)),
            Err(open_err) => {
                let no_chdir = opts_without_chdirs(opts);
                let Ok((paths, _cwd, obj_dir)) = Repo::open_paths_for_inspection(&no_chdir) else {
                    return Err(open_err);
                };
                let config = Repo::open_with_config_only(&no_chdir)?;
                let refs = RefStore::open(&paths)?;
                let store = TolerantPackStore::open(&obj_dir)?;
                Ok(Self::Tolerant {
                    config,
                    refs,
                    store,
                })
            }
        }
    }

    fn config(&self) -> &Config {
        match self {
            Self::Normal(r) => r.config(),
            Self::Tolerant { config, .. } => config,
        }
    }

    fn refs(&self) -> &RefStore {
        match self {
            Self::Normal(r) => r.refs(),
            Self::Tolerant { refs, .. } => refs,
        }
    }

    fn read_object(&self, oid: &ObjectId) -> Result<Option<(ObjectKind, Vec<u8>)>, CliError> {
        match self {
            Self::Normal(r) => Ok(r.odb().read(oid)?.map(|o| (o.kind(), o.into_data()))),
            Self::Tolerant { store, .. } => store.read(oid),
        }
    }

    /// Reads an object for the positive `pack-objects` reachability walk, lazily fetching a
    /// missing object through the client promisor policy before retrying.
    ///
    /// Only the healthy [`Repo`] path participates. The tolerant `.idx` v1 fallback keeps its
    /// pure local read semantics. The promisor helper owns `GIT_NO_LAZY_FETCH` and prints its
    /// own diagnostics; a helper failure is propagated, while a successful fetch that still
    /// cannot supply the object returns `None` so the caller keeps the plain missing-object
    /// fatal.
    fn read_reachable_object(
        &self,
        oid: &ObjectId,
    ) -> Result<Option<(ObjectKind, Vec<u8>)>, CliError> {
        if let Some(obj) = self.read_object(oid)? {
            return Ok(Some(obj));
        }
        let Self::Normal(repo) = self else {
            return Ok(None);
        };
        rgit_transport::lazy_fetch_objects(repo.paths(), repo.odb(), &[*oid])?;
        self.read_object(oid)
    }

    fn loose_exists(&self, oid: &ObjectId) -> bool {
        match self {
            Self::Normal(r) => r.odb().loose().path_for(oid).is_file(),
            Self::Tolerant { store, .. } => store.loose().path_for(oid).is_file(),
        }
    }

    fn loose_for_each_id(&self, f: &mut dyn FnMut(ObjectId)) -> Result<(), CliError> {
        match self {
            Self::Normal(r) => {
                r.odb().loose().for_each_id(&mut |id| {
                    f(id);
                    Ok(())
                })?;
            }
            Self::Tolerant { store, .. } => {
                store.loose().for_each_id(&mut |id| {
                    f(id);
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    fn local_packs(&self) -> Vec<(PathBuf, PathBuf)> {
        match self {
            Self::Normal(r) => r
                .odb()
                .packs()
                .iter()
                .map(|p| {
                    let pp = p.pack_path().to_path_buf();
                    let ip = pp.with_extension("idx");
                    (pp, ip)
                })
                .collect(),
            Self::Tolerant { store, .. } => store
                .packs()
                .iter()
                .filter(|p| p.pack_file.is_some())
                .map(|p| (p.pack_path.clone(), p.idx_path.clone()))
                .collect(),
        }
    }

    fn collect_all_ref_oids(&self) -> Result<Vec<ObjectId>, CliError> {
        let mut oids = Vec::new();
        let mut seen = HashSet::new();
        for entry in self.refs().list("")? {
            let oid_opt = match entry.value() {
                RefValue::Direct(id) => Some(*id),
                RefValue::Symbolic(_) => self.refs().resolve(entry.name().as_str())?,
            };
            if let Some(id) = oid_opt {
                if !id.is_null() && seen.insert(id) {
                    oids.push(id);
                }
            }
        }
        if let Ok(Some(head_id)) = self.refs().resolve("HEAD") {
            if !head_id.is_null() && seen.insert(head_id) {
                oids.push(head_id);
            }
        }
        Ok(oids)
    }

    fn resolve_rev_spec(&self, spec: &str) -> Result<ObjectId, CliError> {
        match self {
            Self::Normal(r) => resolve_rev(r, spec),
            Self::Tolerant { refs, store, .. } => {
                if spec.len() == 40 {
                    if let Ok(id) = ObjectId::from_hex(spec) {
                        return Ok(id);
                    }
                }
                for cand in [
                    spec.to_string(),
                    format!("refs/{}", spec),
                    format!("refs/heads/{}", spec),
                    format!("refs/tags/{}", spec),
                    format!("refs/remotes/{}", spec),
                ] {
                    if let Ok(Some(id)) = refs.resolve(&cand) {
                        return Ok(id);
                    }
                }
                let matches = store.resolve_prefix(spec)?;
                if matches.len() == 1 {
                    return Ok(matches[0]);
                }
                Err(CliError::fatal(format!(
                    "ambiguous argument '{}': unknown revision",
                    spec
                )))
            }
        }
    }
}

/// Walks an annotated tag chain starting at `start_oid` and returns every intermediate tag OID
/// `[start_oid, ...]` if the peeled target (or an intermediate tag) is already in `included`.
fn collect_included_tag_chain(
    source: &PackObjectSource,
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
        let (kind, data) = source.read_object(&cur).ok()??;
        if kind != ObjectKind::Tag {
            return None;
        }
        let tag = Tag::parse(&data).ok()?;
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
    source: &PackObjectSource,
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
            let Some((kind, data)) = source.read_object(&id)? else {
                continue;
            };
            match kind {
                ObjectKind::Blob => {}
                ObjectKind::Commit => {
                    if let Ok(commit) = Commit::parse(&data) {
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
                    if let Ok(tree) = Tree::parse(&data) {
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
                    if let Ok(tag) = Tag::parse(&data) {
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
        let Some((kind, data)) = source.read_reachable_object(&id)? else {
            return Err(CliError::fatal(format!("missing object {}", id)));
        };
        if let Some(h) = hint {
            hints.entry(id).or_insert(h);
        }
        ordered.push(id);
        match kind {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                let commit = Commit::parse(&data)?;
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
                let tree = Tree::parse(&data)?;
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
                let tag = Tag::parse(&data)?;
                let target = *tag.object();
                if !excluded.contains(&target) && visited.insert(target) {
                    stack.push((target, None));
                }
            }
        }
    }

    Ok((ordered, hints))
}

/// Writes a pack containing every object reachable from `positive` but not from `negative`.
///
/// This is the shared reachability walker for `git pack-objects` and `git bundle create`:
/// it reuses [`PackObjectSource::open`] (healthy [`Repo`] fast path plus tolerant `.idx` v1
/// fallback) and [`collect_reachable_objects_excluding`] (path hints included) instead of
/// growing a second traversal. The finished `.pack` path is returned; callers stream it
/// into their destination and own cleanup of `out_dir`.
pub(crate) fn write_pack_for_bundle(
    opts: &GlobalOpts,
    positive: &[ObjectId],
    negative: &[ObjectId],
    out_dir: &Path,
) -> Result<PathBuf, CliError> {
    let no_chdir = opts_without_chdirs(opts);
    let source = PackObjectSource::open(&no_chdir)?;
    let (oids, hints) = collect_reachable_objects_excluding(&source, positive, negative)?;
    let mut writer = PackWriter::new(out_dir, PackWriterOptions::default());
    for oid in &oids {
        let (kind, payload) = source
            .read_object(oid)?
            .ok_or_else(|| CliError::fatal(format!("missing object {}", oid)))?;
        writer.add_with_path_hint(kind, *oid, &payload, hints.get(oid).map(|h| h.as_slice()))?;
    }
    Ok(writer.finish()?.pack_path)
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
    let mut stdin_packs = false;
    let mut unpacked = false;
    let mut has_filter = false;
    let mut max_pack_size_cli: Option<u64> = None;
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
    let mut reuse_object = true;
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
            "--stdin" => {
                return Err(CliError::fatal(
                    "disallowed abbreviated or ambiguous option 'stdin'",
                ));
            }
            "--stdin-packs" => {
                stdin_packs = true;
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
            "--reuse-delta" => {
                reuse_delta = true;
                i += 1;
            }
            "--no-reuse-object" => {
                reuse_object = false;
                reuse_delta = false;
                i += 1;
            }
            "--reuse-object" => {
                reuse_object = true;
                i += 1;
            }
            "--unpacked" => {
                unpacked = true;
                i += 1;
            }
            "--delta-islands"
            | "--use-bitmap-index" | "--no-use-bitmap-index" | "--write-bitmap-index"
            | "--no-write-bitmap-index" | "--reflog" | "--indexed-objects" => {
                i += 1;
            }
            "--filter" => {
                let _ = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--filter' requires a value"))?;
                has_filter = true;
                i += 2;
            }
            "--max-pack-size" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--max-pack-size' requires a value"))?;
                max_pack_size_cli = Some(parse_size_arg(v)?);
                i += 2;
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
            other if other.starts_with("--max-pack-size=") => {
                max_pack_size_cli = Some(parse_size_arg(&other["--max-pack-size=".len()..])?);
                i += 1;
            }
            other if other.starts_with("--filter=") => {
                has_filter = true;
                i += 1;
            }
            other
                if other.starts_with("--window-memory=")
                    || other.starts_with("--threads=")
                    || other.starts_with("--unpack-unreachable=")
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

    if stdin_packs && has_filter {
        return Err(CliError::fatal(
            "cannot use --filter with --stdin-packs",
        ));
    }
    if stdin_packs && revs_mode {
        return Err(CliError::fatal(
            "cannot use internal rev list with --stdin-packs",
        ));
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

    let source = PackObjectSource::open(opts)?;
    let _ = quiet;
    let local_packs = source.local_packs();

    // Collect candidate OIDs, optional path hints, and optional preferred bases (`-<oid>`).
    let mut oids: Vec<ObjectId> = Vec::new();
    let mut hints: HashMap<ObjectId, Vec<u8>> = HashMap::new();
    let mut preferred_base_roots: Vec<(ObjectId, Option<Vec<u8>>)> = Vec::new();

    if stdin_packs {
        let mut include_names: BTreeSet<String> = BTreeSet::new();
        let mut exclude_names: BTreeSet<String> = BTreeSet::new();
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
            if let Some(ex) = trimmed.strip_prefix('^') {
                exclude_names.insert(ex.to_string());
            } else {
                include_names.insert(trimmed.to_string());
            }
        }

        let mut packs_by_name: HashMap<String, (PathBuf, PathBuf)> = HashMap::new();
        for (pp, ip) in &local_packs {
            if let Some(fname) = pp.file_name().and_then(|s| s.to_str()) {
                packs_by_name.insert(fname.to_string(), (pp.clone(), ip.clone()));
            }
            if let Some(iname) = ip.file_name().and_then(|s| s.to_str()) {
                packs_by_name.insert(iname.to_string(), (pp.clone(), ip.clone()));
            }
        }

        let mut resolved_includes: Vec<PathBuf> = Vec::with_capacity(include_names.len());
        for name in &include_names {
            let Some((_, idx_path)) = packs_by_name.get(name) else {
                return Err(CliError::fatal(format!(
                    "could not find pack '{}'",
                    name
                )));
            };
            resolved_includes.push(idx_path.clone());
        }
        let mut resolved_excludes: Vec<PathBuf> = Vec::with_capacity(exclude_names.len());
        for name in &exclude_names {
            let Some((_, idx_path)) = packs_by_name.get(name) else {
                return Err(CliError::fatal(format!(
                    "could not find pack '{}'",
                    name
                )));
            };
            resolved_excludes.push(idx_path.clone());
        }

        let mut excluded_pack_oids: HashSet<ObjectId> = HashSet::new();
        for idx_path in &resolved_excludes {
            let idx = CliPackIndex::open(idx_path)?;
            for n in 0..idx.object_count() {
                excluded_pack_oids.insert(idx.id_at(n)?);
            }
        }

        let mut seen: HashSet<ObjectId> = HashSet::new();
        for idx_path in &resolved_includes {
            let idx = CliPackIndex::open(idx_path)?;
            for n in 0..idx.object_count() {
                let id = idx.id_at(n)?;
                if !excluded_pack_oids.contains(&id) && seen.insert(id) {
                    oids.push(id);
                }
            }
        }

        if unpacked {
            let mut all_packed_oids: HashSet<ObjectId> = HashSet::new();
            for (_, idx_path) in &local_packs {
                if let Ok(idx) = CliPackIndex::open(idx_path) {
                    for n in 0..idx.object_count() {
                        if let Ok(id) = idx.id_at(n) {
                            all_packed_oids.insert(id);
                        }
                    }
                }
            }
            source.loose_for_each_id(&mut |id| {
                if !all_packed_oids.contains(&id) && seen.insert(id) {
                    oids.push(id);
                }
            })?;
        }
    } else if revs_mode || all_refs {
        let mut positive: Vec<ObjectId> = Vec::new();
        let mut negative: Vec<ObjectId> = Vec::new();
        if all_refs {
            positive.extend(source.collect_all_ref_oids()?);
        }
        if revs_mode {
            let mut negated = false;
            let mut line = String::new();
            loop {
                line.clear();
                if stdin.read_line(&mut line)? == 0 {
                    break;
                }
                let raw_line = line.trim_end_matches(['\r', '\n']);
                if raw_line.is_empty() {
                    break;
                }
                let trimmed = raw_line.trim();
                if trimmed.is_empty() {
                    return Err(CliError::fatal(format!("bad revision '{}'", raw_line)));
                }
                if trimmed == "--not" {
                    negated = !negated;
                    continue;
                }
                if trimmed == "--all" {
                    let refs = source.collect_all_ref_oids()?;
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
                    let oid = source
                        .resolve_rev_spec(neg_spec)
                        .map_err(|_| CliError::fatal(format!("bad revision '{}'", trimmed)))?;
                    if negated {
                        positive.push(oid);
                    } else {
                        negative.push(oid);
                    }
                } else if let Some((left, right)) = trimmed.split_once("..") {
                    if !right.starts_with('.') {
                        let left_spec = if left.is_empty() { "HEAD" } else { left };
                        let right_spec = if right.is_empty() { "HEAD" } else { right };
                        let left_oid = source
                            .resolve_rev_spec(left_spec)
                            .map_err(|_| CliError::fatal(format!("bad revision '{}'", trimmed)))?;
                        let right_oid = source
                            .resolve_rev_spec(right_spec)
                            .map_err(|_| CliError::fatal(format!("bad revision '{}'", trimmed)))?;
                        if negated {
                            positive.push(left_oid);
                            negative.push(right_oid);
                        } else {
                            negative.push(left_oid);
                            positive.push(right_oid);
                        }
                    } else {
                        let oid = source
                            .resolve_rev_spec(trimmed)
                            .map_err(|_| CliError::fatal(format!("bad revision '{}'", trimmed)))?;
                        if negated {
                            negative.push(oid);
                        } else {
                            positive.push(oid);
                        }
                    }
                } else {
                    let oid = source
                        .resolve_rev_spec(trimmed)
                        .map_err(|_| CliError::fatal(format!("bad revision '{}'", trimmed)))?;
                    if negated {
                        negative.push(oid);
                    } else {
                        positive.push(oid);
                    }
                }
            }
        }
        let (found, found_hints) =
            collect_reachable_objects_excluding(&source, &positive, &negative)?;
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
            if let Some(rest_after_dash) = trimmed.strip_prefix('-') {
                if rest_after_dash.len() >= 40
                    && (rest_after_dash.len() == 40 || rest_after_dash.as_bytes()[40] == b' ')
                {
                    if let Ok(base_oid) = ObjectId::from_hex(&rest_after_dash[..40]) {
                        let path_opt = if rest_after_dash.len() > 41 {
                            Some(rest_after_dash[41..].as_bytes().to_vec())
                        } else {
                            None
                        };
                        preferred_base_roots.push((base_oid, path_opt));
                        continue;
                    }
                }
                return Err(CliError::fatal(format!(
                    "expected object ID, got garbage:\n {}\n",
                    trimmed
                )));
            }
            if trimmed.len() < 40
                || (trimmed.len() > 40 && trimmed.as_bytes()[40] != b' ')
            {
                return Err(CliError::fatal(format!(
                    "expected object ID, got garbage:\n {}\n",
                    trimmed
                )));
            }
            let oid = ObjectId::from_hex(&trimmed[..40]).map_err(|_| {
                CliError::fatal(format!(
                    "expected object ID, got garbage:\n {}\n",
                    trimmed
                ))
            })?;
            let rest = if trimmed.len() > 41 {
                Some(trimmed[41..].as_bytes().to_vec())
            } else {
                None
            };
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
        for entry in source.refs().list("refs/tags/")? {
            let oid_opt = match entry.value() {
                RefValue::Direct(id) => Some(*id),
                RefValue::Symbolic(_) => source.refs().resolve(entry.name().as_str())?,
            };
            if let Some(tag_oid) = oid_opt {
                if included.contains(&tag_oid) {
                    continue;
                }
                if let Some(chain) = collect_included_tag_chain(&source, &tag_oid, &included) {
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
        source.loose_for_each_id(&mut |id| {
            if seen.insert(id) {
                oids.push(id);
            }
        })?;
        if keep_unreachable {
            for (_, idx_path) in &local_packs {
                if let Ok(idx) = CliPackIndex::open(idx_path) {
                    for n in 0..idx.object_count() {
                        if let Ok(id) = idx.id_at(n) {
                            if seen.insert(id) {
                                oids.push(id);
                            }
                        }
                    }
                }
            }
        }
    }

    // Build exclusion set for `--incremental`, `--honor-pack-keep`, `--keep-pack`, `--local`.
    let mut skip_oids: HashSet<ObjectId> = HashSet::new();
    if incremental || honor_keep || !keep_packs.is_empty() {
        for (pack_path, idx_path) in &local_packs {
            let pname = pack_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            let is_kept = pack_path.with_extension("keep").exists();
            if incremental || (honor_keep && is_kept) || keep_packs.contains(pname) {
                if let Ok(idx) = CliPackIndex::open(idx_path) {
                    for n in 0..idx.object_count() {
                        if let Ok(id) = idx.id_at(n) {
                            skip_oids.insert(id);
                        }
                    }
                }
            }
        }
    }

    let mut local_oids: Option<HashSet<ObjectId>> = None;
    if local_only {
        let mut set = HashSet::new();
        for (_, idx_path) in &local_packs {
            if let Ok(idx) = CliPackIndex::open(idx_path) {
                for n in 0..idx.object_count() {
                    if let Ok(id) = idx.id_at(n) {
                        set.insert(id);
                    }
                }
            }
        }
        source.loose_for_each_id(&mut |id| {
            set.insert(id);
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

    let explicit_compression = compression.is_some();
    let mut writer_opts = PackWriterOptions::default();
    if let Some(w) = window {
        writer_opts.window = w;
    } else if let Some(v) = source.config().get("pack.window") {
        if let Ok(parsed) = v.trim().parse::<i64>() {
            writer_opts.window = parsed.max(0) as usize;
        }
    }
    if let Some(d) = depth {
        writer_opts.depth = d;
    } else if let Some(v) = source.config().get("pack.depth") {
        if let Ok(parsed) = v.trim().parse::<i64>() {
            writer_opts.depth = parsed.max(0) as usize;
        }
    }
    if let Some(c) = compression {
        writer_opts.compression_level = c;
    } else if let Some(v) = source
        .config()
        .get("pack.compression")
        .or_else(|| source.config().get("core.compression"))
    {
        writer_opts.compression_level = parse_compression_level(v.trim())?;
    }
    // Upstream `git pack-objects` defaults to REF_DELTA unless `--delta-base-offset` is passed.
    writer_opts.use_ofs_delta = if saw_dbo_flag {
        delta_base_offset
    } else {
        false
    };

    const MIN_PACK_SIZE_LIMIT: u64 = 1024 * 1024;
    let pack_size_limit: Option<u64> = if to_stdout {
        if max_pack_size_cli.is_some_and(|v| v > 0) {
            return Err(CliError::fatal(
                "--max-pack-size cannot be used to build a pack for transfer",
            ));
        }
        None
    } else {
        let raw_limit = if let Some(cli_val) = max_pack_size_cli {
            cli_val
        } else if let Some(cfg_val) = source.config().get("pack.packsizelimit") {
            parse_size_arg(cfg_val.trim())?
        } else {
            0
        };
        if raw_limit == 0 {
            None
        } else {
            Some(raw_limit.max(MIN_PACK_SIZE_LIMIT))
        }
    };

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

    let written_packs: Vec<WrittenPack> = match write_pack_objects(
        &source,
        &local_packs,
        &tmp_dir,
        &final_oids,
        &hints,
        &preferred_base_roots,
        &writer_opts,
        reuse_object,
        reuse_delta,
        explicit_compression,
        index_version,
        pack_size_limit,
    ) {
        Ok(res) => res,
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(e);
        }
    };

    if progress && !quiet {
        let total: usize = written_packs.iter().map(|p| p.obj_count).sum();
        let deltas: usize = written_packs
            .iter()
            .map(|p| count_pack_deltas(&p.pack_path, &p.idx_path).unwrap_or(0))
            .sum();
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
        if let Some(first) = written_packs.first() {
            let mut f = File::open(&first.pack_path)?;
            let mut buf = [0u8; 64 * 1024];
            loop {
                let n = f.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                out.write_all(&buf[..n])?;
            }
        }
        let _ = fs::remove_dir_all(&tmp_dir);
    } else {
        let base_str = &positional[0];
        for wp in &written_packs {
            let dest_pack = PathBuf::from(format!("{}-{}.pack", base_str, wp.pack_name_hex));
            let dest_idx = PathBuf::from(format!("{}-{}.idx", base_str, wp.pack_name_hex));

            if let Some(parent) = dest_pack.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            move_file(&wp.pack_path, &dest_pack)?;
            move_file(&wp.idx_path, &dest_idx)?;
            writeln!(out, "{}", wp.pack_name_hex)?;
        }
        let _ = fs::remove_dir_all(&tmp_dir);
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

struct ReusedBaseInfo {
    obj_type: u8,
    pack_path: PathBuf,
    data_offset: u64,
    data_len: u64,
    uncompressed_size: u64,
}

struct ReusablePackScan {
    deltas: HashMap<ObjectId, ReusedDeltaInfo>,
    bases: HashMap<ObjectId, ReusedBaseInfo>,
}

/// Scans local packs for reusable raw entries (deltas and non-deltas) in `final_oids`:
/// - For `.idx` v2 entries (`stored_crc.is_some()`), verifies the raw entry CRC32 before
///   allowing reuse; if an object fails CRC verification and has no healthy copy elsewhere,
///   returns an error (`t5302.29`).
/// - For `.idx` v1 entries (`stored_crc.is_none()`), reuses raw bytes without CRC or SHA-1
///   re-verification (`t5302.23`).
/// - Enforces cycle freedom and `max_depth` on reused delta chains deterministically.
fn scan_reusable_pack_entries(
    source: &PackObjectSource,
    local_packs: &[(PathBuf, PathBuf)],
    final_oids: &[ObjectId],
    reuse_delta: bool,
    max_depth: usize,
) -> Result<ReusablePackScan, CliError> {
    if final_oids.is_empty() || local_packs.is_empty() {
        return Ok(ReusablePackScan {
            deltas: HashMap::new(),
            bases: HashMap::new(),
        });
    }

    let pack_set: HashSet<ObjectId> = final_oids.iter().copied().collect();
    let mut deltas: HashMap<ObjectId, ReusedDeltaInfo> = HashMap::new();
    let mut bases: HashMap<ObjectId, ReusedBaseInfo> = HashMap::new();
    let mut crc_failed: HashSet<ObjectId> = HashSet::new();
    let mut healthy_seen: HashSet<ObjectId> = HashSet::new();

    for (pack_path, idx_path) in local_packs {
        let Ok(cli_idx) = CliPackIndex::open(idx_path) else {
            continue;
        };
        let Ok(raw_entries) = pack_idx::extract_pack_entries(pack_path, &cli_idx) else {
            continue;
        };
        for entry in raw_entries {
            if !pack_set.contains(&entry.oid) {
                continue;
            }
            if entry.stored_crc.is_some()
                && pack_idx::verify_raw_entry_crc(pack_path, &entry).is_err()
            {
                crc_failed.insert(entry.oid);
                continue;
            }
            healthy_seen.insert(entry.oid);

            if let Some(base_oid) = entry.delta_base {
                if reuse_delta
                    && max_depth > 0
                    && base_oid != entry.oid
                    && pack_set.contains(&base_oid)
                {
                    let replace = match deltas.get(&entry.oid) {
                        None => true,
                        Some(prev) => entry.data_len < prev.data_len,
                    };
                    if replace {
                        deltas.insert(
                            entry.oid,
                            ReusedDeltaInfo {
                                base_oid,
                                pack_path: pack_path.clone(),
                                data_offset: entry.data_offset,
                                data_len: entry.data_len,
                                uncompressed_size: entry.uncompressed_size,
                            },
                        );
                    }
                }
            } else if (1..=4).contains(&entry.obj_type) {
                let replace = match bases.get(&entry.oid) {
                    None => true,
                    Some(prev) => entry.data_len < prev.data_len,
                };
                if replace {
                    bases.insert(
                        entry.oid,
                        ReusedBaseInfo {
                            obj_type: entry.obj_type,
                            pack_path: pack_path.clone(),
                            data_offset: entry.data_offset,
                            data_len: entry.data_len,
                            uncompressed_size: entry.uncompressed_size,
                        },
                    );
                }
            }
        }
    }

    // Reject if any needed object failed v2 CRC verification and has no other healthy copy.
    for oid in final_oids {
        if crc_failed.contains(oid) && !healthy_seen.contains(oid) && !source.loose_exists(oid) {
            return Err(CliError::fatal(format!(
                "CRC32 mismatch while reusing packed object {}",
                oid
            )));
        }
    }

    if !deltas.is_empty() {
        // Break any cycles deterministically using `final_oids` order.
        for &start in final_oids {
            if !deltas.contains_key(&start) {
                continue;
            }
            let mut seen = HashSet::new();
            let mut cur = start;
            seen.insert(cur);
            while let Some(info) = deltas.get(&cur) {
                let next = info.base_oid;
                if !seen.insert(next) {
                    deltas.remove(&cur);
                    break;
                }
                cur = next;
            }
        }

        // Enforce `max_depth` from roots downward deterministically.
        loop {
            let mut to_drop: Vec<ObjectId> = Vec::new();
            for &oid in final_oids {
                if !deltas.contains_key(&oid) {
                    continue;
                }
                let mut d = 0usize;
                let mut cur = oid;
                while let Some(info) = deltas.get(&cur) {
                    d += 1;
                    cur = info.base_oid;
                }
                if d == max_depth + 1 {
                    to_drop.push(oid);
                }
            }
            if to_drop.is_empty() {
                break;
            }
            for id in to_drop {
                deltas.remove(&id);
            }
        }
    }

    Ok(ReusablePackScan { deltas, bases })
}

/// Expands preferred base roots (`-<oid>`) into candidate `(oid, kind, path)` tuples.
fn collect_preferred_bases(
    source: &PackObjectSource,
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
        let Ok(Some((kind, data))) = source.read_object(&oid) else {
            continue;
        };
        out.push((oid, kind, path.clone()));
        match kind {
            ObjectKind::Commit => {
                if let Ok(commit) = Commit::parse(&data) {
                    let t = *commit.tree();
                    if visited.insert(t) {
                        stack.push((t, Vec::new()));
                    }
                }
            }
            ObjectKind::Tree => {
                if let Ok(tree) = Tree::parse(&data) {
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

fn kind_pack_rank(kind: ObjectKind) -> u8 {
    match kind {
        ObjectKind::Commit => 0,
        ObjectKind::Tree => 1,
        ObjectKind::Blob => 2,
        ObjectKind::Tag => 3,
    }
}

fn compute_hint_hash(path: &[u8]) -> u32 {
    if path.is_empty() {
        return 0;
    }
    let mut hash: u32 = 0x811c_9dc5;
    let tail_start = path.len().saturating_sub(16);
    for &b in &path[tail_start..] {
        if !b.is_ascii_whitespace() {
            hash ^= b as u32;
            hash = hash.wrapping_mul(0x0100_0193);
        }
    }
    let mut dir_hash: u32 = 0;
    for &b in &path[..tail_start] {
        dir_hash = dir_hash.wrapping_mul(31).wrapping_add(b as u32);
    }
    let combined = (hash & 0xffff_ff00) | (dir_hash & 0x0000_00ff);
    if combined == 0 {
        1
    } else {
        combined
    }
}

struct StagedPackObj {
    oid: ObjectId,
    kind: ObjectKind,
    payload: Vec<u8>,
    path_hash: u32,
    input_idx: usize,
    max_allowed_depth: usize,
}

struct WindowCandidate<'a> {
    staged_idx: usize,
    payload: &'a [u8],
    depth: usize,
    index: Option<DeltaIndex<'a>>,
}

struct WrittenPack {
    pack_path: PathBuf,
    idx_path: PathBuf,
    obj_count: usize,
    pack_name_hex: String,
}

/// Unified deterministic pack writer for `git pack-objects`:
/// - Supports v1/v2 raw object & delta reuse (with v2 CRC32 validation and v1 blind raw reuse).
/// - Verifies reconstructed SHA-1 on every non-reused object read (`--no-reuse-object` / fallback).
/// - Uses Git-faithful stable input-order tie-breaking `(kind, path_hash, len desc, input_idx)`
///   during sliding-window delta compression so adjacent equal-length blobs (e.g. `file_100` ->
///   `file_101` in `t5302`) compress cleanly in `< 16` bytes.
/// - Emits thin `REF_DELTA`s against preferred bases (`-<oid>`) when requested.
/// - Honors optional `pack_size_limit` by splitting output into multiple self-contained packs.
/// - Serializes `.idx` v1 or v2 (including custom `off64_limit`) atomically via `pack_idx`.
#[allow(clippy::too_many_arguments)]
fn write_pack_objects(
    source: &PackObjectSource,
    local_packs: &[(PathBuf, PathBuf)],
    tmp_dir: &Path,
    final_oids: &[ObjectId],
    hints: &HashMap<ObjectId, Vec<u8>>,
    preferred_base_roots: &[(ObjectId, Option<Vec<u8>>)],
    writer_opts: &PackWriterOptions,
    reuse_object: bool,
    reuse_delta: bool,
    explicit_compression: bool,
    index_version: IndexVersionSpec,
    pack_size_limit: Option<u64>,
) -> Result<Vec<WrittenPack>, CliError> {
    let final_set: HashSet<ObjectId> = final_oids.iter().copied().collect();

    // 1. Scan local packs for reusable raw deltas & bases (checking v2 CRCs).
    let scan = if reuse_object {
        scan_reusable_pack_entries(
            source,
            local_packs,
            final_oids,
            reuse_delta,
            writer_opts.depth,
        )?
    } else {
        ReusablePackScan {
            deltas: HashMap::new(),
            bases: HashMap::new(),
        }
    };
    let reused_deltas = scan.deltas;
    let reused_bases = scan.bases;

    // Compute maximum reused-delta subtree height rooted at each non-reused base so sliding-window
    // compression never pushes any reused delta chain past `writer_opts.depth`.
    let mut subtree_height: HashMap<ObjectId, usize> = HashMap::new();
    for &oid in final_oids {
        if !reused_deltas.contains_key(&oid) {
            continue;
        }
        let mut h = 0usize;
        let mut cur = oid;
        while let Some(info) = reused_deltas.get(&cur) {
            h += 1;
            cur = info.base_oid;
            let entry = subtree_height.entry(cur).or_insert(0);
            if h > *entry {
                *entry = h;
            }
        }
    }

    // 2. Stage all objects not covered by `reused_deltas` (and skip loading payload when
    //    `window == 0` and a raw compressed base can be copied verbatim).
    let run_window = writer_opts.window > 0 && writer_opts.depth > 0;
    let mut staged: Vec<StagedPackObj> = Vec::new();
    let mut direct_raw_bases: HashSet<ObjectId> = HashSet::new();

    for (input_idx, &oid) in final_oids.iter().enumerate() {
        if reused_deltas.contains_key(&oid) {
            continue;
        }
        if !run_window
            && preferred_base_roots.is_empty()
            && !explicit_compression
            && reused_bases.contains_key(&oid)
        {
            direct_raw_bases.insert(oid);
            continue;
        }
        let (kind, payload) = source
            .read_object(&oid)?
            .ok_or_else(|| CliError::fatal(format!("unable to read object {}", oid)))?;
        if !reused_bases.contains_key(&oid) {
            let computed = rgit_object::hash_object(kind, &payload);
            if computed != oid {
                return Err(CliError::fatal(format!(
                    "corrupt object {}: SHA-1 mismatch (computed {})",
                    oid, computed
                )));
            }
        }
        let path_hash = hints
            .get(&oid)
            .map(|h| compute_hint_hash(h))
            .unwrap_or(0);
        let child_h = subtree_height.get(&oid).copied().unwrap_or(0);
        let max_allowed_depth = writer_opts.depth.saturating_sub(child_h);
        staged.push(StagedPackObj {
            oid,
            kind,
            payload,
            path_hash,
            input_idx,
            max_allowed_depth,
        });
    }

    // Sort staged objects in Git pack order with stable `input_idx` tie-breaking.
    staged.sort_by(|a, b| {
        kind_pack_rank(a.kind)
            .cmp(&kind_pack_rank(b.kind))
            .then_with(|| a.path_hash.cmp(&b.path_hash))
            .then_with(|| b.payload.len().cmp(&a.payload.len()))
            .then_with(|| a.input_idx.cmp(&b.input_idx))
    });

    // 3. Sliding-window delta compression over `staged`.
    let mut computed_deltas: HashMap<ObjectId, (ObjectId, Vec<u8>)> = HashMap::new();
    if run_window && staged.len() >= 2 {
        let mut window: VecDeque<WindowCandidate<'_>> =
            VecDeque::with_capacity(writer_opts.window + 1);
        let mut current_kind: Option<ObjectKind> = None;

        for (i, obj) in staged.iter().enumerate() {
            if current_kind != Some(obj.kind) {
                window.clear();
                current_kind = Some(obj.kind);
            }

            let target = obj.payload.as_slice();
            let target_len = target.len();
            let mut best_base_oid: Option<ObjectId> = None;
            let mut best_delta: Option<Vec<u8>> = None;
            let mut best_depth: usize = 0;

            if obj.max_allowed_depth > 0 && target_len >= writer_opts.min_delta_size {
                let delta_overhead = if writer_opts.use_ofs_delta { 4 } else { 20 };
                let base_max_size = if target_len > delta_overhead {
                    target_len - delta_overhead
                } else {
                    target_len.saturating_sub(1)
                };
                let mut max_size = base_max_size;

                for slot in window.iter_mut() {
                    if slot.depth >= obj.max_allowed_depth {
                        continue;
                    }
                    let depth_adjusted_max = if obj.max_allowed_depth > 1 && best_delta.is_some() {
                        let remaining = obj.max_allowed_depth - slot.depth;
                        let scaled = (max_size as u128 * remaining as u128)
                            / (obj.max_allowed_depth as u128);
                        (scaled as usize).min(max_size)
                    } else {
                        max_size
                    };
                    if depth_adjusted_max == 0 {
                        continue;
                    }

                    let base_len = slot.payload.len();
                    if target_len > base_len && (target_len - base_len) >= depth_adjusted_max {
                        continue;
                    }
                    if base_len < writer_opts.min_delta_size / 2 {
                        continue;
                    }
                    if base_len > target_len.saturating_mul(32).max(1024) {
                        continue;
                    }

                    let index = slot
                        .index
                        .get_or_insert_with(|| DeltaIndex::new(slot.payload));
                    if let Some(delta_bytes) = index.create_delta(target, Some(depth_adjusted_max))
                    {
                        let is_better = match &best_delta {
                            None => delta_bytes.len() < target_len,
                            Some(prev) => {
                                delta_bytes.len() < prev.len()
                                    || (delta_bytes.len() == prev.len()
                                        && slot.depth + 1 < best_depth)
                            }
                        };
                        if is_better {
                            let new_len = delta_bytes.len();
                            best_base_oid = Some(staged[slot.staged_idx].oid);
                            best_depth = slot.depth + 1;
                            best_delta = Some(delta_bytes);
                            max_size = new_len;
                        }
                    }
                }
            }

            if let (Some(base_oid), Some(delta)) = (best_base_oid, best_delta) {
                computed_deltas.insert(obj.oid, (base_oid, delta));
            }

            if best_depth < writer_opts.depth && target_len >= writer_opts.min_delta_size / 2 {
                if window.len() == writer_opts.window {
                    window.pop_front();
                }
                window.push_back(WindowCandidate {
                    staged_idx: i,
                    payload: target,
                    depth: best_depth,
                    index: None,
                });
            }
        }
    }

    // 4. Optional thin `REF_DELTA`s against preferred bases (`-<oid>`) for remaining roots.
    let mut thin_deltas: HashMap<ObjectId, (ObjectId, Vec<u8>)> = HashMap::new();
    if !preferred_base_roots.is_empty() && run_window {
        let preferred_bases = collect_preferred_bases(source, preferred_base_roots)?;
        let mut pref_payload_cache: HashMap<ObjectId, Vec<u8>> = HashMap::new();
        for obj in &staged {
            if computed_deltas.contains_key(&obj.oid) || obj.payload.len() <= 32 {
                continue;
            }
            let target_data = obj.payload.as_slice();
            let target_hint = hints.get(&obj.oid).map(|v| v.as_slice());
            let max_sz = target_data
                .len()
                .saturating_sub(24)
                .min(target_data.len() / 2);
            let mut candidates: Vec<&(ObjectId, ObjectKind, Vec<u8>)> = preferred_bases
                .iter()
                .filter(|(b_oid, b_kind, _)| *b_kind == obj.kind && !final_set.contains(b_oid))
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
            let mut best_thin: Option<(ObjectId, Vec<u8>)> = None;
            for (b_oid, _, _) in candidates.into_iter().take(writer_opts.window.max(1)) {
                let base_data = if let Some(cached) = pref_payload_cache.get(b_oid) {
                    cached.as_slice()
                } else if let Ok(Some((_, b_data))) = source.read_object(b_oid) {
                    pref_payload_cache.insert(*b_oid, b_data);
                    pref_payload_cache.get(b_oid).unwrap().as_slice()
                } else {
                    continue;
                };
                if let Some(delta) = create_delta(base_data, target_data, Some(max_sz)) {
                    let better = match &best_thin {
                        None => true,
                        Some((_, prev)) => delta.len() < prev.len(),
                    };
                    if better {
                        best_thin = Some((*b_oid, delta));
                    }
                }
            }
            if let Some(pair) = best_thin {
                thin_deltas.insert(obj.oid, pair);
            }
        }
    }

    // 5. Build deterministic base-before-delta pre-order emission sequence.
    let mut parent_of: HashMap<ObjectId, ObjectId> = HashMap::new();

    // Register in-pack delta edges in deterministic `final_oids` order.
    for &oid in final_oids {
        let base_opt = reused_deltas
            .get(&oid)
            .map(|d| d.base_oid)
            .or_else(|| computed_deltas.get(&oid).map(|(b, _)| *b));
        if let Some(base_oid) = base_opt {
            if final_set.contains(&base_oid) {
                parent_of.insert(oid, base_oid);
            }
        }
    }

    let mut staged_by_oid: HashMap<ObjectId, usize> = HashMap::with_capacity(staged.len());
    for (idx, obj) in staged.iter().enumerate() {
        staged_by_oid.insert(obj.oid, idx);
    }

    // Emit objects in input order (`final_oids`) with base-before-delta hoisting so every in-pack
    // delta is preceded by its base while preserving upstream pack-split boundaries.
    let mut ordered_oids: Vec<ObjectId> = Vec::with_capacity(final_oids.len());
    let mut emitted: HashSet<ObjectId> = HashSet::with_capacity(final_oids.len());
    for &oid in final_oids {
        if emitted.contains(&oid) {
            continue;
        }
        let mut chain: Vec<ObjectId> = Vec::new();
        let mut cur = oid;
        let mut chain_seen: HashSet<ObjectId> = HashSet::new();
        while !emitted.contains(&cur) && chain_seen.insert(cur) {
            chain.push(cur);
            if let Some(&base) = parent_of.get(&cur) {
                cur = base;
            } else {
                break;
            }
        }
        for item in chain.into_iter().rev() {
            if emitted.insert(item) {
                ordered_oids.push(item);
            }
        }
    }

    let encode_entry = |oid: ObjectId,
                        entry_start: u64,
                        written_offsets: &HashMap<ObjectId, u64>|
     -> Result<Vec<u8>, CliError> {
        let mut entry_bytes: Vec<u8> = Vec::new();

        if let Some(reused) = reused_deltas.get(&oid) {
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
        } else if let Some((base_oid, delta)) = computed_deltas.get(&oid) {
            if let Some(&base_off) = written_offsets.get(base_oid) {
                if writer_opts.use_ofs_delta {
                    encode_pack_entry_hdr(6, delta.len() as u64, &mut entry_bytes);
                    pack_idx::encode_ofs_delta_dist(entry_start - base_off, &mut entry_bytes);
                } else {
                    encode_pack_entry_hdr(7, delta.len() as u64, &mut entry_bytes);
                    entry_bytes.extend_from_slice(base_oid.as_bytes());
                }
                let z = deflate_zlib(delta, writer_opts.compression_level)
                    .map_err(|e| CliError::fatal(format!("deflate error: {}", e)))?;
                entry_bytes.extend_from_slice(&z);
            }
        } else if let Some((base_oid, delta)) = thin_deltas.get(&oid) {
            encode_pack_entry_hdr(7, delta.len() as u64, &mut entry_bytes);
            entry_bytes.extend_from_slice(base_oid.as_bytes());
            let z = deflate_zlib(delta, writer_opts.compression_level)
                .map_err(|e| CliError::fatal(format!("deflate error: {}", e)))?;
            entry_bytes.extend_from_slice(&z);
        }

        if entry_bytes.is_empty()
            && !explicit_compression
            && (direct_raw_bases.contains(&oid) || reused_bases.contains_key(&oid))
        {
            if let Some(raw_base) = reused_bases.get(&oid) {
                let raw_zlib = pack_idx::read_raw_slice(
                    &raw_base.pack_path,
                    raw_base.data_offset,
                    raw_base.data_len,
                )?;
                encode_pack_entry_hdr(
                    raw_base.obj_type,
                    raw_base.uncompressed_size,
                    &mut entry_bytes,
                );
                entry_bytes.extend_from_slice(&raw_zlib);
            }
        }

        if entry_bytes.is_empty() {
            if let Some(&sidx) = staged_by_oid.get(&oid) {
                let kind = staged[sidx].kind;
                let data = staged[sidx].payload.as_slice();
                let ty: u8 = match kind {
                    ObjectKind::Commit => 1,
                    ObjectKind::Tree => 2,
                    ObjectKind::Blob => 3,
                    ObjectKind::Tag => 4,
                };
                encode_pack_entry_hdr(ty, data.len() as u64, &mut entry_bytes);
                let z = deflate_zlib(data, writer_opts.compression_level)
                    .map_err(|e| CliError::fatal(format!("deflate error: {}", e)))?;
                entry_bytes.extend_from_slice(&z);
            } else {
                let (k, d) = source
                    .read_object(&oid)?
                    .ok_or_else(|| CliError::fatal(format!("unable to read object {}", oid)))?;
                let computed = rgit_object::hash_object(k, &d);
                if computed != oid {
                    return Err(CliError::fatal(format!(
                        "corrupt object {}: SHA-1 mismatch (computed {})",
                        oid, computed
                    )));
                }
                let ty: u8 = match k {
                    ObjectKind::Commit => 1,
                    ObjectKind::Tree => 2,
                    ObjectKind::Blob => 3,
                    ObjectKind::Tag => 4,
                };
                encode_pack_entry_hdr(ty, d.len() as u64, &mut entry_bytes);
                let z = deflate_zlib(&d, writer_opts.compression_level)
                    .map_err(|e| CliError::fatal(format!("deflate error: {}", e)))?;
                entry_bytes.extend_from_slice(&z);
            }
        }

        Ok(entry_bytes)
    };

    // 6. Stream packfile v2 entries (single pack fast path, or multi-pack split under pack_size_limit).
    if pack_size_limit.is_none() || ordered_oids.is_empty() {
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
        let mut written_offsets: HashMap<ObjectId, u64> =
            HashMap::with_capacity(ordered_oids.len());
        let mut idx_entries: Vec<IdxEntry> = Vec::with_capacity(ordered_oids.len());

        for &oid in &ordered_oids {
            let entry_start = offset;
            let entry_bytes = encode_entry(oid, entry_start, &written_offsets)?;
            let crc = crc32(&entry_bytes);
            pack_file.write_all(&entry_bytes)?;
            pack_sha.update(&entry_bytes);
            written_offsets.insert(oid, entry_start);
            idx_entries.push(IdxEntry {
                oid,
                offset: entry_start,
                crc,
            });
            offset += entry_bytes.len() as u64;
        }

        let pack_checksum = pack_sha.finish();
        pack_file.write_all(&pack_checksum)?;
        pack_file.flush()?;
        drop(pack_file);

        let pack_name_hex = pack_idx::pack_name_hash_from_entries(&idx_entries).to_hex();
        let final_pack = tmp_dir.join(format!("pack-{}.pack", pack_name_hex));
        let final_idx = tmp_dir.join(format!("pack-{}.idx", pack_name_hex));
        move_file(&tmp_pack_path, &final_pack)?;
        let idx_bytes = pack_idx::write_idx_for_spec(index_version, &idx_entries, pack_checksum)?;
        atomic_write(&final_idx, &idx_bytes)?;

        return Ok(vec![WrittenPack {
            pack_path: final_pack,
            idx_path: final_idx,
            obj_count: ordered_oids.len(),
            pack_name_hex,
        }]);
    }

    let limit = pack_size_limit.unwrap();
    let mut written_packs: Vec<WrittenPack> = Vec::new();
    let mut chunk_idx: usize = 0;

    let open_chunk = |idx: usize| -> Result<(PathBuf, BufWriter<File>), CliError> {
        let p = tmp_dir.join(format!("tmp_{}.pack", idx));
        let f = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&p)?;
        let mut w = BufWriter::new(f);
        let mut hdr = [0u8; 12];
        hdr[0..4].copy_from_slice(b"PACK");
        hdr[4..8].copy_from_slice(&2u32.to_be_bytes());
        hdr[8..12].copy_from_slice(&0u32.to_be_bytes());
        w.write_all(&hdr)?;
        Ok((p, w))
    };

    let finalize_chunk = |tmp_pack_path: PathBuf,
                          writer: BufWriter<File>,
                          idx_entries: &[IdxEntry]|
     -> Result<WrittenPack, CliError> {
        use std::io::{Seek, SeekFrom};
        let mut file = writer.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(8))?;
        file.write_all(&(idx_entries.len() as u32).to_be_bytes())?;
        file.seek(SeekFrom::Start(0))?;

        let mut sha = Sha1::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            sha.update(&buf[..n]);
        }
        let pack_checksum = sha.finish();
        file.write_all(&pack_checksum)?;
        file.flush()?;
        drop(file);

        let pack_name_hex = pack_idx::pack_name_hash_from_entries(idx_entries).to_hex();
        let final_pack = tmp_dir.join(format!("pack-{}.pack", pack_name_hex));
        let final_idx = tmp_dir.join(format!("pack-{}.idx", pack_name_hex));
        move_file(&tmp_pack_path, &final_pack)?;
        let idx_bytes = pack_idx::write_idx_for_spec(index_version, idx_entries, pack_checksum)?;
        atomic_write(&final_idx, &idx_bytes)?;

        Ok(WrittenPack {
            pack_path: final_pack,
            idx_path: final_idx,
            obj_count: idx_entries.len(),
            pack_name_hex,
        })
    };

    let (mut cur_tmp_pack, mut cur_writer) = open_chunk(chunk_idx)?;
    let mut offset: u64 = 12;
    let mut written_offsets: HashMap<ObjectId, u64> = HashMap::new();
    let mut idx_entries: Vec<IdxEntry> = Vec::new();

    for &oid in &ordered_oids {
        let mut entry_bytes = encode_entry(oid, offset, &written_offsets)?;
        if !idx_entries.is_empty()
            && offset
                .saturating_add(entry_bytes.len() as u64)
                .saturating_add(20)
                > limit
        {
            written_packs.push(finalize_chunk(cur_tmp_pack, cur_writer, &idx_entries)?);
            chunk_idx += 1;
            let (next_path, next_writer) = open_chunk(chunk_idx)?;
            cur_tmp_pack = next_path;
            cur_writer = next_writer;
            offset = 12;
            written_offsets.clear();
            idx_entries.clear();
            // Re-encode against empty `written_offsets` so this new pack is self-contained.
            entry_bytes = encode_entry(oid, offset, &written_offsets)?;
        }

        let entry_start = offset;
        let crc = crc32(&entry_bytes);
        cur_writer.write_all(&entry_bytes)?;
        written_offsets.insert(oid, entry_start);
        idx_entries.push(IdxEntry {
            oid,
            offset: entry_start,
            crc,
        });
        offset += entry_bytes.len() as u64;
    }

    if !idx_entries.is_empty() {
        written_packs.push(finalize_chunk(cur_tmp_pack, cur_writer, &idx_entries)?);
    }

    Ok(written_packs)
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
pub(crate) struct Trace2ProgressGuard {
    target: Option<Trace2Target>,
    label: &'static str,
}

enum Trace2Target {
    Stderr,
    File(PathBuf),
}

impl Trace2ProgressGuard {
    pub(crate) fn enter(enabled: bool, label: &'static str) -> Self {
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
    let stderr = io::stderr();
    let mut out = BufWriter::new(stdout.lock());
    let mut err = BufWriter::new(stderr.lock());
    index_pack_with_streams(opts, args, stdin.lock(), &mut out, &mut err)?;
    out.flush()?;
    err.flush()?;
    Ok(0)
}

#[cfg_attr(not(test), allow(dead_code))]
fn index_pack_with_io<R: Read, W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    stdin: R,
    out: &mut W,
) -> Result<(), CliError> {
    let mut err = Vec::new();
    index_pack_with_streams(opts, args, stdin, out, &mut err)
}

fn index_pack_with_streams<R: Read, W: Write, E: Write>(
    opts: &GlobalOpts,
    args: &[String],
    stdin: R,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    index_pack_with_streams_inner(opts, args, stdin, out, err, true)
}

fn index_pack_with_streams_inner<R: Read, W: Write, E: Write>(
    opts: &GlobalOpts,
    args: &[String],
    mut stdin: R,
    out: &mut W,
    err: &mut E,
    discover_repo: bool,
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
    let mut promisor_msg: Option<String> = None;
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
            "--promisor" => {
                promisor_msg = Some(String::new());
                i += 1;
            }
            "--object-format" => {
                let fmt = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--object-format' requires a value"))?;
                if fmt != "sha1" {
                    return Err(CliError::fatal(format!(
                        "unknown hash algorithm '{}'",
                        fmt
                    )));
                }
                i += 2;
            }
            "--rev-index" | "--no-rev-index" => {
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
            other if other.starts_with("--promisor=") => {
                promisor_msg = Some(other["--promisor=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--object-format=") => {
                let fmt = &other["--object-format=".len()..];
                if fmt != "sha1" {
                    return Err(CliError::fatal(format!(
                        "unknown hash algorithm '{}'",
                        fmt
                    )));
                }
                i += 1;
            }
            other if other.starts_with("--threads=") => {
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

    let (repo_opt, object_dir_opt): (Option<Repo>, Option<PathBuf>) = if discover_repo {
        let repo_opt = match Repo::discover_optional(opts) {
            Ok(r) => r,
            Err(e) => {
                // Tolerate repos whose existing packs contain v1 or corrupt `.idx` files.
                if Repo::open_paths_for_inspection(&opts_without_chdirs(opts)).is_ok() {
                    None
                } else {
                    return Err(e);
                }
            }
        };
        let object_dir_opt: Option<PathBuf> = repo_opt
            .as_ref()
            .map(|r| r.object_dir().to_path_buf())
            .or_else(|| {
                Repo::open_paths_for_inspection(&opts_without_chdirs(opts))
                    .ok()
                    .map(|(_, _, obj_dir)| obj_dir)
            });
        (repo_opt, object_dir_opt)
    } else {
        (None, None)
    };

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
    let (pack_path, install_into_repo): (PathBuf, bool) = if from_stdin {
        let explicit_pack = positional.first().map(PathBuf::from);
        if let Some(dest) = explicit_pack {
            if let Some(parent) = dest.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            stream_stdin_to_pack(&mut stdin, &dest, pack_header_override, max_input_size)?;
            (dest, false)
        } else {
            let obj_dir = object_dir_opt.as_ref().ok_or_else(|| {
                CliError::fatal("index-pack --stdin without pack path requires a git repository")
            })?;
            let pack_dir = obj_dir.join("pack");
            fs::create_dir_all(&pack_dir)?;
            let seq = PACK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_pack = pack_dir.join(format!("tmp_pack_{}_{}.pack", std::process::id(), seq));
            stream_stdin_to_pack(&mut stdin, &tmp_pack, pack_header_override, max_input_size)?;
            (tmp_pack, true)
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
        (p, false)
    };

    // If `--fix-thin` is requested, append any missing REF_DELTA bases from the repository ODB.
    if fix_thin {
        if let Some(ref repo) = repo_opt {
            fix_thin_pack(&pack_path, repo.odb())?;
        } else {
            if install_into_repo {
                let _ = fs::remove_file(&pack_path);
            }
            return Err(CliError::fatal("--fix-thin requires a git repository"));
        }
    }

    // Index the packfile without touching any sibling `.idx` on disk so `-o <idx>` never
    // clobbers `<pack>.idx`. When running inside a repository, also check every resolved object
    // against existing local objects to catch SHA-1 collisions (regardless of `core.bigfilethreshold`).
    let tolerant_store: Option<TolerantPackStore> = if repo_opt.is_none() {
        object_dir_opt
            .as_ref()
            .and_then(|d| TolerantPackStore::open(d).ok())
    } else {
        None
    };

    let idx_res = {
        let existing_checker = |oid: &ObjectId| -> Result<Option<(ObjectKind, Vec<u8>)>, CliError> {
            if let Some(ref repo) = repo_opt {
                if !repo.odb().exists(oid).unwrap_or(false) {
                    return Ok(None);
                }
                repo.odb()
                    .read(oid)
                    .map(|opt| opt.map(|o| (o.kind(), o.into_data())))
                    .map_err(CliError::from)
            } else if let Some(ref store) = tolerant_store {
                store.read(oid)
            } else {
                Ok(None)
            }
        };
        let has_repo = repo_opt.is_some() || tolerant_store.is_some();
        let res = if has_repo {
            pack_idx::index_pack_file_to_entries_checked(
                &pack_path,
                !strict && !fix_thin,
                strict,
                check_self_contained,
                Some(existing_checker),
            )
        } else {
            pack_idx::index_pack_file_to_entries(
                &pack_path,
                !strict && !fix_thin,
                strict,
                check_self_contained,
            )
        };
        match res {
            Ok(r) => r,
            Err(e) => {
                if install_into_repo {
                    let _ = fs::remove_file(&pack_path);
                }
                return Err(e);
            }
        }
    };

    // Enforce `--strict` object reachability against the target repository's existing ODB.
    if strict && !idx_res.missing_in_pack_refs.is_empty() {
        if let Some(ref repo) = repo_opt {
            for (src_oid, src_kind, target_oid) in &idx_res.missing_in_pack_refs {
                if !repo.odb().exists(target_oid).unwrap_or(false) {
                    if install_into_repo {
                        let _ = fs::remove_file(&pack_path);
                    }
                    return Err(CliError::fatal(format!(
                        "fsck error in {} {}: missing referenced object {}",
                        src_kind.as_str(),
                        src_oid,
                        target_oid
                    )));
                }
            }
        } else if let Some(ref store) = tolerant_store {
            for (src_oid, src_kind, target_oid) in &idx_res.missing_in_pack_refs {
                if store.read(target_oid).ok().flatten().is_none() {
                    if install_into_repo {
                        let _ = fs::remove_file(&pack_path);
                    }
                    return Err(CliError::fatal(format!(
                        "fsck error in {} {}: missing referenced object {}",
                        src_kind.as_str(),
                        src_oid,
                        target_oid
                    )));
                }
            }
        }
    }

    for warning in &idx_res.warnings {
        writeln!(err, "{}", warning)?;
    }

    if verbose {
        let obj_count = idx_res.entries.len();
        let deltas = idx_res.delta_count;
        writeln!(err, "Receiving objects: 100% ({}/{}), done.", obj_count, obj_count)?;
        writeln!(err, "Resolving deltas: 100% ({}/{}), done.", deltas, deltas)?;
    }

    let pack_hash = pack_idx::pack_name_hash_from_entries(&idx_res.entries).to_hex();
    let idx_bytes =
        pack_idx::write_idx_for_spec(index_version, &idx_res.entries, idx_res.pack_checksum)?;

    let (final_pack, default_idx) = if install_into_repo {
        let dir = pack_path
            .parent()
            .ok_or_else(|| CliError::fatal("invalid pack path"))?;
        let fp = dir.join(format!("pack-{}.pack", pack_hash));
        let fi = dir.join(format!("pack-{}.idx", pack_hash));
        move_file(&pack_path, &fp)?;
        (fp, fi)
    } else {
        (pack_path.clone(), pack_path.with_extension("idx"))
    };

    let final_idx = output_idx.unwrap_or(default_idx);
    if let Some(parent) = final_idx.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    atomic_write(&final_idx, &idx_bytes)?;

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

    // Write `.promisor` file if requested.
    if let Some(ref msg) = promisor_msg {
        let promisor_path = final_pack.with_extension("promisor");
        let content = if msg.is_empty() {
            String::new()
        } else if msg.ends_with('\n') {
            msg.clone()
        } else {
            format!("{}\n", msg)
        };
        fs::write(&promisor_path, content)?;
    }

    // Output format matches upstream `git index-pack`.
    if keep_msg.is_some() {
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
        // Validate every object strictly and enforce connectivity against pack + local ODB
        // before writing any loose objects.
        match pack_idx::index_pack_file_to_entries(&tmp_pack, false, true, false) {
            Ok(idx_res) => {
                for (src_oid, src_kind, target_oid) in &idx_res.missing_in_pack_refs {
                    if !repo.odb().exists(target_oid).unwrap_or(false) {
                        let _ = fs::remove_dir_all(&tmp_dir);
                        return Err(CliError::fatal(format!(
                            "fsck error in {} {}: missing referenced object {}",
                            src_kind.as_str(),
                            src_oid,
                            target_oid
                        )));
                    }
                }
            }
            Err(e) => {
                // Thin packs whose bases exist in `repo.odb()` fail with unresolved delta;
                // fall through to `unpack_objects` for those, but propagate real fsck/corrupt errors.
                if !e.message.contains("unresolved delta") {
                    let _ = fs::remove_dir_all(&tmp_dir);
                    return Err(e);
                }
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
        let idx_path = pack_path.with_extension("idx");
        let info = pack_idx::verify_pack_and_index_detailed(&pack_path, &idx_path)?;

        if verbose || stat_only {
            if verbose && !stat_only {
                for entry in &info.entries {
                    if let Some(b) = entry.base_oid {
                        writeln!(
                            out,
                            "{} {:<6} {} {} {} {} {}",
                            entry.oid,
                            entry.kind.as_str(),
                            entry.inflated_size,
                            entry.size_in_pack,
                            entry.offset,
                            entry.depth,
                            b
                        )?;
                    } else {
                        writeln!(
                            out,
                            "{} {:<6} {} {} {}",
                            entry.oid,
                            entry.kind.as_str(),
                            entry.inflated_size,
                            entry.size_in_pack,
                            entry.offset
                        )?;
                    }
                }
            }
            pack_idx::format_chain_stats(&info.stats, out)?;
            writeln!(out, "{}: ok", pack_path.display())?;
        }
    }
    Ok(())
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

    if data.len() < 256 * 4 + 40 {
        return Err(CliError::fatal("pack index too short"));
    }

    if &data[0..4] == b"\xfftOc" {
        if data.len() < 8 + 256 * 4 + 40 {
            return Err(CliError::fatal("pack index v2 too short"));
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
    } else {
        // Pack index v1: 256 * 4 fanout, then count * (4-byte BE offset + 20-byte OID), then 40-byte trailer.
        let mut prev = 0u32;
        for b in 0..256 {
            let p = b * 4;
            let v = u32::from_be_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]);
            if v < prev {
                return Err(CliError::fatal("corrupt pack index v1 fanout table"));
            }
            prev = v;
        }
        let count = prev as usize;
        let entries_off: usize = 256 * 4;
        let expected_len = entries_off
            .checked_add(count.checked_mul(24).ok_or_else(|| CliError::fatal("pack index v1 overflow"))?)
            .and_then(|n| n.checked_add(40))
            .ok_or_else(|| CliError::fatal("pack index v1 overflow"))?;
        if data.len() != expected_len {
            return Err(CliError::fatal("corrupt pack index v1 size"));
        }
        for i in 0..count {
            let p = entries_off + i * 24;
            let offset = u32::from_be_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]) as u64;
            let mut oid_bytes = [0u8; 20];
            oid_bytes.copy_from_slice(&data[p + 4..p + 24]);
            let oid = ObjectId::from_bytes(oid_bytes);
            writeln!(out, "{} {}", offset, oid)?;
        }
    }

    Ok(())
}

/// Returns the first full 40-hex object id embedded in a core fsck diagnostic.
fn first_fsck_oid(text: &str) -> Option<ObjectId> {
    for token in text.split(|c: char| !c.is_ascii_hexdigit()) {
        if token.len() == 40 {
            if let Ok(oid) = ObjectId::from_hex(token) {
                return Some(oid);
            }
        }
    }
    None
}

fn last_fsck_oid(text: &str) -> Option<ObjectId> {
    text.split(|c: char| !c.is_ascii_hexdigit())
        .filter(|token| token.len() == 40)
        .filter_map(|token| ObjectId::from_hex(token).ok())
        .last()
}

/// True when a missing-object/broken-ref report targets an object that is actually
/// readable through a symlinked loose fanout path. Host Git follows such paths during
/// `fsck`; the directory enumerator deliberately does not.
fn fsck_problem_targets_symlinked_loose(odb: &Odb, problem: &str) -> bool {
    if !(problem.contains("does not exist") || problem.contains("missing object")) {
        return false;
    }
    let Some(oid) = last_fsck_oid(problem) else {
        return false;
    };
    crate::cmd::odb::loose_object_visible_through_symlink(odb, &oid)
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
    let mut explicit_cache: Option<bool> = None;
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
                explicit_cache = Some(true);
                i += 1;
            }
            "--no-cache" => {
                explicit_cache = Some(false);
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

    let include_cache = explicit_cache.unwrap_or(extra_head_specs.is_empty());
    let _ = verbose;
    let repo = match Repo::open(opts) {
        Ok(r) => r,
        Err(open_err) => {
            let no_chdir = opts_without_chdirs(opts);
            if let Ok((paths, _cwd, obj_dir)) = Repo::open_paths_for_inspection(&no_chdir) {
                return fsck_with_tolerant_store(
                    &paths,
                    &obj_dir,
                    connectivity_only,
                    strict,
                    show_dangling,
                    lost_found,
                    show_unreachable,
                    show_root,
                    show_tags,
                    include_cache,
                    explicit_reflogs,
                    &extra_head_specs,
                    out,
                    err,
                );
            }
            return Err(open_err);
        }
    };

    // 1. Run core object/pack/graph integrity check unless `--connectivity-only`.
    let mut exit_code = 0i32;
    let policy = TransferFsckPolicy::load(repo.config(), FsckMode::Fsck, repo.cwd())?;
    if !connectivity_only {
        // Gather detailed author/committer diagnostics first so the matching generic
        // `invalid commit object ... identity line` core line can be suppressed (upstream
        // emits only the detailed `missingEmail` line).
        let mut commit_check_ids: Vec<ObjectId> = Vec::new();
        let _ = repo.odb().for_each_id(&mut |id| {
            commit_check_ids.push(id);
            Ok(())
        });
        commit_check_ids.sort();
        commit_check_ids.dedup();
        let mut ident_groups: Vec<(ObjectId, Vec<ObjectIssue>)> = Vec::new();
        for id in &commit_check_ids {
            if let Ok(Some((ObjectKind::Commit, _))) = repo.odb().read_header(id) {
                if let Ok(Some(obj)) = repo.odb().read(id) {
                    let mut group = Vec::new();
                    for msg in crate::cmd::pretty::validate_commit_ident_headers_fsck(id, obj.data())
                    {
                        let detail = msg
                            .split_once(": ")
                            .map(|(_, rest)| rest.to_string())
                            .unwrap_or_else(|| msg.clone());
                        group.push(ObjectIssue {
                            oid: *id,
                            kind: Some(ObjectKind::Commit),
                            msg_id: extract_fsck_msg_id(&msg),
                            detail,
                            default_severity: FsckSeverity::Error,
                        });
                    }
                    if !group.is_empty() {
                        ident_groups.push((*id, group));
                    }
                }
            }
        }
        let ident_oids: HashSet<ObjectId> =
            ident_groups.iter().map(|(oid, _)| *oid).collect();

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
        let mut core_failed = false;
        for prob in &report.problems {
            if fsck_problem_targets_symlinked_loose(repo.odb(), prob) {
                continue;
            }
            if let Some(oid) = first_fsck_oid(prob) {
                if policy.is_skipped(&oid) {
                    continue;
                }
                if ident_oids.contains(&oid) && prob.contains("identity line") {
                    continue;
                }
            }
            emit_fsck_problem(&repo, prob, err)?;
            core_failed = true;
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
        if core_failed {
            exit_code |= 1;
        }

        // Emit detailed ident diagnostics with configured `fsck.<msg-id>` severities.
        for (_oid, issues) in &ident_groups {
            if policy.emit_issues(issues, err)? {
                exit_code |= 1;
            }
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
            for oid in crate::cmd::index::collect_reuc_oids(&index) {
                roots.insert(oid);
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
                } else {
                    let lc = crate::cmd::pretty::LenientCommit::parse(obj.data());
                    if lc.parents.is_empty() && show_root {
                        writeln!(out, "root {}", id)?;
                    }
                    if let Some(tree) = lc.tree {
                        if reachable.insert(tree) {
                            stack.push(tree);
                        }
                    }
                    for &p in &lc.parents {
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
                        } else {
                            let lc = crate::cmd::pretty::LenientCommit::parse(obj.data());
                            if let Some(tree) = lc.tree {
                                referenced_by_unreachable.insert(tree);
                            }
                            for &p in &lc.parents {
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

#[allow(clippy::too_many_arguments)]
fn fsck_with_tolerant_store<W: Write, E: Write>(
    paths: &RepoPaths,
    obj_dir: &Path,
    connectivity_only: bool,
    strict: bool,
    show_dangling: bool,
    lost_found: bool,
    show_unreachable: bool,
    show_root: bool,
    show_tags: bool,
    include_cache: bool,
    explicit_reflogs: Option<bool>,
    extra_head_specs: &[String],
    out: &mut W,
    err: &mut E,
) -> Result<i32, CliError> {
    let store = TolerantPackStore::open(obj_dir)?;
    let refs = RefStore::open(paths)?;
    let mut exit_code = 0i32;

    if !connectivity_only {
        // 1a. Verify every `.pack` + `.idx` pair (v1 or v2) including trailer checksums,
        // v2 CRC32s, delta reconstruction, and reconstructed object SHA-1 parity against `.idx`.
        let pack_dir = obj_dir.join("pack");
        let mut verified_packed_oids: HashSet<ObjectId> = HashSet::new();
        if let Ok(rd) = fs::read_dir(&pack_dir) {
            let mut pack_paths: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("pack"))
                .collect();
            pack_paths.sort();

            for pack_path in pack_paths {
                let idx_path = pack_path.with_extension("idx");
                if !idx_path.is_file() {
                    writeln!(
                        err,
                        "error: packfile {} is missing companion .idx file",
                        pack_path.display()
                    )?;
                    exit_code |= 1;
                    continue;
                }
                match pack_idx::verify_pack_and_index_detailed(&pack_path, &idx_path) {
                    Ok(info) => {
                        for entry in &info.entries {
                            verified_packed_oids.insert(entry.oid);
                        }
                    }
                    Err(e) => {
                        writeln!(err, "error: {}", e.message)?;
                        exit_code |= 1;
                    }
                }
            }
        }

        // 1b. Verify every loose object (zlib, header, SHA-1) and structural integrity across
        // all known objects.
        let mut all_ids: Vec<ObjectId> = Vec::new();
        store.loose().for_each_id(&mut |id| {
            all_ids.push(id);
            Ok(())
        })?;
        for &id in &all_ids {
            match store.loose().read(&id) {
                Ok(Some((kind, data))) => {
                    if let Err(msg) = validate_fsck_object_structure(id, kind, &data, strict) {
                        writeln!(err, "error: {}", msg)?;
                        exit_code |= 1;
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    writeln!(err, "error: corrupt loose object {}: {}", id, e)?;
                    exit_code |= 1;
                }
            }
        }

        // 1c. Validate structural integrity and broken links for packed objects.
        let mut known_oids: HashSet<ObjectId> = all_ids.into_iter().collect();
        known_oids.extend(verified_packed_oids.iter().copied());
        let mut missing_reported: BTreeSet<(String, String)> = BTreeSet::new();

        for &id in &verified_packed_oids {
            if let Ok(Some((kind, data))) = store.read(&id) {
                if let Err(msg) = validate_fsck_object_structure(id, kind, &data, strict) {
                    writeln!(err, "error: {}", msg)?;
                    exit_code |= 1;
                    continue;
                }
                match kind {
                    ObjectKind::Blob => {}
                    ObjectKind::Commit => {
                        if let Ok(commit) = Commit::parse(&data) {
                            if !known_oids.contains(commit.tree()) {
                                missing_reported
                                    .insert(("tree".to_string(), commit.tree().to_hex()));
                                exit_code |= 1;
                            }
                            for p in commit.parents() {
                                if !known_oids.contains(p) {
                                    missing_reported.insert(("commit".to_string(), p.to_hex()));
                                    exit_code |= 1;
                                }
                            }
                        }
                    }
                    ObjectKind::Tree => {
                        if let Ok(tree) = Tree::parse(&data) {
                            for e in tree.entries() {
                                if e.mode() == FileMode::Gitlink {
                                    continue;
                                }
                                if !known_oids.contains(e.id()) {
                                    let kind_str = if e.mode() == FileMode::Tree {
                                        "tree"
                                    } else {
                                        "blob"
                                    };
                                    missing_reported
                                        .insert((kind_str.to_string(), e.id().to_hex()));
                                    exit_code |= 1;
                                }
                            }
                        }
                    }
                    ObjectKind::Tag => {
                        if let Ok(tag) = Tag::parse(&data) {
                            if !known_oids.contains(tag.object()) {
                                missing_reported.insert((
                                    tag.target_kind().as_str().to_string(),
                                    tag.object().to_hex(),
                                ));
                                exit_code |= 1;
                            }
                        }
                    }
                }
            }
        }
        for (kind, oid_str) in &missing_reported {
            writeln!(out, "missing {} {}", kind, oid_str)?;
        }
    }

    // 2. Collect roots (refs, HEAD, optional reflogs, optional `--cache`, optional CLI heads).
    let mut roots: HashSet<ObjectId> = HashSet::new();
    for entry in refs.list("")? {
        let oid_opt = match entry.value() {
            RefValue::Direct(id) => Some(*id),
            RefValue::Symbolic(_) => refs.resolve(entry.name().as_str())?,
        };
        if let Some(id) = oid_opt {
            if !id.is_null() {
                roots.insert(id);
            }
        }
    }
    if let Ok(Some(head_id)) = refs.resolve("HEAD") {
        if !head_id.is_null() {
            roots.insert(head_id);
        }
    }
    if include_cache {
        let idx_path = paths.index_path();
        if idx_path.is_file() {
            if let Ok(index) = rgit_index_worktree::Index::read(&idx_path) {
                for entry in index.entries() {
                    if entry.mode() != FileMode::Gitlink.to_octal() && !entry.id().is_null() {
                        roots.insert(*entry.id());
                    }
                }
                for oid in crate::cmd::index::collect_reuc_oids(&index) {
                    roots.insert(oid);
                }
            }
        }
    }
    let include_reflogs = explicit_reflogs.unwrap_or(!lost_found);
    if include_reflogs {
        collect_reflog_oids_dir(&paths.git_dir().join("logs"), &mut roots);
        if paths.common_dir() != paths.git_dir() {
            collect_reflog_oids_dir(&paths.common_dir().join("logs"), &mut roots);
        }
    }
    for spec in extra_head_specs {
        if let Ok(oid) = ObjectId::from_hex(spec) {
            roots.insert(oid);
        } else if let Ok(Some(oid)) = refs.resolve(spec) {
            roots.insert(oid);
        } else {
            return Err(CliError::fatal(format!(
                "Not a valid object name {}",
                spec
            )));
        }
    }

    // 3. Walk reachability from roots.
    let mut reachable: HashSet<ObjectId> = roots.clone();
    let mut stack: Vec<ObjectId> = roots.into_iter().collect();
    while let Some(id) = stack.pop() {
        let (kind, data) = match store.read(&id) {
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
        match kind {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                if let Ok(commit) = Commit::parse(&data) {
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
                if let Ok(tree) = Tree::parse(&data) {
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
                if let Ok(tag) = Tag::parse(&data) {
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

    // 4. Identify unreachable and dangling objects.
    if show_unreachable || show_dangling || lost_found {
        let mut all_ids: Vec<ObjectId> = Vec::new();
        store.for_each_id(&mut |id| {
            all_ids.push(id);
            Ok(())
        })?;
        all_ids.sort();
        all_ids.dedup();

        let unreachable_ids: Vec<ObjectId> = all_ids
            .into_iter()
            .filter(|id| !reachable.contains(id))
            .collect();

        let mut referenced_by_unreachable: HashSet<ObjectId> = HashSet::new();
        let mut unreachable_kinds: HashMap<ObjectId, ObjectKind> = HashMap::new();
        for &id in &unreachable_ids {
            if let Ok(Some((kind, data))) = store.read(&id) {
                unreachable_kinds.insert(id, kind);
                match kind {
                    ObjectKind::Blob => {}
                    ObjectKind::Commit => {
                        if let Ok(commit) = Commit::parse(&data) {
                            referenced_by_unreachable.insert(*commit.tree());
                            for &p in commit.parents() {
                                referenced_by_unreachable.insert(p);
                            }
                        }
                    }
                    ObjectKind::Tree => {
                        if let Ok(tree) = Tree::parse(&data) {
                            for e in tree.entries() {
                                if e.mode() != FileMode::Gitlink {
                                    referenced_by_unreachable.insert(*e.id());
                                }
                            }
                        }
                    }
                    ObjectKind::Tag => {
                        if let Ok(tag) = Tag::parse(&data) {
                            referenced_by_unreachable.insert(*tag.object());
                        }
                    }
                }
            }
        }

        for id in &unreachable_ids {
            let Some(&kind) = unreachable_kinds.get(id) else {
                continue;
            };
            let is_dangling = !referenced_by_unreachable.contains(id);
            if show_unreachable {
                writeln!(out, "unreachable {} {}", kind.as_str(), id)?;
            } else if show_dangling && is_dangling {
                writeln!(out, "dangling {} {}", kind.as_str(), id)?;
            }

            if lost_found && is_dangling {
                let lf_root = paths.git_dir().join("lost-found");
                if kind == ObjectKind::Commit {
                    let dir = lf_root.join("commit");
                    fs::create_dir_all(&dir)?;
                    fs::write(dir.join(id.to_hex()), format!("{}\n", id))?;
                } else {
                    let dir = lf_root.join("other");
                    fs::create_dir_all(&dir)?;
                    if kind == ObjectKind::Blob {
                        if let Ok(Some((_, data))) = store.read(id) {
                            fs::write(dir.join(id.to_hex()), &data)?;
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

fn validate_fsck_object_structure(
    oid: ObjectId,
    kind: ObjectKind,
    data: &[u8],
    strict: bool,
) -> Result<(), String> {
    match kind {
        ObjectKind::Blob => Ok(()),
        ObjectKind::Commit => {
            let ident_errs = crate::cmd::pretty::validate_commit_ident_headers_fsck(&oid, data);
            if !ident_errs.is_empty() {
                return Err(ident_errs.join("\n"));
            }
            Commit::parse(data)
                .map(|_| ())
                .map_err(|e| format!("fsck error in commit {}: {}", oid, e))
        }
        ObjectKind::Tree => {
            let tree = Tree::parse(data)
                .map_err(|e| format!("fsck error in tree {}: {}", oid, e))?;
            if strict {
                for w in tree.entries().windows(2) {
                    if w[0].name() == w[1].name() {
                        return Err(format!("duplicate entry in tree {}", oid));
                    }
                }
            }
            Ok(())
        }
        ObjectKind::Tag => Tag::parse(data)
            .map(|_| ())
            .map_err(|e| format!("fsck error in tag {}: {}", oid, e)),
    }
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
        // Verify `-o <custom.idx>` did not clobber `pack_v2`'s existing v2 `.idx`.
        assert_eq!(fs::read(&idx_v2_path).unwrap(), raw_v2);
    }

    #[test]
    fn pack_objects_and_index_pack_idx_parity_and_show_index_v1_v2() {
        let tr = TempRepo::new("idx_parity_show_index");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();
        let b1 = repo
            .odb()
            .write(ObjectKind::Blob, &"alpha-blob-line\n".repeat(40).into_bytes())
            .unwrap();
        let b2 = repo
            .odb()
            .write(ObjectKind::Blob, &"beta-blob-line\n".repeat(40).into_bytes())
            .unwrap();
        drop(repo);

        let oid_list = format!("{}\n{}\n", b1, b2);
        for spec in ["1", "2", "2,0x20"] {
            let base = tr.root.join(format!("p_{}", spec.replace(',', "_")));
            let mut po_out = Vec::new();
            pack_objects_with_io(
                &opts,
                &s(&[&format!("--index-version={}", spec), base.to_str().unwrap()]),
                Cursor::new(oid_list.as_bytes()),
                &mut po_out,
            )
            .unwrap();
            let hash = String::from_utf8(po_out).unwrap().trim().to_string();
            let pack_path = PathBuf::from(format!("{}-{}.pack", base.display(), hash));
            let po_idx_path = PathBuf::from(format!("{}-{}.idx", base.display(), hash));
            let ip_idx_path = tr
                .root
                .join(format!("ip_{}.idx", spec.replace(',', "_")));

            let mut ip_out = Vec::new();
            let mut ip_err = Vec::new();
            index_pack_with_streams(
                &opts,
                &s(&[
                    &format!("--index-version={}", spec),
                    "-o",
                    ip_idx_path.to_str().unwrap(),
                    pack_path.to_str().unwrap(),
                ]),
                Cursor::new(b"".as_slice()),
                &mut ip_out,
                &mut ip_err,
            )
            .unwrap();

            assert_eq!(
                fs::read(&po_idx_path).unwrap(),
                fs::read(&ip_idx_path).unwrap(),
                "pack-objects and index-pack must produce identical .idx for --index-version={}",
                spec
            );

            // Check `show-index` format for v1 vs v2.
            let mut si_out = Vec::new();
            show_index_with_io(&[], Cursor::new(fs::read(&po_idx_path).unwrap()), &mut si_out)
                .unwrap();
            let si_text = String::from_utf8(si_out).unwrap();
            let lines: Vec<&str> = si_text.lines().collect();
            assert_eq!(lines.len(), 2);
            if spec == "1" {
                for line in &lines {
                    assert_eq!(line.split_whitespace().count(), 2, "v1 line: {}", line);
                    assert!(!line.contains('('), "v1 must not emit CRC: {}", line);
                }
            } else {
                for line in &lines {
                    assert_eq!(line.split_whitespace().count(), 3, "v2 line: {}", line);
                    assert!(line.contains('(') && line.ends_with(')'), "v2 line: {}", line);
                }
            }
        }
    }

    #[test]
    fn stealth_delta_base_corruption_v1_vs_v2_and_fsck() {
        let tr = TempRepo::new("stealth_delta");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();

        // Build two blobs with identical size that delta-compress tightly against one another,
        // so swapping a single byte in the uncompressed base payload creates a stealth delta-base
        // corruption where delta application still succeeds (same source size!) but yields wrong bytes.
        let base_a = b"AAAA".repeat(128);
        let mut derived = base_a.clone();
        derived[0..4].copy_from_slice(b"BBBB");
        let oid_base = repo.odb().write(ObjectKind::Blob, &base_a).unwrap();
        let oid_derived = repo.odb().write(ObjectKind::Blob, &derived).unwrap();
        drop(repo);

        // Pack into objects/pack using REF_DELTA (default) and prune loose objects.
        let pack_prefix = tr.root.join(".git/objects/pack/pack");
        let mut po_out = Vec::new();
        pack_objects_with_io(
            &opts,
            &s(&["--index-version=1", pack_prefix.to_str().unwrap()]),
            Cursor::new(format!("{}\n{}\n", oid_base, oid_derived).into_bytes()),
            &mut po_out,
        )
        .unwrap();
        let hash = String::from_utf8(po_out).unwrap().trim().to_string();
        let pack_path = PathBuf::from(format!("{}-{}.pack", pack_prefix.display(), hash));
        let idx_path = PathBuf::from(format!("{}-{}.idx", pack_prefix.display(), hash));
        let mut pp_out = Vec::new();
        crate::cmd::prune_repack::prune_packed_with_io(&opts, &[], &mut pp_out).unwrap();

        // Sanity check: both objects exist in the pack and at least one is a delta.
        let stats = pack_idx::verify_pack_and_index(&pack_path, &idx_path).unwrap();
        assert_eq!(stats.non_delta, 1);
        assert_eq!(stats.chains.get(&1).copied(), Some(1));

        // Save clean v1 and v2 indices before corrupting the pack.
        let clean_v1_idx = fs::read(&idx_path).unwrap();
        let clean_v2_idx_path = tr.root.join("clean_v2.idx");
        let mut ip_out = Vec::new();
        let mut ip_err = Vec::new();
        index_pack_with_streams(
            &opts,
            &s(&[
                "--index-version=2",
                "-o",
                clean_v2_idx_path.to_str().unwrap(),
                pack_path.to_str().unwrap(),
            ]),
            Cursor::new(b"".as_slice()),
            &mut ip_out,
            &mut ip_err,
        )
        .unwrap();
        let clean_v2_idx = fs::read(&clean_v2_idx_path).unwrap();

        // Corrupt the non-delta base entry inside `.pack` by replacing its zlib payload with
        // an equal-length blob (`"CCCC".repeat(128)` -> slightly different bytes, same size!)
        // AND recomputing the pack trailing SHA-1 + updating `.idx`'s stored pack checksum (simulating
        // a stealth corruption whose pack trailer matches `.idx` but whose base content changed).
        let idx_v2_clean = CliPackIndex::open(&clean_v2_idx_path).unwrap();
        let raw_entries = pack_idx::extract_pack_entries(&pack_path, &idx_v2_clean).unwrap();
        let base_entry = raw_entries
            .iter()
            .find(|e| e.obj_type <= 4)
            .expect("must have non-delta base");
        let delta_entry = raw_entries
            .iter()
            .find(|e| e.obj_type == 6 || e.obj_type == 7)
            .expect("must have delta entry");

        // Build replacement entry with the exact same byte length (or pad if needed) by altering
        // a single character in base_a and compressing; easier: rebuild pack with base_corrupt
        // at the same offset and keep the exact delta bytes + old OIDs in `.idx`!
        let mut base_corrupt = base_a.clone();
        base_corrupt[200] = b'Z';
        let mut new_pack = Vec::new();
        new_pack.extend_from_slice(b"PACK");
        new_pack.extend_from_slice(&2u32.to_be_bytes());
        new_pack.extend_from_slice(&2u32.to_be_bytes());

        // Order entries identically to original pack.
        let mut ordered = raw_entries.clone();
        ordered.sort_by_key(|e| e.offset);
        let mut new_offsets: HashMap<ObjectId, u64> = HashMap::new();
        for e in &ordered {
            let off = new_pack.len() as u64;
            new_offsets.insert(e.oid, off);
            if e.oid == base_entry.oid {
                encode_pack_entry_hdr(3, base_corrupt.len() as u64, &mut new_pack);
                let z = deflate_zlib(&base_corrupt, CompressionLevel::Default).unwrap();
                new_pack.extend_from_slice(&z);
            } else {
                let slice = pack_idx::read_raw_slice(&pack_path, e.offset, e.entry_len).unwrap();
                new_pack.extend_from_slice(&slice);
            }
        }
        let mut sha = Sha1::new();
        sha.update(&new_pack);
        let new_pack_sum = sha.finish();
        new_pack.extend_from_slice(&new_pack_sum);
        fs::write(&pack_path, &new_pack).unwrap();

        // Build v1 and v2 indices pointing to the ORIGINAL OIDs (so base & delta OIDs are lied about,
        // and v2 keeps the original clean CRCs so base CRC disagrees with on-disk corrupted bytes!).
        let old_crcs: HashMap<ObjectId, u32> = raw_entries
            .iter()
            .map(|e| (e.oid, e.stored_crc.unwrap()))
            .collect();
        let stealth_entries = vec![
            IdxEntry {
                oid: base_entry.oid,
                offset: new_offsets[&base_entry.oid],
                crc: old_crcs[&base_entry.oid],
            },
            IdxEntry {
                oid: delta_entry.oid,
                offset: new_offsets[&delta_entry.oid],
                crc: old_crcs[&delta_entry.oid],
            },
        ];
        let _ = (clean_v1_idx, clean_v2_idx);
        let stealth_v1 = pack_idx::write_idx_v1(&stealth_entries, new_pack_sum).unwrap();
        let stealth_v2 =
            pack_idx::write_idx_v2_with_limit(&stealth_entries, new_pack_sum, None).unwrap();

        // --- Case A: `.idx` v1 ---
        fs::write(&idx_path, &stealth_v1).unwrap();
        // 1. `fsck --full` MUST fail on stealth corruption under v1.
        let mut fsck_out = Vec::new();
        let mut fsck_err = Vec::new();
        let fsck_rc = fsck_with_streams(
            &opts,
            &s(&["--full"]),
            &mut fsck_out,
            &mut fsck_err,
        )
        .unwrap();
        assert_ne!(fsck_rc, 0, "fsck --full must fail on v1 stealth corruption");

        // 2. `pack-objects` raw reuse under v1 succeeds (copies corrupt bytes), then `verify-pack` fails.
        let reused_base = tr.root.join("reused_v1");
        let mut rv1_out = Vec::new();
        pack_objects_with_io(
            &opts,
            &s(&[reused_base.to_str().unwrap()]),
            Cursor::new(format!("{}\n{}\n", oid_base, oid_derived).into_bytes()),
            &mut rv1_out,
        )
        .unwrap();
        let rv1_hash = String::from_utf8(rv1_out).unwrap().trim().to_string();
        let rv1_pack = PathBuf::from(format!("{}-{}.pack", reused_base.display(), rv1_hash));
        let mut vp_out = Vec::new();
        assert!(
            verify_pack_with_io(&opts, &s(&[rv1_pack.to_str().unwrap()]), &mut vp_out).is_err(),
            "verify-pack must reject corrupt pack copied via v1 raw reuse"
        );

        // 3. `pack-objects --no-reuse-object` under v1 rejects because SHA-1 is verified.
        let mut nr_out = Vec::new();
        assert!(
            pack_objects_with_io(
                &opts,
                &s(&["--no-reuse-object", "--stdout"]),
                Cursor::new(format!("{}\n{}\n", oid_base, oid_derived).into_bytes()),
                &mut nr_out,
            )
            .is_err(),
            "pack-objects --no-reuse-object must fail on stealth corruption under v1"
        );

        // --- Case B: `.idx` v2 ---
        fs::write(&idx_path, &stealth_v2).unwrap();
        // 1. `fsck --full` MUST fail on stealth corruption under v2.
        let mut fsck2_out = Vec::new();
        let mut fsck2_err = Vec::new();
        let fsck2_rc = fsck_with_streams(
            &opts,
            &s(&["--full"]),
            &mut fsck2_out,
            &mut fsck2_err,
        )
        .unwrap();
        assert_ne!(fsck2_rc, 0, "fsck --full must fail on v2 stealth corruption");

        // 2. `pack-objects` under v2 MUST fail even with raw reuse (CRC32 mismatch!).
        let mut rv2_out = Vec::new();
        assert!(
            pack_objects_with_io(
                &opts,
                &s(&["--stdout"]),
                Cursor::new(format!("{}\n{}\n", oid_base, oid_derived).into_bytes()),
                &mut rv2_out,
            )
            .is_err(),
            "pack-objects must fail on v2 CRC32 mismatch during raw reuse"
        );

        // 3. `verify-pack` and `index-pack --verify` MUST fail on v2 CRC32 mismatch.
        let mut vp2_out = Vec::new();
        assert!(
            verify_pack_with_io(&opts, &s(&[pack_path.to_str().unwrap()]), &mut vp2_out).is_err()
        );
        let mut ip_v_out = Vec::new();
        let mut ip_v_err = Vec::new();
        assert!(index_pack_with_streams(
            &opts,
            &s(&["--verify", pack_path.to_str().unwrap()]),
            Cursor::new(b"".as_slice()),
            &mut ip_v_out,
            &mut ip_v_err,
        )
        .is_err());
    }

    #[test]
    fn index_pack_strict_and_fsck_objects_warn_on_missing_tagger() {
        let tr = TempRepo::new("missing_tagger_cli");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();
        let blob_oid = repo.odb().write(ObjectKind::Blob, b"hello tag\n").unwrap();
        let tag_body = format!("object {}\ntype blob\ntag oldtag\n\nno tagger\n", blob_oid);
        let tag_oid = repo
            .odb()
            .write(ObjectKind::Tag, tag_body.as_bytes())
            .unwrap();
        drop(repo);

        let pack_path = tr.root.join("missing_tagger.pack");
        let mut pack_bytes = Vec::new();
        pack_objects_with_io(
            &opts,
            &s(&["--stdout"]),
            Cursor::new(format!("{}\n{}\n", blob_oid, tag_oid).into_bytes()),
            &mut pack_bytes,
        )
        .unwrap();
        fs::write(&pack_path, &pack_bytes).unwrap();

        for flag in ["--strict", "--fsck-objects"] {
            let idx_out_path = tr.root.join(format!("out_{}.idx", flag.trim_start_matches('-')));
            let mut out = Vec::new();
            let mut err = Vec::new();
            index_pack_with_streams(
                &opts,
                &s(&[
                    flag,
                    "-o",
                    idx_out_path.to_str().unwrap(),
                    pack_path.to_str().unwrap(),
                ]),
                Cursor::new(b"".as_slice()),
                &mut out,
                &mut err,
            )
            .unwrap();
            let err_str = String::from_utf8(err).unwrap();
            assert!(
                err_str.contains("warning:")
                    && err_str.contains(&tag_oid.to_hex())
                    && err_str.contains("missingTaggerEntry")
                    && err_str.contains("expected 'tagger' line"),
                "expected missingTaggerEntry warning under {}, got: {:?}",
                flag,
                err_str
            );
        }
    }

    #[test]
    fn pack_objects_stdin_parsing_revs_and_stdin_rejection() {
        let tr = TempRepo::new("stdin_parsing");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();
        let b1 = repo.odb().write(ObjectKind::Blob, b"one\n").unwrap();
        let b2 = repo.odb().write(ObjectKind::Blob, b"two\n").unwrap();
        let mut t1_tree = Tree::new();
        t1_tree.insert(TreeEntry::new(FileMode::Regular, b"one.t".to_vec(), b1));
        let t1 = repo.odb().write(ObjectKind::Tree, &t1_tree.serialize()).unwrap();
        let mut t2_tree = Tree::new();
        t2_tree.insert(TreeEntry::new(FileMode::Regular, b"two.t".to_vec(), b2));
        let t2 = repo.odb().write(ObjectKind::Tree, &t2_tree.serialize()).unwrap();
        let c1_body = format!(
            "tree {}\nauthor A <a@b.c> 1000 +0000\ncommitter A <a@b.c> 1000 +0000\n\none\n",
            t1
        );
        let c1 = repo.odb().write(ObjectKind::Commit, c1_body.as_bytes()).unwrap();
        let c2_body = format!(
            "tree {}\nparent {}\nauthor A <a@b.c> 1001 +0000\ncommitter A <a@b.c> 1001 +0000\n\ntwo\n",
            t2, c1
        );
        let c2 = repo.odb().write(ObjectKind::Commit, c2_body.as_bytes()).unwrap();
        drop(repo);

        // 1. `--stdin` is rejected as ambiguous/disallowed.
        let mut out = Vec::new();
        let err = pack_objects_with_io(
            &opts,
            &s(&["--stdin", "--stdout"]),
            Cursor::new(b"".as_slice()),
            &mut out,
        )
        .unwrap_err();
        assert!(
            err.message
                .contains("disallowed abbreviated or ambiguous option 'stdin'"),
            "unexpected error: {}",
            err.message
        );

        // 2. Non-`--revs` bad line & empty line format.
        let bad_in = format!("{}\ngarbage\n{}\n", c1, c2);
        let err = pack_objects_with_io(
            &opts,
            &s(&["--stdout"]),
            Cursor::new(bad_in.as_bytes()),
            &mut out,
        )
        .unwrap_err();
        assert_eq!(err.message, "expected object ID, got garbage:\n garbage\n");

        let empty_in = format!("{}\n\n{}\n", c1, c2);
        let err = pack_objects_with_io(
            &opts,
            &s(&["--stdout"]),
            Cursor::new(empty_in.as_bytes()),
            &mut out,
        )
        .unwrap_err();
        assert_eq!(err.message, "expected object ID, got garbage:\n \n");

        // 3. `--revs` bad revision message.
        let err = pack_objects_with_io(
            &opts,
            &s(&["--revs", "--stdout"]),
            Cursor::new(bad_in.as_bytes()),
            &mut out,
        )
        .unwrap_err();
        assert_eq!(err.message, "bad revision 'garbage'");

        // 4. `--revs` stops reading at the first empty line (only c1 + t1 + b1 = 3 objects).
        let base = tr.root.join("revs-empty");
        out.clear();
        pack_objects_with_io(
            &opts,
            &s(&["--revs", base.to_str().unwrap()]),
            Cursor::new(empty_in.as_bytes()),
            &mut out,
        )
        .unwrap();
        let hash = String::from_utf8(out).unwrap().trim().to_string();
        let idx = CliPackIndex::open(&tr.root.join(format!("revs-empty-{}.idx", hash))).unwrap();
        assert_eq!(idx.object_count(), 3);
        assert!(idx.lookup(&c1).unwrap().is_some());
        assert!(idx.lookup(&c2).unwrap().is_none());
    }

    #[test]
    fn pack_objects_stdin_packs_excludes_missing_and_unpacked() {
        let tr = TempRepo::new("stdin_packs");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();
        let b_a = repo.odb().write(ObjectKind::Blob, b"pack-a-data\n").unwrap();
        let b_b = repo.odb().write(ObjectKind::Blob, b"pack-b-data\n").unwrap();
        let b_c = repo.odb().write(ObjectKind::Blob, b"pack-c-data\n").unwrap();
        let pack_dir = tr.root.join(".git/objects/pack");
        fs::create_dir_all(&pack_dir).unwrap();
        drop(repo);

        // Incompatible option checks.
        let mut out = Vec::new();
        let err = pack_objects_with_io(
            &opts,
            &s(&["--stdin-packs", "--stdout", "--filter=blob:none"]),
            Cursor::new(b"".as_slice()),
            &mut out,
        )
        .unwrap_err();
        assert!(err.message.contains("cannot use --filter with --stdin-packs"));

        let err = pack_objects_with_io(
            &opts,
            &s(&["--stdin-packs", "--revs", "--stdout"]),
            Cursor::new(b"".as_slice()),
            &mut out,
        )
        .unwrap_err();
        assert!(err
            .message
            .contains("cannot use internal rev list with --stdin-packs"));

        // Missing pack names are reported in lexicographical order.
        let err = pack_objects_with_io(
            &opts,
            &s(&["--stdin-packs", "--stdout"]),
            Cursor::new(b"zzz.pack\naaa.pack\n".as_slice()),
            &mut out,
        )
        .unwrap_err();
        assert_eq!(err.message, "could not find pack 'aaa.pack'");

        // Create packs A, B, C inside objects/pack.
        let make_pack = |label: &str, oid: ObjectId| -> String {
            let mut o = Vec::new();
            let base = pack_dir.join(format!("pack-{}", label));
            pack_objects_with_io(
                &opts,
                &s(&[base.to_str().unwrap()]),
                Cursor::new(format!("{}\n", oid).into_bytes()),
                &mut o,
            )
            .unwrap();
            let h = String::from_utf8(o).unwrap().trim().to_string();
            format!("pack-{}-{}.pack", label, h)
        };
        let pack_a = make_pack("A", b_a);
        let pack_b = make_pack("B", b_b);
        let pack_c = make_pack("C", b_c);

        // Add a loose commit referencing a missing/broken tree so `--unpacked` tests dangling links too.
        let repo = Repo::open(&opts).unwrap();
        let dangling_commit = repo
            .odb()
            .write(
                ObjectKind::Commit,
                b"tree 1111111111111111111111111111111111111111\nauthor A <a@b.c> 1 +0000\ncommitter A <a@b.c> 1 +0000\n\nbroken\n",
            )
            .unwrap();
        drop(repo);

        // Pack A + C - B + --unpacked loose objects.
        let base_out = tr.root.join("combined");
        out.clear();
        let stdin_list = format!("{}\n^{}\n{}\n", pack_a, pack_b, pack_c);
        pack_objects_with_io(
            &opts,
            &s(&["--stdin-packs", "--unpacked", base_out.to_str().unwrap()]),
            Cursor::new(stdin_list.as_bytes()),
            &mut out,
        )
        .unwrap();
        let hash = String::from_utf8(out).unwrap().trim().to_string();
        let idx = CliPackIndex::open(&tr.root.join(format!("combined-{}.idx", hash))).unwrap();
        assert!(idx.lookup(&b_a).unwrap().is_some());
        assert!(idx.lookup(&b_b).unwrap().is_none());
        assert!(idx.lookup(&b_c).unwrap().is_some());
        assert!(idx.lookup(&dangling_commit).unwrap().is_some());
    }

    #[test]
    fn pack_objects_pack_size_limit_splits_and_clamps_to_1mib() {
        let tr = TempRepo::new("pack_size_limit");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();

        // Generate two incompressible ~1.2 MiB blobs using a deterministic xorshift PRNG.
        let make_random_blob = |mut seed: u64, len: usize| -> Vec<u8> {
            let mut buf = Vec::with_capacity(len);
            for _ in 0..len {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                buf.push((seed & 0xff) as u8);
            }
            buf
        };
        let big1 = repo
            .odb()
            .write(ObjectKind::Blob, &make_random_blob(0x1234_5678, 1_200_000))
            .unwrap();
        let big2 = repo
            .odb()
            .write(ObjectKind::Blob, &make_random_blob(0x9abc_def0, 1_200_000))
            .unwrap();
        let small = repo.odb().write(ObjectKind::Blob, b"small object\n").unwrap();
        drop(repo);

        // With --max-pack-size=1 (clamped to 1 MiB), each ~1.2 MiB blob gets its own pack and
        // `small` gets a third pack (3 packs total), all self-contained and passing verify-pack.
        let base = tr.root.join("split");
        let mut out = Vec::new();
        let list = format!("{}\n{}\n{}\n", big1, big2, small);
        pack_objects_with_io(
            &opts,
            &s(&["--max-pack-size=1", base.to_str().unwrap()]),
            Cursor::new(list.as_bytes()),
            &mut out,
        )
        .unwrap();
        let hashes: Vec<String> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        assert_eq!(hashes.len(), 3, "expected 3 split packs, got {:?}", hashes);

        let mut total_objs = 0u32;
        for h in &hashes {
            let p = tr.root.join(format!("split-{}.pack", h));
            let i = tr.root.join(format!("split-{}.idx", h));
            let idx = CliPackIndex::open(&i).unwrap();
            total_objs += idx.object_count();
            let mut vp_out = Vec::new();
            verify_pack_with_io(&opts, &s(&[p.to_str().unwrap()]), &mut vp_out).unwrap();
        }
        assert_eq!(total_objs, 3);
    }

    #[test]
    fn strict_reachability_and_non_repo_index_pack() {
        let tr_src = TempRepo::new("strict_src");
        let src_opts = tr_src.opts();
        let repo = Repo::open(&src_opts).unwrap();
        let blob = repo.odb().write(ObjectKind::Blob, b"leaf\n").unwrap();
        let mut tree_obj = Tree::new();
        tree_obj.insert(TreeEntry::new(FileMode::Regular, b"f".to_vec(), blob));
        let tree = repo
            .odb()
            .write(ObjectKind::Tree, &tree_obj.serialize())
            .unwrap();
        let commit_body = format!(
            "tree {}\nauthor A <a@b.c> 100 +0000\ncommitter A <a@b.c> 100 +0000\n\nmsg\n",
            tree
        );
        let commit = repo
            .odb()
            .write(ObjectKind::Commit, commit_body.as_bytes())
            .unwrap();
        drop(repo);

        // Pack ONLY commit + tree (omitting `blob` so strict reachability must fail in an empty repo).
        let mut incomplete_pack = Vec::new();
        pack_objects_with_io(
            &src_opts,
            &s(&["--stdout"]),
            Cursor::new(format!("{}\n{}\n", commit, tree).into_bytes()),
            &mut incomplete_pack,
        )
        .unwrap();

        let tr_dst = TempRepo::new("strict_dst");
        let dst_opts = tr_dst.opts();

        // 1. unpack-objects --strict rejects missing referenced blob.
        let err = unpack_objects_with_io(
            &dst_opts,
            &s(&["--strict"]),
            Cursor::new(incomplete_pack.as_slice()),
        )
        .unwrap_err();
        assert!(
            err.message.contains("missing referenced object"),
            "unexpected unpack-objects --strict error: {}",
            err.message
        );

        // 2. index-pack --strict --stdin rejects missing referenced blob.
        let mut ip_out = Vec::new();
        let mut ip_err = Vec::new();
        let err = index_pack_with_streams(
            &dst_opts,
            &s(&["--strict", "--stdin"]),
            Cursor::new(incomplete_pack.as_slice()),
            &mut ip_out,
            &mut ip_err,
        )
        .unwrap_err();
        assert!(
            err.message.contains("missing referenced object"),
            "unexpected index-pack --strict error: {}",
            err.message
        );

        // 3. index-pack --strict --object-format=sha1 --promisor=promised <pack> works outside any repo.
        let non_repo_dir = make_temp_dir(&std::env::temp_dir(), "rgit_non_repo_strict").unwrap();
        let pack_file = non_repo_dir.join("standalone.pack");
        fs::write(&pack_file, &incomplete_pack).unwrap();
        let non_repo_opts = GlobalOpts::default();
        ip_out.clear();
        ip_err.clear();
        index_pack_with_streams_inner(
            &non_repo_opts,
            &s(&[
                "--strict",
                "--object-format=sha1",
                "--promisor=promised",
                pack_file.to_str().unwrap(),
            ]),
            Cursor::new(b"".as_slice()),
            &mut ip_out,
            &mut ip_err,
            false,
        )
        .unwrap();
        assert!(non_repo_dir.join("standalone.idx").exists());
        assert_eq!(
            fs::read_to_string(non_repo_dir.join("standalone.promisor")).unwrap(),
            "promised\n"
        );
        let _ = fs::remove_dir_all(&non_repo_dir);
    }

    #[test]
    fn index_pack_detects_sha1_collision_with_local_repo() {
        let tr = TempRepo::new("sha1_collision");
        let opts = tr.opts();
        let repo = Repo::open(&opts).unwrap();
        let blob_oid = repo
            .odb()
            .write(ObjectKind::Blob, b"original blob content\n")
            .unwrap();
        let git_dir = tr.root.join(".git");
        drop(repo);

        // Build a valid pack containing `blob_oid`.
        let pack_path = tr.root.join("valid.pack");
        let mut pack_bytes = Vec::new();
        pack_objects_with_io(
            &opts,
            &s(&["--stdout"]),
            Cursor::new(format!("{}\n", blob_oid).into_bytes()),
            &mut pack_bytes,
        )
        .unwrap();
        fs::write(&pack_path, &pack_bytes).unwrap();

        // Replace the loose object at `blob_oid`'s path with different bytes (fake SHA-1 collision).
        let hex = blob_oid.to_hex();
        let loose_path = git_dir.join("objects").join(&hex[..2]).join(&hex[2..]);
        let fake_raw = b"blob 22\0tampered blob content\n";
        let fake_z = deflate_zlib(fake_raw, CompressionLevel::Default).unwrap();
        let mut perms = fs::metadata(&loose_path).unwrap().permissions();
        perms.set_readonly(false);
        fs::set_permissions(&loose_path, perms).unwrap();
        fs::write(&loose_path, &fake_z).unwrap();

        let idx_out = tr.root.join("collision.idx");
        let mut out = Vec::new();
        let mut err_buf = Vec::new();
        let err = index_pack_with_streams(
            &opts,
            &s(&["-o", idx_out.to_str().unwrap(), pack_path.to_str().unwrap()]),
            Cursor::new(b"".as_slice()),
            &mut out,
            &mut err_buf,
        )
        .unwrap_err();
        assert_eq!(
            err.message,
            format!("SHA1 COLLISION FOUND WITH {} !", blob_oid)
        );
    }
}

