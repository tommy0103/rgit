//! The unified object database facade used by every higher layer.
//!
//! Hidden invariants:
//! - Lookups check loaded packs before loose files (avoiding loose filesystem `stat`/`open`
//!   storms on packed repositories while preserving content equivalence by SHA-1), then fall
//!   back to loose objects and recursively loaded alternates.
//! - Cross-pack and cross-alternate `REF_DELTA` chains resolve seamlessly via a cycle-safe
//!   resolver callback passed into [`PackFile::read_at_with_resolver`].
//! - Alternates are loaded from `<objects_dir>/info/alternates` and
//!   `GIT_ALTERNATE_OBJECT_DIRECTORIES` with canonical path deduplication and a max depth cap.
//! - [`Odb::for_each_reachable`] uses an iterative worklist (never recursion) and cleanly skips
//!   passive `160000` (`FileMode::Gitlink`) submodule entries.

use crate::error::{Error, Result};
use crate::loose::LooseStore;
use crate::pack::PackFile;
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_refs_config::{Config, RepoPaths};
use std::collections::{BTreeSet, HashSet};
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Maximum depth when following chained `objects/info/alternates` files (matches Git's limit of 5).
const MAX_ALTERNATE_DEPTH: usize = 5;

/// Where an object was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectSource {
    /// Loose file under `objects/xx/...`.
    Loose,
    /// Packfile entry.
    Pack,
    /// Reconstructed from an alternate object store.
    Alternate,
}

/// A fully inflated object: kind plus payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectData {
    kind: ObjectKind,
    data: Vec<u8>,
}

impl ObjectData {
    /// Wraps kind + payload.
    pub fn new(kind: ObjectKind, data: Vec<u8>) -> Self {
        ObjectData { kind, data }
    }

    /// Object kind.
    pub fn kind(&self) -> ObjectKind {
        self.kind
    }

    /// Payload bytes (no object header).
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Consumes and returns the payload.
    pub fn into_data(self) -> Vec<u8> {
        self.data
    }

    /// Payload length.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// True when the payload is empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

/// Default abbreviated object id length (`core.abbrev=auto` / unset / garbage).
pub const DEFAULT_ABBREV_LEN: usize = 7;

/// Minimum abbreviated object id length honored by Git's `core.abbrev` policy.
pub const MIN_ABBREV_LEN: usize = 4;

/// Maximum abbreviation length: the full SHA-1 hex hash.
pub const MAX_ABBREV_LEN: usize = 40;

/// Resolves the starting abbreviation length once for every `core.abbrev` consumer.
///
/// Returns `None` for "full hash" (`core.abbrev=no`/`false`, or an explicit `requested_len`
/// of `Some(0)`); otherwise returns the clamped `4..=40` starting prefix length. `auto`,
/// an unset/empty key, and unparseable values all use [`DEFAULT_ABBREV_LEN`].
pub fn core_abbrev_len(config: &Config, requested_len: Option<usize>) -> Option<usize> {
    if let Some(n) = requested_len {
        return if n == 0 {
            None
        } else {
            Some(n.clamp(MIN_ABBREV_LEN, MAX_ABBREV_LEN))
        };
    }
    match config.get("core.abbrev").as_deref().map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("no") || v.eq_ignore_ascii_case("false") => None,
        Some(v) if v.is_empty() || v.eq_ignore_ascii_case("auto") => Some(DEFAULT_ABBREV_LEN),
        Some(v) => v
            .parse::<usize>()
            .map(|n| n.clamp(MIN_ABBREV_LEN, MAX_ABBREV_LEN))
            .ok()
            .or(Some(DEFAULT_ABBREV_LEN)),
        None => Some(DEFAULT_ABBREV_LEN),
    }
}

/// Object database: loose objects plus every discovered pack and alternate store, with bounded
/// caches.
#[derive(Debug)]
pub struct Odb {
    objects_dir: PathBuf,
    loose: LooseStore,
    packs: Vec<PackFile>,
    alternates: Vec<Odb>,
}

impl Odb {
    /// Opens the object database rooted at `objects_dir`, discovering packs in `objects/pack`
    /// and passively loading alternates from `objects/info/alternates` and
    /// `GIT_ALTERNATE_OBJECT_DIRECTORIES`.
    pub fn open(objects_dir: impl Into<PathBuf>) -> Result<Self> {
        let objects_dir = objects_dir.into();
        let mut visited_dirs = HashSet::new();
        visited_dirs.insert(canonical_or_raw(&objects_dir));

        let loose = LooseStore::new(objects_dir.clone());
        let packs = discover_packs(&objects_dir)?;
        let alternates = load_alternates(&objects_dir, true, 0, &mut visited_dirs)?;

        Ok(Odb {
            objects_dir,
            loose,
            packs,
            alternates,
        })
    }

    /// Opens the object database for a discovered repository, honouring `objects` /
    /// `objects/info/alternates` configuration supplied by the caller.
    pub fn open_repo(repo: &RepoPaths) -> Result<Self> {
        Odb::open(repo.object_dir())
    }

    /// Root objects directory.
    pub fn objects_dir(&self) -> &Path {
        &self.objects_dir
    }

    /// Loose store accessor.
    pub fn loose(&self) -> &LooseStore {
        &self.loose
    }

    /// Currently loaded packs (sorted newest-mtime-first).
    pub fn packs(&self) -> &[PackFile] {
        &self.packs
    }

    /// Currently loaded alternate object databases.
    pub fn alternates(&self) -> &[Odb] {
        &self.alternates
    }

    /// Rescans `objects/pack` and alternates for newly added or removed packs/alternates.
    pub fn refresh(&mut self) -> Result<()> {
        let mut visited_dirs = HashSet::new();
        visited_dirs.insert(canonical_or_raw(&self.objects_dir));
        self.packs = discover_packs(&self.objects_dir)?;
        self.alternates = load_alternates(&self.objects_dir, true, 0, &mut visited_dirs)?;
        Ok(())
    }

    /// Reads an object, or `None` when absent.
    ///
    /// Searches loaded packs first (avoiding loose `stat`/`open` probes on packed repos), then
    /// loose objects, then alternates. Resolves cross-pack/loose/alternate `REF_DELTA` bases.
    pub fn read(&self, id: &ObjectId) -> Result<Option<ObjectData>> {
        let mut resolving = HashSet::new();
        resolving.insert(*id);
        self.read_rooted(self, id, &resolving)
            .map(|opt| opt.map(|(kind, data, _)| ObjectData::new(kind, data)))
    }

    /// Reads an object along with where it was located (`Loose`, `Pack`, or `Alternate`).
    pub fn read_with_source(&self, id: &ObjectId) -> Result<Option<(ObjectData, ObjectSource)>> {
        let mut resolving = HashSet::new();
        resolving.insert(*id);
        self.read_rooted(self, id, &resolving)
            .map(|opt| opt.map(|(kind, data, src)| (ObjectData::new(kind, data), src)))
    }

    fn read_rooted(
        &self,
        root: &Odb,
        id: &ObjectId,
        resolving: &HashSet<ObjectId>,
    ) -> Result<Option<(ObjectKind, Vec<u8>, ObjectSource)>> {
        // 1. Check packs first (newest-first).
        for pack in &self.packs {
            if let Some(off) = pack.index().offset_of(id)? {
                let (kind, data) = pack.read_at_with_resolver(off, &|base_id| {
                    root.resolve_external_base(base_id, resolving)
                })?;
                return Ok(Some((kind, data, ObjectSource::Pack)));
            }
        }

        // 2. Check loose objects.
        if let Some((kind, data)) = self.loose.read(id)? {
            return Ok(Some((kind, data, ObjectSource::Loose)));
        }

        // 3. Check alternates (preserving `root` so thin alternate packs can also resolve
        //    bases across sibling stores without re-inserting `id` into `resolving`).
        for alt in &self.alternates {
            if let Some((kind, data, _)) = alt.read_rooted(root, id, resolving)? {
                return Ok(Some((kind, data, ObjectSource::Alternate)));
            }
        }

        Ok(None)
    }

    fn resolve_external_base(
        &self,
        base_id: &ObjectId,
        resolving: &HashSet<ObjectId>,
    ) -> Result<(ObjectKind, Vec<u8>)> {
        if resolving.contains(base_id) {
            return Err(Error::DeltaChain(format!(
                "cross-pack REF_DELTA cycle detected on object {}",
                base_id
            )));
        }
        let mut child_resolving = resolving.clone();
        child_resolving.insert(*base_id);
        match self.read_rooted(self, base_id, &child_resolving)? {
            Some((kind, data, _)) => Ok((kind, data)),
            None => Err(Error::NotFound(base_id.to_hex())),
        }
    }

    /// Reads only kind + size, avoiding full inflation where possible.
    pub fn read_header(&self, id: &ObjectId) -> Result<Option<(ObjectKind, u64)>> {
        let mut resolving = HashSet::new();
        resolving.insert(*id);
        self.read_header_rooted(self, id, &resolving)
    }

    fn read_header_rooted(
        &self,
        root: &Odb,
        id: &ObjectId,
        resolving: &HashSet<ObjectId>,
    ) -> Result<Option<(ObjectKind, u64)>> {
        // 1. Check packs first.
        for pack in &self.packs {
            if let Some(off) = pack.index().offset_of(id)? {
                let hdr = pack.read_header_at_with_resolver(off, &|base_id| {
                    root.resolve_external_header(base_id, resolving)
                })?;
                return Ok(Some(hdr));
            }
        }

        // 2. Check loose store.
        if let Some(hdr) = self.loose.read_header(id)? {
            return Ok(Some(hdr));
        }

        // 3. Check alternates.
        for alt in &self.alternates {
            if let Some(hdr) = alt.read_header_rooted(root, id, resolving)? {
                return Ok(Some(hdr));
            }
        }

        Ok(None)
    }

    fn resolve_external_header(
        &self,
        base_id: &ObjectId,
        resolving: &HashSet<ObjectId>,
    ) -> Result<(ObjectKind, u64)> {
        if resolving.contains(base_id) {
            return Err(Error::DeltaChain(format!(
                "cross-pack REF_DELTA cycle detected while reading header for {}",
                base_id
            )));
        }
        let mut child_resolving = resolving.clone();
        child_resolving.insert(*base_id);
        match self.read_header_rooted(self, base_id, &child_resolving)? {
            Some(pair) => Ok(pair),
            None => Err(Error::NotFound(base_id.to_hex())),
        }
    }

    /// True when the object exists (packed, loose, or in an alternate).
    pub fn exists(&self, id: &ObjectId) -> Result<bool> {
        for pack in &self.packs {
            if pack.index().contains(id)? {
                return Ok(true);
            }
        }
        if self.loose.exists(id) {
            return Ok(true);
        }
        for alt in &self.alternates {
            if alt.exists(id)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Writes an object as a loose file and returns its id.
    pub fn write(&self, kind: ObjectKind, payload: &[u8]) -> Result<ObjectId> {
        self.loose.write(kind, payload)
    }

    /// Visits every unique object id known to the database (loose + packed + alternates).
    pub fn for_each_id(&self, visit: &mut dyn FnMut(ObjectId) -> Result<()>) -> Result<()> {
        let mut seen = HashSet::new();
        self.for_each_id_dedup(&mut seen, visit)
    }

    fn for_each_id_dedup(
        &self,
        seen: &mut HashSet<ObjectId>,
        visit: &mut dyn FnMut(ObjectId) -> Result<()>,
    ) -> Result<()> {
        // Visit packed objects.
        for pack in &self.packs {
            let idx = pack.index();
            let count = idx.object_count();
            for n in 0..count {
                let id = idx.id_at(n)?;
                if seen.insert(id) {
                    visit(id)?;
                }
            }
        }

        // Visit loose objects.
        self.loose.for_each_id(&mut |id| {
            if seen.insert(id) {
                visit(id)?;
            }
            Ok(())
        })?;

        // Visit alternates.
        for alt in &self.alternates {
            alt.for_each_id_dedup(seen, visit)?;
        }

        Ok(())
    }

    /// Visits every object id reachable from `tips` (commit/tree/blob/tag closure) using an
    /// iterative worklist. Passive `160000` (`FileMode::Gitlink`) submodule entries are skipped.
    pub fn for_each_reachable(
        &self,
        tips: &[ObjectId],
        visit: &mut dyn FnMut(ObjectId, ObjectKind) -> Result<()>,
    ) -> Result<()> {
        let mut seen: HashSet<ObjectId> = HashSet::new();
        let mut stack: Vec<ObjectId> = Vec::with_capacity(tips.len());

        for &tip in tips {
            if seen.insert(tip) {
                stack.push(tip);
            }
        }

        while let Some(id) = stack.pop() {
            let obj = self
                .read(&id)?
                .ok_or_else(|| Error::NotFound(id.to_hex()))?;
            let kind = obj.kind();
            visit(id, kind)?;

            match kind {
                ObjectKind::Blob => {}
                ObjectKind::Commit => {
                    let commit = Commit::parse(obj.data())?;
                    let tree_id = *commit.tree();
                    if seen.insert(tree_id) {
                        stack.push(tree_id);
                    }
                    for &parent in commit.parents() {
                        if seen.insert(parent) {
                            stack.push(parent);
                        }
                    }
                }
                ObjectKind::Tree => {
                    let tree = Tree::parse(obj.data())?;
                    for entry in tree.entries() {
                        // Passive 160000 gitlink entries point to commits in external submodule
                        // repos and do not live in this ODB.
                        if entry.mode() == FileMode::Gitlink {
                            continue;
                        }
                        let entry_id = *entry.id();
                        if seen.insert(entry_id) {
                            stack.push(entry_id);
                        }
                    }
                }
                ObjectKind::Tag => {
                    let tag = Tag::parse(obj.data())?;
                    let target_id = *tag.object();
                    if seen.insert(target_id) {
                        stack.push(target_id);
                    }
                }
            }
        }

        Ok(())
    }

    /// Finds every unique object id matching `hex_prefix` (case-insensitive, 1..=40 hex chars)
    /// across packs, loose objects, and alternates.
    pub fn resolve_prefix(&self, hex_prefix: &str) -> Result<Vec<ObjectId>> {
        let p = hex_prefix.as_bytes();
        if p.is_empty() || p.len() > 40 || !p.iter().all(|b| b.is_ascii_hexdigit()) {
            return Ok(Vec::new());
        }

        // Fast exact-lookup path for full 40-char hex strings.
        if p.len() == 40 {
            let id = ObjectId::from_hex(hex_prefix)?;
            return if self.exists(&id)? {
                Ok(vec![id])
            } else {
                Ok(Vec::new())
            };
        }

        let lower = hex_prefix.to_ascii_lowercase();
        let mut matches = BTreeSet::new();
        self.collect_prefix_matches(&lower, &mut matches)?;
        Ok(matches.into_iter().collect())
    }

    /// Returns the canonical short hex spelling of `id`, growing the prefix until it is unique
    /// in this object database (or until the full 40-hex hash is reached).
    ///
    /// This is the workspace's only `core.abbrev`/unique-prefix policy. The starting length is
    /// resolved by [`core_abbrev_len`]:
    /// - `requested_len = Some(0)` or `core.abbrev = no`/`false` -> the full 40-hex hash;
    /// - an explicit `requested_len` is clamped to `4..=40`;
    /// - an integer `core.abbrev` is clamped to `4..=40`;
    /// - `auto`/unset/empty/garbage falls back to the 7-character default.
    ///
    /// If [`Odb::resolve_prefix`] itself fails (an I/O or pack-index error), the current
    /// candidate prefix is returned rather than the full hash; this keeps formatting callers
    /// deterministic and mirrors the CLI's long-standing behavior.
    pub fn unique_abbrev(
        &self,
        config: &Config,
        id: &ObjectId,
        requested_len: Option<usize>,
    ) -> String {
        let Some(start) = core_abbrev_len(config, requested_len) else {
            return id.to_hex();
        };
        let full = id.to_hex();
        let mut len = start;
        while len < MAX_ABBREV_LEN {
            match self.resolve_prefix(&full[..len]) {
                Ok(matches) if matches.len() <= 1 && matches.iter().all(|m| m == id) => {
                    return full[..len].to_string();
                }
                Ok(_) => len += 1,
                Err(_) => return full[..len].to_string(),
            }
        }
        full
    }

    fn collect_prefix_matches(
        &self,
        lower_prefix: &str,
        matches: &mut BTreeSet<ObjectId>,
    ) -> Result<()> {
        // 1. Search pack indexes via fanout binary search.
        for pack in &self.packs {
            for id in pack.index().find_prefix(lower_prefix)? {
                matches.insert(id);
            }
        }

        // 2. Search matching loose object fanout directory(ies).
        collect_loose_prefix_matches(self.loose.root(), lower_prefix, matches)?;

        // 3. Search alternates.
        for alt in &self.alternates {
            alt.collect_prefix_matches(lower_prefix, matches)?;
        }

        Ok(())
    }
}

/// Scans `objects_dir/pack` for `*.pack` files paired with a companion `*.idx`, returning them
/// sorted newest-mtime-first (matching Git's MRU pack lookup ordering).
fn discover_packs(objects_dir: &Path) -> Result<Vec<PackFile>> {
    let pack_dir = objects_dir.join("pack");
    let rd = match fs::read_dir(&pack_dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(Error::Io(e)),
    };

    let mut candidates: Vec<(SystemTime, PathBuf)> = Vec::new();
    for entry_res in rd {
        let entry = entry_res?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("pack") {
            continue;
        }
        let idx_path = path.with_extension("idx");
        if !idx_path.is_file() {
            continue;
        }
        let mtime = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        candidates.push((mtime, path));
    }

    // Sort newest-first; tie-break deterministically by path descending.
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    let mut packs = Vec::with_capacity(candidates.len());
    for (_, pack_path) in candidates {
        packs.push(PackFile::open(&pack_path)?);
    }
    Ok(packs)
}

/// Loads alternate object databases from `GIT_ALTERNATE_OBJECT_DIRECTORIES` (at top level only)
/// and `<objects_dir>/info/alternates`, guarding against cycles and excessive nesting depth.
fn load_alternates(
    objects_dir: &Path,
    include_env: bool,
    depth: usize,
    visited: &mut HashSet<PathBuf>,
) -> Result<Vec<Odb>> {
    if depth >= MAX_ALTERNATE_DEPTH {
        return Ok(Vec::new());
    }

    let mut alt_paths: Vec<PathBuf> = Vec::new();

    if include_env {
        if let Some(env_val) = env::var_os("GIT_ALTERNATE_OBJECT_DIRECTORIES") {
            for raw in env::split_paths(&env_val) {
                if !raw.as_os_str().is_empty() {
                    alt_paths.push(raw);
                }
            }
        }
    }

    let alternates_file = objects_dir.join("info").join("alternates");
    match fs::read_to_string(&alternates_file) {
        Ok(content) => {
            for line in content.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let unquoted = unquote_alternate_line(trimmed);
                let p = PathBuf::from(unquoted);
                let resolved = if p.is_absolute() {
                    p
                } else {
                    objects_dir.join(p)
                };
                alt_paths.push(resolved);
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(Error::Io(e)),
    }

    let mut alternates = Vec::new();
    for alt_dir in alt_paths {
        if !alt_dir.is_dir() {
            continue;
        }
        let canon = canonical_or_raw(&alt_dir);
        if !visited.insert(canon) {
            continue;
        }
        let loose = LooseStore::new(alt_dir.clone());
        let packs = discover_packs(&alt_dir)?;
        let nested = load_alternates(&alt_dir, false, depth + 1, visited)?;
        alternates.push(Odb {
            objects_dir: alt_dir,
            loose,
            packs,
            alternates: nested,
        });
    }

    Ok(alternates)
}

/// Unquotes a C-style quoted line from `objects/info/alternates` if surrounded by `"..."`.
fn unquote_alternate_line(line: &str) -> String {
    if line.len() >= 2 && line.starts_with('"') && line.ends_with('"') {
        let inner = &line[1..line.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        out
    } else {
        line.to_string()
    }
}

fn canonical_or_raw(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Searches loose object fanout directories for objects whose 40-char lowercase hex starts with
/// `lower_prefix` (length 1..40).
fn collect_loose_prefix_matches(
    objects_dir: &Path,
    lower_prefix: &str,
    matches: &mut BTreeSet<ObjectId>,
) -> Result<()> {
    let fanout_dirs: Vec<String> = if lower_prefix.len() == 1 {
        let first = lower_prefix.as_bytes()[0] as char;
        "0123456789abcdef"
            .chars()
            .map(|c| format!("{}{}", first, c))
            .collect()
    } else {
        vec![lower_prefix[..2].to_string()]
    };

    let rest_prefix = if lower_prefix.len() > 2 {
        &lower_prefix[2..]
    } else {
        ""
    };

    for dir_name in fanout_dirs {
        let sub_dir = objects_dir.join(&dir_name);
        let rd = match fs::read_dir(&sub_dir) {
            Ok(rd) => rd,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(Error::Io(e)),
        };

        let mut hex = String::with_capacity(40);
        for entry_res in rd {
            let entry = entry_res?;
            let fname_os = entry.file_name();
            let Some(fname) = fname_os.to_str() else {
                continue;
            };
            if fname.len() != 38 || !fname.starts_with(rest_prefix) {
                continue;
            }
            if !fname
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            {
                continue;
            }
            if !entry.file_type()?.is_file() {
                continue;
            }
            hex.clear();
            hex.push_str(&dir_name);
            hex.push_str(fname);
            matches.insert(ObjectId::from_hex(&hex)?);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta::create_delta;
    use crate::pack::test_helpers::{write_pack_and_idx, RawPackEntry, TempDir};
    use rgit_hash_zlib::CompressionLevel;
    use rgit_object::{Commit, FileMode, Signature, Tag, Timestamp, Tree, TreeEntry};

    fn make_sig(name: &str, secs: i64) -> Signature {
        Signature::new(name, "test@example.com", Timestamp::new(secs, 0))
    }

    #[test]
    fn odb_open_read_write_pack_loose_refresh_and_prefix() {
        let tmp = TempDir::new("odb_core");
        let objects_dir = tmp.path.join("objects");
        fs::create_dir_all(&objects_dir).unwrap();

        let mut odb = Odb::open(&objects_dir).expect("open empty odb");
        assert_eq!(odb.objects_dir(), objects_dir.as_path());
        assert!(odb.packs().is_empty());

        // Write a loose blob.
        let loose_payload = b"hello loose world\n";
        let loose_id = odb.write(ObjectKind::Blob, loose_payload).expect("write loose");
        assert!(odb.exists(&loose_id).unwrap());
        assert_eq!(
            odb.read_header(&loose_id).unwrap(),
            Some((ObjectKind::Blob, loose_payload.len() as u64))
        );
        let (data, src) = odb
            .read_with_source(&loose_id)
            .unwrap()
            .expect("read loose");
        assert_eq!(src, ObjectSource::Loose);
        assert_eq!(data.kind(), ObjectKind::Blob);
        assert_eq!(data.data(), loose_payload);

        // Add a pack containing a base blob and a REF_DELTA whose base is the loose object!
        let packed_blob = b"packed base object\n".to_vec();
        let packed_id = rgit_object::hash_object(ObjectKind::Blob, &packed_blob);

        let cross_target = b"hello loose world\nplus cross-pack ref-delta suffix\n".to_vec();
        let cross_id = rgit_object::hash_object(ObjectKind::Blob, &cross_target);
        let cross_delta = create_delta(loose_payload, &cross_target, None).expect("delta");

        write_pack_and_idx(
            &objects_dir.join("pack"),
            "pack-0001",
            &[
                RawPackEntry::Base {
                    kind: ObjectKind::Blob,
                    payload: packed_blob.clone(),
                },
                RawPackEntry::RefDelta {
                    id: cross_id,
                    base_id: loose_id,
                    delta: cross_delta,
                },
            ],
            CompressionLevel::Default,
        );

        // Before refresh, packed objects aren't loaded yet.
        assert!(!odb.exists(&packed_id).unwrap());

        // After refresh, pack is discovered and cross-store REF_DELTA resolves cleanly.
        odb.refresh().expect("refresh");
        assert_eq!(odb.packs().len(), 1);
        assert!(odb.exists(&packed_id).unwrap());
        assert!(odb.exists(&cross_id).unwrap());

        let (p_data, p_src) = odb.read_with_source(&packed_id).unwrap().expect("packed");
        assert_eq!(p_src, ObjectSource::Pack);
        assert_eq!(p_data.data(), packed_blob.as_slice());

        // Cross-pack/loose REF_DELTA full read + header-only read.
        assert_eq!(
            odb.read_header(&cross_id).unwrap(),
            Some((ObjectKind::Blob, cross_target.len() as u64))
        );
        let c_data = odb.read(&cross_id).unwrap().expect("cross delta");
        assert_eq!(c_data.kind(), ObjectKind::Blob);
        assert_eq!(c_data.data(), cross_target.as_slice());

        // for_each_id visits every unique id across loose and pack.
        let mut all_ids = BTreeSet::new();
        odb.for_each_id(&mut |id| {
            all_ids.insert(id);
            Ok(())
        })
        .unwrap();
        let expected: BTreeSet<_> = [loose_id, packed_id, cross_id].into_iter().collect();
        assert_eq!(all_ids, expected);

        // resolve_prefix matches loose, packed, short, uppercase, and exact 40-char prefixes.
        assert_eq!(
            odb.resolve_prefix(&loose_id.abbreviated(8).to_uppercase()).unwrap(),
            vec![loose_id]
        );
        assert_eq!(
            odb.resolve_prefix(&packed_id.abbreviated(6)).unwrap(),
            vec![packed_id]
        );
        assert_eq!(
            odb.resolve_prefix(&cross_id.to_hex()).unwrap(),
            vec![cross_id]
        );
        assert!(odb.resolve_prefix("not-hex!").unwrap().is_empty());
        assert!(odb.resolve_prefix("").unwrap().is_empty());
    }

    #[test]
    fn odb_alternates_relative_absolute_comments_cycles_and_cross_alt_ref_delta() {
        let tmp = TempDir::new("odb_alternates");
        let alt_objects = tmp.path.join("alt_repo").join("objects");
        let main_objects = tmp.path.join("main_repo").join("objects");
        fs::create_dir_all(alt_objects.join("info")).unwrap();
        fs::create_dir_all(main_objects.join("info")).unwrap();

        // Populate alternate with a loose blob and a packed blob.
        let alt_loose = LooseStore::new(&alt_objects);
        let alt_loose_payload = b"from alternate loose store\n";
        let alt_loose_id = alt_loose.write(ObjectKind::Blob, alt_loose_payload).unwrap();

        let alt_packed_payload = b"from alternate pack store\n".to_vec();
        let alt_packed_id = rgit_object::hash_object(ObjectKind::Blob, &alt_packed_payload);
        write_pack_and_idx(
            &alt_objects.join("pack"),
            "pack-alt",
            &[RawPackEntry::Base {
                kind: ObjectKind::Blob,
                payload: alt_packed_payload.clone(),
            }],
            CompressionLevel::Default,
        );

        // Wire a cyclic alternate pointer (main -> alt -> main) plus comments & blank lines.
        fs::write(
            main_objects.join("info/alternates"),
            "# comment line\n\n../../alt_repo/objects\n",
        )
        .unwrap();
        fs::write(
            alt_objects.join("info/alternates"),
            format!("{}\n", main_objects.display()),
        )
        .unwrap();

        // Also add a thin pack in main whose REF_DELTA base lives in the alternate!
        let derived = b"from alternate pack store\nextended in main\n".to_vec();
        let derived_id = rgit_object::hash_object(ObjectKind::Blob, &derived);
        let delta = create_delta(&alt_packed_payload, &derived, None).unwrap();
        write_pack_and_idx(
            &main_objects.join("pack"),
            "pack-main-thin",
            &[RawPackEntry::RefDelta {
                id: derived_id,
                base_id: alt_packed_id,
                delta,
            }],
            CompressionLevel::Default,
        );

        let odb = Odb::open(&main_objects).expect("open odb with cyclic alternates");
        assert_eq!(odb.alternates().len(), 1);
        assert!(odb.exists(&alt_loose_id).unwrap());
        assert!(odb.exists(&alt_packed_id).unwrap());
        assert!(odb.exists(&derived_id).unwrap());

        let (alt_data, alt_src) = odb
            .read_with_source(&alt_loose_id)
            .unwrap()
            .expect("alt loose");
        assert_eq!(alt_src, ObjectSource::Alternate);
        assert_eq!(alt_data.data(), alt_loose_payload);

        // Thin REF_DELTA in main resolves against alternate pack base.
        assert_eq!(
            odb.read_header(&derived_id).unwrap(),
            Some((ObjectKind::Blob, derived.len() as u64))
        );
        assert_eq!(
            odb.read(&derived_id).unwrap().expect("derived").data(),
            derived.as_slice()
        );

        // Prefix resolution finds objects in alternates too.
        assert_eq!(
            odb.resolve_prefix(&alt_loose_id.abbreviated(7)).unwrap(),
            vec![alt_loose_id]
        );

        // for_each_id deduplicates across main + alternates.
        let mut ids = Vec::new();
        odb.for_each_id(&mut |id| {
            ids.push(id);
            Ok(())
        })
        .unwrap();
        assert_eq!(ids.len(), 3);
    }

    #[test]
    fn odb_for_each_reachable_walks_dag_and_skips_160000_gitlinks() {
        let tmp = TempDir::new("odb_reachable");
        let objects_dir = tmp.path.join("objects");
        fs::create_dir_all(&objects_dir).unwrap();
        let odb = Odb::open(&objects_dir).expect("open odb");

        // Create blobs.
        let blob1 = odb.write(ObjectKind::Blob, b"file 1\n").unwrap();
        let blob2 = odb.write(ObjectKind::Blob, b"file 2\n").unwrap();
        let unreachable_blob = odb.write(ObjectKind::Blob, b"orphan\n").unwrap();

        // Create a subtree containing blob2.
        let mut sub_tree = Tree::new();
        sub_tree.insert(TreeEntry::new(FileMode::Regular, b"nested.txt".to_vec(), blob2));
        let sub_tree_id = odb.write(ObjectKind::Tree, &sub_tree.serialize()).unwrap();

        // Create root tree containing blob1, sub_tree, AND a passive 160000 gitlink pointing to
        // a non-existent commit OID (just like git.git's sha1collisiondetection/).
        let fake_submodule_commit =
            ObjectId::from_hex("deadbeefdeadbeefdeadbeefdeadbeefdeadbeef").unwrap();
        let mut root_tree = Tree::new();
        root_tree.insert(TreeEntry::new(FileMode::Regular, b"a.txt".to_vec(), blob1));
        root_tree.insert(TreeEntry::new(FileMode::Tree, b"sub".to_vec(), sub_tree_id));
        root_tree.insert(TreeEntry::new(
            FileMode::Gitlink,
            b"sha1collisiondetection".to_vec(),
            fake_submodule_commit,
        ));
        let root_tree_id = odb.write(ObjectKind::Tree, &root_tree.serialize()).unwrap();

        // Commit 1 (parent) -> Commit 2 -> Annotated Tag.
        let c1 = Commit::new(
            sub_tree_id,
            vec![],
            make_sig("Author", 1000),
            make_sig("Committer", 1000),
            vec![],
            "initial\n",
        );
        let c1_id = odb.write(ObjectKind::Commit, &c1.serialize()).unwrap();

        let c2 = Commit::new(
            root_tree_id,
            vec![c1_id],
            make_sig("Author", 2000),
            make_sig("Committer", 2000),
            vec![],
            "second\n",
        );
        let c2_id = odb.write(ObjectKind::Commit, &c2.serialize()).unwrap();

        let tag = Tag::new(
            c2_id,
            ObjectKind::Commit,
            "v1.0",
            Some(make_sig("Tagger", 3000)),
            "release 1.0\n",
        );
        let tag_id = odb.write(ObjectKind::Tag, &tag.serialize()).unwrap();

        let mut visited: BTreeSet<(ObjectId, ObjectKind)> = BTreeSet::new();
        odb.for_each_reachable(&[tag_id], &mut |id, kind| {
            visited.insert((id, kind));
            Ok(())
        })
        .expect("for_each_reachable should skip 160000 gitlink without failing");

        let expected: BTreeSet<_> = [
            (tag_id, ObjectKind::Tag),
            (c2_id, ObjectKind::Commit),
            (c1_id, ObjectKind::Commit),
            (root_tree_id, ObjectKind::Tree),
            (sub_tree_id, ObjectKind::Tree),
            (blob1, ObjectKind::Blob),
            (blob2, ObjectKind::Blob),
        ]
        .into_iter()
        .collect();
        assert_eq!(visited, expected);
        assert!(!visited.iter().any(|(id, _)| *id == unreachable_blob));
        assert!(!visited.iter().any(|(id, _)| *id == fake_submodule_commit));
    }

    #[test]
    fn odb_cross_pack_ref_delta_cycle_is_rejected() {
        let tmp = TempDir::new("odb_cross_cycle");
        let objects_dir = tmp.path.join("objects");
        let pack_dir = objects_dir.join("pack");
        fs::create_dir_all(&pack_dir).unwrap();

        let id_a = ObjectId::from_hex("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa").unwrap();
        let id_b = ObjectId::from_hex("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb").unwrap();
        let dummy_delta = vec![0x01, 0x01, 0x01, b'z'];

        // Pack 1 has A -> REF_DELTA(B); Pack 2 has B -> REF_DELTA(A).
        write_pack_and_idx(
            &pack_dir,
            "pack-a",
            &[RawPackEntry::RefDelta {
                id: id_a,
                base_id: id_b,
                delta: dummy_delta.clone(),
            }],
            CompressionLevel::Default,
        );
        write_pack_and_idx(
            &pack_dir,
            "pack-b",
            &[RawPackEntry::RefDelta {
                id: id_b,
                base_id: id_a,
                delta: dummy_delta,
            }],
            CompressionLevel::Default,
        );

        let odb = Odb::open(&objects_dir).expect("open odb");
        assert!(matches!(odb.read(&id_a), Err(Error::DeltaChain(_))));
        assert!(matches!(odb.read_header(&id_a), Err(Error::DeltaChain(_))));
    }

    #[test]
    fn odb_open_repo_and_pack_precedence_over_loose() {
        let tmp = TempDir::new("odb_open_repo");
        let git_dir = tmp.path.join(".git");
        let objects_dir = git_dir.join("objects");
        fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
        fs::create_dir_all(objects_dir.join("pack")).unwrap();
        fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();

        let blob = b"shared packed and loose blob\n".to_vec();
        let blob_id = rgit_object::hash_object(ObjectKind::Blob, &blob);
        write_pack_and_idx(
            &objects_dir.join("pack"),
            "pack-main",
            &[RawPackEntry::Base {
                kind: ObjectKind::Blob,
                payload: blob.clone(),
            }],
            CompressionLevel::Default,
        );

        let repo = RepoPaths::from_git_dir(&git_dir, Some(tmp.path.clone())).expect("repo");
        let odb = Odb::open_repo(&repo).expect("open_repo");
        // Write identical loose copy too; pack lookup should still win cleanly.
        odb.write(ObjectKind::Blob, &blob).unwrap();

        let (obj, src) = odb.read_with_source(&blob_id).unwrap().expect("present");
        assert_eq!(src, ObjectSource::Pack);
        assert_eq!(obj.kind(), ObjectKind::Blob);
        assert_eq!(obj.data(), blob.as_slice());
    }
    fn config_with_abbrev(value: &str) -> Config {
        Config::parse(&format!("[core]\n\tabbrev = {}\n", value)).expect("valid config")
    }

    #[test]
    fn core_abbrev_len_policy_matrix() {
        let unset = Config::new();
        assert_eq!(core_abbrev_len(&unset, None), Some(DEFAULT_ABBREV_LEN));
        assert_eq!(core_abbrev_len(&unset, Some(0)), None);
        assert_eq!(core_abbrev_len(&unset, Some(2)), Some(MIN_ABBREV_LEN));
        assert_eq!(core_abbrev_len(&unset, Some(41)), Some(MAX_ABBREV_LEN));

        for value in ["no", "false", "NO", "FALSE"] {
            assert_eq!(
                core_abbrev_len(&config_with_abbrev(value), None),
                None,
                "core.abbrev={value} must mean full hash"
            );
        }
        for value in ["auto", "", "   ", "garbage", "3.5"] {
            assert_eq!(
                core_abbrev_len(&config_with_abbrev(value), None),
                Some(DEFAULT_ABBREV_LEN),
                "core.abbrev={value:?} must use the default length"
            );
        }
        assert_eq!(
            core_abbrev_len(&config_with_abbrev("12"), None),
            Some(12)
        );
        assert_eq!(
            core_abbrev_len(&config_with_abbrev("2"), None),
            Some(MIN_ABBREV_LEN)
        );
        assert_eq!(
            core_abbrev_len(&config_with_abbrev("100"), None),
            Some(MAX_ABBREV_LEN)
        );
        // An explicit request wins over `core.abbrev`, and `Some(0)` still means full hash.
        assert_eq!(
            core_abbrev_len(&config_with_abbrev("no"), Some(8)),
            Some(8)
        );
        assert_eq!(core_abbrev_len(&config_with_abbrev("no"), Some(0)), None);
    }

    #[test]
    fn unique_abbrev_honors_full_hash_clamping_and_requested_length() {
        let tmp = TempDir::new("odb_unique_abbrev_policy");
        let objects_dir = tmp.path.join("objects");
        fs::create_dir_all(&objects_dir).unwrap();
        let odb = Odb::open(&objects_dir).expect("open odb");
        let id = odb
            .write(ObjectKind::Blob, b"unique abbrev policy\n")
            .expect("write blob");
        let full = id.to_hex();

        assert_eq!(odb.unique_abbrev(&config_with_abbrev("no"), &id, None), full);
        assert_eq!(odb.unique_abbrev(&Config::new(), &id, Some(0)), full);
        assert_eq!(odb.unique_abbrev(&Config::new(), &id, Some(41)), full);

        let short = odb.unique_abbrev(&config_with_abbrev("12"), &id, None);
        assert_eq!(short, full[..12]);
        let clamped = odb.unique_abbrev(&Config::new(), &id, Some(2));
        assert_eq!(clamped, full[..MIN_ABBREV_LEN]);
        let requested = odb.unique_abbrev(&config_with_abbrev("no"), &id, Some(9));
        assert_eq!(requested, full[..9]);
    }

    #[test]
    fn unique_abbrev_grows_past_ambiguous_prefix() {
        use std::collections::HashMap;

        let tmp = TempDir::new("odb_unique_abbrev_collision");
        let objects_dir = tmp.path.join("objects");
        fs::create_dir_all(&objects_dir).unwrap();
        let odb = Odb::open(&objects_dir).expect("open odb");

        // Find two distinct blob contents sharing the same 4-hex prefix (~16-bit birthday
        // search), then materialize only those two objects.
        let mut buckets: HashMap<String, (Vec<u8>, ObjectId)> = HashMap::new();
        let mut pair = None;
        for i in 0..200_000u32 {
            let payload = format!("collision-fixture-{i}\n").into_bytes();
            let id = rgit_object::hash_object(ObjectKind::Blob, &payload);
            let prefix = id.to_hex()[..MIN_ABBREV_LEN].to_string();
            if let Some((prev_payload, prev_id)) = buckets.get(&prefix) {
                if *prev_id != id {
                    pair = Some((prev_payload.clone(), *prev_id, payload, id));
                    break;
                }
            } else {
                buckets.insert(prefix, (payload, id));
            }
        }
        let (first_payload, first_id, second_payload, second_id) =
            pair.expect("expected a 4-hex collision within 200k blobs");
        assert_eq!(
            &first_id.to_hex()[..MIN_ABBREV_LEN],
            &second_id.to_hex()[..MIN_ABBREV_LEN]
        );

        assert_eq!(odb.write(ObjectKind::Blob, &first_payload).unwrap(), first_id);
        assert_eq!(
            odb.write(ObjectKind::Blob, &second_payload).unwrap(),
            second_id
        );

        let short = odb.unique_abbrev(&Config::new(), &first_id, Some(MIN_ABBREV_LEN));
        assert!(
            short.len() > MIN_ABBREV_LEN,
            "ambiguous {MIN_ABBREV_LEN}-hex prefix must grow: {short}"
        );
        assert_eq!(short, first_id.to_hex()[..short.len()]);
        assert_eq!(odb.resolve_prefix(&short).unwrap(), vec![first_id]);
        assert_ne!(&second_id.to_hex()[..short.len()], short);
    }

}
