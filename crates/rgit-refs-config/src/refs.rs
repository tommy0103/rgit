//! Reference storage: loose refs, `packed-refs`, symbolic refs, reflogs and atomic updates.
//!
//! Hidden invariants:
//! - Single-ref lookups (`read`, `resolve`) check the loose ref file directly by path first,
//!   and only fall back to `packed-refs` (using binary search over sorted packed lines, never
//!   scanning loose ref directories).
//! - Ref updates are atomic: acquire `<ref>.lock`, check compare-and-swap precondition against
//!   current value, append reflog entry *before* replacing the ref file, then commit (fsync +
//!   rename). Stale locks are never silently stolen.
//! - Directory/file (D/F) conflicts between e.g. `refs/heads/a` and `refs/heads/a/b` are
//!   detected and rejected cleanly before modifying refs.
//! - `list()` tolerates malformed loose refs by skipping them (Git enumeration behavior);
//!   callers that must reject a corrupt source (local clone's direct-copy path) use the
//!   strict `find_corrupt_loose_ref()` probe instead of a hand-rolled ref scan.
//! - Per-worktree refs (`HEAD`, `refs/bisect/*`, `refs/worktree/*`, `refs/rewritten/*`, and
//!   top-level pseudorefs like `ORIG_HEAD`, `MERGE_HEAD`) live under `git_dir`; shared refs
//!   (`refs/heads/*`, `refs/tags/*`, `refs/remotes/*`, etc.) live under `common_dir`.

use crate::error::{Error, Result};
use crate::lockfile::LockFile;
use crate::refname::RefName;
use crate::repo::RepoPaths;
use rgit_object::{ObjectId, Signature, Timestamp};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_SYMREF_DEPTH: usize = 5;

/// The value a reference currently holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RefValue {
    /// A direct object id.
    Direct(ObjectId),
    /// A symbolic reference (`ref: refs/heads/main`).
    Symbolic(String),
}

/// One entry from a reference listing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefEntry {
    name: RefName,
    value: RefValue,
    peeled: Option<ObjectId>,
}

impl RefEntry {
    /// Builds a listing entry.
    pub fn new(name: RefName, value: RefValue, peeled: Option<ObjectId>) -> Self {
        RefEntry {
            name,
            value,
            peeled,
        }
    }

    /// Fully-qualified name.
    pub fn name(&self) -> &RefName {
        &self.name
    }

    /// Stored value (direct or symbolic).
    pub fn value(&self) -> &RefValue {
        &self.value
    }

    /// Peeled id from `packed-refs` (`^<oid>` line), when present.
    pub fn peeled(&self) -> Option<&ObjectId> {
        self.peeled.as_ref()
    }
}

/// One reflog line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReflogEntry {
    old: ObjectId,
    new: ObjectId,
    who: Signature,
    message: String,
}

impl ReflogEntry {
    /// Builds a reflog entry.
    pub fn new(old: ObjectId, new: ObjectId, who: Signature, message: impl Into<String>) -> Self {
        ReflogEntry {
            old,
            new,
            who,
            message: message.into(),
        }
    }

    /// Previous value (all-zero id for creation).
    pub fn old(&self) -> &ObjectId {
        &self.old
    }

    /// New value.
    pub fn new_id(&self) -> &ObjectId {
        &self.new
    }

    /// Who performed the update.
    pub fn who(&self) -> &Signature {
        &self.who
    }

    /// Free-form message (may be empty).
    pub fn message(&self) -> &str {
        &self.message
    }
}

/// Interpreted `HEAD`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Head {
    /// `HEAD` points at an unborn branch.
    Unborn {
        /// Branch name `HEAD` refers to.
        refname: String,
    },
    /// `HEAD` is attached to a branch that resolves to an id.
    Attached {
        /// Branch name.
        refname: String,
        /// Commit id.
        id: ObjectId,
    },
    /// `HEAD` holds a detached commit id.
    Detached {
        /// Commit id.
        id: ObjectId,
    },
}

impl Head {
    /// Commit id when `HEAD` resolves to one.
    pub fn id(&self) -> Option<ObjectId> {
        match self {
            Head::Unborn { .. } => None,
            Head::Attached { id, .. } | Head::Detached { id } => Some(*id),
        }
    }

    /// Branch name when `HEAD` is attached or unborn.
    pub fn refname(&self) -> Option<&str> {
        match self {
            Head::Unborn { refname } | Head::Attached { refname, .. } => Some(refname),
            Head::Detached { .. } => None,
        }
    }
}

/// Options for `pack-refs`.
#[derive(Clone, Debug, Default)]
pub struct PackRefsOptions {
    /// Pack everything (`--all`), including `refs/remotes` and `refs/tags`.
    pub all: bool,
    /// Prune loose copies after packing (`--prune`, default in Git CLI; note: set `prune: true`
    /// to remove packed loose refs).
    pub prune: bool,
    /// Keep unreachable loose refs (`--no-prune` inverse).
    pub keep_unreachable: bool,
}

/// Reference database for one repository (or one linked worktree plus its common dir).
#[derive(Debug)]
pub struct RefStore {
    git_dir: PathBuf,
    common_dir: PathBuf,
}

impl RefStore {
    /// Opens the ref store for `repo`.
    pub fn open(repo: &RepoPaths) -> Result<Self> {
        Ok(RefStore {
            git_dir: repo.git_dir().to_path_buf(),
            common_dir: repo.common_dir().to_path_buf(),
        })
    }

    /// Per-worktree administrative directory.
    pub fn git_dir(&self) -> &Path {
        &self.git_dir
    }

    /// Shared administrative directory.
    pub fn common_dir(&self) -> &Path {
        &self.common_dir
    }

    /// Filesystem path of the loose ref file for `name`.
    fn loose_ref_path(&self, name: &str) -> PathBuf {
        if RefName::is_per_worktree(name) {
            self.git_dir.join(name)
        } else {
            self.common_dir.join(name)
        }
    }

    /// Filesystem path of the reflog file for `name`.
    fn reflog_path(&self, name: &str) -> PathBuf {
        if RefName::is_per_worktree(name) {
            self.git_dir.join("logs").join(name)
        } else {
            self.common_dir.join("logs").join(name)
        }
    }

    /// Path of `<common_dir>/packed-refs`.
    fn packed_refs_path(&self) -> PathBuf {
        self.common_dir.join("packed-refs")
    }

    /// Reads the raw stored value of `name` without following symbolic refs.
    ///
    /// Checks the loose file first (direct `O(1)` path open, no directory scan); if absent
    /// and `name` is under `refs/` (and not per-worktree), looks up `packed-refs`.
    pub fn read(&self, name: &str) -> Result<Option<RefValue>> {
        if let Some(val) = self.read_loose(name)? {
            return Ok(Some(val));
        }
        if !RefName::is_per_worktree(name) && name.starts_with("refs/") {
            if let Some((oid, _peeled)) = self.lookup_packed(name)? {
                return Ok(Some(RefValue::Direct(oid)));
            }
        }
        Ok(None)
    }

    /// Reads a loose ref file directly, returning `None` if it does not exist or is a directory.
    fn read_loose(&self, name: &str) -> Result<Option<RefValue>> {
        let path = self.loose_ref_path(name);
        match fs::read(&path) {
            Ok(bytes) => parse_loose_ref_bytes(&bytes, name).map(Some),
            Err(e)
                if e.kind() == std::io::ErrorKind::NotFound
                    || e.kind() == std::io::ErrorKind::NotADirectory
                    || is_is_a_directory(&e) =>
            {
                Ok(None)
            }
            Err(e) => Err(Error::Io(e)),
        }
    }

    /// Looks up a single ref in `packed-refs` without scanning loose ref directories.
    ///
    /// If `packed-refs` has the `sorted` trait (written by modern Git and by `pack_refs`),
    /// performs a binary search on byte offsets; otherwise falls back to a linear scan.
    fn lookup_packed(&self, name: &str) -> Result<Option<(ObjectId, Option<ObjectId>)>> {
        let path = self.packed_refs_path();
        let data = match fs::read(&path) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::Io(e)),
        };
        Ok(find_in_packed_refs(&data, name))
    }

    /// Reads the peeled OID of `name` if it is recorded in `packed-refs` (and not overridden
    /// by a loose ref).
    pub fn read_peeled(&self, name: &str) -> Result<Option<ObjectId>> {
        if self.read_loose(name)?.is_some() {
            return Ok(None);
        }
        if !RefName::is_per_worktree(name) && name.starts_with("refs/") {
            if let Some((_, peeled)) = self.lookup_packed(name)? {
                return Ok(peeled);
            }
        }
        Ok(None)
    }

    /// Resolves `name` to an object id, following symbolic refs (no peeling).
    pub fn resolve(&self, name: &str) -> Result<Option<ObjectId>> {
        let mut current = name.to_string();
        for _ in 0..=MAX_SYMREF_DEPTH {
            match self.read(&current)? {
                None => return Ok(None),
                Some(RefValue::Direct(oid)) => return Ok(Some(oid)),
                Some(RefValue::Symbolic(target)) => {
                    current = target;
                }
            }
        }
        Err(Error::Config(format!(
            "symbolic ref loop or max depth exceeded resolving '{}'",
            name
        )))
    }

    /// Resolves a symbolic chain to its final non-symbolic reference name.
    ///
    /// Note: returns the target ref name even if that final ref is unborn (e.g. `HEAD` ->
    /// `refs/heads/main` before the first commit). Returns `Ok(None)` if `name` itself does
    /// not exist at all.
    pub fn resolve_symbolic(&self, name: &str) -> Result<Option<RefName>> {
        let mut current = name.to_string();
        let mut followed = false;
        for _ in 0..=MAX_SYMREF_DEPTH {
            match self.read(&current)? {
                None => {
                    if followed {
                        return Ok(Some(RefName::from_raw(current)));
                    }
                    return Ok(None);
                }
                Some(RefValue::Direct(_)) => {
                    return Ok(Some(RefName::from_raw(current)));
                }
                Some(RefValue::Symbolic(target)) => {
                    followed = true;
                    current = target;
                }
            }
        }
        Err(Error::Config(format!(
            "symbolic ref loop or max depth exceeded resolving '{}'",
            name
        )))
    }

    /// Interprets `HEAD`.
    pub fn read_head(&self) -> Result<Head> {
        match self.read("HEAD")? {
            None => Err(Error::RefNotFound("HEAD".to_string())),
            Some(RefValue::Direct(id)) => Ok(Head::Detached { id }),
            Some(RefValue::Symbolic(refname)) => match self.resolve(&refname)? {
                Some(id) => Ok(Head::Attached { refname, id }),
                None => Ok(Head::Unborn { refname }),
            },
        }
    }

    /// Lists references under `prefix` (`""` for everything under `refs/`), sorted by name.
    ///
    /// Loose refs override `packed-refs` entries of the same name. Does not scan unrelated
    /// subtrees when `prefix` narrows to a directory (e.g. `"refs/heads/"`).
    pub fn list(&self, prefix: &str) -> Result<Vec<RefEntry>> {
        let mut map: BTreeMap<String, (RefValue, Option<ObjectId>)> = BTreeMap::new();

        // 1. Load matching entries from `packed-refs`.
        let packed_path = self.packed_refs_path();
        if let Ok(data) = fs::read(&packed_path) {
            for (name, oid, peeled) in parse_packed_refs(&data) {
                if name.starts_with(prefix) {
                    map.insert(name, (RefValue::Direct(oid), peeled));
                }
            }
        }

        // 2. Walk loose refs under common_dir/refs (narrowed by prefix).
        self.collect_loose_refs(&self.common_dir, prefix, false, &mut map)?;

        // 3. If linked worktree (`git_dir != common_dir`), also collect per-worktree refs
        //    under `git_dir/refs/bisect`, `git_dir/refs/worktree`, `git_dir/refs/rewritten`.
        if self.git_dir != self.common_dir {
            for wt_prefix in ["refs/bisect", "refs/worktree", "refs/rewritten"] {
                if prefix.is_empty()
                    || wt_prefix.starts_with(prefix)
                    || prefix.starts_with(wt_prefix)
                {
                    let sub_dir = self.git_dir.join(wt_prefix);
                    if sub_dir.is_dir() {
                        collect_loose_dir(&sub_dir, wt_prefix, prefix, &mut map)?;
                    }
                }
            }
        }

        Ok(map
            .into_iter()
            .map(|(name, (value, peeled))| RefEntry::new(RefName::from_raw(name), value, peeled))
            .collect())
    }

    /// Returns the name of the first loose ref under `prefix` whose file contents
    /// cannot be parsed as either a 40-hex object id or a `ref: <target>` symref.
    ///
    /// Unlike [`RefStore::list`], which silently skips malformed loose refs (Git's
    /// tolerant enumeration behavior), this strict probe exists for operations that
    /// must reject a corrupt source *before* publishing its refs, notably local
    /// clone's direct-copy path. The caller decides how to report the name; Git
    /// converts the null oid into `'<destination-ref>' has a null OID`.
    pub fn find_corrupt_loose_ref(&self, prefix: &str) -> Result<Option<String>> {
        let refs_root = self.common_dir.join("refs");
        if !refs_root.is_dir() {
            return Ok(None);
        }
        find_corrupt_loose_dir(&refs_root, "refs", prefix)
    }

    fn collect_loose_refs(
        &self,
        base_dir: &Path,
        prefix: &str,
        _per_wt: bool,
        out: &mut BTreeMap<String, (RefValue, Option<ObjectId>)>,
    ) -> Result<()> {
        let refs_root = base_dir.join("refs");
        if !refs_root.is_dir() {
            return Ok(());
        }

        // Narrow the starting directory based on prefix when possible.
        let (walk_dir, walk_ref_prefix) = if prefix.is_empty() || prefix == "refs" || prefix == "refs/" {
            (refs_root, "refs".to_string())
        } else if let Some(rest) = prefix.strip_prefix("refs/") {
            // Walk from the longest directory component of `prefix`.
            let trimmed = rest.trim_end_matches('/');
            let exact = base_dir.join("refs").join(trimmed);
            if exact.is_dir() {
                (exact, format!("refs/{}", trimmed))
            } else if exact.is_file() {
                // Prefix points directly at a single loose ref file.
                let full_name = format!("refs/{}", trimmed);
                if full_name.starts_with(prefix) {
                    if let Ok(bytes) = fs::read(&exact) {
                        if let Ok(val) = parse_loose_ref_bytes(&bytes, &full_name) {
                            out.insert(full_name, (val, None));
                        }
                    }
                }
                return Ok(());
            } else if let Some(slash) = trimmed.rfind('/') {
                let parent_rel = &trimmed[..slash];
                let parent_dir = base_dir.join("refs").join(parent_rel);
                if parent_dir.is_dir() {
                    (parent_dir, format!("refs/{}", parent_rel))
                } else {
                    return Ok(());
                }
            } else {
                (refs_root, "refs".to_string())
            }
        } else if "refs/".starts_with(prefix) {
            (refs_root, "refs".to_string())
        } else {
            // Prefix doesn't match `refs/...` at all (e.g. "HEAD"): check single loose file.
            if let Some(val) = self.read_loose(prefix)? {
                out.insert(prefix.to_string(), (val, None));
            }
            return Ok(());
        };

        collect_loose_dir(&walk_dir, &walk_ref_prefix, prefix, out)
    }

    /// Atomically updates `name` to `new`, optionally requiring `expected` as the old value.
    ///
    /// - If `expected` is `Some(oid)` where `oid.is_null()`, requires the ref to NOT currently exist.
    /// - If `expected` is `Some(oid)` (non-null), requires the ref to currently resolve to `oid`.
    /// - If `name` is currently a symbolic ref (e.g. `HEAD` -> `refs/heads/main`), updates the
    ///   resolved target ref (matching `git update-ref` default behavior), unless `name` is
    ///   updated with `update_no_deref`.
    /// - When `log_message` is `Some(msg)`, appends a reflog entry *before* committing the ref
    ///   lock file; if `name` was dereferenced through a symbolic ref chain (e.g. `HEAD` ->
    ///   `refs/heads/main`), appends the reflog entry to both the target ref and each symbolic
    ///   ref along the chain (matching upstream `git update-ref`).
    pub fn update(
        &self,
        name: &RefName,
        new: &ObjectId,
        expected: Option<&ObjectId>,
        log_message: Option<&str>,
    ) -> Result<()> {
        let mut sym_chain: Vec<String> = Vec::new();
        let mut current = name.as_str().to_string();
        let mut resolved_target = None;
        for _ in 0..=MAX_SYMREF_DEPTH {
            match self.read(&current)? {
                Some(RefValue::Symbolic(next)) => {
                    sym_chain.push(current);
                    current = next;
                }
                _ => {
                    resolved_target = Some(RefName::from_raw(current));
                    break;
                }
            }
        }
        let target_name = match resolved_target {
            Some(t) => t,
            None => {
                return Err(Error::Config(format!(
                    "symbolic ref loop or max depth exceeded resolving '{}'",
                    name
                )));
            }
        };

        self.update_target_with_symrefs(&target_name, &sym_chain, new, expected, log_message)
    }

    /// Atomically updates `name` directly without dereferencing symbolic refs (`update-ref --no-deref`).
    pub fn update_no_deref(
        &self,
        name: &RefName,
        new: &ObjectId,
        expected: Option<&ObjectId>,
        log_message: Option<&str>,
    ) -> Result<()> {
        self.update_target_with_symrefs(name, &[], new, expected, log_message)
    }

    fn update_target_with_symrefs(
        &self,
        target: &RefName,
        sym_chain: &[String],
        new: &ObjectId,
        expected: Option<&ObjectId>,
        log_message: Option<&str>,
    ) -> Result<()> {
        if new.is_null() {
            return Err(Error::Config(format!(
                "cannot update ref '{}' to all-zero object id",
                target
            )));
        }

        // Check for directory/file conflicts with existing loose or packed refs.
        self.check_df_conflict(target.as_str())?;

        let mut lock = self.lock(target)?;

        // Re-check current value under the lock for compare-and-swap safety.
        let current_oid = self.resolve(target.as_str())?;
        verify_expected(target.as_str(), current_oid, expected)?;

        let old_oid = current_oid.unwrap_or_else(ObjectId::null);

        // Append reflog BEFORE replacing the ref file (upstream ordering invariant).
        // When updating through a symbolic ref (e.g. HEAD -> refs/heads/main), log to
        // both the target branch and each symbolic ref in the chain.
        if let Some(msg) = log_message {
            let who = default_reflog_signature();
            self.append_reflog(target.as_str(), &old_oid, new, &who, msg)?;
            for sym_name in sym_chain {
                self.append_reflog(sym_name, &old_oid, new, &who, msg)?;
            }
        }

        let payload = format!("{}\n", new.to_hex());
        lock.write_all(payload.as_bytes())?;
        lock.commit()
    }

    /// Atomically deletes `name`, optionally requiring `expected` as the old value.
    ///
    /// Removes both the loose ref file (if present) and any entry in `packed-refs` (atomically
    /// via `packed-refs.lock`), pruning empty parent directories under `refs/`.
    pub fn delete(&self, name: &RefName, expected: Option<&ObjectId>) -> Result<()> {
        let loose_path = self.loose_ref_path(name.as_str());
        let lock = self.lock(name)?;
        let current_oid = self.resolve(name.as_str())?;
        if let Err(e) = verify_expected(name.as_str(), current_oid, expected) {
            lock.rollback();
            self.prune_empty_ref_parents(&loose_path);
            return Err(e);
        }

        let had_loose = loose_path.is_file();
        let had_packed = !RefName::is_per_worktree(name.as_str())
            && name.as_str().starts_with("refs/")
            && self.lookup_packed(name.as_str())?.is_some();

        if !had_loose && !had_packed {
            lock.rollback();
            self.prune_empty_ref_parents(&loose_path);
            return Err(Error::RefNotFound(name.to_string()));
        }

        // Remove from packed-refs first (if present) so loose removal cannot expose a stale packed value.
        if had_packed {
            if let Err(e) = self.remove_from_packed_refs(name.as_str()) {
                lock.rollback();
                self.prune_empty_ref_parents(&loose_path);
                return Err(e);
            }
        }

        if had_loose {
            match fs::remove_file(&loose_path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    lock.rollback();
                    self.prune_empty_ref_parents(&loose_path);
                    return Err(Error::Io(e));
                }
            }
        }

        // Remove reflog for deleted ref (matching git's delete_ref behavior).
        let _ = self.delete_reflog(name.as_str());

        // Release the lock BEFORE pruning empty parent directories so any parent directories
        // created by `self.lock(name)` (including for packed-only refs) are cleaned up cleanly.
        lock.rollback();
        self.prune_empty_ref_parents(&loose_path);
        Ok(())
    }

    /// Makes `name` a symbolic reference to `target` (e.g. `HEAD` -> `refs/heads/main`).
    pub fn set_symbolic(
        &self,
        name: &RefName,
        target: &str,
        log_message: Option<&str>,
    ) -> Result<()> {
        if !RefName::is_valid(target) {
            return Err(Error::BadRefName(target.to_string()));
        }
        self.check_df_conflict(name.as_str())?;

        let mut lock = self.lock(name)?;
        let old_oid = self.resolve(name.as_str())?.unwrap_or_else(ObjectId::null);
        let new_oid = self.resolve(target)?.unwrap_or_else(ObjectId::null);

        if let Some(msg) = log_message {
            if !new_oid.is_null() {
                let who = default_reflog_signature();
                self.append_reflog(name.as_str(), &old_oid, &new_oid, &who, msg)?;
            }
        }

        let payload = format!("ref: {}\n", target);
        lock.write_all(payload.as_bytes())?;
        lock.commit()
    }

    /// Appends a reflog entry for `name`.
    ///
    /// Format matches upstream Git exactly:
    /// `<old-40hex> <new-40hex> <name> <<email>> <seconds> <tz>\t<message>\n`
    /// (with newlines stripped/replaced in message so each reflog entry is one line).
    pub fn append_reflog(
        &self,
        name: &str,
        old: &ObjectId,
        new: &ObjectId,
        who: &Signature,
        message: &str,
    ) -> Result<()> {
        let path = self.reflog_path(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let clean_msg = message
            .replace('\r', " ")
            .replace('\n', " ");
        let clean_msg = clean_msg.trim_end();
        let line = if clean_msg.is_empty() {
            format!("{} {} {}\n", old.to_hex(), new.to_hex(), who.format())
        } else {
            format!(
                "{} {} {}\t{}\n",
                old.to_hex(),
                new.to_hex(),
                who.format(),
                clean_msg
            )
        };
        let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
        file.write_all(line.as_bytes())?;
        file.flush()?;
        Ok(())
    }

    /// Reads the reflog of `name`, oldest first (file order).
    ///
    /// Returns an empty `Vec` if no reflog file exists for `name`.
    pub fn reflog(&self, name: &str) -> Result<Vec<ReflogEntry>> {
        let path = self.reflog_path(name);
        let data = match fs::read(&path) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(Error::Io(e)),
        };

        let mut entries = Vec::new();
        for raw_line in data.split(|&b| b == b'\n') {
            if raw_line.is_empty() {
                continue;
            }
            let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
            entries.push(parse_reflog_line(line)?);
        }
        Ok(entries)
    }

    /// True when a reflog exists for `name`.
    pub fn reflog_exists(&self, name: &str) -> bool {
        self.reflog_path(name).is_file()
    }

    /// Removes the reflog of `name`.
    pub fn delete_reflog(&self, name: &str) -> Result<()> {
        let path = self.reflog_path(name);
        match fs::remove_file(&path) {
            Ok(()) => {
                // Prune empty parent directories up to `<base>/logs`.
                let logs_root = if RefName::is_per_worktree(name) {
                    self.git_dir.join("logs")
                } else {
                    self.common_dir.join("logs")
                };
                prune_empty_parents_until(&path, &logs_root);
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(Error::Io(e)),
        }
    }

    /// Rewrites `packed-refs` from loose refs according to `opts`.
    ///
    /// - Acquires `packed-refs.lock` atomically.
    /// - Without `opts.all`, packs only `refs/tags/*` plus any already-packed refs that now
    ///   have loose updates (matching `git pack-refs`).
    /// - With `opts.all`, packs all non-symbolic shared refs under `refs/` (skipping
    ///   per-worktree refs like `refs/bisect/*`, `refs/worktree/*`, `refs/rewritten/*`).
    /// - Preserves peeled `^<oid>` lines when an already-packed ref's OID hasn't changed.
    /// - When `opts.prune` is true (and `!opts.keep_unreachable`), removes the packed loose
    ///   ref files and prunes empty parent directories.
    pub fn pack_refs(&self, opts: &PackRefsOptions) -> Result<()> {
        self.pack_refs_with_peeler(opts, |_| None)
    }

    /// Like [`RefStore::pack_refs`], allowing callers that own an ODB to supply peeled commit
    /// OIDs for annotated tags (so `^<oid>` lines are written to `packed-refs`).
    pub fn pack_refs_with_peeler<F>(&self, opts: &PackRefsOptions, mut peeler: F) -> Result<()>
    where
        F: FnMut(&ObjectId) -> Option<ObjectId>,
    {
        let packed_path = self.packed_refs_path();
        let mut lock = LockFile::acquire(&packed_path)?;

        // Read existing packed-refs.
        let mut packed: BTreeMap<String, (ObjectId, Option<ObjectId>)> = BTreeMap::new();
        if let Ok(data) = fs::read(&packed_path) {
            for (name, oid, peeled) in parse_packed_refs(&data) {
                packed.insert(name, (oid, peeled));
            }
        }

        // Collect all shared loose refs under `<common_dir>/refs`.
        let mut loose: BTreeMap<String, (RefValue, Option<ObjectId>)> = BTreeMap::new();
        self.collect_loose_refs(&self.common_dir, "refs/", false, &mut loose)?;

        let mut to_prune: Vec<String> = Vec::new();

        for (name, (val, _)) in &loose {
            if RefName::is_per_worktree(name) {
                continue;
            }
            let RefValue::Direct(oid) = val else {
                // Symbolic refs are never packed into packed-refs.
                continue;
            };
            let should_pack =
                opts.all || name.starts_with("refs/tags/") || packed.contains_key(name);
            if should_pack {
                let existing_peeled = packed
                    .get(name)
                    .and_then(|(old_oid, old_p)| if old_oid == oid { *old_p } else { None });
                let peeled = existing_peeled.or_else(|| peeler(oid));
                packed.insert(name.clone(), (*oid, peeled));
                to_prune.push(name.clone());
            }
        }

        // Write sorted packed-refs with standard header.
        let mut buf = String::from("# pack-refs with: peeled fully-peeled sorted \n");
        for (name, (oid, peeled)) in &packed {
            buf.push_str(&oid.to_hex());
            buf.push(' ');
            buf.push_str(name);
            buf.push('\n');
            if let Some(p) = peeled {
                buf.push('^');
                buf.push_str(&p.to_hex());
                buf.push('\n');
            }
        }

        lock.write_all(buf.as_bytes())?;
        lock.commit()?;

        // Prune loose files after packed-refs is safely committed.
        if opts.prune && !opts.keep_unreachable {
            for name in to_prune {
                // Lock each loose ref briefly while removing to avoid racing a concurrent update.
                let ref_name = RefName::from_raw(&name);
                if let Ok(ref_lock) = self.lock(&ref_name) {
                    let loose_path = self.loose_ref_path(&name);
                    let mut removed = false;
                    if let Ok(Some(RefValue::Direct(cur_oid))) = self.read_loose(&name) {
                        if packed.get(&name).map(|(o, _)| *o) == Some(cur_oid) {
                            let _ = fs::remove_file(&loose_path);
                            removed = true;
                        }
                    }
                    ref_lock.rollback();
                    if removed {
                        self.prune_empty_ref_parents(&loose_path);
                    }
                }
            }
        }

        Ok(())
    }

    /// Acquires the lock file protecting `name`.
    pub fn lock(&self, name: &RefName) -> Result<LockFile> {
        let path = self.loose_ref_path(name.as_str());
        LockFile::acquire(&path)
    }

    fn remove_from_packed_refs(&self, target: &str) -> Result<()> {
        let packed_path = self.packed_refs_path();
        let mut lock = LockFile::acquire(&packed_path)?;
        let data = match fs::read(&packed_path) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                lock.rollback();
                return Ok(());
            }
            Err(e) => {
                lock.rollback();
                return Err(Error::Io(e));
            }
        };

        let mut buf = String::from("# pack-refs with: peeled fully-peeled sorted \n");
        let mut entries: Vec<(String, ObjectId, Option<ObjectId>)> = parse_packed_refs(&data)
            .into_iter()
            .filter(|(n, _, _)| n != target)
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));

        for (name, oid, peeled) in entries {
            buf.push_str(&oid.to_hex());
            buf.push(' ');
            buf.push_str(&name);
            buf.push('\n');
            if let Some(p) = peeled {
                buf.push('^');
                buf.push_str(&p.to_hex());
                buf.push('\n');
            }
        }

        lock.write_all(buf.as_bytes())?;
        lock.commit()
    }

    /// Checks whether creating/updating `name` conflicts with an existing parent file or child
    /// directory/ref (D/F conflict, e.g. `refs/heads/a` vs `refs/heads/a/b`).
    fn check_df_conflict(&self, name: &str) -> Result<()> {
        if !name.contains('/') {
            return Ok(());
        }
        // 1. Check if any strict ancestor of `name` is an existing loose file or packed ref.
        let mut idx = 0;
        while let Some(slash) = name[idx..].find('/') {
            let ancestor = &name[..idx + slash];
            if ancestor != "refs" {
                let anc_path = self.loose_ref_path(ancestor);
                if anc_path.is_file() {
                    return Err(Error::LockContention(format!(
                        "'{}' exists; cannot create '{}'",
                        ancestor, name
                    )));
                }
                if !RefName::is_per_worktree(ancestor)
                    && ancestor.starts_with("refs/")
                    && self.lookup_packed(ancestor)?.is_some()
                {
                    return Err(Error::LockContention(format!(
                        "'{}' exists; cannot create '{}'",
                        ancestor, name
                    )));
                }
            }
            idx += slash + 1;
        }

        // 2. Check if `name` itself is an existing non-empty loose directory or has packed children.
        let target_path = self.loose_ref_path(name);
        if target_path.is_dir() && dir_has_any_file(&target_path) {
            return Err(Error::LockContention(format!(
                "cannot lock ref '{}': '{}' exists as a directory",
                name, name
            )));
        }
        if !RefName::is_per_worktree(name) && name.starts_with("refs/") {
            let child_prefix = format!("{}/", name);
            if self.packed_has_prefix(&child_prefix)? {
                return Err(Error::LockContention(format!(
                    "cannot lock ref '{}': child ref under '{}' exists",
                    name, child_prefix
                )));
            }
        }
        Ok(())
    }

    fn packed_has_prefix(&self, prefix: &str) -> Result<bool> {
        let path = self.packed_refs_path();
        let data = match fs::read(&path) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(Error::Io(e)),
        };
        Ok(packed_refs_has_prefix(&data, prefix))
    }

    fn prune_empty_ref_parents(&self, loose_path: &Path) {
        let stop = if loose_path.starts_with(&self.git_dir.join("refs")) {
            self.git_dir.join("refs")
        } else {
            self.common_dir.join("refs")
        };
        prune_empty_parents_until(loose_path, &stop);
    }
}

// =============================================================================
// Internal parsing & helper functions
// =============================================================================

fn is_is_a_directory(e: &std::io::Error) -> bool {
    e.raw_os_error() == Some(21) // EISDIR on POSIX/macOS/Linux
}

fn verify_expected(
    name: &str,
    current: Option<ObjectId>,
    expected: Option<&ObjectId>,
) -> Result<()> {
    let Some(exp) = expected else {
        return Ok(());
    };
    if exp.is_null() {
        if let Some(cur) = current {
            return Err(Error::LockContention(format!(
                "cannot lock ref '{}': reference already exists (at {})",
                name,
                cur.to_hex()
            )));
        }
        return Ok(());
    }
    match current {
        Some(cur) if cur == *exp => Ok(()),
        Some(cur) => Err(Error::LockContention(format!(
            "cannot lock ref '{}': is at {} but expected {}",
            name,
            cur.to_hex(),
            exp.to_hex()
        ))),
        None => Err(Error::LockContention(format!(
            "cannot lock ref '{}': unable to resolve reference (expected {})",
            name,
            exp.to_hex()
        ))),
    }
}

fn parse_loose_ref_bytes(bytes: &[u8], name: &str) -> Result<RefValue> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| Error::Config(format!("non-UTF-8 loose ref '{}'", name)))?;
    let trimmed = text.trim_end_matches(&['\n', '\r'][..]);
    if let Some(rest) = trimmed.strip_prefix("ref:") {
        let target = rest.trim();
        if target.is_empty() {
            return Err(Error::Config(format!("empty symref target in '{}'", name)));
        }
        return Ok(RefValue::Symbolic(target.to_string()));
    }
    let hex = trimmed.trim();
    let oid = ObjectId::from_hex(hex)
        .map_err(|_| Error::Config(format!("corrupt loose ref '{}': '{}'", name, hex)))?;
    Ok(RefValue::Direct(oid))
}

fn parse_reflog_line(line: &[u8]) -> Result<ReflogEntry> {
    // Format: `<old-40> <new-40> <Signature>[\t<message>]`
    if line.len() < 82 || line[40] != b' ' || line[81] != b' ' {
        return Err(Error::Config(format!(
            "malformed reflog line: {}",
            String::from_utf8_lossy(line)
        )));
    }
    let old_hex = std::str::from_utf8(&line[0..40])
        .map_err(|_| Error::Config("non-UTF-8 old oid in reflog".into()))?;
    let new_hex = std::str::from_utf8(&line[41..81])
        .map_err(|_| Error::Config("non-UTF-8 new oid in reflog".into()))?;
    let old = ObjectId::from_hex(old_hex)
        .map_err(|_| Error::Config(format!("bad old oid in reflog: {}", old_hex)))?;
    let new = ObjectId::from_hex(new_hex)
        .map_err(|_| Error::Config(format!("bad new oid in reflog: {}", new_hex)))?;

    let rest = &line[82..];
    let (sig_bytes, msg_bytes) = match rest.iter().position(|&b| b == b'\t') {
        Some(tab) => (&rest[..tab], &rest[tab + 1..]),
        None => (rest, &[][..]),
    };

    let who = Signature::parse_bytes(sig_bytes)
        .map_err(|e| Error::Config(format!("bad signature in reflog: {}", e)))?;
    let message = String::from_utf8_lossy(msg_bytes).into_owned();
    Ok(ReflogEntry::new(old, new, who, message))
}

fn default_reflog_signature() -> Signature {
    let name = std::env::var("GIT_COMMITTER_NAME")
        .or_else(|_| std::env::var("USER"))
        .unwrap_or_else(|_| "unknown".to_string());
    let email = std::env::var("GIT_COMMITTER_EMAIL")
        .or_else(|_| std::env::var("EMAIL"))
        .unwrap_or_else(|_| "unknown@localhost".to_string());
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    Signature::new(name, email, Timestamp::new(secs, 0))
}

/// Strict recursive companion to [`collect_loose_dir`]: returns the first
/// unparseable loose ref instead of silently dropping it.
fn find_corrupt_loose_dir(
    dir: &Path,
    cur_ref_prefix: &str,
    filter_prefix: &str,
) -> Result<Option<String>> {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::Io(e)),
    };
    for ent in entries {
        let ent = ent?;
        let fname = ent.file_name();
        let Some(fname_str) = fname.to_str() else {
            continue;
        };
        if fname_str.ends_with(".lock") {
            continue;
        }
        let child_ref = format!("{}/{}", cur_ref_prefix, fname_str);
        let ft = ent.file_type()?;
        if ft.is_dir() {
            let child_dir_prefix = format!("{}/", child_ref);
            if filter_prefix.is_empty()
                || child_dir_prefix.starts_with(filter_prefix)
                || filter_prefix.starts_with(&child_dir_prefix)
            {
                if let Some(corrupt) =
                    find_corrupt_loose_dir(&ent.path(), &child_ref, filter_prefix)?
                {
                    return Ok(Some(corrupt));
                }
            }
        } else if ft.is_file() || ft.is_symlink() {
            if child_ref.starts_with(filter_prefix) {
                let bytes = fs::read(ent.path())?;
                if parse_loose_ref_bytes(&bytes, &child_ref).is_err() {
                    return Ok(Some(child_ref));
                }
            }
        }
    }
    Ok(None)
}

fn collect_loose_dir(
    dir: &Path,
    cur_ref_prefix: &str,
    filter_prefix: &str,
    out: &mut BTreeMap<String, (RefValue, Option<ObjectId>)>,
) -> Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(Error::Io(e)),
    };
    for ent in entries {
        let ent = ent?;
        let fname = ent.file_name();
        let Some(fname_str) = fname.to_str() else {
            continue;
        };
        // Skip `.lock` files.
        if fname_str.ends_with(".lock") {
            continue;
        }
        let child_ref = format!("{}/{}", cur_ref_prefix, fname_str);
        let ft = ent.file_type()?;
        if ft.is_dir() {
            // Only recurse if `child_ref` could contain matches for `filter_prefix`.
            let child_dir_prefix = format!("{}/", child_ref);
            if filter_prefix.is_empty()
                || child_dir_prefix.starts_with(filter_prefix)
                || filter_prefix.starts_with(&child_dir_prefix)
            {
                collect_loose_dir(&ent.path(), &child_ref, filter_prefix, out)?;
            }
        } else if ft.is_file() || ft.is_symlink() {
            if child_ref.starts_with(filter_prefix) {
                if let Ok(bytes) = fs::read(ent.path()) {
                    if let Ok(val) = parse_loose_ref_bytes(&bytes, &child_ref) {
                        // Loose ref always overrides packed-refs (and clears stale peeled info).
                        out.insert(child_ref, (val, None));
                    }
                }
            }
        }
    }
    Ok(())
}

fn dir_has_any_file(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for ent in rd.flatten() {
        let name = ent.file_name();
        if name.to_str().map_or(false, |s| s.ends_with(".lock")) {
            continue;
        }
        if let Ok(ft) = ent.file_type() {
            if ft.is_file() || ft.is_symlink() {
                return true;
            }
            if ft.is_dir() && dir_has_any_file(&ent.path()) {
                return true;
            }
        }
    }
    false
}

fn prune_empty_parents_until(file_path: &Path, stop_at: &Path) {
    let mut cur = file_path.parent();
    while let Some(dir) = cur {
        if dir == stop_at || !dir.starts_with(stop_at) {
            break;
        }
        if fs::remove_dir(dir).is_err() {
            break;
        }
        cur = dir.parent();
    }
}

// =============================================================================
// packed-refs parsing and binary search
// =============================================================================

/// Parses all entries in a `packed-refs` buffer.
fn parse_packed_refs(data: &[u8]) -> Vec<(String, ObjectId, Option<ObjectId>)> {
    let mut out: Vec<(String, ObjectId, Option<ObjectId>)> = Vec::new();
    for raw_line in data.split(|&b| b == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.is_empty() || line[0] == b'#' {
            continue;
        }
        if line[0] == b'^' {
            if line.len() >= 41 {
                if let Ok(hex) = std::str::from_utf8(&line[1..41]) {
                    if let Ok(peeled) = ObjectId::from_hex(hex) {
                        if let Some(last) = out.last_mut() {
                            last.2 = Some(peeled);
                        }
                    }
                }
            }
            continue;
        }
        if line.len() >= 42 && line[40] == b' ' {
            if let (Ok(hex), Ok(name)) = (
                std::str::from_utf8(&line[0..40]),
                std::str::from_utf8(&line[41..]),
            ) {
                if let Ok(oid) = ObjectId::from_hex(hex) {
                    out.push((name.to_string(), oid, None));
                }
            }
        }
    }
    out
}

/// Checks if a `packed-refs` file header declares the `sorted` trait.
fn packed_refs_is_sorted(data: &[u8]) -> (bool, usize) {
    if !data.starts_with(b"# pack-refs with:") {
        return (false, 0);
    }
    let line_end = data.iter().position(|&b| b == b'\n').unwrap_or(data.len());
    let header = &data[..line_end];
    let sorted = header
        .split(|&b| b == b' ' || b == b'\t' || b == b'\r')
        .any(|tok| tok == b"sorted");
    let body_start = if line_end < data.len() {
        line_end + 1
    } else {
        data.len()
    };
    (sorted, body_start)
}

/// Finds the start of the first ref record (non-comment, non-`^` line) at or after `pos`.
fn next_record_start(data: &[u8], mut pos: usize) -> Option<usize> {
    if pos > 0 && pos < data.len() && data[pos - 1] != b'\n' {
        match data[pos..].iter().position(|&b| b == b'\n') {
            Some(rel) => pos += rel + 1,
            None => return None,
        }
    }
    while pos < data.len() {
        let b = data[pos];
        if b != b'^' && b != b'#' && b != b'\n' && b != b'\r' {
            return Some(pos);
        }
        match data[pos..].iter().position(|&b| b == b'\n') {
            Some(rel) => pos += rel + 1,
            None => return None,
        }
    }
    None
}

/// Parses a single record at `pos` (returning `(refname, oid, peeled, next_pos)`).
fn parse_record_at(data: &[u8], pos: usize) -> Option<(&str, ObjectId, Option<ObjectId>, usize)> {
    let line_end = data[pos..]
        .iter()
        .position(|&b| b == b'\n')
        .map(|rel| pos + rel)
        .unwrap_or(data.len());
    let line = data[pos..line_end]
        .strip_suffix(b"\r")
        .unwrap_or(&data[pos..line_end]);
    if line.len() < 42 || line[40] != b' ' {
        return None;
    }
    let hex = std::str::from_utf8(&line[0..40]).ok()?;
    let oid = ObjectId::from_hex(hex).ok()?;
    let name = std::str::from_utf8(&line[41..]).ok()?;
    let mut next = if line_end < data.len() {
        line_end + 1
    } else {
        data.len()
    };
    let mut peeled = None;
    if next < data.len() && data[next] == b'^' {
        let p_end = data[next..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|rel| next + rel)
            .unwrap_or(data.len());
        let p_line = data[next..p_end]
            .strip_suffix(b"\r")
            .unwrap_or(&data[next..p_end]);
        if p_line.len() >= 41 {
            if let Ok(p_hex) = std::str::from_utf8(&p_line[1..41]) {
                peeled = ObjectId::from_hex(p_hex).ok();
            }
        }
        next = if p_end < data.len() { p_end + 1 } else { data.len() };
    }
    Some((name, oid, peeled, next))
}

/// Binary-searches `packed-refs` when sorted, or scans linearly if unsorted.
fn find_in_packed_refs(data: &[u8], target: &str) -> Option<(ObjectId, Option<ObjectId>)> {
    let (is_sorted, body_start) = packed_refs_is_sorted(data);
    if !is_sorted {
        for (name, oid, peeled) in parse_packed_refs(data) {
            if name == target {
                return Some((oid, peeled));
            }
        }
        return None;
    }

    let mut lo = body_start;
    let mut hi = data.len();

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let Some(rec_pos) = next_record_start(data, mid) else {
            hi = mid;
            continue;
        };
        if rec_pos >= hi {
            // Linear scan the small remaining range [lo..hi].
            break;
        }
        let Some((name, oid, peeled, next_pos)) = parse_record_at(data, rec_pos) else {
            break;
        };
        match name.cmp(target) {
            std::cmp::Ordering::Equal => return Some((oid, peeled)),
            std::cmp::Ordering::Less => lo = next_pos,
            std::cmp::Ordering::Greater => hi = rec_pos,
        }
    }

    // Finish scanning any remaining records in `[lo..hi]` (at most 1-2 lines).
    let mut cur = next_record_start(data, lo);
    while let Some(pos) = cur {
        if pos >= hi {
            break;
        }
        let Some((name, oid, peeled, next_pos)) = parse_record_at(data, pos) else {
            break;
        };
        if name == target {
            return Some((oid, peeled));
        }
        if name > target {
            break;
        }
        cur = next_record_start(data, next_pos);
    }
    None
}

fn packed_refs_has_prefix(data: &[u8], prefix: &str) -> bool {
    let (is_sorted, body_start) = packed_refs_is_sorted(data);
    if !is_sorted {
        return parse_packed_refs(data)
            .into_iter()
            .any(|(n, _, _)| n.starts_with(prefix));
    }

    let mut lo = body_start;
    let mut hi = data.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let Some(rec_pos) = next_record_start(data, mid) else {
            hi = mid;
            continue;
        };
        if rec_pos >= hi {
            break;
        }
        let Some((name, _, _, next_pos)) = parse_record_at(data, rec_pos) else {
            break;
        };
        if name.starts_with(prefix) {
            return true;
        }
        if name < prefix {
            lo = next_pos;
        } else {
            hi = rec_pos;
        }
    }

    let mut cur = next_record_start(data, lo);
    while let Some(pos) = cur {
        if pos >= hi {
            break;
        }
        let Some((name, _, _, next_pos)) = parse_record_at(data, pos) else {
            break;
        };
        if name.starts_with(prefix) {
            return true;
        }
        if name > prefix {
            break;
        }
        cur = next_record_start(data, next_pos);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_repo(tag: &str) -> (PathBuf, RepoPaths, RefStore) {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit-refs-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        let gd = dir.join(".git");
        fs::create_dir_all(gd.join("objects")).expect("objects");
        fs::create_dir_all(gd.join("refs/heads")).expect("heads");
        fs::create_dir_all(gd.join("refs/tags")).expect("tags");
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").expect("HEAD");
        let paths = RepoPaths::from_parts(gd, dir.join(".git"), Some(dir.clone()), false);
        let store = RefStore::open(&paths).expect("open");
        (dir, paths, store)
    }

    fn oid(byte: u8) -> ObjectId {
        ObjectId::from_bytes([byte; 20])
    }

    #[test]
    fn head_accessors() {
        let id = oid(3);
        assert_eq!(Head::Detached { id }.id(), Some(id));
        assert_eq!(Head::Detached { id }.refname(), None);
        let attached = Head::Attached {
            refname: "refs/heads/main".into(),
            id,
        };
        assert_eq!(attached.id(), Some(id));
        assert_eq!(attached.refname(), Some("refs/heads/main"));
        assert_eq!(
            Head::Unborn {
                refname: "refs/heads/main".into()
            }
            .id(),
            None
        );
    }

    #[test]
    fn loose_packed_symref_resolution_and_cas_updates() {
        let (dir, _paths, store) = temp_repo("basic");

        // Initially HEAD is unborn pointing at refs/heads/main.
        assert_eq!(
            store.read_head().expect("head"),
            Head::Unborn {
                refname: "refs/heads/main".into()
            }
        );
        assert_eq!(
            store.resolve_symbolic("HEAD").expect("sym"),
            Some(RefName::from_raw("refs/heads/main"))
        );

        // Create refs/heads/main with CAS expecting non-existence (null oid).
        let main = RefName::new("refs/heads/main").expect("name");
        let id1 = oid(0x11);
        let id2 = oid(0x22);
        store
            .update(&main, &id1, Some(&ObjectId::null()), Some("commit (initial): init"))
            .expect("create main");

        assert_eq!(store.resolve("HEAD").expect("resolve"), Some(id1));
        assert_eq!(
            store.read_head().expect("head"),
            Head::Attached {
                refname: "refs/heads/main".into(),
                id: id1
            }
        );

        // CAS mismatch must fail and leave ref untouched.
        assert!(store.update(&main, &id2, Some(&id2), None).is_err());
        assert_eq!(store.resolve("refs/heads/main").expect("still id1"), Some(id1));

        // CAS matching id1 succeeds.
        store
            .update(&main, &id2, Some(&id1), Some("commit: second"))
            .expect("update main");
        assert_eq!(store.resolve("refs/heads/main").expect("now id2"), Some(id2));

        // Reflog has 2 entries in oldest-first order.
        let log = store.reflog("refs/heads/main").expect("reflog");
        assert_eq!(log.len(), 2);
        assert_eq!(*log[0].old(), ObjectId::null());
        assert_eq!(*log[0].new_id(), id1);
        assert_eq!(log[0].message(), "commit (initial): init");
        assert_eq!(*log[1].old(), id1);
        assert_eq!(*log[1].new_id(), id2);
        assert_eq!(log[1].message(), "commit: second");

        // Detach HEAD via update_no_deref.
        let head = RefName::new("HEAD").expect("HEAD");
        store
            .update_no_deref(&head, &id1, Some(&id2), Some("checkout: detach"))
            .expect("detach");
        assert_eq!(store.read_head().expect("detached"), Head::Detached { id: id1 });

        // Re-attach via set_symbolic.
        store
            .set_symbolic(&head, "refs/heads/main", Some("checkout: back to main"))
            .expect("reattach");
        assert_eq!(
            store.read_head().expect("reattached"),
            Head::Attached {
                refname: "refs/heads/main".into(),
                id: id2
            }
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_refs_peeled_lines_loose_override_and_delete() {
        let (dir, _paths, store) = temp_repo("packed");
        let id1 = oid(0xaa);
        let id2 = oid(0xbb);
        let peeled_id = oid(0xcc);

        let tag_ref = RefName::new("refs/tags/v1.0").expect("tag");
        let br_ref = RefName::new("refs/heads/topic").expect("br");
        store.update(&tag_ref, &id1, None, None).expect("tag");
        store.update(&br_ref, &id2, None, None).expect("br");

        // Pack all refs with prune and a peeler for tags.
        store
            .pack_refs_with_peeler(
                &PackRefsOptions {
                    all: true,
                    prune: true,
                    keep_unreachable: false,
                },
                |o| if *o == id1 { Some(peeled_id) } else { None },
            )
            .expect("pack_refs");

        // Loose files were pruned; reads still succeed via packed-refs binary search.
        assert!(!store.common_dir().join("refs/tags/v1.0").exists());
        assert!(!store.common_dir().join("refs/heads/topic").exists());
        assert_eq!(store.resolve("refs/tags/v1.0").expect("tag"), Some(id1));
        assert_eq!(store.read_peeled("refs/tags/v1.0").expect("peel"), Some(peeled_id));
        assert_eq!(store.resolve("refs/heads/topic").expect("br"), Some(id2));

        let listed = store.list("refs/").expect("list");
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].name().as_str(), "refs/heads/topic");
        assert_eq!(listed[1].name().as_str(), "refs/tags/v1.0");
        assert_eq!(listed[1].peeled(), Some(&peeled_id));

        // Loose update overrides packed value.
        let id3 = oid(0xdd);
        store.update(&br_ref, &id3, Some(&id2), None).expect("override");
        assert_eq!(store.resolve("refs/heads/topic").expect("new"), Some(id3));

        // Deleting removes both loose and packed copies.
        store.delete(&br_ref, Some(&id3)).expect("delete");
        assert_eq!(store.resolve("refs/heads/topic").expect("gone"), None);
        assert_eq!(store.list("refs/heads/").expect("empty").len(), 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_directory_file_conflicts() {
        let (dir, _paths, store) = temp_repo("df");
        let a = RefName::new("refs/heads/foo").expect("a");
        let ab = RefName::new("refs/heads/foo/bar").expect("ab");

        store.update(&a, &oid(1), None, None).expect("create foo");
        assert!(store.update(&ab, &oid(2), None, None).is_err());

        store.delete(&a, None).expect("delete foo");
        store.update(&ab, &oid(2), None, None).expect("create foo/bar");
        assert!(store.update(&a, &oid(1), None, None).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn packed_refs_binary_search_scales_and_handles_unsorted() {
        // Build a sorted packed-refs with 500 entries and verify every lookup.
        let mut sorted_buf = String::from("# pack-refs with: peeled fully-peeled sorted \n");
        for i in 0..500u32 {
            let mut b = [0u8; 20];
            b[0] = (i >> 8) as u8;
            b[1] = (i & 0xff) as u8;
            let o = ObjectId::from_bytes(b);
            sorted_buf.push_str(&format!("{} refs/tags/t{:04}\n", o.to_hex(), i));
            if i % 3 == 0 {
                let mut pb = b;
                pb[19] = 0xff;
                sorted_buf.push_str(&format!("^{}\n", ObjectId::from_bytes(pb).to_hex()));
            }
        }
        let bytes = sorted_buf.as_bytes();
        for i in 0..500u32 {
            let name = format!("refs/tags/t{:04}", i);
            let mut b = [0u8; 20];
            b[0] = (i >> 8) as u8;
            b[1] = (i & 0xff) as u8;
            let expected_oid = ObjectId::from_bytes(b);
            let got = find_in_packed_refs(bytes, &name).expect("must find");
            assert_eq!(got.0, expected_oid);
            if i % 3 == 0 {
                let mut pb = b;
                pb[19] = 0xff;
                assert_eq!(got.1, Some(ObjectId::from_bytes(pb)));
            } else {
                assert_eq!(got.1, None);
            }
        }
        assert!(find_in_packed_refs(bytes, "refs/tags/t9999").is_none());
        assert!(find_in_packed_refs(bytes, "refs/heads/main").is_none());

        // Also test unsorted packed-refs fallback.
        let unsorted = format!(
            "{} refs/heads/z\n{} refs/heads/a\n",
            oid(1).to_hex(),
            oid(2).to_hex()
        );
        assert_eq!(
            find_in_packed_refs(unsorted.as_bytes(), "refs/heads/a"),
            Some((oid(2), None))
        );
    }

    #[test]
    fn delete_packed_only_nested_ref_prunes_created_parent_dirs() {
        let (dir, _paths, store) = temp_repo("packed_delete_prune");
        let nested = RefName::new("refs/heads/nested/deep/branch").expect("nested");
        let id1 = oid(0x42);

        store.update(&nested, &id1, None, None).expect("create");
        store
            .pack_refs(&PackRefsOptions {
                all: true,
                prune: true,
                keep_unreachable: false,
            })
            .expect("pack_refs");

        // After pack_refs with prune, nested loose directories are gone.
        assert!(!store.common_dir().join("refs/heads/nested").exists());
        assert_eq!(
            store.resolve("refs/heads/nested/deep/branch").expect("packed"),
            Some(id1)
        );

        // Deleting the packed-only ref must not leave empty `refs/heads/nested/deep` behind.
        store.delete(&nested, Some(&id1)).expect("delete packed");
        assert_eq!(
            store.resolve("refs/heads/nested/deep/branch").expect("gone"),
            None
        );
        assert!(
            !store.common_dir().join("refs/heads/nested").exists(),
            "empty parent directory must be pruned after deleting packed-only ref"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn update_through_symref_appends_reflog_to_both_head_and_branch() {
        let (dir, _paths, store) = temp_repo("symref_reflog");
        let head = RefName::new("HEAD").expect("HEAD");
        let id1 = oid(0x51);
        let id2 = oid(0x52);

        // HEAD -> refs/heads/main (unborn). Updating HEAD dereferences to refs/heads/main
        // and must log to both refs/heads/main and HEAD.
        store
            .update(&head, &id1, Some(&ObjectId::null()), Some("commit (initial): init"))
            .expect("first via HEAD");
        store
            .update(&head, &id2, Some(&id1), Some("commit: second"))
            .expect("second via HEAD");

        assert_eq!(store.resolve("refs/heads/main").expect("main"), Some(id2));
        assert_eq!(store.resolve("HEAD").expect("HEAD"), Some(id2));

        let branch_log = store.reflog("refs/heads/main").expect("branch log");
        assert_eq!(branch_log.len(), 2);
        assert_eq!(*branch_log[0].old(), ObjectId::null());
        assert_eq!(*branch_log[0].new_id(), id1);
        assert_eq!(branch_log[0].message(), "commit (initial): init");
        assert_eq!(*branch_log[1].old(), id1);
        assert_eq!(*branch_log[1].new_id(), id2);
        assert_eq!(branch_log[1].message(), "commit: second");

        let head_log = store.reflog("HEAD").expect("HEAD log");
        assert_eq!(head_log.len(), 2);
        assert_eq!(*head_log[0].old(), ObjectId::null());
        assert_eq!(*head_log[0].new_id(), id1);
        assert_eq!(head_log[0].message(), "commit (initial): init");
        assert_eq!(*head_log[1].old(), id1);
        assert_eq!(*head_log[1].new_id(), id2);
        assert_eq!(head_log[1].message(), "commit: second");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn strict_probe_reports_corrupt_loose_refs_that_list_skips() {
        let (dir, _paths, store) = temp_repo("corrupt_loose");
        let valid = oid(0x61);
        store
            .update(&RefName::new("refs/heads/main").expect("ref"), &valid, None, None)
            .expect("valid ref");
        fs::write(
            store.common_dir().join("refs/heads/topic"),
            b"a\n",
        )
        .expect("corrupt ref");

        // Tolerant listing omits the unparseable ref...
        let listed = store.list("refs/").expect("list");
        assert!(listed.iter().all(|e| e.name().as_str() != "refs/heads/topic"));
        // ...while the strict probe identifies it for clone validation.
        assert_eq!(
            store.find_corrupt_loose_ref("refs/").expect("probe"),
            Some("refs/heads/topic".to_string())
        );
        // Restoring valid contents clears the finding.
        fs::write(
            store.common_dir().join("refs/heads/topic"),
            format!("{}\n", valid.to_hex()),
        )
        .expect("restore ref");
        assert_eq!(store.find_corrupt_loose_ref("refs/").expect("probe"), None);

        let _ = fs::remove_dir_all(&dir);
    }
}
