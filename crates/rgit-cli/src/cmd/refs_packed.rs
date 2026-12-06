//! Strict `packed-refs` parsing, `core.packedRefsTimeout` lock acquisition,
//! symlink-preserving atomic rewrite (`packed-refs.lock` + `O_EXCL` `packed-refs.new`),
//! and concrete D/F conflict discovery shared across ref plumbing commands.

use crate::cli_util::CliError;
use crate::repo::Repo;
use rgit_object::ObjectId;
use rgit_refs_config::{Config, RefName, RefValue};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

const PACKED_REFS_HEADER: &str = "# pack-refs with: peeled fully-peeled sorted \n";
const DEFAULT_PACKED_REFS_TIMEOUT_MS: i64 = 1000;
const MAX_SYMLINK_HOPS: usize = 32;

/// A single validated entry from `.git/packed-refs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedRefEntry {
    pub name: String,
    pub oid: ObjectId,
    pub peeled: Option<ObjectId>,
}

/// Formats `<common_dir>/packed-refs` relative to `repo.cwd()` when inside the working
/// directory (e.g. `.git/packed-refs`), matching upstream diagnostic paths.
pub fn display_packed_refs_path(repo: &Repo) -> String {
    let packed = repo.paths().common_dir().join("packed-refs");
    if let Ok(rel) = packed.strip_prefix(repo.cwd()) {
        let s = rel.to_string_lossy();
        if !s.is_empty() {
            return s.into_owned();
        }
    }
    if let (Ok(canon_common), Ok(canon_cwd)) = (
        fs::canonicalize(repo.paths().common_dir()),
        fs::canonicalize(repo.cwd()),
    ) {
        if let Ok(rel) = canon_common.strip_prefix(&canon_cwd) {
            let joined = rel.join("packed-refs");
            let s = joined.to_string_lossy();
            if !s.is_empty() {
                return s.into_owned();
            }
        }
    }
    packed.to_string_lossy().into_owned()
}

/// Strictly parses and validates a `packed-refs` byte buffer, emitting upstream-exact
/// `fatal: unterminated line in <path>: <line>` and `fatal: unexpected line in <path>: <line>`
/// errors on malformed input.
pub fn parse_packed_refs_strict(
    data: &[u8],
    display_path: &str,
) -> Result<Vec<PackedRefEntry>, CliError> {
    let mut entries: Vec<PackedRefEntry> = Vec::new();
    let mut pos = 0usize;
    let mut last_was_ref = false;

    while pos < data.len() {
        let nl_rel = data[pos..].iter().position(|&b| b == b'\n');
        let Some(rel) = nl_rel else {
            let rem = &data[pos..];
            return Err(CliError::fatal(format!(
                "unterminated line in {}: {}",
                display_path,
                String::from_utf8_lossy(rem)
            )));
        };

        let mut line = &data[pos..pos + rel];
        pos += rel + 1;
        if let Some(stripped) = line.strip_suffix(b"\r") {
            line = stripped;
        }

        if line.starts_with(b"#") {
            last_was_ref = false;
            continue;
        }

        if line.starts_with(b"^") {
            if !last_was_ref || line.len() != 41 {
                return Err(CliError::fatal(format!(
                    "unexpected line in {}: {}",
                    display_path,
                    String::from_utf8_lossy(line)
                )));
            }
            let hex_str = std::str::from_utf8(&line[1..]).ok();
            let peeled = hex_str.and_then(|s| ObjectId::from_hex(s).ok());
            let Some(p_oid) = peeled else {
                return Err(CliError::fatal(format!(
                    "unexpected line in {}: {}",
                    display_path,
                    String::from_utf8_lossy(line)
                )));
            };
            if let Some(last) = entries.last_mut() {
                last.peeled = Some(p_oid);
            }
            last_was_ref = false;
            continue;
        }

        if line.len() <= 41 || line[40] != b' ' {
            return Err(CliError::fatal(format!(
                "unexpected line in {}: {}",
                display_path,
                String::from_utf8_lossy(line)
            )));
        }
        let oid = std::str::from_utf8(&line[..40])
            .ok()
            .and_then(|s| ObjectId::from_hex(s).ok());
        let Some(oid) = oid else {
            return Err(CliError::fatal(format!(
                "unexpected line in {}: {}",
                display_path,
                String::from_utf8_lossy(line)
            )));
        };
        let name_bytes = &line[41..];
        if name_bytes.is_empty() || name_bytes.contains(&0) {
            return Err(CliError::fatal(format!(
                "unexpected line in {}: {}",
                display_path,
                String::from_utf8_lossy(line)
            )));
        }
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        entries.push(PackedRefEntry {
            name,
            oid,
            peeled: None,
        });
        last_was_ref = true;
    }

    Ok(entries)
}

/// Reads and strictly validates `<common_dir>/packed-refs` (returning an empty `Vec` if the
/// file does not exist).
pub fn read_packed_refs_strict(repo: &Repo) -> Result<Vec<PackedRefEntry>, CliError> {
    let packed_path = repo.paths().common_dir().join("packed-refs");
    let data = match fs::read(&packed_path) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(CliError::from(e)),
    };
    let display = display_packed_refs_path(repo);
    parse_packed_refs_strict(&data, &display)
}

/// Resolves a symlink chain on `path` so lock/rename operations update the symlink target
/// while preserving the symlink itself (matching Git's `resolve_symlink` in `lockfile.c`).
///
/// Works even when the final symlink target does not exist yet.
pub fn resolve_symlink_target(path: &Path) -> PathBuf {
    let mut cur = path.to_path_buf();
    for _ in 0..MAX_SYMLINK_HOPS {
        let Ok(meta) = fs::symlink_metadata(&cur) else {
            break;
        };
        if !meta.file_type().is_symlink() {
            break;
        }
        let Ok(target) = fs::read_link(&cur) else {
            break;
        };
        cur = if target.is_absolute() {
            target
        } else {
            cur.parent().map(|p| p.join(&target)).unwrap_or(target)
        };
    }
    cur
}

/// Reads `core.packedRefsTimeout` in milliseconds (default `1000`; `0` = fail immediately;
/// negative = wait indefinitely).
pub fn packed_refs_timeout_ms(config: &Config) -> i64 {
    config
        .get("core.packedrefstimeout")
        .and_then(|v| v.trim().parse::<i64>().ok())
        .unwrap_or(DEFAULT_PACKED_REFS_TIMEOUT_MS)
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os: OsString = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Exclusive lock on `packed-refs` (symlink-resolved) supporting `core.packedRefsTimeout`
/// retries and atomic `O_EXCL` `.new` staging.
pub struct PackedRefsLock {
    target_path: PathBuf,
    lock_path: PathBuf,
    new_path: Option<PathBuf>,
    committed: bool,
}

impl PackedRefsLock {
    /// Acquires `<resolved-packed-refs>.lock` honoring `core.packedRefsTimeout`.
    pub fn acquire(repo: &Repo) -> Result<Self, CliError> {
        let raw_path = repo.paths().common_dir().join("packed-refs");
        let timeout_ms = packed_refs_timeout_ms(repo.config());
        Self::acquire_path(&raw_path, timeout_ms)
    }

    /// Acquires `<resolved-path>.lock` with explicit timeout in milliseconds.
    pub fn acquire_path(raw_path: &Path, timeout_ms: i64) -> Result<Self, CliError> {
        let target_path = resolve_symlink_target(raw_path);
        let lock_path = append_suffix(&target_path, ".lock");
        if let Some(parent) = lock_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let deadline = if timeout_ms > 0 {
            Some(Instant::now() + Duration::from_millis(timeout_ms as u64))
        } else {
            None
        };
        let mut backoff_ms: u64 = 10;

        loop {
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(_file) => {
                    return Ok(PackedRefsLock {
                        target_path,
                        lock_path,
                        new_path: None,
                        committed: false,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if timeout_ms == 0 {
                        return Err(CliError::fatal(format!(
                            "Unable to create '{}': File exists.",
                            lock_path.display()
                        )));
                    }
                    if let Some(dl) = deadline {
                        let now = Instant::now();
                        if now >= dl {
                            return Err(CliError::fatal(format!(
                                "Unable to create '{}': File exists.",
                                lock_path.display()
                            )));
                        }
                        let rem = dl.saturating_duration_since(now);
                        let sleep_dur = rem.min(Duration::from_millis(backoff_ms));
                        thread::sleep(sleep_dur);
                    } else {
                        // Negative timeout: wait indefinitely.
                        thread::sleep(Duration::from_millis(backoff_ms));
                    }
                    backoff_ms = (backoff_ms * 2).min(50);
                }
                Err(e) => return Err(CliError::from(e)),
            }
        }
    }

    /// Target file path after resolving symlinks.
    pub fn target_path(&self) -> &Path {
        &self.target_path
    }

    /// Reads and strictly validates the currently committed `packed-refs` under this lock.
    pub fn read_entries(&self, display_path: &str) -> Result<Vec<PackedRefEntry>, CliError> {
        let data = match fs::read(&self.target_path) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(CliError::from(e)),
        };
        parse_packed_refs_strict(&data, display_path)
    }

    /// Stages the updated sorted `packed-refs` map into `<target>.new` using `O_CREAT | O_EXCL`.
    ///
    /// If `<target>.new` already exists, fails without modifying `packed-refs`; dropping the
    /// lock automatically cleans up `<target>.lock`.
    pub fn stage_write(
        &mut self,
        entries: &BTreeMap<String, (ObjectId, Option<ObjectId>)>,
    ) -> Result<(), CliError> {
        let new_path = append_suffix(&self.target_path, ".new");
        let mut file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&new_path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(CliError::fatal(format!(
                    "Unable to create '{}': File exists.",
                    new_path.display()
                )));
            }
            Err(e) => return Err(CliError::from(e)),
        };
        self.new_path = Some(new_path);

        let mut buf = String::from(PACKED_REFS_HEADER);
        for (name, (oid, peeled)) in entries {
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
        file.write_all(buf.as_bytes())?;
        file.flush()?;
        Ok(())
    }

    /// Atomically replaces the resolved `packed-refs` target with the staged `.new` file
    /// and releases `.lock`.
    pub fn commit(mut self) -> Result<(), CliError> {
        let Some(new_path) = self.new_path.take() else {
            return Err(CliError::fatal("no staged packed-refs file to commit"));
        };
        if let Err(e) = fs::rename(&new_path, &self.target_path) {
            let _ = fs::remove_file(&new_path);
            return Err(CliError::from(e));
        }
        let _ = fs::remove_file(&self.lock_path);
        self.committed = true;
        Ok(())
    }

    /// Explicitly rolls back without committing.
    pub fn rollback(self) {
        drop(self);
    }
}

impl Drop for PackedRefsLock {
    fn drop(&mut self) {
        if !self.committed {
            if let Some(ref p) = self.new_path {
                let _ = fs::remove_file(p);
            }
            let _ = fs::remove_file(&self.lock_path);
        }
    }
}

/// Atomically mutates `<common_dir>/packed-refs` under `packed-refs.lock` + `O_EXCL`
/// `packed-refs.new` staging, preserving symlinks and honoring `core.packedRefsTimeout`.
///
/// The `mutator` closure receives the current sorted entry map and returns `Ok(true)` if
/// the file should be rewritten or `Ok(false)` if no change is needed.
pub fn rewrite_packed_refs_atomic<F>(repo: &Repo, mutator: F) -> Result<(), CliError>
where
    F: FnOnce(&mut BTreeMap<String, (ObjectId, Option<ObjectId>)>) -> Result<bool, CliError>,
{
    let mut lock = PackedRefsLock::acquire(repo)?;
    let display = display_packed_refs_path(repo);
    let existing = lock.read_entries(&display)?;
    let mut map: BTreeMap<String, (ObjectId, Option<ObjectId>)> = existing
        .into_iter()
        .map(|e| (e.name, (e.oid, e.peeled)))
        .collect();

    if mutator(&mut map)? {
        lock.stage_write(&map)?;
        lock.commit()?;
    } else {
        lock.rollback();
    }
    Ok(())
}

/// Implements `git pack-refs [--all] [--prune]` with strict `packed-refs` validation,
/// `core.packedRefsTimeout` lock retries, symlink preservation, and safe loose-ref pruning.
pub fn pack_refs_atomic<F>(
    repo: &Repo,
    all: bool,
    prune: bool,
    mut peeler: F,
) -> Result<(), CliError>
where
    F: FnMut(&ObjectId) -> Option<ObjectId>,
{
    let mut lock = PackedRefsLock::acquire(repo)?;
    let display = display_packed_refs_path(repo);
    let existing = lock.read_entries(&display)?;

    let mut packed: BTreeMap<String, (ObjectId, Option<ObjectId>)> = existing
        .into_iter()
        .map(|e| (e.name, (e.oid, e.peeled)))
        .collect();

    // Walk shared loose refs under `<common_dir>/refs`.
    let common_refs = repo.paths().common_dir().join("refs");
    let mut loose: BTreeMap<String, RefValue> = BTreeMap::new();
    if common_refs.is_dir() {
        collect_shared_loose_refs(&common_refs, "refs", &mut loose)?;
    }

    let mut to_prune: Vec<String> = Vec::new();
    for (name, val) in &loose {
        if RefName::is_per_worktree(name) {
            continue;
        }
        let RefValue::Direct(oid) = val else {
            // Symbolic refs are never packed.
            continue;
        };
        let should_pack = all || name.starts_with("refs/tags/") || packed.contains_key(name);
        if should_pack {
            let existing_peeled = packed
                .get(name)
                .and_then(|(old_oid, old_p)| if old_oid == oid { *old_p } else { None });
            let peeled = existing_peeled.or_else(|| peeler(oid));
            packed.insert(name.clone(), (*oid, peeled));
            to_prune.push(name.clone());
        }
    }

    lock.stage_write(&packed)?;
    lock.commit()?;

    if prune {
        let refs_root = repo.paths().common_dir().join("refs");
        for name in to_prune {
            let rn = RefName::from_raw(&name);
            if let Ok(ref_lock) = repo.refs().lock(&rn) {
                let loose_path = repo.paths().common_dir().join(&name);
                let mut removed = false;
                if let Ok(Some(RefValue::Direct(cur_oid))) = read_loose_direct(&loose_path) {
                    if packed.get(&name).map(|(o, _)| *o) == Some(cur_oid) {
                        if fs::remove_file(&loose_path).is_ok() {
                            removed = true;
                        }
                    }
                }
                ref_lock.rollback();
                if removed {
                    prune_empty_parents_until(&loose_path, &refs_root);
                }
            }
        }
    }

    Ok(())
}

/// Checks if `candidate` has a directory/file (D/F) conflict against any existing loose or
/// packed ref, returning the first concrete conflicting ref name (e.g. `refs/heads/foo/bar/baz`
/// when attempting to create `refs/heads/foo`).
pub fn find_df_conflict_ref(repo: &Repo, candidate: &str) -> Result<Option<String>, CliError> {
    let entries = repo.refs().list("refs/")?;
    for entry in entries {
        let existing = entry.name().as_str();
        if existing == candidate {
            continue;
        }
        if refs_have_df_conflict(candidate, existing) {
            return Ok(Some(existing.to_string()));
        }
    }
    Ok(None)
}

/// Returns `true` when two reference names are strict prefix/descendant D/F conflicts
/// (e.g. `refs/heads/foo` and `refs/heads/foo/bar`).
pub fn refs_have_df_conflict(a: &str, b: &str) -> bool {
    if a == b {
        return false;
    }
    (a.len() > b.len() && a.starts_with(b) && a.as_bytes()[b.len()] == b'/')
        || (b.len() > a.len() && b.starts_with(a) && b.as_bytes()[a.len()] == b'/')
}

/// Removes empty parent directories of `file_path`, stopping strictly before `stop_at`.
pub fn prune_empty_parents_until(file_path: &Path, stop_at: &Path) {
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

fn read_loose_direct(path: &Path) -> Result<Option<RefValue>, CliError> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(CliError::from(e)),
    };
    let text = String::from_utf8_lossy(&bytes);
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("ref:") {
        return Ok(Some(RefValue::Symbolic(rest.trim().to_string())));
    }
    if trimmed.len() == 40 {
        if let Ok(oid) = ObjectId::from_hex(trimmed) {
            return Ok(Some(RefValue::Direct(oid)));
        }
    }
    Ok(None)
}

fn collect_shared_loose_refs(
    dir: &Path,
    cur_prefix: &str,
    out: &mut BTreeMap<String, RefValue>,
) -> Result<(), CliError> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());
    for ent in entries {
        let fname = ent.file_name().to_string_lossy().into_owned();
        if fname.ends_with(".lock") {
            continue;
        }
        let full_name = format!("{}/{}", cur_prefix, fname);
        let path = ent.path();
        if path.is_dir() {
            collect_shared_loose_refs(&path, &full_name, out)?;
        } else if path.is_file() {
            if let Ok(Some(val)) = read_loose_direct(&path) {
                out.insert(full_name, val);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs as unix_fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "rgit_refs_packed_{}_{}_{}",
            label,
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn parse_packed_refs_strict_accepts_valid_with_peeled() {
        let h1 = "1111111111111111111111111111111111111111";
        let h2 = "2222222222222222222222222222222222222222";
        let h3 = "3333333333333333333333333333333333333333";
        let data = format!(
            "# pack-refs with: peeled fully-peeled sorted \n{} refs/heads/main\n{} refs/tags/v1\n^{}\n",
            h1, h2, h3
        );
        let parsed = parse_packed_refs_strict(data.as_bytes(), ".git/packed-refs").unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].name, "refs/heads/main");
        assert_eq!(parsed[0].oid, ObjectId::from_hex(h1).unwrap());
        assert_eq!(parsed[0].peeled, None);
        assert_eq!(parsed[1].name, "refs/tags/v1");
        assert_eq!(parsed[1].oid, ObjectId::from_hex(h2).unwrap());
        assert_eq!(parsed[1].peeled, Some(ObjectId::from_hex(h3).unwrap()));
    }

    #[test]
    fn parse_packed_refs_strict_rejects_unterminated_junk_and_short_sha() {
        let h1 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

        // 1. Unterminated line
        let unterminated = format!("{} refs/zzzzz", h1);
        let err = parse_packed_refs_strict(unterminated.as_bytes(), ".git/packed-refs")
            .unwrap_err();
        assert_eq!(
            err.message,
            format!("unterminated line in .git/packed-refs: {} refs/zzzzz", h1)
        );

        // 2. Junk line
        let junk = "# pack-refs with: peeled\nbogus content\n";
        let err = parse_packed_refs_strict(junk.as_bytes(), ".git/packed-refs").unwrap_err();
        assert_eq!(
            err.message,
            "unexpected line in .git/packed-refs: bogus content"
        );

        // 3. Short SHA-1
        let short = format!("{} refs/zzzzz\n", &h1[..7]);
        let err = parse_packed_refs_strict(short.as_bytes(), ".git/packed-refs").unwrap_err();
        assert_eq!(
            err.message,
            format!("unexpected line in .git/packed-refs: {} refs/zzzzz", &h1[..7])
        );

        // 4. Orphan peeled line
        let orphan_peel = format!("^{}\n", h1);
        let err =
            parse_packed_refs_strict(orphan_peel.as_bytes(), ".git/packed-refs").unwrap_err();
        assert_eq!(
            err.message,
            format!("unexpected line in .git/packed-refs: ^{}", h1)
        );
    }

    #[test]
    fn symlink_preserving_packed_refs_rewrite() {
        let dir = temp_dir("symlink");
        let real_target = dir.join("my-deviant-packed-refs");
        let link_path = dir.join("packed-refs");
        let h1 = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let h2 = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();

        fs::write(&real_target, format!("{} refs/heads/a\n", h1.to_hex())).unwrap();
        unix_fs::symlink("my-deviant-packed-refs", &link_path).unwrap();

        let mut lock = PackedRefsLock::acquire_path(&link_path, 0).unwrap();
        assert_eq!(lock.target_path(), real_target);
        let mut map = BTreeMap::new();
        map.insert("refs/heads/a".to_string(), (h1, None));
        map.insert("refs/heads/b".to_string(), (h2, None));
        lock.stage_write(&map).unwrap();
        lock.commit().unwrap();

        // Symlink itself is preserved and still points to the relative target!
        let meta = fs::symlink_metadata(&link_path).unwrap();
        assert!(meta.file_type().is_symlink());
        assert_eq!(
            fs::read_link(&link_path).unwrap(),
            PathBuf::from("my-deviant-packed-refs")
        );

        // Reading through the symlink sees the updated entries.
        let data = fs::read(&link_path).unwrap();
        let entries = parse_packed_refs_strict(&data, "packed-refs").unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[1].name, "refs/heads/b");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn packed_refs_lock_timeout_and_new_o_excl_failure() {
        let dir = temp_dir("lock");
        let packed_path = dir.join("packed-refs");
        let lock_path = dir.join("packed-refs.lock");
        let new_path = dir.join("packed-refs.new");
        let h1 = ObjectId::from_hex("4444444444444444444444444444444444444444").unwrap();
        let orig = format!("{} refs/heads/main\n", h1.to_hex());
        fs::write(&packed_path, &orig).unwrap();

        // 1. Existing `.lock` with timeout 0 fails immediately.
        fs::write(&lock_path, b"").unwrap();
        assert!(PackedRefsLock::acquire_path(&packed_path, 0).is_err());

        // 2. Retry succeeds when another thread releases `.lock` within timeout.
        let lock_clone = lock_path.clone();
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(60));
            let _ = fs::remove_file(&lock_clone);
        });
        let mut lock = PackedRefsLock::acquire_path(&packed_path, 1500).unwrap();
        handle.join().unwrap();

        // 3. Existing `.new` triggers O_EXCL failure and leaves `packed-refs` untouched + cleans up `.lock`.
        fs::write(&new_path, b"preexisting").unwrap();
        let mut map = BTreeMap::new();
        map.insert("refs/heads/other".to_string(), (h1, None));
        assert!(lock.stage_write(&map).is_err());
        drop(lock);
        assert!(!lock_path.exists());
        assert_eq!(fs::read_to_string(&packed_path).unwrap(), orig);

        let _ = fs::remove_dir_all(&dir);
    }
}
