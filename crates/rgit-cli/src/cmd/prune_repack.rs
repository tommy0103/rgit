//! Database maintenance and repacking subcommands:
//! `repack`, `prune`, `prune-packed`, and `gc`.
//!
//! Extracted from `cmd/pack.rs` to keep maintenance invariants cohesive and self-contained:
//! - Exact Git expiry parsing (`--expire`, `gc.pruneExpire`, `--unpack-unreachable`) reusing
//!   `cli_util::parse_git_date_now` with `<N>.<unit>` shorthand support.
//! - `GIT_REF_PARANOIA` (default on) raw loose/packed ref validation that rejects bogus refnames
//!   and missing ref targets while tolerating valid dangling symbolic refs.
//! - Reachable-from-recent retention (`t5304.30`, `t6501.9`) across recent loose objects and
//!   recent packfiles, silently ignoring broken links inside unreachable recent objects.
//! - `repack -A -d` unreachable loosening with source `.pack` mtime preservation (`t7701`).
//! - Stale `tmp_*` cleanup, `.git/shallow` pruning, and `gc` pack garbage cleanup (`t5304`).

use crate::cli_util::{
    adjust_shared_perm_repo, parse_git_date_now, resolve_rev, set_file_mtime, CliError,
};
use crate::cmd::pack::{
    collect_all_ref_oids, collect_reflog_oids_dir, parse_compression_level, peel_tag_final,
    write_server_info,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::{Odb, PackFile, PackWriter, PackWriterOptions};
use rgit_refs_config::{PackRefsOptions, RefName, RefStore, RepoPaths};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Dispatches `repack`, `prune`, `prune-packed`, and `gc`.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "repack" => cmd_repack(opts, args),
        "prune" => cmd_prune(opts, args),
        "prune-packed" => cmd_prune_packed(opts, args),
        "gc" => cmd_gc(opts, args),
        _ => Err(CliError::usage(format!(
            "git: '{}' is not a git command. See 'git --help'.",
            command
        ))),
    }
}

// ============================================================================
// Shared expiration, ref-paranoia & reachability helpers
// ============================================================================

/// Parsed object/file expiration policy matching upstream Git's `parse_expiry_date`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpireSpec {
    /// Expire immediately regardless of mtime (`now`, `all`, or omitted on `git prune`).
    Always,
    /// Never expire anything (`never`, `false`, `--no-expire`).
    Never,
    /// Expire files/objects whose `mtime <= cutoff`.
    Cutoff(SystemTime),
}

impl ExpireSpec {
    fn is_expired(self, mtime: SystemTime) -> bool {
        match self {
            ExpireSpec::Always => true,
            ExpireSpec::Never => false,
            ExpireSpec::Cutoff(cutoff) => mtime <= cutoff,
        }
    }

    fn is_recent(self, mtime: SystemTime) -> bool {
        !self.is_expired(mtime)
    }

    fn two_weeks_ago() -> Self {
        let cutoff = SystemTime::now()
            .checked_sub(Duration::from_secs(14 * 86_400))
            .unwrap_or(UNIX_EPOCH);
        ExpireSpec::Cutoff(cutoff)
    }
}

/// Parses an expiration date (`now`, `all`, `never`, `false`, relative specs like `1.day` or
/// `12.hours.ago`, or any Git date format understood by `parse_git_date_now`).
pub(crate) fn parse_expire_spec(spec: &str) -> Result<ExpireSpec, CliError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(CliError::fatal(format!(
            "malformed expiration date '{}'",
            spec
        )));
    }
    if trimmed.eq_ignore_ascii_case("now") || trimmed.eq_ignore_ascii_case("all") {
        return Ok(ExpireSpec::Always);
    }
    if trimmed.eq_ignore_ascii_case("never") || trimmed.eq_ignore_ascii_case("false") {
        return Ok(ExpireSpec::Never);
    }

    let ts = parse_git_date_now(trimmed)
        .or_else(|_| parse_git_date_now(&format!("{} ago", trimmed)))
        .map_err(|_| CliError::fatal(format!("malformed expiration date '{}'", spec)))?;

    let secs = ts.seconds();
    let cutoff = if secs >= 0 {
        UNIX_EPOCH + Duration::from_secs(secs as u64)
    } else {
        UNIX_EPOCH
    };
    Ok(ExpireSpec::Cutoff(cutoff))
}

/// Returns whether `GIT_REF_PARANOIA` is enabled (defaults to `true` for destructive maintenance
/// commands like `prune` and `repack`, disabled only when explicitly set to `0`/`false`/`no`/`off`).
pub(crate) fn ref_paranoia_enabled() -> bool {
    match std::env::var("GIT_REF_PARANOIA") {
        Ok(val) => !matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off" | ""
        ),
        Err(_) => true,
    }
}

/// Scans raw loose refs, `packed-refs`, and `HEAD` (main + linked worktrees) to verify that no
/// ref has a corrupt/bogus name, malformed content, or missing target object.
///
/// Dangling symbolic refs whose target has a valid refname (e.g. unborn `HEAD` or
/// `refs/heads/dangling -> refs/heads/does-not-exist`) are explicitly permitted (`t5312.8`).
pub(crate) fn check_refs_paranoia(repo: &Repo) -> Result<(), CliError> {
    let mut loose_seen: HashSet<String> = HashSet::new();

    // 1. Scan loose refs under `common_dir/refs` (and `git_dir/refs` if distinct).
    let common_refs = repo.paths().common_dir().join("refs");
    if common_refs.is_dir() {
        scan_raw_loose_refs(repo, &common_refs, "refs", &mut loose_seen)?;
    }
    let git_refs = repo.paths().git_dir().join("refs");
    if git_refs != common_refs && git_refs.is_dir() {
        scan_raw_loose_refs(repo, &git_refs, "refs", &mut loose_seen)?;
    }

    // 2. Scan `packed-refs`.
    let packed_path = repo.paths().common_dir().join("packed-refs");
    if packed_path.is_file() {
        let content = fs::read_to_string(&packed_path)
            .map_err(|e| CliError::fatal(format!("unable to read packed-refs: {}", e)))?;
        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with('^') {
                continue;
            }
            let mut parts = line.splitn(2, |c: char| c.is_ascii_whitespace());
            let hex = parts.next().unwrap_or("");
            let refname = parts.next().map(str::trim).unwrap_or("");
            if !RefName::is_valid(refname) {
                return Err(CliError::fatal(format!(
                    "bad ref name in packed-refs: {}",
                    refname
                )));
            }
            let oid = ObjectId::from_hex(hex).map_err(|_| {
                CliError::fatal(format!(
                    "corrupt oid '{}' for ref '{}' in packed-refs",
                    hex, refname
                ))
            })?;
            if !loose_seen.contains(refname) && !repo.odb().exists(&oid)? {
                return Err(CliError::fatal(format!(
                    "bad object {} referenced by {}",
                    oid, refname
                )));
            }
        }
    }

    // 3. Check `HEAD` in current worktree and linked worktrees.
    check_head_file_paranoia(repo, repo.refs(), &repo.paths().git_dir().join("HEAD"))?;
    let worktrees_dir = repo.paths().common_dir().join("worktrees");
    if worktrees_dir.is_dir() {
        if let Ok(rd) = fs::read_dir(&worktrees_dir) {
            for ent in rd.flatten() {
                let wt = ent.path();
                if wt.is_dir() {
                    let wt_paths = RepoPaths::from_parts(
                        wt.clone(),
                        repo.paths().common_dir().to_path_buf(),
                        None,
                        repo.paths().is_bare(),
                    );
                    if let Ok(wt_refs) = RefStore::open(&wt_paths) {
                        check_head_file_paranoia(repo, &wt_refs, &wt.join("HEAD"))?;
                    }
                }
            }
        }
    }

    Ok(())
}

fn scan_raw_loose_refs(
    repo: &Repo,
    dir: &Path,
    prefix: &str,
    loose_seen: &mut HashSet<String>,
) -> Result<(), CliError> {
    let entries = fs::read_dir(dir)
        .map_err(|e| CliError::fatal(format!("cannot read ref dir '{}': {}", dir.display(), e)))?;
    for ent in entries {
        let ent = ent?;
        let name_os = ent.file_name();
        let Some(name) = name_os.to_str() else {
            return Err(CliError::fatal(format!(
                "non-utf8 ref entry under '{}'",
                dir.display()
            )));
        };
        let path = ent.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.is_dir() {
            let next_prefix = format!("{}/{}", prefix, name);
            scan_raw_loose_refs(repo, &path, &next_prefix, loose_seen)?;
            continue;
        }
        if name.ends_with(".lock") {
            continue;
        }
        let full_ref = format!("{}/{}", prefix, name);
        if !RefName::is_valid(&full_ref) {
            return Err(CliError::fatal(format!("bad ref name: {}", full_ref)));
        }
        loose_seen.insert(full_ref.clone());
        validate_loose_ref_file(repo, repo.refs(), &full_ref, &path)?;
    }
    Ok(())
}

fn check_head_file_paranoia(
    repo: &Repo,
    refs: &RefStore,
    head_path: &Path,
) -> Result<(), CliError> {
    if !head_path.is_file() {
        return Ok(());
    }
    validate_loose_ref_file(repo, refs, "HEAD", head_path)
}

fn validate_loose_ref_file(
    repo: &Repo,
    refs: &RefStore,
    refname: &str,
    path: &Path,
) -> Result<(), CliError> {
    let raw = fs::read_to_string(path)
        .map_err(|e| CliError::fatal(format!("unable to read ref '{}': {}", refname, e)))?;
    let trimmed = raw.trim();
    if let Some(target_raw) = trimmed.strip_prefix("ref:") {
        let target = target_raw.trim();
        if !RefName::is_valid(target) {
            return Err(CliError::fatal(format!(
                "bad symbolic ref target '{}' in {}",
                target, refname
            )));
        }
        // Dangling symbolic refs (e.g. `refs/heads/dangling -> refs/heads/does-not-exist` or
        // unborn `HEAD`) resolve to `Ok(None)` and are explicitly valid.
        match refs.resolve(refname) {
            Ok(Some(oid)) => {
                if !repo.odb().exists(&oid)? {
                    return Err(CliError::fatal(format!(
                        "bad object {} referenced by {}",
                        oid, refname
                    )));
                }
            }
            Ok(None) => {}
            Err(e) => {
                return Err(CliError::fatal(format!(
                    "broken symbolic ref '{}': {}",
                    refname, e
                )));
            }
        }
        return Ok(());
    }

    let oid = ObjectId::from_hex(trimmed).map_err(|_| {
        CliError::fatal(format!(
            "corrupt loose ref '{}' (invalid oid '{}')",
            refname, trimmed
        ))
    })?;
    if !repo.odb().exists(&oid)? {
        return Err(CliError::fatal(format!(
            "bad object {} referenced by {}",
            oid, refname
        )));
    }
    Ok(())
}

struct MaintenanceRoots {
    primary: HashSet<ObjectId>,
    reflogs: HashSet<ObjectId>,
    index_hints: HashMap<ObjectId, Vec<u8>>,
}

/// Reads shallow graft commit OIDs from `.git/shallow` (common dir and per-worktree dir).
fn read_shallow_oids(repo: &Repo) -> HashSet<ObjectId> {
    let mut shallow = HashSet::new();
    let mut paths = vec![repo.paths().common_dir().join("shallow")];
    let gd_shallow = repo.paths().git_dir().join("shallow");
    if gd_shallow != paths[0] {
        paths.push(gd_shallow);
    }
    for p in paths {
        if let Ok(content) = fs::read_to_string(&p) {
            for line in content.lines() {
                let trimmed = line.trim();
                if let Ok(oid) = ObjectId::from_hex(trimmed) {
                    if !oid.is_null() {
                        shallow.insert(oid);
                    }
                }
            }
        }
    }
    shallow
}

/// Collects all reachability roots used by maintenance commands (`prune`, `repack`, `gc`):
/// - `primary`: all refs and `HEAD`, active merge/sequencer/fetch pseudorefs (excluding
///   `ORIG_HEAD`), linked worktree `HEAD`s and `index` entries, current worktree `.git/index`
///   entries, and any caller-supplied extra head OIDs
/// - `reflogs`: all reflog OIDs across current worktree, common dir, and linked worktrees
///
/// Also returns path hints for indexed blobs to assist `PackWriter` delta clustering.
fn collect_maintenance_roots(
    repo: &Repo,
    extra_heads: &[ObjectId],
) -> Result<MaintenanceRoots, CliError> {
    let mut primary: HashSet<ObjectId> = HashSet::new();
    let mut reflogs: HashSet<ObjectId> = HashSet::new();
    let mut index_hints: HashMap<ObjectId, Vec<u8>> = HashMap::new();

    // 1. All refs and HEAD (excluding ORIG_HEAD).
    for id in collect_all_ref_oids(repo)? {
        primary.insert(id);
    }

    // 2. Active pseudorefs (NOT ORIG_HEAD).
    for pseudo in [
        "MERGE_HEAD",
        "FETCH_HEAD",
        "CHERRY_PICK_HEAD",
        "REVERT_HEAD",
        "BISECT_HEAD",
        "AUTO_MERGE",
    ] {
        if let Ok(Some(oid)) = repo.refs().resolve(pseudo) {
            if !oid.is_null() {
                primary.insert(oid);
            }
        }
        if pseudo == "MERGE_HEAD" || pseudo == "FETCH_HEAD" {
            let p = repo.paths().git_dir().join(pseudo);
            if let Ok(content) = fs::read_to_string(&p) {
                for line in content.lines() {
                    let token = line.split_whitespace().next().unwrap_or("");
                    if token.len() == 40 {
                        if let Ok(oid) = ObjectId::from_hex(token) {
                            if !oid.is_null() {
                                primary.insert(oid);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Reflogs across current worktree, common dir, and linked worktrees.
    collect_reflog_oids_dir(&repo.paths().git_dir().join("logs"), &mut reflogs);
    if repo.paths().common_dir() != repo.paths().git_dir() {
        collect_reflog_oids_dir(&repo.paths().common_dir().join("logs"), &mut reflogs);
    }
    let worktrees_dir = repo.paths().common_dir().join("worktrees");
    if worktrees_dir.is_dir() {
        if let Ok(rd) = fs::read_dir(&worktrees_dir) {
            for ent in rd.flatten() {
                let wt = ent.path();
                if wt.is_dir() {
                    collect_reflog_oids_dir(&wt.join("logs"), &mut reflogs);
                    let wt_paths = RepoPaths::from_parts(
                        wt.clone(),
                        repo.paths().common_dir().to_path_buf(),
                        None,
                        repo.paths().is_bare(),
                    );
                    if let Ok(wt_refs) = RefStore::open(&wt_paths) {
                        if let Ok(Some(oid)) = wt_refs.resolve("HEAD") {
                            if !oid.is_null() {
                                primary.insert(oid);
                            }
                        }
                    }
                    let wt_index = wt.join("index");
                    if wt_index.is_file() {
                        if let Ok(idx) = rgit_index_worktree::Index::read(&wt_index) {
                            for entry in idx.entries() {
                                if entry.mode() != FileMode::Gitlink.to_octal()
                                    && !entry.id().is_null()
                                {
                                    let id = *entry.id();
                                    primary.insert(id);
                                    index_hints
                                        .entry(id)
                                        .or_insert_with(|| entry.path().to_vec());
                                }
                            }
                            for oid in crate::cmd::index::collect_reuc_oids(&idx) {
                                primary.insert(oid);
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Current worktree index and caller-supplied extra heads.
    if let Ok(index) = repo.index() {
        for entry in index.entries() {
            if entry.mode() != FileMode::Gitlink.to_octal() && !entry.id().is_null() {
                let id = *entry.id();
                primary.insert(id);
                index_hints
                    .entry(id)
                    .or_insert_with(|| entry.path().to_vec());
            }
        }
        for oid in crate::cmd::index::collect_reuc_oids(&index) {
            primary.insert(oid);
        }
    }
    for &id in extra_heads {
        if !id.is_null() {
            primary.insert(id);
        }
    }

    Ok(MaintenanceRoots {
        primary,
        reflogs,
        index_hints,
    })
}

/// Walks the object graph reachable from `roots`, recording visited OIDs and path hints for trees
/// and blobs to maximize `PackWriter` delta locality.
///
/// - Disk/decompression errors from `odb.read` always fail immediately so corrupt objects are
///   never silently dropped before deleting existing packs (`t6011.5/.6`).
/// - When `strict` is `true` (used for `repack` primary roots), missing objects and malformed
///   commits/trees/tags also fail immediately (respecting `.git/shallow` parent boundaries).
/// - When `strict` is `false` (used for reflog roots and `prune`), missing objects are tolerated.
fn walk_reachable_with_hints(
    odb: &Odb,
    roots: &HashSet<ObjectId>,
    shallow: &HashSet<ObjectId>,
    strict: bool,
    visited: &mut HashSet<ObjectId>,
    path_hints: &mut HashMap<ObjectId, Vec<u8>>,
) -> Result<(), CliError> {
    let mut stack: Vec<(ObjectId, Option<Vec<u8>>)> = Vec::with_capacity(roots.len());

    for &root in roots {
        if !visited.contains(&root) {
            stack.push((root, None));
        }
    }

    while let Some((id, path_hint)) = stack.pop() {
        if let Some(hint) = path_hint.as_ref() {
            path_hints.entry(id).or_insert_with(|| hint.clone());
        }
        if visited.contains(&id) {
            continue;
        }
        let obj = match odb.read(&id) {
            Ok(Some(o)) => o,
            Ok(None) => {
                if strict {
                    return Err(CliError::fatal(format!("bad object {}", id)));
                }
                continue;
            }
            Err(e) => {
                return Err(CliError::fatal(format!(
                    "failed to read object {}: {}",
                    id, e
                )));
            }
        };
        visited.insert(id);

        match obj.kind() {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                let commit = match Commit::parse(obj.data()) {
                    Ok(c) => c,
                    Err(e) if strict => {
                        return Err(CliError::fatal(format!("corrupt commit {}: {}", id, e)));
                    }
                    Err(_) => continue,
                };
                stack.push((*commit.tree(), Some(Vec::new())));
                if !shallow.contains(&id) {
                    for &p in commit.parents() {
                        if !visited.contains(&p) {
                            stack.push((p, None));
                        }
                    }
                }
            }
            ObjectKind::Tree => {
                let tree = match Tree::parse(obj.data()) {
                    Ok(t) => t,
                    Err(e) if strict => {
                        return Err(CliError::fatal(format!("corrupt tree {}: {}", id, e)));
                    }
                    Err(_) => continue,
                };
                let prefix = path_hint.as_deref().unwrap_or(b"");
                for entry in tree.entries() {
                    if entry.mode() == FileMode::Gitlink {
                        continue;
                    }
                    let mut child_path =
                        Vec::with_capacity(prefix.len() + 1 + entry.name().len());
                    if !prefix.is_empty() {
                        child_path.extend_from_slice(prefix);
                        child_path.push(b'/');
                    }
                    child_path.extend_from_slice(entry.name());
                    let eid = *entry.id();
                    path_hints.entry(eid).or_insert_with(|| child_path.clone());
                    if !visited.contains(&eid) {
                        stack.push((eid, Some(child_path)));
                    }
                }
            }
            ObjectKind::Tag => {
                let tag = match Tag::parse(obj.data()) {
                    Ok(t) => t,
                    Err(e) if strict => {
                        return Err(CliError::fatal(format!("corrupt tag {}: {}", id, e)));
                    }
                    Err(_) => continue,
                };
                let target = *tag.object();
                if !visited.contains(&target) {
                    stack.push((target, None));
                }
            }
        }
    }

    Ok(())
}

/// Extends `retained` with all objects that are either recent themselves (loose file mtime or
/// containing local `.pack` mtime newer than `expire`'s cutoff) or transitively reachable from
/// any recent object (`t5304.30`, `t6501.9`).
///
/// Broken links inside unreachable recent objects are silently ignored with zero stderr output
/// (`t6501.40/.41/.42`).
fn extend_reachable_from_recent(
    odb: &Odb,
    expire: ExpireSpec,
    retained: &mut HashSet<ObjectId>,
) -> Result<(), CliError> {
    if !matches!(expire, ExpireSpec::Cutoff(_)) {
        return Ok(());
    }

    let mut stack: Vec<ObjectId> = Vec::new();

    // 1. Recent loose objects.
    odb.loose().for_each_id(&mut |id| {
        if retained.contains(&id) {
            return Ok(());
        }
        let path = odb.loose().path_for(&id);
        let is_rec = fs::metadata(&path)
            .ok()
            .and_then(|m| m.modified().ok())
            .map(|t| expire.is_recent(t))
            .unwrap_or(false);
        if is_rec && retained.insert(id) {
            stack.push(id);
        }
        Ok(())
    })?;

    // 2. Objects in recent local packfiles.
    for pack in odb.packs() {
        let is_rec = fs::metadata(pack.pack_path())
            .ok()
            .and_then(|m| m.modified().ok())
            .map(|t| expire.is_recent(t))
            .unwrap_or(false);
        if !is_rec {
            continue;
        }
        let idx = pack.index();
        for n in 0..idx.object_count() {
            if let Ok(id) = idx.id_at(n) {
                if retained.insert(id) {
                    stack.push(id);
                }
            }
        }
    }

    // 3. Transitive traversal from recent roots, silently ignoring missing/broken links.
    while let Some(id) = stack.pop() {
        let obj = match odb.read(&id) {
            Ok(Some(o)) => o,
            _ => continue,
        };
        match obj.kind() {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                if let Ok(commit) = Commit::parse(obj.data()) {
                    if retained.insert(*commit.tree()) {
                        stack.push(*commit.tree());
                    }
                    for &p in commit.parents() {
                        if retained.insert(p) {
                            stack.push(p);
                        }
                    }
                }
            }
            ObjectKind::Tree => {
                if let Ok(tree) = Tree::parse(obj.data()) {
                    for e in tree.entries() {
                        if e.mode() != FileMode::Gitlink && retained.insert(*e.id()) {
                            stack.push(*e.id());
                        }
                    }
                }
            }
            ObjectKind::Tag => {
                if let Ok(tag) = Tag::parse(obj.data()) {
                    if retained.insert(*tag.object()) {
                        stack.push(*tag.object());
                    }
                }
            }
        }
    }

    Ok(())
}

/// Removes loose objects whose OIDs are in `covered`, pruning any now-empty 2-hex fanout dirs.
fn remove_loose_in_set(odb: &Odb, covered: &HashSet<ObjectId>) -> Result<(), CliError> {
    let mut to_remove: Vec<ObjectId> = Vec::new();
    odb.loose().for_each_id(&mut |id| {
        if covered.contains(&id) {
            to_remove.push(id);
        }
        Ok(())
    })?;
    let mut touched_dirs = HashSet::new();
    for id in to_remove {
        let path = odb.loose().path_for(&id);
        if odb.loose().remove(&id)? {
            if let Some(parent) = path.parent() {
                touched_dirs.insert(parent.to_path_buf());
            }
        }
    }
    for dir in touched_dirs {
        let _ = fs::remove_dir(&dir);
    }
    Ok(())
}

/// Removes orphaned `.idx` files in `<objects_dir>/pack/` that have no corresponding `.pack` file,
/// along with their companion `.keep`/`.bitmap`/`.rev`/`.promisor`/`.mtimes` files (matching
/// upstream Git's `clean_pack_garbage` in `t5304.21`).
fn clean_pack_garbage(objects_dir: &Path) {
    let pack_dir = objects_dir.join("pack");
    let Ok(rd) = fs::read_dir(&pack_dir) else {
        return;
    };
    let mut pack_stems: HashSet<String> = HashSet::new();
    let mut idx_stems: Vec<String> = Vec::new();
    for ent in rd.flatten() {
        let name = ent.file_name();
        let Some(s) = name.to_str() else { continue };
        if let Some(stem) = s.strip_suffix(".pack") {
            if !stem.is_empty() {
                pack_stems.insert(stem.to_string());
            }
        } else if let Some(stem) = s.strip_suffix(".idx") {
            if !stem.is_empty() {
                idx_stems.push(stem.to_string());
            }
        }
    }

    for stem in idx_stems {
        if pack_stems.contains(&stem) {
            continue;
        }
        for ext in [".idx", ".keep", ".bitmap", ".rev", ".promisor", ".mtimes"] {
            let p = pack_dir.join(format!("{}{}", stem, ext));
            if p.exists() {
                let _ = fs::remove_file(&p);
            }
        }
    }
}

/// Prunes stale `tmp_*` files in `<objects_dir>/`, `<objects_dir>/pack/`, and `<objects_dir>/<2hex>/`
/// whose mtime satisfies `expire` (`t5304.3`).
fn prune_stale_tmp_files<W: Write>(
    objects_dir: &Path,
    expire: ExpireSpec,
    dry_run: bool,
    verbose: bool,
    out: &mut W,
) -> Result<(), CliError> {
    prune_tmp_in_dir(objects_dir, expire, dry_run, verbose, out)?;

    let pack_dir = objects_dir.join("pack");
    if pack_dir.is_dir() {
        prune_tmp_in_dir(&pack_dir, expire, dry_run, verbose, out)?;
    }

    if let Ok(rd) = fs::read_dir(objects_dir) {
        for ent in rd.flatten() {
            let name = ent.file_name();
            let Some(s) = name.to_str() else { continue };
            if s.len() == 2 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
                let sub = ent.path();
                if sub.is_dir() {
                    prune_tmp_in_dir(&sub, expire, dry_run, verbose, out)?;
                }
            }
        }
    }
    Ok(())
}

fn prune_tmp_in_dir<W: Write>(
    dir: &Path,
    expire: ExpireSpec,
    dry_run: bool,
    verbose: bool,
    out: &mut W,
) -> Result<(), CliError> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Ok(());
    };
    let mut paths: Vec<PathBuf> = Vec::new();
    for ent in rd.flatten() {
        let name = ent.file_name();
        let Some(s) = name.to_str() else { continue };
        if s.starts_with("tmp_") {
            paths.push(ent.path());
        }
    }
    paths.sort();

    for path in paths {
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        let expired = meta
            .modified()
            .map(|t| expire.is_expired(t))
            .unwrap_or(true);
        if !expired {
            continue;
        }
        if dry_run || verbose {
            writeln!(out, "Removing stale temporary file {}", path.display())?;
        }
        if !dry_run {
            if meta.is_dir() {
                let _ = fs::remove_dir(&path);
            } else {
                let _ = fs::remove_file(&path);
            }
        }
    }
    Ok(())
}

/// Prunes unreachable OIDs from `.git/shallow`, removing the file if none remain (`t5304.22/.23`).
fn prune_shallow_file(
    repo: &Repo,
    reachable: &HashSet<ObjectId>,
    dry_run: bool,
) -> Result<(), CliError> {
    let mut shallow_paths = vec![repo.paths().common_dir().join("shallow")];
    let gd_shallow = repo.paths().git_dir().join("shallow");
    if gd_shallow != shallow_paths[0] {
        shallow_paths.push(gd_shallow);
    }

    for shallow_path in shallow_paths {
        if !shallow_path.is_file() {
            continue;
        }
        let Ok(content) = fs::read_to_string(&shallow_path) else {
            continue;
        };
        let mut orig_oids: Vec<ObjectId> = Vec::new();
        let mut kept_oids: Vec<ObjectId> = Vec::new();
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(oid) = ObjectId::from_hex(trimmed) {
                orig_oids.push(oid);
                if reachable.contains(&oid) {
                    kept_oids.push(oid);
                }
            }
        }
        if dry_run || kept_oids.len() == orig_oids.len() {
            continue;
        }
        if kept_oids.is_empty() {
            let _ = fs::remove_file(&shallow_path);
        } else {
            let mut buf = String::new();
            for oid in &kept_oids {
                buf.push_str(&oid.to_hex());
                buf.push('\n');
            }
            let tmp_path = shallow_path.with_extension("lock");
            fs::write(&tmp_path, buf.as_bytes())?;
            fs::rename(&tmp_path, &shallow_path)?;
        }
    }
    Ok(())
}

// ============================================================================
// `git repack`
// ============================================================================

struct RepackParams {
    all: bool,
    keep_unreachable: bool,
    unpack_unreachable: bool,
    unpack_expire: ExpireSpec,
    delete_redundant: bool,
    local_only: bool,
    no_update_server_info: bool,
    writer: PackWriterOptions,
}

fn cmd_repack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    repack_with_opts(opts, args)?;
    Ok(0)
}

pub(crate) fn repack_with_opts(
    opts: &GlobalOpts,
    args: &[String],
) -> Result<Vec<PathBuf>, CliError> {
    let mut all = false;
    let mut keep_unreachable = false; // -k
    let mut unpack_unreachable = false; // -A
    let mut unpack_expire = ExpireSpec::Never; // default for `-A`: loosen all unreachable
    let mut delete_redundant = false; // -d
    let mut local_only = false; // -l
    let mut no_update_server_info = false; // -n
    let mut quiet = false; // -q
    let mut writer = PackWriterOptions::default();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-a" => {
                all = true;
                i += 1;
            }
            "-A" => {
                all = true;
                unpack_unreachable = true;
                i += 1;
            }
            "-d" => {
                delete_redundant = true;
                i += 1;
            }
            "-k" | "--keep-unreachable" => {
                keep_unreachable = true;
                i += 1;
            }
            "-l" | "--local" => {
                local_only = true;
                i += 1;
            }
            "-b" | "--write-bitmap-index" | "--no-write-bitmap-index" | "-f" | "-F"
            | "--pack-kept-objects" | "--write-midx" => {
                i += 1;
            }
            "-q" | "--quiet" => {
                quiet = true;
                i += 1;
            }
            "-n" => {
                no_update_server_info = true;
                i += 1;
            }
            "--window" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--window' requires a value"))?;
                writer.window = v
                    .parse()
                    .map_err(|_| CliError::usage(format!("invalid --window '{}'", v)))?;
                i += 2;
            }
            "--depth" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--depth' requires a value"))?;
                writer.depth = v
                    .parse()
                    .map_err(|_| CliError::usage(format!("invalid --depth '{}'", v)))?;
                i += 2;
            }
            "--unpack-unreachable" => {
                unpack_unreachable = true;
                i += 1;
            }
            "-h" | "--help" => {
                println!("usage: git repack [<options>]");
                return Ok(Vec::new());
            }
            "--" => break,
            other if other.starts_with("--window=") => {
                let v = &other["--window=".len()..];
                writer.window = v
                    .parse()
                    .map_err(|_| CliError::usage(format!("invalid --window '{}'", v)))?;
                i += 1;
            }
            other if other.starts_with("--depth=") => {
                let v = &other["--depth=".len()..];
                writer.depth = v
                    .parse()
                    .map_err(|_| CliError::usage(format!("invalid --depth '{}'", v)))?;
                i += 1;
            }
            other if other.starts_with("--unpack-unreachable=") => {
                unpack_unreachable = true;
                unpack_expire = parse_expire_spec(&other["--unpack-unreachable=".len()..])?;
                i += 1;
            }
            other
                if other.starts_with("--window-memory=")
                    || other.starts_with("--max-pack-size=")
                    || other.starts_with("--keep-pack=")
                    || other.starts_with("--geometric=")
                    || other.starts_with("--threads=") =>
            {
                i += 1;
            }
            // Combined short flags like `-ad`, `-adf`, `-adb`, `-Ad`, `-adq`, `-adl`, `-adk`
            other
                if other.starts_with('-')
                    && !other.starts_with("--")
                    && other.len() > 2
                    && other[1..].bytes().all(|b| {
                        matches!(
                            b,
                            b'a' | b'A' | b'b' | b'd' | b'f' | b'F' | b'l' | b'q' | b'n' | b'k'
                        )
                    }) =>
            {
                for b in other[1..].bytes() {
                    match b {
                        b'a' => all = true,
                        b'A' => {
                            all = true;
                            unpack_unreachable = true;
                        }
                        b'd' => delete_redundant = true,
                        b'l' => local_only = true,
                        b'q' => quiet = true,
                        b'n' => no_update_server_info = true,
                        b'k' => keep_unreachable = true,
                        b'b' | b'f' | b'F' => {}
                        _ => unreachable!(),
                    }
                }
                i += 1;
            }
            other => return Err(CliError::usage(format!("unknown option: {}", other))),
        }
    }

    let _ = quiet;
    let repo = Repo::open(opts)?;

    if let Some(v) = repo
        .config()
        .get("pack.compression")
        .or_else(|| repo.config().get("core.compression"))
    {
        writer.compression_level = parse_compression_level(v.trim())?;
    }

    let params = RepackParams {
        all,
        keep_unreachable,
        unpack_unreachable,
        unpack_expire,
        delete_redundant,
        local_only,
        no_update_server_info,
        writer,
    };
    repack_repo(&repo, &params)
}

fn repack_repo(repo: &Repo, params: &RepackParams) -> Result<Vec<PathBuf>, CliError> {
    if ref_paranoia_enabled() {
        check_refs_paranoia(repo)?;
    }

    let odb = repo.odb();
    let roots = collect_maintenance_roots(repo, &[])?;
    let shallow = read_shallow_oids(repo);
    let mut reachable: HashSet<ObjectId> = HashSet::new();
    let mut path_hints = roots.index_hints;
    walk_reachable_with_hints(
        odb,
        &roots.primary,
        &shallow,
        true,
        &mut reachable,
        &mut path_hints,
    )?;
    walk_reachable_with_hints(
        odb,
        &roots.reflogs,
        &shallow,
        false,
        &mut reachable,
        &mut path_hints,
    )?;

    let existing_packs: Vec<PackFile> = odb.packs().to_vec();

    // Collect OIDs protected by `.keep` packs.
    let mut kept_oids: HashSet<ObjectId> = HashSet::new();
    for p in &existing_packs {
        if p.pack_path().with_extension("keep").exists() {
            let idx = p.index();
            for n in 0..idx.object_count() {
                kept_oids.insert(idx.id_at(n)?);
            }
        }
    }

    // Collect OIDs already present in any existing pack (for incremental repack).
    let mut already_packed: HashSet<ObjectId> = HashSet::new();
    if !params.all {
        for p in &existing_packs {
            let idx = p.index();
            for n in 0..idx.object_count() {
                already_packed.insert(idx.id_at(n)?);
            }
        }
    }

    let has_alternates = params.local_only && !odb.alternates().is_empty();
    let in_alternate = |id: &ObjectId| -> bool {
        if !has_alternates {
            return false;
        }
        odb.alternates()
            .iter()
            .any(|alt| alt.exists(id).unwrap_or(false))
    };

    // Determine target OID list to pack.
    let mut target_oids: Vec<ObjectId> = Vec::new();
    let mut target_set: HashSet<ObjectId> = HashSet::new();

    if params.all {
        for &id in &reachable {
            if !kept_oids.contains(&id) && !in_alternate(&id) && target_set.insert(id) {
                target_oids.push(id);
            }
        }
        if params.keep_unreachable {
            odb.loose().for_each_id(&mut |id| {
                if !kept_oids.contains(&id) && !in_alternate(&id) && target_set.insert(id) {
                    target_oids.push(id);
                }
                Ok(())
            })?;
            for pack in &existing_packs {
                if pack.pack_path().with_extension("keep").exists() {
                    continue;
                }
                let idx = pack.index();
                for n in 0..idx.object_count() {
                    let id = idx.id_at(n)?;
                    if !kept_oids.contains(&id) && !in_alternate(&id) && target_set.insert(id) {
                        target_oids.push(id);
                    }
                }
            }
        }
    } else {
        for &id in &reachable {
            if !already_packed.contains(&id) && !in_alternate(&id) && target_set.insert(id) {
                target_oids.push(id);
            }
        }
        if params.keep_unreachable {
            odb.loose().for_each_id(&mut |id| {
                if !already_packed.contains(&id) && !in_alternate(&id) && target_set.insert(id) {
                    target_oids.push(id);
                }
                Ok(())
            })?;
        }
    }

    // If `-A` with `-d` (without `-k`), loosen unreachable objects from non-kept packs about to
    // be deleted, preserving each source `.pack`'s mtime (`t7701.1/.3/.4`) and respecting
    // `--unpack-unreachable=<when>` + reachable-from-recent retention (`t6501`).
    if params.unpack_unreachable
        && params.delete_redundant
        && params.all
        && !params.keep_unreachable
        && params.unpack_expire != ExpireSpec::Always
    {
        loosen_unreachable_packed_objects(
            odb,
            &existing_packs,
            &reachable,
            &kept_oids,
            params.unpack_expire,
        )?;
    }

    let mut written: Vec<PathBuf> = Vec::new();
    let new_pack_canon: Option<PathBuf> = if !target_oids.is_empty() {
        let pack_dir = odb.objects_dir().join("pack");
        let mut writer = PackWriter::new(&pack_dir, params.writer.clone());
        for &id in &target_oids {
            let obj = odb
                .read(&id)?
                .ok_or_else(|| CliError::fatal(format!("unable to read object {}", id)))?;
            let hint = path_hints.get(&id).map(|v| v.as_slice());
            writer.add_with_path_hint(obj.kind(), id, obj.data(), hint)?;
        }
        let res = writer.finish()?;
        let canon = fs::canonicalize(&res.pack_path).unwrap_or_else(|_| res.pack_path.clone());
        written.push(res.pack_path);
        Some(canon)
    } else {
        None
    };

    if params.delete_redundant {
        if params.all {
            for old_pack in &existing_packs {
                let old_path = old_pack.pack_path();
                if old_path.with_extension("keep").exists() {
                    continue;
                }
                let old_canon =
                    fs::canonicalize(old_path).unwrap_or_else(|_| old_path.to_path_buf());
                if new_pack_canon.as_ref() == Some(&old_canon) {
                    continue;
                }
                for ext in ["idx", "bitmap", "rev", "mtimes"] {
                    let _ = fs::remove_file(old_path.with_extension(ext));
                }
                let _ = fs::remove_file(old_path);
            }
        }

        let mut covered: HashSet<ObjectId> = target_set;
        covered.extend(kept_oids.iter().copied());
        if !params.all {
            covered.extend(already_packed.iter().copied());
        }
        remove_loose_in_set(odb, &covered)?;
    }

    if !params.no_update_server_info {
        let should_update = repo
            .config()
            .get_bool("repack.updateserverinfo")
            .and_then(|r| r.ok())
            .unwrap_or(true);
        if should_update && repo.paths().git_dir().join("info/refs").is_file() {
            let _ = write_server_info(repo, false);
        }
    }

    adjust_shared_perm_repo(repo)?;
    Ok(written)
}

fn loosen_unreachable_packed_objects(
    odb: &Odb,
    existing_packs: &[PackFile],
    reachable: &HashSet<ObjectId>,
    kept_oids: &HashSet<ObjectId>,
    unpack_expire: ExpireSpec,
) -> Result<(), CliError> {
    let mut recent_retained: HashSet<ObjectId> = HashSet::new();
    if matches!(unpack_expire, ExpireSpec::Cutoff(_)) {
        recent_retained = reachable.clone();
        extend_reachable_from_recent(odb, unpack_expire, &mut recent_retained)?;
    }

    for pack in existing_packs {
        if pack.pack_path().with_extension("keep").exists() {
            continue;
        }
        let pack_mtime = fs::metadata(pack.pack_path())
            .ok()
            .and_then(|m| m.modified().ok());
        let pack_is_recent = pack_mtime
            .map(|t| unpack_expire.is_recent(t))
            .unwrap_or(true);

        let idx = pack.index();
        for n in 0..idx.object_count() {
            let oid = idx.id_at(n)?;
            if reachable.contains(&oid)
                || kept_oids.contains(&oid)
                || odb.loose().exists(&oid)
            {
                continue;
            }
            if !pack_is_recent && !recent_retained.contains(&oid) {
                continue;
            }
            if let Some(obj) = odb.read(&oid)? {
                odb.loose().write(obj.kind(), obj.data())?;
                if let Some(pm) = pack_mtime {
                    let loose_path = odb.loose().path_for(&oid);
                    let _ = set_file_mtime(&loose_path, pm);
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// `git prune`
// ============================================================================

fn cmd_prune(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    prune_with_io(opts, args, &mut out)?;
    out.flush()?;
    Ok(0)
}

pub(crate) fn prune_with_io<W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    out: &mut W,
) -> Result<(), CliError> {
    let mut dry_run = false;
    let mut verbose = false;
    let mut expire = ExpireSpec::Always;
    let mut extra_head_specs: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-n" | "--dry-run" => {
                dry_run = true;
                i += 1;
            }
            "-v" | "--verbose" => {
                verbose = true;
                i += 1;
            }
            "--progress" | "--no-progress" => {
                i += 1;
            }
            "--no-expire" => {
                expire = ExpireSpec::Never;
                i += 1;
            }
            "--expire" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option `--expire' requires a value"))?;
                expire = parse_expire_spec(v)?;
                i += 2;
            }
            "-h" | "--help" => {
                writeln!(
                    out,
                    "usage: git prune [-n] [-v] [--progress] [--expire <time>] [--] [<head>...]"
                )?;
                return Ok(());
            }
            "--" => {
                extra_head_specs.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with("--expire=") => {
                let v = &other["--expire=".len()..];
                expire = parse_expire_spec(v)?;
                i += 1;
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

    let repo = Repo::open(opts)?;
    let mut extra_heads: Vec<ObjectId> = Vec::with_capacity(extra_head_specs.len());
    for spec in &extra_head_specs {
        let oid = resolve_rev(&repo, spec)?;
        if !oid.is_null() {
            extra_heads.push(oid);
        }
    }

    prune_repo(&repo, expire, dry_run, verbose, &extra_heads, out)
}

fn prune_repo<W: Write>(
    repo: &Repo,
    expire: ExpireSpec,
    dry_run: bool,
    verbose: bool,
    extra_heads: &[ObjectId],
    out: &mut W,
) -> Result<(), CliError> {
    if ref_paranoia_enabled() {
        check_refs_paranoia(repo)?;
    }

    if expire == ExpireSpec::Never {
        return Ok(());
    }

    let roots = collect_maintenance_roots(repo, extra_heads)?;
    let shallow = read_shallow_oids(repo);
    let mut reachable: HashSet<ObjectId> = HashSet::new();
    let mut path_hints = HashMap::new();
    walk_reachable_with_hints(
        repo.odb(),
        &roots.primary,
        &shallow,
        false,
        &mut reachable,
        &mut path_hints,
    )?;
    walk_reachable_with_hints(
        repo.odb(),
        &roots.reflogs,
        &shallow,
        false,
        &mut reachable,
        &mut path_hints,
    )?;

    // Retain old objects reachable from recent (unexpired) loose or packed objects (`t5304.30`,
    // `t6501.9`).
    extend_reachable_from_recent(repo.odb(), expire, &mut reachable)?;

    let mut candidates: Vec<ObjectId> = Vec::new();
    repo.odb().loose().for_each_id(&mut |id| {
        if reachable.contains(&id) {
            return Ok(());
        }
        let path = repo.odb().loose().path_for(&id);
        let expired = fs::metadata(&path)
            .ok()
            .and_then(|m| m.modified().ok())
            .map(|t| expire.is_expired(t))
            .unwrap_or(true);
        if expired {
            candidates.push(id);
        }
        Ok(())
    })?;
    candidates.sort();

    if dry_run || verbose {
        for oid in &candidates {
            let kind_str = repo
                .odb()
                .read_header(oid)?
                .map(|(k, _)| k.as_str())
                .unwrap_or("unknown");
            writeln!(out, "{} {}", oid, kind_str)?;
        }
    }

    if !dry_run {
        let mut touched_dirs = HashSet::new();
        for id in &candidates {
            let path = repo.odb().loose().path_for(id);
            if repo.odb().loose().remove(id)? {
                if let Some(parent) = path.parent() {
                    touched_dirs.insert(parent.to_path_buf());
                }
            }
        }
        for dir in touched_dirs {
            let _ = fs::remove_dir(&dir);
        }
    }

    // Prune stale temporary files (`tmp_*`) in objects/, objects/<2hex>/, and objects/pack/.
    prune_stale_tmp_files(repo.object_dir(), expire, dry_run, verbose, out)?;

    // Prune unreachable entries from `.git/shallow` even when there are no loose objects.
    prune_shallow_file(repo, &reachable, dry_run)?;

    Ok(())
}

// ============================================================================
// `git prune-packed`
// ============================================================================

fn cmd_prune_packed(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    prune_packed_with_io(opts, args, &mut out)?;
    out.flush()?;
    Ok(0)
}

pub(crate) fn prune_packed_with_io<W: Write>(
    opts: &GlobalOpts,
    args: &[String],
    out: &mut W,
) -> Result<(), CliError> {
    let mut dry_run = false;
    let mut quiet = false;

    for arg in args {
        match arg.as_str() {
            "-n" | "--dry-run" => dry_run = true,
            "-q" | "--quiet" => quiet = true,
            "-h" | "--help" => {
                writeln!(out, "usage: git prune-packed [-n | --dry-run] [-q | --quiet]")?;
                return Ok(());
            }
            "--" => break,
            other => return Err(CliError::usage(format!("unknown option: {}", other))),
        }
    }
    let _ = quiet;
    let (loose, packed_oids) = match Repo::open(opts) {
        Ok(repo) => {
            let mut set: HashSet<ObjectId> = HashSet::new();
            for pack in repo.odb().packs() {
                let idx = pack.index();
                for n in 0..idx.object_count() {
                    set.insert(idx.id_at(n)?);
                }
            }
            (rgit_odb_pack::LooseStore::new(repo.odb().objects_dir().to_path_buf()), set)
        }
        Err(open_err) => {
            let mut no_chdir = opts.clone();
            no_chdir.chdirs.clear();
            let Ok((_paths, _cwd, obj_dir)) = Repo::open_paths_for_inspection(&no_chdir) else {
                return Err(open_err);
            };
            let store = crate::cmd::pack_idx::TolerantPackStore::open(&obj_dir)?;
            let mut set: HashSet<ObjectId> = HashSet::new();
            for pack in store.packs() {
                if pack.pack_file.is_some() {
                    for n in 0..pack.idx.object_count() {
                        set.insert(pack.idx.id_at(n)?);
                    }
                }
            }
            (rgit_odb_pack::LooseStore::new(obj_dir), set)
        }
    };
    if packed_oids.is_empty() {
        return Ok(());
    }

    let mut to_remove: Vec<ObjectId> = Vec::new();
    loose.for_each_id(&mut |id| {
        if packed_oids.contains(&id) {
            to_remove.push(id);
        }
        Ok(())
    })?;
    to_remove.sort();

    if dry_run {
        for oid in &to_remove {
            writeln!(out, "rm -f {}", loose.path_for(oid).display())?;
        }
    } else {
        let mut dirs = HashSet::new();
        for oid in &to_remove {
            let p = loose.path_for(oid);
            if loose.remove(oid)? {
                if let Some(parent) = p.parent() {
                    dirs.insert(parent.to_path_buf());
                }
            }
        }
        for d in dirs {
            let _ = fs::remove_dir(&d);
        }
    }
    Ok(())
}

// ============================================================================
// `git gc`
// ============================================================================

fn cmd_gc(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    gc_with_opts(opts, args)?;
    Ok(0)
}

pub(crate) fn gc_with_opts(opts: &GlobalOpts, args: &[String]) -> Result<(), CliError> {
    let mut auto = false;
    let mut aggressive = false;
    let mut quiet = false;
    let mut cli_prune_override = false;
    let mut prune_expire = ExpireSpec::two_weeks_ago();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--auto" => {
                auto = true;
                i += 1;
            }
            "--aggressive" => {
                aggressive = true;
                i += 1;
            }
            "-q" | "--quiet" => {
                quiet = true;
                i += 1;
            }
            "--no-prune" => {
                cli_prune_override = true;
                prune_expire = ExpireSpec::Never;
                i += 1;
            }
            "--prune" => {
                cli_prune_override = true;
                prune_expire = ExpireSpec::two_weeks_ago();
                i += 1;
            }
            "--force" | "--keep-largest-pack" | "--cruft" | "--no-cruft" => {
                i += 1;
            }
            "-h" | "--help" => {
                println!("usage: git gc [<options>]");
                return Ok(());
            }
            "--" => break,
            other if other.starts_with("--prune=") => {
                let spec = &other["--prune=".len()..];
                cli_prune_override = true;
                prune_expire = parse_expire_spec(spec)?;
                i += 1;
            }
            other if other.starts_with("--max-cruft-size=") => {
                i += 1;
            }
            other => return Err(CliError::usage(format!("unknown option: {}", other))),
        }
    }

    let _ = quiet;
    let repo = Repo::open(opts)?;

    // Validate `gc.pruneExpire` from config before `--auto` early exit when CLI did not override.
    if !cli_prune_override {
        if let Some(cfg_prune) = repo.config().get("gc.pruneexpire") {
            prune_expire = parse_expire_spec(&cfg_prune)?;
        }
    }

    if auto {
        let auto_threshold: usize = repo
            .config()
            .get("gc.auto")
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(6700);
        if auto_threshold == 0 {
            return Ok(());
        }
        let auto_pack_limit: usize = repo
            .config()
            .get("gc.autopacklimit")
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(50);

        let pack_count = repo.odb().packs().len();
        let mut loose_count = 0usize;
        repo.odb().loose().for_each_id(&mut |_| {
            loose_count += 1;
            Ok(())
        })?;
        let exceeds_packs = auto_pack_limit > 0 && pack_count >= auto_pack_limit;
        let exceeds_loose = loose_count >= auto_threshold;
        if !exceeds_packs && !exceeds_loose {
            return Ok(());
        }
    }

    // 1. Pack all refs with peeled tag OIDs.
    let pack_refs_opts = PackRefsOptions {
        all: true,
        prune: true,
        keep_unreachable: false,
    };
    repo.refs()
        .pack_refs_with_peeler(&pack_refs_opts, |oid| peel_tag_final(repo.odb(), oid))?;

    // 2. Clean orphaned `.idx` (+ companion) pack garbage (`t5304.21`).
    clean_pack_garbage(repo.object_dir());

    // 3. Repack all reachable objects, loosening unexpired unreachable packed objects when
    //    `prune_expire != Always` (matching upstream `git gc` -> `repack -d -l -A`).
    let mut writer = PackWriterOptions::default();
    if aggressive {
        writer.window = 250;
        writer.depth = 250;
    }
    if let Some(v) = repo
        .config()
        .get("pack.compression")
        .or_else(|| repo.config().get("core.compression"))
    {
        writer.compression_level = parse_compression_level(v.trim())?;
    }

    let (unpack_unreachable, unpack_expire) = match prune_expire {
        ExpireSpec::Always => (false, ExpireSpec::Always),
        ExpireSpec::Never => (true, ExpireSpec::Never),
        ExpireSpec::Cutoff(c) => (true, ExpireSpec::Cutoff(c)),
    };

    let repack_params = RepackParams {
        all: true,
        keep_unreachable: false,
        unpack_unreachable,
        unpack_expire,
        delete_redundant: true,
        local_only: true,
        no_update_server_info: false,
        writer,
    };
    let _ = repack_repo(&repo, &repack_params)?;

    // 4. Prune expired unreachable loose objects, stale `tmp_*`, and `.git/shallow` with a fresh
    //    `Repo` view reflecting the newly written packfiles.
    if prune_expire != ExpireSpec::Never {
        let fresh_repo = Repo::open(opts)?;
        let mut sink = io::sink();
        prune_repo(&fresh_repo, prune_expire, false, false, &[], &mut sink)?;
    }

    Ok(())
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli_util::set_file_mtime;
    use rgit_object::{Signature, Timestamp, TreeEntry};
    use rgit_refs_config::{RefName, RefStore, RepoPaths};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_temp_repo(tag: &str) -> (PathBuf, GlobalOpts) {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit_prune_repack_{}_{}_{}",
            tag,
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        let gd = dir.join(".git");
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
        let opts = GlobalOpts {
            git_dir: Some(gd),
            work_tree: Some(dir.clone()),
            ..Default::default()
        };
        (dir, opts)
    }

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    fn seed_commits(dir: &Path) -> (ObjectId, ObjectId, ObjectId) {
        let paths = RepoPaths::from_git_dir(dir.join(".git"), Some(dir.to_path_buf())).unwrap();
        let odb = Odb::open_repo(&paths).unwrap();
        let refs = RefStore::open(&paths).unwrap();
        let sig = Signature::new("Test", "test@example.com", Timestamp::new(1_700_000_000, 0));

        let b1 = odb
            .write(ObjectKind::Blob, &"hello world line\n".repeat(40).into_bytes())
            .unwrap();
        let mut t1 = Tree::new();
        t1.insert(TreeEntry::new(FileMode::Regular, b"a.txt".to_vec(), b1));
        let t1_oid = odb.write(ObjectKind::Tree, &t1.serialize()).unwrap();
        let c1 = Commit::new(t1_oid, vec![], sig.clone(), sig.clone(), vec![], "c1\n");
        let c1_oid = odb.write(ObjectKind::Commit, &c1.serialize()).unwrap();

        let b2 = odb
            .write(
                ObjectKind::Blob,
                &format!("{}extra tail\n", "hello world line\n".repeat(40)).into_bytes(),
            )
            .unwrap();
        let mut t2 = Tree::new();
        t2.insert(TreeEntry::new(FileMode::Regular, b"a.txt".to_vec(), b2));
        let t2_oid = odb.write(ObjectKind::Tree, &t2.serialize()).unwrap();
        let c2 = Commit::new(t2_oid, vec![c1_oid], sig.clone(), sig, vec![], "c2\n");
        let c2_oid = odb.write(ObjectKind::Commit, &c2.serialize()).unwrap();

        let main_ref = RefName::new("refs/heads/main").unwrap();
        refs.update(&main_ref, &c2_oid, None, None).unwrap();
        refs.set_symbolic(&RefName::new("HEAD").unwrap(), main_ref.as_str(), None)
            .unwrap();
        (c1_oid, c2_oid, b2)
    }

    #[test]
    fn expire_spec_parsing_supports_bare_units_and_errors() {
        assert_eq!(parse_expire_spec("now").unwrap(), ExpireSpec::Always);
        assert_eq!(parse_expire_spec("all").unwrap(), ExpireSpec::Always);
        assert_eq!(parse_expire_spec("never").unwrap(), ExpireSpec::Never);
        assert_eq!(parse_expire_spec("false").unwrap(), ExpireSpec::Never);
        assert!(matches!(
            parse_expire_spec("1.day").unwrap(),
            ExpireSpec::Cutoff(_)
        ));
        assert!(matches!(
            parse_expire_spec("12.hours.ago").unwrap(),
            ExpireSpec::Cutoff(_)
        ));
        let err = parse_expire_spec("nyah").unwrap_err();
        assert!(err.message.contains("malformed expiration"));
    }

    #[test]
    fn repack_prune_gc_and_stale_tmp_cleanup() {
        let (dir, opts) = make_temp_repo("repack_prune_gc");
        let (_c1, c2, _b2) = seed_commits(&dir);

        let repo = Repo::open(&opts).unwrap();
        let dangling_blob = repo.odb().write(ObjectKind::Blob, b"orphan data\n").unwrap();
        let old_tmp = dir.join(".git/objects/tmp_old.pack");
        let new_tmp = dir.join(".git/objects/tmp_new.pack");
        fs::write(&old_tmp, b"").unwrap();
        fs::write(&new_tmp, b"").unwrap();
        let two_days_ago = SystemTime::now() - Duration::from_secs(2 * 86_400);
        assert!(set_file_mtime(&old_tmp, two_days_ago));
        assert!(set_file_mtime(&repo.odb().loose().path_for(&dangling_blob), two_days_ago));

        let written = repack_with_opts(&opts, &s(&["-adb"])).unwrap();
        assert_eq!(written.len(), 1);
        assert!(written[0].exists());

        let mut prune_out = Vec::new();
        prune_with_io(&opts, &s(&["-v", "--expire", "1.day"]), &mut prune_out).unwrap();
        let prune_str = String::from_utf8(prune_out).unwrap();
        assert!(prune_str.contains(&dangling_blob.to_hex()));
        assert!(!old_tmp.exists());
        assert!(new_tmp.exists());

        let repo2 = Repo::open(&opts).unwrap();
        assert!(!repo2.odb().loose().exists(&dangling_blob));
        assert!(repo2.odb().exists(&c2).unwrap());

        gc_with_opts(&opts, &s(&["--prune=now"])).unwrap();
        assert!(!new_tmp.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_retains_old_objects_reachable_from_recent_and_prunes_shallow() {
        let (dir, opts) = make_temp_repo("recent_and_shallow");
        let _ = seed_commits(&dir);
        let repo = Repo::open(&opts).unwrap();

        let to_drop = repo.odb().write(ObjectKind::Blob, b"old-drop\n").unwrap();
        let to_save = repo.odb().write(ObjectKind::Blob, b"old-save\n").unwrap();
        let mut tree = Tree::new();
        tree.insert(TreeEntry::new(
            FileMode::Regular,
            b"file".to_vec(),
            to_save,
        ));
        let tree_oid = repo.odb().write(ObjectKind::Tree, &tree.serialize()).unwrap();

        let one_day_ago = SystemTime::now() - Duration::from_secs(86_400);
        assert!(set_file_mtime(&repo.odb().loose().path_for(&to_drop), one_day_ago));
        assert!(set_file_mtime(&repo.odb().loose().path_for(&to_save), one_day_ago));
        assert!(set_file_mtime(&repo.odb().loose().path_for(&tree_oid), one_day_ago));

        let sig = Signature::new("T", "t@e", Timestamp::new(1_700_000_000, 0));
        let commit = Commit::new(tree_oid, vec![], sig.clone(), sig, vec![], "recent\n");
        let commit_oid = repo.odb().write(ObjectKind::Commit, &commit.serialize()).unwrap();

        // Also create an unreachable `.git/shallow` entry.
        let shallow_path = dir.join(".git/shallow");
        fs::write(&shallow_path, format!("{}\n", to_drop.to_hex())).unwrap();

        let mut out = Vec::new();
        prune_with_io(&opts, &s(&["--expire=12.hours.ago"]), &mut out).unwrap();

        let repo2 = Repo::open(&opts).unwrap();
        assert!(repo2.odb().exists(&commit_oid).unwrap());
        assert!(repo2.odb().exists(&tree_oid).unwrap());
        assert!(repo2.odb().exists(&to_save).unwrap());
        assert!(!repo2.odb().exists(&to_drop).unwrap());
        assert!(!shallow_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn repack_unpack_unreachable_preserves_pack_mtime_and_respects_expiry() {
        let (dir, opts) = make_temp_repo("unpack_unreachable");
        let _ = seed_commits(&dir);

        let repo = Repo::open(&opts).unwrap();
        let unreach = repo
            .odb()
            .write(ObjectKind::Blob, b"unreachable-packed-blob\n")
            .unwrap();
        let mut pw = PackWriter::new(dir.join(".git/objects/pack"), PackWriterOptions::default());
        pw.add(ObjectKind::Blob, unreach, b"unreachable-packed-blob\n")
            .unwrap();
        let pack_res = pw.finish().unwrap();

        // Remove loose copy and backdate pack to 3 hours ago.
        let mut pp_out = Vec::new();
        prune_packed_with_io(&opts, &[], &mut pp_out).unwrap();
        assert!(!repo.odb().loose().exists(&unreach));

        let three_hours_ago = SystemTime::now() - Duration::from_secs(3 * 3600);
        assert!(set_file_mtime(&pack_res.pack_path, three_hours_ago));
        let expected_secs = fs::metadata(&pack_res.pack_path)
            .unwrap()
            .modified()
            .unwrap()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        // `-A -d` loosens the unreachable object with the old pack's exact mtime.
        repack_with_opts(&opts, &s(&["-A", "-d"])).unwrap();
        let repo2 = Repo::open(&opts).unwrap();
        let loose_path = repo2.odb().loose().path_for(&unreach);
        assert!(loose_path.is_file());
        let actual_secs = fs::metadata(&loose_path)
            .unwrap()
            .modified()
            .unwrap()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        assert_eq!(actual_secs, expected_secs);

        // `-adk` packs unreachable loose objects; `-ad` drops them.
        repack_with_opts(&opts, &s(&["-adk"])).unwrap();
        let repo3 = Repo::open(&opts).unwrap();
        assert!(!repo3.odb().loose().exists(&unreach));
        assert!(repo3.odb().exists(&unreach).unwrap());

        repack_with_opts(&opts, &s(&["-ad"])).unwrap();
        let repo4 = Repo::open(&opts).unwrap();
        assert!(!repo4.odb().exists(&unreach).unwrap());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ref_paranoia_rejects_bogus_and_missing_refs_but_allows_dangling_symref() {
        let (dir, opts) = make_temp_repo("ref_paranoia");
        let (_c1, c2, _b2) = seed_commits(&dir);

        // 1. Dangling symref is NOT corrupt.
        fs::write(
            dir.join(".git/refs/heads/dangling"),
            "ref: refs/heads/does-not-exist\n",
        )
        .unwrap();
        let repo = Repo::open(&opts).unwrap();
        assert!(check_refs_paranoia(&repo).is_ok());

        // 2. Bogus refname IS rejected.
        let bogus_path = dir.join(".git/refs/heads/bogus..name");
        fs::write(&bogus_path, format!("{}\n", c2.to_hex())).unwrap();
        assert!(check_refs_paranoia(&repo).is_err());
        let mut out = Vec::new();
        assert!(prune_with_io(&opts, &s(&["--expire=now"]), &mut out).is_err());
        assert!(repack_with_opts(&opts, &s(&["-adk"])).is_err());
        fs::remove_file(&bogus_path).unwrap();

        // 3. Ref pointing to a missing object IS rejected.
        let missing_oid = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let broken_path = dir.join(".git/refs/heads/broken");
        fs::write(&broken_path, format!("{}\n", missing_oid.to_hex())).unwrap();
        assert!(check_refs_paranoia(&repo).is_err());
        fs::remove_file(&broken_path).unwrap();

        assert!(check_refs_paranoia(&repo).is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn repack_rejects_corrupt_reachable_commit_without_deleting_pack() {
        let (dir, opts) = make_temp_repo("corrupt_reachable_repack");
        fs::write(
            dir.join(".git/config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tcompression = 0\n\
             [user]\n\tname = Test User\n\temail = test@example.com\n",
        )
        .unwrap();

        let paths = RepoPaths::from_git_dir(dir.join(".git"), Some(dir.clone())).unwrap();
        let odb = Odb::open_repo(&paths).unwrap();
        let refs = RefStore::open(&paths).unwrap();
        let sig = Signature::new("Test", "test@example.com", Timestamp::new(1_700_000_000, 0));

        let b1 = odb.write(ObjectKind::Blob, b"first\n").unwrap();
        let mut t1 = Tree::new();
        t1.insert(TreeEntry::new(FileMode::Regular, b"a.txt".to_vec(), b1));
        let t1_oid = odb.write(ObjectKind::Tree, &t1.serialize()).unwrap();
        let c1 = Commit::new(
            t1_oid,
            vec![],
            sig.clone(),
            sig.clone(),
            vec![],
            "first commit\n",
        );
        let c1_oid = odb.write(ObjectKind::Commit, &c1.serialize()).unwrap();

        let c2 = Commit::new(
            t1_oid,
            vec![c1_oid],
            sig.clone(),
            sig,
            vec![],
            "second commit\n",
        );
        let c2_oid = odb.write(ObjectKind::Commit, &c2.serialize()).unwrap();

        let main_ref = RefName::new("refs/heads/main").unwrap();
        refs.update(&main_ref, &c2_oid, None, None).unwrap();
        refs.set_symbolic(&RefName::new("HEAD").unwrap(), main_ref.as_str(), None)
            .unwrap();

        // Pack uncompressed with `--depth=0` so `c1` is stored independently of `c2` and we can
        // corrupt `c2`'s payload in place (`t6011`).
        let packs = repack_with_opts(&opts, &s(&["-a", "-f", "-d", "--depth=0"])).unwrap();
        assert_eq!(packs.len(), 1);
        let pack_path = &packs[0];
        let mut raw = fs::read(pack_path).unwrap();
        let needle = b"second commit";
        let pos = raw
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("uncompressed commit message in pack");
        raw[pos + 1] = b'o'; // "socond commit"
        fs::write(pack_path, &raw).unwrap();

        // Repack MUST fail and MUST NOT delete the original packfile.
        assert!(repack_with_opts(&opts, &s(&["-a", "-f", "-d"])).is_err());
        assert!(pack_path.exists());

        // First commit must remain readable from the preserved packfile.
        let repo2 = Repo::open(&opts).unwrap();
        let obj = repo2.odb().read(&c1_oid).unwrap().expect("first commit");
        assert_eq!(obj.kind(), ObjectKind::Commit);

        let _ = fs::remove_dir_all(&dir);
    }
}
