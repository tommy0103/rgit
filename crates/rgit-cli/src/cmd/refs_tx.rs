//! Dedicated transactional `git update-ref` engine:
//! - Strict `--stdin` line-mode and `-z` NUL-mode protocol parsers with upstream-exact error
//!   diagnostics and C-style quoting.
//! - Interactive transaction state machine (`start`, `prepare`, `commit`, `abort`) flushing
//!   `<cmd>: ok` immediately to stdout and holding locks across `prepare`.
//! - Bounded-FD lock pool (`RefLockGuard` closes lock file handles immediately after creating
//!   and writing `.lock` files so large transactions never exhaust `RLIMIT_NOFILE`).
//! - Full D/F conflict detection across loose refs, broken loose files, packed refs, symref
//!   indirection, non-empty directories, and in-transaction creates/deletes.
//! - Atomic loose + `packed-refs` commit/rollback reusing `refs_packed::PackedRefsLock`
//!   (`packed-refs.lock` + `O_EXCL` `packed-refs.new`) so concurrent readers never observe bogus
//!   intermediate values during deletes.

use crate::cli_util::{resolve_rev, should_log_ref, unquote_c_style, CliError, IdentResolver};
use crate::cmd::refs_packed::{self, PackedRefsLock};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::ObjectId;
use rgit_refs_config::RefName;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

const USAGE: &str = "usage: git update-ref [<options>] -d <refname> [<old-val>]\n\
    or: git update-ref [<options>]    <refname> <new-val> [<old-val>]\n\
    or: git update-ref [<options>] --stdin [-z]";

const MAX_SYMREF_DEPTH: usize = 32;

/// Controls reflog creation policy for a transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReflogCreateMode {
    /// Follow repository config (`core.logAllRefUpdates`) and existing reflog presence.
    Default,
    /// Force reflog creation (`--create-reflog`).
    ForceCreate,
    /// Suppress creating a new reflog (`--no-create-reflog`), even under
    /// `core.logAllRefUpdates=always`.
    NoCreate,
}

/// A single queued operation in a reference transaction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchOp {
    Update {
        refname: String,
        new_oid: ObjectId,
        old_oid: Option<ObjectId>,
        no_deref: bool,
    },
    Delete {
        refname: String,
        old_oid: Option<ObjectId>,
        no_deref: bool,
    },
    Verify {
        refname: String,
        old_oid: Option<ObjectId>,
        no_deref: bool,
    },
}

impl BatchOp {
    fn refname(&self) -> &str {
        match self {
            BatchOp::Update { refname, .. }
            | BatchOp::Delete { refname, .. }
            | BatchOp::Verify { refname, .. } => refname,
        }
    }

    fn no_deref(&self) -> bool {
        match self {
            BatchOp::Update { no_deref, .. }
            | BatchOp::Delete { no_deref, .. }
            | BatchOp::Verify { no_deref, .. } => *no_deref,
        }
    }

    fn old_oid(&self) -> Option<ObjectId> {
        match self {
            BatchOp::Update { old_oid, .. }
            | BatchOp::Delete { old_oid, .. }
            | BatchOp::Verify { old_oid, .. } => *old_oid,
        }
    }
}

/// Entry point for `git update-ref`.
pub fn cmd_update_ref(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut delete_mode = false;
    let mut no_deref = false;
    let mut reflog_mode = ReflogCreateMode::Default;
    let mut stdin_mode = false;
    let mut nul_mode = false;
    let mut reason: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    let mut end_opts = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if end_opts {
            positional.push(args[i].clone());
            i += 1;
            continue;
        }
        match arg {
            "--" => {
                end_opts = true;
                i += 1;
            }
            "-d" => {
                delete_mode = true;
                i += 1;
            }
            "--no-deref" => {
                no_deref = true;
                i += 1;
            }
            "--create-reflog" => {
                reflog_mode = ReflogCreateMode::ForceCreate;
                i += 1;
            }
            "--no-create-reflog" => {
                reflog_mode = ReflogCreateMode::NoCreate;
                i += 1;
            }
            "--stdin" => {
                stdin_mode = true;
                i += 1;
            }
            "-z" => {
                nul_mode = true;
                i += 1;
            }
            "-m" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '-m' requires a value"))?;
                reason = Some(val.clone());
                i += 2;
            }
            "-h" | "--help" => {
                println!("{}", USAGE);
                return Ok(0);
            }
            other if other.starts_with("-m") && other.len() > 2 => {
                reason = Some(other[2..].to_string());
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!(
                    "unknown option: {}\n{}",
                    other, USAGE
                )));
            }
            _ => {
                positional.push(args[i].clone());
                i += 1;
            }
        }
    }

    if nul_mode && !stdin_mode {
        return Err(CliError::usage(USAGE));
    }

    let repo = Repo::open(opts)?;

    if stdin_mode {
        if delete_mode || !positional.is_empty() {
            return Err(CliError::usage(USAGE));
        }
        let stdin = io::stdin();
        let mut reader = BufReader::new(stdin.lock());
        let stdout = io::stdout();
        let mut writer = stdout.lock();
        return run_update_ref_stream(
            &repo,
            &mut reader,
            &mut writer,
            no_deref,
            reflog_mode,
            nul_mode,
            reason.as_deref(),
        );
    }

    if delete_mode {
        if positional.is_empty() || positional.len() > 2 {
            return Err(CliError::usage(USAGE));
        }
        let refname = &positional[0];
        let old_oid = match positional.get(1) {
            Some(s) if !s.is_empty() => {
                let oid = parse_cli_oid(&repo, s)?;
                if oid.is_null() {
                    None
                } else {
                    Some(oid)
                }
            }
            _ => None,
        };
        let op = BatchOp::Delete {
            refname: refname.clone(),
            old_oid,
            no_deref,
        };
        execute_single_ref_op(&repo, refname, op, reflog_mode, reason.as_deref())?;
        return Ok(0);
    }

    if positional.len() < 2 || positional.len() > 3 {
        return Err(CliError::usage(USAGE));
    }

    let refname = &positional[0];
    let new_oid = parse_cli_oid(&repo, &positional[1])?;
    let old_oid = match positional.get(2) {
        Some(s) => Some(parse_cli_oid(&repo, s)?),
        None => None,
    };

    let op = if new_oid.is_null() {
        BatchOp::Delete {
            refname: refname.clone(),
            old_oid,
            no_deref,
        }
    } else {
        BatchOp::Update {
            refname: refname.clone(),
            new_oid,
            old_oid,
            no_deref,
        }
    };

    execute_single_ref_op(&repo, refname, op, reflog_mode, reason.as_deref())?;
    Ok(0)
}

fn execute_single_ref_op(
    repo: &Repo,
    raw_refname: &str,
    op: BatchOp,
    reflog_mode: ReflogCreateMode,
    reason: Option<&str>,
) -> Result<(), CliError> {
    let tx = PreparedTx::prepare(repo, &[op]).map_err(|e| {
        CliError::fatal(format!(
            "update_ref failed for ref '{}': {}",
            raw_refname, e.message
        ))
    })?;
    tx.commit(reflog_mode, reason).map_err(|e| {
        CliError::fatal(format!(
            "update_ref failed for ref '{}': {}",
            raw_refname, e.message
        ))
    })
}

fn parse_cli_oid(repo: &Repo, spec: &str) -> Result<ObjectId, CliError> {
    if spec.is_empty() || is_zero_hex(spec) {
        return Ok(ObjectId::null());
    }
    resolve_rev(repo, spec)
}

fn is_zero_hex(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b == b'0')
}

/// Returns `true` when `name` matches upstream Git's `is_pseudoref_syntax`:
/// non-empty, consisting solely of uppercase ASCII letters (`A`–`Z`) and `'_'`.
pub(crate) fn is_pseudoref_syntax(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|b| b.is_ascii_uppercase() || b == b'_')
}

/// Exact port of upstream Git's `refname_is_safe`:
/// - Any path under `refs/` with at least one non-empty component after `refs/`, no leading/trailing
///   `/`, no `//`, no NUL bytes, and no `.` or `..` path components (allowing broken refname
///   characters such as `refs/heads/broken...symref` so they can still be safely inspected or
///   deleted without escaping `.git/refs/`).
/// - Otherwise, only strict pseudoref syntax (`HEAD`, `ORIG_HEAD`, `SYMREF`, `PSEUDOREF`, etc.),
///   explicitly rejecting arbitrary files in `.git/` such as `my-private-file` and absolute paths.
pub(crate) fn refname_is_safe(name: &str) -> bool {
    if name.is_empty() || name.as_bytes().contains(&0) {
        return false;
    }
    if let Some(rest) = name.strip_prefix("refs/") {
        if rest.is_empty() || rest.ends_with('/') {
            return false;
        }
        for comp in rest.split('/') {
            if comp.is_empty() || comp == "." || comp == ".." {
                return false;
            }
        }
        return true;
    }
    is_pseudoref_syntax(name)
}

/// Validates a reference name for a queued transaction operation:
/// - `Delete` and `Verify` require `refname_is_safe` (allowing safe deletion of refs/symrefs with
///   broken refnames under `refs/` while refusing non-ref `.git/` files and path traversal).
/// - `Update` requires strict `check_refname_format(..., ALLOW_ONELEVEL)` AND, for any multi-level
///   name, `refname_is_safe` (preventing writes outside `.git/refs/`).
fn validate_op_refname(name: &str, op: &BatchOp) -> Result<(), CliError> {
    let ok = match op {
        BatchOp::Delete { .. } | BatchOp::Verify { .. } => refname_is_safe(name),
        BatchOp::Update { .. } => {
            crate::cmd::refs::validate_ref_format_cli(name, true, false)
                && (!name.contains('/') || refname_is_safe(name))
        }
    };
    if ok {
        Ok(())
    } else {
        Err(CliError::fatal(format!(
            "refusing to update ref with bad name '{}'",
            name
        )))
    }
}

/// Validates a refname parsed from `--stdin` / `--stdin -z` (`check_refname_format` with
/// `ALLOW_ONELEVEL`), emitting upstream's exact `fatal: invalid ref format: <refname>` diagnostic.
fn validate_stdin_refname(refname: &str) -> Result<(), CliError> {
    if crate::cmd::refs::validate_ref_format_cli(refname, true, false) {
        Ok(())
    } else {
        Err(CliError::fatal(format!("invalid ref format: {}", refname)))
    }
}

/// Summary of inspecting a single ref without dereferencing symrefs (shared with `cmd::merge`
/// for `branch -d`/`-m` handling of symrefs, `HEAD`, `-dash`, and broken refnames).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RefInspection {
    Missing,
    Direct(ObjectId),
    Symbolic(String),
    Packed(ObjectId),
    Broken,
}

/// Inspects `refname` across loose + `packed-refs` without dereferencing symbolic refs.
/// Caller must ensure `refname_is_safe(refname)` holds.
pub(crate) fn inspect_ref_no_deref(repo: &Repo, refname: &str) -> Result<RefInspection, CliError> {
    if !refname_is_safe(refname) {
        return Ok(RefInspection::Missing);
    }
    match inspect_loose_path(repo, refname)? {
        LooseState::Direct(oid) => Ok(RefInspection::Direct(oid)),
        LooseState::Symbolic(target) => Ok(RefInspection::Symbolic(target)),
        LooseState::Broken => Ok(RefInspection::Broken),
        LooseState::Missing | LooseState::EmptyDir | LooseState::NonEmptyDir(_) => {
            let packed = read_packed_map(repo)?;
            match lookup_packed(&packed, refname) {
                Some(oid) => Ok(RefInspection::Packed(oid)),
                None => Ok(RefInspection::Missing),
            }
        }
    }
}

fn should_log_ref_mode(repo: &Repo, refname: &str, mode: ReflogCreateMode) -> bool {
    match mode {
        ReflogCreateMode::ForceCreate => true,
        ReflogCreateMode::NoCreate => repo.refs().reflog_exists(refname),
        ReflogCreateMode::Default => should_log_ref(repo, refname, false),
    }
}

// ============================================================================
// Loose filesystem inspection & bounded-FD lock guard
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
enum LooseState {
    Missing,
    Direct(ObjectId),
    Symbolic(String),
    Broken,
    EmptyDir,
    NonEmptyDir(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TargetState {
    Missing,
    MissingWithEmptyDir,
    MissingWithNonEmptyDir(String),
    Direct(ObjectId),
    SymbolicNoDeref(String),
    Packed(ObjectId),
    PackedWithEmptyDir(ObjectId),
    PackedWithNonEmptyDir(ObjectId, String),
    Broken,
}

fn ref_base_dir(repo: &Repo, refname: &str) -> PathBuf {
    if RefName::is_per_worktree(refname) {
        repo.paths().git_dir().to_path_buf()
    } else {
        repo.paths().common_dir().to_path_buf()
    }
}

fn display_repo_path(repo: &Repo, path: &Path) -> String {
    if let Ok(rel) = path.strip_prefix(repo.cwd()) {
        let s = rel.to_string_lossy();
        if !s.is_empty() {
            return s.into_owned();
        }
    }
    if let (Ok(canon_p), Ok(canon_cwd)) = (fs::canonicalize(path), fs::canonicalize(repo.cwd())) {
        if let Ok(rel) = canon_p.strip_prefix(&canon_cwd) {
            let s = rel.to_string_lossy();
            if !s.is_empty() {
                return s.into_owned();
            }
        }
    }
    path.to_string_lossy().into_owned()
}

/// Returns `true` iff `dir` is a directory containing no files/symlinks/lockfiles at any depth
/// (only empty subdirectories).
pub(crate) fn is_dir_recursively_empty(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for ent in rd {
        let Ok(ent) = ent else {
            return false;
        };
        let Ok(ft) = ent.file_type() else {
            return false;
        };
        if ft.is_dir() {
            if !is_dir_recursively_empty(&ent.path()) {
                return false;
            }
        } else {
            return false;
        }
    }
    true
}

/// Removes a recursively-empty directory tree rooted at `dir`.
fn remove_empty_dir_tree(dir: &Path) -> io::Result<()> {
    let rd = match fs::read_dir(dir) {
        Ok(r) => r,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    for ent in rd {
        let ent = ent?;
        let p = ent.path();
        if ent.file_type()?.is_dir() {
            remove_empty_dir_tree(&p)?;
        }
    }
    match fs::remove_dir(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn inspect_loose_path(repo: &Repo, refname: &str) -> Result<LooseState, CliError> {
    let path = ref_base_dir(repo, refname).join(refname);
    let meta = match fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(e)
            if e.kind() == io::ErrorKind::NotFound
                || e.kind() == io::ErrorKind::NotADirectory
                || e.raw_os_error() == Some(20) =>
        {
            return Ok(LooseState::Missing);
        }
        Err(e) => return Err(CliError::from(e)),
    };

    if meta.is_dir() {
        if is_dir_recursively_empty(&path) {
            return Ok(LooseState::EmptyDir);
        } else {
            return Ok(LooseState::NonEmptyDir(display_repo_path(repo, &path)));
        }
    }

    let bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(LooseState::Missing),
        Err(e) => return Err(CliError::from(e)),
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return Ok(LooseState::Broken);
    };
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("ref:") {
        let target = rest.trim();
        if target.is_empty() {
            return Ok(LooseState::Broken);
        }
        return Ok(LooseState::Symbolic(target.to_string()));
    }
    if trimmed.len() == 40 {
        if let Ok(oid) = ObjectId::from_hex(trimmed) {
            return Ok(LooseState::Direct(oid));
        }
    }
    Ok(LooseState::Broken)
}

fn read_packed_map(repo: &Repo) -> Result<BTreeMap<String, (ObjectId, Option<ObjectId>)>, CliError> {
    let entries = refs_packed::read_packed_refs_strict(repo)?;
    Ok(entries
        .into_iter()
        .map(|e| (e.name, (e.oid, e.peeled)))
        .collect())
}

fn lookup_packed(
    packed: &BTreeMap<String, (ObjectId, Option<ObjectId>)>,
    refname: &str,
) -> Option<ObjectId> {
    if !RefName::is_per_worktree(refname) && refname.starts_with("refs/") {
        packed.get(refname).map(|(oid, _)| *oid)
    } else {
        None
    }
}

/// Resolves a ref for transaction preparation, returning `(target_ref, sym_chain, target_state)`.
fn resolve_ref_for_tx(
    repo: &Repo,
    packed: &BTreeMap<String, (ObjectId, Option<ObjectId>)>,
    orig_ref: &str,
    no_deref: bool,
) -> Result<(String, Vec<String>, TargetState), CliError> {
    if no_deref {
        let loose = inspect_loose_path(repo, orig_ref)?;
        let state = match loose {
            LooseState::Direct(oid) => TargetState::Direct(oid),
            LooseState::Symbolic(next) => TargetState::SymbolicNoDeref(next),
            LooseState::Broken => TargetState::Broken,
            LooseState::EmptyDir => match lookup_packed(packed, orig_ref) {
                Some(oid) => TargetState::PackedWithEmptyDir(oid),
                None => TargetState::MissingWithEmptyDir,
            },
            LooseState::NonEmptyDir(disp) => match lookup_packed(packed, orig_ref) {
                Some(oid) => TargetState::PackedWithNonEmptyDir(oid, disp),
                None => TargetState::MissingWithNonEmptyDir(disp),
            },
            LooseState::Missing => match lookup_packed(packed, orig_ref) {
                Some(oid) => TargetState::Packed(oid),
                None => TargetState::Missing,
            },
        };
        return Ok((orig_ref.to_string(), Vec::new(), state));
    }

    let mut cur = orig_ref.to_string();
    let mut chain = Vec::new();
    for _ in 0..MAX_SYMREF_DEPTH {
        let loose = inspect_loose_path(repo, &cur)?;
        match loose {
            LooseState::Symbolic(next) => {
                if !refname_is_safe(&next) {
                    return Err(CliError::fatal(format!(
                        "refusing to update ref with bad name '{}'",
                        next
                    )));
                }
                chain.push(cur);
                cur = next;
            }
            LooseState::Direct(oid) => {
                return Ok((cur, chain, TargetState::Direct(oid)));
            }
            LooseState::Broken => {
                return Ok((cur, chain, TargetState::Broken));
            }
            LooseState::EmptyDir => {
                let state = match lookup_packed(packed, &cur) {
                    Some(oid) => TargetState::PackedWithEmptyDir(oid),
                    None => TargetState::MissingWithEmptyDir,
                };
                return Ok((cur, chain, state));
            }
            LooseState::NonEmptyDir(disp) => {
                let state = match lookup_packed(packed, &cur) {
                    Some(oid) => TargetState::PackedWithNonEmptyDir(oid, disp),
                    None => TargetState::MissingWithNonEmptyDir(disp),
                };
                return Ok((cur, chain, state));
            }
            LooseState::Missing => {
                let state = match lookup_packed(packed, &cur) {
                    Some(oid) => TargetState::Packed(oid),
                    None => TargetState::Missing,
                };
                return Ok((cur, chain, state));
            }
        }
    }

    Err(CliError::fatal(format!(
        "cannot lock ref '{}': unable to resolve reference '{}': symbolic ref loop",
        orig_ref, cur
    )))
}

/// Resolves a symbolic ref chain to an `ObjectId` without modifying anything (used for `--no-deref`
/// old-value verification when the ref itself is a symref).
fn resolve_symref_oid_best_effort(
    repo: &Repo,
    packed: &BTreeMap<String, (ObjectId, Option<ObjectId>)>,
    start_target: &str,
) -> Result<Option<ObjectId>, CliError> {
    let mut cur = start_target.to_string();
    for _ in 0..MAX_SYMREF_DEPTH {
        if !refname_is_safe(&cur) {
            return Ok(None);
        }
        match inspect_loose_path(repo, &cur)? {
            LooseState::Symbolic(next) => cur = next,
            LooseState::Direct(oid) => return Ok(Some(oid)),
            LooseState::Broken => return Ok(None),
            LooseState::EmptyDir | LooseState::NonEmptyDir(_) | LooseState::Missing => {
                return Ok(lookup_packed(packed, &cur));
            }
        }
    }
    Ok(None)
}

fn append_lock_suffix(path: &Path) -> PathBuf {
    let mut os: OsString = path.as_os_str().to_os_string();
    os.push(".lock");
    PathBuf::from(os)
}

/// Returns the highest directory that `prune_empty_parents_until` must NOT remove when deleting
/// or rolling back `target`. Matches upstream git's `try_remove_empty_parents`: preserves
/// `<gitdir>/refs` and top-level ref namespaces `<gitdir>/refs/<ns>` (e.g. `refs/heads`,
/// `refs/tags`, `refs/remotes`), while pruning deeper empty directories under them.
fn ref_prune_stop_dir(base: &Path, target: &str) -> PathBuf {
    if let Some(rest) = target.strip_prefix("refs/") {
        if let Some(slash) = rest.find('/') {
            return base.join("refs").join(&rest[..slash]);
        }
        return base.join("refs");
    }
    base.to_path_buf()
}

/// Bounded-FD lockfile guard: closes the OS file descriptor immediately after creating/writing
/// `<ref>.lock`, while keeping the `.lock` path on disk until `commit` or `rollback`/`Drop`.
struct RefLockGuard {
    target_path: PathBuf,
    lock_path: PathBuf,
    stop_dir: PathBuf,
    committed: bool,
}

impl RefLockGuard {
    fn acquire_update(
        orig_ref: &str,
        target_path: PathBuf,
        stop_dir: PathBuf,
        new_oid: &ObjectId,
    ) -> Result<Self, CliError> {
        let lock_path = append_lock_suffix(&target_path);
        if let Some(parent) = lock_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    CliError::fatal(format!("cannot lock ref '{}': {}", orig_ref, e))
                })?;
            }
        }
        let mut file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                return Err(CliError::fatal(format!(
                    "cannot lock ref '{}': Unable to create '{}': File exists.",
                    orig_ref,
                    lock_path.display()
                )));
            }
            Err(e) => {
                return Err(CliError::fatal(format!(
                    "cannot lock ref '{}': Unable to create '{}': {}",
                    orig_ref,
                    lock_path.display(),
                    e
                )));
            }
        };
        let payload = format!("{}\n", new_oid.to_hex());
        if let Err(e) = file.write_all(payload.as_bytes()).and_then(|()| file.flush()) {
            drop(file);
            let _ = fs::remove_file(&lock_path);
            refs_packed::prune_empty_parents_until(&target_path, &stop_dir);
            return Err(CliError::from(e));
        }
        // Immediately drop `file` to close the FD!
        drop(file);
        Ok(RefLockGuard {
            target_path,
            lock_path,
            stop_dir,
            committed: false,
        })
    }

    fn acquire_delete(
        orig_ref: &str,
        target_path: PathBuf,
        stop_dir: PathBuf,
    ) -> Result<Option<Self>, CliError> {
        // If parent directory does not exist (e.g. deleting a packed-only ref), do NOT create
        // empty directories under `refs/` (`t1400.191`).
        let parent_exists = target_path
            .parent()
            .map(|p| p.is_dir())
            .unwrap_or(true);
        if !parent_exists {
            return Ok(None);
        }
        let lock_path = append_lock_suffix(&target_path);
        let file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                return Err(CliError::fatal(format!(
                    "cannot lock ref '{}': Unable to create '{}': File exists.",
                    orig_ref,
                    lock_path.display()
                )));
            }
            Err(e) => {
                return Err(CliError::fatal(format!(
                    "cannot lock ref '{}': Unable to create '{}': {}",
                    orig_ref,
                    lock_path.display(),
                    e
                )));
            }
        };
        // Immediately close FD while keeping `.lock` file on disk.
        drop(file);
        Ok(Some(RefLockGuard {
            target_path,
            lock_path,
            stop_dir,
            committed: false,
        }))
    }

    fn commit_update(mut self) -> Result<(), CliError> {
        // If an empty directory tree sits at `target_path` (e.g. `t1404.13`–`.15`), remove it
        // right before atomically renaming `.lock` into place.
        if let Ok(meta) = fs::symlink_metadata(&self.target_path) {
            if meta.is_dir() && is_dir_recursively_empty(&self.target_path) {
                remove_empty_dir_tree(&self.target_path)?;
            }
        }
        if let Err(e) = fs::rename(&self.lock_path, &self.target_path) {
            let _ = fs::remove_file(&self.lock_path);
            refs_packed::prune_empty_parents_until(&self.target_path, &self.stop_dir);
            return Err(CliError::from(e));
        }
        self.committed = true;
        Ok(())
    }

    fn commit_delete(mut self) -> Result<(), CliError> {
        match fs::symlink_metadata(&self.target_path) {
            Ok(meta) if meta.is_dir() => {
                if is_dir_recursively_empty(&self.target_path) {
                    let _ = remove_empty_dir_tree(&self.target_path);
                }
            }
            Ok(_) => {
                if let Err(e) = fs::remove_file(&self.target_path) {
                    if e.kind() != io::ErrorKind::NotFound {
                        return Err(CliError::from(e));
                    }
                }
            }
            Err(_) => {}
        }
        let _ = fs::remove_file(&self.lock_path);
        refs_packed::prune_empty_parents_until(&self.target_path, &self.stop_dir);
        self.committed = true;
        Ok(())
    }

    fn rollback(mut self) {
        let _ = fs::remove_file(&self.lock_path);
        refs_packed::prune_empty_parents_until(&self.target_path, &self.stop_dir);
        self.committed = true;
    }
}

impl Drop for RefLockGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.lock_path);
            refs_packed::prune_empty_parents_until(&self.target_path, &self.stop_dir);
        }
    }
}

// ============================================================================
// Prepared Reference Transaction (`PreparedTx`)
// ============================================================================

struct ResolvedOp {
    op: BatchOp,
    target: String,
    sym_chain: Vec<String>,
    prev_oid: Option<ObjectId>,
    existed_loose: bool,
    existed_packed: bool,
}

/// A prepared reference transaction holding all ref locks (with bounded O(1) open FDs) and, when
/// deleting packed refs, a staged `PackedRefsLock` ready for atomic commit.
pub struct PreparedTx<'a> {
    repo: &'a Repo,
    ops: Vec<ResolvedOp>,
    locks: BTreeMap<String, RefLockGuard>,
    packed_lock: Option<PackedRefsLock>,
    head_symref_target: Option<String>,
}

/// Checks if any strict ancestor prefix of `refname` exists as a regular file/symlink on disk
/// (catching 0-byte or broken files such as `.git/refs/heads/gu` in `t1400.7`).
fn find_blocking_ancestor_file(repo: &Repo, refname: &str) -> Option<String> {
    let base = ref_base_dir(repo, refname);
    let mut idx = 0usize;
    while let Some(rel) = refname[idx..].find('/') {
        let end = idx + rel;
        let prefix = &refname[..end];
        let p = base.join(prefix);
        if let Ok(meta) = fs::symlink_metadata(&p) {
            if !meta.is_dir() {
                return Some(prefix.to_string());
            }
        }
        idx = end + 1;
    }
    None
}

/// Checks `candidate` against a sorted set `existing` for strict D/F conflicts in O(depth + log N).
fn find_df_conflict_in_set(existing: &BTreeSet<String>, candidate: &str) -> Option<String> {
    // 1. Check ancestor prefixes of `candidate` (e.g. `refs/heads/a` when creating `refs/heads/a/b`).
    let mut idx = 0usize;
    while let Some(rel) = candidate[idx..].find('/') {
        let end = idx + rel;
        let prefix = &candidate[..end];
        if existing.contains(prefix) {
            return Some(prefix.to_string());
        }
        idx = end + 1;
    }

    // 2. Check descendants of `candidate` (e.g. `refs/heads/a/b` when creating `refs/heads/a`).
    let child_prefix = format!("{}/", candidate);
    if let Some(first) = existing.range(child_prefix.clone()..).next() {
        if first.starts_with(&child_prefix) {
            return Some(first.clone());
        }
    }
    None
}

fn read_head_symref_target(repo: &Repo) -> Option<String> {
    match inspect_loose_path(repo, "HEAD").ok()? {
        LooseState::Symbolic(target) => Some(target),
        _ => None,
    }
}

impl<'a> PreparedTx<'a> {
    /// Validates all operations, checks duplicate targets, D/F conflicts, old-value preconditions,
    /// and object existence, then acquires all ref locks and stages `packed-refs.new` if needed.
    pub fn prepare(repo: &'a Repo, ops: &[BatchOp]) -> Result<Self, CliError> {
        let refs = repo.refs();
        let packed = read_packed_map(repo)?;
        let head_symref_target = read_head_symref_target(repo);

        // Phase 1: Resolve targets, validate refnames, detect duplicate targets & HEAD/symref conflicts.
        let mut resolved: Vec<(ResolvedOp, TargetState)> = Vec::with_capacity(ops.len());
        // Maps resolved target -> first `orig_ref` that targeted it (and whether via symref).
        let mut touched_by_target: BTreeMap<String, (String, bool)> = BTreeMap::new();
        let mut updating_targets: Vec<(String, String)> = Vec::new(); // (target, orig_ref)

        for op in ops {
            let orig_ref = op.refname();
            let no_deref = op.no_deref();
            validate_op_refname(orig_ref, op)?;
            let (target, sym_chain, target_state) =
                resolve_ref_for_tx(repo, &packed, orig_ref, no_deref)?;
            validate_op_refname(&target, op)?;

            let via_symref = !sym_chain.is_empty();
            if let Some((prev_orig, prev_via_sym)) = touched_by_target.get(&target) {
                if via_symref {
                    return Err(CliError::fatal(format!(
                        "multiple updates for '{}' (including one via symref '{}') are not allowed",
                        target, orig_ref
                    )));
                } else if *prev_via_sym {
                    return Err(CliError::fatal(format!(
                        "multiple updates for '{}' (including one via symref '{}') are not allowed",
                        target, prev_orig
                    )));
                } else {
                    return Err(CliError::fatal(format!(
                        "multiple updates for ref '{}' not allowed",
                        target
                    )));
                }
            }
            touched_by_target.insert(target.clone(), (orig_ref.to_string(), via_symref));

            let (prev_oid, existed_loose, existed_packed) = match &target_state {
                TargetState::Direct(oid) => (Some(*oid), true, lookup_packed(&packed, &target).is_some()),
                TargetState::SymbolicNoDeref(next) => {
                    let resolved_oid = resolve_symref_oid_best_effort(repo, &packed, next)?;
                    (resolved_oid, true, false)
                }
                TargetState::Packed(oid)
                | TargetState::PackedWithEmptyDir(oid)
                | TargetState::PackedWithNonEmptyDir(oid, _) => (Some(*oid), false, true),
                TargetState::Missing
                | TargetState::MissingWithEmptyDir
                | TargetState::MissingWithNonEmptyDir(_)
                | TargetState::Broken => (None, false, false),
            };

            if matches!(op, BatchOp::Update { .. }) {
                updating_targets.push((target.clone(), orig_ref.to_string()));
            }

            resolved.push((
                ResolvedOp {
                    op: op.clone(),
                    target,
                    sym_chain,
                    prev_oid,
                    existed_loose,
                    existed_packed,
                },
                target_state,
            ));
        }

        // Check `HEAD` + its referent duplicate update (`t1400.169`):
        // Updating both `HEAD` (e.g. via `--no-deref`) and `HEAD`'s symref referent in the same
        // transaction is forbidden.
        if let Some(ref head_ref) = head_symref_target {
            if touched_by_target.contains_key("HEAD") && touched_by_target.contains_key(head_ref) {
                return Err(CliError::fatal(format!(
                    "multiple updates for 'HEAD' (including one via its referent '{}') are not allowed",
                    head_ref
                )));
            }
        }

        // Phase 2: D/F conflict detection.
        if !updating_targets.is_empty() {
            // 2a. Pairwise D/F conflicts among refs being created/updated in this transaction (`t1404.10`).
            let mut sorted_updates: Vec<&str> =
                updating_targets.iter().map(|(t, _)| t.as_str()).collect();
            sorted_updates.sort_unstable();
            let mut seen_updates: BTreeSet<String> = BTreeSet::new();
            for &u in &sorted_updates {
                if let Some(conflict) = find_df_conflict_in_set(&seen_updates, u) {
                    return Err(CliError::fatal(format!(
                        "cannot process '{}' and '{}' at the same time",
                        conflict, u
                    )));
                }
                seen_updates.insert(u.to_string());
            }

            // 2b. D/F conflicts against existing loose + packed refs + broken ancestor files
            // (`t1404.2`–`.9`, `.18`–`.34`, `t1400.7`).
            let mut existing_refs: BTreeSet<String> = refs
                .list("")?
                .into_iter()
                .map(|e| e.name().as_str().to_string())
                .collect();
            for name in packed.keys() {
                existing_refs.insert(name.clone());
            }

            for (target, orig_ref) in &updating_targets {
                if let Some(conflict) = find_df_conflict_in_set(&existing_refs, target)
                    .or_else(|| find_blocking_ancestor_file(repo, target))
                {
                    return Err(CliError::fatal(format!(
                        "cannot lock ref '{}': '{}' exists; cannot create '{}'",
                        orig_ref, conflict, target
                    )));
                }
            }
        }

        // Phase 3: Old-value preconditions, broken refs, non-empty directories, and object existence.
        for (res, state) in &resolved {
            let orig_ref = res.op.refname();
            let target = &res.target;
            let no_deref = res.op.no_deref();
            let expected = res.op.old_oid();
            let is_update = matches!(res.op, BatchOp::Update { .. });

            match state {
                TargetState::Broken => {
                    return Err(CliError::fatal(format!(
                        "cannot lock ref '{}': unable to resolve reference '{}': reference broken",
                        orig_ref, target
                    )));
                }
                TargetState::MissingWithNonEmptyDir(display_path) => {
                    if let Some(exp) = expected {
                        if !exp.is_null() {
                            return Err(CliError::fatal(format!(
                                "cannot lock ref '{}': unable to resolve reference '{}'",
                                orig_ref, target
                            )));
                        }
                    }
                    if is_update {
                        return Err(CliError::fatal(format!(
                            "cannot lock ref '{}': there is a non-empty directory '{}' blocking reference '{}'",
                            orig_ref, display_path, target
                        )));
                    }
                }
                TargetState::Missing | TargetState::MissingWithEmptyDir => {
                    if let Some(exp) = expected {
                        if !exp.is_null() {
                            return Err(CliError::fatal(format!(
                                "cannot lock ref '{}': unable to resolve reference '{}'",
                                orig_ref, target
                            )));
                        }
                    }
                }
                TargetState::SymbolicNoDeref(_) => {
                    if let Some(exp) = expected {
                        if exp.is_null() {
                            // The symref itself already exists! (`t1404.45`)
                            return Err(CliError::fatal(format!(
                                "cannot lock ref '{}': reference already exists",
                                orig_ref
                            )));
                        }
                        match res.prev_oid {
                            Some(actual) if actual == exp => {}
                            Some(actual) => {
                                return Err(CliError::fatal(format!(
                                    "cannot lock ref '{}': is at {} but expected {}",
                                    orig_ref, actual, exp
                                )));
                            }
                            None => {
                                // Dangling symref under `--no-deref` (`t1404.43`)
                                return Err(CliError::fatal(format!(
                                    "cannot lock ref '{}': reference is missing but expected {}",
                                    orig_ref, exp
                                )));
                            }
                        }
                    }
                }
                TargetState::Direct(actual)
                | TargetState::Packed(actual)
                | TargetState::PackedWithEmptyDir(actual)
                | TargetState::PackedWithNonEmptyDir(actual, _) => {
                    if let Some(exp) = expected {
                        if exp.is_null() {
                            return Err(CliError::fatal(format!(
                                "cannot lock ref '{}': reference already exists",
                                orig_ref
                            )));
                        } else if *actual != exp {
                            return Err(CliError::fatal(format!(
                                "cannot lock ref '{}': is at {} but expected {}",
                                orig_ref, actual, exp
                            )));
                        }
                    }
                    if let TargetState::PackedWithNonEmptyDir(_, display_path) = state {
                        if is_update {
                            return Err(CliError::fatal(format!(
                                "cannot lock ref '{}': there is a non-empty directory '{}' blocking reference '{}'",
                                orig_ref, display_path, target
                            )));
                        }
                    }
                }
            }

            if let BatchOp::Update { new_oid, .. } = &res.op {
                if !repo.odb().exists(new_oid)? {
                    return Err(CliError::fatal(format!(
                        "trying to write ref '{}' with nonexistent object {}",
                        target, new_oid
                    )));
                }
            }
            let _ = no_deref;
        }

        // Phase 4: Acquire bounded-FD loose locks in deterministic sorted target order.
        let mut lock_plan: Vec<(String, String, Option<ObjectId>)> = Vec::new();
        for (res, _) in &resolved {
            match &res.op {
                BatchOp::Update { new_oid, .. } => {
                    lock_plan.push((res.target.clone(), res.op.refname().to_string(), Some(*new_oid)));
                }
                BatchOp::Delete { .. } => {
                    lock_plan.push((res.target.clone(), res.op.refname().to_string(), None));
                }
                BatchOp::Verify { .. } => {}
            }
        }
        lock_plan.sort_by(|a, b| a.0.cmp(&b.0));

        let mut locks: BTreeMap<String, RefLockGuard> = BTreeMap::new();
        for (target, orig_ref, maybe_new) in lock_plan {
            let base = ref_base_dir(repo, &target);
            let target_path = base.join(&target);
            let stop_dir = ref_prune_stop_dir(&base, &target);
            if let Some(new_oid) = maybe_new {
                let guard =
                    RefLockGuard::acquire_update(&orig_ref, target_path, stop_dir, &new_oid)?;
                locks.insert(target, guard);
            } else if let Some(guard) =
                RefLockGuard::acquire_delete(&orig_ref, target_path, stop_dir)?
            {
                locks.insert(target, guard);
            }
        }

        // Phase 5: If any Delete affects a ref present in `packed-refs`, acquire `packed-refs.lock`
        // and stage `packed-refs.new` (with O_EXCL) NOW during prepare, BEFORE touching any loose
        // ref! This prevents bogus intermediate values (`t1404.51`–`.53`).
        let packed_deletes: Vec<String> = resolved
            .iter()
            .filter(|(res, _)| {
                matches!(res.op, BatchOp::Delete { .. }) && res.existed_packed
            })
            .map(|(res, _)| res.target.clone())
            .collect();

        let packed_lock = if !packed_deletes.is_empty() {
            let mut plock = PackedRefsLock::acquire(repo)?;
            let display = refs_packed::display_packed_refs_path(repo);
            let current = plock.read_entries(&display)?;
            let mut map: BTreeMap<String, (ObjectId, Option<ObjectId>)> = current
                .into_iter()
                .map(|e| (e.name, (e.oid, e.peeled)))
                .collect();
            let mut changed = false;
            for name in &packed_deletes {
                if map.remove(name).is_some() {
                    changed = true;
                }
            }
            if changed {
                plock.stage_write(&map)?;
                Some(plock)
            } else {
                plock.rollback();
                None
            }
        } else {
            None
        };

        Ok(PreparedTx {
            repo,
            ops: resolved.into_iter().map(|(r, _)| r).collect(),
            locks,
            packed_lock,
            head_symref_target,
        })
    }

    /// Atomically commits the prepared transaction and records reflogs.
    pub fn commit(
        mut self,
        reflog_mode: ReflogCreateMode,
        reason: Option<&str>,
    ) -> Result<(), CliError> {
        let refs = self.repo.refs();
        let who = IdentResolver::new(self.repo.config())
            .resolve_committer(None)
            .ok();
        let msg = reason.unwrap_or("");

        // Step 1: Commit `packed-refs` rewrite FIRST (while loose refs are still intact so no
        // concurrent reader ever observes an older packed value).
        if let Some(plock) = self.packed_lock.take() {
            plock.commit()?;
        }

        // Step 2: Commit deletes (unlink loose refs, delete reflogs, prune empty parent dirs,
        // and append HEAD reflog entry if deleting HEAD's target branch).
        for res in &self.ops {
            if let BatchOp::Delete { .. } = &res.op {
                let target = &res.target;
                if let Some(guard) = self.locks.remove(target) {
                    guard.commit_delete()?;
                } else {
                    let base = ref_base_dir(self.repo, target);
                    let target_path = base.join(target);
                    let stop_dir = ref_prune_stop_dir(&base, target);
                    if let Ok(meta) = fs::symlink_metadata(&target_path) {
                        if meta.is_dir() && is_dir_recursively_empty(&target_path) {
                            let _ = remove_empty_dir_tree(&target_path);
                        } else if !meta.is_dir() {
                            let _ = fs::remove_file(&target_path);
                        }
                        refs_packed::prune_empty_parents_until(&target_path, &stop_dir);
                    }
                }

                // Remove the deleted ref's own reflog (and empty parent dirs under `logs/`).
                let _ = refs.delete_reflog(target);

                // If `HEAD` is attached to `target` (either deleted directly or via `HEAD`),
                // record the deletion in `HEAD`'s reflog (`t1400.12`–`.13`).
                let head_points_here = self.head_symref_target.as_deref() == Some(target.as_str())
                    || res.sym_chain.iter().any(|s| s == "HEAD");
                if head_points_here && (res.existed_loose || res.existed_packed) {
                    if let Some(ref sig) = who {
                        if should_log_ref_mode(self.repo, "HEAD", reflog_mode) {
                            let old_oid = res.prev_oid.unwrap_or_else(ObjectId::null);
                            let _ = refs.append_reflog(
                                "HEAD",
                                &old_oid,
                                &ObjectId::null(),
                                sig,
                                msg,
                            );
                        }
                    }
                }
            }
        }

        // Step 3: Commit updates (atomic rename of `.lock` -> target, preserving up-to-date
        // packed refs on no-op updates, and recording reflogs).
        for res in &self.ops {
            if let BatchOp::Update { new_oid, .. } = &res.op {
                let target = &res.target;
                let old_oid = res.prev_oid.unwrap_or_else(ObjectId::null);

                if let Some(ref sig) = who {
                    if should_log_ref_mode(self.repo, target, reflog_mode) {
                        let _ = refs.append_reflog(target, &old_oid, new_oid, sig, msg);
                    }
                    let mut logged_head = target == "HEAD";
                    for sym in &res.sym_chain {
                        if sym == "HEAD" {
                            logged_head = true;
                        }
                        if should_log_ref_mode(self.repo, sym, reflog_mode) {
                            let _ = refs.append_reflog(sym, &old_oid, new_oid, sig, msg);
                        }
                    }
                    // Also log `HEAD` if `HEAD` is a symref pointing to `target` and wasn't
                    // already logged via `sym_chain`.
                    if !logged_head
                        && self.head_symref_target.as_deref() == Some(target.as_str())
                        && should_log_ref_mode(self.repo, "HEAD", reflog_mode)
                    {
                        let _ = refs.append_reflog("HEAD", &old_oid, new_oid, sig, msg);
                    }
                }

                // Preserve packed-only up-to-date ref without creating a redundant loose file
                // (`t3210.13`), unless an empty directory sits at `target_path`.
                let base = ref_base_dir(self.repo, target);
                let target_path = base.join(target);
                let preserve_packed = !res.existed_loose
                    && res.existed_packed
                    && target_path.symlink_metadata().is_err()
                    && !old_oid.is_null()
                    && old_oid == *new_oid;

                if preserve_packed {
                    if let Some(guard) = self.locks.remove(target) {
                        guard.rollback();
                    }
                } else if let Some(guard) = self.locks.remove(target) {
                    guard.commit_update()?;
                }
            }
        }

        Ok(())
    }

    /// Aborts the prepared transaction, releasing all lockfiles and staged `packed-refs.new`.
    pub fn abort(mut self) {
        if let Some(plock) = self.packed_lock.take() {
            plock.rollback();
        }
        let locks = std::mem::take(&mut self.locks);
        for (_, guard) in locks {
            guard.rollback();
        }
    }
}

// ============================================================================
// `--stdin` & `-z` Interactive Transaction State Machine and Parsers
// ============================================================================

enum TxState<'a> {
    ImplicitOpen,
    ExplicitOpen,
    Prepared(PreparedTx<'a>),
    Closed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ParsedCmd {
    Start,
    Prepare,
    Commit,
    Abort,
    OptionNoDeref,
    Update {
        refname: String,
        new_raw: String,
        old_raw: Option<String>,
        warn_empty_new: bool,
    },
    Create {
        refname: String,
        new_raw: String,
    },
    Delete {
        refname: String,
        old_raw: Option<String>,
    },
    Verify {
        refname: String,
        old_raw: Option<String>,
    },
}

/// Executes `--stdin` (line-delimited or `-z` NUL-delimited) against arbitrary `BufRead` / `Write`
/// streams.
pub fn run_update_ref_stream<R: BufRead, W: Write>(
    repo: &Repo,
    reader: &mut R,
    writer: &mut W,
    initial_no_deref: bool,
    reflog_mode: ReflogCreateMode,
    nul_mode: bool,
    reason: Option<&str>,
) -> Result<i32, CliError> {
    let mut cur_no_deref = initial_no_deref;
    let mut pending_ops: Vec<BatchOp> = Vec::new();
    let mut state: TxState<'_> = TxState::ImplicitOpen;

    loop {
        let next_cmd = if nul_mode {
            read_next_nul_command(reader)?
        } else {
            read_next_line_command(reader)?
        };
        let Some(cmd) = next_cmd else {
            break;
        };

        match cmd {
            ParsedCmd::Start => match state {
                TxState::ImplicitOpen => {
                    state = TxState::ExplicitOpen;
                    writeln!(writer, "start: ok")?;
                    writer.flush()?;
                }
                TxState::ExplicitOpen => {
                    return Err(CliError::fatal("cannot restart ongoing transaction"));
                }
                TxState::Prepared(tx) => {
                    tx.abort();
                    return Err(CliError::fatal("prepared transactions can only be closed"));
                }
                TxState::Closed => {
                    pending_ops.clear();
                    cur_no_deref = initial_no_deref;
                    state = TxState::ExplicitOpen;
                    writeln!(writer, "start: ok")?;
                    writer.flush()?;
                }
            },
            ParsedCmd::Prepare => match state {
                TxState::ImplicitOpen | TxState::ExplicitOpen => {
                    let tx = PreparedTx::prepare(repo, &pending_ops)?;
                    state = TxState::Prepared(tx);
                    writeln!(writer, "prepare: ok")?;
                    writer.flush()?;
                }
                TxState::Prepared(tx) => {
                    tx.abort();
                    return Err(CliError::fatal("prepared transactions can only be closed"));
                }
                TxState::Closed => {
                    return Err(CliError::fatal("transaction is closed"));
                }
            },
            ParsedCmd::Commit => match state {
                TxState::ImplicitOpen | TxState::ExplicitOpen => {
                    let tx = PreparedTx::prepare(repo, &pending_ops)?;
                    tx.commit(reflog_mode, reason)?;
                    pending_ops.clear();
                    state = TxState::Closed;
                    writeln!(writer, "commit: ok")?;
                    writer.flush()?;
                }
                TxState::Prepared(tx) => {
                    tx.commit(reflog_mode, reason)?;
                    pending_ops.clear();
                    state = TxState::Closed;
                    writeln!(writer, "commit: ok")?;
                    writer.flush()?;
                }
                TxState::Closed => {
                    return Err(CliError::fatal("transaction is closed"));
                }
            },
            ParsedCmd::Abort => match state {
                TxState::ImplicitOpen | TxState::ExplicitOpen => {
                    pending_ops.clear();
                    state = TxState::Closed;
                    writeln!(writer, "abort: ok")?;
                    writer.flush()?;
                }
                TxState::Prepared(tx) => {
                    tx.abort();
                    pending_ops.clear();
                    state = TxState::Closed;
                    writeln!(writer, "abort: ok")?;
                    writer.flush()?;
                }
                TxState::Closed => {
                    return Err(CliError::fatal("transaction is closed"));
                }
            },
            other => {
                match state {
                    TxState::ImplicitOpen | TxState::ExplicitOpen => {}
                    TxState::Prepared(tx) => {
                        tx.abort();
                        return Err(CliError::fatal("prepared transactions can only be closed"));
                    }
                    TxState::Closed => {
                        return Err(CliError::fatal("transaction is closed"));
                    }
                }
                match other {
                    ParsedCmd::OptionNoDeref => {
                        cur_no_deref = true;
                    }
                    ParsedCmd::Update {
                        refname,
                        new_raw,
                        old_raw,
                        warn_empty_new,
                    } => {
                        if warn_empty_new {
                            eprintln!(
                                "warning: update {}: missing <newvalue>, treating as zero",
                                refname
                            );
                        }
                        let new_oid = resolve_stdin_oid(
                            repo,
                            "update",
                            &refname,
                            "<newvalue>",
                            &new_raw,
                            true,
                        )?;
                        let old_oid = match old_raw {
                            Some(s) => Some(resolve_stdin_oid(
                                repo,
                                "update",
                                &refname,
                                "<oldvalue>",
                                &s,
                                true,
                            )?),
                            None => None,
                        };
                        if new_oid.is_null() {
                            pending_ops.push(BatchOp::Delete {
                                refname,
                                old_oid,
                                no_deref: cur_no_deref,
                            });
                        } else {
                            pending_ops.push(BatchOp::Update {
                                refname,
                                new_oid,
                                old_oid,
                                no_deref: cur_no_deref,
                            });
                        }
                    }
                    ParsedCmd::Create { refname, new_raw } => {
                        let new_oid = resolve_stdin_oid(
                            repo,
                            "create",
                            &refname,
                            "<newvalue>",
                            &new_raw,
                            false,
                        )?;
                        pending_ops.push(BatchOp::Update {
                            refname,
                            new_oid,
                            old_oid: Some(ObjectId::null()),
                            no_deref: cur_no_deref,
                        });
                    }
                    ParsedCmd::Delete { refname, old_raw } => {
                        let old_oid = match old_raw {
                            Some(s) => Some(resolve_stdin_oid(
                                repo,
                                "delete",
                                &refname,
                                "<oldvalue>",
                                &s,
                                false,
                            )?),
                            None => None,
                        };
                        pending_ops.push(BatchOp::Delete {
                            refname,
                            old_oid,
                            no_deref: cur_no_deref,
                        });
                    }
                    ParsedCmd::Verify { refname, old_raw } => {
                        let old_oid = match old_raw {
                            Some(s) => Some(resolve_stdin_oid(
                                repo,
                                "verify",
                                &refname,
                                "<oldvalue>",
                                &s,
                                true,
                            )?),
                            None => Some(ObjectId::null()),
                        };
                        pending_ops.push(BatchOp::Verify {
                            refname,
                            old_oid,
                            no_deref: cur_no_deref,
                        });
                    }
                    ParsedCmd::Start
                    | ParsedCmd::Prepare
                    | ParsedCmd::Commit
                    | ParsedCmd::Abort => unreachable!(),
                }
            }
        }
    }

    match state {
        TxState::ImplicitOpen => {
            if !pending_ops.is_empty() {
                let tx = PreparedTx::prepare(repo, &pending_ops)?;
                tx.commit(reflog_mode, reason)?;
            }
        }
        TxState::ExplicitOpen => {
            // Explicitly started transaction without `commit` aborts on EOF (`t1400.184`).
        }
        TxState::Prepared(tx) => {
            // Prepared transaction without `commit` aborts on EOF (`t1400.185`).
            tx.abort();
        }
        TxState::Closed => {}
    }

    Ok(0)
}

fn resolve_stdin_oid(
    repo: &Repo,
    cmd: &str,
    refname: &str,
    field: &str,
    raw: &str,
    allow_zero: bool,
) -> Result<ObjectId, CliError> {
    if raw.is_empty() || is_zero_hex(raw) {
        if allow_zero {
            return Ok(ObjectId::null());
        }
        return Err(CliError::fatal(format!("{} {}: zero {}", cmd, refname, field)));
    }
    resolve_rev(repo, raw)
        .map_err(|_| CliError::fatal(format!("{} {}: invalid {}: {}", cmd, refname, field, raw)))
}

// ----------------------------------------------------------------------------
// Line-mode parser (`--stdin`)
// ----------------------------------------------------------------------------

fn read_next_line_command<R: BufRead>(reader: &mut R) -> Result<Option<ParsedCmd>, CliError> {
    let mut raw = String::new();
    let n = reader.read_line(&mut raw)?;
    if n == 0 {
        return Ok(None);
    }
    let line = raw.strip_suffix('\n').unwrap_or(&raw);
    parse_line_command(line).map(Some)
}

fn parse_line_command(line: &str) -> Result<ParsedCmd, CliError> {
    if line.is_empty() {
        return Err(CliError::fatal("empty command in input"));
    }
    if line.as_bytes()[0].is_ascii_whitespace() {
        return Err(CliError::fatal(format!(
            "whitespace before command: {}",
            line
        )));
    }

    match line {
        "start" => return Ok(ParsedCmd::Start),
        "prepare" => return Ok(ParsedCmd::Prepare),
        "commit" => return Ok(ParsedCmd::Commit),
        "abort" => return Ok(ParsedCmd::Abort),
        _ => {}
    }

    if let Some(rest) = line.strip_prefix("option ") {
        if rest == "no-deref" {
            return Ok(ParsedCmd::OptionNoDeref);
        }
        return Err(CliError::fatal(format!("option unknown: {}", rest)));
    }

    if let Some(rest) = line.strip_prefix("create ") {
        let (refname, rem) = parse_line_arg(rest)?;
        if refname.is_empty() {
            return Err(CliError::fatal("create: missing <ref>"));
        }
        validate_stdin_refname(&refname)?;
        let Some(after_sp) = rem.strip_prefix(' ') else {
            return Err(CliError::fatal(format!(
                "create {}: missing <newvalue>",
                refname
            )));
        };
        let (new_raw, rem2) = parse_line_arg(after_sp)?;
        if !rem2.is_empty() {
            return Err(CliError::fatal(format!(
                "create {}: extra input: {}",
                refname, rem2
            )));
        }
        return Ok(ParsedCmd::Create { refname, new_raw });
    }

    if let Some(rest) = line.strip_prefix("update ") {
        let (refname, rem) = parse_line_arg(rest)?;
        if refname.is_empty() {
            return Err(CliError::fatal("update: missing <ref>"));
        }
        validate_stdin_refname(&refname)?;
        let Some(after_sp) = rem.strip_prefix(' ') else {
            return Err(CliError::fatal(format!(
                "update {}: missing <newvalue>",
                refname
            )));
        };
        let (new_raw, rem2) = parse_line_arg(after_sp)?;
        let (old_raw, rem3) = if let Some(after_sp2) = rem2.strip_prefix(' ') {
            let (old, r3) = parse_line_arg(after_sp2)?;
            (Some(old), r3)
        } else {
            (None, rem2)
        };
        if !rem3.is_empty() {
            return Err(CliError::fatal(format!(
                "update {}: extra input: {}",
                refname, rem3
            )));
        }
        return Ok(ParsedCmd::Update {
            refname,
            new_raw,
            old_raw,
            warn_empty_new: false,
        });
    }

    if let Some(rest) = line.strip_prefix("delete ") {
        let (refname, rem) = parse_line_arg(rest)?;
        if refname.is_empty() {
            return Err(CliError::fatal("delete: missing <ref>"));
        }
        validate_stdin_refname(&refname)?;
        let (old_raw, rem2) = if let Some(after_sp) = rem.strip_prefix(' ') {
            let (old, r2) = parse_line_arg(after_sp)?;
            (Some(old), r2)
        } else {
            (None, rem)
        };
        if !rem2.is_empty() {
            return Err(CliError::fatal(format!(
                "delete {}: extra input: {}",
                refname, rem2
            )));
        }
        return Ok(ParsedCmd::Delete { refname, old_raw });
    }

    if let Some(rest) = line.strip_prefix("verify ") {
        let (refname, rem) = parse_line_arg(rest)?;
        if refname.is_empty() {
            return Err(CliError::fatal("verify: missing <ref>"));
        }
        validate_stdin_refname(&refname)?;
        let (old_raw, rem2) = if let Some(after_sp) = rem.strip_prefix(' ') {
            let (old, r2) = parse_line_arg(after_sp)?;
            (Some(old), r2)
        } else {
            (None, rem)
        };
        if !rem2.is_empty() {
            return Err(CliError::fatal(format!(
                "verify {}: extra input: {}",
                refname, rem2
            )));
        }
        return Ok(ParsedCmd::Verify { refname, old_raw });
    }

    Err(CliError::fatal(format!("unknown command: {}", line)))
}

/// Parses one argument in `--stdin` line mode starting immediately after the single `' '`
/// delimiter. Returns `(value, remainder)`.
fn parse_line_arg(s: &str) -> Result<(String, &str), CliError> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes[0] == b' ' {
        return Ok((String::new(), s));
    }
    if bytes[0] == b'"' {
        let mut i = 1usize;
        while i < bytes.len() && bytes[i] != b'"' {
            if bytes[i] == b'\\' {
                if i + 1 >= bytes.len() {
                    return Err(CliError::fatal(format!("badly quoted argument: {}", s)));
                }
                i += 2;
            } else {
                i += 1;
            }
        }
        if i >= bytes.len() {
            return Err(CliError::fatal(format!("badly quoted argument: {}", s)));
        }
        let quoted = &s[..=i];
        let unq = unquote_c_style(quoted)
            .map_err(|_| CliError::fatal(format!("badly quoted argument: {}", s)))?;
        let after = &s[i + 1..];
        if !after.is_empty() && !after.starts_with(' ') {
            return Err(CliError::fatal(format!(
                "unexpected character after quoted argument: {}",
                s
            )));
        }
        return Ok((String::from_utf8_lossy(&unq).into_owned(), after));
    }

    let end = bytes
        .iter()
        .position(|&b| b == b' ' || b == b'\t')
        .unwrap_or(bytes.len());
    Ok((s[..end].to_string(), &s[end..]))
}

// ----------------------------------------------------------------------------
// NUL-mode parser (`--stdin -z`)
// ----------------------------------------------------------------------------

fn read_nul_field<R: BufRead>(reader: &mut R) -> Result<Option<String>, CliError> {
    let mut buf = Vec::new();
    let n = reader.read_until(b'\0', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.last() == Some(&b'\0') {
        buf.pop();
    }
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}

fn read_next_nul_command<R: BufRead>(reader: &mut R) -> Result<Option<ParsedCmd>, CliError> {
    let Some(first) = read_nul_field(reader)? else {
        return Ok(None);
    };
    if first.is_empty() {
        return Err(CliError::fatal("empty command in input"));
    }
    if first.as_bytes()[0].is_ascii_whitespace() {
        return Err(CliError::fatal(format!(
            "whitespace before command: {}",
            first
        )));
    }

    match first.as_str() {
        "start" => return Ok(Some(ParsedCmd::Start)),
        "prepare" => return Ok(Some(ParsedCmd::Prepare)),
        "commit" => return Ok(Some(ParsedCmd::Commit)),
        "abort" => return Ok(Some(ParsedCmd::Abort)),
        _ => {}
    }

    if let Some(rest) = first.strip_prefix("option ") {
        if rest == "no-deref" {
            return Ok(Some(ParsedCmd::OptionNoDeref));
        }
        return Err(CliError::fatal(format!("option unknown: {}", rest)));
    }

    if let Some(rest) = first.strip_prefix("create ") {
        if rest.is_empty() {
            return Err(CliError::fatal("create: missing <ref>"));
        }
        let refname = rest.to_string();
        validate_stdin_refname(&refname)?;
        let new_raw = read_nul_field(reader)?.ok_or_else(|| {
            CliError::fatal(format!(
                "create {}: unexpected end of input when reading <newvalue>",
                refname
            ))
        })?;
        if new_raw.is_empty() {
            return Err(CliError::fatal(format!(
                "create {}: missing <newvalue>",
                refname
            )));
        }
        return Ok(Some(ParsedCmd::Create { refname, new_raw }));
    }

    if let Some(rest) = first.strip_prefix("update ") {
        if rest.is_empty() {
            return Err(CliError::fatal("update: missing <ref>"));
        }
        let refname = rest.to_string();
        validate_stdin_refname(&refname)?;
        let new_raw = read_nul_field(reader)?.ok_or_else(|| {
            CliError::fatal(format!(
                "update {}: unexpected end of input when reading <newvalue>",
                refname
            ))
        })?;
        let old_field = read_nul_field(reader)?.ok_or_else(|| {
            CliError::fatal(format!(
                "update {}: unexpected end of input when reading <oldvalue>",
                refname
            ))
        })?;
        let warn_empty_new = new_raw.is_empty();
        let old_raw = if old_field.is_empty() {
            None
        } else {
            Some(old_field)
        };
        return Ok(Some(ParsedCmd::Update {
            refname,
            new_raw,
            old_raw,
            warn_empty_new,
        }));
    }

    if let Some(rest) = first.strip_prefix("delete ") {
        if rest.is_empty() {
            return Err(CliError::fatal("delete: missing <ref>"));
        }
        let refname = rest.to_string();
        validate_stdin_refname(&refname)?;
        let old_field = read_nul_field(reader)?.ok_or_else(|| {
            CliError::fatal(format!(
                "delete {}: unexpected end of input when reading <oldvalue>",
                refname
            ))
        })?;
        let old_raw = if old_field.is_empty() {
            None
        } else {
            Some(old_field)
        };
        return Ok(Some(ParsedCmd::Delete { refname, old_raw }));
    }

    if let Some(rest) = first.strip_prefix("verify ") {
        if rest.is_empty() {
            return Err(CliError::fatal("verify: missing <ref>"));
        }
        let refname = rest.to_string();
        validate_stdin_refname(&refname)?;
        let old_field = read_nul_field(reader)?.ok_or_else(|| {
            CliError::fatal(format!(
                "verify {}: unexpected end of input when reading <oldvalue>",
                refname
            ))
        })?;
        let old_raw = if old_field.is_empty() {
            None
        } else {
            Some(old_field)
        };
        return Ok(Some(ParsedCmd::Verify { refname, old_raw }));
    }

    Err(CliError::fatal(format!("unknown command: {}", first)))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Commit, ObjectKind, Signature, Timestamp, Tree};
    use std::io::Cursor;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_repo(label: &str) -> (TempDir, GlobalOpts, ObjectId, ObjectId) {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit_refs_tx_{}_{}_{}",
            label,
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join(".git/objects")).unwrap();
        fs::create_dir_all(root.join(".git/refs/heads")).unwrap();
        fs::create_dir_all(root.join(".git/refs/tags")).unwrap();
        fs::write(root.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            root.join(".git/config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Tester\n\temail = tester@example.com\n",
        )
        .unwrap();

        let opts = GlobalOpts {
            git_dir: Some(root.join(".git")),
            work_tree: Some(root.clone()),
            ..GlobalOpts::default()
        };
        let repo = Repo::open(&opts).unwrap();
        let tree_oid = repo
            .odb()
            .write(ObjectKind::Tree, &Tree::new().serialize())
            .unwrap();
        let sig = Signature::new("Tester", "tester@example.com", Timestamp::new(1_700_000_000, 0));
        let c1 = repo
            .odb()
            .write(
                ObjectKind::Commit,
                &Commit::new(tree_oid, vec![], sig.clone(), sig.clone(), vec![], "c1\n")
                    .serialize(),
            )
            .unwrap();
        let c2 = repo
            .odb()
            .write(
                ObjectKind::Commit,
                &Commit::new(tree_oid, vec![c1], sig.clone(), sig, vec![], "c2\n").serialize(),
            )
            .unwrap();
        (TempDir(root), opts, c1, c2)
    }

    #[test]
    fn line_mode_parser_strict_validation_and_quoting() {
        assert_eq!(
            parse_line_command("").unwrap_err().message,
            "empty command in input"
        );
        assert_eq!(
            parse_line_command(" ").unwrap_err().message,
            "whitespace before command:  "
        );
        assert_eq!(
            parse_line_command(" create refs/heads/a HEAD")
                .unwrap_err()
                .message,
            "whitespace before command:  create refs/heads/a HEAD"
        );
        assert_eq!(
            parse_line_command("unknown refs/heads/a")
                .unwrap_err()
                .message,
            "unknown command: unknown refs/heads/a"
        );
        assert_eq!(
            parse_line_command("create refs/heads/a \"main")
                .unwrap_err()
                .message,
            "badly quoted argument: \"main"
        );
        assert_eq!(
            parse_line_command("create refs/heads/a \"ma\\zn\"")
                .unwrap_err()
                .message,
            "badly quoted argument: \"ma\\zn\""
        );
        assert_eq!(
            parse_line_command("create \"refs/heads/a\"main")
                .unwrap_err()
                .message,
            "unexpected character after quoted argument: \"refs/heads/a\"main"
        );
        assert_eq!(
            parse_line_command("create ").unwrap_err().message,
            "create: missing <ref>"
        );
        assert_eq!(
            parse_line_command("create refs/heads/a")
                .unwrap_err()
                .message,
            "create refs/heads/a: missing <newvalue>"
        );
        assert_eq!(
            parse_line_command("create refs/heads/a main main")
                .unwrap_err()
                .message,
            "create refs/heads/a: extra input:  main"
        );
        assert_eq!(
            parse_line_command("option unknown").unwrap_err().message,
            "option unknown: unknown"
        );

        // Quoted octal escape & empty trailing argument
        let parsed = parse_line_command("create refs/heads/a \"ma\\151n\"").unwrap();
        assert_eq!(
            parsed,
            ParsedCmd::Create {
                refname: "refs/heads/a".to_string(),
                new_raw: "main".to_string(),
            }
        );
        let parsed_zero = parse_line_command("create refs/heads/a ").unwrap();
        assert_eq!(
            parsed_zero,
            ParsedCmd::Create {
                refname: "refs/heads/a".to_string(),
                new_raw: String::new(),
            }
        );
    }

    #[test]
    fn nul_mode_parser_strict_validation() {
        let mut r = Cursor::new(b"\0".as_slice());
        assert_eq!(
            read_next_nul_command(&mut r).unwrap_err().message,
            "empty command in input"
        );

        let mut r = Cursor::new(b"\n".as_slice());
        assert!(read_next_nul_command(&mut r)
            .unwrap_err()
            .message
            .starts_with("whitespace before command: "));

        let mut r = Cursor::new(b"create refs/heads/a\0".as_slice());
        assert_eq!(
            read_next_nul_command(&mut r).unwrap_err().message,
            "create refs/heads/a: unexpected end of input when reading <newvalue>"
        );

        let mut r = Cursor::new(b"create refs/heads/a\0\0".as_slice());
        assert_eq!(
            read_next_nul_command(&mut r).unwrap_err().message,
            "create refs/heads/a: missing <newvalue>"
        );

        let mut r = Cursor::new(b"update refs/heads/a\0\0\0".as_slice());
        assert_eq!(
            read_next_nul_command(&mut r).unwrap(),
            Some(ParsedCmd::Update {
                refname: "refs/heads/a".to_string(),
                new_raw: String::new(),
                old_raw: None,
                warn_empty_new: true,
            })
        );
    }

    #[test]
    fn interactive_transaction_state_machine_and_locking() {
        let (_tmp, opts, c1, c2) = make_repo("fsm");
        let repo = Repo::open(&opts).unwrap();

        // 1. Multiple transactions (start/prepare/abort, then start/create/commit).
        let input = format!(
            "start\ncreate refs/heads/a {}\nprepare\nabort\nstart\ncreate refs/heads/a {}\ncommit\n",
            c1.to_hex(),
            c2.to_hex()
        );
        let mut out = Vec::new();
        run_update_ref_stream(
            &repo,
            &mut Cursor::new(input.as_bytes()),
            &mut out,
            false,
            ReflogCreateMode::Default,
            false,
            None,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "start: ok\nprepare: ok\nabort: ok\nstart: ok\ncommit: ok\n"
        );
        assert_eq!(repo.refs().resolve("refs/heads/a").unwrap(), Some(c2));

        // 2. Illegal transitions: double abort, start after prepare, restart ongoing tx.
        let mut out = Vec::new();
        let err = run_update_ref_stream(
            &repo,
            &mut Cursor::new(b"abort\nabort\n".as_slice()),
            &mut out,
            false,
            ReflogCreateMode::Default,
            false,
            None,
        )
        .unwrap_err();
        assert_eq!(err.message, "transaction is closed");
        assert_eq!(String::from_utf8(out).unwrap(), "abort: ok\n");

        let mut out = Vec::new();
        let err = run_update_ref_stream(
            &repo,
            &mut Cursor::new(b"prepare\nstart\n".as_slice()),
            &mut out,
            false,
            ReflogCreateMode::Default,
            false,
            None,
        )
        .unwrap_err();
        assert_eq!(err.message, "prepared transactions can only be closed");
        assert_eq!(String::from_utf8(out).unwrap(), "prepare: ok\n");

        let mut out = Vec::new();
        let err = run_update_ref_stream(
            &repo,
            &mut Cursor::new(b"start\nstart\n".as_slice()),
            &mut out,
            false,
            ReflogCreateMode::Default,
            false,
            None,
        )
        .unwrap_err();
        assert_eq!(err.message, "cannot restart ongoing transaction");
    }

    #[test]
    fn df_conflicts_empty_dir_cleanup_and_duplicate_head() {
        let (tmp, opts, c1, c2) = make_repo("df-empty");
        let repo = Repo::open(&opts).unwrap();

        // 1. Pairwise D/F conflict within one transaction.
        let ops = vec![
            BatchOp::Update {
                refname: "refs/heads/c".to_string(),
                new_oid: c1,
                old_oid: Some(ObjectId::null()),
                no_deref: false,
            },
            BatchOp::Update {
                refname: "refs/heads/c/x".to_string(),
                new_oid: c1,
                old_oid: Some(ObjectId::null()),
                no_deref: false,
            },
        ];
        let err = PreparedTx::prepare(&repo, &ops).err().unwrap();
        assert!(err
            .message
            .contains("cannot process 'refs/heads/c' and 'refs/heads/c/x' at the same time"));

        // 2. Empty directory does not block create, and delete cleans up empty parent dirs.
        let empty_dir = tmp.0.join(".git/refs/heads/dir1/dir2/sub");
        fs::create_dir_all(&empty_dir).unwrap();
        let create_op = vec![BatchOp::Update {
            refname: "refs/heads/dir1".to_string(),
            new_oid: c1,
            old_oid: Some(ObjectId::null()),
            no_deref: false,
        }];
        PreparedTx::prepare(&repo, &create_op)
            .unwrap()
            .commit(ReflogCreateMode::Default, None)
            .unwrap();
        assert_eq!(repo.refs().resolve("refs/heads/dir1").unwrap(), Some(c1));

        let create_nested = vec![BatchOp::Update {
            refname: "refs/heads/nested/a/b".to_string(),
            new_oid: c1,
            old_oid: Some(ObjectId::null()),
            no_deref: false,
        }];
        PreparedTx::prepare(&repo, &create_nested)
            .unwrap()
            .commit(ReflogCreateMode::Default, None)
            .unwrap();
        let del_nested = vec![BatchOp::Delete {
            refname: "refs/heads/nested/a/b".to_string(),
            old_oid: Some(c1),
            no_deref: false,
        }];
        PreparedTx::prepare(&repo, &del_nested)
            .unwrap()
            .commit(ReflogCreateMode::Default, None)
            .unwrap();
        assert!(!tmp.0.join(".git/refs/heads/nested").exists());
        // Deleting the last ref in `refs/heads/` must preserve `.git/refs/heads` itself.
        PreparedTx::prepare(
            &repo,
            &[BatchOp::Delete {
                refname: "refs/heads/dir1".to_string(),
                old_oid: Some(c1),
                no_deref: false,
            }],
        )
        .unwrap()
        .commit(ReflogCreateMode::Default, None)
        .unwrap();
        assert!(tmp.0.join(".git/refs/heads").is_dir());

        // 3. Duplicate HEAD + referent update is rejected.
        PreparedTx::prepare(
            &repo,
            &[BatchOp::Update {
                refname: "refs/heads/main".to_string(),
                new_oid: c1,
                old_oid: None,
                no_deref: false,
            }],
        )
        .unwrap()
        .commit(ReflogCreateMode::Default, None)
        .unwrap();
        let dup_head = vec![
            BatchOp::Update {
                refname: "refs/heads/main".to_string(),
                new_oid: c2,
                old_oid: None,
                no_deref: false,
            },
            BatchOp::Update {
                refname: "HEAD".to_string(),
                new_oid: c2,
                old_oid: None,
                no_deref: true,
            },
        ];
        let err = PreparedTx::prepare(&repo, &dup_head).err().unwrap();
        assert!(err
            .message
            .contains("multiple updates for 'HEAD' (including one via its referent 'refs/heads/main') are not allowed"));
    }

    #[test]
    fn z_without_stdin_returns_usage_129() {
        let (_tmp, opts, _, _) = make_repo("z-no-stdin");
        let err = cmd_update_ref(
            &opts,
            &["-z".to_string(), "refs/heads/main".to_string()],
        )
        .unwrap_err();
        assert_eq!(err.code, 129);
        assert!(err.message.contains("usage: git update-ref"));
    }

    #[test]
    fn df_conflict_detected_across_intervening_dash_and_dot_siblings() {
        let (_tmp, opts, c1, _) = make_repo("df-intervening-siblings");
        let repo = Repo::open(&opts).unwrap();

        let input = format!(
            "create refs/heads/a-1 {h}\ncreate refs/heads/a.1 {h}\ncreate refs/heads/a {h}\ncreate refs/heads/a/b {h}\n",
            h = c1.to_hex()
        );
        let mut out = Vec::new();
        let err = run_update_ref_stream(
            &repo,
            &mut Cursor::new(input.as_bytes()),
            &mut out,
            false,
            ReflogCreateMode::Default,
            false,
            None,
        )
        .unwrap_err();
        assert!(
            err.message
                .contains("cannot process 'refs/heads/a' and 'refs/heads/a/b' at the same time"),
            "unexpected error: {}",
            err.message
        );
        // Atomicity: none of the refs may have been partially committed.
        assert_eq!(repo.refs().resolve("refs/heads/a-1").unwrap(), None);
        assert_eq!(repo.refs().resolve("refs/heads/a.1").unwrap(), None);
        assert_eq!(repo.refs().resolve("refs/heads/a").unwrap(), None);
        assert_eq!(repo.refs().resolve("refs/heads/a/b").unwrap(), None);
    }

    #[test]
    fn no_deref_detach_head_records_previous_resolved_oid_in_reflog() {
        let (_tmp, opts, c1, c2) = make_repo("no-deref-reflog");
        let repo = Repo::open(&opts).unwrap();

        // HEAD is symbolic -> refs/heads/main; initialize main to c1.
        cmd_update_ref(
            &opts,
            &["refs/heads/main".to_string(), c1.to_hex()],
        )
        .unwrap();

        // Detach HEAD using `--no-deref` without specifying `<oldvalue>`.
        cmd_update_ref(
            &opts,
            &[
                "--no-deref".to_string(),
                "-m".to_string(),
                "detach".to_string(),
                "HEAD".to_string(),
                c2.to_hex(),
            ],
        )
        .unwrap();

        let entries = repo.refs().reflog("HEAD").unwrap();
        let last = entries.last().expect("HEAD reflog entry recorded");
        assert_eq!(*last.old(), c1);
        assert_eq!(*last.new_id(), c2);
        assert_eq!(last.message(), "detach");
    }

    #[test]
    fn cli_delete_accepts_zero_oldvalue_while_stdin_rejects_it() {
        let (_tmp, opts, c1, _) = make_repo("delete-zero-old");
        let repo = Repo::open(&opts).unwrap();
        let zero = ObjectId::null().to_hex();

        cmd_update_ref(
            &opts,
            &["refs/heads/tmp".to_string(), c1.to_hex()],
        )
        .unwrap();
        assert_eq!(repo.refs().resolve("refs/heads/tmp").unwrap(), Some(c1));

        // CLI `-d <ref> <zero-oid>` treats all-zero oldvalue as omitted and deletes the ref.
        cmd_update_ref(
            &opts,
            &["-d".to_string(), "refs/heads/tmp".to_string(), zero.clone()],
        )
        .unwrap();
        assert_eq!(repo.refs().resolve("refs/heads/tmp").unwrap(), None);

        // `--stdin` `delete <ref> <zero-oid>` continues to reject zero oldvalue.
        cmd_update_ref(
            &opts,
            &["refs/heads/tmp2".to_string(), c1.to_hex()],
        )
        .unwrap();
        let input = format!("delete refs/heads/tmp2 {}\n", zero);
        let mut out = Vec::new();
        let err = run_update_ref_stream(
            &repo,
            &mut Cursor::new(input.as_bytes()),
            &mut out,
            false,
            ReflogCreateMode::Default,
            false,
            None,
        )
        .unwrap_err();
        assert!(
            err.message.contains("zero <oldvalue>"),
            "unexpected error: {}",
            err.message
        );
        assert_eq!(repo.refs().resolve("refs/heads/tmp2").unwrap(), Some(c1));
    }

    #[test]
    fn bad_refname_safety_stdin_and_broken_symref_deletion() {
        let (tmp, opts, c1, c2) = make_repo("bad-refnames");
        let repo = Repo::open(&opts).unwrap();

        // 1. `refname_is_safe` vs arbitrary `.git/` files & path traversal.
        assert!(refname_is_safe("HEAD"));
        assert!(refname_is_safe("ORIG_HEAD"));
        assert!(refname_is_safe("refs/heads/main"));
        assert!(refname_is_safe("refs/heads/HEAD"));
        assert!(refname_is_safe("refs/heads/-dash"));
        assert!(refname_is_safe("refs/heads/broken...symref"));
        assert!(!refname_is_safe("my-private-file"));
        assert!(!refname_is_safe("/tmp/outside"));
        assert!(!refname_is_safe("refs/heads/../HEAD"));
        assert!(!refname_is_safe("refs/heads//double"));
        assert!(!refname_is_safe("refs/"));
        assert!(!refname_is_safe("refs/heads/"));

        // 2. `update-ref -d` refuses non-ref files inside `.git/` and absolute paths.
        let private_file = tmp.0.join(".git/my-private-file");
        fs::write(&private_file, format!("{}\n", c1.to_hex())).unwrap();
        let err = cmd_update_ref(&opts, &["-d".to_string(), "my-private-file".to_string()])
            .unwrap_err();
        assert!(
            err.message.contains("refusing to update ref with bad name"),
            "unexpected error: {}",
            err.message
        );
        assert!(private_file.exists(), "non-ref .git/ file must not be deleted");

        let abs_path = tmp.0.join("abs-target").to_string_lossy().into_owned();
        let err = cmd_update_ref(&opts, &["-d".to_string(), abs_path]).unwrap_err();
        assert!(
            err.message.contains("refusing to update ref with bad name"),
            "unexpected error: {}",
            err.message
        );

        // 3. `--stdin` rejects invalid refnames on create/update/delete with exact diagnostic.
        for input in [
            format!("create ~a {}\n", c1.to_hex()),
            format!("update ~a {}\n", c1.to_hex()),
            "delete ~a\n".to_string(),
        ] {
            let mut out = Vec::new();
            let err = run_update_ref_stream(
                &repo,
                &mut Cursor::new(input.as_bytes()),
                &mut out,
                false,
                ReflogCreateMode::Default,
                false,
                None,
            )
            .unwrap_err();
            assert_eq!(err.message, "invalid ref format: ~a");
        }

        // 4. `--stdin -z` preserves trailing spaces in invalid refname diagnostics.
        for input in [
            format!("create ~a \0{}\0", c1.to_hex()),
            format!("update ~a \0{}\0\0", c1.to_hex()),
            "delete ~a \0\0".to_string(),
        ] {
            let mut out = Vec::new();
            let err = run_update_ref_stream(
                &repo,
                &mut Cursor::new(input.as_bytes()),
                &mut out,
                false,
                ReflogCreateMode::Default,
                true,
                None,
            )
            .unwrap_err();
            assert_eq!(err.message, "invalid ref format: ~a ");
        }

        // 5. `--no-deref -d` deletes broken-named symrefs and dangling symrefs under `refs/`.
        cmd_update_ref(&opts, &["refs/heads/main".to_string(), c1.to_hex()]).unwrap();
        let broken_sym = tmp.0.join(".git/refs/heads/broken...symref");
        let broken_dangling = tmp.0.join(".git/refs/heads/broken...dangling");
        fs::write(&broken_sym, "ref: refs/heads/main\n").unwrap();
        fs::write(&broken_dangling, "ref: refs/heads/no-such-target\n").unwrap();

        cmd_update_ref(
            &opts,
            &[
                "--no-deref".to_string(),
                "-d".to_string(),
                "refs/heads/broken...symref".to_string(),
            ],
        )
        .unwrap();
        assert!(!broken_sym.exists());
        assert_eq!(repo.refs().resolve("refs/heads/main").unwrap(), Some(c1));

        cmd_update_ref(
            &opts,
            &[
                "--no-deref".to_string(),
                "-d".to_string(),
                "refs/heads/broken...dangling".to_string(),
            ],
        )
        .unwrap();
        assert!(!broken_dangling.exists());

        // 6. `update-ref` allows create/update/delete on `refs/heads/HEAD` and `refs/heads/-dash`.
        for refname in ["refs/heads/HEAD", "refs/heads/-dash"] {
            cmd_update_ref(&opts, &[refname.to_string(), c1.to_hex()]).unwrap();
            assert_eq!(
                inspect_ref_no_deref(&repo, refname).unwrap(),
                RefInspection::Direct(c1)
            );
            cmd_update_ref(&opts, &[refname.to_string(), c2.to_hex(), c1.to_hex()]).unwrap();
            assert_eq!(
                inspect_ref_no_deref(&repo, refname).unwrap(),
                RefInspection::Direct(c2)
            );
            cmd_update_ref(&opts, &["-d".to_string(), refname.to_string(), c2.to_hex()]).unwrap();
            assert_eq!(
                inspect_ref_no_deref(&repo, refname).unwrap(),
                RefInspection::Missing
            );
        }
    }
}
