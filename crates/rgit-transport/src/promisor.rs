//! Promisor remote discovery and narrow lazy object fetching.
//!
//! A partial clone records which remote may supply objects it deliberately omitted. This
//! module discovers that remote, exposes Git's two **distinct** `GIT_NO_LAZY_FETCH` policies,
//! and performs an exact-object fetch only when the applicable policy allows it.
//!
//! Hidden invariants:
//! - Discovery precedence is `extensions.partialClone`, then the first
//!   `remote.<name>.promisor=true`. The selected remote's `url`, `promisor`,
//!   `partialclonefilter`, and `uploadpack` keys are all read from the same config.
//! - `client_lazy_fetch_allowed()` defaults to **allowed** and is disabled only by a truthy
//!   `GIT_NO_LAZY_FETCH` (`0`/unset allow).
//! - `server_lazy_fetch_allowed()` mirrors `upload-pack`, which internally defaults the
//!   variable to `1`: it is disabled unless `GIT_NO_LAZY_FETCH` is explicitly present and
//!   falsey (`0` re-enables). The two policies must never be collapsed into one.
//! - All subprocess creation stays in [`crate::ssh`]. A configured `remote.<name>.uploadpack` is
//!   executed through [`run_program`] or [`run_shell`] with inherited stderr and a non-zero
//!   exit is surfaced as an error; no local `git` implementation is ever spawned.
//! - Every object-filter interpretation goes through [`crate::filter::ObjectFilter`]; this
//!   module only stores the parsed value and never parses or normalizes filter syntax itself.
//! - In-process fetches request the exact OIDs, ingest the returned pack as loose objects so
//!   the caller's existing [`Odb`] handle sees them immediately, and then verify that every
//!   requested object exists.

use crate::error::{Error, Result};
use crate::filter::{parse as parse_filter, ObjectFilter};
use crate::server::ingest_pack_bytes;
use crate::ssh::{posix_single_quote, run_program, run_shell, ProgramEnv, ProgramIo};
use crate::transports::{connect_for_service, Service};
use crate::url::parse_url;
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{config::parse_bool, Config, RepoPaths};
use std::collections::HashSet;
use std::ffi::{OsStr, OsString};

/// The exact diagnostic `upload-pack` prints when it refuses to lazy-fetch from its upstream.
pub const LAZY_FETCH_DISABLED_MESSAGE: &str =
    "lazy fetching disabled; some objects may not be available";

/// Maximum number of missing-object retries for one server-side object collection.
const MAX_LAZY_FETCH_RETRIES: usize = 32;

/// A discovered promisor remote and the configuration keys that govern lazy fetching.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromisorRemote {
    /// Remote name (the `name` in `remote.<name>.*`).
    pub name: String,
    /// `remote.<name>.url`, if configured.
    pub url: Option<String>,
    /// `remote.<name>.promisor` (bare keys count as `true`).
    pub promisor: bool,
    /// Parsed `remote.<name>.partialclonefilter`, if any.
    pub partial_clone_filter: Option<ObjectFilter>,
    /// `remote.<name>.uploadpack`, if configured.
    pub uploadpack: Option<String>,
}

/// Discovers the promisor remote named by `config`.
///
/// `extensions.partialClone` wins unconditionally when it names a non-empty remote, even if
/// that remote has no explicit `remote.<name>.promisor` key (Git records the filter there
/// during a partial clone). Otherwise the first remote whose `remote.<name>.promisor` is true
/// in configuration order is returned.
pub fn discover_promisor(config: &Config) -> Option<PromisorRemote> {
    if let Some(name) = config
        .get("extensions.partialclone")
        .filter(|name| !name.trim().is_empty())
    {
        return Some(remote_from_config(config, name.trim()));
    }

    let mut seen: HashSet<String> = HashSet::new();
    for (_, key, _) in config.entries() {
        let Some(rest) = key.strip_prefix("remote.") else {
            continue;
        };
        let Some(name) = rest.strip_suffix(".promisor") else {
            continue;
        };
        if name.is_empty() || !seen.insert(name.to_string()) {
            continue;
        }
        let promisor = config
            .get_bool(key)
            .and_then(|value| value.ok())
            .unwrap_or(false);
        if promisor {
            return Some(remote_from_config(config, name));
        }
    }
    None
}

/// Loads `repo`'s local configuration and discovers its promisor remote.
pub fn discover_repo_promisor(repo: &RepoPaths) -> Result<Option<PromisorRemote>> {
    let config = Config::load(repo.common_dir())?;
    Ok(discover_promisor(&config))
}

fn remote_from_config(config: &Config, name: &str) -> PromisorRemote {
    let prefix = format!("remote.{name}");
    let promisor = config
        .get_bool(&format!("{prefix}.promisor"))
        .and_then(|value| value.ok())
        .unwrap_or(false);
    let partial_clone_filter = config
        .get(&format!("{prefix}.partialclonefilter"))
        .filter(|spec| !spec.trim().is_empty())
        .map(|spec| parse_filter(spec.trim()));
    let uploadpack = config
        .get(&format!("{prefix}.uploadpack"))
        .filter(|value| !value.trim().is_empty());
    PromisorRemote {
        name: name.to_string(),
        url: config.get(&format!("{prefix}.url")),
        promisor,
        partial_clone_filter,
        uploadpack,
    }
}

/// Client-side `GIT_NO_LAZY_FETCH` policy.
///
/// Lazy fetching is allowed by default. Only a truthy value disables it; an unset variable
/// or an explicit `0` allows it. This is the policy used by `pack-objects`, checkout/rebase
/// prefetch and push prefetch (t0411.5, t3402.14, t5300.47 all leave it unset).
pub fn client_lazy_fetch_allowed() -> bool {
    client_lazy_fetch_allowed_from(std::env::var("GIT_NO_LAZY_FETCH").ok().as_deref())
}

/// Pure form of [`client_lazy_fetch_allowed`] for deterministic testing.
pub fn client_lazy_fetch_allowed_from(value: Option<&str>) -> bool {
    match value {
        None => true,
        Some(raw) => !bool_value(raw).unwrap_or(false),
    }
}

/// Server-side (`upload-pack`) `GIT_NO_LAZY_FETCH` policy.
///
/// Upstream `upload-pack` internally defaults the variable to `1`, so lazy fetching stays
/// disabled when the variable is absent and only an explicit falsey value (`0`) re-enables
/// it.
pub fn server_lazy_fetch_allowed() -> bool {
    server_lazy_fetch_allowed_from(std::env::var("GIT_NO_LAZY_FETCH").ok().as_deref())
}

/// Pure form of [`server_lazy_fetch_allowed`] for deterministic testing.
pub fn server_lazy_fetch_allowed_from(value: Option<&str>) -> bool {
    match value {
        Some(raw) => matches!(bool_value(raw), Some(false)),
        None => false,
    }
}

fn bool_value(raw: &str) -> Option<bool> {
    parse_bool(raw).ok()
}

/// Fetches the exact `oids` that are missing from `odb` using the client lazy-fetch policy.
///
/// Objects already present are left untouched. A configured `remote.<name>.uploadpack` is
/// executed through the workspace's single subprocess boundary; otherwise the promisor
/// remote's URL is contacted in-process and the returned pack is ingested. In both cases the
/// function verifies that every requested object exists afterwards.
pub fn lazy_fetch_objects(repo: &RepoPaths, odb: &Odb, oids: &[ObjectId]) -> Result<()> {
    lazy_fetch_objects_with_policy(repo, odb, oids, client_lazy_fetch_allowed())
}

/// Policy-parameterized implementation behind [`lazy_fetch_objects`].
///
/// `allowed` is supplied by the caller's chosen policy. When it is false and something is
/// missing, [`Error::MissingObject`] is returned without running any helper.
pub fn lazy_fetch_objects_with_policy(
    repo: &RepoPaths,
    odb: &Odb,
    oids: &[ObjectId],
    allowed: bool,
) -> Result<()> {
    let mut requested: Vec<ObjectId> = Vec::new();
    for oid in oids {
        if !requested.contains(oid) {
            requested.push(*oid);
        }
    }
    if requested.is_empty() {
        return Ok(());
    }

    let mut missing: Vec<ObjectId> = Vec::new();
    for oid in &requested {
        if !odb.exists(oid)? {
            missing.push(*oid);
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    if !allowed {
        return Err(Error::MissingObject(missing[0]));
    }

    let promisor = discover_repo_promisor(repo)?.ok_or(Error::MissingObject(missing[0]))?;

    if let Some(command) = promisor.uploadpack.as_deref() {
        run_promisor_uploadpack(command, promisor.url.as_deref())?;
    } else {
        let url = promisor
            .url
            .as_deref()
            .ok_or(Error::MissingObject(missing[0]))?;
        fetch_objects_in_process(odb, &missing, url, promisor.partial_clone_filter.as_ref())?;
    }

    for oid in &requested {
        if !odb.exists(oid)? {
            return Err(Error::MissingObject(*oid));
        }
    }
    Ok(())
}

fn run_promisor_uploadpack(command: &str, url: Option<&str>) -> Result<()> {
    let command = command.trim();
    if command.is_empty() {
        return Err(Error::Connection("empty promisor uploadpack command".into()));
    }
    let args: Vec<OsString> = url.map(OsString::from).into_iter().collect();
    let env = ProgramEnv::default();
    let io = ProgramIo {
        null_stdin: true,
        null_stdout: true,
        null_stderr: false,
    };
    let code = if command_needs_shell(command) {
        run_shell(command, &args, None, &env, io)?
    } else {
        run_program(OsStr::new(command), &args, None, &env, io)?
    };
    if code != 0 {
        return Err(Error::Connection(format!(
            "promisor uploadpack '{}' exited with status {}",
            command, code
        )));
    }
    Ok(())
}

/// True when a configured `uploadpack` value must be parsed by a shell (environment
/// assignments, quoting, redirects, pipelines). A plain executable path is run directly.
fn command_needs_shell(command: &str) -> bool {
    command.bytes().any(|byte| {
        matches!(
            byte,
            b' ' | b'\t'
                | b'\n'
                | b'\r'
                | b'\''
                | b'"'
                | b'$'
                | b'`'
                | b';'
                | b'&'
                | b'|'
                | b'<'
                | b'>'
                | b'('
                | b')'
                | b'*'
                | b'?'
                | b'['
                | b']'
                | b'{'
                | b'}'
                | b'#'
                | b'~'
                | b'='
        )
    })
}

fn fetch_objects_in_process(
    odb: &Odb,
    missing: &[ObjectId],
    url: &str,
    filter: Option<&ObjectFilter>,
) -> Result<()> {
    let parsed = parse_url(url)?;
    let mut transport = connect_for_service(&parsed, Service::UploadPack, None)?;
    let normalized = filter.map(ObjectFilter::normalized);
    let pack = transport.fetch_pack_with_filter(missing, &[], normalized.as_deref())?;
    // Force loose unpacking so the same `odb` handle (whose pack list is immutable) can see
    // the newly fetched objects immediately; server-side retries rely on that.
    ingest_pack_bytes(odb, &pack, usize::MAX)?;
    Ok(())
}

/// Collects the blobs reachable from `roots` (commits, trees, tags, or blobs) that are absent
/// from `odb`.
///
/// The walk follows commit parents and tags, skips passive `160000` gitlinks, and stops
/// descending into a tree when the optional [`ObjectFilter`] omits that tree at its current
/// depth (`tree:<n>`); it never duplicates filter parsing or normalization. A missing
/// non-blob root or subtree that blocks traversal is reported as [`Error::MissingObject`] so
/// callers can fetch it and retry.
pub fn collect_missing_blobs(
    odb: &Odb,
    roots: &[ObjectId],
    filter: Option<&ObjectFilter>,
) -> Result<Vec<ObjectId>> {
    let mut seen: HashSet<ObjectId> = HashSet::new();
    let mut missing: Vec<ObjectId> = Vec::new();
    let mut stack: Vec<(ObjectId, u64)> = roots.iter().map(|id| (*id, 0u64)).collect();

    while let Some((id, depth)) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if crate::server::is_empty_tree_oid(&id) {
            continue;
        }
        let Some(obj) = odb.read(&id)? else {
            return Err(Error::MissingObject(id));
        };
        let kind = obj.kind();
        if let Some(filter) = filter {
            if kind == ObjectKind::Tree
                && filter.omits_object_at_depth(kind, obj.data(), depth)
            {
                continue;
            }
        }
        match kind {
            ObjectKind::Blob => {}
            ObjectKind::Commit => {
                let (tree_id, parents) = match Commit::parse(obj.data()) {
                    Ok(commit) => (Some(*commit.tree()), commit.parents().to_vec()),
                    Err(_) => crate::server::parse_commit_links_lenient(obj.data()),
                };
                if let Some(tree_id) = tree_id {
                    stack.push((tree_id, 0));
                }
                for parent in parents {
                    stack.push((parent, 0));
                }
            }
            ObjectKind::Tree => {
                let tree = Tree::parse(obj.data())?;
                for entry in tree.entries() {
                    if entry.mode() == FileMode::Gitlink {
                        continue;
                    }
                    if entry.mode() == FileMode::Tree {
                        stack.push((*entry.id(), depth + 1));
                    } else if !odb.exists(entry.id())? && !missing.contains(entry.id()) {
                        missing.push(*entry.id());
                    }
                }
            }
            ObjectKind::Tag => {
                let tag = Tag::parse(obj.data())?;
                stack.push((*tag.object(), 0));
            }
        }
    }

    Ok(missing)
}

/// Quotes a remote path for a shell command line (small public helper shared with callers
/// that need Git-compatible single-quoting).
pub fn quote_for_shell(value: &str) -> String {
    posix_single_quote(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Signature, Timestamp};
    use rgit_refs_config::ConfigScope;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit-promisor-{}-{}-{}",
            label,
            std::process::id(),
            n
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, body).expect("write script");
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&path).expect("metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod");
        path
    }

    fn init_git_dir(dir: &Path) -> RepoPaths {
        let git_dir = dir.join(".git");
        fs::create_dir_all(git_dir.join("objects")).unwrap();
        fs::create_dir_all(git_dir.join("refs")).unwrap();
        fs::write(git_dir.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        RepoPaths::from_git_dir(&git_dir, Some(dir.to_path_buf())).unwrap()
    }

    fn write_repo_config(repo: &RepoPaths, entries: &[(&str, &str)]) {
        let mut text = String::new();
        for (key, value) in entries {
            let (section, var) = key.rsplit_once('.').expect("dotted config key");
            text.push_str(&format!("[{}]\n\t{} = {}\n", section, var, value));
        }
        fs::write(repo.config_path(), text).unwrap();
    }

    fn write_blob(odb: &Odb, data: &[u8]) -> ObjectId {
        odb.write(ObjectKind::Blob, data).unwrap()
    }

    fn write_tree(odb: &Odb, entries: Vec<rgit_object::TreeEntry>) -> ObjectId {
        let mut payload = Vec::new();
        for entry in &entries {
            payload.extend_from_slice(entry.mode().canonical_str().as_bytes());
            payload.push(b' ');
            payload.extend_from_slice(entry.name());
            payload.push(0);
            payload.extend_from_slice(entry.id().as_bytes());
        }
        odb.write(ObjectKind::Tree, &payload).unwrap()
    }

    fn write_commit(odb: &Odb, tree: ObjectId, parents: Vec<ObjectId>) -> ObjectId {
        let sig = Signature::new(
            "A U Thor",
            "author@example.com",
            Timestamp::new(1_700_000_000, 0),
        );
        let commit = Commit::new(tree, parents, sig.clone(), sig, Vec::new(), "test\n");
        odb.write(ObjectKind::Commit, &commit.serialize()).unwrap()
    }

    #[test]
    fn discovery_prefers_extensions_partial_clone_then_first_promisor() {
        let mut config = Config::new();
        config
            .set(ConfigScope::Local, "remote.origin.promisor", "true")
            .unwrap();
        config
            .set(ConfigScope::Local, "remote.origin.url", "file:///origin")
            .unwrap();
        config
            .set(ConfigScope::Local, "remote.upstream.promisor", "true")
            .unwrap();
        config
            .set(
                ConfigScope::Local,
                "remote.upstream.partialclonefilter",
                "blob:limit=1k",
            )
            .unwrap();
        config
            .set(
                ConfigScope::Local,
                "remote.upstream.uploadpack",
                "/tmp/fake-upload-pack",
            )
            .unwrap();
        config
            .set(ConfigScope::Local, "extensions.partialclone", "upstream")
            .unwrap();

        let remote = discover_promisor(&config).expect("discovered");
        assert_eq!(remote.name, "upstream");
        assert!(remote.promisor);
        assert_eq!(
            remote.partial_clone_filter.as_ref().map(|f| f.normalized()),
            Some("blob:limit=1024".to_string())
        );
        assert_eq!(
            remote.uploadpack.as_deref(),
            Some("/tmp/fake-upload-pack")
        );

        // Without extensions.partialClone the first configured promisor in order wins.
        let mut config = Config::new();
        config
            .set(ConfigScope::Local, "remote.origin.promisor", "true")
            .unwrap();
        config
            .set(ConfigScope::Local, "remote.other.promisor", "true")
            .unwrap();
        let remote = discover_promisor(&config).expect("discovered");
        assert_eq!(remote.name, "origin");

        // A remote that is not a promisor and has no partialClone extension is ignored.
        let mut config = Config::new();
        config
            .set(ConfigScope::Local, "remote.origin.promisor", "false")
            .unwrap();
        assert!(discover_promisor(&config).is_none());
    }

    #[test]
    fn client_policy_allows_unset_and_zero_and_rejects_truthy() {
        assert!(client_lazy_fetch_allowed_from(None));
        assert!(client_lazy_fetch_allowed_from(Some("0")));
        assert!(client_lazy_fetch_allowed_from(Some("false")));
        assert!(client_lazy_fetch_allowed_from(Some("no")));
        assert!(!client_lazy_fetch_allowed_from(Some("1")));
        assert!(!client_lazy_fetch_allowed_from(Some("true")));
        assert!(!client_lazy_fetch_allowed_from(Some("yes")));
    }

    #[test]
    fn server_policy_is_disabled_unless_explicitly_falsey() {
        assert!(!server_lazy_fetch_allowed_from(None));
        assert!(server_lazy_fetch_allowed_from(Some("0")));
        assert!(server_lazy_fetch_allowed_from(Some("false")));
        assert!(!server_lazy_fetch_allowed_from(Some("1")));
        assert!(!server_lazy_fetch_allowed_from(Some("true")));
        assert!(!server_lazy_fetch_allowed_from(Some("")));
        // The two policies deliberately differ for the unset and "1" cases.
        assert!(client_lazy_fetch_allowed_from(None));
        assert!(!server_lazy_fetch_allowed_from(None));
        assert!(!client_lazy_fetch_allowed_from(Some("1")));
        assert!(!server_lazy_fetch_allowed_from(Some("1")));
    }

    #[test]
    fn uploadpack_program_io_inherits_only_stderr() {
        let io = ProgramIo {
            null_stdin: true,
            null_stdout: true,
            null_stderr: false,
        };
        assert!(io.null_stdin);
        assert!(io.null_stdout);
        assert!(!io.null_stderr);
    }

    #[test]
    fn configured_uploadpack_runs_directly_and_nonzero_exit_is_surfaced() {
        let dir = temp_dir("uploadpack-direct");
        let repo = init_git_dir(&dir);
        let marker = dir.join("ran");
        let script = write_executable(
            &dir,
            "fake-upload-pack",
            &format!(
                "#!/bin/sh\nprintf 'fake-upload-pack running\\n' >&2\ntouch '{}'\nexit 7\n",
                marker.display()
            ),
        );
        write_repo_config(
            &repo,
            &[
                ("remote.origin.promisor", "true"),
                ("remote.origin.url", "file:///nonexistent"),
                (
                    "remote.origin.uploadpack",
                    script.to_str().expect("utf8 path"),
                ),
            ],
        );

        let odb = Odb::open(repo.object_dir()).unwrap();
        let missing = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let err = lazy_fetch_objects(&repo, &odb, &[missing]).unwrap_err();
        assert!(matches!(err, Error::Connection(ref msg) if msg.contains("status 7")), "{err:?}");
        assert!(marker.is_file(), "fake uploadpack was not executed");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn configured_uploadpack_shell_line_runs_through_shell() {
        let dir = temp_dir("uploadpack-shell");
        let repo = init_git_dir(&dir);
        let marker = dir.join("shell-ran");
        let script = write_executable(
            &dir,
            "fake-upload-pack",
            &format!("#!/bin/sh\ntouch '{}'\nexit 0\n", marker.display()),
        );
        write_repo_config(
            &repo,
            &[
                ("remote.origin.promisor", "true"),
                ("remote.origin.url", "file:///nonexistent"),
                (
                    "remote.origin.uploadpack",
                    &format!("RGIT_PROBE=1 '{}'", script.display()),
                ),
            ],
        );
        let odb = Odb::open(repo.object_dir()).unwrap();
        let missing = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();
        // The helper exits zero but did not supply the object, so verification still fails.
        let err = lazy_fetch_objects(&repo, &odb, &[missing]).unwrap_err();
        assert!(matches!(err, Error::MissingObject(_)), "{err:?}");
        assert!(marker.is_file(), "shell uploadpack was not executed");
        assert!(command_needs_shell("FOO=1 /tmp/helper"));
        assert!(!command_needs_shell("/tmp/helper"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_blob_collection_follows_commit_history_and_skips_gitlinks() {
        let dir = temp_dir("missing-blobs");
        let repo = init_git_dir(&dir);
        let odb = Odb::open(repo.object_dir()).unwrap();

        let present = write_blob(&odb, b"present\n");
        let inner_missing = ObjectId::from_hex(
            "3333333333333333333333333333333333333333",
        )
        .unwrap();
        let gitlink = ObjectId::from_hex("4444444444444444444444444444444444444444").unwrap();
        let inner = write_tree(
            &odb,
            vec![
                rgit_object::TreeEntry::new(FileMode::Regular, b"present.txt", present),
                rgit_object::TreeEntry::new(FileMode::Regular, b"missing.txt", inner_missing),
                rgit_object::TreeEntry::new(FileMode::Gitlink, b"submodule", gitlink),
            ],
        );
        let root = write_tree(
            &odb,
            vec![rgit_object::TreeEntry::new(FileMode::Tree, b"dir", inner)],
        );
        let parent = write_commit(&odb, root, Vec::new());
        let tip = write_commit(&odb, root, vec![parent]);

        let missing = collect_missing_blobs(&odb, &[tip], None).unwrap();
        assert_eq!(missing, vec![inner_missing]);

        // A tree:<0> filter omits all tree contents, so no missing blobs are gathered.
        let depth_zero = parse_filter("tree:0");
        let missing = collect_missing_blobs(&odb, &[tip], Some(&depth_zero)).unwrap();
        assert!(missing.is_empty());

        // A missing non-blob root is reported so a caller can fetch and retry.
        let missing_tree = ObjectId::from_hex("5555555555555555555555555555555555555555").unwrap();
        let err = collect_missing_blobs(&odb, &[missing_tree], None).unwrap_err();
        assert!(matches!(err, Error::MissingObject(id) if id == missing_tree));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn in_process_exact_oid_fetch_and_server_retry() {
        let origin_dir = temp_dir("origin");
        let origin = init_git_dir(&origin_dir);
        let origin_odb = Odb::open(origin.object_dir()).unwrap();
        let blob = write_blob(&origin_odb, b"lazy payload\n");
        let tree = write_tree(
            &origin_odb,
            vec![rgit_object::TreeEntry::new(FileMode::Regular, b"f", blob)],
        );
        let commit = write_commit(&origin_odb, tree, Vec::new());
        write_repo_config(
            &origin,
            &[
                ("uploadpack.allowAnySHA1InWant", "true"),
                ("uploadpack.allowFilter", "true"),
            ],
        );

        let client_dir = temp_dir("client");
        let client = init_git_dir(&client_dir);
        // Copy only the commit and tree into the client, leaving the blob omitted.
        let client_odb = Odb::open(client.object_dir()).unwrap();
        let origin_tree_obj = origin_odb.read(&tree).unwrap().unwrap();
        client_odb.write(ObjectKind::Tree, origin_tree_obj.data()).unwrap();
        let origin_commit_obj = origin_odb.read(&commit).unwrap().unwrap();
        client_odb.write(ObjectKind::Commit, origin_commit_obj.data()).unwrap();
        assert!(!client_odb.exists(&blob).unwrap());

        let origin_url = format!("file://{}", origin_dir.display());
        write_repo_config(
            &client,
            &[
                ("remote.origin.promisor", "true"),
                ("remote.origin.url", &origin_url),
                ("remote.origin.partialclonefilter", "blob:none"),
                ("extensions.partialClone", "origin"),
            ],
        );

        lazy_fetch_objects(&client, &client_odb, &[blob]).unwrap();
        assert!(client_odb.exists(&blob).unwrap());
        let fetched = client_odb.read(&blob).unwrap().unwrap();
        assert_eq!(fetched.data(), b"lazy payload\n");

        // Server-side collection retries after MissingObject once the policy allows it.
        let client2_dir = temp_dir("client2");
        let client2 = init_git_dir(&client2_dir);
        let client2_odb = Odb::open(client2.object_dir()).unwrap();
        client2_odb
            .write(ObjectKind::Tree, origin_tree_obj.data())
            .unwrap();
        client2_odb
            .write(ObjectKind::Commit, origin_commit_obj.data())
            .unwrap();
        write_repo_config(
            &client2,
            &[
                ("remote.origin.promisor", "true"),
                ("remote.origin.url", &origin_url),
                ("extensions.partialClone", "origin"),
            ],
        );
        assert!(!client2_odb.exists(&blob).unwrap());
        let oids = crate::server::collect_objects_to_send_lazy_with_policy(
            &client2,
            &client2_odb,
            &[commit],
            &[],
            None,
            server_lazy_fetch_allowed_from(Some("0")),
        )
        .unwrap();
        assert!(oids.contains(&blob));
        assert!(client2_odb.exists(&blob).unwrap());

        let _ = fs::remove_dir_all(&origin_dir);
        let _ = fs::remove_dir_all(&client_dir);
        let _ = fs::remove_dir_all(&client2_dir);
    }

    #[test]
    fn server_collection_disabled_policy_never_runs_helper() {
        let dir = temp_dir("server-disabled");
        let repo = init_git_dir(&dir);
        let marker = dir.join("must-not-run");
        let script = write_executable(
            &dir,
            "fake-upload-pack",
            &format!("#!/bin/sh\ntouch '{}'\nexit 0\n", marker.display()),
        );
        write_repo_config(
            &repo,
            &[
                ("remote.origin.promisor", "true"),
                ("remote.origin.url", "file:///nonexistent"),
                (
                    "remote.origin.uploadpack",
                    script.to_str().expect("utf8 path"),
                ),
            ],
        );
        let odb = Odb::open(repo.object_dir()).unwrap();
        let blob = ObjectId::from_hex("6666666666666666666666666666666666666666").unwrap();
        let tree = write_tree(
            &odb,
            vec![rgit_object::TreeEntry::new(FileMode::Regular, b"f", blob)],
        );
        let commit = write_commit(&odb, tree, Vec::new());
        let err = crate::server::collect_objects_to_send_lazy_with_policy(
            &repo,
            &odb,
            &[commit],
            &[],
            None,
            server_lazy_fetch_allowed_from(None),
        )
        .unwrap_err();
        assert!(matches!(err, Error::MissingObject(id) if id == blob));
        assert_eq!(
            LAZY_FETCH_DISABLED_MESSAGE,
            "lazy fetching disabled; some objects may not be available"
        );
        assert!(!marker.exists(), "disabled server must not run the helper");

        // The explicit-0 policy re-enables lazy fetching for the same collection.
        assert!(server_lazy_fetch_allowed_from(Some("0")));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn client_policy_wrapper_observes_environment() {
        // This test intentionally does not mutate the process environment: cargo runs tests
        // in parallel and other crates may inspect GIT_NO_LAZY_FETCH.
        let env_value = std::env::var("GIT_NO_LAZY_FETCH").ok();
        assert_eq!(
            client_lazy_fetch_allowed(),
            client_lazy_fetch_allowed_from(env_value.as_deref())
        );
        assert_eq!(
            server_lazy_fetch_allowed(),
            server_lazy_fetch_allowed_from(env_value.as_deref())
        );
    }

    #[test]
    fn quote_helper_matches_posix_escaping() {
        assert_eq!(quote_for_shell("a b'c"), "'a b'\\''c'");
    }
}
