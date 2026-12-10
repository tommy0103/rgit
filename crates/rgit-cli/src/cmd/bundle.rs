//! Git bundle v2 creation and consumption.
//!
//! This module owns the single bundle v2 header codec used by the whole CLI:
//! [`BundleReader`] / [`write_bundle_header`] parse and emit the canonical
//! `# v2 git bundle` line, `<oid> <ref>` heads, `-<oid>` prerequisites and blank-line
//! separator. `cmd::clone` and `cmd::fetch` probe bundle files with
//! [`bundle_path_from_url`] and call [`materialize_bundle_repo`], which installs the
//! bundle's pack v2 stream through the shared ODB pack installer and exposes the
//! heads as ordinary refs in a temporary bare repository; no second header parser
//! exists.
//!
//! Object selection for `bundle create` is *not* a new reachability walker: positive
//! and negative (`^<rev>`) roots plus delta path hints flow through
//! [`crate::cmd::pack::write_pack_for_bundle`], the same [`PackObjectSource`] /
//! `collect_reachable_objects_excluding` implementation that backs `pack-objects`.
//! The finished `.pack` is streamed from its temp file into the bundle (it is never
//! buffered in a `Vec`).
//!
//! [`PackObjectSource`]: crate::cmd::pack

use crate::cli_util::{resolve_rev, CliError};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::ObjectId;
use rgit_odb_pack::{index_pack, unpack_objects, IndexPackOptions, Odb, UnpackObjectsOptions};
use rgit_refs_config::{RefName, RefStore, RefValue, RepoPaths};
use rgit_transport::{parse_url, Url};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Canonical Git bundle v2 magic line (including trailing LF).
const BUNDLE_V2_HEADER: &[u8] = b"# v2 git bundle\n";

static BUNDLE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// One `<oid> <ref>` head line from a bundle header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BundleRef {
    /// Object id advertised for this head.
    pub oid: ObjectId,
    /// Full ref name (`refs/heads/...`, `refs/tags/...`, or synthetic `HEAD`).
    pub name: String,
}

/// Parsed Git bundle v2 header (everything before the blank separator line).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BundleHeader {
    /// Bundle format version (always `2`).
    pub version: u32,
    /// `<oid> <ref>` head entries in file order.
    pub refs: Vec<BundleRef>,
    /// `-<oid>` prerequisite commits in file order.
    pub prerequisites: Vec<ObjectId>,
}

/// A bundle file opened with its header consumed; the inner file is positioned
/// exactly at the first byte of the pack v2 stream.
pub(crate) struct BundleReader {
    /// Parsed header.
    pub header: BundleHeader,
    file: File,
}

impl BundleReader {
    /// Opens `path`, parses the v2 header, and leaves the file positioned at the pack.
    pub(crate) fn open(path: &Path) -> Result<Self, CliError> {
        let mut file = File::open(path)
            .map_err(|e| CliError::fatal(format!("could not open '{}': {}", path.display(), e)))?;
        let header = read_bundle_header(&mut file)?;
        Ok(BundleReader { header, file })
    }

    /// Copies the remaining pack stream into `dest`.
    pub(crate) fn copy_pack_to(&mut self, dest: &Path) -> Result<u64, CliError> {
        let mut out = File::create(dest)?;
        let copied = io::copy(&mut self.file, &mut out)?;
        out.flush()?;
        Ok(copied)
    }
}

/// Reads a single LF-terminated header line directly from `file` without buffering past
/// the separator, so the file position is exactly the pack start when this returns.
fn read_raw_line(file: &mut File) -> Result<Option<String>, CliError> {
    let mut bytes = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        let n = file.read(&mut byte)?;
        if n == 0 {
            if bytes.is_empty() {
                return Ok(None);
            }
            break;
        }
        if byte[0] == b'\n' {
            break;
        }
        bytes.push(byte[0]);
    }
    if bytes.last() == Some(&b'\r') {
        bytes.pop();
    }
    Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
}

/// Parses the single canonical v2 header from `file`, leaving it at the pack stream.
pub(crate) fn read_bundle_header(file: &mut File) -> Result<BundleHeader, CliError> {
    let Some(first) = read_raw_line(file)? else {
        return Err(CliError::fatal("need a bundle file to read"));
    };
    let version: u32 = match first.as_str() {
        "# v2 git bundle" => 2u32,
        other if other.starts_with("# v3 git bundle") => {
            return Err(CliError::fatal(
                "bundle version 3 is not supported (expected v2)",
            ));
        }
        other => {
            return Err(CliError::fatal(format!(
                "unrecognized bundle signature '{}'",
                other
            )));
        }
    };

    let mut heads: Vec<BundleRef> = Vec::new();
    let mut prereqs: Vec<ObjectId> = Vec::new();
    loop {
        let Some(line) = read_raw_line(file)? else {
            return Err(CliError::fatal("unexpected end of bundle header"));
        };
        if line.is_empty() {
            break;
        }
        let trimmed = line.trim_end();
        if let Some(rest) = trimmed.strip_prefix('-') {
            // Git writes `-<oid> <subject>` where the optional subject can contain
            // spaces or arbitrary bytes; only the first whitespace-delimited token is
            // the object id.
            let hex = rest.split_whitespace().next().unwrap_or("");
            let oid = ObjectId::from_hex(hex).map_err(|_| {
                CliError::fatal(format!("invalid prerequisite object id '{}'", hex))
            })?;
            prereqs.push(oid);
            continue;
        }
        let (hex, name) = trimmed
            .split_once(' ')
            .ok_or_else(|| CliError::fatal(format!("invalid bundle header line '{}'", trimmed)))?;
        let oid = ObjectId::from_hex(hex)
            .map_err(|_| CliError::fatal(format!("invalid bundle head object id '{}'", hex)))?;
        let name = name.trim();
        if name.is_empty() {
            return Err(CliError::fatal("bundle head has an empty ref name"));
        }
        if name != "HEAD" && !RefName::is_valid(name) {
            return Err(CliError::fatal(format!(
                "invalid bundle ref name '{}'",
                name
            )));
        }
        heads.push(BundleRef {
            oid,
            name: name.to_string(),
        });
    }

    Ok(BundleHeader {
        version,
        refs: heads,
        prerequisites: prereqs,
    })
}

/// Writes the canonical v2 header: magic, heads, prerequisites, blank separator.
pub(crate) fn write_bundle_header<W: Write>(
    out: &mut W,
    refs: &[BundleRef],
    prerequisites: &[ObjectId],
) -> Result<(), CliError> {
    out.write_all(BUNDLE_V2_HEADER)?;
    for r in refs {
        writeln!(out, "{} {}", r.oid.to_hex(), r.name)?;
    }
    for p in prerequisites {
        writeln!(out, "-{}", p.to_hex())?;
    }
    out.write_all(b"\n")?;
    Ok(())
}

/// True when `path` is a regular file whose first bytes are the v2 bundle magic.
///
/// Content probing (rather than a `.bundle` suffix check) is what lets
/// `git clone dir/b3` and `git clone b4` treat suffix-less bundle files correctly;
/// an explicit `.bundle` suffix is never stripped or guessed around.
pub(crate) fn is_bundle_source(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 16];
    let mut filled = 0usize;
    while filled < buf.len() {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(_) => return false,
        }
    }
    &buf[..filled] == BUNDLE_V2_HEADER
}

/// Converts a local/file URL or path string into a bundle file path when its content
/// is a bundle v2 header.
pub(crate) fn bundle_path_from_url(url: &str) -> Option<PathBuf> {
    let path = match parse_url(url).ok()? {
        Url::Local { path } | Url::File { path } => PathBuf::from(path),
        _ => return None,
    };
    if is_bundle_source(&path) {
        Some(path)
    } else {
        None
    }
}

fn unique_temp_dir(prefix: &str) -> Result<PathBuf, CliError> {
    let base = std::env::temp_dir();
    let pid = std::process::id();
    for _ in 0..1000 {
        let seq = BUNDLE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("{}_{}_{}", prefix, pid, seq));
        if fs::create_dir(&dir).is_ok() {
            return Ok(dir);
        }
    }
    Err(CliError::fatal(
        "unable to create temporary bundle directory",
    ))
}

/// Installs a pack v2 file under `<objects>/pack` (or unpacks it as loose objects when
/// it is thin and needs prerequisite bases from the destination ODB).
pub(crate) fn install_bundle_pack(objects_dir: &Path, pack_path: &Path) -> Result<(), CliError> {
    let pack_dir = objects_dir.join("pack");
    fs::create_dir_all(&pack_dir)?;
    match index_pack(
        pack_path,
        &IndexPackOptions {
            install: true,
            ..IndexPackOptions::default()
        },
    ) {
        Ok(_) => Ok(()),
        Err(idx_err) => {
            // Thin packs referencing bundle prerequisites cannot be indexed without an
            // ODB; resolve them against the destination (including alternates) instead.
            let odb = Odb::open(objects_dir)?;
            match unpack_objects(&odb, pack_path, &UnpackObjectsOptions::default()) {
                Ok(_) => {
                    let _ = fs::remove_file(pack_path);
                    Ok(())
                }
                Err(unpack_err) => Err(CliError::fatal(format!(
                    "unable to install bundle pack: {} (index-pack: {})",
                    unpack_err, idx_err
                ))),
            }
        }
    }
}

/// A temporary bare repository materialized from a bundle. Dropping it removes the
/// directory and every pack/temp file it contains.
pub(crate) struct TempBundleRepo {
    dir: PathBuf,
    /// Ref that `HEAD` was pointed at (may be unborn).
    pub head_ref: String,
    /// True when the bundle actually contains `head_ref`.
    pub head_exists: bool,
}

impl TempBundleRepo {
    /// Temporary bare repository path.
    pub(crate) fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for TempBundleRepo {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Materializes `bundle_path` as a temporary bare repository: installs its pack into
/// `objects/pack`, writes every head as an ordinary ref, and points `HEAD` at the
/// inferred default (`refs/heads/main`, else `default_branch`, else an unborn
/// `refs/heads/<default_branch>`).
///
/// `alternate_objects` lets a bundle with prerequisites resolve thin delta bases from
/// the destination repository's object directory.
pub(crate) fn materialize_bundle_repo(
    bundle_path: &Path,
    default_branch: &str,
    alternate_objects: Option<&Path>,
) -> Result<TempBundleRepo, CliError> {
    let mut reader = BundleReader::open(bundle_path)?;
    let dir = unique_temp_dir("rgit_bundle_src")?;
    let result = materialize_into(&mut reader, &dir, default_branch, alternate_objects);
    match result {
        Ok(repo) => Ok(repo),
        Err(err) => {
            let _ = fs::remove_dir_all(&dir);
            Err(err)
        }
    }
}

fn materialize_into(
    reader: &mut BundleReader,
    dir: &Path,
    default_branch: &str,
    alternate_objects: Option<&Path>,
) -> Result<TempBundleRepo, CliError> {
    let objects_dir = dir.join("objects");
    let pack_dir = objects_dir.join("pack");
    fs::create_dir_all(&pack_dir)?;
    fs::create_dir_all(dir.join("refs").join("heads"))?;
    fs::create_dir_all(dir.join("refs").join("tags"))?;
    fs::write(dir.join("config"), b"[core]\n\tbare = true\n")?;
    if let Some(alt) = alternate_objects {
        let info = objects_dir.join("info");
        fs::create_dir_all(&info)?;
        let alt_abs = fs::canonicalize(alt).unwrap_or_else(|_| alt.to_path_buf());
        fs::write(info.join("alternates"), format!("{}\n", alt_abs.display()))?;
    }
    fs::write(dir.join("HEAD"), b"ref: refs/heads/master\n")?;

    let tmp_pack = pack_dir.join(format!(
        "tmp_bundle_{}_{}.pack",
        std::process::id(),
        BUNDLE_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    reader.copy_pack_to(&tmp_pack)?;
    install_bundle_pack(&objects_dir, &tmp_pack)?;

    let paths = RepoPaths::from_git_dir(dir, None)?;
    let refs = RefStore::open(&paths)?;
    for head in &reader.header.refs {
        if head.name == "HEAD" || !head.name.starts_with("refs/") {
            continue;
        }
        let name = RefName::new(&head.name)?;
        refs.update_no_deref(&name, &head.oid, None, None)?;
    }

    let heads: Vec<&BundleRef> = reader
        .header
        .refs
        .iter()
        .filter(|r| r.name.starts_with("refs/heads/"))
        .collect();
    let head_entry = reader.header.refs.iter().find(|r| r.name == "HEAD");
    let mut chosen = format!("refs/heads/{}", default_branch);
    let main_ref = "refs/heads/main".to_string();
    let has_main = heads.iter().any(|r| r.name == main_ref);
    if let Some(entry) = head_entry {
        if has_main
            && heads
                .iter()
                .any(|r| r.name == main_ref && r.oid == entry.oid)
        {
            chosen = main_ref;
        } else if let Some(m) = heads.iter().find(|r| r.oid == entry.oid) {
            chosen = m.name.clone();
        } else if heads.iter().any(|r| r.name == chosen) {
            // Keep the configured default branch when the bundle HEAD is detached.
        } else {
            chosen = main_ref;
        }
    } else if has_main {
        chosen = main_ref;
    } else if !heads.iter().any(|r| r.name == chosen) {
        // No main and no configured default branch head: leave HEAD unborn.
    }
    let head_exists = heads.iter().any(|r| r.name == chosen);
    let head_name = RefName::from_raw("HEAD");
    refs.set_symbolic(&head_name, &chosen, None)?;

    Ok(TempBundleRepo {
        dir: dir.to_path_buf(),
        head_ref: chosen,
        head_exists,
    })
}

/// Extracts the bundle pack stream into a unique temp file inside `<objects>/pack`.
pub(crate) fn extract_pack_to_objects(
    reader: &mut BundleReader,
    objects_dir: &Path,
) -> Result<PathBuf, CliError> {
    let pack_dir = objects_dir.join("pack");
    fs::create_dir_all(&pack_dir)?;
    let tmp_pack = pack_dir.join(format!(
        "tmp_bundle_{}_{}.pack",
        std::process::id(),
        BUNDLE_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    reader.copy_pack_to(&tmp_pack)?;
    Ok(tmp_pack)
}

/// Entry point for `git bundle <subcommand>`.
pub fn run(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let Some(subcommand) = args.first() else {
        return Err(CliError::usage(
            "usage: git bundle <create|verify|list-heads|unbundle> ...",
        ));
    };
    let rest = &args[1..];
    match subcommand.as_str() {
        "create" => cmd_create(opts, rest),
        "verify" => cmd_verify(opts, rest),
        "list-heads" => cmd_list_heads(rest),
        "unbundle" => cmd_unbundle(opts, rest),
        "-h" | "--help" => {
            print_usage();
            Ok(0)
        }
        other => Err(CliError::usage(format!(
            "unknown subcommand '{}' for 'git bundle'",
            other
        ))),
    }
}

fn print_usage() {
    println!("usage: git bundle <create|verify|list-heads|unbundle> ...");
}

fn cmd_create(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut all = false;
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if !end_opts {
            match arg {
                "--" => {
                    end_opts = true;
                    i += 1;
                    continue;
                }
                "--all" => {
                    all = true;
                    i += 1;
                    continue;
                }
                "-q" | "--quiet" => {
                    i += 1;
                    continue;
                }
                "--progress" | "--no-progress" => {
                    i += 1;
                    continue;
                }
                other if other.starts_with("--version=") => {
                    let v = &other["--version=".len()..];
                    if v != "2" {
                        return Err(CliError::fatal(format!(
                            "unsupported bundle version '{}'",
                            v
                        )));
                    }
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for bundle create",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.to_string());
        i += 1;
    }
    let Some(out_arg) = positional.first() else {
        return Err(CliError::usage(
            "usage: git bundle create <file> <git-rev-list-args>",
        ));
    };
    let rev_args = &positional[1..];
    if rev_args.is_empty() && !all {
        return Err(CliError::fatal(
            "Refusing to create empty bundle: no revisions given",
        ));
    }

    let repo = Repo::open(opts)?;
    let mut positive: Vec<ObjectId> = Vec::new();
    let mut negative: Vec<ObjectId> = Vec::new();
    let mut heads: Vec<BundleRef> = Vec::new();
    let mut seen_heads: Vec<(ObjectId, String)> = Vec::new();

    if all {
        // Root selection is the shared `pack-objects --all` walker; the ref enumeration
        // below only supplies the names that become bundle header heads.
        positive = crate::cmd::pack::collect_all_ref_oids(&repo)?;
        let mut refs = repo.refs().list("")?;
        refs.sort_by(|a, b| a.name().as_str().cmp(b.name().as_str()));
        for entry in &refs {
            let oid = match entry.value() {
                RefValue::Direct(id) => *id,
                RefValue::Symbolic(_) => match repo.refs().resolve(entry.name().as_str())? {
                    Some(id) => id,
                    None => continue,
                },
            };
            if oid.is_null() {
                continue;
            }
            let name = entry.name().as_str().to_string();
            if !seen_heads.iter().any(|(o, n)| *o == oid && n == &name) {
                seen_heads.push((oid, name.clone()));
                heads.push(BundleRef { oid, name });
            }
        }
        if let Some(head_oid) = repo.refs().resolve("HEAD")? {
            if !head_oid.is_null() {
                heads.push(BundleRef {
                    oid: head_oid,
                    name: "HEAD".to_string(),
                });
            }
        }
    } else {
        for raw in rev_args {
            let (negated, spec) = match raw.strip_prefix('^') {
                Some(rest) => (true, rest),
                None => (false, raw.as_str()),
            };
            let (oid, ref_name) = resolve_bundle_spec(&repo, spec)?;
            if negated {
                if !negative.contains(&oid) {
                    negative.push(oid);
                }
            } else {
                if !positive.contains(&oid) {
                    positive.push(oid);
                }
                if let Some(name) = ref_name {
                    if !seen_heads.iter().any(|(o, n)| *o == oid && n == &name) {
                        seen_heads.push((oid, name.clone()));
                        heads.push(BundleRef { oid, name });
                    }
                }
            }
        }
    }

    if positive.is_empty() {
        return Err(CliError::fatal("Refusing to create empty bundle."));
    }
    if heads.is_empty() {
        return Err(CliError::fatal("Refusing to create empty bundle."));
    }
    heads.sort_by(|a, b| {
        let a_head = a.name == "HEAD";
        let b_head = b.name == "HEAD";
        a_head.cmp(&b_head).then_with(|| a.name.cmp(&b.name))
    });

    let out_path = PathBuf::from(out_arg);
    let mut out = File::create(&out_path).map_err(|e| {
        CliError::fatal(format!("could not create '{}': {}", out_path.display(), e))
    })?;
    write_bundle_header(&mut out, &heads, &negative)?;

    let tmp_dir = unique_temp_dir("rgit_bundle_pack")?;
    let pack_result = crate::cmd::pack::write_pack_for_bundle(opts, &positive, &negative, &tmp_dir);
    let result = (|| -> Result<(), CliError> {
        let pack_path = pack_result?;
        let mut pack = File::open(&pack_path)?;
        io::copy(&mut pack, &mut out)?;
        out.flush()?;
        Ok(())
    })();
    let _ = fs::remove_dir_all(&tmp_dir);
    if let Err(err) = result {
        let _ = fs::remove_file(&out_path);
        return Err(err);
    }
    Ok(0)
}

/// Resolves one `bundle create` revision argument to its object id and, when the
/// argument names a ref, the full ref name that should appear in the header.
fn resolve_bundle_spec(repo: &Repo, spec: &str) -> Result<(ObjectId, Option<String>), CliError> {
    if spec == "HEAD" {
        let oid = repo
            .refs()
            .resolve("HEAD")?
            .ok_or_else(|| CliError::fatal("bad revision 'HEAD'"))?;
        return Ok((oid, Some("HEAD".to_string())));
    }
    let mut candidates: Vec<String> = Vec::new();
    if spec.starts_with("refs/") {
        candidates.push(spec.to_string());
    } else {
        candidates.push(format!("refs/{}", spec));
        candidates.push(format!("refs/tags/{}", spec));
        candidates.push(format!("refs/heads/{}", spec));
        candidates.push(format!("refs/remotes/{}", spec));
        candidates.push(format!("refs/remotes/{}/HEAD", spec));
    }
    for cand in candidates {
        if let Some(oid) = repo.refs().resolve(&cand)? {
            return Ok((oid, Some(cand)));
        }
    }
    let oid = resolve_rev(repo, spec)?;
    Ok((oid, None))
}

fn cmd_verify(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut positional: Vec<String> = Vec::new();
    let mut quiet = false;
    let mut end_opts = false;
    for arg in args {
        if !end_opts && arg == "--" {
            end_opts = true;
            continue;
        }
        if !end_opts && (arg == "-q" || arg == "--quiet") {
            quiet = true;
            continue;
        }
        positional.push(arg.clone());
    }
    let Some(file) = positional.first() else {
        return Err(CliError::usage("usage: git bundle verify <file>"));
    };
    let repo =
        Repo::open(opts).map_err(|_| CliError::fatal("need a repository to verify a bundle"))?;
    let mut reader = BundleReader::open(Path::new(file))?;
    let header = reader.header.clone();

    let tmp_dir = unique_temp_dir("rgit_bundle_verify")?;
    let tmp_pack = tmp_dir.join("verify.pack");
    let validate = (|| -> Result<(), CliError> {
        reader.copy_pack_to(&tmp_pack)?;
        unpack_objects(
            repo.odb(),
            &tmp_pack,
            &UnpackObjectsOptions {
                dry_run: true,
                ..UnpackObjectsOptions::default()
            },
        )?;
        Ok(())
    })();
    let _ = fs::remove_dir_all(&tmp_dir);
    validate?;

    let mut missing: Vec<ObjectId> = Vec::new();
    for prereq in &header.prerequisites {
        if !repo.odb().exists(prereq)? {
            missing.push(*prereq);
        }
    }
    if !missing.is_empty() {
        eprintln!("error: Repository lacks these prerequisite commits:");
        for oid in &missing {
            eprintln!("error: {}", oid.to_hex());
        }
        return Err(CliError::fatal("aborting due to missing prerequisites"));
    }

    if !quiet {
        println!("{} is okay", file);
        let count = header.refs.len();
        if count == 1 {
            println!("The bundle contains this ref:");
        } else {
            println!("The bundle contains these {} refs:", count);
        }
        for r in &header.refs {
            println!("{} {}", r.oid.to_hex(), r.name);
        }
        let prereq_count = header.prerequisites.len();
        if prereq_count == 1 {
            println!("The bundle requires this ref:");
        } else if prereq_count > 1 {
            println!("The bundle requires these {} refs:", prereq_count);
        }
        for p in &header.prerequisites {
            println!("{} ", p.to_hex());
        }
        if header.prerequisites.is_empty() {
            println!("The bundle records a complete history.");
        }
        println!("The bundle uses this hash algorithm: sha1");
    }
    Ok(0)
}

fn cmd_list_heads(args: &[String]) -> Result<i32, CliError> {
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;
    for arg in args {
        if !end_opts && arg == "--" {
            end_opts = true;
            continue;
        }
        if !end_opts && arg.starts_with('-') {
            return Err(CliError::usage(format!(
                "unknown option '{}' for bundle list-heads",
                arg
            )));
        }
        positional.push(arg.clone());
    }
    let Some(file) = positional.first() else {
        return Err(CliError::usage(
            "usage: git bundle list-heads <file> [ref...]",
        ));
    };
    let filters = &positional[1..];
    let reader = BundleReader::open(Path::new(file))?;
    for r in &reader.header.refs {
        if filters.is_empty() || filters.iter().any(|f| f == &r.name) {
            println!("{} {}", r.oid.to_hex(), r.name);
        }
    }
    Ok(0)
}

fn cmd_unbundle(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;
    for arg in args {
        if !end_opts && arg == "--" {
            end_opts = true;
            continue;
        }
        if !end_opts && arg.starts_with('-') {
            return Err(CliError::usage(format!(
                "unknown option '{}' for bundle unbundle",
                arg
            )));
        }
        positional.push(arg.clone());
    }
    let Some(file) = positional.first() else {
        return Err(CliError::usage(
            "usage: git bundle unbundle <file> [ref...]",
        ));
    };
    let filters = &positional[1..];
    let repo = Repo::open(opts)?;
    let mut reader = BundleReader::open(Path::new(file))?;
    let header = reader.header.clone();
    let tmp_pack = extract_pack_to_objects(&mut reader, &repo.odb().objects_dir())?;
    if let Err(err) = install_bundle_pack(&repo.odb().objects_dir(), &tmp_pack) {
        let _ = fs::remove_file(&tmp_pack);
        return Err(err);
    }
    for r in &header.refs {
        if filters.is_empty() || filters.iter().any(|f| f == &r.name) {
            println!("{} {}", r.oid.to_hex(), r.name);
        }
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trip_and_pack_position() {
        let dir = unique_temp_dir("rgit_bundle_test").unwrap();
        let path = dir.join("x.bundle");
        let oid = ObjectId::from_hex("d2a6730a6568d3c66551a39d90d263ff603a341f").unwrap();
        let prereq = ObjectId::from_hex("a706a0eae05fc172aae5a72d7f32c1010a47f7b1").unwrap();
        {
            let mut f = File::create(&path).unwrap();
            write_bundle_header(
                &mut f,
                &[BundleRef {
                    oid,
                    name: "refs/heads/main".into(),
                }],
                &[prereq],
            )
            .unwrap();
            f.write_all(b"PACK\x00\x00\x00\x02rest").unwrap();
        }
        let mut reader = BundleReader::open(&path).unwrap();
        assert_eq!(reader.header.refs[0].oid, oid);
        assert_eq!(reader.header.refs[0].name, "refs/heads/main");
        assert_eq!(reader.header.prerequisites, vec![prereq]);
        let mut rest = Vec::new();
        reader.file.read_to_end(&mut rest).unwrap();
        assert_eq!(&rest, b"PACK\x00\x00\x00\x02rest");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_host_style_prerequisite_with_subject() {
        let dir = unique_temp_dir("rgit_bundle_prereq").unwrap();
        let path = dir.join("host.bundle");
        let head = ObjectId::from_hex("d2a6730a6568d3c66551a39d90d263ff603a341f").unwrap();
        let prereq = ObjectId::from_hex("a706a0eae05fc172aae5a72d7f32c1010a47f7b1").unwrap();
        {
            let mut f = File::create(&path).unwrap();
            // Host Git appends the commit subject (with spaces) to prerequisite lines.
            write!(
                f,
                "# v2 git bundle\n{} refs/heads/main\n-{} one\n\n",
                head.to_hex(),
                prereq.to_hex()
            )
            .unwrap();
            f.write_all(b"PACK\x00\x00\x00\x02rest").unwrap();
        }
        let mut reader = BundleReader::open(&path).unwrap();
        assert_eq!(reader.header.refs.len(), 1);
        assert_eq!(reader.header.refs[0].oid, head);
        assert_eq!(reader.header.prerequisites, vec![prereq]);
        let mut rest = Vec::new();
        reader.file.read_to_end(&mut rest).unwrap();
        assert_eq!(&rest, b"PACK\x00\x00\x00\x02rest");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_bundle_content_without_suffix() {
        let dir = unique_temp_dir("rgit_bundle_detect").unwrap();
        let plain = dir.join("b3");
        let not_bundle = dir.join("plain.txt");
        fs::write(&plain, b"# v2 git bundle\n\nPACK").unwrap();
        fs::write(&not_bundle, b"hello").unwrap();
        assert!(is_bundle_source(&plain));
        assert!(!is_bundle_source(&not_bundle));
        assert!(!is_bundle_source(&dir.join("missing")));
        let _ = fs::remove_dir_all(&dir);
    }
}
