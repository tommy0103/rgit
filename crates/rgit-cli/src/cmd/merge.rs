//! Merge, reset, branch, tag, stash, and rerere subcommands:
//! `merge`, `merge-file`, `merge-tree`, `merge-recursive`, `merge-recursive-ours`,
//! `merge-recursive-theirs`, `reset`, `branch`, `tag`, `stash`, `rerere`, plus the
//! `merge_after_fetch` composition hook for `pull`.

use crate::cli_util::{
    abbrev_oid, build_pathspec, checkout_tree_case_aware, core_ignorecase, peel_to_commit,
    peel_to_tree, quote_path_for_config, resolve_rev, CliError, IdentResolver,
};
use crate::cmd::diff::{render_tree_diff, DiffCliOpts};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_hash_zlib::Sha1;
use rgit_index_worktree::{
    status, CheckoutTreeOptions, EntryFlags, Index, IndexEntry, IndexWriteOptions, StatData,
    StatusOptions,
};
use rgit_merge_rebase::{
    abort_merge, apply_merge_to_worktree, clear_merge_state, is_merge_in_progress, merge_blobs,
    merge_commits, merge_trees, reset_with_reflog_label, stash_store, write_merge_state,
    BlobMergeOptions, ConflictStyle, MergeFavor, MergeOptions, MergeResult, MergeState,
    MergeStatus, ResetKind, ResetOptions,
};
use rgit_object::{
    compare_tree_names, hash_object, Commit, FileMode, ObjectId, ObjectKind, Signature, Tree,
    TreeEntry,
};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, IgnoreStack, RefName};
use rgit_revwalk_diff::{
    diff_blobs, is_ancestor, merge_base_octopus, DiffAlgorithm, DiffOptions, LineKind, RevWalk,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::Path;

/// Empty tree canonical SHA-1 (`tree 0\0`).
const EMPTY_TREE_HEX: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

/// Options passed from `cmd::transport`'s `pull` into [`merge_after_fetch`].
#[derive(Clone, Debug, Default)]
pub struct PullMergeOpts {
    /// Refuse non-fast-forward merges (`--ff-only`).
    pub ff_only: bool,
    /// Always create a merge commit (`--no-ff`).
    pub no_ff: bool,
    /// Squash merged changes without creating a merge commit (`--squash`).
    pub squash: bool,
    /// Perform the merge without committing (`--no-commit`).
    pub no_commit: bool,
    /// Allow merging unrelated histories (`--allow-unrelated-histories`).
    pub allow_unrelated_histories: bool,
    /// Optional explicit strategy name (`-s <strategy>`).
    pub strategy: Option<String>,
    /// Strategy options (`-X <option>`).
    pub strategy_opts: Vec<String>,
    /// Optional custom merge commit message (`-m <msg>`).
    pub message: Option<String>,
    /// Automatically stash/unstash dirty worktree (`--autostash`).
    pub autostash: bool,
    /// Quiet output (`-q`).
    pub quiet: bool,
    /// Verbose output (`-v`).
    pub verbose: bool,
}

/// Integrates a fetched commit into `HEAD` using the merge engine (called by `git pull`).
pub fn merge_after_fetch(
    repo: &mut Repo,
    fetch_head: &ObjectId,
    label: &str,
    opts: &PullMergeOpts,
) -> Result<i32, CliError> {
    let ff_mode = if opts.ff_only {
        FfMode::Only
    } else if opts.no_ff {
        FfMode::Never
    } else {
        resolve_ff_mode_from_config(repo.config())
    };
    let fh_desc = if label.starts_with("branch '")
        || label.starts_with("tag '")
        || label.starts_with("remote-tracking branch '")
        || label.contains(" of ")
    {
        Some(label.to_string())
    } else {
        None
    };
    let req = MergeRequest {
        ff_mode,
        squash: opts.squash,
        no_commit: opts.no_commit,
        messages: opts.message.clone().into_iter().collect(),
        strategy: opts.strategy.clone(),
        strategy_opts: opts.strategy_opts.clone(),
        allow_unrelated_histories: opts.allow_unrelated_histories,
        signoff: false,
        show_stat: None,
        log_count: None,
        overwrite_ignore: true,
        cleanup: None,
        autostash: Some(opts.autostash),
        rerere_autoupdate: None,
        into_name: None,
        quiet: opts.quiet,
        verbose: opts.verbose,
        heads: vec![(*fetch_head, label.to_string(), fh_desc)],
    };
    execute_merge(repo, &req)
}

/// Dispatches merge, reset, branch, tag, stash, and rerere subcommands.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "merge" => cmd_merge(opts, args),
        "merge-file" => cmd_merge_file(opts, args),
        "merge-tree" => cmd_merge_tree(opts, args),
        "merge-recursive" => cmd_merge_recursive(opts, args, MergeFavor::None),
        "merge-recursive-ours" => cmd_merge_recursive(opts, args, MergeFavor::Ours),
        "merge-recursive-theirs" => cmd_merge_recursive(opts, args, MergeFavor::Theirs),
        "reset" => crate::cmd::reset::cmd_reset(opts, args),
        "branch" => crate::cmd::branch::cmd_branch(opts, args),
        "tag" => crate::cmd::branch::cmd_tag(opts, args),
        "stash" => crate::cmd::stash::cmd_stash(opts, args),
        "rerere" => cmd_rerere(opts, args),
        _ => Err(CliError::new(
            129,
            format!("fatal: unknown merge command '{}'", command),
        )),
    }
}

// ===========================================================================
// Shared helpers
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CleanupMode {
    Strip,
    Whitespace,
    Verbatim,
    Scissors,
}

pub(crate) fn resolve_cleanup_mode(config: &Config, explicit: Option<&str>, default_mode: CleanupMode) -> Result<CleanupMode, CliError> {
    let raw = explicit
        .map(str::to_string)
        .or_else(|| config.get("commit.cleanup"));
    match raw.as_deref() {
        None | Some("default") => Ok(default_mode),
        Some("strip") => Ok(CleanupMode::Strip),
        Some("whitespace") => Ok(CleanupMode::Whitespace),
        Some("verbatim") => Ok(CleanupMode::Verbatim),
        Some("scissors") => Ok(CleanupMode::Scissors),
        Some(other) => Err(CliError::fatal(format!("Invalid cleanup mode {}", other))),
    }
}

pub(crate) fn comment_char_from_config(config: &Config) -> char {
    config
        .get("core.commentchar")
        .and_then(|s| s.chars().next())
        .filter(|&c| c != '\n' && c != '\r')
        .unwrap_or('#')
}

pub(crate) fn cleanup_message(raw: &str, mode: CleanupMode, comment_char: char) -> String {
    if mode == CleanupMode::Verbatim {
        return raw.to_string();
    }
    let marker = format!("{} ------------------------ >8 ------------------------", comment_char);
    let mut kept_lines: Vec<&str> = Vec::new();
    for line in raw.lines() {
        let trimmed_end = line.trim_end_matches([' ', '\t', '\r']);
        if mode == CleanupMode::Scissors && trimmed_end.starts_with(&marker) {
            break;
        }
        if mode == CleanupMode::Strip && trimmed_end.starts_with(comment_char) {
            continue;
        }
        kept_lines.push(trimmed_end);
    }

    // Remove leading/trailing empty lines and collapse consecutive blank lines.
    let mut out_lines: Vec<&str> = Vec::new();
    let mut prev_blank = true;
    for l in kept_lines {
        let is_blank = l.is_empty();
        if is_blank && prev_blank {
            continue;
        }
        out_lines.push(l);
        prev_blank = is_blank;
    }
    while out_lines.last().is_some_and(|l| l.is_empty()) {
        out_lines.pop();
    }
    if out_lines.is_empty() {
        String::new()
    } else {
        let mut s = out_lines.join("\n");
        s.push('\n');
        s
    }
}

fn append_signoff(msg: &str, committer: &Signature) -> String {
    let trailer = format!("Signed-off-by: {} <{}>", committer.name(), committer.email());
    if msg.lines().any(|l| l.trim() == trailer) {
        return msg.to_string();
    }
    let mut out = msg.trim_end_matches('\n').to_string();
    if !out.is_empty() {
        // Check if last paragraph already looks like trailers.
        let last_para = out.rsplit("\n\n").next().unwrap_or("");
        let has_trailers = !last_para.is_empty()
            && last_para.lines().all(|l| {
                l.contains(": ")
                    && l.split_once(": ")
                        .is_some_and(|(k, _)| !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
            });
        if has_trailers {
            out.push('\n');
        } else {
            out.push_str("\n\n");
        }
    }
    out.push_str(&trailer);
    out.push('\n');
    out
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    crate::cmd::setup::write_file_atomic_locked(path, bytes)
}

fn remove_if_exists(path: &Path) -> Result<(), CliError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(CliError::from(e)),
    }
}

pub(crate) fn read_file_or_stdin(spec: &str) -> Result<String, CliError> {
    if spec == "-" {
        let mut s = String::new();
        io::stdin().read_to_string(&mut s)?;
        Ok(s)
    } else {
        fs::read_to_string(spec)
            .map_err(|e| CliError::fatal(format!("could not read '{}': {}", spec, e)))
    }
}

pub(crate) fn empty_tree_oid() -> ObjectId {
    ObjectId::from_hex(EMPTY_TREE_HEX).expect("valid empty tree oid")
}

pub(crate) fn flatten_tree_leaves(odb: &Odb, tree_id: &ObjectId) -> Result<BTreeMap<Vec<u8>, (FileMode, ObjectId)>, CliError> {
    let mut out = BTreeMap::new();
    flatten_tree_rec(odb, tree_id, &[], &mut out)?;
    Ok(out)
}

fn flatten_tree_rec(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &[u8],
    out: &mut BTreeMap<Vec<u8>, (FileMode, ObjectId)>,
) -> Result<(), CliError> {
    let Some(obj) = odb.read(tree_id)? else {
        return Err(CliError::fatal(format!("missing tree object {}", tree_id)));
    };
    if obj.kind() != ObjectKind::Tree {
        return Err(CliError::fatal(format!("object {} is not a tree", tree_id)));
    }
    let tree = Tree::parse(obj.data())?;
    for entry in tree.entries() {
        let mut path = Vec::with_capacity(prefix.len() + 1 + entry.name().len());
        if !prefix.is_empty() {
            path.extend_from_slice(prefix);
            path.push(b'/');
        }
        path.extend_from_slice(entry.name());
        if entry.mode() == FileMode::Tree {
            flatten_tree_rec(odb, entry.id(), &path, out)?;
        } else {
            out.insert(path, (entry.mode(), *entry.id()));
        }
    }
    Ok(())
}

pub(crate) fn read_commit(odb: &Odb, oid: &ObjectId) -> Result<Commit, CliError> {
    let obj = odb
        .read(oid)?
        .ok_or_else(|| CliError::fatal(format!("missing commit object {}", oid)))?;
    if obj.kind() != ObjectKind::Commit {
        return Err(CliError::fatal(format!("object {} is not a commit", oid)));
    }
    Commit::parse(obj.data()).map_err(CliError::from)
}

fn render_merge_stat(repo: &Repo, old_tree: Option<&ObjectId>, new_tree: &ObjectId) -> Result<(), CliError> {
    let mut diff_opts = DiffCliOpts::default();
    diff_opts.stat = true;
    diff_opts.any_format_explicit = true;
    let mut out = io::stdout().lock();
    let _ = render_tree_diff(repo, old_tree, Some(new_tree), None, &diff_opts, &mut out)?;
    Ok(())
}

fn update_head_to_commit(
    repo: &Repo,
    new_oid: &ObjectId,
    reflog_msg: &str,
    record_orig_head: bool,
) -> Result<(), CliError> {
    let head = repo.refs().read_head()?;
    let old_oid = head.id();
    if record_orig_head {
        if let Some(old) = old_oid {
            write_file_atomic(
                &repo.paths().git_dir().join("ORIG_HEAD"),
                format!("{}\n", old.to_hex()).as_bytes(),
            )?;
        }
    }
    let head_ref = RefName::new("HEAD")?;
    match head {
        Head::Attached { refname, .. } | Head::Unborn { refname } => {
            let branch_ref = RefName::new(&refname)?;
            repo.refs()
                .update(&branch_ref, new_oid, old_oid.as_ref(), Some(reflog_msg))?;
            // Also append HEAD reflog entry.
            let who = IdentResolver::new(repo.config())
                .resolve_committer(None)
                .unwrap_or_else(|_| {
                    Signature::new(
                        "rgit",
                        "rgit@localhost",
                        rgit_object::Timestamp::new(0, 0),
                    )
                });
            let _ = repo.refs().append_reflog(
                "HEAD",
                &old_oid.unwrap_or_else(ObjectId::null),
                new_oid,
                &who,
                reflog_msg,
            );
        }
        Head::Detached { id } => {
            repo.refs()
                .update_no_deref(&head_ref, new_oid, Some(&id), Some(reflog_msg))?;
        }
    }
    Ok(())
}

pub(crate) fn glob_match_pattern(pattern: &str, text: &str, icase: bool) -> bool {
    let (p, t) = if icase {
        (
            pattern.to_ascii_lowercase().into_bytes(),
            text.to_ascii_lowercase().into_bytes(),
        )
    } else {
        (pattern.as_bytes().to_vec(), text.as_bytes().to_vec())
    };
    fnrec(&p, &t)
}

fn fnrec(p: &[u8], t: &[u8]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && p[pi] == b'*' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if pi < p.len() && p[pi] == b'?' {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'\\' && pi + 1 < p.len() {
            if p[pi + 1] == t[ti] {
                pi += 2;
                ti += 1;
            } else if let Some(sp) = star_p {
                pi = sp + 1;
                star_t += 1;
                ti = star_t;
            } else {
                return false;
            }
        } else if pi < p.len() && p[pi] == b'[' {
            if let Some((matched, next_pi)) = match_char_class(p, pi, t[ti]) {
                if matched {
                    pi = next_pi;
                    ti += 1;
                    continue;
                }
            } else if p[pi] == t[ti] {
                pi += 1;
                ti += 1;
                continue;
            }
            if let Some(sp) = star_p {
                pi = sp + 1;
                star_t += 1;
                ti = star_t;
            } else {
                return false;
            }
        } else if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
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

fn match_char_class(p: &[u8], start: usize, ch: u8) -> Option<(bool, usize)> {
    let mut i = start + 1;
    if i >= p.len() {
        return None;
    }
    let negate = p[i] == b'!' || p[i] == b'^';
    if negate {
        i += 1;
    }
    let mut matched = false;
    let first = i;
    while i < p.len() {
        if p[i] == b']' && i > first {
            return Some((if negate { !matched } else { matched }, i + 1));
        }
        if i + 2 < p.len() && p[i + 1] == b'-' && p[i + 2] != b']' {
            if ch >= p[i] && ch <= p[i + 2] {
                matched = true;
            }
            i += 3;
        } else {
            if ch == p[i] {
                matched = true;
            }
            i += 1;
        }
    }
    None
}

pub(crate) fn compute_ahead_behind(odb: &Odb, local: &ObjectId, upstream: &ObjectId) -> Result<(usize, usize), CliError> {
    if local == upstream {
        return Ok((0, 0));
    }
    let mut w_ahead = RevWalk::new(odb);
    w_ahead.push(*local);
    w_ahead.hide(*upstream);
    let mut ahead = 0usize;
    while w_ahead.next()?.is_some() {
        ahead += 1;
    }
    let mut w_behind = RevWalk::new(odb);
    w_behind.push(*upstream);
    w_behind.hide(*local);
    let mut behind = 0usize;
    while w_behind.next()?.is_some() {
        behind += 1;
    }
    Ok((ahead, behind))
}

pub(crate) fn compare_version_refname(a: &str, b: &str) -> Ordering {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let (mut i, mut j) = (0usize, 0usize);
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let si = i;
            while i < ab.len() && ab[i].is_ascii_digit() {
                i += 1;
            }
            let sj = j;
            while j < bb.len() && bb[j].is_ascii_digit() {
                j += 1;
            }
            let da = &ab[si..i];
            let db = &bb[sj..j];
            let na = da.iter().position(|&c| c != b'0').unwrap_or(da.len());
            let nb = db.iter().position(|&c| c != b'0').unwrap_or(db.len());
            let sa = &da[na..];
            let sb = &db[nb..];
            match sa.len().cmp(&sb.len()).then_with(|| sa.cmp(sb)) {
                Ordering::Equal => {
                    if da.len() != db.len() {
                        return da.len().cmp(&db.len());
                    }
                }
                other => return other,
            }
        } else {
            match ab[i].cmp(&bb[j]) {
                Ordering::Equal => {
                    i += 1;
                    j += 1;
                }
                other => return other,
            }
        }
    }
    ab.len().cmp(&bb.len())
}

// ===========================================================================
// 1. `git merge` and `merge_after_fetch`
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FfMode {
    Allow,
    Never,
    Only,
}

fn resolve_ff_mode_from_config(config: &Config) -> FfMode {
    match config.get("merge.ff").as_deref() {
        Some(v) if v.eq_ignore_ascii_case("only") => FfMode::Only,
        Some(v) if matches!(v.to_ascii_lowercase().as_str(), "false" | "no" | "off" | "0") => {
            FfMode::Never
        }
        _ => FfMode::Allow,
    }
}

struct MergeRequest {
    ff_mode: FfMode,
    squash: bool,
    no_commit: bool,
    messages: Vec<String>,
    strategy: Option<String>,
    strategy_opts: Vec<String>,
    allow_unrelated_histories: bool,
    signoff: bool,
    show_stat: Option<bool>,
    log_count: Option<usize>,
    overwrite_ignore: bool,
    cleanup: Option<String>,
    autostash: Option<bool>,
    rerere_autoupdate: Option<bool>,
    into_name: Option<String>,
    quiet: bool,
    verbose: bool,
    heads: Vec<(ObjectId, String, Option<String>)>,
}

fn cmd_merge(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut repo = Repo::open(opts)?;
    let _ = repo.work_tree()?;

    let mut abort = false;
    let mut cont = false;
    let mut quit = false;
    let mut ff_mode: Option<FfMode> = None;
    let mut squash = false;
    let mut no_commit = false;
    let mut messages: Vec<String> = Vec::new();
    let mut strategy: Option<String> = None;
    let mut strategy_opts: Vec<String> = Vec::new();
    let mut allow_unrelated = false;
    let mut signoff = false;
    let mut show_stat: Option<bool> = None;
    let mut log_count: Option<usize> = None;
    let mut overwrite_ignore = true;
    let mut cleanup: Option<String> = None;
    let mut autostash: Option<bool> = None;
    let mut rerere_autoupdate: Option<bool> = None;
    let mut into_name: Option<String> = None;
    let mut quiet = false;
    let mut verbose = false;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if after_dd {
            positional.push(arg.to_string());
            i += 1;
            continue;
        }
        match arg {
            "--" => after_dd = true,
            "--abort" => abort = true,
            "--continue" => cont = true,
            "--quit" => quit = true,
            "--ff" => ff_mode = Some(FfMode::Allow),
            "--no-ff" => ff_mode = Some(FfMode::Never),
            "--ff-only" => ff_mode = Some(FfMode::Only),
            "--squash" => squash = true,
            "--no-squash" => squash = false,
            "--no-commit" => no_commit = true,
            "--commit" => no_commit = false,
            "-m" | "--message" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-m' requires a value"))?;
                messages.push(v.clone());
            }
            "-F" | "--file" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-F' requires a value"))?;
                messages.push(read_file_or_stdin(v)?);
            }
            "-s" | "--strategy" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-s' requires a value"))?;
                strategy = Some(v.clone());
            }
            "-X" | "--strategy-option" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-X' requires a value"))?;
                strategy_opts.push(v.clone());
            }
            "--allow-unrelated-histories" => allow_unrelated = true,
            "--no-allow-unrelated-histories" => allow_unrelated = false,
            "--signoff" => signoff = true,
            "--no-signoff" => signoff = false,
            "--stat" | "--summary" => show_stat = Some(true),
            "-n" | "--no-stat" | "--no-summary" => show_stat = Some(false),
            "--log" => log_count = Some(20),
            "--no-log" => log_count = Some(0),
            "--overwrite-ignore" => overwrite_ignore = true,
            "--no-overwrite-ignore" => overwrite_ignore = false,
            "-e" | "--edit" | "--no-edit" => {}
            "--autostash" => autostash = Some(true),
            "--no-autostash" => autostash = Some(false),
            "--rerere-autoupdate" => rerere_autoupdate = Some(true),
            "--no-rerere-autoupdate" => rerere_autoupdate = Some(false),
            "--progress" | "--no-progress" | "--verify" | "--no-verify"
            | "--no-verify-signatures" | "--no-gpg-sign" => {}
            "--verify-signatures" | "-S" | "--gpg-sign" => {
                return Err(CliError::fatal("GPG signing/verification is not supported"));
            }
            "-q" | "--quiet" => quiet = true,
            "-v" | "--verbose" => verbose = true,
            "--cleanup" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--cleanup' requires a value"))?;
                cleanup = Some(v.clone());
            }
            "--into-name" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--into-name' requires a value"))?;
                into_name = Some(v.clone());
            }
            s if s.starts_with("--message=") => messages.push(s["--message=".len()..].to_string()),
            s if s.starts_with("-m") && s.len() > 2 => messages.push(s[2..].to_string()),
            s if s.starts_with("--file=") => {
                messages.push(read_file_or_stdin(&s["--file=".len()..])?);
            }
            s if s.starts_with("-F") && s.len() > 2 => {
                messages.push(read_file_or_stdin(&s[2..])?);
            }
            s if s.starts_with("--strategy=") => {
                strategy = Some(s["--strategy=".len()..].to_string());
            }
            s if s.starts_with("-s") && s.len() > 2 => {
                strategy = Some(s[2..].to_string());
            }
            s if s.starts_with("--strategy-option=") => {
                strategy_opts.push(s["--strategy-option=".len()..].to_string());
            }
            s if s.starts_with("-X") && s.len() > 2 => {
                strategy_opts.push(s[2..].to_string());
            }
            s if s.starts_with("--log=") => {
                let n = s["--log=".len()..]
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --log value '{}'", s)))?;
                log_count = Some(n);
            }
            s if s.starts_with("--cleanup=") => {
                cleanup = Some(s["--cleanup=".len()..].to_string());
            }
            s if s.starts_with("--into-name=") => {
                into_name = Some(s["--into-name=".len()..].to_string());
            }
            s if s.starts_with("--gpg-sign=") => {
                return Err(CliError::fatal("GPG signing is not supported"));
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => positional.push(arg.to_string()),
        }
        i += 1;
    }

    let action_count = (abort as u8) + (cont as u8) + (quit as u8);
    if action_count > 1 {
        return Err(CliError::fatal(
            "options '--abort', '--continue', and '--quit' cannot be used together",
        ));
    }

    if abort {
        if !positional.is_empty() {
            return Err(CliError::fatal("You cannot combine --abort with commit arguments."));
        }
        abort_merge(repo.paths(), repo.odb())?;
        restore_merge_autostash(&repo)?;
        return Ok(0);
    }

    if quit {
        if !positional.is_empty() {
            return Err(CliError::fatal("You cannot combine --quit with commit arguments."));
        }
        clear_merge_state(repo.paths())?;
        let _ = remove_if_exists(&repo.paths().git_dir().join("MERGE_AUTOSTASH"));
        return Ok(0);
    }

    if cont {
        if !positional.is_empty() {
            return Err(CliError::fatal("You cannot combine --continue with commit arguments."));
        }
        return finish_merge_continue(&repo, cleanup.as_deref(), signoff, quiet);
    }

    // Refuse starting a new merge while unmerged entries exist or a merge is in progress.
    if repo.paths().index_path().exists() {
        if let Ok(idx) = Index::read(&repo.paths().index_path()) {
            if idx.has_conflicts() {
                eprintln!("error: Merging is not possible because you have unmerged files.");
                eprintln!("hint: Fix them up in the work tree, and then use 'git add/rm <file>'");
                eprintln!("hint: as appropriate to mark resolution and make a commit.");
                return Err(CliError::fatal("Exiting because of an unresolved conflict."));
            }
        }
    }
    if is_merge_in_progress(repo.paths()) {
        return Err(CliError::fatal(
            "You have not concluded your merge (MERGE_HEAD exists).\n\
             hint: Please, commit your changes before merging.",
        ));
    }

    if squash && ff_mode == Some(FfMode::Never) {
        return Err(CliError::fatal("You cannot combine --squash with --no-ff."));
    }

    // Resolve heads to merge.
    let mut heads: Vec<(ObjectId, String, Option<String>)> = Vec::new();
    if positional.is_empty() {
        heads = resolve_default_merge_heads(&repo)?;
        if heads.is_empty() {
            return Err(CliError::fatal(
                "No remote for the current branch and no FETCH_HEAD entries to merge.",
            ));
        }
    } else {
        for spec in &positional {
            let eff_spec = if spec == "-" { "@{-1}" } else { spec.as_str() };
            let expanded = crate::cmd::rev_parse::try_expand_at_shorthand(&repo, eff_spec)?;
            let oid = crate::cmd::rev_parse::resolve_rev_extended(&repo, None, eff_spec)
                .map_err(|_| CliError::fatal(format!("merge: {} - not something we can merge", spec)))?;
            let cid = peel_to_commit(repo.odb(), &oid)
                .map_err(|_| CliError::fatal(format!("merge: {} - not something we can merge", spec)))?;
            let (label, desc) = match expanded {
                Some((full_ref, tail)) if tail.is_empty() => {
                    if let Some(br) = full_ref.strip_prefix("refs/heads/") {
                        (br.to_string(), Some(format!("branch '{}'", br)))
                    } else if let Some(rem) = full_ref.strip_prefix("refs/remotes/") {
                        (
                            rem.to_string(),
                            Some(format!("remote-tracking branch '{}'", rem)),
                        )
                    } else {
                        (full_ref, None)
                    }
                }
                Some((full_ref, tail)) if tail.starts_with('~') || tail.starts_with('^') => {
                    if let Some(br) = full_ref.strip_prefix("refs/heads/") {
                        (
                            format!("{}{}", br, tail),
                            Some(format!("branch '{}' (early part)", br)),
                        )
                    } else if let Some(rem) = full_ref.strip_prefix("refs/remotes/") {
                        (
                            format!("{}{}", rem, tail),
                            Some(format!("remote-tracking branch '{}' (early part)", rem)),
                        )
                    } else {
                        (format!("{}{}", full_ref, tail), None)
                    }
                }
                _ => (spec.clone(), None),
            };
            heads.push((cid, label, desc));
        }
    }

    let effective_ff = ff_mode.unwrap_or_else(|| resolve_ff_mode_from_config(repo.config()));
    let req = MergeRequest {
        ff_mode: effective_ff,
        squash,
        no_commit,
        messages,
        strategy,
        strategy_opts,
        allow_unrelated_histories: allow_unrelated,
        signoff,
        show_stat,
        log_count,
        overwrite_ignore,
        cleanup,
        autostash,
        rerere_autoupdate,
        into_name,
        quiet,
        verbose,
        heads,
    };

    execute_merge(&mut repo, &req)
}

fn resolve_default_merge_heads(repo: &Repo) -> Result<Vec<(ObjectId, String, Option<String>)>, CliError> {
    // 1. Check `.git/FETCH_HEAD` for entries without `not-for-merge`.
    let fh_path = repo.paths().git_dir().join("FETCH_HEAD");
    if fh_path.is_file() {
        let text = fs::read_to_string(&fh_path)?;
        let mut out = Vec::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() >= 3 && parts[1] != "not-for-merge" {
                if let Ok(oid) = ObjectId::from_hex(parts[0].trim()) {
                    if let Ok(cid) = peel_to_commit(repo.odb(), &oid) {
                        let desc = parts[2].trim().to_string();
                        out.push((cid, desc.clone(), Some(desc)));
                    }
                }
            }
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }

    // 2. Fall back to configured upstream for current branch (`merge.defaultToUpstream`, default true).
    let default_upstream = repo
        .config()
        .get_bool("merge.defaulttoupstream")
        .and_then(|r| r.ok())
        .unwrap_or(true);
    if default_upstream {
        if let Head::Attached { refname, .. } = repo.refs().read_head()? {
            if let Some(short) = refname.strip_prefix("refs/heads/") {
                if let Some(up_ref) = crate::cmd::branch::resolve_branch_upstream_fullref(repo.config(), short) {
                    if let Some(oid) = repo.refs().resolve(&up_ref)? {
                        let cid = peel_to_commit(repo.odb(), &oid)?;
                        let label = up_ref
                            .strip_prefix("refs/remotes/")
                            .or_else(|| up_ref.strip_prefix("refs/heads/"))
                            .unwrap_or(&up_ref)
                            .to_string();
                        return Ok(vec![(cid, label, None)]);
                    }
                }
            }
        }
    }

    Ok(Vec::new())
}

fn execute_merge(repo: &mut Repo, req: &MergeRequest) -> Result<i32, CliError> {
    let index = repo.index()?;
    if index.has_conflicts() {
        return Err(CliError::fatal(
            "Merging is not possible because you have unmerged files.",
        ));
    }

    // Determine autostash setting.
    let use_autostash = req.autostash.unwrap_or_else(|| {
        repo.config()
            .get_bool("merge.autostash")
            .and_then(|r| r.ok())
            .unwrap_or(false)
    });

    if use_autostash {
        maybe_create_merge_autostash(repo, req.quiet)?;
    }

    let head = repo.refs().read_head()?;
    let head_oid = head.id();

    // Unborn HEAD: fast-forward directly to the single target commit.
    if head_oid.is_none() {
        if req.heads.len() != 1 {
            return Err(CliError::fatal(
                "Can merge only exactly one commit into empty head",
            ));
        }
        let (target_oid, ref target_label, _) = req.heads[0];
        let target_commit = read_commit(repo.odb(), &target_oid)?;
        let mut idx = repo.index()?;
        ensure_unborn_worktree_safe(repo, &idx, target_commit.tree(), req.overwrite_ignore)?;
        checkout_tree_case_aware(
            repo,
            &mut idx,
            None,
            target_commit.tree(),
            &CheckoutTreeOptions::safe(),
        )?;
        crate::cmd::index::clear_reuc_extension(&mut idx);
        idx.write_and_update_mtime(&repo.paths().index_path(), &IndexWriteOptions::default())?;
        if !req.squash {
            update_head_to_commit(
                repo,
                &target_oid,
                &format!("merge {}: initial", target_label),
                false,
            )?;
        }
        if use_autostash {
            restore_merge_autostash(repo)?;
        }
        return Ok(0);
    }

    let head_oid = head_oid.unwrap();
    let head_commit = read_commit(repo.odb(), &head_oid)?;
    let head_tree = *head_commit.tree();

    let show_stat = req.show_stat.unwrap_or_else(|| {
        repo.config()
            .get_bool("merge.stat")
            .and_then(|r| r.ok())
            .unwrap_or(true)
    });

    // Check up-to-date across all heads.
    let mut all_up_to_date = true;
    for (h_oid, _, _) in &req.heads {
        if !is_ancestor(repo.odb(), h_oid, &head_oid)? {
            all_up_to_date = false;
            break;
        }
    }
    if all_up_to_date {
        if !req.quiet {
            println!("Already up to date.");
        }
        if use_autostash {
            restore_merge_autostash(repo)?;
        }
        return Ok(0);
    }

    // Reduce redundant heads: drop any head that is an ancestor of HEAD or of another head.
    let reduced_heads = reduce_merge_heads(repo.odb(), &head_oid, &req.heads)?;
    let heads_for_merge: &[(ObjectId, String, Option<String>)] = if reduced_heads.is_empty() {
        &req.heads
    } else {
        &reduced_heads
    };

    let effective_strategy = req.strategy.as_deref().unwrap_or(if heads_for_merge.len() > 1 {
        "octopus"
    } else {
        "ort"
    });

    // Single-head fast-forward check.
    if heads_for_merge.len() == 1 && effective_strategy != "ours" {
        let (remote_oid, ref remote_label, _) = heads_for_merge[0];
        if is_ancestor(repo.odb(), &head_oid, &remote_oid)? {
            if req.squash || req.ff_mode != FfMode::Never {
                let remote_commit = read_commit(repo.odb(), &remote_oid)?;
                let mut idx = repo.index()?;
                ensure_worktree_safe_for_tree_switch(
                    repo,
                    &idx,
                    &head_tree,
                    remote_commit.tree(),
                    req.overwrite_ignore,
                )?;
                checkout_tree_case_aware(
                    repo,
                    &mut idx,
                    Some(&head_tree),
                    remote_commit.tree(),
                    &CheckoutTreeOptions::safe(),
                )?;
                crate::cmd::index::clear_reuc_extension(&mut idx);
                idx.write_and_update_mtime(&repo.paths().index_path(), &IndexWriteOptions::default())?;
                let old_short = abbrev_oid(repo.odb(), repo.config(), &head_oid, None);
                let new_short = abbrev_oid(repo.odb(), repo.config(), &remote_oid, None);
                if !req.quiet {
                    println!("Updating {}..{}", old_short, new_short);
                    println!("Fast-forward");
                }
                if req.squash {
                    let squash_msg = build_squash_message(repo, &head_oid, heads_for_merge)?;
                    write_file_atomic(
                        &repo.paths().git_dir().join("SQUASH_MSG"),
                        squash_msg.as_bytes(),
                    )?;
                    if !req.quiet {
                        println!("Squash commit -- not updating HEAD");
                    }
                } else {
                    update_head_to_commit(
                        repo,
                        &remote_oid,
                        &format!("merge {}: Fast-forward", remote_label),
                        true,
                    )?;
                }
                if show_stat && !req.quiet {
                    render_merge_stat(repo, Some(&head_tree), remote_commit.tree())?;
                }
                if use_autostash {
                    restore_merge_autostash(repo)?;
                }
                return Ok(0);
            }
        } else if req.ff_mode == FfMode::Only {
            if use_autostash {
                let _ = restore_merge_autostash(repo);
            }
            return Err(CliError::fatal(
                "Not possible to fast-forward, aborting.",
            ));
        }
    } else if req.ff_mode == FfMode::Only {
        if use_autostash {
            let _ = restore_merge_autostash(repo);
        }
        return Err(CliError::fatal(
            "Not possible to fast-forward, aborting.",
        ));
    }

    // Clear any stale `REUC` resolve-undo info upfront when starting a merge (`t2030.3`).
    {
        if let Ok(mut cur_idx) = repo.index() {
            if crate::cmd::index::clear_reuc_extension(&mut cur_idx) {
                let _ = cur_idx.write_and_update_mtime(
                    &repo.paths().index_path(),
                    &IndexWriteOptions::default(),
                );
            }
        }
    }

    // Strategy: `ours` — keep HEAD's exact tree and record all remote heads as parents.
    if effective_strategy == "ours" {
        let parents: Vec<ObjectId> = std::iter::once(head_oid)
            .chain(req.heads.iter().map(|(id, _, _)| *id))
            .collect();
        let msg = build_merge_commit_message(repo, &head_oid, req)?;
        if req.squash {
            write_file_atomic(&repo.paths().git_dir().join("SQUASH_MSG"), msg.as_bytes())?;
            if !req.quiet {
                println!("Squash commit -- not updating HEAD");
            }
        } else if req.no_commit {
            let state = MergeState {
                merge_heads: req.heads.iter().map(|(id, _, _)| *id).collect(),
                orig_head: Some(head_oid),
                message: msg,
                no_ff: req.ff_mode == FfMode::Never,
                auto_merge: Some(head_tree),
                conflict_paths: Vec::new(),
            };
            write_merge_state(repo.paths(), &state)?;
            if !req.quiet {
                println!("Automatic merge went well; stopped before committing as requested");
            }
        } else {
            let commit_oid = create_commit_object(repo, head_tree, parents, &msg)?;
            let label = req
                .heads
                .iter()
                .map(|(_, l, _)| l.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            update_head_to_commit(
                repo,
                &commit_oid,
                &format!("merge {}: Merge made by the 'ours' strategy.", label),
                true,
            )?;
            clear_merge_state(repo.paths())?;
            if !req.quiet {
                println!("Merge made by the 'ours' strategy.");
            }
        }
        if use_autostash {
            restore_merge_autostash(repo)?;
        }
        return Ok(0);
    }

    // Strategy: `octopus` (or multiple remote heads).
    if heads_for_merge.len() > 1 || effective_strategy == "octopus" {
        return execute_octopus_merge(repo, &head_oid, &head_tree, req, show_stat, use_autostash);
    }

    // Standard 2-parent merge (`ort`, `recursive`, `resolve`).
    match effective_strategy {
        "ort" | "recursive" | "resolve" => {}
        other => {
            return Err(CliError::fatal(format!(
                "Could not find merge strategy '{}'.",
                other
            )));
        }
    }

    let (remote_oid, ref remote_label, _) = heads_for_merge[0];
    let merge_opts = build_merge_options(repo.config(), effective_strategy, &req.strategy_opts, req.allow_unrelated_histories, "HEAD", remote_label)?;

    // Upstream Git refuses 3-way merge when the index has staged changes relative to HEAD.
    {
        let cur_idx = repo.index()?;
        check_index_clean_for_merge(repo, &cur_idx, &head_tree)?;
    }

    let mut result = merge_commits(repo.odb(), &head_oid, &remote_oid, &merge_opts)?;

    if result.status == MergeStatus::Unrelated {
        if use_autostash {
            let _ = restore_merge_autostash(repo);
        }
        return Err(CliError::fatal("refusing to merge unrelated histories"));
    }

    // Pre-flight worktree safety check before applying merge tree to worktree.
    if let Some(ref res_tree) = result.tree {
        let cur_idx = repo.index()?;
        ensure_worktree_safe_for_tree_switch(
            repo,
            &cur_idx,
            &head_tree,
            res_tree,
            req.overwrite_ignore,
        )?;
    }

    // Print merge messages.
    if !req.quiet || result.status == MergeStatus::Conflicts {
        for m in &result.messages {
            println!("{}", m);
        }
    }

    apply_merge_to_worktree(repo.paths(), repo.odb(), &mut result)?;
    enforce_core_symlinks_false_after_merge(repo, &result)?;

    let msg = build_merge_commit_message(repo, &head_oid, req)?;

    if result.status == MergeStatus::Conflicts {
        // Optional rerere auto-record / auto-resolve.
        let rerere_autoupdate = req.rerere_autoupdate.unwrap_or_else(|| {
            repo.config()
                .get_bool("rerere.autoupdate")
                .and_then(|r| r.ok())
                .unwrap_or(false)
        });
        let _ = run_rerere_auto(repo, rerere_autoupdate);

        if req.squash {
            let squash_msg = build_squash_message(repo, &head_oid, &req.heads)?;
            write_file_atomic(
                &repo.paths().git_dir().join("SQUASH_MSG"),
                squash_msg.as_bytes(),
            )?;
        } else {
            let state = MergeState::from_merge_result(
                Some(head_oid),
                remote_oid,
                msg,
                req.ff_mode == FfMode::Never,
                &result,
            );
            write_merge_state(repo.paths(), &state)?;
        }
        return Ok(1);
    }

    // Clean merge!
    let res_tree = result
        .tree
        .ok_or_else(|| CliError::fatal("clean merge produced no tree"))?;

    if req.squash {
        let squash_msg = build_squash_message(repo, &head_oid, &req.heads)?;
        write_file_atomic(
            &repo.paths().git_dir().join("SQUASH_MSG"),
            squash_msg.as_bytes(),
        )?;
        if !req.quiet {
            println!("Squash commit -- not updating HEAD");
            println!("Automatic squash went well; stopped before committing as requested");
        }
        if show_stat && !req.quiet {
            render_merge_stat(repo, Some(&head_tree), &res_tree)?;
        }
        if use_autostash {
            restore_merge_autostash(repo)?;
        }
        return Ok(0);
    }

    if req.no_commit {
        let state = MergeState::from_merge_result(
            Some(head_oid),
            remote_oid,
            msg,
            req.ff_mode == FfMode::Never,
            &result,
        );
        write_merge_state(repo.paths(), &state)?;
        if !req.quiet {
            println!("Automatic merge went well; stopped before committing as requested");
        }
        if show_stat && !req.quiet {
            render_merge_stat(repo, Some(&head_tree), &res_tree)?;
        }
        if use_autostash {
            restore_merge_autostash(repo)?;
        }
        return Ok(0);
    }

    let commit_oid = create_commit_object(repo, res_tree, vec![head_oid, remote_oid], &msg)?;
    let strat_display = if effective_strategy == "recursive" {
        "ort"
    } else {
        effective_strategy
    };
    update_head_to_commit(
        repo,
        &commit_oid,
        &format!(
            "merge {}: Merge made by the '{}' strategy.",
            remote_label, strat_display
        ),
        true,
    )?;
    clear_merge_state(repo.paths())?;
    if !req.quiet {
        println!("Merge made by the '{}' strategy.", strat_display);
    }
    if show_stat && !req.quiet {
        render_merge_stat(repo, Some(&head_tree), &res_tree)?;
    }
    if use_autostash {
        restore_merge_autostash(repo)?;
    }
    Ok(0)
}

fn execute_octopus_merge(
    repo: &mut Repo,
    head_oid: &ObjectId,
    head_tree: &ObjectId,
    req: &MergeRequest,
    show_stat: bool,
    use_autostash: bool,
) -> Result<i32, CliError> {
    let mut current_tree = *head_tree;
    let mut accumulated_tips = vec![*head_oid];
    let mut last_index: Option<Index> = None;

    for (remote_oid, remote_label, _) in &req.heads {
        if is_ancestor(repo.odb(), remote_oid, head_oid)? {
            continue;
        }
        let mut all_tips = accumulated_tips.clone();
        all_tips.push(*remote_oid);
        let bases = merge_base_octopus(repo.odb(), &all_tips)?;
        let base_tree = match bases.first() {
            Some(b) => *read_commit(repo.odb(), b)?.tree(),
            None => {
                if !req.allow_unrelated_histories {
                    return Err(CliError::fatal("refusing to merge unrelated histories"));
                }
                empty_tree_oid()
            }
        };
        let remote_tree = *read_commit(repo.odb(), remote_oid)?.tree();
        let merge_opts = build_merge_options(
            repo.config(),
            "ort",
            &req.strategy_opts,
            req.allow_unrelated_histories,
            "HEAD",
            remote_label,
        )?;
        let res = merge_trees(
            repo.odb(),
            Some(&base_tree),
            &current_tree,
            &remote_tree,
            &merge_opts,
        )?;
        if res.status == MergeStatus::Conflicts {
            if !req.quiet {
                eprintln!("Simple merge did not work, trying automatic merge.");
                for m in &res.messages {
                    println!("{}", m);
                }
                eprintln!("Merge with strategy octopus failed.");
            }
            return Ok(2);
        }
        current_tree = res
            .tree
            .ok_or_else(|| CliError::fatal("octopus merge produced no tree"))?;
        accumulated_tips.push(*remote_oid);
        last_index = Some(res.index);
    }

    let cur_idx = repo.index()?;
    ensure_worktree_safe_for_tree_switch(
        repo,
        &cur_idx,
        head_tree,
        &current_tree,
        req.overwrite_ignore,
    )?;

    let mut apply_res = MergeResult {
        status: MergeStatus::Clean,
        tree: Some(current_tree),
        index: last_index.unwrap_or(cur_idx),
        conflicts: Vec::new(),
        messages: Vec::new(),
    };
    apply_merge_to_worktree(repo.paths(), repo.odb(), &mut apply_res)?;

    let msg = build_merge_commit_message(repo, head_oid, req)?;
    if req.squash {
        let squash_msg = build_squash_message(repo, head_oid, &req.heads)?;
        write_file_atomic(
            &repo.paths().git_dir().join("SQUASH_MSG"),
            squash_msg.as_bytes(),
        )?;
        if !req.quiet {
            println!("Squash commit -- not updating HEAD");
        }
    } else if req.no_commit {
        let state = MergeState {
            merge_heads: req.heads.iter().map(|(id, _, _)| *id).collect(),
            orig_head: Some(*head_oid),
            message: msg,
            no_ff: req.ff_mode == FfMode::Never,
            auto_merge: Some(current_tree),
            conflict_paths: Vec::new(),
        };
        write_merge_state(repo.paths(), &state)?;
        if !req.quiet {
            println!("Automatic merge went well; stopped before committing as requested");
        }
    } else {
        let commit_oid = create_commit_object(repo, current_tree, accumulated_tips, &msg)?;
        let label = req
            .heads
            .iter()
            .map(|(_, l, _)| l.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        update_head_to_commit(
            repo,
            &commit_oid,
            &format!("merge {}: Merge made by the 'octopus' strategy.", label),
            true,
        )?;
        clear_merge_state(repo.paths())?;
        if !req.quiet {
            println!("Merge made by the 'octopus' strategy.");
        }
    }

    if show_stat && !req.quiet {
        render_merge_stat(repo, Some(head_tree), &current_tree)?;
    }
    if use_autostash {
        restore_merge_autostash(repo)?;
    }
    Ok(0)
}

fn finish_merge_continue(
    repo: &Repo,
    cleanup_arg: Option<&str>,
    signoff: bool,
    quiet: bool,
) -> Result<i32, CliError> {
    if !is_merge_in_progress(repo.paths()) {
        return Err(CliError::fatal(
            "There is no merge in progress (MERGE_HEAD missing).",
        ));
    }
    let idx = repo.index()?;
    if idx.has_conflicts() {
        return Err(CliError::fatal(
            "Committing is not possible because you have unmerged files.",
        ));
    }
    let gd = repo.paths().git_dir();
    let head_oid = repo
        .refs()
        .resolve("HEAD")?
        .ok_or_else(|| CliError::fatal("cannot continue merge with unborn HEAD"))?;

    let mut parents = vec![head_oid];
    let mh_text = fs::read_to_string(gd.join("MERGE_HEAD"))?;
    for line in mh_text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let oid = ObjectId::from_hex(trimmed)
                .map_err(|_| CliError::fatal(format!("invalid MERGE_HEAD entry '{}'", trimmed)))?;
            parents.push(oid);
        }
    }

    let raw_msg = fs::read_to_string(gd.join("MERGE_MSG")).unwrap_or_else(|_| "Merge\n".to_string());
    let mode = resolve_cleanup_mode(repo.config(), cleanup_arg, CleanupMode::Strip)?;
    let mut msg = cleanup_message(&raw_msg, mode, comment_char_from_config(repo.config()));
    if msg.is_empty() {
        return Err(CliError::fatal("Aborting commit due to empty commit message."));
    }
    if signoff {
        let committer = IdentResolver::new(repo.config()).resolve_committer(None)?;
        msg = append_signoff(&msg, &committer);
    }

    let tree_oid = idx.write_tree(repo.odb())?;
    let commit_oid = create_commit_object(repo, tree_oid, parents, &msg)?;
    let subject = msg.lines().next().unwrap_or("Merge");
    update_head_to_commit(repo, &commit_oid, &format!("commit (merge): {}", subject), false)?;
    clear_merge_state(repo.paths())?;
    let _ = run_rerere_auto(repo, false);

    if !quiet {
        let short = abbrev_oid(repo.odb(), repo.config(), &commit_oid, None);
        let head_label = match repo.refs().read_head()? {
            Head::Attached { refname, .. } => refname
                .strip_prefix("refs/heads/")
                .unwrap_or(&refname)
                .to_string(),
            Head::Detached { .. } => "detached HEAD".to_string(),
            Head::Unborn { refname } => refname,
        };
        println!("[{} {}] {}", head_label, short, subject);
    }
    restore_merge_autostash(repo)?;
    Ok(0)
}

fn build_merge_options(
    config: &Config,
    strategy: &str,
    strategy_opts: &[String],
    allow_unrelated: bool,
    ours_label: &str,
    theirs_label: &str,
) -> Result<MergeOptions, CliError> {
    let mut mo = MergeOptions {
        allow_unrelated,
        strategy: strategy.to_string(),
        ours_label: ours_label.to_string(),
        theirs_label: theirs_label.to_string(),
        ..MergeOptions::default()
    };

    if let Some(style) = config.get("merge.conflictstyle") {
        if style.eq_ignore_ascii_case("diff3") || style.eq_ignore_ascii_case("zdiff3") {
            mo.diff3 = true;
        }
    }
    if let Some(ren) = config.get("merge.renames").or_else(|| config.get("diff.renames")) {
        let lower = ren.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "false" | "no" | "off" | "0") {
            mo.detect_renames = false;
        } else if matches!(lower.as_str(), "true" | "yes" | "on" | "1" | "copies" | "copy") {
            mo.detect_renames = true;
        }
    }

    for opt in strategy_opts {
        match opt.as_str() {
            "ours" => {
                mo.favor_ours = true;
                mo.favor_theirs = false;
            }
            "theirs" => {
                mo.favor_theirs = true;
                mo.favor_ours = false;
            }
            "ignore-space-change" | "ignore-all-space" | "ignore-space-at-eol"
            | "ignore-cr-at-eol" => {
                mo.ignore_whitespace = true;
            }
            "no-renames" => mo.detect_renames = false,
            "find-renames" => {
                mo.detect_renames = true;
                mo.rename_threshold = 50;
            }
            "patience" | "renormalize" | "no-renormalize" => {}
            s if s.starts_with("find-renames=") => {
                let pct = s["find-renames=".len()..].trim_end_matches('%');
                let n = pct
                    .parse::<u8>()
                    .map_err(|_| CliError::fatal(format!("invalid rename threshold '{}'", s)))?;
                mo.detect_renames = true;
                mo.rename_threshold = n.min(100);
            }
            s if s.starts_with("rename-threshold=") => {
                let pct = s["rename-threshold=".len()..].trim_end_matches('%');
                let n = pct
                    .parse::<u8>()
                    .map_err(|_| CliError::fatal(format!("invalid rename threshold '{}'", s)))?;
                mo.detect_renames = true;
                mo.rename_threshold = n.min(100);
            }
            s if s.starts_with("diff-algorithm=") || s.starts_with("subtree") => {}
            other => {
                return Err(CliError::fatal(format!(
                    "Unknown option for merge-ort: -X{}",
                    other
                )));
            }
        }
    }

    Ok(mo)
}

fn reduce_merge_heads(
    odb: &Odb,
    head_oid: &ObjectId,
    heads: &[(ObjectId, String, Option<String>)],
) -> Result<Vec<(ObjectId, String, Option<String>)>, CliError> {
    let mut kept: Vec<(ObjectId, String, Option<String>)> = Vec::new();
    for (idx, item) in heads.iter().enumerate() {
        if is_ancestor(odb, &item.0, head_oid)? {
            continue;
        }
        let mut dominated = false;
        for (j, other) in heads.iter().enumerate() {
            if j == idx {
                continue;
            }
            if item.0 == other.0 {
                if j < idx {
                    dominated = true;
                    break;
                }
            } else if is_ancestor(odb, &item.0, &other.0)? {
                dominated = true;
                break;
            }
        }
        if !dominated {
            kept.push(item.clone());
        }
    }
    Ok(kept)
}

fn check_index_clean_for_merge(
    repo: &Repo,
    index: &Index,
    head_tree: &ObjectId,
) -> Result<(), CliError> {
    let head_leaves = flatten_tree_leaves(repo.odb(), head_tree)?;
    let mut dirty: BTreeSet<String> = BTreeSet::new();
    let mut idx_map: HashMap<&[u8], &IndexEntry> = HashMap::new();
    for e in index.entries() {
        if e.stage() == 0 {
            idx_map.insert(e.path(), e);
        }
    }
    for (path, &(mode, oid)) in &head_leaves {
        match idx_map.get(path.as_slice()) {
            Some(&e) if e.mode() == mode.to_octal() && *e.id() == oid => {}
            _ => {
                dirty.insert(String::from_utf8_lossy(path).into_owned());
            }
        }
    }
    for (&path, _) in &idx_map {
        if !head_leaves.contains_key(path) {
            dirty.insert(String::from_utf8_lossy(path).into_owned());
        }
    }
    if !dirty.is_empty() {
        let mut msg = String::from(
            "Your local changes to the following files would be overwritten by merge:\n",
        );
        for p in &dirty {
            msg.push_str(&format!("  {}\n", p));
        }
        msg.push_str("Merge with strategy ort failed.");
        return Err(CliError::new(2, format!("error: {}", msg)));
    }
    Ok(())
}

fn enforce_core_symlinks_false_after_merge(
    repo: &Repo,
    result: &MergeResult,
) -> Result<(), CliError> {
    let symlinks_enabled = repo
        .config()
        .get_bool("core.symlinks")
        .and_then(|r| r.ok())
        .unwrap_or(true);
    if symlinks_enabled {
        return Ok(());
    }
    let Ok(wt) = repo.work_tree() else {
        return Ok(());
    };
    for entry in result.index.entries() {
        if entry.mode() == 0o120000 {
            let fs_path = wt.join(String::from_utf8_lossy(entry.path()).as_ref());
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                if meta.file_type().is_symlink() {
                    if let Ok(target) = fs::read_link(&fs_path) {
                        let _ = fs::remove_file(&fs_path);
                        let _ = fs::write(&fs_path, target.to_string_lossy().as_bytes());
                    }
                }
            }
        }
    }
    Ok(())
}

fn ensure_unborn_worktree_safe(
    repo: &Repo,
    index: &Index,
    new_tree: &ObjectId,
    overwrite_ignore: bool,
) -> Result<(), CliError> {
    let wt = repo.work_tree()?;
    let new_leaves = flatten_tree_leaves(repo.odb(), new_tree)?;
    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
    let mut stage0: HashMap<&[u8], &IndexEntry> = HashMap::new();
    for e in index.entries() {
        if e.stage() == 0 {
            stage0.insert(e.path(), e);
        }
    }
    for path in new_leaves.keys() {
        if stage0.contains_key(path.as_slice()) {
            continue;
        }
        let fs_path = wt.join(String::from_utf8_lossy(path).as_ref());
        if fs::symlink_metadata(&fs_path).is_ok() {
            let is_ign = ignore.is_ignored(path, false);
            if !(overwrite_ignore && is_ign) {
                let p_str = String::from_utf8_lossy(path);
                return Err(CliError::new(
                    1,
                    format!(
                        "error: Untracked working tree file '{}' would be overwritten by merge.\nfatal: read-tree failed",
                        p_str
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn ensure_worktree_safe_for_tree_switch(
    repo: &Repo,
    index: &Index,
    old_tree: &ObjectId,
    new_tree: &ObjectId,
    overwrite_ignore: bool,
) -> Result<(), CliError> {
    let wt = repo.work_tree()?;
    let old_leaves = flatten_tree_leaves(repo.odb(), old_tree)?;
    let new_leaves = flatten_tree_leaves(repo.odb(), new_tree)?;
    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;

    let ignorecase = core_ignorecase(repo.config());
    let mut stage0: HashMap<&[u8], &IndexEntry> = HashMap::new();
    let mut stage0_lower: HashMap<Vec<u8>, &IndexEntry> = HashMap::new();
    for e in index.entries() {
        if e.stage() == 0 {
            stage0.insert(e.path(), e);
            if ignorecase {
                stage0_lower.insert(e.path().to_ascii_lowercase(), e);
            }
        }
    }

    let mut dirty_overwritten: BTreeSet<String> = BTreeSet::new();
    let mut untracked_overwritten: BTreeSet<String> = BTreeSet::new();

    for (path, &(new_mode, new_oid)) in &new_leaves {
        let old_leaf = old_leaves.get(path).copied();
        if old_leaf == Some((new_mode, new_oid)) {
            continue;
        }
        // Check leading directory components for untracked files/symlinks blocking directory creation.
        if let Some(path_str) = std::str::from_utf8(path).ok() {
            let mut prefix = String::new();
            let comps: Vec<&str> = path_str.split('/').collect();
            for &comp in &comps[..comps.len().saturating_sub(1)] {
                if !prefix.is_empty() {
                    prefix.push('/');
                }
                prefix.push_str(comp);
                let tracked_lead = stage0.contains_key(prefix.as_bytes())
                    || (ignorecase
                        && stage0_lower.contains_key(&prefix.as_bytes().to_ascii_lowercase()));
                if !tracked_lead {
                    let lead_fs = wt.join(&prefix);
                    if let Ok(meta) = fs::symlink_metadata(&lead_fs) {
                        if !meta.is_dir() {
                            let is_ign = ignore.is_ignored(prefix.as_bytes(), false);
                            if !(overwrite_ignore && is_ign) {
                                untracked_overwritten.insert(prefix.clone());
                            }
                            break;
                        }
                    }
                }
            }
        }
        let fs_path = wt.join(String::from_utf8_lossy(path).as_ref());
        if let Some(&idx_entry) = stage0.get(path.as_slice()) {
            // Check staged modifications vs old_tree.
            if old_leaf.map(|(m, id)| (m.to_octal(), id)) != Some((idx_entry.mode(), *idx_entry.id())) {
                dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                continue;
            }
            // Check unstaged worktree modifications vs index.
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                let st = StatData::from_metadata(&meta);
                let stat_matches = !idx_entry.stat().is_zero()
                    && idx_entry.stat().matches(&st)
                    && !index.is_entry_racy(idx_entry);
                if !stat_matches && meta.is_file() {
                    if let Ok(bytes) = fs::read(&fs_path) {
                        let oid = hash_object(ObjectKind::Blob, &bytes);
                        if oid != *idx_entry.id() {
                            dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                        }
                    }
                }
            }
        } else if ignorecase && stage0_lower.contains_key(&path.to_ascii_lowercase()) {
            // Case-colliding tracked stage-0 entry (e.g., `camelcase` -> `CamelCase`);
            // not an untracked file. Any local dirty state on the tracked entry is checked
            // in the deleted-files pass below.
            continue;
        } else if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if !meta.is_dir() {
                // Untracked file in the way.
                let is_ign = ignore.is_ignored(path, false);
                if !(overwrite_ignore && is_ign) {
                    untracked_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                }
            } else {
                // Directory exists on disk; only report genuinely untracked files inside it
                // (tracked files under `path/` are handled as D/F conflicts by merge).
                collect_untracked_under_dir(
                    wt,
                    &fs_path,
                    &stage0,
                    if ignorecase { Some(&stage0_lower) } else { None },
                    &ignore,
                    overwrite_ignore,
                    &mut untracked_overwritten,
                );
            }
        }
    }

    // Also check files deleted in new_tree that have local modifications.
    for (path, &(old_mode, old_oid)) in &old_leaves {
        if new_leaves.contains_key(path) {
            continue;
        }
        if let Some(&idx_entry) = stage0.get(path.as_slice()) {
            if (old_mode.to_octal(), old_oid) != (idx_entry.mode(), *idx_entry.id()) {
                dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                continue;
            }
            let fs_path = wt.join(String::from_utf8_lossy(path).as_ref());
            if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                let st = StatData::from_metadata(&meta);
                let stat_matches = !idx_entry.stat().is_zero()
                    && idx_entry.stat().matches(&st)
                    && !index.is_entry_racy(idx_entry);
                if !stat_matches && meta.is_file() {
                    if let Ok(bytes) = fs::read(&fs_path) {
                        let oid = hash_object(ObjectKind::Blob, &bytes);
                        if oid != *idx_entry.id() {
                            dirty_overwritten.insert(String::from_utf8_lossy(path).into_owned());
                        }
                    }
                }
            }
        }
    }

    if !dirty_overwritten.is_empty() {
        let mut msg = String::from("Your local changes to the following files would be overwritten by merge:\n");
        for p in &dirty_overwritten {
            msg.push_str(&format!("\t{}\n", p));
        }
        msg.push_str("Please commit your changes or stash them before you merge.\nAborting");
        return Err(CliError::fail(msg));
    }
    if !untracked_overwritten.is_empty() {
        let mut msg = String::from("The following untracked working tree files would be overwritten by merge:\n");
        for p in &untracked_overwritten {
            msg.push_str(&format!("\t{}\n", p));
        }
        msg.push_str("Please move or remove them before you merge.\nAborting");
        return Err(CliError::fail(msg));
    }
    Ok(())
}

fn collect_untracked_under_dir(
    wt: &Path,
    dir: &Path,
    stage0: &HashMap<&[u8], &IndexEntry>,
    stage0_lower: Option<&HashMap<Vec<u8>, &IndexEntry>>,
    ignore: &IgnoreStack,
    overwrite_ignore: bool,
    out: &mut BTreeSet<String>,
) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.is_dir() {
            if p.file_name().and_then(|n| n.to_str()) == Some(".git") {
                continue;
            }
            collect_untracked_under_dir(wt, &p, stage0, stage0_lower, ignore, overwrite_ignore, out);
        } else if let Ok(rel) = p.strip_prefix(wt) {
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            let is_tracked = stage0.contains_key(rel_str.as_bytes())
                || stage0_lower.is_some_and(|m| m.contains_key(&rel_str.as_bytes().to_ascii_lowercase()));
            if !is_tracked {
                let is_ign = ignore.is_ignored(rel_str.as_bytes(), false);
                if !(overwrite_ignore && is_ign) {
                    out.insert(rel_str);
                }
            }
        }
    }
}

fn build_merge_commit_message(
    repo: &Repo,
    head_oid: &ObjectId,
    req: &MergeRequest,
) -> Result<String, CliError> {
    let mut raw = if !req.messages.is_empty() {
        req.messages.join("\n\n")
    } else {
        default_merge_title(repo, &req.heads, req.into_name.as_deref())?
    };

    let log_n = match req.log_count {
        Some(n) => n,
        None => match repo.config().get("merge.log") {
            Some(v) => {
                if let Ok(n) = v.trim().parse::<usize>() {
                    n
                } else if matches!(v.trim().to_ascii_lowercase().as_str(), "true" | "yes" | "on") {
                    20
                } else {
                    0
                }
            }
            None => 0,
        },
    };

    if log_n > 0 {
        for (h_oid, label, _) in &req.heads {
            let mut walk = RevWalk::new(repo.odb());
            walk.push(*h_oid);
            walk.hide(*head_oid);
            let mut subjects = Vec::new();
            let mut total = 0usize;
            while let Some(cid) = walk.next()? {
                total += 1;
                if subjects.len() < log_n {
                    let c = read_commit(repo.odb(), &cid)?;
                    subjects.push(c.subject().to_string());
                }
            }
            if !subjects.is_empty() {
                if !raw.ends_with('\n') {
                    raw.push('\n');
                }
                let log_heading = if repo.refs().read(&format!("refs/heads/{}", label))?.is_some() {
                    label.clone()
                } else if repo.refs().read(&format!("refs/tags/{}", label))?.is_some() {
                    format!("tag '{}'", label)
                } else {
                    label.clone()
                };
                raw.push_str(&format!("\n* {}:\n", log_heading));
                for s in &subjects {
                    raw.push_str(&format!("  {}\n", s));
                }
                if total > log_n {
                    raw.push_str(&format!("  ...\n"));
                }
            }
        }
    }

    let mode = resolve_cleanup_mode(repo.config(), req.cleanup.as_deref(), CleanupMode::Strip)?;
    let mut msg = cleanup_message(&raw, mode, comment_char_from_config(repo.config()));
    if req.signoff {
        let committer = IdentResolver::new(repo.config()).resolve_committer(None)?;
        msg = append_signoff(&msg, &committer);
    }
    Ok(msg)
}

fn default_merge_title(
    repo: &Repo,
    heads: &[(ObjectId, String, Option<String>)],
    into_name: Option<&str>,
) -> Result<String, CliError> {
    let current_branch = match into_name {
        Some(n) => Some(n.to_string()),
        None => match repo.refs().read_head()? {
            Head::Attached { refname, .. } => refname.strip_prefix("refs/heads/").map(str::to_string),
            _ => None,
        },
    };
    let into_suffix = match current_branch.as_deref() {
        Some(b) if b != "master" && b != "main" => format!(" into {}", b),
        _ => String::new(),
    };

    if heads.len() == 1 {
        let (_, ref label, ref fh_desc) = heads[0];
        if let Some(desc) = fh_desc {
            let self_git_dir = repo.paths().git_dir().to_string_lossy();
            let self_suffix = format!(" of {}", self_git_dir);
            let trimmed = desc
                .strip_suffix(" of .")
                .or_else(|| desc.strip_suffix(&self_suffix))
                .unwrap_or(desc.as_str());
            return Ok(format!("Merge {}{}\n", trimmed, into_suffix));
        }
        let kind = if repo.refs().read(&format!("refs/heads/{}", label))?.is_some() {
            format!("branch '{}'", label)
        } else if repo.refs().read(&format!("refs/tags/{}", label))?.is_some() {
            format!("tag '{}'", label)
        } else if repo.refs().read(&format!("refs/remotes/{}", label))?.is_some() {
            format!("remote-tracking branch '{}'", label)
        } else {
            format!("commit '{}'", label)
        };
        return Ok(format!("Merge {}{}\n", kind, into_suffix));
    }

    let names: Vec<String> = heads.iter().map(|(_, l, _)| format!("'{}'", l)).collect();
    Ok(format!("Merge branches {}{}\n", names.join(", "), into_suffix))
}

fn build_squash_message(
    repo: &Repo,
    head_oid: &ObjectId,
    heads: &[(ObjectId, String, Option<String>)],
) -> Result<String, CliError> {
    let mut out = String::from("Squashed commit of the following:\n\n");
    for (h_oid, _, _) in heads {
        let mut walk = RevWalk::new(repo.odb());
        walk.push(*h_oid);
        walk.hide(*head_oid);
        while let Some(cid) = walk.next()? {
            let c = read_commit(repo.odb(), &cid)?;
            out.push_str(&format!("commit {}\n", cid.to_hex()));
            out.push_str(&format!("Author: {} <{}>\n", c.author().name(), c.author().email()));
            out.push('\n');
            for line in c.message().lines() {
                out.push_str(&format!("    {}\n", line));
            }
            out.push('\n');
        }
    }
    Ok(out)
}

fn create_commit_object(
    repo: &Repo,
    tree_oid: ObjectId,
    parents: Vec<ObjectId>,
    message: &str,
) -> Result<ObjectId, CliError> {
    let resolver = IdentResolver::new(repo.config());
    let author = resolver.resolve_author(None, None)?;
    let committer = resolver.resolve_committer(None)?;
    let commit = Commit::new(tree_oid, parents, author, committer, Vec::new(), message.to_string());
    let oid = repo.odb().write(ObjectKind::Commit, &commit.serialize())?;
    Ok(oid)
}

fn maybe_create_merge_autostash(repo: &Repo, quiet: bool) -> Result<(), CliError> {
    let mut idx = repo.index()?;
    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
    let st = status(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        &mut idx,
        &ignore,
        &StatusOptions {
            untracked: Some(0),
            may_write_index: false,
            ..StatusOptions::default()
        },
    )?;
    if st.is_clean() {
        return Ok(());
    }
    let stash_oid = crate::cmd::stash::create_unreferenced_stash_commit(repo, &idx, Some("autostash"))?;
    let Some(oid) = stash_oid else {
        return Ok(());
    };
    write_file_atomic(
        &repo.paths().git_dir().join("MERGE_AUTOSTASH"),
        format!("{}\n", oid.to_hex()).as_bytes(),
    )?;
    reset_with_reflog_label(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        &mut idx,
        &ResetOptions {
            kind: ResetKind::Hard,
            target: None,
            pathspec: None,
            record_orig_head: false,
        },
        Some("HEAD"),
    )?;
    if !quiet {
        let short = abbrev_oid(repo.odb(), repo.config(), &oid, None);
        println!("Created autostash: {}", short);
    }
    Ok(())
}

fn restore_merge_autostash(repo: &Repo) -> Result<(), CliError> {
    let path = repo.paths().git_dir().join("MERGE_AUTOSTASH");
    if !path.is_file() {
        return Ok(());
    }
    let text = fs::read_to_string(&path)?;
    let _ = remove_if_exists(&path);
    let Ok(oid) = ObjectId::from_hex(text.trim()) else {
        return Ok(());
    };
    let mut idx = repo.index()?;
    if crate::cmd::stash::apply_stash_commit_direct(repo, &mut idx, &oid, false).is_err() {
        let _ = stash_store(repo.paths(), repo.refs(), &oid, Some("autostash"), None);
        eprintln!("Applying autostash resulted in conflicts.\nYour changes are safe in the stash.");
    } else {
        println!("Applied autostash.");
    }
    Ok(())
}

// ===========================================================================
// 2. `git merge-file`
// ===========================================================================

fn cmd_merge_file(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo_opt = Repo::discover_optional(opts)?;

    let mut to_stdout = false;
    let mut quiet = false;
    let mut object_id_mode = false;
    let mut labels: Vec<String> = Vec::new();
    let mut favor = MergeFavor::None;
    let mut style: Option<ConflictStyle> = None;
    let mut marker_size: usize = 7;
    let mut algorithm = DiffAlgorithm::Myers;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if after_dd {
            positional.push(arg.to_string());
            i += 1;
            continue;
        }
        match arg {
            "--" => after_dd = true,
            "-p" | "--stdout" => to_stdout = true,
            "-q" | "--quiet" => quiet = true,
            "--ours" => favor = MergeFavor::Ours,
            "--theirs" => favor = MergeFavor::Theirs,
            "--union" => favor = MergeFavor::Union,
            "--diff3" => style = Some(ConflictStyle::Diff3),
            "--zdiff3" => style = Some(ConflictStyle::ZDiff3),
            "--object-id" => object_id_mode = true,
            "-L" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-L' requires a value"))?;
                if labels.len() >= 3 {
                    return Err(CliError::usage("too many -L labels"));
                }
                labels.push(v.clone());
            }
            "--marker-size" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--marker-size' requires a value"))?;
                marker_size = parse_marker_size(v)?;
            }
            "--diff-algorithm" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--diff-algorithm' requires a value"))?;
                algorithm = parse_diff_algo(v)?;
            }
            s if s.starts_with("-L") && s.len() > 2 => {
                if labels.len() >= 3 {
                    return Err(CliError::usage("too many -L labels"));
                }
                labels.push(s[2..].to_string());
            }
            s if s.starts_with("--marker-size=") => {
                marker_size = parse_marker_size(&s["--marker-size=".len()..])?;
            }
            s if s.starts_with("--diff-algorithm=") => {
                algorithm = parse_diff_algo(&s["--diff-algorithm=".len()..])?;
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => positional.push(arg.to_string()),
        }
        i += 1;
    }

    if positional.len() != 3 {
        return Err(CliError::usage(
            "usage: git merge-file [<options>] [-L <name1> [-L <orig> [-L <name2>]]] <file1> <orig-file> <file2>",
        ));
    }

    let effective_style = style.unwrap_or_else(|| {
        repo_opt
            .as_ref()
            .and_then(|r| r.config().get("merge.conflictstyle"))
            .map(|s| match s.trim().to_ascii_lowercase().as_str() {
                "diff3" => ConflictStyle::Diff3,
                "zdiff3" => ConflictStyle::ZDiff3,
                _ => ConflictStyle::Merge,
            })
            .unwrap_or(ConflictStyle::Merge)
    });

    let ours_label = labels.first().cloned().unwrap_or_else(|| positional[0].clone());
    let base_label = labels.get(1).cloned().unwrap_or_else(|| positional[1].clone());
    let theirs_label = labels.get(2).cloned().unwrap_or_else(|| positional[2].clone());

    let (ours_bytes, base_bytes, theirs_bytes) = if object_id_mode {
        let repo = repo_opt.as_ref().ok_or_else(|| {
            CliError::fatal("--object-id requires a git repository")
        })?;
        let read_blob = |spec: &str| -> Result<Vec<u8>, CliError> {
            let oid = resolve_rev(repo, spec)?;
            let obj = repo
                .odb()
                .read(&oid)?
                .ok_or_else(|| CliError::fatal(format!("cannot read object '{}'", spec)))?;
            if obj.kind() != ObjectKind::Blob {
                return Err(CliError::fatal(format!("'{}' is not a blob", spec)));
            }
            Ok(obj.data().to_vec())
        };
        (
            read_blob(&positional[0])?,
            read_blob(&positional[1])?,
            read_blob(&positional[2])?,
        )
    } else {
        let read_f = |p: &str| -> Result<Vec<u8>, CliError> {
            fs::read(p).map_err(|e| CliError::new(255, format!("Could not read {}: {}", p, e)))
        };
        (
            read_f(&positional[0])?,
            read_f(&positional[1])?,
            read_f(&positional[2])?,
        )
    };

    let bopts = BlobMergeOptions {
        style: effective_style,
        favor,
        marker_size,
        ours_label,
        base_label,
        theirs_label,
        algorithm,
        ..BlobMergeOptions::default()
    };

    let mut res = merge_blobs(&base_bytes, &ours_bytes, &theirs_bytes, &bopts)?;
    if res.conflicts > 0 && !res.binary && inputs_use_crlf(&base_bytes, &ours_bytes, &theirs_bytes) {
        res.content = apply_crlf_to_conflict_sections(&res.content, marker_size);
    }

    if res.binary && !quiet {
        eprintln!("warning: Cannot merge binary files: {}", positional[0]);
    } else if res.conflicts > 0 && !quiet {
        eprintln!("warning: conflicts during merge.");
    }

    if to_stdout {
        let mut out = io::stdout().lock();
        out.write_all(&res.content)?;
    } else if object_id_mode {
        let repo = repo_opt.as_ref().unwrap();
        let oid = repo.odb().write(ObjectKind::Blob, &res.content)?;
        println!("{}", oid.to_hex());
    } else {
        fs::write(&positional[0], &res.content)
            .map_err(|e| CliError::new(255, format!("Could not open {} for writing: {}", positional[0], e)))?;
    }

    let code = if res.conflicts > 0 {
        res.conflicts.min(127) as i32
    } else {
        0
    };
    Ok(code)
}

fn inputs_use_crlf(base: &[u8], ours: &[u8], theirs: &[u8]) -> bool {
    let mut saw_crlf = false;
    for buf in [base, ours, theirs] {
        for (idx, &b) in buf.iter().enumerate() {
            if b == b'\n' {
                if idx > 0 && buf[idx - 1] == b'\r' {
                    saw_crlf = true;
                } else {
                    return false;
                }
            }
        }
    }
    saw_crlf
}

fn apply_crlf_to_conflict_sections(content: &[u8], marker_size: usize) -> Vec<u8> {
    let open_prefix = vec![b'<'; marker_size];
    let close_prefix = vec![b'>'; marker_size];
    let mut out = Vec::with_capacity(content.len() + 32);
    let mut in_conflict = false;
    for chunk in content.split_inclusive(|&b| b == b'\n') {
        if chunk.starts_with(&open_prefix) {
            in_conflict = true;
        }
        if in_conflict && chunk.ends_with(b"\n") && !chunk.ends_with(b"\r\n") {
            out.extend_from_slice(&chunk[..chunk.len() - 1]);
            out.extend_from_slice(b"\r\n");
        } else {
            out.extend_from_slice(chunk);
        }
        if chunk.starts_with(&close_prefix) {
            in_conflict = false;
        }
    }
    out
}

fn parse_marker_size(s: &str) -> Result<usize, CliError> {
    let n = s
        .parse::<usize>()
        .map_err(|_| CliError::usage(format!("invalid marker size '{}'", s)))?;
    if n == 0 {
        return Err(CliError::usage("marker size must be positive"));
    }
    Ok(n)
}

fn parse_diff_algo(s: &str) -> Result<DiffAlgorithm, CliError> {
    match s.to_ascii_lowercase().as_str() {
        "default" | "myers" => Ok(DiffAlgorithm::Myers),
        "minimal" => Ok(DiffAlgorithm::Minimal),
        "patience" => Ok(DiffAlgorithm::Patience),
        "histogram" => Ok(DiffAlgorithm::Histogram),
        other => Err(CliError::usage(format!("unknown diff algorithm '{}'", other))),
    }
}

// ===========================================================================
// 3. `git merge-tree`
// ===========================================================================

fn cmd_merge_tree(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;

    let mut write_tree = false;
    let mut trivial_merge = false;
    let mut show_messages: Option<bool> = None;
    let mut name_only = false;
    let mut nul_term = false;
    let mut allow_unrelated = false;
    let mut merge_base_spec: Option<String> = None;
    let mut stdin_mode = false;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if after_dd {
            positional.push(arg.to_string());
            i += 1;
            continue;
        }
        match arg {
            "--" => after_dd = true,
            "--write-tree" => write_tree = true,
            "--trivial-merge" => trivial_merge = true,
            "--messages" => show_messages = Some(true),
            "--no-messages" => show_messages = Some(false),
            "--name-only" => name_only = true,
            "-z" => nul_term = true,
            "--allow-unrelated-histories" => allow_unrelated = true,
            "--no-allow-unrelated-histories" => allow_unrelated = false,
            "--stdin" => {
                stdin_mode = true;
                write_tree = true;
                nul_term = true;
            }
            "--merge-base" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--merge-base' requires a value"))?;
                merge_base_spec = Some(v.clone());
            }
            s if s.starts_with("--merge-base=") => {
                merge_base_spec = Some(s["--merge-base=".len()..].to_string());
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => positional.push(arg.to_string()),
        }
        i += 1;
    }

    if write_tree && trivial_merge {
        return Err(CliError::usage(
            "--write-tree and --trivial-merge are mutually exclusive",
        ));
    }

    // Auto-detect mode if neither explicit flag was given.
    if !write_tree && !trivial_merge && positional.len() == 3 {
        trivial_merge = true;
    }

    if trivial_merge {
        if positional.len() != 3 {
            return Err(CliError::usage(
                "usage: git merge-tree --trivial-merge <base-tree> <branch1> <branch2>",
            ));
        }
        return run_merge_tree_trivial(&repo, &positional[0], &positional[1], &positional[2]);
    }

    let messages_enabled = show_messages.unwrap_or(true);

    if stdin_mode {
        if !positional.is_empty() {
            return Err(CliError::usage(
                "--stdin cannot be used with positional branch arguments",
            ));
        }
        let stdin = io::stdin();
        let mut out = io::stdout().lock();
        for line_res in stdin.lock().lines() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            let (base_opt, b1, b2) = if tokens.len() == 2 {
                (None, tokens[0], tokens[1])
            } else if tokens.len() == 4 && tokens[1] == "--" {
                (Some(tokens[0]), tokens[2], tokens[3])
            } else {
                return Err(CliError::fatal(format!(
                    "malformed --stdin line: '{}'",
                    trimmed
                )));
            };
            let code = run_single_merge_tree_write(
                &repo,
                base_opt,
                b1,
                b2,
                allow_unrelated,
                name_only,
                messages_enabled,
                nul_term,
                true,
                &mut out,
            )?;
            let _ = code;
        }
        return Ok(0);
    }

    if positional.len() != 2 {
        return Err(CliError::usage(
            "usage: git merge-tree --write-tree [<options>] <branch1> <branch2>",
        ));
    }
    let mut out = io::stdout().lock();
    run_single_merge_tree_write(
        &repo,
        merge_base_spec.as_deref(),
        &positional[0],
        &positional[1],
        allow_unrelated,
        name_only,
        messages_enabled,
        nul_term,
        false,
        &mut out,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_single_merge_tree_write(
    repo: &Repo,
    merge_base_spec: Option<&str>,
    b1_spec: &str,
    b2_spec: &str,
    allow_unrelated: bool,
    name_only: bool,
    show_messages: bool,
    nul_term: bool,
    stdin_prefix: bool,
    out: &mut dyn Write,
) -> Result<i32, CliError> {
    let b1_oid = resolve_rev(repo, b1_spec)?;
    let b2_oid = resolve_rev(repo, b2_spec)?;

    let mut mo = MergeOptions {
        allow_unrelated,
        ours_label: b1_spec.to_string(),
        theirs_label: b2_spec.to_string(),
        ..MergeOptions::default()
    };
    if let Some(style) = repo.config().get("merge.conflictstyle") {
        if style.eq_ignore_ascii_case("diff3") || style.eq_ignore_ascii_case("zdiff3") {
            mo.diff3 = true;
        }
    }

    let result = if let Some(base_spec) = merge_base_spec {
        let base_oid = resolve_rev(repo, base_spec)?;
        let base_tree = peel_to_tree(repo.odb(), &base_oid)?;
        let t1 = peel_to_tree(repo.odb(), &b1_oid)?;
        let t2 = peel_to_tree(repo.odb(), &b2_oid)?;
        merge_trees(repo.odb(), Some(&base_tree), &t1, &t2, &mo)?
    } else {
        let c1 = peel_to_commit(repo.odb(), &b1_oid)?;
        let c2 = peel_to_commit(repo.odb(), &b2_oid)?;
        merge_commits(repo.odb(), &c1, &c2, &mo)?
    };

    if result.status == MergeStatus::Unrelated {
        return Err(CliError::fatal("refusing to merge unrelated histories"));
    }

    let tree_oid = match result.tree {
        Some(t) => t,
        None => {
            // UpToDate or FastForward -> resolve tree of the winning side.
            if result.status == MergeStatus::FastForward {
                peel_to_tree(repo.odb(), &b2_oid)?
            } else {
                peel_to_tree(repo.odb(), &b1_oid)?
            }
        }
    };

    let clean = result.status != MergeStatus::Conflicts;
    let term: u8 = if nul_term { 0 } else { b'\n' };

    if stdin_prefix {
        write!(out, "{}", if clean { "1" } else { "0" })?;
        out.write_all(&[term])?;
    }

    write!(out, "{}", tree_oid.to_hex())?;
    out.write_all(&[term])?;

    if !clean {
        if name_only {
            let mut seen = BTreeSet::new();
            for entry in result.index.entries() {
                if entry.stage() > 0 && seen.insert(entry.path().to_vec()) {
                    if nul_term {
                        out.write_all(entry.path())?;
                        out.write_all(&[0])?;
                    } else {
                        writeln!(out, "{}", quote_path_for_config(entry.path(), repo.config()))?;
                    }
                }
            }
        } else {
            for entry in result.index.entries() {
                if entry.stage() > 0 {
                    write!(
                        out,
                        "{:06o} {} {}\t",
                        entry.mode(),
                        entry.id().to_hex(),
                        entry.stage()
                    )?;
                    if nul_term {
                        out.write_all(entry.path())?;
                        out.write_all(&[0])?;
                    } else {
                        writeln!(out, "{}", quote_path_for_config(entry.path(), repo.config()))?;
                    }
                }
            }
        }

        if show_messages {
            // Filter out the trailing "Automatic merge failed..." summary line.
            let info_msgs: Vec<&String> = result
                .messages
                .iter()
                .filter(|m| !m.starts_with("Automatic merge failed;"))
                .collect();
            if nul_term {
                out.write_all(&[0])?;
                for m in &info_msgs {
                    let (paths, kind_label) = classify_merge_tree_message(m);
                    write!(out, "{}\0", paths.len())?;
                    for p in &paths {
                        write!(out, "{}\0", p)?;
                    }
                    write!(out, "{}\0{}\n\0", kind_label, m)?;
                }
            } else if !info_msgs.is_empty() {
                writeln!(out)?;
                for m in &info_msgs {
                    writeln!(out, "{}", m)?;
                }
            }
        }
    }

    if stdin_prefix && nul_term {
        out.write_all(&[0])?;
    }

    Ok(if clean { 0 } else { 1 })
}

fn classify_merge_tree_message(msg: &str) -> (Vec<String>, &'static str) {
    if let Some(rest) = msg.strip_prefix("Auto-merging ") {
        return (vec![rest.to_string()], "Auto-merging");
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (content): Merge conflict in ") {
        return (vec![rest.to_string()], "CONFLICT (contents)");
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (add/add): Merge conflict in ") {
        return (vec![rest.to_string()], "CONFLICT (contents)");
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (modify/delete): ") {
        let p = rest.split(" deleted in ").next().unwrap_or("").to_string();
        return (vec![p], "CONFLICT (modify/delete)");
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (file/directory): directory in the way of ") {
        let orig = rest.split(" from ").next().unwrap_or("").to_string();
        let moved = rest
            .split("; moving it to ")
            .nth(1)
            .and_then(|s| s.strip_suffix(" instead."))
            .unwrap_or("")
            .to_string();
        return (vec![moved, orig], "CONFLICT (file/directory)");
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (rename/delete): ") {
        if let Some((old, after_old)) = rest.split_once(" renamed to ") {
            let new = after_old.split(" in ").next().unwrap_or("");
            return (vec![new.to_string(), old.to_string()], "CONFLICT (rename/delete)");
        }
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (rename/rename): ") {
        if let Some((base, after_base)) = rest.split_once(" renamed to ") {
            if let Some((ours, after_ours)) = after_base.split_once(" in ") {
                if let Some((_, after_and)) = after_ours.split_once(" and to ") {
                    let theirs = after_and.split(" in ").next().unwrap_or("");
                    return (
                        vec![base.to_string(), ours.to_string(), theirs.to_string()],
                        "CONFLICT (rename/rename)",
                    );
                }
                if let Some((_, second_part)) = after_ours.split_once(", and ") {
                    if let Some((theirs_base, _)) = second_part.split_once(" renamed to ") {
                        return (
                            vec![ours.to_string(), base.to_string(), theirs_base.to_string()],
                            "CONFLICT (rename/rename)",
                        );
                    }
                }
            }
        }
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (distinct types): ") {
        let p = rest
            .split(" had different types on each side")
            .next()
            .unwrap_or("")
            .to_string();
        return (vec![p], "CONFLICT (distinct modes)");
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (submodule): Merge conflict in ") {
        return (vec![rest.to_string()], "CONFLICT (submodule)");
    }
    if let Some(rest) = msg.strip_prefix("CONFLICT (rename involved in collision): rename of ") {
        if let Some((old, after)) = rest.split_once(" -> ") {
            let new = after.split(" has content conflicts").next().unwrap_or("");
            return (vec![new.to_string(), old.to_string()], "CONFLICT (rename involved in collision)");
        }
    }
    (Vec::new(), "CONFLICT")
}

fn run_merge_tree_trivial(
    repo: &Repo,
    base_spec: &str,
    b1_spec: &str,
    b2_spec: &str,
) -> Result<i32, CliError> {
    let base_tree = peel_to_tree(repo.odb(), &resolve_rev(repo, base_spec)?)?;
    let t1 = peel_to_tree(repo.odb(), &resolve_rev(repo, b1_spec)?)?;
    let t2 = peel_to_tree(repo.odb(), &resolve_rev(repo, b2_spec)?)?;

    let base_map = flatten_tree_leaves(repo.odb(), &base_tree)?;
    let ours_map = flatten_tree_leaves(repo.odb(), &t1)?;
    let theirs_map = flatten_tree_leaves(repo.odb(), &t2)?;

    let mut all_paths_set: BTreeSet<&[u8]> = BTreeSet::new();
    for k in base_map.keys() {
        all_paths_set.insert(k.as_slice());
    }
    for k in ours_map.keys() {
        all_paths_set.insert(k.as_slice());
    }
    for k in theirs_map.keys() {
        all_paths_set.insert(k.as_slice());
    }
    let mut all_paths: Vec<&[u8]> = all_paths_set.into_iter().collect();
    all_paths.sort_by(|a, b| cmp_trivial_merge_paths(a, b));

    let mut out = io::stdout().lock();
    for path in all_paths {
        let b = base_map.get(path).copied();
        let o = ours_map.get(path).copied();
        let t = theirs_map.get(path).copied();
        if o == t || b == t {
            continue;
        }
        let p_str = String::from_utf8_lossy(path);
        match (b, o, t) {
            (None, None, Some((tm, toid))) => {
                writeln!(out, "added in remote")?;
                writeln!(out, "  their  {:06o} {} {}", tm.to_octal(), toid.to_hex(), p_str)?;
                emit_trivial_diff_vs_ours(repo.odb(), None, Some(&toid), &mut out)?;
            }
            (Some((bm, boid)), Some((om, ooid)), None) if (bm, boid) == (om, ooid) => {
                writeln!(out, "removed in remote")?;
                writeln!(out, "  base   {:06o} {} {}", bm.to_octal(), boid.to_hex(), p_str)?;
                writeln!(out, "  our    {:06o} {} {}", om.to_octal(), ooid.to_hex(), p_str)?;
                emit_trivial_diff_vs_ours(repo.odb(), Some(&ooid), None, &mut out)?;
            }
            (Some((bm, boid)), Some((om, ooid)), Some((tm, toid))) if (bm, boid) == (om, ooid) => {
                writeln!(out, "merged")?;
                writeln!(out, "  result {:06o} {} {}", tm.to_octal(), toid.to_hex(), p_str)?;
                writeln!(out, "  our    {:06o} {} {}", om.to_octal(), ooid.to_hex(), p_str)?;
                emit_trivial_diff_vs_ours(repo.odb(), Some(&ooid), Some(&toid), &mut out)?;
            }
            (None, Some((om, ooid)), Some((tm, toid))) => {
                writeln!(out, "added in both")?;
                writeln!(out, "  our    {:06o} {} {}", om.to_octal(), ooid.to_hex(), p_str)?;
                writeln!(out, "  their  {:06o} {} {}", tm.to_octal(), toid.to_hex(), p_str)?;
                let ob = read_blob_or_empty(repo.odb(), Some(&ooid))?;
                let tb = read_blob_or_empty(repo.odb(), Some(&toid))?;
                let mres = merge_blobs(
                    &[],
                    &ob,
                    &tb,
                    &BlobMergeOptions {
                        ours_label: ".our".into(),
                        theirs_label: ".their".into(),
                        ..BlobMergeOptions::default()
                    },
                )?;
                emit_trivial_diff_bytes(&ob, &mres.content, &mut out)?;
            }
            (Some((bm, boid)), Some((om, ooid)), Some((tm, toid))) => {
                writeln!(out, "changed in both")?;
                writeln!(out, "  base   {:06o} {} {}", bm.to_octal(), boid.to_hex(), p_str)?;
                writeln!(out, "  our    {:06o} {} {}", om.to_octal(), ooid.to_hex(), p_str)?;
                writeln!(out, "  their  {:06o} {} {}", tm.to_octal(), toid.to_hex(), p_str)?;
                let bb = read_blob_or_empty(repo.odb(), Some(&boid))?;
                let ob = read_blob_or_empty(repo.odb(), Some(&ooid))?;
                let tb = read_blob_or_empty(repo.odb(), Some(&toid))?;
                let mres = merge_blobs(
                    &bb,
                    &ob,
                    &tb,
                    &BlobMergeOptions {
                        ours_label: ".our".into(),
                        theirs_label: ".their".into(),
                        ..BlobMergeOptions::default()
                    },
                )?;
                emit_trivial_diff_bytes(&ob, &mres.content, &mut out)?;
            }
            (Some((bm, boid)), Some((om, ooid)), None) => {
                writeln!(out, "removed in remote")?;
                writeln!(out, "  base   {:06o} {} {}", bm.to_octal(), boid.to_hex(), p_str)?;
                writeln!(out, "  our    {:06o} {} {}", om.to_octal(), ooid.to_hex(), p_str)?;
                emit_trivial_diff_vs_ours(repo.odb(), Some(&ooid), None, &mut out)?;
            }
            (Some((bm, boid)), None, Some((tm, toid))) => {
                writeln!(out, "removed in local")?;
                writeln!(out, "  base   {:06o} {} {}", bm.to_octal(), boid.to_hex(), p_str)?;
                writeln!(out, "  their  {:06o} {} {}", tm.to_octal(), toid.to_hex(), p_str)?;
            }
            _ => {}
        }
    }
    Ok(0)
}

fn cmp_trivial_merge_paths(a: &[u8], b: &[u8]) -> Ordering {
    let min_len = a.len().min(b.len());
    for i in 0..min_len {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    if a.len() == b.len() {
        Ordering::Equal
    } else if a.len() < b.len() {
        if b[a.len()] == b'/' {
            Ordering::Greater
        } else {
            Ordering::Less
        }
    } else if a[b.len()] == b'/' {
        Ordering::Less
    } else {
        Ordering::Greater
    }
}

fn read_blob_or_empty(odb: &Odb, oid: Option<&ObjectId>) -> Result<Vec<u8>, CliError> {
    match oid {
        None => Ok(Vec::new()),
        Some(id) => Ok(odb
            .read(id)?
            .map(|o| o.data().to_vec())
            .unwrap_or_default()),
    }
}

fn emit_trivial_diff_vs_ours(
    odb: &Odb,
    ours: Option<&ObjectId>,
    res: Option<&ObjectId>,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let ob = read_blob_or_empty(odb, ours)?;
    let rb = read_blob_or_empty(odb, res)?;
    emit_trivial_diff_bytes(&ob, &rb, out)
}

fn format_hunk_range(start: usize, count: usize) -> String {
    if count == 1 {
        format!("{}", start)
    } else {
        format!("{},{}", start, count)
    }
}

fn emit_trivial_diff_bytes(old: &[u8], new: &[u8], out: &mut dyn Write) -> Result<(), CliError> {
    let hunks = diff_blobs(old, new, &DiffOptions::default())?;
    for h in hunks {
        writeln!(
            out,
            "@@ -{} +{} @@",
            format_hunk_range(h.old_start, h.old_count),
            format_hunk_range(h.new_start, h.new_count)
        )?;
        for line in &h.lines {
            let prefix = match line.kind {
                LineKind::Context => ' ',
                LineKind::Added => '+',
                LineKind::Removed => '-',
            };
            out.write_all(&[prefix as u8])?;
            out.write_all(&line.content)?;
            if !line.content.ends_with(b"\n") {
                writeln!(out)?;
            }
        }
    }
    Ok(())
}

// ===========================================================================
// 4. `git merge-recursive` / `-ours` / `-theirs`
// ===========================================================================

fn cmd_merge_recursive(
    opts: &GlobalOpts,
    args: &[String],
    default_favor: MergeFavor,
) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let mut strategy_opts: Vec<String> = Vec::new();
    let mut bases: Vec<String> = Vec::new();
    let mut after_dd: Vec<String> = Vec::new();
    let mut seen_dd = false;

    for arg in args {
        if !seen_dd {
            if arg == "--" {
                seen_dd = true;
            } else if let Some(rest) = arg.strip_prefix("-X") {
                strategy_opts.push(rest.to_string());
            } else if let Some(rest) = arg.strip_prefix("--") {
                strategy_opts.push(rest.to_string());
            } else {
                bases.push(arg.clone());
            }
        } else {
            after_dd.push(arg.clone());
        }
    }

    if !seen_dd || after_dd.len() != 2 {
        return Err(CliError::usage(
            "usage: git merge-recursive [<base>...] -- <head> <remote>",
        ));
    }

    let head_spec = &after_dd[0];
    let remote_spec = &after_dd[1];
    let head_oid = resolve_rev(&repo, head_spec)?;
    let remote_oid = resolve_rev(&repo, remote_spec)?;

    let mut mo = build_merge_options(
        repo.config(),
        "recursive",
        &strategy_opts,
        true,
        head_spec,
        remote_spec,
    )?;
    if default_favor == MergeFavor::Ours {
        mo.favor_ours = true;
    } else if default_favor == MergeFavor::Theirs {
        mo.favor_theirs = true;
    }

    let mut result = if bases.is_empty() {
        let h_tree = peel_to_tree(repo.odb(), &head_oid)?;
        let r_tree = peel_to_tree(repo.odb(), &remote_oid)?;
        merge_trees(repo.odb(), Some(&empty_tree_oid()), &h_tree, &r_tree, &mo)?
    } else if bases.len() == 1 {
        let b_oid = resolve_rev(&repo, &bases[0])?;
        let b_tree = peel_to_tree(repo.odb(), &b_oid)?;
        let h_tree = peel_to_tree(repo.odb(), &head_oid)?;
        let r_tree = peel_to_tree(repo.odb(), &remote_oid)?;
        merge_trees(repo.odb(), Some(&b_tree), &h_tree, &r_tree, &mo)?
    } else {
        // Fold multiple explicit bases into a virtual base tree.
        let mut base_tree = peel_to_tree(repo.odb(), &resolve_rev(&repo, &bases[0])?)?;
        for b_spec in &bases[1..] {
            let next_tree = peel_to_tree(repo.odb(), &resolve_rev(&repo, b_spec)?)?;
            let folded = merge_trees(
                repo.odb(),
                Some(&empty_tree_oid()),
                &base_tree,
                &next_tree,
                &MergeOptions::default(),
            )?;
            base_tree = folded.tree.unwrap_or(base_tree);
        }
        let h_tree = peel_to_tree(repo.odb(), &head_oid)?;
        let r_tree = peel_to_tree(repo.odb(), &remote_oid)?;
        merge_trees(repo.odb(), Some(&base_tree), &h_tree, &r_tree, &mo)?
    };

    for m in &result.messages {
        println!("{}", m);
    }

    if repo.paths().work_tree().is_some() {
        apply_merge_to_worktree(repo.paths(), repo.odb(), &mut result)?;
    }

    Ok(if result.status == MergeStatus::Conflicts { 1 } else { 0 })
}

// ===========================================================================
// Temporary stubs for Chunks 2 & 3
// ===========================================================================

pub(crate) fn write_tree_from_leaves(
    odb: &Odb,
    leaves: &BTreeMap<Vec<u8>, (FileMode, ObjectId)>,
) -> Result<ObjectId, CliError> {
    #[derive(Default)]
    struct DirNode {
        files: Vec<(Vec<u8>, FileMode, ObjectId)>,
        dirs: BTreeMap<Vec<u8>, DirNode>,
    }

    let mut root = DirNode::default();
    for (path, &(mode, oid)) in leaves {
        let parts: Vec<&[u8]> = path.split(|&b| b == b'/').collect();
        let mut cur = &mut root;
        for &dir in &parts[..parts.len().saturating_sub(1)] {
            cur = cur.dirs.entry(dir.to_vec()).or_default();
        }
        if let Some(&file) = parts.last() {
            cur.files.push((file.to_vec(), mode, oid));
        }
    }

    fn write_dir(odb: &Odb, node: &DirNode) -> Result<ObjectId, CliError> {
        let mut entries: Vec<TreeEntry> = Vec::new();
        for (name, mode, oid) in &node.files {
            entries.push(TreeEntry::new(*mode, name.clone(), *oid));
        }
        for (name, sub) in &node.dirs {
            let sub_oid = write_dir(odb, sub)?;
            entries.push(TreeEntry::new(FileMode::Tree, name.clone(), sub_oid));
        }
        entries.sort_by(|a, b| {
            compare_tree_names(
                a.name(),
                a.mode() == FileMode::Tree,
                b.name(),
                b.mode() == FileMode::Tree,
            )
        });
        let mut tree = Tree::new();
        for entry in entries {
            tree.insert(entry);
        }
        Ok(odb.write(ObjectKind::Tree, &tree.serialize())?)
    }

    write_dir(odb, &root)
}

// ===========================================================================
// 9. `git rerere`
// ===========================================================================

fn cmd_rerere(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let sub = args.first().map(String::as_str).unwrap_or("");
    let rest = if args.is_empty() { &[] } else { &args[1..] };

    match sub {
        "" => {
            let autoupdate = repo
                .config()
                .get_bool("rerere.autoupdate")
                .and_then(|r| r.ok())
                .unwrap_or(false);
            run_rerere_auto(&repo, autoupdate)?;
            Ok(0)
        }
        "--rerere-autoupdate" => {
            run_rerere_auto(&repo, true)?;
            Ok(0)
        }
        "--no-rerere-autoupdate" => {
            run_rerere_auto(&repo, false)?;
            Ok(0)
        }
        "clear" => rerere_clear(&repo),
        "forget" => rerere_forget(opts, &repo, rest),
        "diff" => rerere_diff(&repo),
        "remaining" => rerere_remaining(&repo),
        "status" => rerere_status(&repo),
        "gc" => rerere_gc(&repo),
        other => Err(CliError::usage(format!(
            "usage: git rerere [clear | forget <pathspec>... | diff | remaining | status | gc] (unknown '{}')",
            other
        ))),
    }
}

fn is_rerere_enabled(repo: &Repo) -> bool {
    match repo.config().get_bool("rerere.enabled").and_then(|r| r.ok()) {
        Some(v) => v,
        None => repo.paths().git_dir().join("rr-cache").is_dir(),
    }
}

fn read_merge_rr(repo: &Repo) -> BTreeMap<String, String> {
    let path = repo.paths().git_dir().join("MERGE_RR");
    let Ok(bytes) = fs::read(path) else {
        return BTreeMap::new();
    };
    let mut map = BTreeMap::new();
    for entry in bytes.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        let s = String::from_utf8_lossy(entry);
        if let Some((id, rel_path)) = s.split_once('\t') {
            map.insert(rel_path.to_string(), id.to_string());
        }
    }
    map
}

fn write_merge_rr(repo: &Repo, map: &BTreeMap<String, String>) -> Result<(), CliError> {
    let path = repo.paths().git_dir().join("MERGE_RR");
    if map.is_empty() {
        return remove_if_exists(&path);
    }
    let mut buf = Vec::new();
    for (rel_path, id) in map {
        buf.extend_from_slice(id.as_bytes());
        buf.push(b'\t');
        buf.extend_from_slice(rel_path.as_bytes());
        buf.push(0);
    }
    write_file_atomic(&path, &buf)
}

/// Computes normalized rerere conflict ID and normalized preimage for a conflicted file.
/// Returns `None` if the file has no conflict markers.
fn compute_rerere_conflict_id(content: &[u8]) -> Option<(String, Vec<u8>)> {
    let text = String::from_utf8_lossy(content);
    let mut hasher = Sha1::new();
    let mut preimage = Vec::new();
    let mut conflicts = 0usize;

    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].starts_with("<<<<<<<") {
            let mut ours = Vec::new();
            let mut theirs = Vec::new();
            let mut in_base = false;
            let mut in_theirs = false;
            i += 1;
            let mut closed = false;
            while i < lines.len() {
                let l = lines[i];
                if l.starts_with("|||||||") && !in_theirs {
                    in_base = true;
                } else if l.starts_with("=======") && !in_theirs {
                    in_base = false;
                    in_theirs = true;
                } else if l.starts_with(">>>>>>>") && in_theirs {
                    closed = true;
                    i += 1;
                    break;
                } else if in_theirs {
                    theirs.push(l);
                } else if !in_base {
                    ours.push(l);
                }
                i += 1;
            }
            if !closed {
                return None;
            }
            conflicts += 1;
            let ours_str: String = ours.concat();
            let theirs_str: String = theirs.concat();
            let (first, second) = if ours_str <= theirs_str {
                (ours_str, theirs_str)
            } else {
                (theirs_str, ours_str)
            };
            hasher.update(first.as_bytes());
            hasher.update(&[0]);
            hasher.update(second.as_bytes());
            hasher.update(&[0]);

            preimage.extend_from_slice(b"<<<<<<<\n");
            preimage.extend_from_slice(first.as_bytes());
            preimage.extend_from_slice(b"=======\n");
            preimage.extend_from_slice(second.as_bytes());
            preimage.extend_from_slice(b">>>>>>>\n");
        } else {
            preimage.extend_from_slice(lines[i].as_bytes());
            i += 1;
        }
    }

    if conflicts == 0 {
        return None;
    }
    let digest = hasher.finish();
    let hex: String = digest.iter().map(|b| format!("{:02x}", b)).collect();
    Some((hex, preimage))
}

pub(crate) fn run_rerere_auto(repo: &Repo, autoupdate: bool) -> Result<(), CliError> {
    if !is_rerere_enabled(repo) {
        return Ok(());
    }
    let Ok(wt) = repo.work_tree() else {
        return Ok(());
    };
    let rr_cache = repo.paths().git_dir().join("rr-cache");
    fs::create_dir_all(&rr_cache)?;

    let mut merge_rr = read_merge_rr(repo);
    let mut index = repo.index()?;
    let unmerged: Vec<String> = index
        .unmerged_paths()
        .into_iter()
        .map(|p| String::from_utf8_lossy(&p).into_owned())
        .collect();

    // 1. Check already-recorded paths in MERGE_RR: if resolved in worktree, save postimage!
    let existing_paths: Vec<(String, String)> = merge_rr.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    for (rel_path, conflict_id) in existing_paths {
        let fs_path = wt.join(&rel_path);
        let Ok(bytes) = fs::read(&fs_path) else {
            continue;
        };
        if compute_rerere_conflict_id(&bytes).is_none() {
            // Resolved! Save postimage.
            let entry_dir = rr_cache.join(&conflict_id);
            fs::create_dir_all(&entry_dir)?;
            fs::write(entry_dir.join("postimage"), &bytes)?;
            println!("Recorded resolution for '{}'.", rel_path);
            merge_rr.remove(&rel_path);
        }
    }

    // 2. Scan currently unmerged paths for new conflicts or reusable resolutions.
    let mut updated_index = false;
    for rel_path in unmerged {
        let fs_path = wt.join(&rel_path);
        let Ok(bytes) = fs::read(&fs_path) else {
            continue;
        };
        let Some((conflict_id, preimage)) = compute_rerere_conflict_id(&bytes) else {
            continue;
        };
        let entry_dir = rr_cache.join(&conflict_id);
        fs::create_dir_all(&entry_dir)?;
        let post_path = entry_dir.join("postimage");
        let pre_path = entry_dir.join("preimage");

        if post_path.is_file() && pre_path.is_file() {
            let stored_pre = fs::read(&pre_path)?;
            let stored_post = fs::read(&post_path)?;
            fs::write(entry_dir.join("thisimage"), &bytes)?;
            let mres = merge_blobs(
                &stored_pre,
                &preimage,
                &stored_post,
                &BlobMergeOptions::default(),
            )?;
            if mres.conflicts == 0 {
                fs::write(&fs_path, &mres.content)?;
                println!("Resolved '{}' using previous resolution.", rel_path);
                merge_rr.insert(rel_path.clone(), conflict_id);
                if autoupdate {
                    let blob_oid = repo.odb().write(ObjectKind::Blob, &mres.content)?;
                    index.remove(rel_path.as_bytes(), None);
                    let meta = fs::symlink_metadata(&fs_path)?;
                    index.insert(IndexEntry::new(
                        StatData::from_metadata(&meta),
                        0o100644,
                        blob_oid,
                        0,
                        rel_path.into_bytes(),
                        EntryFlags::new(),
                    ));
                    updated_index = true;
                }
                continue;
            }
        }

        if !pre_path.is_file() {
            fs::write(&pre_path, &preimage)?;
            println!("Recorded preimage for '{}'", rel_path);
        }
        merge_rr.insert(rel_path, conflict_id);
    }

    if updated_index {
        index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
    }
    write_merge_rr(repo, &merge_rr)?;
    Ok(())
}

fn rerere_clear(repo: &Repo) -> Result<i32, CliError> {
    let rr_cache = repo.paths().git_dir().join("rr-cache");
    let merge_rr = read_merge_rr(repo);
    for (_path, id) in &merge_rr {
        let dir = rr_cache.join(id);
        if dir.is_dir() && !dir.join("postimage").is_file() {
            let _ = fs::remove_dir_all(&dir);
        }
    }
    remove_if_exists(&repo.paths().git_dir().join("MERGE_RR"))?;
    Ok(0)
}

fn read_blob_bytes_for_rerere(odb: &Odb, oid: &ObjectId) -> Option<Vec<u8>> {
    odb.read(oid)
        .ok()
        .flatten()
        .filter(|o| o.kind() == ObjectKind::Blob)
        .map(|o| o.data().to_vec())
}

fn rerere_forget(opts: &GlobalOpts, repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let path_args: &[String] = match args.first().map(String::as_str) {
        Some("--") => &args[1..],
        _ => args,
    };
    let ps = if path_args.is_empty() {
        None
    } else {
        Some(build_pathspec(opts, repo.prefix(), path_args, None, false)?)
    };
    let rr_cache = repo.paths().git_dir().join("rr-cache");
    let mut merge_rr = read_merge_rr(repo);
    let index = repo.index()?;
    let reuc_entries = crate::cmd::index::parse_reuc_extension(&index);

    // Map repo-relative paths to their conflict stage OIDs from either unmerged index entries
    // or the `REUC` resolve-undo extension (`t2030.7`–`.10`).
    let mut stage_oids: BTreeMap<String, [Option<ObjectId>; 3]> = BTreeMap::new();
    for entry in &reuc_entries {
        let rel = String::from_utf8_lossy(&entry.path).into_owned();
        let mut arr = [None, None, None];
        for idx in 0..3 {
            if entry.modes[idx] != 0 {
                arr[idx] = entry.oids[idx];
            }
        }
        stage_oids.insert(rel, arr);
    }
    for entry in index.entries() {
        let st = entry.stage();
        if (1..=3).contains(&st) {
            let rel = String::from_utf8_lossy(entry.path()).into_owned();
            let slot = stage_oids.entry(rel).or_insert([None, None, None]);
            slot[(st - 1) as usize] = Some(*entry.id());
        }
    }

    let mut candidates: BTreeSet<String> = BTreeSet::new();
    for k in stage_oids.keys() {
        candidates.insert(k.clone());
    }
    for k in merge_rr.keys() {
        candidates.insert(k.clone());
    }

    for rel_path in candidates {
        if let Some(ref p) = ps {
            if !p.matches(rel_path.as_bytes(), false) {
                continue;
            }
        }

        let mut conflict_id: Option<(String, Option<Vec<u8>>)> = None;
        if let Some(oids) = stage_oids.get(&rel_path) {
            if let (Some(ours_oid), Some(theirs_oid)) = (oids[1], oids[2]) {
                let base_bytes = match oids[0] {
                    Some(boid) => match read_blob_bytes_for_rerere(repo.odb(), &boid) {
                        Some(b) => b,
                        None => continue,
                    },
                    None => Vec::new(),
                };
                let Some(ours_bytes) = read_blob_bytes_for_rerere(repo.odb(), &ours_oid) else {
                    continue;
                };
                let Some(theirs_bytes) = read_blob_bytes_for_rerere(repo.odb(), &theirs_oid) else {
                    continue;
                };
                // Skip binary files cleanly (`t2030.9`).
                if base_bytes.contains(&0) || ours_bytes.contains(&0) || theirs_bytes.contains(&0) {
                    continue;
                }
                let merged = merge_blobs(
                    &base_bytes,
                    &ours_bytes,
                    &theirs_bytes,
                    &BlobMergeOptions::default(),
                )?;
                if let Some((id, preimage)) = compute_rerere_conflict_id(&merged.content) {
                    conflict_id = Some((id, Some(preimage)));
                }
            }
        }
        if conflict_id.is_none() {
            if let Some(id) = merge_rr.get(&rel_path) {
                conflict_id = Some((id.clone(), None));
            }
        }

        if let Some((id, preimage_opt)) = conflict_id {
            let entry_dir = rr_cache.join(&id);
            let post_path = entry_dir.join("postimage");
            if post_path.is_file() {
                remove_if_exists(&post_path)?;
                if let Some(preimage) = preimage_opt {
                    let pre_path = entry_dir.join("preimage");
                    if !pre_path.is_file() {
                        fs::create_dir_all(&entry_dir)?;
                        fs::write(&pre_path, &preimage)?;
                    }
                }
                merge_rr.insert(rel_path.clone(), id);
                eprintln!("Forgot resolution for {}", rel_path);
            } else {
                eprintln!("error: no remembered resolution for '{}'", rel_path);
            }
        } else {
            eprintln!("error: no remembered resolution for '{}'", rel_path);
        }
    }

    write_merge_rr(repo, &merge_rr)?;
    Ok(0)
}

fn rerere_status(repo: &Repo) -> Result<i32, CliError> {
    let merge_rr = read_merge_rr(repo);
    for path in merge_rr.keys() {
        println!("{}", path);
    }
    Ok(0)
}

fn rerere_remaining(repo: &Repo) -> Result<i32, CliError> {
    let wt = repo.work_tree()?;
    let merge_rr = read_merge_rr(repo);
    for path in merge_rr.keys() {
        if let Ok(bytes) = fs::read(wt.join(path)) {
            if compute_rerere_conflict_id(&bytes).is_some() {
                println!("{}", path);
            }
        }
    }
    Ok(0)
}

fn rerere_diff(repo: &Repo) -> Result<i32, CliError> {
    let wt = repo.work_tree()?;
    let rr_cache = repo.paths().git_dir().join("rr-cache");
    let merge_rr = read_merge_rr(repo);
    let mut out = io::stdout().lock();

    for (rel_path, id) in &merge_rr {
        let dir = rr_cache.join(id);
        let before = fs::read(dir.join("thisimage"))
            .or_else(|_| fs::read(dir.join("preimage")))
            .unwrap_or_default();
        let after = fs::read(wt.join(rel_path)).unwrap_or_default();
        if before == after {
            continue;
        }
        writeln!(out, "--- a/{}", rel_path)?;
        writeln!(out, "+++ b/{}", rel_path)?;
        emit_trivial_diff_bytes(&before, &after, &mut out)?;
    }
    Ok(0)
}

fn rerere_gc(repo: &Repo) -> Result<i32, CliError> {
    let rr_cache = repo.paths().git_dir().join("rr-cache");
    if !rr_cache.is_dir() {
        return Ok(0);
    }
    let now = std::time::SystemTime::now();
    let resolved_cutoff = std::time::Duration::from_secs(60 * 86_400);
    let unresolved_cutoff = std::time::Duration::from_secs(15 * 86_400);

    for entry in fs::read_dir(&rr_cache)? {
        let entry = entry?;
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let has_post = p.join("postimage").is_file();
        let target_file = if has_post { p.join("postimage") } else { p.join("preimage") };
        let cutoff = if has_post { resolved_cutoff } else { unresolved_cutoff };
        let expired = fs::metadata(&target_file)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|mtime| now.duration_since(mtime).ok())
            .is_some_and(|age| age > cutoff);
        if expired || (!p.join("preimage").is_file() && !has_post) {
            let _ = fs::remove_dir_all(&p);
        }
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_test_repo(tag: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-merge-test-{}-{}-{}",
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
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Test User\n\temail = test@example.com\n",
        )
        .unwrap();
        root
    }

    fn make_bare_repo(tag: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let gd = std::env::temp_dir().join(format!(
            "rgit-cli-merge-bare-{}-{}-{}.git",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&gd);
        fs::create_dir_all(gd.join("objects/pack")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::create_dir_all(gd.join("refs/tags")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = true\n[user]\n\tname = Test User\n\temail = test@example.com\n",
        )
        .unwrap();
        gd
    }

    fn opts_for(root: &Path) -> GlobalOpts {
        GlobalOpts {
            git_dir: Some(root.join(".git")),
            work_tree: Some(root.to_path_buf()),
            ..GlobalOpts::default()
        }
    }

    fn bare_opts_for(gd: &Path) -> GlobalOpts {
        GlobalOpts {
            git_dir: Some(gd.to_path_buf()),
            bare: true,
            ..GlobalOpts::default()
        }
    }

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn commit_file(opts: &GlobalOpts, root: &Path, path: &str, content: &str, msg: &str) -> ObjectId {
        let full = root.join(path);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&full, content).unwrap();
        assert_eq!(
            crate::cmd::worktree::run(opts, "add", &v(&[path])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(opts, "commit", &v(&["-m", msg])).unwrap(),
            0
        );
        let repo = Repo::open(opts).unwrap();
        repo.refs().resolve("HEAD").unwrap().unwrap()
    }

    fn checkout_branch(opts: &GlobalOpts, args: &[&str]) {
        assert_eq!(
            crate::cmd::worktree::run(opts, "checkout", &v(args)).unwrap(),
            0
        );
    }

    #[test]
    fn merge_ff_no_ff_ff_only_squash_ours_and_octopus() {
        let root = make_test_repo("merge-modes");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "base.txt", "base\n", "base");

        // Fast-forward merge.
        checkout_branch(&opts, &["-b", "side1"]);
        let s1 = commit_file(&opts, &root, "s1.txt", "side1\n", "add s1");
        checkout_branch(&opts, &["main"]);
        assert_eq!(run(&opts, "merge", &v(&["--ff-only", "side1"])).unwrap(), 0);
        let repo = Repo::open(&opts).unwrap();
        assert_eq!(repo.refs().resolve("HEAD").unwrap().unwrap(), s1);

        // Diverged branch: --ff-only refuses, --no-ff creates 2-parent merge commit.
        checkout_branch(&opts, &["-b", "side2", &base.to_hex()]);
        let _s2 = commit_file(&opts, &root, "s2.txt", "side2\n", "add s2");
        checkout_branch(&opts, &["main"]);
        assert!(run(&opts, "merge", &v(&["--ff-only", "side2"])).is_err());
        assert_eq!(
            run(
                &opts,
                "merge",
                &v(&["--no-ff", "--signoff", "--log=5", "-m", "merge side2", "side2"])
            )
            .unwrap(),
            0
        );
        let repo = Repo::open(&opts).unwrap();
        let m_oid = repo.refs().resolve("HEAD").unwrap().unwrap();
        let m_commit = Commit::parse(repo.odb().read(&m_oid).unwrap().unwrap().data()).unwrap();
        assert_eq!(m_commit.parents().len(), 2);
        assert!(m_commit.message().contains("Signed-off-by:"));
        assert!(root.join("s2.txt").exists());

        // --squash stages changes and writes SQUASH_MSG without advancing HEAD.
        checkout_branch(&opts, &["-b", "sq"]);
        commit_file(&opts, &root, "sq.txt", "squashed\n", "sq commit");
        checkout_branch(&opts, &["main"]);
        let head_before = Repo::open(&opts).unwrap().refs().resolve("HEAD").unwrap().unwrap();
        assert_eq!(run(&opts, "merge", &v(&["--squash", "sq"])).unwrap(), 0);
        assert_eq!(
            Repo::open(&opts).unwrap().refs().resolve("HEAD").unwrap().unwrap(),
            head_before
        );
        assert!(root.join(".git/SQUASH_MSG").exists());
        assert_eq!(fs::read_to_string(root.join("sq.txt")).unwrap(), "squashed\n");
        assert_eq!(run(&opts, "reset", &v(&["--hard", "HEAD"])).unwrap(), 0);

        // -s ours records 2 parents while preserving HEAD tree.
        checkout_branch(&opts, &["-b", "ours-side"]);
        commit_file(&opts, &root, "base.txt", "from ours-side\n", "modify base");
        checkout_branch(&opts, &["main"]);
        assert_eq!(
            run(&opts, "merge", &v(&["-s", "ours", "-m", "ours merge", "ours-side"])).unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(root.join("base.txt")).unwrap(), "base\n");

        // Octopus merge with two independent branches.
        let octo_base = Repo::open(&opts).unwrap().refs().resolve("HEAD").unwrap().unwrap();
        checkout_branch(&opts, &["-b", "oct1", &octo_base.to_hex()]);
        commit_file(&opts, &root, "oct1.txt", "1\n", "oct1");
        checkout_branch(&opts, &["-b", "oct2", &octo_base.to_hex()]);
        commit_file(&opts, &root, "oct2.txt", "2\n", "oct2");
        checkout_branch(&opts, &["main"]);
        commit_file(&opts, &root, "main_extra.txt", "m\n", "main extra");
        assert_eq!(
            run(&opts, "merge", &v(&["-m", "octo", "oct1", "oct2"])).unwrap(),
            0
        );
        let repo = Repo::open(&opts).unwrap();
        let octo_head = repo.refs().resolve("HEAD").unwrap().unwrap();
        let octo_c = Commit::parse(repo.odb().read(&octo_head).unwrap().unwrap().data()).unwrap();
        assert_eq!(octo_c.parents().len(), 3);
        assert!(root.join("oct1.txt").exists() && root.join("oct2.txt").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn merge_conflict_abort_continue_and_quit() {
        let root = make_test_repo("merge-conflict");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "f.txt", "line1\nline2\nline3\n", "base");
        commit_file(&opts, &root, "f.txt", "line1\nours\nline3\n", "ours");
        checkout_branch(&opts, &["-b", "theirs", &base.to_hex()]);
        commit_file(&opts, &root, "f.txt", "line1\ntheirs\nline3\n", "theirs");
        checkout_branch(&opts, &["main"]);

        // Conflict exits 1 and writes MERGE_HEAD.
        assert_eq!(run(&opts, "merge", &v(&["theirs"])).unwrap(), 1);
        assert!(root.join(".git/MERGE_HEAD").exists());
        // Starting another merge while unmerged fails.
        assert!(run(&opts, "merge", &v(&["theirs"])).is_err());

        // --abort restores clean HEAD state.
        assert_eq!(run(&opts, "merge", &v(&["--abort"])).unwrap(), 0);
        assert!(!root.join(".git/MERGE_HEAD").exists());
        assert_eq!(fs::read_to_string(root.join("f.txt")).unwrap(), "line1\nours\nline3\n");

        // Conflict again, then --quit clears MERGE_* state without reverting files.
        assert_eq!(run(&opts, "merge", &v(&["theirs"])).unwrap(), 1);
        assert_eq!(run(&opts, "merge", &v(&["--quit"])).unwrap(), 0);
        assert!(!root.join(".git/MERGE_HEAD").exists());
        assert_eq!(run(&opts, "reset", &v(&["--hard", "HEAD"])).unwrap(), 0);

        // Conflict again, resolve, stage, and --continue.
        assert_eq!(run(&opts, "merge", &v(&["theirs"])).unwrap(), 1);
        fs::write(root.join("f.txt"), "line1\nresolved\nline3\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["f.txt"])).unwrap(),
            0
        );
        assert_eq!(run(&opts, "merge", &v(&["--continue"])).unwrap(), 0);
        assert!(!root.join(".git/MERGE_HEAD").exists());
        let repo = Repo::open(&opts).unwrap();
        let head = repo.refs().resolve("HEAD").unwrap().unwrap();
        let c = Commit::parse(repo.odb().read(&head).unwrap().unwrap().data()).unwrap();
        assert_eq!(c.parents().len(), 2);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn merge_file_in_and_outside_repo_modes_and_crlf() {
        let n = TEST_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit-cli-mergefile-outside-{}-{}",
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let opts = GlobalOpts::default();

        let base = dir.join("base.txt");
        let ours = dir.join("ours.txt");
        let theirs = dir.join("theirs.txt");

        // Clean 3-way merge outside any git repo.
        fs::write(&base, "a\nb\nc\n").unwrap();
        fs::write(&ours, "A\nb\nc\n").unwrap();
        fs::write(&theirs, "a\nb\nC\n").unwrap();
        assert_eq!(
            run(
                &opts,
                "merge-file",
                &v(&[ours.to_str().unwrap(), base.to_str().unwrap(), theirs.to_str().unwrap()])
            )
            .unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(&ours).unwrap(), "A\nb\nC\n");

        // Conflict returns 1 with custom labels and --diff3; --ours/--theirs/--union return 0.
        fs::write(&base, "a\r\ncommon\r\nc\r\n").unwrap();
        fs::write(&ours, "a\r\nours\r\nc\r\n").unwrap();
        fs::write(&theirs, "a\r\ntheirs\r\nc\r\n").unwrap();
        let rc = run(
            &opts,
            "merge-file",
            &v(&[
                "--diff3",
                "--marker-size=9",
                "-L",
                "MY-OURS",
                "-L",
                "MY-BASE",
                "-L",
                "MY-THEIRS",
                ours.to_str().unwrap(),
                base.to_str().unwrap(),
                theirs.to_str().unwrap(),
            ]),
        )
        .unwrap();
        assert_eq!(rc, 1);
        let merged = fs::read_to_string(&ours).unwrap();
        assert!(merged.contains("<<<<<<<<< MY-OURS\r\n"));
        assert!(merged.contains("||||||||| MY-BASE\r\n"));
        assert!(merged.contains(">>>>>>>>> MY-THEIRS\r\n"));

        fs::write(&ours, "a\nours\nc\n").unwrap();
        fs::write(&base, "a\ncommon\nc\n").unwrap();
        fs::write(&theirs, "a\ntheirs\nc\n").unwrap();
        assert_eq!(
            run(
                &opts,
                "merge-file",
                &v(&[
                    "--theirs",
                    "-q",
                    ours.to_str().unwrap(),
                    base.to_str().unwrap(),
                    theirs.to_str().unwrap(),
                ])
            )
            .unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(&ours).unwrap(), "a\ntheirs\nc\n");

        fs::write(&ours, "a\nours\nc\n").unwrap();
        assert_eq!(
            run(
                &opts,
                "merge-file",
                &v(&[
                    "-p",
                    "--union",
                    ours.to_str().unwrap(),
                    base.to_str().unwrap(),
                    theirs.to_str().unwrap(),
                ])
            )
            .unwrap(),
            0
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_tree_write_tree_and_trivial_merge() {
        let root = make_test_repo("merge-tree");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "a.txt", "base\n", "base");
        commit_file(&opts, &root, "a.txt", "ours\n", "ours");
        checkout_branch(&opts, &["-b", "clean-side", &base.to_hex()]);
        commit_file(&opts, &root, "b.txt", "clean\n", "add b");
        checkout_branch(&opts, &["-b", "conflict-side", &base.to_hex()]);
        commit_file(&opts, &root, "a.txt", "theirs\n", "theirs");
        checkout_branch(&opts, &["main"]);

        // Clean --write-tree exits 0.
        assert_eq!(
            run(&opts, "merge-tree", &v(&["--write-tree", "main", "clean-side"])).unwrap(),
            0
        );
        // Conflict --write-tree exits 1 (with --name-only, -z, --no-messages, --merge-base).
        assert_eq!(
            run(
                &opts,
                "merge-tree",
                &v(&["--write-tree", "--name-only", "-z", "main", "conflict-side"])
            )
            .unwrap(),
            1
        );
        assert_eq!(
            run(
                &opts,
                "merge-tree",
                &v(&[
                    "--write-tree",
                    "--no-messages",
                    "--merge-base",
                    &base.to_hex(),
                    "main",
                    "conflict-side",
                ])
            )
            .unwrap(),
            1
        );
        // Legacy 3-arg trivial merge exits 0.
        assert_eq!(
            run(
                &opts,
                "merge-tree",
                &v(&["--trivial-merge", &base.to_hex(), "main", "conflict-side"])
            )
            .unwrap(),
            0
        );

        // Path ordering invariant for trivial merge: dir/path sorts before dir.
        assert_eq!(
            cmp_trivial_merge_paths(b"dir/path", b"dir"),
            Ordering::Less
        );
        assert_eq!(
            cmp_trivial_merge_paths(b"initial-file/ONE", b"initial-file"),
            Ordering::Less
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn merge_recursive_and_ours_theirs_variants() {
        let root = make_test_repo("merge-recursive");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "x.txt", "1\nbase\n3\n", "base");
        commit_file(&opts, &root, "x.txt", "1\nours\n3\n", "ours");
        checkout_branch(&opts, &["-b", "side", &base.to_hex()]);
        commit_file(&opts, &root, "x.txt", "1\ntheirs\n3\n", "theirs");
        checkout_branch(&opts, &["main"]);

        // Standard merge-recursive hits conflict (exit 1).
        assert_eq!(
            run(
                &opts,
                "merge-recursive",
                &v(&[&base.to_hex(), "--", "HEAD", "side"])
            )
            .unwrap(),
            1
        );
        assert_eq!(run(&opts, "reset", &v(&["--hard", "HEAD"])).unwrap(), 0);

        // merge-recursive-ours resolves in favor of HEAD (exit 0).
        assert_eq!(
            run(
                &opts,
                "merge-recursive-ours",
                &v(&[&base.to_hex(), "--", "HEAD", "side"])
            )
            .unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(root.join("x.txt")).unwrap(), "1\nours\n3\n");

        // merge-recursive-theirs resolves in favor of side (exit 0).
        assert_eq!(run(&opts, "reset", &v(&["--hard", "HEAD"])).unwrap(), 0);
        assert_eq!(
            run(
                &opts,
                "merge-recursive-theirs",
                &v(&[&base.to_hex(), "--", "HEAD", "side"])
            )
            .unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(root.join("x.txt")).unwrap(), "1\ntheirs\n3\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn reset_soft_mixed_hard_merge_keep_paths_and_bare_guards() {
        let root = make_test_repo("reset");
        let opts = opts_for(&root);

        let c1 = commit_file(&opts, &root, "a.txt", "v1\n", "first");
        let c2 = commit_file(&opts, &root, "a.txt", "v2\n", "second");

        // --soft moves HEAD to c1, keeping index/worktree at c2.
        assert_eq!(run(&opts, "reset", &v(&["--soft", &c1.to_hex()])).unwrap(), 0);
        assert_eq!(Repo::open(&opts).unwrap().refs().resolve("HEAD").unwrap().unwrap(), c1);
        assert_eq!(fs::read_to_string(root.join("a.txt")).unwrap(), "v2\n");

        // --hard moves back to c2 cleanly.
        assert_eq!(run(&opts, "reset", &v(&["--hard", &c2.to_hex()])).unwrap(), 0);
        assert_eq!(Repo::open(&opts).unwrap().refs().resolve("HEAD").unwrap().unwrap(), c2);

        // --mixed with -q unstages staged file without touching worktree.
        fs::write(root.join("b.txt"), "new\n").unwrap();
        assert_eq!(crate::cmd::worktree::run(&opts, "add", &v(&["b.txt"])).unwrap(), 0);
        assert_eq!(run(&opts, "reset", &v(&["--mixed", "-q", "HEAD"])).unwrap(), 0);
        assert!(Index::read(&root.join(".git/index")).unwrap().get(b"b.txt", 0).is_none());
        assert!(root.join("b.txt").exists());

        // Pathspec reset from file (`--pathspec-from-file`).
        assert_eq!(crate::cmd::worktree::run(&opts, "add", &v(&["b.txt"])).unwrap(), 0);
        let pspec = root.join("pspec.txt");
        fs::write(&pspec, "b.txt\n").unwrap();
        assert_eq!(
            run(
                &opts,
                "reset",
                &v(&[&format!("--pathspec-from-file={}", pspec.display()), "HEAD"])
            )
            .unwrap(),
            0
        );
        assert!(Index::read(&root.join(".git/index")).unwrap().get(b"b.txt", 0).is_none());

        // --merge and --keep succeed on clean worktree.
        assert_eq!(run(&opts, "reset", &v(&["--merge", &c1.to_hex()])).unwrap(), 0);
        assert_eq!(run(&opts, "reset", &v(&["--keep", &c2.to_hex()])).unwrap(), 0);

        // Bare repo allows --soft and refuses --hard/--mixed/--merge/--keep.
        let bare = make_bare_repo("reset-bare");
        let bopts = bare_opts_for(&bare);
        // Copy objects/HEAD into bare repo for a real commit.
        let src_repo = Repo::open(&opts).unwrap();
        let bare_repo = Repo::open(&bopts).unwrap();
        for oid in [&c1, &c2] {
            let cobj = src_repo.odb().read(oid).unwrap().unwrap();
            let c = Commit::parse(cobj.data()).unwrap();
            let tobj = src_repo.odb().read(c.tree()).unwrap().unwrap();
            let t = Tree::parse(tobj.data()).unwrap();
            for ent in t.entries() {
                let bobj = src_repo.odb().read(ent.id()).unwrap().unwrap();
                bare_repo.odb().write(bobj.kind(), bobj.data()).unwrap();
            }
            bare_repo.odb().write(tobj.kind(), tobj.data()).unwrap();
            bare_repo.odb().write(cobj.kind(), cobj.data()).unwrap();
        }
        bare_repo
            .refs()
            .update(&RefName::new("refs/heads/main").unwrap(), &c2, None, None)
            .unwrap();
        assert!(run(&bopts, "reset", &v(&["--hard", &c1.to_hex()])).is_err());
        assert!(run(&bopts, "reset", &v(&["--mixed", &c1.to_hex()])).is_err());
        assert_eq!(run(&bopts, "reset", &v(&["--soft", &c1.to_hex()])).unwrap(), 0);
        assert_eq!(
            Repo::open(&bopts).unwrap().refs().resolve("HEAD").unwrap().unwrap(),
            c1
        );

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&bare);
    }

    #[test]
    fn branch_create_list_rename_copy_upstream_filters_and_delete() {
        let root = make_test_repo("branch");
        let opts = opts_for(&root);

        let c1 = commit_file(&opts, &root, "a.txt", "1\n", "c1");
        let c2 = commit_file(&opts, &root, "a.txt", "2\n", "c2");

        // Create, --show-current, rename, copy, upstream set/unset.
        assert_eq!(run(&opts, "branch", &v(&["feat", &c1.to_hex()])).unwrap(), 0);
        assert_eq!(run(&opts, "branch", &v(&["--show-current"])).unwrap(), 0);
        assert_eq!(run(&opts, "branch", &v(&["-m", "feat", "feat2"])).unwrap(), 0);
        assert_eq!(run(&opts, "branch", &v(&["-c", "feat2", "feat3"])).unwrap(), 0);
        assert_eq!(
            run(&opts, "branch", &v(&["--set-upstream-to=main", "feat2"])).unwrap(),
            0
        );
        let cfg = Repo::open(&opts).unwrap();
        assert_eq!(cfg.config().get("branch.feat2.merge").as_deref(), Some("refs/heads/main"));
        assert_eq!(run(&opts, "branch", &v(&["--unset-upstream", "feat2"])).unwrap(), 0);

        // Listing variants and filters.
        assert_eq!(
            run(&opts, "branch", &v(&["-a", "-vv", "--contains", &c1.to_hex()])).unwrap(),
            0
        );
        assert_eq!(
            run(
                &opts,
                "branch",
                &v(&[
                    "--list",
                    "--merged",
                    "main",
                    "--points-at",
                    &c2.to_hex(),
                    "--sort=-refname",
                    "--format=%(refname:short) %(objectname:short)",
                ])
            )
            .unwrap(),
            0
        );
        // Combining --list with modification flag errors.
        assert!(run(&opts, "branch", &v(&["--list", "-d", "feat2"])).is_err());

        // Delete branches.
        assert_eq!(run(&opts, "branch", &v(&["-d", "feat2", "feat3"])).unwrap(), 0);
        let repo = Repo::open(&opts).unwrap();
        assert!(repo.refs().resolve("refs/heads/feat2").unwrap().is_none());
        assert!(repo.refs().resolve("refs/heads/feat3").unwrap().is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tag_lightweight_annotated_list_filters_delete_and_gpg_refusal() {
        let root = make_test_repo("tag");
        let opts = opts_for(&root);

        let c1 = commit_file(&opts, &root, "a.txt", "1\n", "first");
        let c2 = commit_file(&opts, &root, "a.txt", "2\n", "second");

        // Lightweight tag + annotated tag + force update.
        assert_eq!(run(&opts, "tag", &v(&["v0.1", &c1.to_hex()])).unwrap(), 0);
        assert_eq!(
            run(&opts, "tag", &v(&["-a", "v1.0", "-m", "Release 1.0", "--create-reflog"])).unwrap(),
            0
        );
        assert_eq!(run(&opts, "tag", &v(&["-f", "v0.1", &c2.to_hex()])).unwrap(), 0);
        assert_eq!(
            Repo::open(&opts).unwrap().refs().resolve("refs/tags/v0.1").unwrap(),
            Some(c2)
        );

        // Listing with -l, -n1, --contains, --merged, --points-at, --sort, --format, -i.
        assert_eq!(
            run(
                &opts,
                "tag",
                &v(&[
                    "-l",
                    "-n1",
                    "--contains",
                    &c1.to_hex(),
                    "--merged",
                    "HEAD",
                    "--sort=-creatordate",
                    "-i",
                    "V*",
                ])
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(
                &opts,
                "tag",
                &v(&["-l", "--points-at", &c2.to_hex(), "--format=%(refname:short)"])
            )
            .unwrap(),
            0
        );

        // GPG flags cleanly refused.
        assert!(run(&opts, "tag", &v(&["-s", "v2.0", "-m", "signed"])).is_err());
        assert!(run(&opts, "tag", &v(&["-v", "v1.0"])).is_err());
        assert!(run(&opts, "tag", &v(&["-u", "KEY", "v2.0", "-m", "signed"])).is_err());

        // Delete.
        assert_eq!(run(&opts, "tag", &v(&["-d", "v0.1", "v1.0"])).unwrap(), 0);
        assert!(Repo::open(&opts).unwrap().refs().resolve("refs/tags/v1.0").unwrap().is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stash_push_list_show_apply_pop_drop_branch_create_store_clear() {
        let root = make_test_repo("stash");
        let opts = opts_for(&root);

        commit_file(&opts, &root, "a.txt", "base\n", "base");

        // Push tracked + untracked (-u) and pop.
        fs::write(root.join("a.txt"), "dirty\n").unwrap();
        fs::write(root.join("untracked.txt"), "u\n").unwrap();
        assert_eq!(
            run(&opts, "stash", &v(&["push", "-u", "-m", "wip1"])).unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(root.join("a.txt")).unwrap(), "base\n");
        assert!(!root.join("untracked.txt").exists());
        assert_eq!(run(&opts, "stash", &v(&["list"])).unwrap(), 0);
        assert_eq!(run(&opts, "stash", &v(&["show", "--stat"])).unwrap(), 0);
        assert_eq!(run(&opts, "stash", &v(&["apply"])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("a.txt")).unwrap(), "dirty\n");
        assert!(root.join("untracked.txt").exists());
        assert_eq!(run(&opts, "stash", &v(&["drop", "stash@{0}"])).unwrap(), 0);

        // Push again, then `stash branch`.
        assert_eq!(run(&opts, "stash", &v(&["push", "-u", "-m", "for-branch"])).unwrap(), 0);
        assert_eq!(run(&opts, "stash", &v(&["branch", "from-stash"])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("a.txt")).unwrap(), "dirty\n");
        assert_eq!(run(&opts, "reset", &v(&["--hard", "HEAD"])).unwrap(), 0);
        let _ = fs::remove_file(root.join("untracked.txt"));

        // `stash push -k` keeps staged changes, `stash pop`, `stash create`/`store`/`clear`.
        fs::write(root.join("a.txt"), "staged\n").unwrap();
        assert_eq!(crate::cmd::worktree::run(&opts, "add", &v(&["a.txt"])).unwrap(), 0);
        fs::write(root.join("a.txt"), "unstaged\n").unwrap();
        assert_eq!(run(&opts, "stash", &v(&["push", "-k", "-m", "keep-idx"])).unwrap(), 0);
        assert_eq!(fs::read_to_string(root.join("a.txt")).unwrap(), "staged\n");
        assert_eq!(run(&opts, "reset", &v(&["--hard", "HEAD"])).unwrap(), 0);
        assert_eq!(run(&opts, "stash", &v(&["pop", "--index"])).unwrap(), 0);

        assert_eq!(run(&opts, "stash", &v(&["create"])).unwrap(), 0);
        let head = Repo::open(&opts).unwrap().refs().resolve("HEAD").unwrap().unwrap();
        assert_eq!(
            run(&opts, "stash", &v(&["store", "-m", "stored", &head.to_hex()])).unwrap(),
            0
        );
        assert_eq!(run(&opts, "stash", &v(&["clear"])).unwrap(), 0);
        assert!(Repo::open(&opts).unwrap().refs().resolve("refs/stash").unwrap().is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rerere_record_resolve_replay_forget_and_clear() {
        let root = make_test_repo("rerere");
        let opts = opts_for(&root);

        // Enable rerere in repo config.
        let cfg_path = root.join(".git/config");
        let mut cfg = fs::read_to_string(&cfg_path).unwrap();
        cfg.push_str("[rerere]\n\tenabled = true\n");
        fs::write(&cfg_path, cfg).unwrap();

        let base = commit_file(&opts, &root, "r.txt", "top\nmid\nbot\n", "base");
        commit_file(&opts, &root, "r.txt", "top\nours\nbot\n", "ours");
        checkout_branch(&opts, &["-b", "side", &base.to_hex()]);
        commit_file(&opts, &root, "r.txt", "top\ntheirs\nbot\n", "theirs");
        checkout_branch(&opts, &["main"]);

        // First conflicting merge records preimage.
        assert_eq!(run(&opts, "merge", &v(&["side"])).unwrap(), 1);
        assert_eq!(run(&opts, "rerere", &v(&["status"])).unwrap(), 0);
        assert_eq!(run(&opts, "rerere", &v(&["remaining"])).unwrap(), 0);
        assert_eq!(run(&opts, "rerere", &v(&["diff"])).unwrap(), 0);

        // Resolve conflict and record postimage via `git rerere`.
        fs::write(root.join("r.txt"), "top\nresolved-by-rerere\nbot\n").unwrap();
        assert_eq!(run(&opts, "rerere", &v(&[])).unwrap(), 0);

        // Abort and re-merge: rerere automatically replays the resolution!
        assert_eq!(run(&opts, "merge", &v(&["--abort"])).unwrap(), 0);
        assert_eq!(run(&opts, "merge", &v(&["side"])).unwrap(), 1);
        assert_eq!(
            fs::read_to_string(root.join("r.txt")).unwrap(),
            "top\nresolved-by-rerere\nbot\n"
        );

        // `forget`, `gc`, and `clear`.
        assert_eq!(run(&opts, "rerere", &v(&["forget", "r.txt"])).unwrap(), 0);
        assert_eq!(run(&opts, "rerere", &v(&["gc"])).unwrap(), 0);
        assert_eq!(run(&opts, "rerere", &v(&["clear"])).unwrap(), 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn merge_after_fetch_hook_ff_no_ff_ff_only_and_strategy_opts() {
        let root = make_test_repo("pull-hook");
        let opts = opts_for(&root);

        let base = commit_file(&opts, &root, "p.txt", "base\n", "base");
        checkout_branch(&opts, &["-b", "remote-tip"]);
        let r1 = commit_file(&opts, &root, "p.txt", "remote1\n", "remote1");
        checkout_branch(&opts, &["main"]);

        // Fast-forward via merge_after_fetch.
        let mut repo = Repo::open(&opts).unwrap();
        assert_eq!(
            merge_after_fetch(
                &mut repo,
                &r1,
                "branch 'remote-tip' of .",
                &PullMergeOpts {
                    ff_only: true,
                    quiet: true,
                    ..PullMergeOpts::default()
                },
            )
            .unwrap(),
            0
        );
        assert_eq!(repo.refs().resolve("HEAD").unwrap().unwrap(), r1);

        // Diverged branch: ff_only fails, -X theirs resolves cleanly.
        checkout_branch(&opts, &["-b", "remote-div", &base.to_hex()]);
        let r2 = commit_file(&opts, &root, "p.txt", "remote-div\n", "remote-div");
        checkout_branch(&opts, &["main"]);

        let mut repo = Repo::open(&opts).unwrap();
        assert!(merge_after_fetch(
            &mut repo,
            &r2,
            "branch 'remote-div' of .",
            &PullMergeOpts {
                ff_only: true,
                quiet: true,
                ..PullMergeOpts::default()
            },
        )
        .is_err());

        let mut repo = Repo::open(&opts).unwrap();
        assert_eq!(
            merge_after_fetch(
                &mut repo,
                &r2,
                "branch 'remote-div' of .",
                &PullMergeOpts {
                    no_ff: true,
                    strategy_opts: vec!["theirs".to_string()],
                    message: Some("pull remote-div".to_string()),
                    quiet: true,
                    ..PullMergeOpts::default()
                },
            )
            .unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(root.join("p.txt")).unwrap(), "remote-div\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn branch_delete_and_rename_broken_symrefs_head_and_dash() {
        let root = make_test_repo("branch-bad-names");
        let opts = opts_for(&root);
        let c1 = commit_file(&opts, &root, "a.txt", "v1\n", "c1");
        let repo = Repo::open(&opts).unwrap();

        // 1. `branch -d` deletes symrefs and dangling symrefs with broken names without dereferencing.
        let broken_sym = root.join(".git/refs/heads/broken...symref");
        let broken_dangling = root.join(".git/refs/heads/broken...dangling");
        fs::write(&broken_sym, "ref: refs/heads/main\n").unwrap();
        fs::write(&broken_dangling, "ref: refs/heads/does-not-exist\n").unwrap();

        assert_eq!(
            run(&opts, "branch", &v(&["-d", "broken...symref"])).unwrap(),
            0
        );
        assert!(!broken_sym.exists());
        assert_eq!(repo.refs().resolve("refs/heads/main").unwrap(), Some(c1));

        assert_eq!(
            run(&opts, "branch", &v(&["-d", "broken...dangling"])).unwrap(),
            0
        );
        assert!(!broken_dangling.exists());

        // 2. `branch -d` and `branch -m` operate on `refs/heads/HEAD`.
        fs::write(
            root.join(".git/refs/heads/HEAD"),
            format!("{}\n", c1.to_hex()),
        )
        .unwrap();
        assert_eq!(run(&opts, "branch", &v(&["-m", "HEAD", "renamed-head"])).unwrap(), 0);
        assert!(!root.join(".git/refs/heads/HEAD").exists());
        assert_eq!(
            repo.refs().resolve("refs/heads/renamed-head").unwrap(),
            Some(c1)
        );

        fs::write(
            root.join(".git/refs/heads/HEAD"),
            format!("{}\n", c1.to_hex()),
        )
        .unwrap();
        assert_eq!(run(&opts, "branch", &v(&["-d", "HEAD"])).unwrap(), 0);
        assert!(!root.join(".git/refs/heads/HEAD").exists());

        // 3. `branch -m -- -dash dash` and `branch -d -- -dash` work for leading-dash branches.
        fs::write(
            root.join(".git/refs/heads/-dash"),
            format!("{}\n", c1.to_hex()),
        )
        .unwrap();
        assert_eq!(
            run(&opts, "branch", &v(&["-m", "--", "-dash", "dash"])).unwrap(),
            0
        );
        assert!(!root.join(".git/refs/heads/-dash").exists());
        assert_eq!(repo.refs().resolve("refs/heads/dash").unwrap(), Some(c1));

        fs::write(
            root.join(".git/refs/heads/-dash"),
            format!("{}\n", c1.to_hex()),
        )
        .unwrap();
        assert_eq!(run(&opts, "branch", &v(&["-d", "--", "-dash"])).unwrap(), 0);
        assert!(!root.join(".git/refs/heads/-dash").exists());

        // 4. Path-traversal branch names are safely rejected.
        assert_eq!(
            run(&opts, "branch", &v(&["-d", "../../HEAD"])).unwrap(),
            1
        );
        assert!(root.join(".git/HEAD").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn reset_merge_and_keep_preserve_untracked_while_hard_overwrites() {
        let root = make_test_repo("reset-untracked");
        let opts = opts_for(&root);

        let c1 = commit_file(&opts, &root, "u.txt", "tracked\n", "add u");
        assert_eq!(
            crate::cmd::worktree::run(&opts, "rm", &v(&["u.txt"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "remove u"])).unwrap(),
            0
        );

        // Place an untracked file at `u.txt`.
        fs::write(root.join("u.txt"), b"precious untracked\n").unwrap();

        // `reset --merge` must refuse and preserve the untracked file.
        let err = run(&opts, "reset", &v(&["--merge", &c1.to_hex()])).unwrap_err();
        assert!(
            err.message.contains("Untracked working tree file 'u.txt' would be overwritten"),
            "unexpected reset --merge error: {}",
            err.message
        );
        assert_eq!(
            fs::read_to_string(root.join("u.txt")).unwrap(),
            "precious untracked\n"
        );

        // `reset --keep` must also refuse and preserve the untracked file.
        let err = run(&opts, "reset", &v(&["--keep", &c1.to_hex()])).unwrap_err();
        assert!(
            err.message.contains("Untracked working tree file 'u.txt' would be overwritten"),
            "unexpected reset --keep error: {}",
            err.message
        );
        assert_eq!(
            fs::read_to_string(root.join("u.txt")).unwrap(),
            "precious untracked\n"
        );

        // Untracked directory at `u.txt` is also protected on `reset --merge`.
        fs::remove_file(root.join("u.txt")).unwrap();
        fs::create_dir_all(root.join("u.txt")).unwrap();
        fs::write(root.join("u.txt/child"), b"keep me\n").unwrap();
        let err = run(&opts, "reset", &v(&["--merge", &c1.to_hex()])).unwrap_err();
        assert!(
            err.message.contains("Updating 'u.txt' would lose untracked files"),
            "unexpected dir error: {}",
            err.message
        );
        assert_eq!(
            fs::read_to_string(root.join("u.txt/child")).unwrap(),
            "keep me\n"
        );
        fs::remove_dir_all(root.join("u.txt")).unwrap();

        // Put back untracked file and verify `reset --hard` overwrites it cleanly.
        fs::write(root.join("u.txt"), b"overwrite me\n").unwrap();
        assert_eq!(
            run(&opts, "reset", &v(&["--hard", &c1.to_hex()])).unwrap(),
            0
        );
        assert_eq!(fs::read_to_string(root.join("u.txt")).unwrap(), "tracked\n");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn branch_empty_repo_and_nonexistent_diagnostics_preserve_unborn_rename() {
        let root = make_test_repo("branch-empty-diag");
        let opts = opts_for(&root);

        // Empty repo (unborn HEAD on `main`): `--edit-description` returns exit 1 (`error:`).
        let e1 = run(&opts, "branch", &v(&["--edit-description"])).unwrap_err();
        assert_eq!(e1.code, 1);
        assert_eq!(e1.message, "No commit on branch 'main' yet.");

        let e2 = run(&opts, "branch", &v(&["--edit-description", "main"])).unwrap_err();
        assert_eq!(e2.code, 1);
        assert_eq!(e2.message, "No commit on branch 'main' yet.");

        // Empty repo: `--set-upstream-to` and `-c` return exit 128 (`fatal:`).
        let f1 = run(&opts, "branch", &v(&["--set-upstream-to=non-existent"])).unwrap_err();
        assert_eq!(f1.code, 128);
        assert_eq!(f1.message, "No commit on branch 'main' yet.");

        let f2 = run(&opts, "branch", &v(&["-c", "new-branch"])).unwrap_err();
        assert_eq!(f2.code, 128);
        assert_eq!(f2.message, "No commit on branch 'main' yet.");

        // Empty repo: unborn-branch rename `-m` still succeeds and repoints HEAD.
        assert_eq!(run(&opts, "branch", &v(&["-m", "trunk"])).unwrap(), 0);
        let repo = Repo::open(&opts).unwrap();
        assert_eq!(
            repo.refs().read_head().unwrap(),
            Head::Unborn {
                refname: "refs/heads/trunk".to_string()
            }
        );

        // Create a commit and verify non-existent branch diagnostics.
        commit_file(&opts, &root, "f.txt", "hello\n", "initial");

        let ne1 = run(&opts, "branch", &v(&["--edit-description", "non-existent"])).unwrap_err();
        assert_eq!(ne1.code, 1);
        assert_eq!(ne1.message, "No branch named 'non-existent'.");

        let ne2 = run(
            &opts,
            "branch",
            &v(&["--set-upstream-to=non-existent", "non-existent"]),
        )
        .unwrap_err();
        assert_eq!(ne2.code, 128);
        assert_eq!(ne2.message, "branch 'non-existent' does not exist");

        let ne3 = run(&opts, "branch", &v(&["-c", "non-existent", "new-branch"])).unwrap_err();
        assert_eq!(ne3.code, 128);
        assert_eq!(ne3.message, "No branch named 'non-existent'.");

        let ne4 = run(&opts, "branch", &v(&["-m", "non-existent", "new-branch"])).unwrap_err();
        assert_eq!(ne4.code, 128);
        assert_eq!(ne4.message, "No branch named 'non-existent'.");

        let _ = fs::remove_dir_all(&root);
    }
}



