//! Merge, reset, branch, tag, stash, and rerere subcommands:
//! `merge`, `merge-file`, `merge-tree`, `merge-recursive`, `merge-recursive-ours`,
//! `merge-recursive-theirs`, `reset`, `branch`, `tag`, `stash`, `rerere`, plus the
//! `merge_after_fetch` composition hook for `pull`.

use crate::cli_util::{
    abbrev_oid, build_pathspec, checkout_tree_case_aware, core_ignorecase, peel_to_commit,
    peel_to_tree, quote_path_for_config, resolve_rev, CliError, IdentResolver,
};
use crate::cmd::diff::{parse_diff_opt, render_tree_diff, DiffCliOpts};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_hash_zlib::Sha1;
use rgit_index_worktree::cache_tree::{CacheTree, CacheTreeEntry};
use rgit_index_worktree::{
    status, CheckoutTreeOptions, EntryFlags, Index, IndexEntry, IndexWriteOptions, StatData,
    StatusOptions, StatusState, WorktreeOps,
};
use rgit_merge_rebase::{
    abort_merge, apply_merge_to_worktree, clear_merge_state, copy_branch, create_branch,
    create_tag, delete_branch, delete_tag, is_merge_in_progress, list_branches_filtered,
    list_tags_with_odb, merge_blobs, merge_commits, merge_trees, rename_branch,
    reset_with_reflog_label, set_branch_upstream, stash_apply, stash_branch, stash_clear,
    stash_drop, stash_list, stash_pop, stash_push_with_options, stash_store, write_merge_state,
    BlobMergeOptions, BranchInfo, BranchListOptions, BranchListScope, BranchOptions, ConflictStyle,
    MergeFavor, MergeOptions, MergeResult, MergeState, MergeStatus, ResetKind, ResetOptions,
    StashPushOptions, TagInfo, TagOptions,
};
use rgit_object::{
    compare_tree_names, hash_object, Commit, FileMode, ObjectId, ObjectKind, Signature, Tag, Tree,
    TreeEntry,
};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, IgnoreStack, RefName, RefValue};
use rgit_revwalk_diff::{
    diff_blobs, is_ancestor, merge_base_octopus, peel, peel_to_non_tag, DiffAlgorithm, DiffOptions,
    LineKind, RevWalk,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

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
        "reset" => cmd_reset(opts, args),
        "branch" => cmd_branch(opts, args),
        "tag" => cmd_tag(opts, args),
        "stash" => cmd_stash(opts, args),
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
enum CleanupMode {
    Strip,
    Whitespace,
    Verbatim,
    Scissors,
}

fn resolve_cleanup_mode(config: &Config, explicit: Option<&str>, default_mode: CleanupMode) -> Result<CleanupMode, CliError> {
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

fn comment_char_from_config(config: &Config) -> char {
    config
        .get("core.commentchar")
        .and_then(|s| s.chars().next())
        .filter(|&c| c != '\n' && c != '\r')
        .unwrap_or('#')
}

fn cleanup_message(raw: &str, mode: CleanupMode, comment_char: char) -> String {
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

fn read_file_or_stdin(spec: &str) -> Result<String, CliError> {
    if spec == "-" {
        let mut s = String::new();
        io::stdin().read_to_string(&mut s)?;
        Ok(s)
    } else {
        fs::read_to_string(spec)
            .map_err(|e| CliError::fatal(format!("could not read '{}': {}", spec, e)))
    }
}

fn empty_tree_oid() -> ObjectId {
    ObjectId::from_hex(EMPTY_TREE_HEX).expect("valid empty tree oid")
}

fn flatten_tree_leaves(odb: &Odb, tree_id: &ObjectId) -> Result<BTreeMap<Vec<u8>, (FileMode, ObjectId)>, CliError> {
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

fn read_commit(odb: &Odb, oid: &ObjectId) -> Result<Commit, CliError> {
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

fn glob_match_pattern(pattern: &str, text: &str, icase: bool) -> bool {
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

fn compute_ahead_behind(odb: &Odb, local: &ObjectId, upstream: &ObjectId) -> Result<(usize, usize), CliError> {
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

fn compare_version_refname(a: &str, b: &str) -> Ordering {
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
                if let Some(up_ref) = resolve_branch_upstream_fullref(repo.config(), short) {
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
    let stash_oid = create_unreferenced_stash_commit(repo, &idx, Some("autostash"))?;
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
    if apply_stash_commit_direct(repo, &mut idx, &oid, false).is_err() {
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

fn resolve_branch_upstream_fullref(config: &Config, branch_short: &str) -> Option<String> {
    let remote = config.get(&format!("branch.{}.remote", branch_short))?;
    let merge = config.get(&format!("branch.{}.merge", branch_short))?;
    if remote == "." {
        Some(merge)
    } else if let Some(short) = merge.strip_prefix("refs/heads/") {
        Some(format!("refs/remotes/{}/{}", remote, short))
    } else {
        Some(merge)
    }
}

// ===========================================================================
// 8. `git stash`
// ===========================================================================

fn cmd_stash(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;

    if args.is_empty() {
        return cmd_stash_push(opts, &repo, &[], false);
    }

    match args[0].as_str() {
        "push" => cmd_stash_push(opts, &repo, &args[1..], false),
        "save" => cmd_stash_push(opts, &repo, &args[1..], true),
        "list" => cmd_stash_list(&repo, &args[1..]),
        "show" => cmd_stash_show(&repo, &args[1..]),
        "apply" => cmd_stash_apply_or_pop(&repo, &args[1..], false),
        "pop" => cmd_stash_apply_or_pop(&repo, &args[1..], true),
        "drop" => cmd_stash_drop(&repo, &args[1..]),
        "clear" => cmd_stash_clear(&repo, &args[1..]),
        "branch" => cmd_stash_branch(&repo, &args[1..]),
        "create" => cmd_stash_create(&repo, &args[1..]),
        "store" => cmd_stash_store(&repo, &args[1..]),
        first if first.starts_with('-') => cmd_stash_push(opts, &repo, args, false),
        other => Err(CliError::usage(format!(
            "usage: git stash [push|save|list|show|apply|pop|drop|clear|branch|create|store] (unknown subcommand '{}')",
            other
        ))),
    }
}

fn cmd_stash_push(
    opts: &GlobalOpts,
    repo: &Repo,
    args: &[String],
    legacy_save: bool,
) -> Result<i32, CliError> {
    let _ = repo.work_tree()?;

    let mut include_untracked = false;
    let mut include_all = false;
    let mut keep_index = false;
    let mut staged_only = false;
    let mut patch_mode = false;
    let mut quiet = false;
    let mut message: Option<String> = None;
    let mut pathspec_from_file: Option<PathBuf> = None;
    let mut pathspec_file_nul = false;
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
            "-u" | "--include-untracked" => include_untracked = true,
            "--no-include-untracked" => include_untracked = false,
            "-a" | "--all" => include_all = true,
            "--no-all" => include_all = false,
            "-k" | "--keep-index" => keep_index = true,
            "--no-keep-index" => keep_index = false,
            "-S" | "--staged" => staged_only = true,
            "-q" | "--quiet" => quiet = true,
            "-p" | "--patch" => patch_mode = true,
            "-m" | "--message" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-m' requires a value"))?;
                message = Some(v.clone());
            }
            "--pathspec-file-nul" => pathspec_file_nul = true,
            "--pathspec-from-file" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--pathspec-from-file' requires a value"))?;
                pathspec_from_file = Some(PathBuf::from(v));
            }
            s if s.starts_with("--message=") => {
                message = Some(s["--message=".len()..].to_string());
            }
            s if s.starts_with("-m") && s.len() > 2 => {
                message = Some(s[2..].to_string());
            }
            s if s.starts_with("--pathspec-from-file=") => {
                pathspec_from_file = Some(PathBuf::from(&s["--pathspec-from-file=".len()..]));
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => positional.push(arg.to_string()),
        }
        i += 1;
    }

    if pathspec_from_file.is_some() && patch_mode {
        return Err(CliError::fatal(
            "options '--pathspec-from-file' and '--patch' cannot be used together",
        ));
    }
    if pathspec_file_nul && pathspec_from_file.is_none() {
        return Err(CliError::fatal(
            "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
        ));
    }
    if !legacy_save && pathspec_from_file.is_some() && !positional.is_empty() {
        return Err(CliError::fatal(
            "'--pathspec-from-file' and pathspec arguments cannot be used together",
        ));
    }
    if patch_mode {
        return Err(CliError::fatal("interactive --patch stash is not supported"));
    }

    let pathspec = if legacy_save {
        if !positional.is_empty() && message.is_none() {
            message = Some(positional.join(" "));
        }
        None
    } else if !positional.is_empty() || pathspec_from_file.is_some() {
        Some(build_pathspec(
            opts,
            repo.prefix(),
            &positional,
            pathspec_from_file.as_deref(),
            pathspec_file_nul,
        )?)
    } else {
        None
    };

    let sig = IdentResolver::new(repo.config()).resolve_committer(None).ok();
    let mut index = repo.index()?;
    let push_opts = StashPushOptions {
        message: message.clone(),
        include_untracked,
        include_all,
        keep_index,
        staged_only,
        pathspec,
        signature: sig,
    };

    match stash_push_with_options(repo.paths(), repo.odb(), repo.refs(), &mut index, &push_opts)? {
        Some(_oid) => {
            if !quiet {
                let list = stash_list(repo.paths(), repo.refs())?;
                if let Some(top) = list.first() {
                    println!("Saved working directory and index state {}", top.message);
                } else {
                    println!("Saved working directory and index state");
                }
            }
            Ok(0)
        }
        None => {
            if !quiet {
                println!("No local changes to save");
            }
            Ok(0)
        }
    }
}

fn cmd_stash_list(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut max_count: Option<usize> = None;
    let mut format: Option<String> = None;
    let mut oneline = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-n" | "--max-count" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-n' requires a value"))?;
                max_count = Some(
                    v.parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid count '{}'", v)))?,
                );
            }
            "--oneline" => oneline = true,
            s if s.starts_with("--format=") => format = Some(s["--format=".len()..].to_string()),
            s if s.starts_with("--pretty=") => {
                let p = &s["--pretty=".len()..];
                if let Some(f) = p.strip_prefix("format:").or_else(|| p.strip_prefix("tformat:")) {
                    format = Some(f.to_string());
                } else if p == "oneline" {
                    oneline = true;
                }
            }
            s if s.starts_with("-n") && s.len() > 2 => {
                max_count = Some(
                    s[2..]
                        .parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid count '{}'", s)))?,
                );
            }
            _ => {}
        }
        i += 1;
    }

    let entries = stash_list(repo.paths(), repo.refs())?;
    let limit = max_count.unwrap_or(entries.len());
    for entry in entries.into_iter().take(limit) {
        if let Some(ref fmt) = format {
            let short = abbrev_oid(repo.odb(), repo.config(), &entry.id, None);
            let rendered = fmt
                .replace("%H", &entry.id.to_hex())
                .replace("%h", &short)
                .replace("%gd", &format!("stash@{{{}}}", entry.index))
                .replace("%gs", &entry.message)
                .replace("%s", &entry.message);
            println!("{}", rendered);
        } else if oneline {
            let short = abbrev_oid(repo.odb(), repo.config(), &entry.id, None);
            println!("{} {}", short, entry.message);
        } else {
            println!("stash@{{{}}}: {}", entry.index, entry.message);
        }
    }
    Ok(0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StashUntrackedMode {
    None,
    Include,
    Only,
}

fn cmd_stash_show(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut diff_opts = DiffCliOpts::default();
    let cfg_include = repo
        .config()
        .get_bool("stash.showincludeuntracked")
        .and_then(|r| r.ok())
        .unwrap_or(false);
    let mut untracked_mode = if cfg_include {
        StashUntrackedMode::Include
    } else {
        StashUntrackedMode::None
    };
    let mut stash_spec: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "-u" || arg == "--include-untracked" {
            untracked_mode = StashUntrackedMode::Include;
            i += 1;
            continue;
        }
        if arg == "--no-include-untracked" {
            untracked_mode = StashUntrackedMode::None;
            i += 1;
            continue;
        }
        if arg == "--only-untracked" {
            untracked_mode = StashUntrackedMode::Only;
            i += 1;
            continue;
        }
        if parse_diff_opt(args, &mut i, &mut diff_opts)? {
            continue;
        }
        if arg == "--" {
            i += 1;
            continue;
        }
        if stash_spec.is_none() {
            stash_spec = Some(arg.to_string());
        } else {
            return Err(CliError::usage(format!("unexpected argument '{}'", arg)));
        }
        i += 1;
    }

    if !diff_opts.any_format_explicit {
        let show_stat = repo
            .config()
            .get_bool("stash.showstat")
            .and_then(|r| r.ok())
            .unwrap_or(true);
        let show_patch = repo
            .config()
            .get_bool("stash.showpatch")
            .and_then(|r| r.ok())
            .unwrap_or(false);
        diff_opts.stat = show_stat;
        diff_opts.patch = show_patch;
        diff_opts.any_format_explicit = true;
    }

    let stash_oid = resolve_stash_arg_oid(repo, stash_spec.as_deref())?;
    let stash_commit = read_commit(repo.odb(), &stash_oid)?;
    let parents = stash_commit.parents();
    if parents.len() < 2 {
        return Err(CliError::fatal(format!(
            "'{}' is not a stash-like commit",
            stash_spec.as_deref().unwrap_or("stash@{0}")
        )));
    }
    let base_tree = *read_commit(repo.odb(), &parents[0])?.tree();
    let w_tree = *stash_commit.tree();

    let effective_new_tree = match untracked_mode {
        StashUntrackedMode::Only => {
            if let Some(u_oid) = parents.get(2) {
                *read_commit(repo.odb(), u_oid)?.tree()
            } else {
                empty_tree_oid()
            }
        }
        StashUntrackedMode::Include => {
            if let Some(u_oid) = parents.get(2) {
                let u_tree = *read_commit(repo.odb(), u_oid)?.tree();
                merge_trees_overlay(repo.odb(), &w_tree, &u_tree)?
            } else {
                w_tree
            }
        }
        StashUntrackedMode::None => w_tree,
    };

    let old_tree = if untracked_mode == StashUntrackedMode::Only {
        None
    } else {
        Some(&base_tree)
    };
    let mut out = io::stdout().lock();
    let _ = render_tree_diff(repo, old_tree, Some(&effective_new_tree), None, &diff_opts, &mut out)?;
    Ok(0)
}

fn cmd_stash_apply_or_pop(repo: &Repo, args: &[String], pop: bool) -> Result<i32, CliError> {
    let _ = repo.work_tree()?;

    let mut restore_index = false;
    let mut quiet = false;
    let mut stash_spec: Option<String> = None;

    for arg in args {
        match arg.as_str() {
            "--index" => restore_index = true,
            "-q" | "--quiet" => quiet = true,
            s if s.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => {
                if stash_spec.is_some() {
                    return Err(CliError::usage("too many arguments"));
                }
                stash_spec = Some(arg.clone());
            }
        }
    }

    let mut index = repo.index()?;
    let maybe_idx = parse_stash_index_spec(stash_spec.as_deref())?;

    if let Some(idx_num) = maybe_idx {
        let entries = stash_list(repo.paths(), repo.refs())?;
        let target_entry = entries.get(idx_num).cloned().ok_or_else(|| {
            CliError::fatal(format!(
                "stash@{{{}}} is not a valid reference",
                idx_num
            ))
        })?;
        if let Some(code) = check_stash_skip_worktree_overwrites(repo, &index, &target_entry.id)? {
            return Ok(code);
        }
        if pop {
            match stash_pop(repo.paths(), repo.odb(), repo.refs(), &mut index, Some(idx_num), restore_index) {
                Ok(()) => {
                    if !quiet {
                        print_short_stash_status(repo, &mut index)?;
                        println!(
                            "Dropped stash@{{{}}} ({})",
                            idx_num,
                            target_entry.id.to_hex()
                        );
                    }
                    Ok(0)
                }
                Err(rgit_merge_rebase::Error::Conflicts(paths)) => {
                    for p in &paths {
                        println!("CONFLICT (content): Merge conflict in {}", p);
                    }
                    eprintln!("The stash entry is kept in case you need it again.");
                    Ok(1)
                }
                Err(e) => Err(CliError::from(e)),
            }
        } else {
            match stash_apply(repo.paths(), repo.odb(), repo.refs(), &mut index, Some(idx_num), restore_index) {
                Ok(()) => {
                    if !quiet {
                        print_short_stash_status(repo, &mut index)?;
                    }
                    Ok(0)
                }
                Err(rgit_merge_rebase::Error::Conflicts(paths)) => {
                    for p in &paths {
                        println!("CONFLICT (content): Merge conflict in {}", p);
                    }
                    Ok(1)
                }
                Err(e) => Err(CliError::from(e)),
            }
        }
    } else {
        // Explicit commit OID (e.g. from `git stash create`).
        if pop {
            return Err(CliError::fatal(format!(
                "'{}' is not a stash reference",
                stash_spec.as_deref().unwrap_or("")
            )));
        }
        let oid = resolve_stash_arg_oid(repo, stash_spec.as_deref())?;
        if let Some(code) = check_stash_skip_worktree_overwrites(repo, &index, &oid)? {
            return Ok(code);
        }
        match apply_stash_commit_direct(repo, &mut index, &oid, restore_index) {
            Ok(()) => {
                if !quiet {
                    print_short_stash_status(repo, &mut index)?;
                }
                Ok(0)
            }
            Err(e) if e.code == 1 => Ok(1),
            Err(e) => Err(e),
        }
    }
}

fn check_stash_skip_worktree_overwrites(
    repo: &Repo,
    index: &Index,
    stash_oid: &ObjectId,
) -> Result<Option<i32>, CliError> {
    let skip_entries: Vec<&rgit_index_worktree::IndexEntry> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0 && e.flags().skip_worktree())
        .collect();
    if skip_entries.is_empty() {
        return Ok(None);
    }
    let wt = repo.work_tree()?;
    let w_commit = read_commit(repo.odb(), stash_oid)?;
    let Some(&base_cid) = w_commit.parents().first() else {
        return Ok(None);
    };
    let b_commit = read_commit(repo.odb(), &base_cid)?;
    let b_flat = super::index::flatten_tree(repo.odb(), b_commit.tree())?;
    let w_flat = super::index::flatten_tree(repo.odb(), w_commit.tree())?;

    let mut overwritten: Vec<String> = Vec::new();
    for entry in skip_entries {
        let rel = entry.path();
        if b_flat.get(rel) == w_flat.get(rel) {
            continue;
        }
        let fs_path = super::index::join_wt(wt, rel);
        match fs::symlink_metadata(&fs_path) {
            Ok(meta) => {
                let dirty = if meta.is_dir() {
                    true
                } else if meta.file_type().is_symlink() {
                    let target = fs::read_link(&fs_path)?;
                    let oid = rgit_object::hash_object(
                        rgit_object::ObjectKind::Blob,
                        target.as_os_str().as_bytes(),
                    );
                    !entry.is_symlink() || oid != *entry.id()
                } else {
                    let data = fs::read(&fs_path)?;
                    let oid = rgit_object::hash_object(rgit_object::ObjectKind::Blob, &data);
                    oid != *entry.id()
                };
                if dirty {
                    overwritten.push(String::from_utf8_lossy(rel).into_owned());
                }
            }
            Err(e) if super::index::is_missing_err(&e) => {}
            Err(e) => return Err(CliError::from(e)),
        }
    }

    if !overwritten.is_empty() {
        eprintln!("error: Your local changes to the following files would be overwritten by merge:");
        for p in &overwritten {
            eprintln!("\t{}", p);
        }
        eprintln!("Please commit your changes or stash them before you merge.");
        eprintln!("Aborting");
        return Ok(Some(1));
    }

    Ok(None)
}

fn cmd_stash_drop(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut quiet = false;
    let mut stash_spec: Option<String> = None;

    for arg in args {
        match arg.as_str() {
            "-q" | "--quiet" => quiet = true,
            s if s.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => {
                if stash_spec.is_some() {
                    return Err(CliError::usage("too many arguments"));
                }
                stash_spec = Some(arg.clone());
            }
        }
    }

    let idx = parse_stash_index_spec(stash_spec.as_deref())?.ok_or_else(|| {
        CliError::fatal(format!(
            "'{}' is not a stash reference",
            stash_spec.as_deref().unwrap_or("")
        ))
    })?;
    let entries = stash_list(repo.paths(), repo.refs())?;
    let oid = entries
        .get(idx)
        .map(|e| e.id)
        .ok_or_else(|| CliError::fatal(format!("stash@{{{}}} is not a valid reference", idx)))?;

    stash_drop(repo.paths(), repo.refs(), Some(idx))?;
    if !quiet {
        let label = stash_spec
            .as_deref()
            .filter(|s| s.starts_with("stash@{"))
            .map(str::to_string)
            .unwrap_or_else(|| format!("stash@{{{}}}", idx));
        println!("Dropped {} ({})", label, oid.to_hex());
    }
    Ok(0)
}

fn cmd_stash_clear(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    if !args.is_empty() {
        return Err(CliError::usage("usage: git stash clear"));
    }
    stash_clear(repo.paths(), repo.refs())?;
    Ok(0)
}

fn cmd_stash_branch(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let _ = repo.work_tree()?;
    if args.is_empty() || args.len() > 2 {
        return Err(CliError::usage("usage: git stash branch <branchname> [<stash>]"));
    }
    let branch_name = &args[0];
    let stash_spec = args.get(1).map(String::as_str);
    let idx = parse_stash_index_spec(stash_spec)?.ok_or_else(|| {
        CliError::fatal(format!(
            "'{}' is not a stash reference",
            stash_spec.unwrap_or("")
        ))
    })?;

    let entries = stash_list(repo.paths(), repo.refs())?;
    let stash_oid = entries
        .get(idx)
        .map(|e| e.id)
        .ok_or_else(|| CliError::fatal(format!("stash@{{{}}} is not a valid reference", idx)))?;

    let mut index = repo.index()?;
    let _base = stash_branch(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        &mut index,
        branch_name,
        Some(idx),
    )?;
    println!("Switched to a new branch '{}'", branch_name);
    print_short_stash_status(repo, &mut index)?;
    println!("Dropped stash@{{{}}} ({})", idx, stash_oid.to_hex());
    Ok(0)
}

fn cmd_stash_create(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let _ = repo.work_tree()?;
    let msg = if args.is_empty() {
        None
    } else {
        Some(args.join(" "))
    };
    let index = repo.index()?;
    if let Some(oid) = create_unreferenced_stash_commit(repo, &index, msg.as_deref())? {
        println!("{}", oid.to_hex());
    }
    Ok(0)
}

fn cmd_stash_store(repo: &Repo, args: &[String]) -> Result<i32, CliError> {
    let mut message: Option<String> = None;
    let mut quiet = false;
    let mut commit_spec: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-m" | "--message" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-m' requires a value"))?;
                message = Some(v.clone());
            }
            "-q" | "--quiet" => quiet = true,
            s if s.starts_with("--message=") => {
                message = Some(s["--message=".len()..].to_string());
            }
            s if s.starts_with("-m") && s.len() > 2 => {
                message = Some(s[2..].to_string());
            }
            s if s.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => {
                if commit_spec.is_some() {
                    return Err(CliError::usage("too many arguments"));
                }
                commit_spec = Some(arg.to_string());
            }
        }
        i += 1;
    }

    let spec = commit_spec.ok_or_else(|| CliError::usage("usage: git stash store [-m <msg>] [-q] <commit>"))?;
    let oid = resolve_rev(repo, &spec)?;
    let cid = peel_to_commit(repo.odb(), &oid)?;
    let sig = IdentResolver::new(repo.config()).resolve_committer(None).ok();
    match stash_store(repo.paths(), repo.refs(), &cid, message.as_deref(), sig.as_ref()) {
        Ok(()) => Ok(0),
        Err(e) => {
            if quiet {
                Ok(1)
            } else {
                Err(CliError::from(e))
            }
        }
    }
}

fn parse_stash_index_spec(spec: Option<&str>) -> Result<Option<usize>, CliError> {
    let Some(s) = spec else {
        return Ok(Some(0));
    };
    if s == "stash" || s == "refs/stash" {
        return Ok(Some(0));
    }
    if let Some(inner) = s
        .strip_prefix("stash@{")
        .or_else(|| s.strip_prefix("refs/stash@{"))
        .and_then(|r| r.strip_suffix('}'))
    {
        let n = inner
            .parse::<usize>()
            .map_err(|_| CliError::fatal(format!("'{}' is not a valid stash index", s)))?;
        return Ok(Some(n));
    }
    if s.chars().all(|c| c.is_ascii_digit()) && !s.is_empty() {
        let n = s
            .parse::<usize>()
            .map_err(|_| CliError::fatal(format!("'{}' is not a valid stash index", s)))?;
        return Ok(Some(n));
    }
    Ok(None)
}

fn resolve_stash_arg_oid(repo: &Repo, spec: Option<&str>) -> Result<ObjectId, CliError> {
    if let Some(idx) = parse_stash_index_spec(spec)? {
        let entries = stash_list(repo.paths(), repo.refs())?;
        return entries
            .get(idx)
            .map(|e| e.id)
            .ok_or_else(|| CliError::fatal(format!("stash@{{{}}} is not a valid reference", idx)));
    }
    let s = spec.unwrap();
    let oid = resolve_rev(repo, s)?;
    peel_to_commit(repo.odb(), &oid)
}

fn print_short_stash_status(repo: &Repo, index: &mut Index) -> Result<(), CliError> {
    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
    let st = status(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        index,
        &ignore,
        &StatusOptions {
            untracked: Some(1),
            may_write_index: !repo.no_optional_locks(),
            ..StatusOptions::default()
        },
    )?;
    match repo.refs().read_head()? {
        Head::Attached { refname, .. } => {
            println!("On branch {}", refname.strip_prefix("refs/heads/").unwrap_or(&refname));
        }
        Head::Detached { id } => {
            println!("HEAD detached at {}", abbrev_oid(repo.odb(), repo.config(), &id, None));
        }
        Head::Unborn { refname } => {
            println!("On branch {}", refname.strip_prefix("refs/heads/").unwrap_or(&refname));
        }
    }
    let staged: Vec<_> = st
        .entries
        .iter()
        .filter(|e| !matches!(e.index_state, StatusState::Unmodified | StatusState::Untracked | StatusState::Ignored))
        .collect();
    if !staged.is_empty() {
        println!("Changes to be committed:");
        for e in staged {
            let rel = repo.display_path(&String::from_utf8_lossy(&e.path));
            println!("\t{:?}:\t{}", e.index_state, rel);
        }
    }
    let unstaged: Vec<_> = st
        .entries
        .iter()
        .filter(|e| !matches!(e.worktree_state, StatusState::Unmodified | StatusState::Untracked | StatusState::Ignored))
        .collect();
    if !unstaged.is_empty() {
        println!("Changes not staged for commit:");
        for e in unstaged {
            let rel = repo.display_path(&String::from_utf8_lossy(&e.path));
            println!("\t{:?}:\t{}", e.worktree_state, rel);
        }
    }
    Ok(())
}

fn create_unreferenced_stash_commit(
    repo: &Repo,
    index: &Index,
    custom_msg: Option<&str>,
) -> Result<Option<ObjectId>, CliError> {
    let wt = repo.work_tree()?;
    let head = repo.refs().read_head()?;
    let head_oid = head
        .id()
        .ok_or_else(|| CliError::fatal("You do not have the initial commit yet"))?;
    let head_commit = read_commit(repo.odb(), &head_oid)?;
    let head_tree = *head_commit.tree();
    let head_leaves = flatten_tree_leaves(repo.odb(), &head_tree)?;

    let mut index_leaves: BTreeMap<Vec<u8>, (FileMode, ObjectId)> = BTreeMap::new();
    for entry in index.entries() {
        if entry.stage() != 0 || entry.flags().intent_to_add() {
            continue;
        }
        let mode = FileMode::from_octal(entry.mode())
            .ok_or_else(|| CliError::fatal(format!("invalid mode {:o}", entry.mode())))?;
        index_leaves.insert(entry.path().to_vec(), (mode, *entry.id()));
    }

    let mut worktree_leaves = index_leaves.clone();
    let mut dirty = index_leaves != head_leaves;

    for (path, &(idx_mode, idx_oid)) in &index_leaves {
        let fs_path = wt.join(String::from_utf8_lossy(path).as_ref());
        match fs::symlink_metadata(&fs_path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                let target = fs::read_link(&fs_path)?;
                let bytes = target.to_string_lossy().as_bytes().to_vec();
                let oid = repo.odb().write(ObjectKind::Blob, &bytes)?;
                if idx_mode != FileMode::Symlink || oid != idx_oid {
                    worktree_leaves.insert(path.clone(), (FileMode::Symlink, oid));
                    dirty = true;
                }
            }
            Ok(meta) if meta.is_file() => {
                let bytes = fs::read(&fs_path)?;
                let oid = hash_object(ObjectKind::Blob, &bytes);
                #[cfg(unix)]
                let is_exec = {
                    use std::os::unix::fs::PermissionsExt;
                    (meta.permissions().mode() & 0o111) != 0
                };
                #[cfg(not(unix))]
                let is_exec = false;
                let mode = if is_exec {
                    FileMode::Executable
                } else {
                    FileMode::Regular
                };
                if oid != idx_oid || mode != idx_mode {
                    let written = repo.odb().write(ObjectKind::Blob, &bytes)?;
                    worktree_leaves.insert(path.clone(), (mode, written));
                    dirty = true;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                worktree_leaves.remove(path);
                dirty = true;
            }
            _ => {}
        }
    }

    if !dirty {
        return Ok(None);
    }

    let i_tree = write_tree_from_leaves(repo.odb(), &index_leaves)?;
    let w_tree = write_tree_from_leaves(repo.odb(), &worktree_leaves)?;

    let who = IdentResolver::new(repo.config()).resolve_committer(None)?;
    let branch_label = match &head {
        Head::Attached { refname, .. } => refname.strip_prefix("refs/heads/").unwrap_or(refname),
        _ => "(no branch)",
    };
    let head_short = abbrev_oid(repo.odb(), repo.config(), &head_oid, None);
    let head_subj = head_commit.subject();

    let i_msg = format!("index on {}: {} {}\n", branch_label, head_short, head_subj);
    let i_commit = Commit::new(i_tree, vec![head_oid], who.clone(), who.clone(), Vec::new(), i_msg);
    let i_oid = repo.odb().write(ObjectKind::Commit, &i_commit.serialize())?;

    let w_msg = match custom_msg.filter(|m| !m.is_empty()) {
        Some(m) => format!("On {}: {}\n", branch_label, m),
        None => format!("WIP on {}: {} {}\n", branch_label, head_short, head_subj),
    };
    let w_commit = Commit::new(w_tree, vec![head_oid, i_oid], who.clone(), who, Vec::new(), w_msg);
    let w_oid = repo.odb().write(ObjectKind::Commit, &w_commit.serialize())?;
    Ok(Some(w_oid))
}

fn apply_stash_commit_direct(
    repo: &Repo,
    index: &mut Index,
    stash_oid: &ObjectId,
    restore_index: bool,
) -> Result<(), CliError> {
    let stash_commit = read_commit(repo.odb(), stash_oid)?;
    let parents = stash_commit.parents();
    if parents.len() < 2 {
        return Err(CliError::fatal(format!(
            "'{}' is not a stash-like commit",
            stash_oid.to_hex()
        )));
    }
    let base_tree = *read_commit(repo.odb(), &parents[0])?.tree();
    let w_tree = *stash_commit.tree();
    let cur_index_tree = index.write_tree(repo.odb())?;

    let mo = MergeOptions {
        ours_label: "Updated upstream".into(),
        theirs_label: "Stashed changes".into(),
        ..MergeOptions::default()
    };
    let mut res = merge_trees(repo.odb(), Some(&base_tree), &cur_index_tree, &w_tree, &mo)?;
    apply_merge_to_worktree(repo.paths(), repo.odb(), &mut res)?;
    *index = res.index.clone();

    if restore_index && res.status != MergeStatus::Conflicts {
        let i_tree = *read_commit(repo.odb(), &parents[1])?.tree();
        let i_res = merge_trees(repo.odb(), Some(&base_tree), &cur_index_tree, &i_tree, &mo)?;
        if i_res.status != MergeStatus::Conflicts {
            *index = i_res.index;
            index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
        }
    }

    if res.status == MergeStatus::Conflicts {
        for m in &res.messages {
            println!("{}", m);
        }
        return Err(CliError::silent(1));
    }
    Ok(())
}

fn merge_trees_overlay(odb: &Odb, base: &ObjectId, overlay: &ObjectId) -> Result<ObjectId, CliError> {
    let mut leaves = flatten_tree_leaves(odb, base)?;
    let over = flatten_tree_leaves(odb, overlay)?;
    for (k, v) in over {
        if leaves.contains_key(&k) {
            return Err(CliError::fail(format!(
                "worktree and untracked commit have duplicate entries: {}",
                String::from_utf8_lossy(&k)
            )));
        }
        leaves.insert(k, v);
    }
    write_tree_from_leaves(odb, &leaves)
}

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

// ===========================================================================
// 5. `git reset`
// ===========================================================================

fn is_path_inside_dir(path: &Path, dir: &Path) -> bool {
    if let (Ok(cp), Ok(cd)) = (fs::canonicalize(path), fs::canonicalize(dir)) {
        return cp == cd || cp.starts_with(&cd);
    }
    path == dir || path.starts_with(dir)
}

fn cmd_reset(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;

    let mut kind: Option<ResetKind> = None;
    let mut quiet = false;
    let mut intent_to_add = false;
    let mut patch_mode = false;
    let mut no_refresh = false;
    let mut pathspec_from_file: Option<PathBuf> = None;
    let mut pathspec_file_nul = false;
    let mut before_dd: Vec<String> = Vec::new();
    let mut after_dd: Vec<String> = Vec::new();
    let mut seen_dd = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if seen_dd {
            after_dd.push(arg.to_string());
            i += 1;
            continue;
        }
        match arg {
            "--" => seen_dd = true,
            "--soft" => set_reset_kind(&mut kind, ResetKind::Soft)?,
            "--mixed" => set_reset_kind(&mut kind, ResetKind::Mixed)?,
            "--hard" => set_reset_kind(&mut kind, ResetKind::Hard)?,
            "--merge" => set_reset_kind(&mut kind, ResetKind::Merge)?,
            "--keep" => set_reset_kind(&mut kind, ResetKind::Keep)?,
            "-q" | "--quiet" => quiet = true,
            "--no-quiet" => quiet = false,
            "-N" | "--intent-to-add" => intent_to_add = true,
            "-p" | "--patch" => patch_mode = true,
            "--no-refresh" => no_refresh = true,
            "--refresh" => no_refresh = false,
            "--recurse-submodules" | "--no-recurse-submodules" => {}
            "--pathspec-file-nul" => pathspec_file_nul = true,
            "--pathspec-from-file" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--pathspec-from-file' requires a value"))?;
                pathspec_from_file = Some(PathBuf::from(v));
            }
            s if s.starts_with("--pathspec-from-file=") => {
                pathspec_from_file = Some(PathBuf::from(&s["--pathspec-from-file=".len()..]));
            }
            s if s.starts_with("--recurse-submodules=") => {}
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => before_dd.push(arg.to_string()),
        }
        i += 1;
    }

    if pathspec_from_file.is_some() && patch_mode {
        return Err(CliError::fatal(
            "options '--pathspec-from-file' and '--patch' cannot be used together",
        ));
    }
    if pathspec_file_nul && pathspec_from_file.is_none() {
        return Err(CliError::usage(
            "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
        ));
    }

    // Disambiguate `<tree-ish>` vs `<pathspec>...`.
    let mut rev_spec: Option<String> = None;
    let mut path_args: Vec<String> = Vec::new();

    if let Some(ref _ps_file) = pathspec_from_file {
        if !after_dd.is_empty() || before_dd.len() > 1 {
            return Err(CliError::fatal(
                "'--pathspec-from-file' and pathspec arguments cannot be used together",
            ));
        }
        rev_spec = before_dd.into_iter().next();
    } else if seen_dd {
        if before_dd.len() > 1 {
            return Err(CliError::fatal(format!(
                "ambiguous argument '{}': too many revisions before '--'",
                before_dd[1]
            )));
        }
        rev_spec = before_dd.into_iter().next();
        path_args = after_dd;
    } else if !before_dd.is_empty() {
        let first = &before_dd[0];
        let hint = if before_dd.len() == 1 {
            crate::cmd::rev_parse::DisambiguateHint::Committish
        } else {
            crate::cmd::rev_parse::DisambiguateHint::Treeish
        };
        let rev_ok =
            crate::cmd::rev_parse::resolve_rev_with_hint_quiet(&repo, None, first, hint).is_ok();
        let path_exists = repo
            .paths()
            .work_tree()
            .is_some_and(|wt| wt.join(repo.prefix()).join(first).exists())
            || repo
                .index()
                .ok()
                .is_some_and(|idx| {
                    repo.rel_path(first)
                        .ok()
                        .is_some_and(|rel| idx.entries().iter().any(|e| e.path() == rel.as_bytes()))
                });

        if rev_ok && before_dd.len() == 1 && !path_exists {
            rev_spec = Some(first.clone());
        } else if rev_ok && !path_exists {
            rev_spec = Some(first.clone());
            path_args.extend_from_slice(&before_dd[1..]);
        } else if !rev_ok {
            if !path_exists {
                return Err(CliError::fatal(format!(
                    "ambiguous argument '{}': unknown revision or path not in the working tree.\n\
                     Use '--' to separate paths from revisions, like this:\n\
                     'git <command> [<revision>...] -- [<file>...]'",
                    first
                )));
            }
            path_args = before_dd;
        } else if before_dd.len() == 1 {
            // Both rev and path exist without `--` -> matches Git's rev preference if it's a valid
            // branch/tag/HEAD, or error if genuinely ambiguous. Check if it's a worktree file.
            if repo
                .paths()
                .work_tree()
                .is_some_and(|wt| wt.join(repo.prefix()).join(first).exists())
            {
                return Err(CliError::fatal(format!(
                    "ambiguous argument '{}': both revision and filename\n\
                     Use '--' to separate paths from revisions, like this:\n\
                     'git <command> [<revision>...] -- [<file>...]'",
                    first
                )));
            }
            rev_spec = Some(first.clone());
        } else {
            return Err(CliError::fatal(format!(
                "ambiguous argument '{}': both revision and filename",
                first
            )));
        }
    }

    if patch_mode {
        return Err(CliError::fatal("interactive --patch reset is not supported"));
    }

    let is_pathspec_mode = !path_args.is_empty() || pathspec_from_file.is_some();
    if intent_to_add && matches!(kind, Some(ResetKind::Soft | ResetKind::Hard | ResetKind::Merge | ResetKind::Keep)) {
        return Err(CliError::fatal(
            "Cannot use -N with --soft, --hard, --merge, or --keep.",
        ));
    }
    if is_pathspec_mode {
        if let Some(k) = kind {
            let kname = match k {
                ResetKind::Soft => "soft",
                ResetKind::Mixed => "mixed",
                ResetKind::Hard => "hard",
                ResetKind::Merge => "merge",
                ResetKind::Keep => "keep",
            };
            return Err(CliError::fatal(format!(
                "Cannot do {} reset with paths.",
                kname
            )));
        }
    }

    let effective_kind = kind.unwrap_or(ResetKind::Mixed);

    // Enforce worktree / bare / inside-.git constraints matching upstream Git (t7103).
    let explicit_wt = opts.work_tree.is_some()
        || std::env::var_os("GIT_WORK_TREE").is_some()
        || repo.config().get("core.worktree").is_some();
    let inside_git_dir = !explicit_wt && is_path_inside_dir(repo.cwd(), repo.paths().git_dir());
    if repo.paths().is_bare() {
        if effective_kind != ResetKind::Soft {
            return Err(CliError::fatal(
                "this operation must be run in a work tree",
            ));
        }
    } else if inside_git_dir
        && matches!(
            effective_kind,
            ResetKind::Hard | ResetKind::Merge | ResetKind::Keep
        )
    {
        return Err(CliError::fatal(
            "this operation must be run in a work tree",
        ));
    }
    let target_oid = match rev_spec.as_deref() {
        Some(spec) => {
            let hint = if is_pathspec_mode {
                crate::cmd::rev_parse::DisambiguateHint::Treeish
            } else {
                crate::cmd::rev_parse::DisambiguateHint::Committish
            };
            let oid = crate::cmd::rev_parse::resolve_rev_with_hint(&repo, None, spec, hint)?;
            if is_pathspec_mode {
                Some(peel_to_tree(repo.odb(), &oid)?)
            } else {
                Some(peel_to_commit(repo.odb(), &oid)?)
            }
        }
        None => None,
    };

    let pathspec = if is_pathspec_mode {
        Some(build_pathspec(
            opts,
            repo.prefix(),
            &path_args,
            pathspec_from_file.as_deref(),
            pathspec_file_nul,
        )?)
    } else {
        None
    };

    let mut index = if repo.index_path().exists() {
        repo.index()?
    } else {
        Index::new()
    };

    if effective_kind == ResetKind::Soft
        && (is_merge_in_progress(repo.paths()) || index.has_conflicts())
    {
        return Err(CliError::fatal(
            "Cannot do a soft reset in the middle of a merge.",
        ));
    }

    // Snapshot pre-reset stage-0 paths for `-N` (`--intent-to-add`) handling.
    let pre_reset_paths: BTreeSet<Vec<u8>> = if intent_to_add {
        index
            .entries()
            .iter()
            .filter(|e| e.stage() == 0)
            .map(|e| e.path().to_vec())
            .collect()
    } else {
        BTreeSet::new()
    };

    let reset_opts = ResetOptions {
        kind: effective_kind,
        target: target_oid,
        pathspec: pathspec.clone(),
        record_orig_head: !is_pathspec_mode,
    };

    let head_target_ref = match repo.refs().read_head() {
        Ok(Head::Attached { refname, .. } | Head::Unborn { refname }) => Some(refname),
        _ => None,
    };
    let should_log_head = crate::cli_util::should_log_ref(&repo, "HEAD", false);
    let should_log_branch = head_target_ref
        .as_deref()
        .map(|r| crate::cli_util::should_log_ref(&repo, r, false))
        .unwrap_or(false);

    let head_log_path = repo.paths().git_dir().join("logs/HEAD");
    let head_pre_bytes = fs::read(&head_log_path).ok();
    let head_pre_len = repo.refs().reflog("HEAD").map(|v| v.len()).unwrap_or(0);

    let branch_log_info = head_target_ref.as_ref().map(|br| {
        let logs_root = repo.paths().common_dir().join("logs");
        let log_path = logs_root.join(br);
        let pre_bytes = fs::read(&log_path).ok();
        let pre_len = repo.refs().reflog(br).map(|v| v.len()).unwrap_or(0);
        (br.clone(), logs_root, log_path, pre_bytes, pre_len)
    });

    // Refuse `reset --merge` / `reset --keep` before mutating disk if materializing the target
    // tree would overwrite untracked files or directories (`t2500.2`–`.3`).
    if !is_pathspec_mode && matches!(effective_kind, ResetKind::Merge | ResetKind::Keep) {
        let resolved_commit = match target_oid {
            Some(oid) => Some(oid),
            None => repo.refs().resolve("HEAD")?,
        };
        if let Some(cid) = resolved_commit {
            let target_tree = peel_to_tree(repo.odb(), &cid)?;
            crate::cmd::checkout::check_untracked_overwrite_for_tree(
                &repo,
                &index,
                &target_tree,
                crate::cmd::checkout::UntrackedOverwriteOp::Merge,
            )?;
        }
    }

    let label = rev_spec.as_deref().unwrap_or("HEAD");
    reset_with_reflog_label(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        &mut index,
        &reset_opts,
        Some(label),
    )?;

    // Full non-soft resets clear any recorded `REUC` resolve-undo entries (`t2030.3`) and prime
    // `CACHE_TREE` from the target commit tree (read-only from ODB) so `rev-list --indexed-objects`
    // and `--not --indexed-objects` see the valid root & subtree OIDs (`t6000.12`).
    if !is_pathspec_mode && effective_kind != ResetKind::Soft {
        let mut dirty_index = crate::cmd::index::clear_reuc_extension(&mut index);
        let resolved_commit = match target_oid {
            Some(oid) => Some(oid),
            None => repo.refs().resolve("HEAD")?,
        };
        if let Some(cid) = resolved_commit {
            if let Ok(target_tree) = peel_to_tree(repo.odb(), &cid) {
                if let Some((root_ct, _)) =
                    build_cache_tree_from_odb_tree(repo.odb(), b"", target_tree)
                {
                    index.set_cache_tree(Some(CacheTree::from_root(root_ct)));
                    dirty_index = true;
                }
            }
        }
        if dirty_index {
            index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
        }
    }

    let reflog_sig = crate::cli_util::resolve_reflog_signature(&repo);
    if !should_log_head {
        match head_pre_bytes {
            Some(bytes) => {
                let _ = fs::write(&head_log_path, bytes);
            }
            None => {
                let _ = fs::remove_file(&head_log_path);
            }
        }
    } else if let Ok(mut entries) = repo.refs().reflog("HEAD") {
        if entries.len() > head_pre_len {
            for entry in entries.iter_mut().skip(head_pre_len) {
                *entry = rgit_refs_config::ReflogEntry::new(
                    *entry.old(),
                    *entry.new_id(),
                    reflog_sig.clone(),
                    entry.message().to_string(),
                );
            }
            let head_logs_root = repo.paths().git_dir().join("logs");
            let _ = crate::cmd::reflog::write_reflog_file_atomic(
                repo.config(),
                &head_logs_root,
                &head_log_path,
                &entries,
            );
        }
    }
    if let Some((br, logs_root, log_path, pre_bytes, pre_len)) = branch_log_info {
        if !should_log_branch {
            match pre_bytes {
                Some(bytes) => {
                    let _ = fs::write(&log_path, bytes);
                }
                None => {
                    let _ = fs::remove_file(&log_path);
                    crate::cmd::refs_packed::prune_empty_parents_until(&log_path, &logs_root);
                }
            }
        } else if let Ok(mut entries) = repo.refs().reflog(&br) {
            if entries.len() > pre_len {
                for entry in entries.iter_mut().skip(pre_len) {
                    *entry = rgit_refs_config::ReflogEntry::new(
                        *entry.old(),
                        *entry.new_id(),
                        reflog_sig.clone(),
                        entry.message().to_string(),
                    );
                }
                let _ = crate::cmd::reflog::write_reflog_file_atomic(
                    repo.config(),
                    &logs_root,
                    &log_path,
                    &entries,
                );
            }
        }
    }

    // Handle `-N` (`--intent-to-add`): re-add paths removed from index that still exist on disk
    // as intent-to-add empty-blob placeholders.
    if intent_to_add {
        if let Some(wt) = repo.paths().work_tree() {
            let empty_blob = hash_object(ObjectKind::Blob, &[]);
            let mut added_any = false;
            for p in &pre_reset_paths {
                if index.get(p, 0).is_some() {
                    continue;
                }
                if let Some(ref ps) = pathspec {
                    if !ps.matches(p, false) {
                        continue;
                    }
                }
                let fs_p = wt.join(String::from_utf8_lossy(p).as_ref());
                if fs_p.is_file() {
                    let mut flags = EntryFlags::new();
                    flags.set_intent_to_add(true);
                    let entry = IndexEntry::new(
                        StatData::default(),
                        0o100644,
                        empty_blob,
                        0,
                        p.clone(),
                        flags,
                    );
                    index.insert(entry);
                    added_any = true;
                }
            }
            if added_any {
                index.write_and_update_mtime(repo.index_path(), &IndexWriteOptions::default())?;
            }
        }
    }

    // Output summaries matching upstream Git 2.39.5.
    if !quiet && !is_pathspec_mode {
        match effective_kind {
            ResetKind::Hard => {
                if let Some(head_oid) = repo.refs().resolve("HEAD")? {
                    let short = abbrev_oid(repo.odb(), repo.config(), &head_oid, None);
                    let subj = read_commit(repo.odb(), &head_oid)
                        .map(|c| c.subject().to_string())
                        .unwrap_or_default();
                    println!("HEAD is now at {} {}", short, subj);
                }
            }
            ResetKind::Mixed => {
                if repo.paths().work_tree().is_some() {
                    let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
                    let st = status(
                        repo.paths(),
                        repo.odb(),
                        repo.refs(),
                        &mut index,
                        &ignore,
                        &StatusOptions {
                            untracked: Some(0),
                            may_write_index: !no_refresh && !repo.no_optional_locks(),
                            ..StatusOptions::default()
                        },
                    )?;
                    let unstaged: Vec<(char, String)> = st
                        .entries
                        .iter()
                        .filter(|e| {
                            !matches!(
                                e.worktree_state,
                                StatusState::Unmodified | StatusState::Untracked | StatusState::Ignored
                            )
                        })
                        .map(|e| {
                            let disp = repo.display_path(&String::from_utf8_lossy(&e.path));
                            (e.worktree_state.code(), disp)
                        })
                        .collect();
                    if !unstaged.is_empty() {
                        println!("Unstaged changes after reset:");
                        for (code, p) in unstaged {
                            println!("{}\t{}", code, p);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Ok(0)
}

fn build_cache_tree_from_odb_tree(
    odb: &Odb,
    name: &[u8],
    tree_oid: ObjectId,
) -> Option<(CacheTreeEntry, i32)> {
    let obj = odb.read(&tree_oid).ok()??;
    if obj.kind() != ObjectKind::Tree {
        return None;
    }
    let tree = Tree::parse(obj.data()).ok()?;
    let mut entry_count: i32 = 0;
    let mut subtrees = Vec::new();
    for ent in tree.entries() {
        if ent.mode() == FileMode::Tree {
            let (sub, sub_count) = build_cache_tree_from_odb_tree(odb, ent.name(), *ent.id())?;
            entry_count += sub_count;
            subtrees.push(sub);
        } else {
            entry_count += 1;
        }
    }
    Some((
        CacheTreeEntry::valid(name.to_vec(), entry_count, tree_oid, subtrees),
        entry_count,
    ))
}

fn set_reset_kind(slot: &mut Option<ResetKind>, new_kind: ResetKind) -> Result<(), CliError> {
    if let Some(prev) = *slot {
        if prev != new_kind {
            return Err(CliError::usage(
                "cannot specify more than one reset mode (--soft/--mixed/--hard/--merge/--keep)",
            ));
        }
    }
    *slot = Some(new_kind);
    Ok(())
}

// ===========================================================================
// Shared ref sorting & formatting helpers for `branch` and `tag`
// ===========================================================================

#[derive(Clone, Debug)]
struct FormattedRefItem {
    full_ref: String,
    short_name: String,
    display_name: String,
    oid: ObjectId,
    peeled_oid: Option<ObjectId>,
    symref_target: Option<String>,
    is_head: bool,
    is_detached_head: bool,
    worktree_path: Option<String>,
    upstream_full: Option<String>,
    upstream_short: Option<String>,
    upstream_remote: Option<String>,
    upstream_merge: Option<String>,
    upstream_track: Option<(usize, usize)>,
    upstream_gone: bool,
    obj_kind: ObjectKind,
    subject: String,
    body: String,
    contents: String,
    author_name: String,
    author_email: String,
    author_time: i64,
    committer_name: String,
    committer_email: String,
    committer_time: i64,
    tagger_name: String,
    tagger_email: String,
    tagger_time: i64,
    creator_time: i64,
}

fn populate_ref_item(
    repo: &Repo,
    full_ref: String,
    short_name: String,
    display_name: String,
    oid: ObjectId,
    is_head: bool,
    is_detached_head: bool,
    symref_target: Option<String>,
    worktree_path: Option<String>,
    upstream_info: Option<(String, String, String, String)>,
) -> Result<FormattedRefItem, CliError> {
    let odb = repo.odb();
    let mut peeled_oid = None;
    let mut obj_kind = ObjectKind::Commit;
    let mut subject = String::new();
    let mut body = String::new();
    let mut contents = String::new();
    let mut author_name = String::new();
    let mut author_email = String::new();
    let mut author_time = 0i64;
    let mut committer_name = String::new();
    let mut committer_email = String::new();
    let mut committer_time = 0i64;
    let mut tagger_name = String::new();
    let mut tagger_email = String::new();
    let mut tagger_time = 0i64;
    let mut creator_time = 0i64;

    if let Some(obj) = odb.read(&oid)? {
        obj_kind = obj.kind();
        match obj.kind() {
            ObjectKind::Commit => {
                if let Ok(c) = Commit::parse(obj.data()) {
                    subject = c.subject().to_string();
                    contents = c.message().to_string();
                    body = extract_body(c.message());
                    author_name = c.author().name().to_string();
                    author_email = format!("<{}>", c.author().email());
                    author_time = c.author().when().seconds();
                    committer_name = c.committer().name().to_string();
                    committer_email = format!("<{}>", c.committer().email());
                    committer_time = c.committer().when().seconds();
                    creator_time = committer_time;
                }
            }
            ObjectKind::Tag => {
                if let Ok(t) = Tag::parse(obj.data()) {
                    contents = t.message().to_string();
                    subject = t.message().lines().next().unwrap_or("").to_string();
                    body = extract_body(t.message());
                    if let Some(tagger) = t.tagger() {
                        tagger_name = tagger.name().to_string();
                        tagger_email = format!("<{}>", tagger.email());
                        tagger_time = tagger.when().seconds();
                        creator_time = tagger_time;
                    }
                    if let Ok(p) = peel_to_non_tag(odb, &oid) {
                        peeled_oid = Some(p);
                        if creator_time == 0 {
                            if let Ok(Some(po)) = odb.read(&p) {
                                if po.kind() == ObjectKind::Commit {
                                    if let Ok(c) = Commit::parse(po.data()) {
                                        creator_time = c.committer().when().seconds();
                                        committer_time = c.committer().when().seconds();
                                        author_time = c.author().when().seconds();
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let (upstream_full, upstream_short, upstream_remote, upstream_merge, upstream_track, upstream_gone) =
        if let Some((uf, us, ur, um)) = upstream_info {
            match repo.refs().resolve(&uf)? {
                Some(up_oid) => {
                    let track = compute_ahead_behind(odb, &oid, &up_oid).ok();
                    (Some(uf), Some(us), Some(ur), Some(um), track, false)
                }
                None => (Some(uf), Some(us), Some(ur), Some(um), None, true),
            }
        } else {
            (None, None, None, None, None, false)
        };

    Ok(FormattedRefItem {
        full_ref,
        short_name,
        display_name,
        oid,
        peeled_oid,
        symref_target,
        is_head,
        is_detached_head,
        worktree_path,
        upstream_full,
        upstream_short,
        upstream_remote,
        upstream_merge,
        upstream_track,
        upstream_gone,
        obj_kind,
        subject,
        body,
        contents,
        author_name,
        author_email,
        author_time,
        committer_name,
        committer_email,
        committer_time,
        tagger_name,
        tagger_email,
        tagger_time,
        creator_time,
    })
}

fn extract_body(msg: &str) -> String {
    let mut lines = msg.lines();
    let _ = lines.next();
    let rest: Vec<&str> = lines.collect();
    let start = rest.iter().position(|l| !l.trim().is_empty()).unwrap_or(rest.len());
    if start >= rest.len() {
        String::new()
    } else {
        let mut s = rest[start..].join("\n");
        s.push('\n');
        s
    }
}

fn sort_ref_items(items: &mut [FormattedRefItem], sort_keys: &[String]) {
    if sort_keys.is_empty() {
        return;
    }
    // Upstream applies multiple `--sort` keys with the LAST key as primary (stable sort in order).
    for raw_key in sort_keys {
        let (desc, key) = match raw_key.strip_prefix('-') {
            Some(k) => (true, k),
            None => (false, raw_key.as_str()),
        };
        items.sort_by(|a, b| {
            let ord = match key {
                "refname" | "refname:short" => a.full_ref.cmp(&b.full_ref),
                "version:refname" | "v:refname" => {
                    compare_version_refname(&a.short_name, &b.short_name)
                }
                "objectname" => a.oid.cmp(&b.oid),
                "objecttype" => a.obj_kind.as_str().cmp(b.obj_kind.as_str()),
                "authordate" => a.author_time.cmp(&b.author_time),
                "committerdate" => a.committer_time.cmp(&b.committer_time),
                "taggerdate" => a.tagger_time.cmp(&b.tagger_time),
                "creatordate" => a.creator_time.cmp(&b.creator_time),
                "authorname" => a.author_name.cmp(&b.author_name),
                "committername" => a.committer_name.cmp(&b.committer_name),
                "taggername" => a.tagger_name.cmp(&b.tagger_name),
                "subject" => a.subject.cmp(&b.subject),
                "HEAD" => a.is_head.cmp(&b.is_head),
                "upstream" | "upstream:short" => a.upstream_short.cmp(&b.upstream_short),
                _ => a.full_ref.cmp(&b.full_ref),
            };
            if desc {
                ord.reverse()
            } else {
                ord
            }
        });
    }
}

fn format_ref_with_template(
    repo: &Repo,
    item: &FormattedRefItem,
    template: &str,
    abbrev_len: Option<usize>,
) -> String {
    let mut out = String::new();
    let bytes = template.as_bytes();
    let mut i = 0;

    // Simple recursive stack for `%(if)...%(then)...%(else)...%(end)` conditionals.
    let mut cond_stack: Vec<(bool, bool)> = Vec::new(); // (condition_met, in_else)
    let is_emitting = |stack: &[(bool, bool)]| -> bool {
        stack.iter().all(|&(met, in_else)| if in_else { !met } else { met })
    };

    while i < bytes.len() {
        if bytes[i] == b'%' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'%' {
                if is_emitting(&cond_stack) {
                    out.push('%');
                }
                i += 2;
                continue;
            }
            if bytes[i + 1] == b'(' {
                if let Some(close) = template[i + 2..].find(')') {
                    let atom = &template[i + 2..i + 2 + close];
                    i = i + 2 + close + 1;

                    if atom == "end" {
                        cond_stack.pop();
                        continue;
                    }
                    if atom == "else" {
                        if let Some(top) = cond_stack.last_mut() {
                            top.1 = true;
                        }
                        continue;
                    }
                    if atom == "then" {
                        continue;
                    }
                    if atom == "if" || atom.starts_with("if:") {
                        // Look ahead for the condition expression up to %(then).
                        if let Some(then_rel) = template[i..].find("%(then)") {
                            let cond_expr = &template[i..i + then_rel];
                            let evaluated = format_ref_with_template(repo, item, cond_expr, abbrev_len);
                            let met = if let Some(eq) = atom.strip_prefix("if:equals=") {
                                evaluated == eq
                            } else if let Some(neq) = atom.strip_prefix("if:notequals=") {
                                evaluated != neq
                            } else {
                                !evaluated.trim().is_empty()
                            };
                            cond_stack.push((met, false));
                            i = i + then_rel + "%(then)".len();
                            continue;
                        }
                    }

                    if is_emitting(&cond_stack) {
                        out.push_str(&eval_ref_atom(repo, item, atom, abbrev_len));
                    }
                    continue;
                }
            } else if i + 2 < bytes.len() && bytes[i + 1] == b'0' {
                // Hex escape like `%00`, `%09`, `%0a`
                if let Ok(val) = u8::from_str_radix(&template[i + 1..i + 3], 16) {
                    if is_emitting(&cond_stack) {
                        out.push(val as char);
                    }
                    i += 3;
                    continue;
                }
            }
        }
        let ch = template[i..].chars().next().unwrap();
        if is_emitting(&cond_stack) {
            out.push(ch);
        }
        i += ch.len_utf8();
    }
    out
}

fn eval_ref_atom(
    repo: &Repo,
    item: &FormattedRefItem,
    atom: &str,
    abbrev_len: Option<usize>,
) -> String {
    if atom.starts_with("color:") || atom.starts_with("align:") {
        return String::new();
    }
    match atom {
        "refname" => item.full_ref.clone(),
        "refname:short" => item.short_name.clone(),
        s if s.starts_with("refname:lstrip=") || s.starts_with("refname:strip=") => {
            let n = s.split('=').nth(1).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            strip_ref_components(&item.full_ref, n, true)
        }
        s if s.starts_with("refname:rstrip=") => {
            let n = s.split('=').nth(1).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            strip_ref_components(&item.full_ref, n, false)
        }
        "objectname" => item.oid.to_hex(),
        "objectname:short" => abbrev_oid(repo.odb(), repo.config(), &item.oid, abbrev_len),
        s if s.starts_with("objectname:short=") => {
            let n = s["objectname:short=".len()..].parse::<usize>().ok();
            abbrev_oid(repo.odb(), repo.config(), &item.oid, n)
        }
        "*objectname" => item.peeled_oid.map(|id| id.to_hex()).unwrap_or_default(),
        "*objectname:short" => item
            .peeled_oid
            .map(|id| abbrev_oid(repo.odb(), repo.config(), &id, abbrev_len))
            .unwrap_or_default(),
        "objecttype" => item.obj_kind.as_str().to_string(),
        "HEAD" => {
            if item.is_head {
                "*".to_string()
            } else {
                " ".to_string()
            }
        }
        "worktreepath" => item.worktree_path.clone().unwrap_or_default(),
        "symref" => item.symref_target.clone().unwrap_or_default(),
        "symref:short" => item
            .symref_target
            .as_deref()
            .map(|s| {
                s.strip_prefix("refs/heads/")
                    .or_else(|| s.strip_prefix("refs/remotes/"))
                    .or_else(|| s.strip_prefix("refs/tags/"))
                    .unwrap_or(s)
                    .to_string()
            })
            .unwrap_or_default(),
        "upstream" => item.upstream_full.clone().unwrap_or_default(),
        "upstream:short" => item.upstream_short.clone().unwrap_or_default(),
        "upstream:remotename" => item.upstream_remote.clone().unwrap_or_default(),
        "upstream:remoteref" => item.upstream_merge.clone().unwrap_or_default(),
        "upstream:track" => format_upstream_track(item, true),
        "upstream:track,nobracket" => format_upstream_track(item, false),
        "upstream:trackshort" => match item.upstream_track {
            Some((0, 0)) => "=".to_string(),
            Some((a, 0)) if a > 0 => ">".to_string(),
            Some((0, b)) if b > 0 => "<".to_string(),
            Some((a, b)) if a > 0 && b > 0 => "<>".to_string(),
            _ => String::new(),
        },
        "subject" | "contents:subject" => item.subject.clone(),
        "body" | "contents:body" => item.body.clone(),
        "contents" => item.contents.clone(),
        s if s.starts_with("contents:lines=") => {
            let n = s["contents:lines=".len()..].parse::<usize>().unwrap_or(1);
            item.contents.lines().take(n).collect::<Vec<_>>().join("\n")
        }
        "authorname" => item.author_name.clone(),
        "authoremail" => item.author_email.clone(),
        "authordate" | "authordate:unix" => item.author_time.to_string(),
        "committername" => item.committer_name.clone(),
        "committeremail" => item.committer_email.clone(),
        "committerdate" | "committerdate:unix" => item.committer_time.to_string(),
        "taggername" => item.tagger_name.clone(),
        "taggeremail" => item.tagger_email.clone(),
        "taggerdate" | "taggerdate:unix" => item.tagger_time.to_string(),
        "creatordate" | "creatordate:unix" => item.creator_time.to_string(),
        _ => String::new(),
    }
}

fn strip_ref_components(full: &str, n: usize, left: bool) -> String {
    let parts: Vec<&str> = full.split('/').collect();
    if left {
        if n >= parts.len() {
            String::new()
        } else {
            parts[n..].join("/")
        }
    } else if n >= parts.len() {
        String::new()
    } else {
        parts[..parts.len() - n].join("/")
    }
}

fn format_upstream_track(item: &FormattedRefItem, bracketed: bool) -> String {
    let inner = if item.upstream_gone {
        "gone".to_string()
    } else {
        match item.upstream_track {
            Some((0, 0)) | None => return String::new(),
            Some((a, 0)) => format!("ahead {}", a),
            Some((0, b)) => format!("behind {}", b),
            Some((a, b)) => format!("ahead {}, behind {}", a, b),
        }
    };
    if bracketed {
        format!("[{}]", inner)
    } else {
        inner
    }
}

// ===========================================================================
// 6. `git branch`
// ===========================================================================

fn cmd_branch(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;

    let mut list_mode = false;
    let mut show_current = false;
    let mut scope = BranchListScope::Local;
    let mut verbose: u8 = 0;
    let mut delete = false;
    let mut force = false;
    let mut rename = false;
    let mut copy = false;
    let mut edit_description = false;
    let mut track: Option<bool> = None;
    let mut set_upstream_to: Option<String> = None;
    let mut unset_upstream = false;
    let mut contains: Vec<String> = Vec::new();
    let mut no_contains: Vec<String> = Vec::new();
    let mut merged: Vec<String> = Vec::new();
    let mut no_merged: Vec<String> = Vec::new();
    let mut points_at: Option<String> = None;
    let mut sort_keys: Vec<String> = Vec::new();
    let mut format: Option<String> = None;
    let mut create_reflog = false;
    let mut ignore_case = false;
    let mut abbrev: Option<usize> = None;
    let mut quiet = false;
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
            "-a" | "--all" => scope = BranchListScope::All,
            "-r" | "--remotes" => scope = BranchListScope::Remotes,
            "-l" | "--list" => list_mode = true,
            "--show-current" => show_current = true,
            "-v" | "--verbose" => verbose = verbose.saturating_add(1),
            "-vv" => verbose = verbose.saturating_add(2),
            "-d" | "--delete" => delete = true,
            "-D" => {
                delete = true;
                force = true;
            }
            "-m" | "--move" => rename = true,
            "-M" => {
                rename = true;
                force = true;
            }
            "-c" | "--copy" => copy = true,
            "-C" => {
                copy = true;
                force = true;
            }
            "--edit-description" => edit_description = true,
            "-f" | "--force" => force = true,
            "-t" | "--track" => track = Some(true),
            "--no-track" => track = Some(false),
            "--unset-upstream" => unset_upstream = true,
            "--create-reflog" => create_reflog = true,
            "--no-create-reflog" => create_reflog = false,
            "-i" | "--ignore-case" => ignore_case = true,
            "--no-ignore-case" => ignore_case = false,
            "-q" | "--quiet" => quiet = true,
            "--no-abbrev" => abbrev = Some(40),
            "--abbrev" => abbrev = Some(7),
            "--color" | "--no-color" | "--column" | "--no-column" => {}
            "-u" | "--set-upstream-to" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--set-upstream-to' requires a value"))?;
                set_upstream_to = Some(v.clone());
            }
            "--contains" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    contains.push(v.clone());
                    i += 1;
                } else {
                    contains.push("HEAD".to_string());
                }
                list_mode = true;
            }
            "--no-contains" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    no_contains.push(v.clone());
                    i += 1;
                } else {
                    no_contains.push("HEAD".to_string());
                }
                list_mode = true;
            }
            "--merged" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    merged.push(v.clone());
                    i += 1;
                } else {
                    merged.push("HEAD".to_string());
                }
                list_mode = true;
            }
            "--no-merged" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    no_merged.push(v.clone());
                    i += 1;
                } else {
                    no_merged.push("HEAD".to_string());
                }
                list_mode = true;
            }
            "--points-at" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    points_at = Some(v.clone());
                    i += 1;
                } else {
                    points_at = Some("HEAD".to_string());
                }
                list_mode = true;
            }
            "--sort" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--sort' requires a value"))?;
                sort_keys.push(v.clone());
            }
            "--format" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--format' requires a value"))?;
                format = Some(v.clone());
            }
            s if s.starts_with("--set-upstream-to=") => {
                set_upstream_to = Some(s["--set-upstream-to=".len()..].to_string());
            }
            s if s.starts_with("-u") && s.len() > 2 => {
                set_upstream_to = Some(s[2..].to_string());
            }
            s if s.starts_with("--track=") => {
                track = Some(true);
            }
            s if s.starts_with("--contains=") => {
                contains.push(s["--contains=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--no-contains=") => {
                no_contains.push(s["--no-contains=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--merged=") => {
                merged.push(s["--merged=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--no-merged=") => {
                no_merged.push(s["--no-merged=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--points-at=") => {
                points_at = Some(s["--points-at=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--sort=") => {
                sort_keys.push(s["--sort=".len()..].to_string());
            }
            s if s.starts_with("--format=") => {
                format = Some(s["--format=".len()..].to_string());
            }
            s if s.starts_with("--abbrev=") => {
                let n = s["--abbrev=".len()..]
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --abbrev value '{}'", s)))?;
                abbrev = Some(n);
            }
            s if s.starts_with("--color=") || s.starts_with("--column=") => {}
            s if s.starts_with('-') && !s.starts_with("--") && s.len() > 2 => {
                // Combined short flags like `-av`, `-dr`, `-Df`, `-rv`, `-vv`.
                for ch in s[1..].chars() {
                    match ch {
                        'a' => scope = BranchListScope::All,
                        'r' => scope = BranchListScope::Remotes,
                        'l' => list_mode = true,
                        'v' => verbose = verbose.saturating_add(1),
                        'd' => delete = true,
                        'D' => {
                            delete = true;
                            force = true;
                        }
                        'm' => rename = true,
                        'M' => {
                            rename = true;
                            force = true;
                        }
                        'c' => copy = true,
                        'C' => {
                            copy = true;
                            force = true;
                        }
                        'f' => force = true,
                        't' => track = Some(true),
                        'i' => ignore_case = true,
                        'q' => quiet = true,
                        _ => {
                            return Err(CliError::usage(format!("unknown switch `{}`", ch)));
                        }
                    }
                }
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => positional.push(arg.to_string()),
        }
        i += 1;
    }

    let has_modify_op = delete
        || rename
        || copy
        || edit_description
        || set_upstream_to.is_some()
        || unset_upstream
        || show_current;
    if list_mode && has_modify_op {
        return Err(CliError::usage(
            "branch listing options cannot be combined with modification options",
        ));
    }

    // 1. `--show-current`
    if show_current {
        match repo.refs().read_head()? {
            Head::Attached { refname, .. } | Head::Unborn { refname } => {
                if let Some(short) = refname.strip_prefix("refs/heads/") {
                    println!("{}", short);
                }
            }
            Head::Detached { .. } => {}
        }
        return Ok(0);
    }

    // 2. Delete (`-d` / `-D`)
    if delete {
        if positional.is_empty() {
            return Err(CliError::fatal("branch name required"));
        }
        let mut had_err = false;
        for raw_name in &positional {
            let expanded = match crate::cmd::rev_parse::try_expand_at_shorthand(&repo, raw_name) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("error: {}", e);
                    had_err = true;
                    continue;
                }
            };
            if scope == BranchListScope::Remotes {
                let (full_str, display_name) = match expanded {
                    Some((full_ref, tail)) if tail.is_empty() => {
                        let disp = full_ref
                            .strip_prefix("refs/remotes/")
                            .unwrap_or(&full_ref)
                            .to_string();
                        (full_ref, disp)
                    }
                    _ => {
                        let full = if raw_name.starts_with("refs/remotes/") {
                            raw_name.clone()
                        } else {
                            format!("refs/remotes/{}", raw_name)
                        };
                        (full, raw_name.clone())
                    }
                };
                match repo.refs().resolve(&full_str)? {
                    Some(oid) => {
                        let short = abbrev_oid(repo.odb(), repo.config(), &oid, abbrev);
                        let rn = RefName::new(&full_str)?;
                        repo.refs().delete(&rn, Some(&oid))?;
                        if !quiet {
                            println!(
                                "Deleted remote-tracking branch {} (was {}).",
                                display_name, short
                            );
                        }
                    }
                    None => {
                        eprintln!("error: remote-tracking branch '{}' not found.", display_name);
                        had_err = true;
                    }
                }
            } else {
                let target_name = match expanded {
                    Some((full_ref, tail)) if tail.is_empty() => full_ref
                        .strip_prefix("refs/heads/")
                        .unwrap_or(&full_ref)
                        .to_string(),
                    _ => raw_name.clone(),
                };
                if let Err(msg) = delete_local_branch_cli(&repo, &target_name, force, quiet, abbrev)
                {
                    eprintln!("error: {}", msg);
                    had_err = true;
                }
            }
        }
        return Ok(if had_err { 1 } else { 0 });
    }

    // 2b. Edit description (`--edit-description`)
    if edit_description {
        if positional.len() > 1 {
            return Err(CliError::fatal(
                "cannot edit description of more than one branch",
            ));
        }
        let target = if let Some(arg) = positional.first() {
            arg.strip_prefix("refs/heads/").unwrap_or(arg).to_string()
        } else {
            match repo.refs().read_head()? {
                Head::Attached { refname, .. } | Head::Unborn { refname } => refname
                    .strip_prefix("refs/heads/")
                    .map(str::to_string)
                    .ok_or_else(|| CliError::fail("cannot edit description of detached HEAD"))?,
                Head::Detached { .. } => {
                    return Err(CliError::fail("cannot edit description of detached HEAD"));
                }
            }
        };
        let full = format!("refs/heads/{}", target);
        if repo.refs().resolve(&full)?.is_none() {
            if is_unborn_head_branch(&repo, &target) {
                return Err(CliError::fail(format!(
                    "No commit on branch '{}' yet.",
                    target
                )));
            }
            return Err(CliError::fail(format!("No branch named '{}'.", target)));
        }
        return Ok(0);
    }

    // 3. Rename (`-m` / `-M`)
    if rename {
        let (old_name, new_name) = match positional.len() {
            1 => {
                let cur = current_local_branch_name(&repo)?;
                (cur, positional[0].clone())
            }
            2 => (positional[0].clone(), positional[1].clone()),
            _ => return Err(CliError::fatal("too many arguments for a rename operation")),
        };
        let old_short = old_name.strip_prefix("refs/heads/").unwrap_or(&old_name);
        if !RefName::is_valid_branch_name(old_short) {
            rename_misnamed_branch_cli(&repo, &old_name, &new_name, force)?;
        } else {
            let old_full = format!("refs/heads/{}", old_short);
            if repo.refs().resolve(&old_full)?.is_none()
                && !is_unborn_head_branch(&repo, old_short)
            {
                return Err(CliError::fatal(format!(
                    "No branch named '{}'.",
                    old_short
                )));
            }
            rename_branch(repo.paths(), repo.refs(), &old_name, &new_name, force)?;
        }
        return Ok(0);
    }

    // 4. Copy (`-c` / `-C`)
    if copy {
        let (old_name, new_name) = match positional.len() {
            1 => {
                let cur = current_local_branch_name(&repo)?;
                (cur, positional[0].clone())
            }
            2 => (positional[0].clone(), positional[1].clone()),
            _ => return Err(CliError::fatal("too many arguments for a copy operation")),
        };
        let old_short = old_name.strip_prefix("refs/heads/").unwrap_or(&old_name);
        let old_full = format!("refs/heads/{}", old_short);
        if repo.refs().resolve(&old_full)?.is_none() {
            if is_unborn_head_branch(&repo, old_short) {
                return Err(CliError::fatal(format!(
                    "No commit on branch '{}' yet.",
                    old_short
                )));
            }
            return Err(CliError::fatal(format!(
                "No branch named '{}'.",
                old_short
            )));
        }
        copy_branch(repo.paths(), repo.refs(), &old_name, &new_name, force)?;
        return Ok(0);
    }

    // 5. Upstream management (`-u` / `--unset-upstream`)
    if let Some(ref upstream) = set_upstream_to {
        let target_branch = match positional.len() {
            0 => current_local_branch_name(&repo)?,
            1 => positional[0].clone(),
            _ => return Err(CliError::fatal("too many arguments to set new upstream")),
        };
        let target_short = target_branch
            .strip_prefix("refs/heads/")
            .unwrap_or(&target_branch);
        let target_full = format!("refs/heads/{}", target_short);
        if repo.refs().resolve(&target_full)?.is_none() {
            if is_unborn_head_branch(&repo, target_short) {
                return Err(CliError::fatal(format!(
                    "No commit on branch '{}' yet.",
                    target_short
                )));
            }
            return Err(CliError::fatal(format!(
                "branch '{}' does not exist",
                target_short
            )));
        }
        let eff_upstream = match crate::cmd::rev_parse::try_expand_at_shorthand(&repo, upstream)? {
            Some((full_ref, tail)) if tail.is_empty() => full_ref,
            _ => upstream.clone(),
        };
        set_branch_upstream(repo.paths(), repo.refs(), &target_branch, Some(&eff_upstream))?;
        if !quiet {
            let disp = eff_upstream
                .strip_prefix("refs/remotes/")
                .or_else(|| eff_upstream.strip_prefix("refs/heads/"))
                .unwrap_or(&eff_upstream);
            println!("branch '{}' set up to track '{}'.", target_branch, disp);
        }
        return Ok(0);
    }
    if unset_upstream {
        let target_branch = match positional.len() {
            0 => current_local_branch_name(&repo)?,
            1 => positional[0].clone(),
            _ => return Err(CliError::fatal("too many arguments to unset upstream")),
        };
        let target_short = target_branch
            .strip_prefix("refs/heads/")
            .unwrap_or(&target_branch);
        let target_full = format!("refs/heads/{}", target_short);
        if repo.refs().resolve(&target_full)?.is_none() {
            if is_unborn_head_branch(&repo, target_short) {
                return Err(CliError::fatal(format!(
                    "No commit on branch '{}' yet.",
                    target_short
                )));
            }
            return Err(CliError::fatal(format!(
                "branch '{}' does not exist",
                target_short
            )));
        }
        set_branch_upstream(repo.paths(), repo.refs(), &target_branch, None)?;
        return Ok(0);
    }

    // 6. Decide List vs Create:
    // List if explicit `--list`, or no positional args, or `-a`/`-r`/`-v`/`--format`/`--sort`/`--merged`/`--contains`/`--points-at`.
    let is_list = list_mode
        || positional.is_empty()
        || format.is_some()
        || !sort_keys.is_empty()
        || verbose > 0
        || scope != BranchListScope::Local;

    if !is_list {
        // Create branch: `git branch [<options>] <branchname> [<start-point>]`
        if positional.len() > 2 {
            return Err(CliError::usage(
                "usage: git branch [<options>] <branchname> [<start-point>]",
            ));
        }
        let branch_name = &positional[0];
        let start_spec = positional.get(1).map(String::as_str);
        let expanded_start_ref = match start_spec {
            Some(spec) => match crate::cmd::rev_parse::try_expand_at_shorthand(&repo, spec)? {
                Some((full_ref, tail)) if tail.is_empty() => Some(full_ref),
                _ => None,
            },
            None => None,
        };
        let target_oid = match start_spec {
            Some(spec) => {
                let oid = crate::cmd::rev_parse::resolve_rev_extended(&repo, None, spec)?;
                Some(peel_to_commit(repo.odb(), &oid)?)
            }
            None => None,
        };

        let effective_track_spec = expanded_start_ref.as_deref().or(start_spec);
        let auto_track = track.unwrap_or_else(|| {
            if let Some(spec) = effective_track_spec {
                // Default `branch.autoSetupMerge = true`: track remote-tracking branches.
                let cfg_val = repo
                    .config()
                    .get("branch.autosetupmerge")
                    .unwrap_or_else(|| "true".to_string());
                match cfg_val.to_ascii_lowercase().as_str() {
                    "false" | "never" | "0" => false,
                    "always" => true,
                    _ => {
                        let remote_ref = if spec.starts_with("refs/remotes/") {
                            spec.to_string()
                        } else {
                            format!("refs/remotes/{}", spec)
                        };
                        repo.refs().read(&remote_ref).ok().flatten().is_some()
                    }
                }
            } else {
                false
            }
        });

        let upstream = if auto_track {
            effective_track_spec.map(str::to_string)
        } else {
            None
        };

        let full_ref_str = format!("refs/heads/{}", branch_name);
        if let Some(conflict) =
            crate::cmd::refs_packed::find_df_conflict_ref(&repo, &full_ref_str)?
        {
            return Err(CliError::fatal(format!(
                "cannot lock ref '{}': '{}' exists; cannot create '{}'",
                full_ref_str, conflict, full_ref_str
            )));
        }

        let existed_before = repo.refs().read(&full_ref_str)?.is_some();
        let had_reflog_before = repo.refs().reflog_exists(&full_ref_str);
        let prev_reflog_len = if had_reflog_before {
            repo.refs().reflog(&full_ref_str).map(|v| v.len()).unwrap_or(0)
        } else {
            0
        };
        let logs_root = repo.paths().common_dir().join("logs");
        let log_path = logs_root.join(&full_ref_str);
        if log_path.is_dir() {
            remove_empty_dir_tree(&log_path);
        }

        let should_log = crate::cli_util::should_log_ref(&repo, &full_ref_str, create_reflog);
        let bopts = BranchOptions {
            force,
            track: auto_track,
            upstream: upstream.clone(),
            switch: false,
            copy_reflog: create_reflog,
        };
        create_branch(repo.paths(), repo.refs(), branch_name, target_oid, &bopts)?;

        if !should_log {
            if !had_reflog_before {
                let _ = fs::remove_file(&log_path);
                crate::cmd::refs_packed::prune_empty_parents_until(&log_path, &logs_root);
            }
        } else {
            let expected_msg = if existed_before {
                format!("branch: Reset to {}", start_spec.unwrap_or("HEAD"))
            } else {
                format!("branch: Created from {}", start_spec.unwrap_or("HEAD"))
            };
            let mut entries = repo.refs().reflog(&full_ref_str).unwrap_or_default();
            let resolved_who = IdentResolver::new(repo.config()).resolve_committer(None).ok();
            if entries.len() > prev_reflog_len {
                if let Some(last) = entries.last_mut() {
                    let who = resolved_who.unwrap_or_else(|| last.who().clone());
                    if last.message() != expected_msg || last.who() != &who {
                        let updated = rgit_refs_config::ReflogEntry::new(
                            *last.old(),
                            *last.new_id(),
                            who,
                            expected_msg,
                        );
                        *last = updated;
                        crate::cmd::reflog::write_reflog_file_atomic(
                            repo.config(),
                            &logs_root,
                            &log_path,
                            &entries,
                        )?;
                    }
                }
            } else if let Some(oid) = repo.refs().resolve(&full_ref_str)? {
                let who = match resolved_who {
                    Some(w) => w,
                    None => IdentResolver::new(repo.config()).resolve_committer(None)?,
                };
                let _ = repo.refs().append_reflog(
                    &full_ref_str,
                    &ObjectId::null(),
                    &oid,
                    &who,
                    &expected_msg,
                );
            }
        }
        if let Some(ref up) = upstream {
            if !quiet {
                println!("branch '{}' set up to track '{}'.", branch_name, up);
            }
        }
        return Ok(0);
    }

    // 7. List branches!
    let resolve_filter_commits = |specs: &[String]| -> Result<Vec<ObjectId>, CliError> {
        let mut out = Vec::with_capacity(specs.len());
        for s in specs {
            let oid = resolve_rev(&repo, s)?;
            out.push(peel_to_commit(repo.odb(), &oid)?);
        }
        Ok(out)
    };

    let merged_oids = resolve_filter_commits(&merged)?;
    let no_merged_oids = resolve_filter_commits(&no_merged)?;
    let contains_oids = resolve_filter_commits(&contains)?;
    let no_contains_oids = resolve_filter_commits(&no_contains)?;
    let points_at_oid = match points_at.as_deref() {
        None => None,
        Some(s) => Some(resolve_rev(&repo, s)?),
    };

    let passes_commit_filters = |id: &ObjectId| -> Result<bool, CliError> {
        if !merged_oids.is_empty() {
            let mut ok = false;
            for m in &merged_oids {
                if is_ancestor(repo.odb(), id, m)? {
                    ok = true;
                    break;
                }
            }
            if !ok {
                return Ok(false);
            }
        }
        for nm in &no_merged_oids {
            if is_ancestor(repo.odb(), id, nm)? {
                return Ok(false);
            }
        }
        if !contains_oids.is_empty() {
            let mut ok = false;
            for c in &contains_oids {
                if is_ancestor(repo.odb(), c, id)? {
                    ok = true;
                    break;
                }
            }
            if !ok {
                return Ok(false);
            }
        }
        for nc in &no_contains_oids {
            if is_ancestor(repo.odb(), nc, id)? {
                return Ok(false);
            }
        }
        if let Some(ref pa) = points_at_oid {
            if id != pa {
                return Ok(false);
            }
        }
        Ok(true)
    };

    // Map branches checked out in linked worktrees (`+` prefix).
    let mut wt_by_ref: HashMap<String, String> = HashMap::new();
    if let Ok(wt_list) = WorktreeOps::new(repo.paths()).list() {
        for wt in wt_list.worktrees {
            if let Some(br) = wt.branch {
                wt_by_ref.insert(br, wt.path.display().to_string());
            }
        }
    }

    let filter_opts = BranchListOptions {
        scope,
        patterns: Vec::new(),
        merged: None,
        no_merged: None,
        contains: None,
        no_contains: None,
        points_at: None,
    };
    let all_branches: Vec<BranchInfo> = list_branches_filtered(repo.refs(), Some(repo.odb()), &filter_opts)?;
    let mut branches = Vec::with_capacity(all_branches.len());
    for br in all_branches {
        if passes_commit_filters(&br.id)? {
            branches.push(br);
        }
    }

    let mut items: Vec<FormattedRefItem> = Vec::new();

    // Include detached HEAD entry when listing local or all branches and no pattern excludes it.
    if scope != BranchListScope::Remotes {
        if let Head::Detached { id } = repo.refs().read_head()? {
            let include_detached = positional.is_empty() && passes_commit_filters(&id)?;
            if include_detached {
                let short_id = abbrev_oid(repo.odb(), repo.config(), &id, abbrev);
                let label = format!("(HEAD detached at {})", short_id);
                let item = populate_ref_item(
                    &repo,
                    "HEAD".to_string(),
                    label.clone(),
                    label,
                    id,
                    true,
                    true,
                    None,
                    repo.paths().work_tree().map(|p| p.display().to_string()),
                    None,
                )?;
                items.push(item);
            }
        }
    }

    for br in branches {
        if !positional.is_empty()
            && !positional
                .iter()
                .any(|pat| glob_match_pattern(pat, &br.name, ignore_case))
        {
            continue;
        }
        let is_remote = br.refname.starts_with("refs/remotes/");
        let display_name = if scope == BranchListScope::All && is_remote {
            format!("remotes/{}", br.name)
        } else {
            br.name.clone()
        };
        let symref_target = match repo.refs().read(&br.refname)? {
            Some(RefValue::Symbolic(t)) => Some(t.as_str().to_string()),
            _ => None,
        };
        let upstream_info = if !is_remote {
            branch_upstream_tuple(repo.config(), &br.name)
        } else {
            None
        };
        let wt_path = wt_by_ref.get(&br.refname).cloned();
        let item = populate_ref_item(
            &repo,
            br.refname,
            br.name,
            display_name,
            br.id,
            br.is_head,
            false,
            symref_target,
            wt_path,
            upstream_info,
        )?;
        items.push(item);
    }

    if sort_keys.is_empty() {
        if let Some(cfg_sort) = repo.config().get("branch.sort") {
            if !cfg_sort.trim().is_empty() {
                sort_keys.push(cfg_sort);
            }
        }
    }
    if !sort_keys.is_empty() {
        // Keep detached HEAD first unless explicit sort reorders it, matching Git.
        let detached_first = items.first().is_some_and(|it| it.is_detached_head);
        if detached_first && items.len() > 1 {
            sort_ref_items(&mut items[1..], &sort_keys);
        } else {
            sort_ref_items(&mut items, &sort_keys);
        }
    }

    let current_wt = repo.paths().work_tree().map(|p| p.display().to_string());
    let max_name_len = items.iter().map(|it| it.display_name.len()).max().unwrap_or(0);

    for item in &items {
        if let Some(ref fmt) = format {
            println!("{}", format_ref_with_template(&repo, item, fmt, abbrev));
            continue;
        }
        let prefix = if item.is_head {
            "* "
        } else if item.worktree_path.is_some() && item.worktree_path != current_wt {
            "+ "
        } else {
            "  "
        };

        if let Some(ref sym) = item.symref_target {
            let sym_short = sym.strip_prefix("refs/remotes/").unwrap_or(sym);
            println!("{}{} -> {}", prefix, item.display_name, sym_short);
            continue;
        }

        if verbose == 0 {
            println!("{}{}", prefix, item.display_name);
        } else {
            let short_oid = abbrev_oid(repo.odb(), repo.config(), &item.oid, abbrev);
            let pad = max_name_len.saturating_sub(item.display_name.len());
            let track_str = if verbose >= 2 {
                if let Some(ref us) = item.upstream_short {
                    let t = format_upstream_track(item, false);
                    if t.is_empty() {
                        format!("[{}] ", us)
                    } else {
                        format!("[{}: {}] ", us, t)
                    }
                } else {
                    String::new()
                }
            } else {
                let t = format_upstream_track(item, true);
                if t.is_empty() {
                    String::new()
                } else {
                    format!("{} ", t)
                }
            };
            println!(
                "{}{}{} {} {}{}",
                prefix,
                item.display_name,
                " ".repeat(pad),
                short_oid,
                track_str,
                item.subject
            );
        }
    }

    Ok(0)
}

fn is_unborn_head_branch(repo: &Repo, short_branch: &str) -> bool {
    let full = format!("refs/heads/{}", short_branch);
    matches!(
        repo.refs().read_head(),
        Ok(Head::Unborn { ref refname }) if refname == &full
    )
}

fn current_local_branch_name(repo: &Repo) -> Result<String, CliError> {
    match repo.refs().read_head()? {
        Head::Attached { refname, .. } | Head::Unborn { refname } => refname
            .strip_prefix("refs/heads/")
            .map(str::to_string)
            .ok_or_else(|| CliError::fatal("HEAD is not pointing to a local branch")),
        Head::Detached { .. } => Err(CliError::fatal("HEAD is detached")),
    }
}

/// Checks whether `full_ref` is currently checked out in the current non-bare worktree or any
/// linked worktree, returning a human-readable refusal message when blocked.
fn check_branch_not_checked_out(
    repo: &Repo,
    short: &str,
    full_ref: &str,
    verb: &str,
) -> Result<(), String> {
    let is_bare_without_wt = repo.paths().is_bare() && repo.paths().work_tree().is_none();
    if !is_bare_without_wt {
        if let Ok(Head::Attached { refname, .. } | Head::Unborn { refname }) =
            repo.refs().read_head()
        {
            if refname == full_ref {
                return Err(format!(
                    "Cannot {} branch '{}' checked out at current worktree",
                    verb, short
                ));
            }
        }
    }
    if let Ok(wt_list) = WorktreeOps::new(repo.paths()).list() {
        for wt in wt_list.worktrees {
            if wt.branch.as_deref() == Some(full_ref) {
                return Err(format!(
                    "Cannot {} branch '{}' checked out at '{}'",
                    verb,
                    short,
                    wt.path.display()
                ));
            }
        }
    }
    Ok(())
}

/// Enforces Git's `branch -d` merged-ancestry check for misnamed branches (`HEAD`, `-dash`, etc.)
/// that bypass `rgit_merge_rebase::delete_branch`.
fn check_special_branch_merged(repo: &Repo, short: &str, branch_oid: &ObjectId) -> Result<(), String> {
    let upstream_oid = resolve_branch_upstream_fullref(repo.config(), short)
        .and_then(|refname| repo.refs().resolve(&refname).ok().flatten());
    let check_tip = if let Some(up) = upstream_oid {
        Some(up)
    } else {
        repo.refs().resolve("HEAD").ok().flatten()
    };
    let Some(tip_oid) = check_tip else {
        return Err(format!(
            "The branch '{}' is not fully merged.\nIf you are sure you want to delete it, run 'git branch -D {}'.",
            short, short
        ));
    };
    let merged = is_ancestor(repo.odb(), branch_oid, &tip_oid).map_err(|e| e.to_string())?;
    if !merged {
        return Err(format!(
            "The branch '{}' is not fully merged.\nIf you are sure you want to delete it, run 'git branch -D {}'.",
            short, short
        ));
    }
    Ok(())
}

/// Recursively removes empty subdirectories under `dir` and then removes `dir` itself if empty.
fn remove_empty_dir_tree(dir: &Path) {
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                remove_empty_dir_tree(&p);
            }
        }
    }
    let _ = fs::remove_dir(dir);
}

/// Deletes a local branch for `git branch -d/-D`, reusing `refs_tx` and `refs_packed` for
/// symrefs (including broken/dangling symrefs), `refs/heads/HEAD`, `refs/heads/-dash`, and
/// broken refnames while delegating standard valid branches to `rgit_merge_rebase::delete_branch`.
fn delete_local_branch_cli(
    repo: &Repo,
    name: &str,
    force: bool,
    quiet: bool,
    abbrev: Option<usize>,
) -> Result<(), String> {
    use crate::cmd::refs_tx::{
        inspect_ref_no_deref, refname_is_safe, BatchOp, PreparedTx, RefInspection, ReflogCreateMode,
    };

    let short = name.strip_prefix("refs/heads/").unwrap_or(name);
    let full_str = format!("refs/heads/{}", short);
    if !refname_is_safe(&full_str) {
        return Err(format!("branch '{}' not found.", name));
    }

    let insp = inspect_ref_no_deref(repo, &full_str).map_err(|e| e.message)?;

    // 1. Symbolic refs under `refs/heads/` (including broken-named and dangling symrefs):
    //    delete without dereferencing and report `(was <symref-target>)`.
    if let RefInspection::Symbolic(sym_target) = insp {
        check_branch_not_checked_out(repo, short, &full_str, "delete")?;
        let op = BatchOp::Delete {
            refname: full_str.clone(),
            old_oid: None,
            no_deref: true,
        };
        PreparedTx::prepare(repo, &[op])
            .and_then(|tx| tx.commit(ReflogCreateMode::Default, None))
            .map_err(|e| e.message)?;
        let local_cfg = repo.paths().common_dir().join("config");
        let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", short));
        if !quiet {
            println!("Deleted branch {} (was {}).", name, sym_target);
        }
        return Ok(());
    }

    // 2. Non-standard branch names rejected by `RefName::is_valid_branch_name`
    //    (`HEAD`, `-dash`, and broken refnames like `broken...ref`).
    if !RefName::is_valid_branch_name(short) {
        match insp {
            RefInspection::Missing => {
                return Err(format!("branch '{}' not found.", name));
            }
            RefInspection::Direct(oid) | RefInspection::Packed(oid) => {
                check_branch_not_checked_out(repo, short, &full_str, "delete")?;
                let is_valid_ref = crate::cmd::refs::validate_ref_format_cli(&full_str, false, false);
                if is_valid_ref {
                    if !force {
                        check_special_branch_merged(repo, short, &oid)?;
                    }
                    let op = BatchOp::Delete {
                        refname: full_str.clone(),
                        old_oid: Some(oid),
                        no_deref: true,
                    };
                    PreparedTx::prepare(repo, &[op])
                        .and_then(|tx| tx.commit(ReflogCreateMode::Default, None))
                        .map_err(|e| e.message)?;
                    let local_cfg = repo.paths().common_dir().join("config");
                    let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", short));
                    if !quiet {
                        let ab = abbrev_oid(repo.odb(), repo.config(), &oid, abbrev);
                        println!("Deleted branch {} (was {}).", name, ab);
                    }
                } else {
                    let op = BatchOp::Delete {
                        refname: full_str.clone(),
                        old_oid: None,
                        no_deref: true,
                    };
                    PreparedTx::prepare(repo, &[op])
                        .and_then(|tx| tx.commit(ReflogCreateMode::Default, None))
                        .map_err(|e| e.message)?;
                    let local_cfg = repo.paths().common_dir().join("config");
                    let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", short));
                    if !quiet {
                        println!("Deleted branch {} (was broken).", name);
                    }
                }
                return Ok(());
            }
            RefInspection::Broken => {
                check_branch_not_checked_out(repo, short, &full_str, "delete")?;
                let loose_path = repo.paths().common_dir().join(&full_str);
                let _ = fs::remove_file(&loose_path);
                let stop = repo.paths().common_dir().join("refs/heads");
                crate::cmd::refs_packed::prune_empty_parents_until(&loose_path, &stop);
                let _ = repo.refs().delete_reflog(&full_str);
                let local_cfg = repo.paths().common_dir().join("config");
                let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", short));
                if !quiet {
                    println!("Deleted branch {} (was broken).", name);
                }
                return Ok(());
            }
            RefInspection::Symbolic(_) => unreachable!(),
        }
    }

    // 3. Standard valid local branch -> delegate to `rgit_merge_rebase::delete_branch`.
    let old_oid = repo.refs().resolve(&full_str).ok().flatten();
    delete_branch(repo.paths(), repo.refs(), name, force).map_err(|e| e.to_string())?;
    if !quiet {
        let short_oid = old_oid
            .map(|id| abbrev_oid(repo.odb(), repo.config(), &id, abbrev))
            .unwrap_or_default();
        println!("Deleted branch {} (was {}).", name, short_oid);
    }
    Ok(())
}

/// Renames a misnamed branch (e.g. `HEAD` or `-dash`, where `refs/heads/<old>` is a valid
/// refname format but rejected by `RefName::is_valid_branch_name`) to a valid new branch name,
/// reusing `refs_tx::PreparedTx` and `refs_packed`.
fn rename_misnamed_branch_cli(
    repo: &Repo,
    old_name: &str,
    new_name: &str,
    force: bool,
) -> Result<(), CliError> {
    use crate::cmd::refs_tx::{
        inspect_ref_no_deref, refname_is_safe, BatchOp, PreparedTx, RefInspection, ReflogCreateMode,
    };

    let old_short = old_name.strip_prefix("refs/heads/").unwrap_or(old_name);
    let old_full = format!("refs/heads/{}", old_short);
    if !refname_is_safe(&old_full)
        || !crate::cmd::refs::validate_ref_format_cli(&old_full, false, false)
    {
        return Err(CliError::fatal(format!(
            "'{}' is not a valid branch name",
            old_name
        )));
    }

    let new_short = new_name.strip_prefix("refs/heads/").unwrap_or(new_name);
    if !RefName::is_valid_branch_name(new_short) {
        return Err(CliError::fatal(format!(
            "'{}' is not a valid branch name",
            new_name
        )));
    }
    let new_full = format!("refs/heads/{}", new_short);

    let dest_exists = !matches!(
        inspect_ref_no_deref(repo, &new_full)?,
        RefInspection::Missing
    );
    if dest_exists {
        if !force {
            return Err(CliError::fatal(format!(
                "a branch named '{}' already exists",
                new_short
            )));
        }
        check_branch_not_checked_out(repo, new_short, &new_full, "force update")
            .map_err(CliError::fatal)?;
    }

    let old_oid = match inspect_ref_no_deref(repo, &old_full)? {
        RefInspection::Direct(oid) | RefInspection::Packed(oid) => Some(oid),
        RefInspection::Symbolic(_) => repo.refs().resolve(&old_full)?,
        RefInspection::Missing | RefInspection::Broken => None,
    };

    let local_cfg = repo.paths().common_dir().join("config");
    let Some(oid) = old_oid else {
        if matches!(
            repo.refs().read_head(),
            Ok(Head::Unborn { ref refname }) if refname == &old_full
        ) {
            if dest_exists {
                let del = BatchOp::Delete {
                    refname: new_full.clone(),
                    old_oid: None,
                    no_deref: true,
                };
                PreparedTx::prepare(repo, &[del])?.commit(ReflogCreateMode::NoCreate, None)?;
            }
            let head_ref = RefName::new("HEAD")?;
            repo.refs().set_symbolic(&head_ref, &new_full, None)?;
            if dest_exists {
                let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", new_short));
            }
            let _ = Config::rename_section_in_file(
                &local_cfg,
                &format!("branch.{}", old_short),
                &format!("branch.{}", new_short),
            );
            eprintln!("warning: Renamed a misnamed branch '{}' away", old_short);
            return Ok(());
        }
        return Err(CliError::fatal(format!("refname '{}' not found", old_full)));
    };

    let old_log_path = repo.paths().common_dir().join("logs").join(&old_full);
    let old_reflog_bytes = fs::read(&old_log_path).ok();

    if dest_exists {
        let _ = repo.refs().delete_reflog(&new_full);
    }

    let df_conflict = crate::cmd::refs_packed::refs_have_df_conflict(&old_full, &new_full);
    if df_conflict {
        if dest_exists {
            let del_dest = BatchOp::Delete {
                refname: new_full.clone(),
                old_oid: None,
                no_deref: true,
            };
            PreparedTx::prepare(repo, &[del_dest])?.commit(ReflogCreateMode::NoCreate, None)?;
        }
        let del_old = BatchOp::Delete {
            refname: old_full.clone(),
            old_oid: Some(oid),
            no_deref: true,
        };
        PreparedTx::prepare(repo, &[del_old])?.commit(ReflogCreateMode::NoCreate, None)?;
        let add_new = BatchOp::Update {
            refname: new_full.clone(),
            new_oid: oid,
            old_oid: Some(ObjectId::null()),
            no_deref: true,
        };
        PreparedTx::prepare(repo, &[add_new])?.commit(ReflogCreateMode::NoCreate, None)?;
    } else {
        let ops = vec![
            BatchOp::Update {
                refname: new_full.clone(),
                new_oid: oid,
                old_oid: if dest_exists {
                    None
                } else {
                    Some(ObjectId::null())
                },
                no_deref: true,
            },
            BatchOp::Delete {
                refname: old_full.clone(),
                old_oid: Some(oid),
                no_deref: true,
            },
        ];
        PreparedTx::prepare(repo, &ops)?.commit(ReflogCreateMode::NoCreate, None)?;
    }

    if let Some(bytes) = old_reflog_bytes {
        let new_log_path = repo.paths().common_dir().join("logs").join(&new_full);
        crate::cmd::setup::write_file_atomic_locked(&new_log_path, &bytes)?;
    }

    let rename_msg = format!("Branch: renamed {} to {}", old_full, new_full);
    if let Ok(who) = IdentResolver::new(repo.config()).resolve_committer(None) {
        let _ = repo
            .refs()
            .append_reflog(&new_full, &oid, &oid, &who, &rename_msg);

        // Update HEAD in current and linked worktrees if pointing at `old_full`.
        let mut head_dirs: Vec<PathBuf> = vec![repo.paths().git_dir().to_path_buf()];
        let worktrees_dir = repo.paths().common_dir().join("worktrees");
        if let Ok(rd) = fs::read_dir(&worktrees_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() && !head_dirs.contains(&p) {
                    head_dirs.push(p);
                }
            }
        }
        if repo.paths().common_dir() != repo.paths().git_dir() {
            head_dirs.push(repo.paths().common_dir().to_path_buf());
        }
        for gd in head_dirs {
            let head_path = gd.join("HEAD");
            if let Ok(text) = fs::read_to_string(&head_path) {
                let target = text.trim().strip_prefix("ref:").map(str::trim);
                if target == Some(old_full.as_str()) {
                    let _ = crate::cmd::setup::write_file_atomic_locked(
                        &head_path,
                        format!("ref: {}\n", new_full).as_bytes(),
                    );
                    let wt_paths = rgit_refs_config::RepoPaths::from_parts(
                        gd.clone(),
                        repo.paths().common_dir().to_path_buf(),
                        None,
                        false,
                    );
                    if let Ok(wt_refs) = rgit_refs_config::RefStore::open(&wt_paths) {
                        let _ = wt_refs.append_reflog("HEAD", &oid, &oid, &who, &rename_msg);
                    }
                }
            }
        }
    }

    if dest_exists {
        let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", new_short));
    }
    let _ = Config::rename_section_in_file(
        &local_cfg,
        &format!("branch.{}", old_short),
        &format!("branch.{}", new_short),
    );

    eprintln!("warning: Renamed a misnamed branch '{}' away", old_short);
    Ok(())
}

fn branch_upstream_tuple(
    config: &Config,
    branch_short: &str,
) -> Option<(String, String, String, String)> {
    let remote = config.get(&format!("branch.{}.remote", branch_short))?;
    let merge = config.get(&format!("branch.{}.merge", branch_short))?;
    let (full, short) = if remote == "." {
        let s = merge.strip_prefix("refs/heads/").unwrap_or(&merge).to_string();
        (merge.clone(), s)
    } else if let Some(s) = merge.strip_prefix("refs/heads/") {
        (format!("refs/remotes/{}/{}", remote, s), format!("{}/{}", remote, s))
    } else {
        (merge.clone(), merge.clone())
    };
    Some((full, short, remote, merge))
}

// ===========================================================================
// 7. `git tag`
// ===========================================================================

fn cmd_tag(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;

    let mut annotated = false;
    let mut force = false;
    let mut delete = false;
    let mut list_mode = false;
    let mut messages: Vec<String> = Vec::new();
    let mut num_lines: Option<usize> = None;
    let mut contains: Option<String> = None;
    let mut no_contains: Option<String> = None;
    let mut merged: Option<String> = None;
    let mut no_merged: Option<String> = None;
    let mut points_at: Option<String> = None;
    let mut sort_keys: Vec<String> = Vec::new();
    let mut format: Option<String> = None;
    let mut cleanup: Option<String> = None;
    let mut create_reflog = false;
    let mut ignore_case = false;
    let mut omit_empty = false;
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
            "-a" | "--annotate" => annotated = true,
            "-f" | "--force" => force = true,
            "-d" | "--delete" => delete = true,
            "-l" | "--list" => list_mode = true,
            "-s" | "--sign" | "-v" | "--verify" => {
                return Err(CliError::fatal(
                    "GPG tag signing and verification are not supported",
                ));
            }
            "-u" | "--local-user" => {
                return Err(CliError::fatal(
                    "GPG tag signing is not supported",
                ));
            }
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
            "-n" => {
                let next_num = args
                    .get(i + 1)
                    .and_then(|s| s.parse::<usize>().ok());
                if let Some(n) = next_num {
                    num_lines = Some(n);
                    i += 1;
                } else {
                    num_lines = Some(1);
                }
                list_mode = true;
            }
            "--contains" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    contains = Some(v.clone());
                    i += 1;
                } else {
                    contains = Some("HEAD".to_string());
                }
                list_mode = true;
            }
            "--no-contains" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    no_contains = Some(v.clone());
                    i += 1;
                } else {
                    no_contains = Some("HEAD".to_string());
                }
                list_mode = true;
            }
            "--merged" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    merged = Some(v.clone());
                    i += 1;
                } else {
                    merged = Some("HEAD".to_string());
                }
                list_mode = true;
            }
            "--no-merged" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    no_merged = Some(v.clone());
                    i += 1;
                } else {
                    no_merged = Some("HEAD".to_string());
                }
                list_mode = true;
            }
            "--points-at" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    points_at = Some(v.clone());
                    i += 1;
                } else {
                    points_at = Some("HEAD".to_string());
                }
                list_mode = true;
            }
            "--sort" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--sort' requires a value"))?;
                sort_keys.push(v.clone());
                list_mode = true;
            }
            "--format" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--format' requires a value"))?;
                format = Some(v.clone());
                list_mode = true;
            }
            "--cleanup" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--cleanup' requires a value"))?;
                cleanup = Some(v.clone());
            }
            "--create-reflog" => create_reflog = true,
            "-i" | "--ignore-case" => ignore_case = true,
            "--no-ignore-case" => ignore_case = false,
            "--omit-empty" => omit_empty = true,
            "--color" | "--no-color" | "--column" | "--no-column" | "-e" | "--edit" => {}
            s if s.starts_with("--local-user=") || s.starts_with("-u") => {
                return Err(CliError::fatal("GPG tag signing is not supported"));
            }
            s if s.starts_with("--message=") => messages.push(s["--message=".len()..].to_string()),
            s if s.starts_with("-m") && s.len() > 2 => messages.push(s[2..].to_string()),
            s if s.starts_with("--file=") => {
                messages.push(read_file_or_stdin(&s["--file=".len()..])?);
            }
            s if s.starts_with("-F") && s.len() > 2 => {
                messages.push(read_file_or_stdin(&s[2..])?);
            }
            s if s.starts_with("-n") && s.len() > 2 => {
                let n = s[2..]
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid -n value '{}'", s)))?;
                num_lines = Some(n);
                list_mode = true;
            }
            s if s.starts_with("--contains=") => {
                contains = Some(s["--contains=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--no-contains=") => {
                no_contains = Some(s["--no-contains=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--merged=") => {
                merged = Some(s["--merged=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--no-merged=") => {
                no_merged = Some(s["--no-merged=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--points-at=") => {
                points_at = Some(s["--points-at=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--sort=") => {
                sort_keys.push(s["--sort=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--format=") => {
                format = Some(s["--format=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--cleanup=") => {
                cleanup = Some(s["--cleanup=".len()..].to_string());
            }
            s if s.starts_with("--color=") || s.starts_with("--column=") => {}
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => positional.push(arg.to_string()),
        }
        i += 1;
    }

    // 1. Delete (`-d`)
    if delete {
        if positional.is_empty() {
            return Err(CliError::fatal("tag name required"));
        }
        let mut had_err = false;
        for name in &positional {
            let full = format!("refs/tags/{}", name.strip_prefix("refs/tags/").unwrap_or(name));
            let old_oid = repo.refs().resolve(&full).ok().flatten();
            match delete_tag(repo.paths(), repo.refs(), name) {
                Ok(()) => {
                    let short = old_oid
                        .map(|id| abbrev_oid(repo.odb(), repo.config(), &id, None))
                        .unwrap_or_default();
                    println!("Deleted tag '{}' (was {})", name, short);
                }
                Err(e) => {
                    eprintln!("error: {}", e);
                    had_err = true;
                }
            }
        }
        return Ok(if had_err { 1 } else { 0 });
    }

    // 2. List (`-l` or no positional args)
    if list_mode || positional.is_empty() {
        let resolve_commit = |spec: Option<&str>| -> Result<Option<ObjectId>, CliError> {
            match spec {
                None => Ok(None),
                Some(s) => {
                    let oid = resolve_rev(&repo, s)?;
                    Ok(Some(peel_to_commit(repo.odb(), &oid)?))
                }
            }
        };
        let contains_oid = resolve_commit(contains.as_deref())?;
        let no_contains_oid = resolve_commit(no_contains.as_deref())?;
        let merged_oid = resolve_commit(merged.as_deref())?;
        let no_merged_oid = resolve_commit(no_merged.as_deref())?;
        let points_at_oid = match points_at.as_deref() {
            None => None,
            Some(s) => Some(resolve_rev(&repo, s)?),
        };

        let tags: Vec<TagInfo> = list_tags_with_odb(repo.refs(), repo.odb(), None)?;
        let mut items: Vec<FormattedRefItem> = Vec::new();

        for tag in tags {
            if !positional.is_empty()
                && !positional
                    .iter()
                    .any(|pat| glob_match_pattern(pat, &tag.name, ignore_case))
            {
                continue;
            }
            let target_oid = tag.peeled.unwrap_or(tag.id);
            if let Some(ref pa) = points_at_oid {
                let matches = &tag.id == pa || &target_oid == pa;
                if !matches {
                    continue;
                }
            }
            let commit_target = peel(repo.odb(), &target_oid, ObjectKind::Commit)?;
            if let Some(ref c) = contains_oid {
                if !commit_target.is_some_and(|ct| is_ancestor(repo.odb(), c, &ct).unwrap_or(false)) {
                    continue;
                }
            }
            if let Some(ref nc) = no_contains_oid {
                if commit_target.is_some_and(|ct| is_ancestor(repo.odb(), nc, &ct).unwrap_or(false)) {
                    continue;
                }
            }
            if let Some(ref m) = merged_oid {
                if !commit_target.is_some_and(|ct| is_ancestor(repo.odb(), &ct, m).unwrap_or(false)) {
                    continue;
                }
            }
            if let Some(ref nm) = no_merged_oid {
                if commit_target.is_some_and(|ct| is_ancestor(repo.odb(), &ct, nm).unwrap_or(false)) {
                    continue;
                }
            }

            let item = populate_ref_item(
                &repo,
                tag.refname,
                tag.name.clone(),
                tag.name,
                tag.id,
                false,
                false,
                None,
                None,
                None,
            )?;
            items.push(item);
        }

        if sort_keys.is_empty() {
            if let Some(cfg_sort) = repo.config().get("tag.sort") {
                if !cfg_sort.trim().is_empty() {
                    sort_keys.push(cfg_sort);
                }
            }
        }
        sort_ref_items(&mut items, &sort_keys);

        for item in &items {
            if let Some(ref fmt) = format {
                let line = format_ref_with_template(&repo, item, fmt, None);
                if omit_empty && line.is_empty() {
                    continue;
                }
                println!("{}", line);
            } else if let Some(n) = num_lines {
                if n == 0 {
                    println!("{}", item.short_name);
                } else {
                    let msg_lines: Vec<&str> = item.contents.lines().take(n).collect();
                    let first = msg_lines.first().copied().unwrap_or("");
                    if item.short_name.len() < 15 {
                        println!("{:<15} {}", item.short_name, first);
                    } else {
                        println!("{} {}", item.short_name, first);
                    }
                    for extra in msg_lines.iter().skip(1) {
                        println!("    {}", extra);
                    }
                }
            } else {
                println!("{}", item.short_name);
            }
        }
        return Ok(0);
    }

    // 3. Create tag (`git tag [-a | -f] [-m <msg> | -F <file>] <tagname> [<object>]`)
    if positional.len() > 2 {
        return Err(CliError::usage(
            "usage: git tag [-a | -f] [-m <msg> | -F <file>] <tagname> [<object>]",
        ));
    }
    let tag_name = &positional[0];
    let target_oid = match positional.get(1) {
        Some(spec) => Some(resolve_rev(&repo, spec)?),
        None => None,
    };

    let full_ref = format!("refs/tags/{}", tag_name.strip_prefix("refs/tags/").unwrap_or(tag_name));
    let prev_oid = repo.refs().resolve(&full_ref)?;

    let is_annotated = annotated || !messages.is_empty();
    let final_msg = if is_annotated {
        let raw = messages.join("\n\n");
        let mode = resolve_cleanup_mode(repo.config(), cleanup.as_deref(), CleanupMode::Strip)?;
        Some(cleanup_message(&raw, mode, comment_char_from_config(repo.config())))
    } else {
        None
    };

    let tagger = if is_annotated {
        Some(IdentResolver::new(repo.config()).resolve_tagger(None)?)
    } else {
        None
    };

    let new_oid = create_tag(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        tag_name,
        target_oid,
        &TagOptions {
            annotated: is_annotated,
            force,
            message: final_msg,
            tagger,
            sign: false,
        },
    )?;

    if create_reflog {
        let who = IdentResolver::new(repo.config()).resolve_committer(None)?;
        let old = prev_oid.unwrap_or_else(ObjectId::null);
        let _ = repo.refs().append_reflog(&full_ref, &old, &new_oid, &who, &format!("tag: tagging {}", tag_name));
    }

    if let Some(old) = prev_oid {
        if force {
            let short = abbrev_oid(repo.odb(), repo.config(), &old, None);
            println!("Updated tag '{}' (was {})", tag_name, short);
        }
    }

    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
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



