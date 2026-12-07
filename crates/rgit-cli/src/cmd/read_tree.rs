//! `git read-tree` plumbing subcommand.
//!
//! Handles 1-way, 2-way, 3-way, multi-base (`>= 4` trees), multi-tree overlay, `--empty`,
//! `--reset`, `--prefix`, `--dry-run`, `--trivial`, `--aggressive`, `--exclude-per-directory`,
//! `--index-output`, `--super-prefix`, HFS/NTFS confusing-path protection (`core.protectHFS` /
//! `core.protectNTFS`), null SHA-1 rejection (`GIT_ALLOW_NULL_SHA1`), and `--reset -u` conflict
//! remnant cleanup.

use crate::cli_util::{peel_to_tree, resolve_rev_with_index, CliError};
use crate::cmd::index::{
    check_worktree_entry, clear_df_conflicts_for_file, config_bool, core_filemode, core_symlinks,
    core_trustctime, flatten_tree, join_wt, load_index_at, repo_read_object, save_index,
    WorktreeCheck, ZERO_OID,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{
    read_tree_into_worktree, EntryFlags, Index, IndexEntry, IndexWriteOptions, ReadTreeOptions,
    StatData,
};
use rgit_object::{FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{IgnoreStack, MatchResult};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::env;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

const READ_TREE_USAGE: &str = "usage: git read-tree [(-m [--trivial] [--aggressive] | --reset | --prefix=<prefix>) [-u | -i]] [--index-output=<file>] [--no-sparse-checkout] (--empty | <tree-ish1> [<tree-ish2> [<tree-ish3>]])";

// ============================================================================
// Confusing path validation (`core.protectHFS`, `core.protectNTFS`, null OID)
// ============================================================================

/// Returns true if `c` is an HFS+ default-ignorable Unicode codepoint stripped by macOS HFS+
/// during path comparison (Apple TN1150 / upstream Git `utf8.c:next_hfs_char`).
fn is_hfs_ignorable(c: char) -> bool {
    matches!(
        c as u32,
        0x200C..=0x200F | 0x202A..=0x202E | 0x206A..=0x206F | 0xFEFF
    )
}

/// Returns true when `name` matches `.git` (ASCII case-insensitively) after ignoring HFS+
/// default-ignorable codepoints (e.g. `.GIT`, `\u{200c}.Git`, `.gI\u{200c}T`, `.GiT\u{200c}`).
fn is_hfs_dotgit(name: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(name) else {
        return false;
    };
    let mut target = [b'.', b'g', b'i', b't'].iter();
    for ch in s.chars() {
        if is_hfs_ignorable(ch) {
            continue;
        }
        match target.next() {
            Some(&expected) if ch.is_ascii() && (ch as u8).to_ascii_lowercase() == expected => {}
            _ => return false,
        }
    }
    target.next().is_none()
}

/// Returns true when `comp` matches `.git` under NTFS path normalization rules:
/// - Strips alternate data streams (`:<stream>`)
/// - Strips trailing `.` and ` ` characters
/// - Rejects ASCII case-insensitive `.git`
/// - Rejects NTFS 8.3 short names `git~<digits>` (case-insensitive, non-zero numeric suffix)
fn is_ntfs_dotgit(comp: &[u8]) -> bool {
    let base = match comp.iter().position(|&b| b == b':') {
        Some(pos) => &comp[..pos],
        None => comp,
    };
    let mut end = base.len();
    while end > 0 && (base[end - 1] == b'.' || base[end - 1] == b' ') {
        end -= 1;
    }
    let trimmed = &base[..end];
    if trimmed.eq_ignore_ascii_case(b".git") {
        return true;
    }
    if trimmed.len() >= 5 && trimmed[..4].eq_ignore_ascii_case(b"git~") {
        let digits = &trimmed[4..];
        if digits.iter().all(|b| b.is_ascii_digit()) && digits.iter().any(|&b| b != b'0') {
            return true;
        }
    }
    false
}

/// Validates a single tree entry component name against Git's `verify_path` rules, honoring
/// `core.protectHFS` and `core.protectNTFS`.
pub(crate) fn validate_tree_entry_name(name: &[u8], protect_hfs: bool, protect_ntfs: bool) -> bool {
    if name.is_empty()
        || name == b"."
        || name == b".."
        || name == b".git"
        || name.contains(&b'/')
        || name.contains(&0)
    {
        return false;
    }
    if protect_hfs && is_hfs_dotgit(name) {
        return false;
    }
    if protect_ntfs {
        for sub in name.split(|&b| b == b'\\') {
            if is_ntfs_dotgit(sub) {
                return false;
            }
            if protect_hfs && is_hfs_dotgit(sub) {
                return false;
            }
        }
    }
    true
}

/// Recursively validates every entry (both blobs and subtrees) in `tree_id` for confusing path
/// components and null SHA-1 OIDs.
fn validate_tree_entries(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &[u8],
    protect_hfs: bool,
    protect_ntfs: bool,
    allow_null_sha1: bool,
) -> Result<(), CliError> {
    let obj = repo_read_object(odb, tree_id)?;
    if obj.kind() != ObjectKind::Tree {
        return Err(CliError::fatal(format!("{} is not a tree", tree_id)));
    }
    let tree = Tree::parse(obj.data())?;
    for entry in tree.entries() {
        let mut full = Vec::with_capacity(prefix.len() + 1 + entry.name().len());
        if !prefix.is_empty() {
            full.extend_from_slice(prefix);
            full.push(b'/');
        }
        full.extend_from_slice(entry.name());

        if !validate_tree_entry_name(entry.name(), protect_hfs, protect_ntfs) {
            eprintln!("error: invalid path '{}'", String::from_utf8_lossy(&full));
            return Err(CliError::silent(128));
        }

        if !allow_null_sha1 && *entry.id() == ZERO_OID {
            return Err(CliError::fatal(format!(
                "corrupt tree: null sha1 for '{}'",
                String::from_utf8_lossy(&full)
            )));
        }

        if entry.mode() == FileMode::Tree {
            validate_tree_entries(
                odb,
                entry.id(),
                &full,
                protect_hfs,
                protect_ntfs,
                allow_null_sha1,
            )?;
        }
    }
    Ok(())
}

// ============================================================================
// `git read-tree` entry point
// ============================================================================

/// Executes `git read-tree`.
pub fn cmd_read_tree(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut merge = false;
    let mut update_worktree = false;
    let mut index_only = false;
    let mut reset = false;
    let mut empty = false;
    let mut trivial = false;
    let mut aggressive = false;
    let mut dry_run = false;
    let mut quiet = false;
    let mut prefix: Option<String> = None;
    let mut index_output: Option<PathBuf> = None;
    let mut exclude_per_dir: Option<String> = None;
    let mut tree_args: Vec<String> = Vec::new();
    let mut end_of_opts = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if !end_of_opts && arg == "--" {
            end_of_opts = true;
            i += 1;
            continue;
        }
        if !end_of_opts && arg.starts_with('-') && arg.len() > 1 {
            match arg.as_str() {
                "-h" | "--help" => return Err(CliError::usage(READ_TREE_USAGE)),
                "-m" => merge = true,
                "-u" => update_worktree = true,
                "-i" => index_only = true,
                "-n" | "--dry-run" => dry_run = true,
                "-q" | "--quiet" => quiet = true,
                "-v" | "--verbose" | "--no-sparse-checkout"
                | "--debug-unpack" | "--recurse-submodules" | "--no-recurse-submodules" => {}
                "--reset" => reset = true,
                "--empty" => empty = true,
                "--trivial" => trivial = true,
                "--aggressive" => aggressive = true,
                "--prefix" => {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| CliError::usage("option '--prefix' requires a value"))?;
                    i += 1;
                    prefix = Some(val.clone());
                }
                "--index-output" => {
                    let val = args.get(i + 1).ok_or_else(|| {
                        CliError::usage("option '--index-output' requires a value")
                    })?;
                    i += 1;
                    index_output = Some(PathBuf::from(val));
                }
                "--exclude-per-directory" => {
                    let val = args.get(i + 1).ok_or_else(|| {
                        CliError::usage("option '--exclude-per-directory' requires a value")
                    })?;
                    i += 1;
                    exclude_per_dir = Some(val.clone());
                }
                s if s.starts_with("--prefix=") => {
                    prefix = Some(s["--prefix=".len()..].to_string());
                }
                s if s.starts_with("--index-output=") => {
                    index_output = Some(PathBuf::from(&s["--index-output=".len()..]));
                }
                s if s.starts_with("--exclude-per-directory=") => {
                    exclude_per_dir = Some(s["--exclude-per-directory=".len()..].to_string());
                }
                s if !s.starts_with("--") && s.len() > 2 => {
                    // Combined short flags like `-mu`, `-um`, `-mi`, `-mun`, `-im`
                    for ch in s[1..].chars() {
                        match ch {
                            'm' => merge = true,
                            'u' => update_worktree = true,
                            'i' => index_only = true,
                            'n' => dry_run = true,
                            'v' => {}
                            'q' => quiet = true,
                            other => {
                                return Err(CliError::usage(format!(
                                    "error: unknown switch `{}`\n{}",
                                    other, READ_TREE_USAGE
                                )));
                            }
                        }
                    }
                }
                other => {
                    return Err(CliError::usage(format!(
                        "error: unknown option `{}`\n{}",
                        other.trim_start_matches('-'),
                        READ_TREE_USAGE
                    )));
                }
            }
            i += 1;
            continue;
        }
        tree_args.push(arg.clone());
        i += 1;
    }

    // Validate option combinations before opening/reading the index.
    if merge && reset {
        return Err(CliError::usage("which one? -m, --reset, or --prefix?"));
    }
    if prefix.is_some() && (merge || reset) {
        return Err(CliError::usage("which one? -m, --reset, or --prefix?"));
    }
    if let Some(ref p) = prefix {
        if p.starts_with('/') {
            return Err(CliError::fatal(format!(
                "invalid prefix '{}' (must not start with '/')",
                p
            )));
        }
        if !p.is_empty() && !p.ends_with('/') {
            return Err(CliError::fatal(format!(
                "invalid prefix '{}' (must end with '/')",
                p
            )));
        }
        if !p.is_empty() {
            for comp in p.trim_end_matches('/').split('/') {
                if comp.is_empty()
                    || comp == "."
                    || comp == ".."
                    || comp.eq_ignore_ascii_case(".git")
                {
                    return Err(CliError::fatal(format!("invalid prefix '{}'", p)));
                }
            }
        }
    }
    if update_worktree && index_only {
        return Err(CliError::usage("-u and -i are incompatible"));
    }
    if update_worktree && !merge && !reset && prefix.is_none() {
        return Err(CliError::usage(
            "You need to specify -m, --reset, or --prefix with -u",
        ));
    }
    if empty && !tree_args.is_empty() {
        return Err(CliError::usage(
            "passing trees as arguments contradicts --empty",
        ));
    }
    if !empty && tree_args.is_empty() && !merge && !reset && prefix.is_none() {
        return Err(CliError::usage(READ_TREE_USAGE));
    }
    if (trivial || aggressive) && !merge {
        return Err(CliError::usage("--trivial and --aggressive require -m"));
    }
    if exclude_per_dir.is_some() && !update_worktree {
        return Err(CliError::usage("--exclude-per-directory requires -u"));
    }

    let repo = Repo::open(opts)?;
    let super_prefix = opts.effective_super_prefix().unwrap_or_default();
    let protect_hfs = config_bool(repo.config(), "core.protecthfs", cfg!(target_os = "macos"));
    let protect_ntfs = config_bool(repo.config(), "core.protectntfs", true);
    let allow_null_sha1 = env::var("GIT_ALLOW_NULL_SHA1").ok().as_deref() == Some("1");

    if let Some(ref p) = prefix {
        if !p.is_empty() {
            for comp in p.trim_end_matches('/').split('/') {
                if !validate_tree_entry_name(comp.as_bytes(), protect_hfs, protect_ntfs) {
                    return Err(CliError::fatal(format!("invalid prefix '{}'", p)));
                }
            }
        }
    }

    let (mut index, _existed) = load_index_at(repo.index_path(), repo.config())?;

    // Resolve and validate all tree-ishes first.
    let mut tree_ids = Vec::with_capacity(tree_args.len());
    for arg in &tree_args {
        let oid = resolve_rev_with_index(&repo, Some(&index), arg)?;
        let tid = peel_to_tree(repo.odb(), &oid)?;
        validate_tree_entries(
            repo.odb(),
            &tid,
            b"",
            protect_hfs,
            protect_ntfs,
            allow_null_sha1,
        )?;
        tree_ids.push(tid);
    }

    // Handle `--empty`
    let silence = |e: CliError| {
        if quiet {
            CliError::silent(e.code)
        } else {
            e
        }
    };

    if empty {
        let rt_opts = ReadTreeOptions {
            merge: false,
            reset: false,
            aggressive: false,
            prefix: prefix.clone(),
            update_worktree: false,
            trees: Vec::new(),
        };
        index
            .read_tree(repo.odb(), &rt_opts)
            .map_err(CliError::from)?;
    } else if !merge && !reset && prefix.is_none() && tree_ids.len() > 1 {
        // Multi-tree overlay without `-m` (`t1008-read-tree-overlay.sh`):
        // read trees sequentially, later trees overwrite earlier entries with D/F replacement.
        index.entries_mut().clear();
        index.set_cache_tree(None);
        for tid in &tree_ids {
            let flat = flatten_tree(repo.odb(), tid)?;
            for (path, (mode, oid)) in flat {
                clear_df_conflicts_for_file(&mut index, &path);
                index.remove(&path, None);
                index.insert(IndexEntry::new(
                    StatData::default(),
                    mode,
                    oid,
                    0,
                    path,
                    EntryFlags::new(),
                ));
            }
        }
    } else if merge && tree_ids.len() >= 4 {
        // Multi-base 3-way merge: `read-tree -m <base1> ... <baseK> <A> <B>` (`t1000` test 16).
        if tree_ids.len() > 8 {
            return Err(CliError::fatal(format!(
                "I cannot read more than 8 trees ({} given)",
                tree_ids.len()
            )));
        }
        let mut candidate = index.clone();
        read_tree_multi_base(&repo, &mut candidate, &tree_ids, reset).map_err(silence)?;
        if trivial && candidate.has_conflicts() {
            return Err(silence(CliError::fail("trivial merge failed")));
        }
        if !index_only && !reset {
            if let Some(wt) = repo.paths().work_tree() {
                check_read_tree_worktree_uptodate(&repo, wt, &index, &candidate, &super_prefix)
                    .map_err(silence)?;
                if update_worktree {
                    check_read_tree_worktree_safety(
                        &repo,
                        wt,
                        &index,
                        &candidate,
                        reset,
                        exclude_per_dir.as_deref(),
                        &super_prefix,
                    )
                    .map_err(silence)?;
                }
            }
        }
        if dry_run {
            return Ok(0);
        }
        index = candidate;
    } else {
        // 1-, 2-, or 3-way read-tree (or --prefix).
        if (merge || reset) && tree_ids.len() > 3 {
            return Err(CliError::fatal(format!(
                "I cannot read more than 3 trees ({} given)",
                tree_ids.len()
            )));
        }

        // In Git's 2-way merge (`read-tree -m <H> <M>`), Case 3 ("initial checkout"):
        // when the current index is completely empty, every entry in `<M>` is taken even if
        // `H` and `M` differ (`t1001` test #2, `Documentation/git-read-tree.txt`).
        let effective_trees =
            if merge && !reset && tree_ids.len() == 2 && prefix.is_none() && index.entries().is_empty()
            {
                vec![tree_ids[1]]
            } else {
                tree_ids.clone()
            };

        let rt_opts = ReadTreeOptions {
            merge,
            reset,
            aggressive,
            prefix: prefix.clone(),
            update_worktree: update_worktree && !dry_run,
            trees: effective_trees,
        };

        if dry_run {
            let mut candidate_index = index.clone();
            let dry_opts = ReadTreeOptions {
                update_worktree: false,
                ..rt_opts.clone()
            };
            candidate_index
                .read_tree(repo.odb(), &dry_opts)
                .map_err(|e| silence(CliError::from(e)))?;
            if trivial && candidate_index.has_conflicts() {
                return Err(silence(CliError::fail("trivial merge failed")));
            }
            if update_worktree {
                let wt = repo.work_tree()?;
                check_read_tree_worktree_safety(
                    &repo,
                    wt,
                    &index,
                    &candidate_index,
                    reset,
                    exclude_per_dir.as_deref(),
                    &super_prefix,
                )
                .map_err(silence)?;
            } else if merge && !index_only && !reset && tree_ids.len() >= 2 {
                if let Some(wt) = repo.paths().work_tree() {
                    check_read_tree_worktree_uptodate(
                        &repo,
                        wt,
                        &index,
                        &candidate_index,
                        &super_prefix,
                    )
                    .map_err(silence)?;
                }
            }
            return Ok(0);
        }

        if update_worktree && !index_only {
            // Snapshot unmerged paths before reset so we can remove leftover conflict remnants
            // from the working tree when `--reset -u` drops them (`t1005` #3, #4).
            let old_unmerged_paths: BTreeSet<Vec<u8>> = if reset {
                index
                    .entries()
                    .iter()
                    .filter(|e| e.stage() != 0)
                    .map(|e| e.path().to_vec())
                    .collect()
            } else {
                BTreeSet::new()
            };

            // First test index merge & trivial check on candidate so we never touch worktree on failure.
            let dry_opts = ReadTreeOptions {
                update_worktree: false,
                ..rt_opts.clone()
            };
            let mut probe_idx = index.clone();
            probe_idx
                .read_tree(repo.odb(), &dry_opts)
                .map_err(|e| silence(CliError::from(e)))?;
            if trivial && probe_idx.has_conflicts() {
                return Err(silence(CliError::fail("trivial merge failed")));
            }

            let wt = repo.work_tree()?.to_path_buf();

            // Validate worktree safety (including untracked directory obstructions and
            // `--super-prefix` error formatting) before mutating the working tree.
            check_read_tree_worktree_safety(
                &repo,
                &wt,
                &index,
                &probe_idx,
                reset,
                exclude_per_dir.as_deref(),
                &super_prefix,
            )
            .map_err(silence)?;

            // If `--exclude-per-directory` is set, remove ignored untracked files that would
            // otherwise be reported as obstructing untracked files by `read_tree_into_worktree`.
            if let Some(ref epd) = exclude_per_dir {
                remove_obstructing_ignored_files(&wt, &index, &probe_idx, epd).map_err(silence)?;
            }

            read_tree_into_worktree(repo.paths(), repo.odb(), &mut index, &rt_opts)
                .map_err(|e| silence(CliError::from(e)))?;

            if reset && !old_unmerged_paths.is_empty() {
                remove_reset_conflict_remnants(&wt, &old_unmerged_paths, &index);
            }
        } else {
            // Index-only or non-`-u` read-tree.
            // When `-m` is used WITHOUT `-i` and WITHOUT `--reset` on >= 2 trees in a repo with a
            // worktree, Git still verifies that modified/deleted/conflicted old stage-0 entries are
            // up-to-date in the worktree (`verify_uptodate`, tested by `t1000`).
            let mut probe_idx = index.clone();
            probe_idx
                .read_tree(repo.odb(), &rt_opts)
                .map_err(|e| silence(CliError::from(e)))?;
            if trivial && probe_idx.has_conflicts() {
                return Err(silence(CliError::fail("trivial merge failed")));
            }
            if merge && !index_only && !reset && tree_ids.len() >= 2 {
                if let Some(wt) = repo.paths().work_tree() {
                    check_read_tree_worktree_uptodate(
                        &repo,
                        wt,
                        &index,
                        &probe_idx,
                        &super_prefix,
                    )
                    .map_err(silence)?;
                }
            }
            index = probe_idx;
        }
    }

    // Write output index.
    let out_path = match index_output {
        Some(p) => {
            if p.is_absolute() {
                p
            } else {
                repo.cwd().join(p)
            }
        }
        None => repo.index_path().to_path_buf(),
    };
    let write_opts = IndexWriteOptions {
        force: true,
        drop_cache_tree: false,
        preserve_unknown_extensions: true,
    };
    save_index(&mut index, &out_path, &write_opts, None)?;
    Ok(0)
}

// ============================================================================
// Helpers: remnants, ignore-per-dir, multi-base merge, worktree safety
// ============================================================================

/// Removes leftover working-tree files for paths that had non-zero conflict stages prior to
/// `read-tree --reset -u` and are no longer present in `new_index` (`t1005` #3, #4).
fn remove_reset_conflict_remnants(
    wt: &Path,
    old_unmerged_paths: &BTreeSet<Vec<u8>>,
    new_index: &Index,
) {
    let remaining: HashSet<&[u8]> = new_index.entries().iter().map(|e| e.path()).collect();
    for rel in old_unmerged_paths {
        if remaining.contains(rel.as_slice()) {
            continue;
        }
        let fs_path = join_wt(wt, rel);
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if !meta.is_dir() {
                let _ = fs::remove_file(&fs_path);
                let mut cur = fs_path.parent();
                while let Some(dir) = cur {
                    if dir == wt || !dir.starts_with(wt) {
                        break;
                    }
                    if fs::remove_dir(dir).is_err() {
                        break;
                    }
                    cur = dir.parent();
                }
            }
        }
    }
}

/// Builds an [`IgnoreStack`] rooted at `wt` loading all `<exclude_file>` files along the
/// ancestor chain of `rel_path`.
fn ignore_stack_with_per_dir(wt: &Path, rel_path: &[u8], exclude_file: &str) -> IgnoreStack {
    let mut stack = IgnoreStack::new();
    let root_ex = wt.join(exclude_file);
    if root_ex.is_file() {
        let _ = stack.add_file(Path::new(""), &root_ex);
    }
    let rel_str = String::from_utf8_lossy(rel_path);
    let mut cur_rel = PathBuf::new();
    let parts: Vec<&str> = rel_str.split('/').collect();
    if parts.len() > 1 {
        for part in &parts[..parts.len() - 1] {
            cur_rel.push(part);
            let ex = wt.join(&cur_rel).join(exclude_file);
            if ex.is_file() {
                let _ = stack.add_file(&cur_rel, &ex);
            }
        }
    }
    stack
}

/// Removes untracked files matched by `exclude_per_dir` that obstruct paths being added or
/// replaced by `next_index` during `read-tree -u --exclude-per-directory=<file>`.
fn remove_obstructing_ignored_files(
    wt: &Path,
    old_index: &Index,
    next_index: &Index,
    exclude_file: &str,
) -> Result<(), CliError> {
    let old_set: HashSet<&[u8]> = old_index.entries().iter().map(|e| e.path()).collect();
    for e in next_index.entries() {
        if e.stage() != 0 {
            continue;
        }
        let rel = e.path();
        if old_set.contains(rel) {
            continue;
        }
        let fs_path = join_wt(wt, rel);
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if !meta.is_dir() {
                let stack = ignore_stack_with_per_dir(wt, rel, exclude_file);
                if stack.check_with_parents(rel, false) == MatchResult::Ignored {
                    let _ = fs::remove_file(&fs_path);
                }
            }
        }
        // Also check ancestor file obstructing directory creation (e.g. ignored file `a` when
        // creating `a/b`).
        let mut pos = 0;
        while pos < rel.len() {
            if rel[pos] == b'/' {
                let anc = &rel[..pos];
                if !old_set.contains(anc) {
                    let anc_fs = join_wt(wt, anc);
                    if let Ok(meta) = fs::symlink_metadata(&anc_fs) {
                        if !meta.is_dir() {
                            let stack = ignore_stack_with_per_dir(wt, anc, exclude_file);
                            if stack.check_with_parents(anc, false) == MatchResult::Ignored {
                                let _ = fs::remove_file(&anc_fs);
                            }
                        }
                    }
                }
            }
            pos += 1;
        }
    }
    Ok(())
}

/// Performs a multi-base 3-way index merge `read-tree -m <O1> <O2>... <A> <B>` (`tree_ids.len() >= 4`).
fn read_tree_multi_base(
    repo: &Repo,
    index: &mut Index,
    tree_ids: &[ObjectId],
    reset: bool,
) -> Result<(), CliError> {
    let n = tree_ids.len();
    let mut base_maps = Vec::with_capacity(n - 2);
    for tid in &tree_ids[..n - 2] {
        base_maps.push(flatten_tree(repo.odb(), tid)?);
    }
    let head_map = flatten_tree(repo.odb(), &tree_ids[n - 2])?;
    let remote_map = flatten_tree(repo.odb(), &tree_ids[n - 1])?;

    let old_stage0: HashMap<Vec<u8>, IndexEntry> = index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path().to_vec(), e.clone()))
        .collect();

    let mut all_paths: BTreeSet<Vec<u8>> = BTreeSet::new();
    for p in old_stage0.keys() {
        all_paths.insert(p.clone());
    }
    for m in &base_maps {
        for p in m.keys() {
            all_paths.insert(p.clone());
        }
    }
    for p in head_map.keys() {
        all_paths.insert(p.clone());
    }
    for p in remote_map.keys() {
        all_paths.insert(p.clone());
    }

    let mut new_entries: Vec<IndexEntry> = Vec::new();
    for path in all_paths {
        let idx = old_stage0.get(&path);
        let idx_pair = idx.map(|e| (e.mode(), *e.id()));
        let a = head_map.get(&path).copied();
        let b = remote_map.get(&path).copied();
        let any_base_eq_a = base_maps.iter().any(|m| m.get(&path).copied() == a);
        let any_base_eq_b = base_maps.iter().any(|m| m.get(&path).copied() == b);
        let any_base_present = base_maps.iter().any(|m| m.contains_key(&path));

        if a == b {
            if let Some((m, oid)) = a {
                if let Some(old_e) = idx {
                    if !reset && (old_e.mode(), *old_e.id()) != (m, oid) {
                        return Err(CliError::fatal(format!(
                            "Entry '{}' would be overwritten by merge. Cannot merge.",
                            String::from_utf8_lossy(&path)
                        )));
                    }
                    if (old_e.mode(), *old_e.id()) == (m, oid) {
                        new_entries.push(old_e.clone());
                        continue;
                    }
                }
                new_entries.push(IndexEntry::new(
                    StatData::default(),
                    m,
                    oid,
                    0,
                    path,
                    EntryFlags::new(),
                ));
            } else if let Some(old_e) = idx {
                if !any_base_present {
                    new_entries.push(old_e.clone());
                } else if !reset {
                    return Err(CliError::fatal(format!(
                        "Entry '{}' would be overwritten by merge. Cannot merge.",
                        String::from_utf8_lossy(&path)
                    )));
                }
            }
        } else if any_base_eq_a && !any_base_eq_b {
            if let Some(old_e) = idx {
                let pair = (old_e.mode(), *old_e.id());
                if !reset && Some(pair) != a && Some(pair) != b {
                    return Err(CliError::fatal(format!(
                        "Entry '{}' would be overwritten by merge. Cannot merge.",
                        String::from_utf8_lossy(&path)
                    )));
                }
                if Some(pair) == b {
                    new_entries.push(old_e.clone());
                    continue;
                }
            }
            if let Some((m, oid)) = b {
                new_entries.push(IndexEntry::new(
                    StatData::default(),
                    m,
                    oid,
                    0,
                    path,
                    EntryFlags::new(),
                ));
            }
        } else if !any_base_eq_a && any_base_eq_b {
            if let Some(old_e) = idx {
                let pair = (old_e.mode(), *old_e.id());
                if !reset && Some(pair) != a {
                    return Err(CliError::fatal(format!(
                        "Entry '{}' would be overwritten by merge. Cannot merge.",
                        String::from_utf8_lossy(&path)
                    )));
                }
                if Some(pair) == a {
                    new_entries.push(old_e.clone());
                    continue;
                }
            }
            if let Some((m, oid)) = a {
                new_entries.push(IndexEntry::new(
                    StatData::default(),
                    m,
                    oid,
                    0,
                    path,
                    EntryFlags::new(),
                ));
            }
        } else {
            // Conflict: either `any_base_eq_a && any_base_eq_b` (no stage 1) or neither matches.
            if idx.is_some() {
                if !reset && idx_pair != a {
                    return Err(CliError::fatal(format!(
                        "Entry '{}' would be overwritten by merge. Cannot merge.",
                        String::from_utf8_lossy(&path)
                    )));
                }
            }
            if !(any_base_eq_a && any_base_eq_b) {
                if let Some((m, oid)) = base_maps.iter().find_map(|m| m.get(&path).copied()) {
                    new_entries.push(IndexEntry::new(
                        StatData::default(),
                        m,
                        oid,
                        1,
                        path.clone(),
                        EntryFlags::new(),
                    ));
                }
            }
            if let Some((m, oid)) = a {
                new_entries.push(IndexEntry::new(
                    StatData::default(),
                    m,
                    oid,
                    2,
                    path.clone(),
                    EntryFlags::new(),
                ));
            }
            if let Some((m, oid)) = b {
                new_entries.push(IndexEntry::new(
                    StatData::default(),
                    m,
                    oid,
                    3,
                    path,
                    EntryFlags::new(),
                ));
            }
        }
    }

    index.entries_mut().clear();
    index.set_cache_tree(None);
    for e in new_entries {
        index.insert(e);
    }
    Ok(())
}

/// Verifies that every old stage-0 entry that is modified, deleted, or turned into unmerged
/// stages in `next_index` is up-to-date with the worktree (`verify_uptodate` in Git's
/// `unpack-trees.c`, required even when `-m` is invoked without `-u`).
fn check_read_tree_worktree_uptodate(
    repo: &Repo,
    wt: &Path,
    old_index: &Index,
    next_index: &Index,
    super_prefix: &str,
) -> Result<(), CliError> {
    let filemode = core_filemode(repo.config());
    let trustctime = core_trustctime(repo.config());
    let symlinks = core_symlinks(repo.config());
    let index_mtime = old_index
        .mtime_secs()
        .map(|s| (s, old_index.mtime_nsecs().unwrap_or(0)));

    let new_map: HashMap<&[u8], &IndexEntry> = next_index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path(), e))
        .collect();

    for old_e in old_index.entries() {
        if old_e.stage() != 0 {
            continue;
        }
        let path = old_e.path();
        let unchanged = new_map
            .get(path)
            .map_or(false, |ne| ne.id() == old_e.id() && ne.mode() == old_e.mode());
        if !unchanged {
            if matches!(
                check_worktree_entry(
                    old_e,
                    wt,
                    index_mtime,
                    filemode,
                    trustctime,
                    symlinks,
                    false
                )?,
                WorktreeCheck::Modified
            ) {
                return Err(CliError::fatal(format!(
                    "Entry '{}{}' not uptodate. Cannot merge.",
                    super_prefix,
                    String::from_utf8_lossy(path)
                )));
            }
        }
    }
    Ok(())
}

/// Returns true if directory `rel_dir` under `wt` contains any file that is neither scheduled for
/// removal in `to_remove` nor ignored by `exclude_file`.
fn dir_has_untracked_obstruction(
    wt: &Path,
    rel_dir: &[u8],
    to_remove: &HashSet<&[u8]>,
    exclude_file: Option<&str>,
) -> bool {
    let dir_fs = join_wt(wt, rel_dir);
    let Ok(rd) = fs::read_dir(&dir_fs) else {
        return false;
    };
    for ent in rd.flatten() {
        let name = ent.file_name();
        let name_bytes = name.as_bytes();
        if name_bytes == b".git" || name_bytes == b"." || name_bytes == b".." {
            continue;
        }
        let mut child_rel = Vec::with_capacity(rel_dir.len() + 1 + name_bytes.len());
        if !rel_dir.is_empty() {
            child_rel.extend_from_slice(rel_dir);
            child_rel.push(b'/');
        }
        child_rel.extend_from_slice(name_bytes);

        let Ok(ft) = ent.file_type() else {
            return true;
        };
        if ft.is_dir() {
            if dir_has_untracked_obstruction(wt, &child_rel, to_remove, exclude_file) {
                return true;
            }
        } else {
            if to_remove.contains(child_rel.as_slice()) {
                continue;
            }
            let ignored = exclude_file.map_or(false, |ef| {
                ignore_stack_with_per_dir(wt, &child_rel, ef)
                    .check_with_parents(&child_rel, false)
                    == MatchResult::Ignored
            });
            if !ignored {
                return true;
            }
        }
    }
    false
}

/// Verifies worktree safety for `read-tree -u` (both real runs and `-n` dry-runs) without
/// modifying disk, formatting errors with `super_prefix` (`--super-prefix`).
fn check_read_tree_worktree_safety(
    repo: &Repo,
    wt: &Path,
    old_index: &Index,
    next_index: &Index,
    reset: bool,
    exclude_file: Option<&str>,
    super_prefix: &str,
) -> Result<(), CliError> {
    if reset {
        return Ok(());
    }
    let filemode = core_filemode(repo.config());
    let trustctime = core_trustctime(repo.config());
    let symlinks = core_symlinks(repo.config());
    let index_mtime = old_index
        .mtime_secs()
        .map(|s| (s, old_index.mtime_nsecs().unwrap_or(0)));

    let old_map: HashMap<&[u8], &IndexEntry> = old_index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path(), e))
        .collect();
    let new_map: HashMap<&[u8], &IndexEntry> = next_index
        .entries()
        .iter()
        .filter(|e| e.stage() == 0)
        .map(|e| (e.path(), e))
        .collect();
    let unmerged_set: HashSet<&[u8]> = next_index
        .entries()
        .iter()
        .filter(|e| e.stage() != 0)
        .map(|e| e.path())
        .collect();

    let to_remove: HashSet<&[u8]> = old_map
        .keys()
        .copied()
        .filter(|p| !new_map.contains_key(p) && !unmerged_set.contains(p))
        .collect();

    // Check modified tracked files that are being updated or removed.
    for (&path, &old_e) in &old_map {
        let unchanged = new_map
            .get(path)
            .map_or(false, |ne| ne.id() == old_e.id() && ne.mode() == old_e.mode());
        if !unchanged {
            if matches!(
                check_worktree_entry(
                    old_e,
                    wt,
                    index_mtime,
                    filemode,
                    trustctime,
                    symlinks,
                    false
                )?,
                WorktreeCheck::Modified
            ) {
                return Err(CliError::fatal(format!(
                    "Entry '{}{}' not uptodate. Cannot merge.",
                    super_prefix,
                    String::from_utf8_lossy(path)
                )));
            }
        }
    }

    // Check untracked files and directories that would be overwritten.
    for (&path, &new_e) in &new_map {
        if old_map.contains_key(path) {
            continue;
        }
        let fs_path = join_wt(wt, path);
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if !meta.is_dir() {
                let ignored = exclude_file.map_or(false, |ef| {
                    ignore_stack_with_per_dir(wt, path, ef).check_with_parents(path, false)
                        == MatchResult::Ignored
                });
                if !ignored {
                    return Err(CliError::fatal(format!(
                        "Untracked working tree file '{}{}' would be overwritten by merge.",
                        super_prefix,
                        String::from_utf8_lossy(path)
                    )));
                }
            } else if !new_e.is_gitlink()
                && dir_has_untracked_obstruction(wt, path, &to_remove, exclude_file)
            {
                return Err(CliError::fatal(format!(
                    "error: Updating '{}{}' would lose untracked files in it",
                    super_prefix,
                    String::from_utf8_lossy(path)
                )));
            }
        }

        // Check ancestor untracked files obstructing directory creation.
        for (idx, &b) in path.iter().enumerate() {
            if b == b'/' {
                let anc = &path[..idx];
                if !old_map.contains_key(anc) {
                    let anc_fs = join_wt(wt, anc);
                    if let Ok(meta) = fs::symlink_metadata(&anc_fs) {
                        if !meta.is_dir() {
                            let ignored = exclude_file.map_or(false, |ef| {
                                ignore_stack_with_per_dir(wt, anc, ef)
                                    .check_with_parents(anc, false)
                                    == MatchResult::Ignored
                            });
                            if !ignored {
                                return Err(CliError::fatal(format!(
                                    "Untracked working tree file '{}{}' would be overwritten by merge.",
                                    super_prefix,
                                    String::from_utf8_lossy(anc)
                                )));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confusing_path_validation_hfs_and_ntfs() {
        // Basic always-rejected names
        assert!(!validate_tree_entry_name(b"", false, false));
        assert!(!validate_tree_entry_name(b".", false, false));
        assert!(!validate_tree_entry_name(b"..", false, false));
        assert!(!validate_tree_entry_name(b".git", false, false));
        assert!(validate_tree_entry_name(b"normal.txt", true, true));
        assert!(validate_tree_entry_name(b".gitignore", true, true));

        // HFS+ default-ignorable codepoints
        let zwnj_prefix = "\u{200c}.Git".as_bytes();
        let zwnj_mid = ".gI\u{200c}T".as_bytes();
        let zwnj_end = ".GiT\u{200c}".as_bytes();
        let zwnj_lower = ".gi\u{200c}t".as_bytes();
        assert!(!validate_tree_entry_name(zwnj_prefix, true, false));
        assert!(!validate_tree_entry_name(zwnj_mid, true, false));
        assert!(!validate_tree_entry_name(zwnj_end, true, false));
        assert!(validate_tree_entry_name(zwnj_lower, false, true));

        // NTFS rules: case-insensitivity, 8.3 short name, trailing dots/spaces, backslashes, ADS
        assert!(!validate_tree_entry_name(b".GIT", false, true));
        assert!(!validate_tree_entry_name(b"git~1", false, true));
        assert!(!validate_tree_entry_name(b"GIT~42", false, true));
        assert!(validate_tree_entry_name(b"git~0", false, true));
        assert!(!validate_tree_entry_name(b".git. ", false, true));
        assert!(!validate_tree_entry_name(b".\\.GIT\\foobar", false, true));
        assert!(!validate_tree_entry_name(b".git\\foobar", false, true));
        assert!(!validate_tree_entry_name(
            b".git...:alternate-stream",
            false,
            true
        ));
        assert!(validate_tree_entry_name(b"foo\\bar", false, true));
    }

    #[test]
    fn read_tree_quiet_silences_failure_message() {
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-rt-quiet-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let gd = root.join(".git");
        fs::create_dir_all(gd.join("objects/pack")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n\
             [user]\n\tname = Test\n\temail = test@example.com\n",
        )
        .unwrap();

        let opts = GlobalOpts {
            git_dir: Some(root.join(".git")),
            work_tree: Some(root.clone()),
            ..GlobalOpts::default()
        };
        let v = |s: &[&str]| s.iter().map(|x| (*x).to_string()).collect::<Vec<_>>();

        fs::write(root.join("same"), b"keep\n").unwrap();
        fs::write(root.join("two"), b"a\nb\nc\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["same", "two"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "c1"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::checkout::cmd_checkout(&opts, &v(&["-q", "-b", "simple"])).unwrap(),
            0
        );
        fs::write(root.join("two"), b"a\nc\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["two"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "commit", &v(&["-m", "c2"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::checkout::cmd_checkout(&opts, &v(&["-q", "main"])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(&opts, "rm", &v(&["two"])).unwrap(),
            0
        );

        let err_loud = cmd_read_tree(&opts, &v(&["-m", "-u", "HEAD", "simple"])).unwrap_err();
        assert_ne!(err_loud.code, 0);
        assert!(!err_loud.message.is_empty());

        let err_quiet =
            cmd_read_tree(&opts, &v(&["--quiet", "-m", "-u", "HEAD", "simple"])).unwrap_err();
        assert_ne!(err_quiet.code, 0);
        assert!(err_quiet.message.is_empty());

        let _ = fs::remove_dir_all(&root);
    }
}
