//! Diff subcommands (`diff`, `diff-tree`, `diff-index`, `diff-files`) and shared diff CLI
//! option parsing / rendering hooks consumed by `cmd::rev` (`log`, `show`, `format-patch`).
//!
//! Modular layout:
//! - `cmd::diff_opts`: option parsing (`-I<regex>`, `--notes`, `--abbrev-commit`, etc.),
//!   config precedence, `--relative`, `-O`/`--rotate-to`/`--skip-to`.
//! - `cmd::diff_algo`: blob-level hunk computation, EOL normalization, anchored diff,
//!   `-I<regex>` / `--ignore-matching-lines` region filtering, and non-indent-heuristic compaction.
//! - `cmd::diff_collect`: tree-to-tree (0-byte worktree I/O), tree-to-index, tree-to-worktree
//!   (including `diff-index -m` `match_missing`), index-to-worktree, `--no-index`, and blob diff
//!   collection reusing `cmd::pathspec` & `cmd::rev_parse`.
//! - `cmd::diff_rename`: rename/copy detection, break-rewrite, pickaxe, and diff-filter pipeline.
//! - `cmd::diff_userdiff`: built-in & custom userdiff drivers (`funcname`, `xfuncname`, `wordRegex`)
//!   and POSIX ERE/BRE leftmost-longest regex engine.
//! - `cmd::diff_word`: word-level diff engine (`--word-diff`, `--color-words`, `--word-diff-regex`).
//! - `cmd::diff_format`: patch/stat/raw/numstat/dirstat/summary/check/binary/color formatters
//!   (including `GIT_PRINT_SHA1_ELLIPSIS=yes` and `-I` empty-hunk filtering).
//! - `cmd::diff_combined`: combined merge diffs (`-c`, `--cc`, `--combined-all-paths`),
//!   diff-based lost-line coalescing, first-parent merge stat coordination, unmerged worktree
//!   combined patches, and `--remerge-diff`.
//! - `cmd::diff`: tree/commit diff renderers, `diff-tree` pretty/notes commit headers via
//!   `cmd::pretty`, and CLI subcommand entry points.

use crate::cli_util::{
    abbrev_oid, peel_to_commit, peel_to_tree, resolve_rev, resolve_rev_with_index, CliError,
};
use crate::cmd::diff_collect::{
    classify_diff_args, collect_blob_diff, collect_index_to_worktree_diff, collect_no_index_diff,
    collect_tree_diff, collect_tree_to_index_diff, collect_tree_to_worktree_diff,
    make_cli_pathspec, path_is_outside_worktree, read_no_index_single, resolve_blob_spec,
    split_diff_range, BlobSpec, DiffPathspec,
};
use crate::cmd::diff_combined::{
    populate_unmerged_combined_patches, render_combined_diff, render_remerge_diff,
};
use crate::cmd::diff_format::{render_diff_files_internal, write_line_prefixed};
use crate::cmd::diff_opts::{ExternalDiffContext, ExternalNewSide};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::{hash_object, Commit, ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, Pathspec};
use rgit_revwalk_diff::{merge_base_all, peel, PrettyOptions};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

#[allow(unused_imports)]
pub use crate::cmd::diff_format::render_diff_files;
#[allow(unused_imports)]
pub use crate::cmd::diff_opts::{
    parse_diff_cli_opts, parse_diff_opt, BreakRewriteOpts, DiffCliOpts, DirstatOpts, StatOpts,
    WordDiffMode,
};
pub(crate) use crate::cmd::diff_opts::DiffExtra;

/// Renders a tree-to-tree diff into `out`, returning `Ok(true)` if any difference was found.
///
/// Never opens `.git/index` or reads any worktree file (0 worktree bytes read).
pub fn render_tree_diff(
    repo: &Repo,
    old_tree: Option<&ObjectId>,
    new_tree: Option<&ObjectId>,
    pathspec: Option<&Pathspec>,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    render_tree_diff_ps(
        repo,
        old_tree,
        new_tree,
        pathspec.map(DiffPathspec::Lib),
        opts,
        out,
    )
}

pub(crate) fn render_tree_diff_ps(
    repo: &Repo,
    old_tree: Option<&ObjectId>,
    new_tree: Option<&ObjectId>,
    pathspec: Option<DiffPathspec<'_>>,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    let mut effective = opts.clone();
    // Tree-to-tree rendering defaults to recursive unless explicitly running non-recursive diff-tree.
    if !effective.plumbing {
        effective.recursive = true;
    }
    let need_hunks = effective.needs_hunks(!effective.plumbing);

    let (files, extra) = collect_tree_diff(
        repo,
        old_tree,
        new_tree,
        pathspec,
        &effective,
        need_hunks,
    )?;

    render_diff_files_internal(
        &files,
        Some(repo.odb()),
        Some(repo.config()),
        &extra,
        &effective,
        !effective.plumbing,
        out,
    )
}

fn peel_commit_tree_lenient(odb: &Odb, id: &ObjectId) -> Result<ObjectId, CliError> {
    match peel_to_tree(odb, id) {
        Ok(t) => Ok(t),
        Err(err) => {
            if let Ok(Some(obj)) = odb.read(id) {
                if obj.kind() == ObjectKind::Commit {
                    if let Some(tree) = crate::cmd::pretty::LenientCommit::parse(obj.data()).tree {
                        return Ok(tree);
                    }
                }
            }
            Err(err)
        }
    }
}

/// Renders a `-m` merge commit's per-parent diffs into separate `(parent_oid, has_diff, bytes)`
/// buffers so callers (`log`, `show`, `diff-tree`) can emit one commit header per parent with a
/// diff (`t4048.2`, `t4048.6`). Returns `Ok(None)` for non-merge commits or when `-m` is not the
/// active merge mode.
pub(crate) fn render_commit_per_parent_diffs(
    repo: &Repo,
    commit_id: &ObjectId,
    pathspec: Option<&Pathspec>,
    opts: &DiffCliOpts,
) -> Result<Option<Vec<(ObjectId, bool, Vec<u8>)>>, CliError> {
    render_commit_per_parent_diffs_ps(repo, commit_id, pathspec.map(DiffPathspec::Lib), opts)
}

fn render_commit_per_parent_diffs_ps(
    repo: &Repo,
    commit_id: &ObjectId,
    pathspec: Option<DiffPathspec<'_>>,
    opts: &DiffCliOpts,
) -> Result<Option<Vec<(ObjectId, bool, Vec<u8>)>>, CliError> {
    if opts.remerge_diff == Some(true) || opts.first_parent_or_combined.as_deref() != Some("m") {
        return Ok(None);
    }
    let odb = repo.odb();
    let obj = odb
        .read(commit_id)?
        .ok_or_else(|| CliError::fatal(format!("unable to read commit {}", commit_id)))?;
    if obj.kind() != ObjectKind::Commit {
        return Ok(None);
    }
    let (commit_tree, parents): (ObjectId, Vec<ObjectId>) = match Commit::parse(obj.data()) {
        Ok(commit) => (*commit.tree(), commit.parents().to_vec()),
        Err(err) => {
            let lc = crate::cmd::pretty::LenientCommit::parse(obj.data());
            let tree = lc.tree.ok_or_else(|| CliError::from(err))?;
            (tree, lc.parents)
        }
    };
    if parents.len() < 2 {
        return Ok(None);
    }
    let mut results = Vec::with_capacity(parents.len());
    for p in parents {
        let p_tree = peel_commit_tree_lenient(odb, &p)?;
        let mut buf = Vec::new();
        let has_diff = render_tree_diff_ps(repo, Some(&p_tree), Some(&commit_tree), pathspec, opts, &mut buf)?;
        results.push((p, has_diff, buf));
    }
    Ok(Some(results))
}

/// Renders a commit diff (against its parent(s)) into `out`, returning `Ok(true)` if any
/// difference was found.
///
/// Handles single-parent commits, root commits (`--root`), and merge commits (`-m`, `-c`, `--cc`,
/// `--first-parent`, `--remerge-diff`). Never touches `.git/index` or the worktree.
pub fn render_commit_diff(
    repo: &Repo,
    commit_id: &ObjectId,
    pathspec: Option<&Pathspec>,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    render_commit_diff_ps(repo, commit_id, pathspec.map(DiffPathspec::Lib), opts, out)
}

fn render_commit_diff_ps(
    repo: &Repo,
    commit_id: &ObjectId,
    pathspec: Option<DiffPathspec<'_>>,
    opts: &DiffCliOpts,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    let odb = repo.odb();
    let obj = odb
        .read(commit_id)?
        .ok_or_else(|| CliError::fatal(format!("unable to read commit {}", commit_id)))?;
    if obj.kind() != ObjectKind::Commit {
        return Err(CliError::fatal(format!("object {} is not a commit", commit_id)));
    }
    let (commit_tree, parents): (ObjectId, Vec<ObjectId>) = match Commit::parse(obj.data()) {
        Ok(commit) => (*commit.tree(), commit.parents().to_vec()),
        Err(err) => {
            let lc = crate::cmd::pretty::LenientCommit::parse(obj.data());
            let tree = lc.tree.ok_or_else(|| CliError::from(err))?;
            (tree, lc.parents)
        }
    };

    if parents.is_empty() {
        if !opts.root {
            return Ok(false);
        }
        return render_tree_diff_ps(repo, None, Some(&commit_tree), pathspec, opts, out);
    }

    if parents.len() == 1 {
        let p_tree = peel_commit_tree_lenient(odb, &parents[0])?;
        return render_tree_diff_ps(repo, Some(&p_tree), Some(&commit_tree), pathspec, opts, out);
    }

    // Merge commit (2+ parents).
    if opts.remerge_diff == Some(true) {
        return render_remerge_diff(repo, &parents, &commit_tree, pathspec, opts, out);
    }

    match opts.first_parent_or_combined.as_deref() {
        Some("first-parent") => {
            let p_tree = peel_commit_tree_lenient(odb, &parents[0])?;
            render_tree_diff_ps(repo, Some(&p_tree), Some(&commit_tree), pathspec, opts, out)
        }
        Some("m") => {
            let mut any = false;
            for p in &parents {
                let p_tree = peel_commit_tree_lenient(odb, p)?;
                if render_tree_diff_ps(repo, Some(&p_tree), Some(&commit_tree), pathspec, opts, out)? {
                    any = true;
                }
            }
            Ok(any)
        }
        Some("c") => {
            let mut p_trees = Vec::with_capacity(parents.len());
            for p in &parents {
                p_trees.push(peel_commit_tree_lenient(odb, p)?);
            }
            render_combined_diff(repo, &p_trees, &commit_tree, pathspec, opts, false, out)
        }
        Some("cc") => {
            let mut p_trees = Vec::with_capacity(parents.len());
            for p in &parents {
                p_trees.push(peel_commit_tree_lenient(odb, p)?);
            }
            render_combined_diff(repo, &p_trees, &commit_tree, pathspec, opts, true, out)
        }
        _ => Ok(false),
    }
}

// ---------------------------------------------------------------------------
// Output sink helper (`--output=<file>` or stdout)
// ---------------------------------------------------------------------------

fn with_output_sink<F>(opts: &DiffCliOpts, f: F) -> Result<bool, CliError>
where
    F: FnOnce(&mut dyn Write) -> Result<bool, CliError>,
{
    if let Some(ref path) = opts.output_file {
        let mut file = fs::File::create(path).map_err(|e| {
            CliError::fatal(format!("could not open '{}' for writing: {}", path, e))
        })?;
        let res = f(&mut file)?;
        file.flush()?;
        Ok(res)
    } else {
        let stdout = io::stdout();
        let mut handle = io::BufWriter::new(stdout.lock());
        let res = f(&mut handle)?;
        handle.flush()?;
        Ok(res)
    }
}

/// Splits `rem` on the first `--` into `(before_dd, after_dd, had_dd)`.
fn split_at_double_dash(rem: &[String]) -> (&[String], &[String], bool) {
    if let Some(pos) = rem.iter().position(|a| a == "--") {
        (&rem[..pos], &rem[pos + 1..], true)
    } else {
        (rem, &[], false)
    }
}

/// Resolves the effective relative prefix when `--relative` (without explicit `=dir`) was given.
fn finalize_relative_opt(opts: &mut DiffCliOpts, repo_prefix: &str) {
    if let Some(None) = opts.relative {
        let clean = repo_prefix.trim_start_matches('/').to_string();
        if clean.is_empty() {
            opts.relative = None;
        } else {
            opts.relative = Some(Some(clean));
        }
    }
}

/// Attaches the process context used to run `GIT_EXTERNAL_DIFF` / `diff.external`.
fn attach_external_diff(
    repo: &Repo,
    opts: &DiffCliOpts,
    extra: &mut DiffExtra,
    new_side: ExternalNewSide,
) {
    let cwd = repo
        .work_tree()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|_| repo.paths().git_dir().to_path_buf());
    extra.external_diff = Some(ExternalDiffContext {
        cwd,
        prefix: repo.prefix().to_string(),
        no_index: false,
        new_side,
        relative_prefix: opts
            .relative
            .as_ref()
            .and_then(|r| r.clone())
            .unwrap_or_default(),
    });
}

/// External-diff context for `--no-index`: cwd/prefix still follow repository discovery, but
/// both files are literal filesystem paths and object hashes are null.
fn no_index_external_diff(global: &GlobalOpts) -> ExternalDiffContext {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut no_chdir = global.clone();
    no_chdir.chdirs.clear();
    if let Ok(repo) = Repo::open_at(&no_chdir, &cwd) {
        let repo_cwd = repo
            .work_tree()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|_| repo.paths().git_dir().to_path_buf());
        return ExternalDiffContext {
            cwd: repo_cwd,
            prefix: repo.prefix().to_string(),
            no_index: true,
            new_side: ExternalNewSide::Worktree,
            relative_prefix: String::new(),
        };
    }
    ExternalDiffContext {
        cwd,
        prefix: std::env::var("GIT_PREFIX").unwrap_or_default(),
        no_index: true,
        new_side: ExternalNewSide::Worktree,
        relative_prefix: String::new(),
    }
}

fn run_diff_no_index(
    global: &GlobalOpts,
    opts: DiffCliOpts,
    paths: &[String],
    preloaded_config: Option<&Config>,
    chdirs_applied: bool,
) -> Result<i32, CliError> {
    let (files, mut extra, opts, loaded_config) =
        collect_no_index_diff(global, opts, paths, preloaded_config, chdirs_applied)?;
    extra.external_diff = Some(no_index_external_diff(global));
    let config_ref = preloaded_config.or(loaded_config.as_ref());
    let has_diff = with_output_sink(&opts, |out| {
        render_diff_files_internal(&files, None, config_ref, &extra, &opts, true, out)
    })?;
    Ok(if has_diff && opts.exit_code { 1 } else { 0 })
}

fn run_blob_diff(
    repo: &Repo,
    b1: BlobSpec,
    b2: BlobSpec,
    opts: &DiffCliOpts,
) -> Result<i32, CliError> {
    let (files, extra) = collect_blob_diff(repo, b1, b2, opts)?;
    let has_diff = with_output_sink(opts, |out| {
        render_diff_files_internal(
            &files,
            Some(repo.odb()),
            Some(repo.config()),
            &extra,
            opts,
            true,
            out,
        )
    })?;
    Ok(if has_diff && opts.exit_code { 1 } else { 0 })
}

// ---------------------------------------------------------------------------
// `git diff` (porcelain)
// ---------------------------------------------------------------------------

fn resolve_head_tree(repo: &Repo) -> Result<Option<ObjectId>, CliError> {
    match repo.refs().read_head()? {
        Head::Attached { id, .. } | Head::Detached { id } => {
            Ok(Some(peel_to_tree(repo.odb(), &id)?))
        }
        Head::Unborn { .. } => Ok(None),
    }
}

fn resolve_head_commit(repo: &Repo) -> Result<Option<ObjectId>, CliError> {
    match repo.refs().read_head()? {
        Head::Attached { id, .. } | Head::Detached { id } => {
            Ok(Some(peel_to_commit(repo.odb(), &id)?))
        }
        Head::Unborn { .. } => Ok(None),
    }
}

/// Peels `oid` to a commit for `--merge-base`, emitting Git's exact error message on non-commits.
fn peel_commit_for_merge_base(odb: &Odb, oid: &ObjectId) -> Result<ObjectId, CliError> {
    match peel(odb, oid, ObjectKind::Commit)? {
        Some(cid) => Ok(cid),
        None => Err(CliError::fatal("--merge-base only works with commits")),
    }
}

/// Resolves the unique merge base of commits `a` and `b` for `--merge-base`, failing with Git's
/// exact error messages when zero or multiple merge bases exist (`t4068`).
fn resolve_unique_merge_base(odb: &Odb, a: &ObjectId, b: &ObjectId) -> Result<ObjectId, CliError> {
    let bases = merge_base_all(odb, a, b)?;
    match bases.len() {
        0 => Err(CliError::fatal("no merge base found")),
        1 => Ok(bases[0]),
        _ => Err(CliError::fatal("multiple merge bases found")),
    }
}

fn run_diff(global: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let (mut opts, rem) = parse_diff_cli_opts(args)?;
    crate::cmd::line_log::validate_pickaxe_opts(&opts)?;
    let (before_dd, after_dd, had_dd) = split_at_double_dash(&rem);

    // Explicit `--no-index` (works even outside any repository).
    if opts.no_index {
        let mut paths: Vec<String> = before_dd.to_vec();
        paths.extend_from_slice(after_dd);
        return run_diff_no_index(global, opts, &paths, None, false);
    }

    // Attempt repository discovery; if outside a repo and 2 paths given, fall back to `--no-index`.
    let repo = match Repo::discover_optional(global)? {
        Some(r) => r,
        None => {
            let mut paths: Vec<String> = before_dd.to_vec();
            paths.extend_from_slice(after_dd);
            if paths.len() == 2 {
                opts.no_index = true;
                return run_diff_no_index(global, opts, &paths, None, true);
            }
            return Err(CliError::fatal(
                "not a git repository (or any of the parent directories): .git",
            ));
        }
    };

    // Implicit `--no-index` inside a repository: when 2 non-revision path arguments are passed
    // without `--` and at least one path is outside the worktree (or `-`), switch to `--no-index`
    // BEFORE reading `.git/index`!
    if !had_dd && !opts.cached && before_dd.len() == 2 && after_dd.is_empty() {
        let a = &before_dd[0];
        let b = &before_dd[1];
        if split_diff_range(a).is_none()
            && resolve_rev(&repo, a).is_err()
            && resolve_rev(&repo, b).is_err()
        {
            if let Ok(wt) = repo.work_tree() {
                let cwd = repo.cwd();
                let a_out = a == "-" || path_is_outside_worktree(cwd, wt, a);
                let b_out = b == "-" || path_is_outside_worktree(cwd, wt, b);
                if a_out || b_out {
                    opts.no_index = true;
                    return run_diff_no_index(global, opts, before_dd, Some(repo.config()), true);
                }
            }
        }
    }

    opts.apply_config(repo.config(), true)?;
    opts.recursive = true;
    finalize_relative_opt(&mut opts, repo.prefix());

    // Handle `<rev>^!` parent-exclusion shorthand in `before_dd[0]` (`t4038.3`, `t4038.5`):
    // - 0 parents (root): tree-to-worktree diff (same as `git diff <rev>`)
    // - 1 parent: tree-to-tree diff (`<rev>^` -> `<rev>`)
    // - 2+ parents: combined diff of `<rev>` against its parents
    if !before_dd.is_empty() && !opts.cached {
        if let Some(base) = before_dd[0].strip_suffix("^!") {
            if !base.is_empty() {
                match resolve_rev(&repo, base) {
                    Ok(oid) => {
                        let cid = peel_to_commit(repo.odb(), &oid)?;
                        let mut path_args: Vec<String> = before_dd[1..].to_vec();
                        path_args.extend_from_slice(after_dd);
                        let ps = make_cli_pathspec(global, &repo, &path_args)?;
                        let ps_ref = ps.as_ref().map(DiffPathspec::Cli);
                        let obj = repo.odb().read(&cid)?.ok_or_else(|| {
                            CliError::fatal(format!("unable to read commit {}", cid))
                        })?;
                        let (commit_tree, parents) = match Commit::parse(obj.data()) {
                            Ok(c) => (*c.tree(), c.parents().to_vec()),
                            Err(err) => {
                                let lc = crate::cmd::pretty::LenientCommit::parse(obj.data());
                                let tree = lc.tree.ok_or_else(|| CliError::from(err))?;
                                (tree, lc.parents)
                            }
                        };
                        let has_diff = if parents.is_empty() {
                            opts.apply_mnemonic_prefix(repo.config(), "c", "w");
                            let index = repo.index()?;
                            let need_hunks = opts.needs_hunks(true);
                            let (files, mut extra) = collect_tree_to_worktree_diff(
                                &repo,
                                Some(&commit_tree),
                                &index,
                                ps_ref,
                                &opts,
                                need_hunks,
                            )?;
                            attach_external_diff(
                                &repo,
                                &opts,
                                &mut extra,
                                ExternalNewSide::Worktree,
                            );
                            with_output_sink(&opts, |out| {
                                render_diff_files_internal(
                                    &files,
                                    Some(repo.odb()),
                                    Some(repo.config()),
                                    &extra,
                                    &opts,
                                    true,
                                    out,
                                )
                            })?
                        } else if parents.len() == 1 {
                            let p_tree = peel_commit_tree_lenient(repo.odb(), &parents[0])?;
                            with_output_sink(&opts, |out| {
                                render_tree_diff_ps(
                                    &repo,
                                    Some(&p_tree),
                                    Some(&commit_tree),
                                    ps_ref,
                                    &opts,
                                    out,
                                )
                            })?
                        } else {
                            let mut p_trees = Vec::with_capacity(parents.len());
                            for p in &parents {
                                p_trees.push(peel_commit_tree_lenient(repo.odb(), p)?);
                            }
                            let dense = opts.first_parent_or_combined.as_deref() != Some("c");
                            with_output_sink(&opts, |out| {
                                render_combined_diff(
                                    &repo,
                                    &p_trees,
                                    &commit_tree,
                                    ps_ref,
                                    &opts,
                                    dense,
                                    out,
                                )
                            })?
                        };
                        return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
                    }
                    Err(e) if had_dd => return Err(e),
                    Err(_) => {}
                }
            }
        }
    }

    // Separate range expressions, revision arguments, and pathspec arguments before `--`.
    // Crucial: try resolving revisions via ODB/refs FIRST so tree-to-tree diffs NEVER open
    // `.git/index` or stat/read any worktree files!
    let (range_exprs, rev_exprs, path_args) =
        classify_diff_args(&repo, global, before_dd, after_dd, had_dd);

    // Validate and handle `A..B` / `A...B` range expressions (`t4068`).
    if !range_exprs.is_empty() {
        if opts.merge_base {
            return Err(CliError::fatal("--merge-base does not work with ranges"));
        }
        if range_exprs.len() > 1 || !rev_exprs.is_empty() || opts.cached {
            return Err(CliError::usage(
                "usage: git diff [<options>] [<commit>] [--] [<path>...]",
            ));
        }
        let (range_arg, l_str, r_str, symmetric) = range_exprs[0];
        let l_expr = if l_str.is_empty() { "HEAD" } else { l_str };
        let r_expr = if r_str.is_empty() { "HEAD" } else { r_str };

        // Check if both endpoints are blobs (`HEAD:one..HEAD:two`).
        if !symmetric {
            if let (Some(b1), Some(b2)) = (
                resolve_blob_spec(&repo, l_expr)?,
                resolve_blob_spec(&repo, r_expr)?,
            ) {
                return run_blob_diff(&repo, b1, b2, &opts);
            }
        }

        let ps = make_cli_pathspec(global, &repo, &path_args)?;
        let l_oid = resolve_rev(&repo, l_expr)?;
        let r_oid = resolve_rev(&repo, r_expr)?;

        let (old_tree, new_tree) = if symmetric {
            let lc = peel_to_commit(repo.odb(), &l_oid)?;
            let rc = peel_to_commit(repo.odb(), &r_oid)?;
            let bases = merge_base_all(repo.odb(), &lc, &rc)?;
            if bases.is_empty() {
                return Err(CliError::fatal(format!("{}: no merge base", range_arg)));
            }
            if bases.len() > 1 {
                eprintln!(
                    "warning: {}: multiple merge bases, using {}",
                    range_arg,
                    bases[0].to_hex()
                );
            }
            (
                peel_to_tree(repo.odb(), &bases[0])?,
                peel_to_tree(repo.odb(), &rc)?,
            )
        } else {
            (
                peel_to_tree(repo.odb(), &l_oid)?,
                peel_to_tree(repo.odb(), &r_oid)?,
            )
        };

        // Tree-to-tree diff: NEVER opens `.git/index` or touches worktree!
        let has_diff = with_output_sink(&opts, |out| {
            render_tree_diff_ps(
                &repo,
                Some(&old_tree),
                Some(&new_tree),
                ps.as_ref().map(DiffPathspec::Cli),
                &opts,
                out,
            )
        })?;
        return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
    }

    // Validate `--merge-base` commit count (`t4068.9`, `t4068.10`).
    if opts.merge_base {
        let max_revs = if opts.cached { 1 } else { 2 };
        if rev_exprs.is_empty() || rev_exprs.len() > max_revs {
            return Err(CliError::usage(
                "usage: git diff [<options>] [--merge-base] <commit> [<commit>] [--] [<path>...]",
            ));
        }
    }

    // Handle blob-vs-blob and blob-vs-worktree-file (`git diff <blob1> <blob2>`, `git diff HEAD:a b`).
    if rev_exprs.len() == 2 && path_args.is_empty() && !opts.cached {
        if let (Some(b1), Some(b2)) = (
            resolve_blob_spec(&repo, &rev_exprs[0])?,
            resolve_blob_spec(&repo, &rev_exprs[1])?,
        ) {
            return run_blob_diff(&repo, b1, b2, &opts);
        }
    }
    if rev_exprs.len() == 1 && path_args.len() == 1 && !had_dd && !opts.cached {
        if let Some(b1) = resolve_blob_spec(&repo, &rev_exprs[0])? {
            let file_path = &path_args[0];
            if let Some((mode, data)) = read_no_index_single(file_path)? {
                let id = hash_object(ObjectKind::Blob, &data);
                let b2 = BlobSpec {
                    display_path: file_path.as_bytes().to_vec(),
                    mode,
                    id,
                    data,
                    has_path: true,
                };
                return run_blob_diff(&repo, b1, b2, &opts);
            }
        }
    }

    let ps = make_cli_pathspec(global, &repo, &path_args)?;
    let ps_ref = ps.as_ref().map(DiffPathspec::Cli);

    // Case 1: `--cached` / `--staged` -> tree vs index (never touches worktree).
    if opts.cached {
        opts.apply_mnemonic_prefix(repo.config(), "c", "i");
        let tree_id = if opts.merge_base {
            let rev = &rev_exprs[0];
            let oid = resolve_rev(&repo, rev)?;
            let a = peel_commit_for_merge_base(repo.odb(), &oid)?;
            let head = resolve_head_commit(&repo)?.ok_or_else(|| {
                CliError::fatal("HEAD does not point to a valid commit")
            })?;
            let mb = resolve_unique_merge_base(repo.odb(), &a, &head)?;
            Some(peel_to_tree(repo.odb(), &mb)?)
        } else if let Some(rev) = rev_exprs.first() {
            let oid = resolve_rev(&repo, rev)?;
            Some(peel_to_tree(repo.odb(), &oid)?)
        } else {
            resolve_head_tree(&repo)?
        };
        let index = repo.index()?;
        let need_hunks = opts.needs_hunks(true);
        let (files, mut extra) =
            collect_tree_to_index_diff(&repo, tree_id.as_ref(), &index, ps_ref, &opts, need_hunks)?;
        attach_external_diff(&repo, &opts, &mut extra, ExternalNewSide::Odb);
        let has_diff = with_output_sink(&opts, |out| {
            render_diff_files_internal(
                &files,
                Some(repo.odb()),
                Some(repo.config()),
                &extra,
                &opts,
                true,
                out,
            )
        })?;
        return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
    }

    // Case 2: 2 revisions -> tree-to-tree diff (ZERO index open, ZERO worktree reads!).
    if rev_exprs.len() == 2 {
        let oid1 = resolve_rev(&repo, &rev_exprs[0])?;
        let oid2 = resolve_rev(&repo, &rev_exprs[1])?;
        let (old_tree, new_tree) = if opts.merge_base {
            let c1 = peel_commit_for_merge_base(repo.odb(), &oid1)?;
            let c2 = peel_commit_for_merge_base(repo.odb(), &oid2)?;
            let mb = resolve_unique_merge_base(repo.odb(), &c1, &c2)?;
            (
                peel_to_tree(repo.odb(), &mb)?,
                peel_to_tree(repo.odb(), &c2)?,
            )
        } else {
            (
                peel_to_tree(repo.odb(), &oid1)?,
                peel_to_tree(repo.odb(), &oid2)?,
            )
        };
        let has_diff = with_output_sink(&opts, |out| {
            render_tree_diff_ps(&repo, Some(&old_tree), Some(&new_tree), ps_ref, &opts, out)
        })?;
        return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
    }

    // Case 3: 3+ revisions -> combined diff of `rev_exprs[0]` against `rev_exprs[1..]`.
    if rev_exprs.len() >= 3 {
        let res_tree = peel_to_tree(repo.odb(), &resolve_rev(&repo, &rev_exprs[0])?)?;
        let mut p_trees = Vec::with_capacity(rev_exprs.len() - 1);
        for r in &rev_exprs[1..] {
            p_trees.push(peel_to_tree(repo.odb(), &resolve_rev(&repo, r)?)?);
        }
        let dense = opts.first_parent_or_combined.as_deref() != Some("c");
        let has_diff = with_output_sink(&opts, |out| {
            render_combined_diff(&repo, &p_trees, &res_tree, ps_ref, &opts, dense, out)
        })?;
        return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
    }

    // Case 4: 1 revision -> tree-to-worktree diff.
    if rev_exprs.len() == 1 {
        opts.apply_mnemonic_prefix(repo.config(), "c", "w");
        let oid = resolve_rev(&repo, &rev_exprs[0])?;
        let tree_id = if opts.merge_base {
            let c1 = peel_commit_for_merge_base(repo.odb(), &oid)?;
            let head = resolve_head_commit(&repo)?
                .ok_or_else(|| CliError::fatal("HEAD does not point to a valid commit"))?;
            let mb = resolve_unique_merge_base(repo.odb(), &c1, &head)?;
            peel_to_tree(repo.odb(), &mb)?
        } else {
            peel_to_tree(repo.odb(), &oid)?
        };
        let index = repo.index()?;
        let need_hunks = opts.needs_hunks(true);
        let (files, mut extra) = collect_tree_to_worktree_diff(
            &repo,
            Some(&tree_id),
            &index,
            ps_ref,
            &opts,
            need_hunks,
        )?;
        attach_external_diff(&repo, &opts, &mut extra, ExternalNewSide::Worktree);
        let has_diff = with_output_sink(&opts, |out| {
            render_diff_files_internal(
                &files,
                Some(repo.odb()),
                Some(repo.config()),
                &extra,
                &opts,
                true,
                out,
            )
        })?;
        return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
    }

    // Case 5: 0 revisions -> index-to-worktree diff.
    opts.apply_mnemonic_prefix(repo.config(), "i", "w");
    let index = repo.index()?;
    let (show_patch, _) = opts.effective_formats(true);
    let need_hunks = opts.needs_hunks(true);
    let (files, mut extra) =
        collect_index_to_worktree_diff(&repo, &index, ps_ref, &opts, need_hunks)?;
    attach_external_diff(&repo, &opts, &mut extra, ExternalNewSide::Worktree);
    // Porcelain `git diff` renders combined `--cc` diffs for unmerged index entries that have
    // both stage 2 (ours) and stage 3 (theirs) plus a working tree file (`t2030.5`).
    if show_patch && opts.stage_filter.is_none() {
        populate_unmerged_combined_patches(&repo, &index, &files, &opts, &mut extra)?;
    }
    let has_diff = with_output_sink(&opts, |out| {
        render_diff_files_internal(
            &files,
            Some(repo.odb()),
            Some(repo.config()),
            &extra,
            &opts,
            true,
            out,
        )
    })?;
    Ok(if has_diff && opts.exit_code { 1 } else { 0 })
}

// ---------------------------------------------------------------------------
// `git diff-tree` (plumbing)
// ---------------------------------------------------------------------------

fn emit_diff_tree_commit_record(
    repo: &Repo,
    commit_id: &ObjectId,
    diff_buf: &[u8],
    is_combined: bool,
    opts: &DiffCliOpts,
    first: &mut bool,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let emitted_diff: &[u8] = if opts.quiet { &[] } else { diff_buf };
    if let Some(ref fmt) = opts.pretty {
        let obj = repo
            .odb()
            .read(commit_id)?
            .ok_or_else(|| CliError::fatal(format!("unable to read commit {}", commit_id)))?;
        let resolved = crate::cmd::pretty::resolve_pretty_alias_checked(repo.config(), fmt)?;
        let is_builtin = crate::cmd::pretty::is_builtin_pretty_name(&resolved);
        let notes_opt: Option<Option<&str>> = match &opts.notes {
            Some(None) => Some(None),
            Some(Some(r)) if r.is_empty() => None,
            Some(Some(r)) => Some(Some(r.as_str())),
            None => {
                if is_builtin {
                    Some(None)
                } else {
                    None
                }
            }
        };
        let po = PrettyOptions {
            abbrev: opts.abbrev.unwrap_or(7),
            ..PrettyOptions::default()
        };
        let fctx = crate::cmd::pretty::CliFormatContext {
            pretty_opts: &po,
            abbrev_commit: opts.abbrev_commit.unwrap_or(false),
            abbrev_req: opts.abbrev,
            decorations: None,
            decorate_mode: crate::cmd::pretty::DecorateMode::No,
            source_name: None,
            show_source_in_header: false,
            mark: None,
            expand_tabs: None,
            show_parents: false,
            rewritten_parents: None,
            children_map: None,
            notes_opt,
            color_enabled: opts.color,
            explicit_cli_date: false,
            graph_prefix_width: 0,
        };
        let (formatted_bytes, is_tformat) =
            crate::cmd::pretty::format_raw_commit_cli_bytes(repo, obj.data(), commit_id, fmt, &fctx)?;
        let (show_patch, _) = opts.effective_formats(false);
        let stat_sep =
            show_patch && opts.stat && !is_combined && is_builtin && resolved != "oneline";
        if opts.line_prefix.is_empty() {
            crate::cmd::pretty::write_pretty_commit_record_with_sep(
                out,
                &formatted_bytes,
                &resolved,
                is_tformat,
                opts.nul_terminated,
                emitted_diff,
                stat_sep,
                first,
            )?;
        } else {
            let mut hdr_buf = Vec::new();
            let mut first_copy = *first;
            if emitted_diff.is_empty() {
                crate::cmd::pretty::write_pretty_commit_record_with_sep(
                    &mut hdr_buf,
                    &formatted_bytes,
                    &resolved,
                    is_tformat,
                    opts.nul_terminated,
                    &[],
                    stat_sep,
                    &mut first_copy,
                )?;
            } else {
                const SENTINEL: &[u8] = b"\x01";
                crate::cmd::pretty::write_pretty_commit_record_with_sep(
                    &mut hdr_buf,
                    &formatted_bytes,
                    &resolved,
                    is_tformat,
                    opts.nul_terminated,
                    SENTINEL,
                    stat_sep,
                    &mut first_copy,
                )?;
                hdr_buf.pop();
            }
            *first = first_copy;
            if !hdr_buf.is_empty() {
                write_line_prefixed(out, &opts.line_prefix, &hdr_buf)?;
            }
            if !emitted_diff.is_empty() {
                out.write_all(emitted_diff)?;
            }
        }
        return Ok(());
    }

    if !opts.no_commit_id {
        let hex = if opts.abbrev_commit == Some(true) && !opts.no_abbrev {
            abbrev_oid(repo.odb(), repo.config(), commit_id, opts.abbrev)
        } else {
            commit_id.to_hex()
        };
        let term = if opts.nul_terminated { '\0' } else { '\n' };
        let hdr = format!("{}{}", hex, term);
        write_line_prefixed(out, &opts.line_prefix, hdr.as_bytes())?;
    }
    if !emitted_diff.is_empty() {
        out.write_all(emitted_diff)?;
    }
    *first = false;
    Ok(())
}

fn emit_diff_tree_entry(
    repo: &Repo,
    tree_specs: &[String],
    ps: Option<DiffPathspec<'_>>,
    opts: &DiffCliOpts,
    first: &mut bool,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    if tree_specs.is_empty() {
        return Ok(false);
    }
    let odb = repo.odb();

    if tree_specs.len() == 1 {
        let oid = resolve_rev(repo, &tree_specs[0])?;
        let obj = odb
            .read(&oid)?
            .ok_or_else(|| CliError::fatal(format!("unable to read object {}", oid)))?;
        if obj.kind() != ObjectKind::Commit {
            // Single non-commit tree-ish: nothing to diff against.
            return Ok(false);
        }
        // For `-m` on a merge commit, emit one commit header per parent with a diff.
        if let Some(parent_diffs) = render_commit_per_parent_diffs_ps(repo, &oid, ps, opts)? {
            let mut any = false;
            for (_parent_id, has_diff, diff_buf) in parent_diffs {
                if has_diff || opts.always {
                    emit_diff_tree_commit_record(repo, &oid, &diff_buf, false, opts, first, out)?;
                    if has_diff {
                        any = true;
                    }
                }
            }
            return Ok(any);
        }
        let is_merge = match Commit::parse(obj.data()) {
            Ok(c) => c.parents().len() >= 2,
            Err(_) => crate::cmd::pretty::LenientCommit::parse(obj.data()).parents.len() >= 2,
        };
        let is_combined = is_merge
            && matches!(
                opts.first_parent_or_combined.as_deref(),
                Some("c") | Some("cc")
            );
        let mut diff_buf = Vec::new();
        let has_diff = render_commit_diff_ps(repo, &oid, ps, opts, &mut diff_buf)?;
        if has_diff || opts.always {
            emit_diff_tree_commit_record(repo, &oid, &diff_buf, is_combined, opts, first, out)?;
        }
        return Ok(has_diff);
    }

    if tree_specs.len() == 2 {
        let o1 = resolve_rev(repo, &tree_specs[0])?;
        let o2 = resolve_rev(repo, &tree_specs[1])?;
        if opts.stdin {
            let k1 = odb.read(&o1)?.map(|o| o.kind());
            if k1 == Some(ObjectKind::Commit) {
                // `<commit> <parent>` on stdin: diff parent -> commit with commit header.
                let t_parent = peel_to_tree(odb, &o2)?;
                let t_child = peel_to_tree(odb, &o1)?;
                let mut diff_buf = Vec::new();
                let has_diff = render_tree_diff_ps(
                    repo,
                    Some(&t_parent),
                    Some(&t_child),
                    ps,
                    opts,
                    &mut diff_buf,
                )?;
                if has_diff || opts.always {
                    emit_diff_tree_commit_record(repo, &o1, &diff_buf, false, opts, first, out)?;
                }
                return Ok(has_diff);
            }
            // `<tree1> <tree2>` on stdin: print `<tree1> <tree2>\n` header before diff!
            let t1 = peel_to_tree(odb, &o1)?;
            let t2 = peel_to_tree(odb, &o2)?;
            let mut diff_buf = Vec::new();
            let has_diff = render_tree_diff_ps(repo, Some(&t1), Some(&t2), ps, opts, &mut diff_buf)?;
            if has_diff || opts.always {
                let hdr = format!("{} {}\n", o1.to_hex(), o2.to_hex());
                write_line_prefixed(out, &opts.line_prefix, hdr.as_bytes())?;
                if !opts.quiet && !diff_buf.is_empty() {
                    out.write_all(&diff_buf)?;
                }
                *first = false;
            }
            return Ok(has_diff);
        }
        let (t1, t2) = if opts.merge_base {
            let c1 = peel_commit_for_merge_base(odb, &o1)?;
            let c2 = peel_commit_for_merge_base(odb, &o2)?;
            let mb = resolve_unique_merge_base(odb, &c1, &c2)?;
            (peel_to_tree(odb, &mb)?, peel_to_tree(odb, &c2)?)
        } else {
            (peel_to_tree(odb, &o1)?, peel_to_tree(odb, &o2)?)
        };
        return render_tree_diff_ps(repo, Some(&t1), Some(&t2), ps, opts, out);
    }

    // 3+ specs (e.g. from `--stdin` with `<commit> <p1> <p2>`): combined diff!
    let res_oid = resolve_rev(repo, &tree_specs[0])?;
    let res_tree = peel_to_tree(odb, &res_oid)?;
    let mut p_trees = Vec::with_capacity(tree_specs.len() - 1);
    for s in &tree_specs[1..] {
        p_trees.push(peel_to_tree(odb, &resolve_rev(repo, s)?)?);
    }
    let mut diff_buf = Vec::new();
    let dense = opts.first_parent_or_combined.as_deref() != Some("c");
    let has_diff = render_combined_diff(repo, &p_trees, &res_tree, ps, opts, dense, &mut diff_buf)?;
    if has_diff || opts.always {
        emit_diff_tree_commit_record(repo, &res_oid, &diff_buf, true, opts, first, out)?;
    }
    Ok(has_diff)
}

fn run_diff_tree(global: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let (mut opts, rem) = parse_diff_cli_opts(args)?;
    crate::cmd::line_log::validate_pickaxe_opts(&opts)?;
    let repo = Repo::open(global)?;
    opts.apply_config(repo.config(), false)?;
    finalize_relative_opt(&mut opts, repo.prefix());

    // In `diff-tree`, `--cc` implies `-p` when no explicit output format was requested
    // (`t4038.22`, `t4038.26`).
    if opts.first_parent_or_combined.as_deref() == Some("cc")
        && !opts.any_format_explicit
        && !opts.no_patch
    {
        opts.patch = true;
        opts.any_format_explicit = true;
    }

    // In `diff-tree`, `-p`/`--stat`/`--numstat`/`--shortstat`/`--summary`/`--dirstat`/`-c`/`--cc`
    // imply `-r`.
    if opts.patch
        || opts.stat
        || opts.numstat
        || opts.shortstat
        || opts.summary
        || opts.dirstat.is_some()
        || opts.detect_renames.is_some()
        || opts.detect_copies.is_some()
        || opts.break_rewrites.is_some()
        || matches!(
            opts.first_parent_or_combined.as_deref(),
            Some("c") | Some("cc")
        )
    {
        opts.recursive = true;
    }

    let (before_dd, after_dd, had_dd) = split_at_double_dash(&rem);
    let mut tree_specs: Vec<String> = Vec::new();
    let mut path_args: Vec<String> = Vec::new();

    if had_dd {
        tree_specs.extend_from_slice(before_dd);
        path_args.extend_from_slice(after_dd);
    } else if opts.stdin {
        path_args.extend_from_slice(before_dd);
    } else {
        for arg in before_dd {
            if tree_specs.len() < 2 && resolve_rev(&repo, arg).is_ok() {
                tree_specs.push(arg.clone());
            } else {
                path_args.push(arg.clone());
            }
        }
    }

    let ps = make_cli_pathspec(global, &repo, &path_args)?;
    let ps_ref = ps.as_ref().map(DiffPathspec::Cli);

    if opts.stdin {
        let stdin = io::stdin();
        let mut any_diff = false;
        let mut first = true;
        let has_diff = with_output_sink(&opts, |out| {
            for line in stdin.lock().lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let toks: Vec<String> = trimmed.split_whitespace().map(String::from).collect();
                if emit_diff_tree_entry(&repo, &toks, ps_ref, &opts, &mut first, out)? {
                    any_diff = true;
                }
            }
            Ok(any_diff)
        })?;
        return Ok(if has_diff && opts.exit_code { 1 } else { 0 });
    }

    if tree_specs.is_empty() {
        return Err(CliError::usage(
            "usage: git diff-tree [--stdin] [-m] [-s] [-v] [--no-commit-id] [--pretty] [-t] [-r] [-c | --cc] [--root] <tree-ish> [<tree-ish>] [<path>...]",
        ));
    }

    if opts.merge_base && tree_specs.len() != 2 {
        return Err(CliError::fatal("--merge-base only works with two commits"));
    }

    let mut first = true;
    let has_diff = with_output_sink(&opts, |out| {
        emit_diff_tree_entry(&repo, &tree_specs, ps_ref, &opts, &mut first, out)
    })?;
    Ok(if has_diff && opts.exit_code { 1 } else { 0 })
}

// ---------------------------------------------------------------------------
// `git diff-index` (plumbing)
// ---------------------------------------------------------------------------

fn run_diff_index(global: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let (mut opts, rem) = parse_diff_cli_opts(args)?;
    crate::cmd::line_log::validate_pickaxe_opts(&opts)?;
    let repo = Repo::open(global)?;
    opts.apply_config(repo.config(), false)?;
    opts.recursive = true;
    opts.match_missing = opts.flag_m;
    finalize_relative_opt(&mut opts, repo.prefix());

    let (before_dd, after_dd, had_dd) = split_at_double_dash(&rem);
    let tree_expr = before_dd.first().ok_or_else(|| {
        CliError::usage("usage: git diff-index [-m] [--cached] [<common-diff-options>] <tree-ish> [<path>...]")
    })?;

    let mut path_args: Vec<String> = before_dd[1..].to_vec();
    if had_dd {
        path_args.extend_from_slice(after_dd);
    }

    let index = repo.index()?;
    let oid = resolve_rev_with_index(&repo, Some(&index), tree_expr)?;
    let tree_id = if opts.merge_base {
        let c1 = peel_commit_for_merge_base(repo.odb(), &oid)?;
        let head = resolve_head_commit(&repo)?
            .ok_or_else(|| CliError::fatal("HEAD does not point to a valid commit"))?;
        let mb = resolve_unique_merge_base(repo.odb(), &c1, &head)?;
        peel_to_tree(repo.odb(), &mb)?
    } else {
        peel_to_tree(repo.odb(), &oid)?
    };
    let ps = make_cli_pathspec(global, &repo, &path_args)?;
    let ps_ref = ps.as_ref().map(DiffPathspec::Cli);

    let need_hunks = opts.needs_hunks(false);

    let (files, mut extra) = if opts.cached {
        collect_tree_to_index_diff(&repo, Some(&tree_id), &index, ps_ref, &opts, need_hunks)?
    } else {
        collect_tree_to_worktree_diff(&repo, Some(&tree_id), &index, ps_ref, &opts, need_hunks)?
    };
    attach_external_diff(
        &repo,
        &opts,
        &mut extra,
        if opts.cached {
            ExternalNewSide::Odb
        } else {
            ExternalNewSide::Worktree
        },
    );

    let has_diff = with_output_sink(&opts, |out| {
        render_diff_files_internal(
            &files,
            Some(repo.odb()),
            Some(repo.config()),
            &extra,
            &opts,
            false,
            out,
        )
    })?;
    Ok(if has_diff && opts.exit_code { 1 } else { 0 })
}

// ---------------------------------------------------------------------------
// `git diff-files` (plumbing)
// ---------------------------------------------------------------------------

fn run_diff_files(global: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let (mut opts, rem) = parse_diff_cli_opts(args)?;
    crate::cmd::line_log::validate_pickaxe_opts(&opts)?;
    let repo = Repo::open(global)?;
    opts.apply_config(repo.config(), false)?;
    opts.recursive = true;
    finalize_relative_opt(&mut opts, repo.prefix());

    let (before_dd, after_dd, had_dd) = split_at_double_dash(&rem);
    let mut path_args: Vec<String> = before_dd.to_vec();
    if had_dd {
        path_args.extend_from_slice(after_dd);
    }

    let index = repo.index()?;
    let ps = make_cli_pathspec(global, &repo, &path_args)?;
    let ps_ref = ps.as_ref().map(DiffPathspec::Cli);

    let need_hunks = opts.needs_hunks(false);

    let (files, mut extra) =
        collect_index_to_worktree_diff(&repo, &index, ps_ref, &opts, need_hunks)?;
    attach_external_diff(&repo, &opts, &mut extra, ExternalNewSide::Worktree);

    let has_diff = with_output_sink(&opts, |out| {
        render_diff_files_internal(
            &files,
            Some(repo.odb()),
            Some(repo.config()),
            &extra,
            &opts,
            false,
            out,
        )
    })?;
    Ok(if has_diff && opts.exit_code { 1 } else { 0 })
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Dispatches diff family subcommands (`diff`, `diff-tree`, `diff-index`, `diff-files`).
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "diff" => run_diff(opts, args),
        "diff-tree" => run_diff_tree(opts, args),
        "diff-index" => run_diff_index(opts, args),
        "diff-files" => run_diff_files(opts, args),
        other => Err(CliError::usage(format!("unknown diff command '{}'", other))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::diff_collect::read_worktree_entry;
    use rgit_index_worktree::{EntryFlags, Index, IndexEntry, IndexWriteOptions, StatData};
    use rgit_object::{Signature, Tag, Timestamp};
    use rgit_revwalk_diff::{
        diff_trees_with_rename_options, DiffAlgorithm, DiffOptions, RenameOptions,
    };
    use std::env;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        root: PathBuf,
    }

    impl TestRepo {
        fn new(tag: &str) -> Self {
            let n = TEST_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
            let root = env::temp_dir().join(format!(
                "rgit-cli-diff-test-{}-{}-{}",
                std::process::id(),
                tag,
                n
            ));
            let _ = fs::remove_dir_all(&root);
            let gd = root.join(".git");
            fs::create_dir_all(gd.join("objects")).unwrap();
            fs::create_dir_all(gd.join("refs/heads")).unwrap();
            fs::create_dir_all(gd.join("refs/tags")).unwrap();
            fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
            fs::write(
                gd.join("config"),
                "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tfilemode = true\n",
            )
            .unwrap();
            TestRepo { root }
        }

        fn git_dir(&self) -> PathBuf {
            self.root.join(".git")
        }

        fn global_opts(&self) -> GlobalOpts {
            GlobalOpts {
                git_dir: Some(self.git_dir()),
                work_tree: Some(self.root.clone()),
                ..GlobalOpts::default()
            }
        }

        fn open_odb(&self) -> Odb {
            Odb::open(self.git_dir().join("objects")).unwrap()
        }

        fn write_worktree(&self, rel: &str, content: &[u8]) {
            let full = self.root.join(rel);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&full, content).unwrap();
        }

        fn write_index_entries(&self, files: &[(&str, u32, &[u8])]) -> ObjectId {
            let odb = self.open_odb();
            let mut idx = Index::new();
            for &(path, mode, content) in files {
                let id = odb.write(ObjectKind::Blob, content).unwrap();
                let full = self.root.join(path);
                let stat = fs::symlink_metadata(&full)
                    .map(|m| StatData::from_metadata(&m))
                    .unwrap_or_default();
                idx.insert(IndexEntry::new(
                    stat,
                    mode,
                    id,
                    0,
                    path.as_bytes(),
                    EntryFlags::default(),
                ));
            }
            let tree_id = idx.write_tree(&odb).unwrap();
            idx.write(&self.git_dir().join("index"), &IndexWriteOptions::default())
                .unwrap();
            tree_id
        }

        fn commit_files(
            &self,
            files: &[(&str, u32, &[u8])],
            parents: Vec<ObjectId>,
            msg: &str,
            branch: Option<&str>,
        ) -> (ObjectId, ObjectId) {
            for &(path, mode, content) in files {
                self.write_worktree(path, content);
                if mode == 0o100755 {
                    let _ = fs::set_permissions(
                        self.root.join(path),
                        fs::Permissions::from_mode(0o755),
                    );
                }
            }
            let tree_id = self.write_index_entries(files);
            let odb = self.open_odb();
            let sig = Signature::new("Test User", "test@example.com", Timestamp::new(1700000000, 0));
            let commit = Commit::new(tree_id, parents, sig.clone(), sig, vec![], msg);
            let commit_id = odb
                .write(ObjectKind::Commit, &commit.serialize())
                .unwrap();
            if let Some(br) = branch {
                let ref_path = self.git_dir().join("refs/heads").join(br);
                if let Some(p) = ref_path.parent() {
                    fs::create_dir_all(p).unwrap();
                }
                fs::write(ref_path, format!("{}\n", commit_id.to_hex())).unwrap();
            }
            (commit_id, tree_id)
        }

        fn create_annotated_tag(&self, name: &str, target: ObjectId) -> ObjectId {
            let odb = self.open_odb();
            let sig = Signature::new("Tagger", "tag@example.com", Timestamp::new(1700000100, 0));
            let tag = Tag::new(target, ObjectKind::Commit, name, Some(sig), format!("tag {}\n", name));
            let tag_id = odb.write(ObjectKind::Tag, &tag.serialize()).unwrap();
            fs::write(
                self.git_dir().join("refs/tags").join(name),
                format!("{}\n", tag_id.to_hex()),
            )
            .unwrap();
            tag_id
        }

        fn run_cmd(&self, cmd: &str, args: &[&str]) -> Result<(i32, String), CliError> {
            let n = TEST_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
            let out_file = env::temp_dir().join(format!(
                "rgit-cli-diff-out-{}-{}.txt",
                std::process::id(),
                n
            ));
            let mut full_args: Vec<String> = vec![format!("--output={}", out_file.display())];
            full_args.extend(args.iter().map(|s| s.to_string()));
            let res = run(&self.global_opts(), cmd, &full_args);
            let text = fs::read_to_string(&out_file).unwrap_or_default();
            let _ = fs::remove_file(&out_file);
            res.map(|code| (code, text))
        }
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parse_diff_cli_opts_covers_all_flags() {
        let args = svec(&[
            "--cached",
            "--no-index",
            "-p",
            "--raw",
            "--stat=100,60,5",
            "--shortstat",
            "--numstat",
            "--dirstat=files,cumulative,5",
            "--summary",
            "--name-only",
            "--name-status",
            "--check",
            "--exit-code",
            "--quiet",
            "-U7",
            "--inter-hunk-context=4",
            "-W",
            "-M75%",
            "-C80%",
            "--find-copies-harder",
            "-B40%/70%",
            "--patience",
            "--anchored=fn main()",
            "-w",
            "-b",
            "--ignore-space-at-eol",
            "--ignore-blank-lines",
            "--ignore-cr-at-eol",
            "--word-diff=porcelain",
            "--binary",
            "--full-index",
            "--abbrev=12",
            "--relative=sub",
            "--src-prefix=old/",
            "--dst-prefix=new/",
            "-R",
            "-z",
            "--diff-filter=AMR",
            "-Sneedle",
            "-Gpattern",
            "-Oorder.txt",
            "-r",
            "-t",
            "--cc",
            "--combined-all-paths",
            "--remerge-diff",
            "--merge-base",
            "--indent-heuristic",
            "--ws-error-highlight=all",
            "--root",
            "--no-commit-id",
            "--always",
            "--stdin",
            "HEAD",
            "--",
            "a.txt",
        ]);
        let (opts, rem) = parse_diff_cli_opts(&args).expect("parse all flags");
        assert!(opts.cached);
        assert!(opts.no_index);
        assert!(opts.patch);
        assert!(opts.raw);
        assert!(opts.stat);
        assert_eq!(opts.stat_opts.width, Some(100));
        assert_eq!(opts.stat_opts.name_width, Some(60));
        assert_eq!(opts.stat_opts.count, Some(5));
        assert!(opts.shortstat);
        assert!(opts.numstat);
        assert!(opts.dirstat.is_some());
        assert!(opts.summary);
        assert!(opts.name_only);
        assert!(opts.name_status);
        assert!(opts.check);
        assert!(opts.exit_code);
        assert!(opts.quiet);
        assert_eq!(opts.context, 7);
        assert_eq!(opts.inter_hunk_context, 4);
        assert!(opts.function_context);
        assert_eq!(opts.detect_renames, Some(75));
        assert_eq!(opts.detect_copies, Some(80));
        assert!(opts.find_copies_harder);
        let br = opts.break_rewrites.expect("break rewrites");
        assert_eq!(br.merge_threshold, 40);
        assert_eq!(br.break_threshold, 70);
        assert_eq!(opts.algorithm, DiffAlgorithm::Patience);
        assert_eq!(opts.anchored, vec!["fn main()".to_string()]);
        assert!(opts.ignore_all_space);
        assert!(opts.ignore_space_change);
        assert!(opts.ignore_space_at_eol);
        assert!(opts.ignore_blank_lines);
        assert!(opts.ignore_cr_at_eol);
        assert_eq!(opts.word_diff, Some(WordDiffMode::Porcelain));
        assert!(opts.binary);
        assert!(opts.full_index);
        assert_eq!(opts.abbrev, Some(12));
        assert_eq!(opts.relative, Some(Some("sub".to_string())));
        assert_eq!(opts.src_prefix, "old/");
        assert_eq!(opts.dst_prefix, "new/");
        assert!(opts.reverse);
        assert!(opts.nul_terminated);
        assert_eq!(opts.diff_filter.as_deref(), Some("AMR"));
        assert_eq!(opts.pickaxe_s.as_deref(), Some("needle"));
        assert_eq!(opts.pickaxe_g.as_deref(), Some("pattern"));
        assert_eq!(opts.order_file.as_deref(), Some("order.txt"));
        assert!(opts.recursive);
        assert!(opts.show_trees);
        assert_eq!(opts.first_parent_or_combined.as_deref(), Some("cc"));
        assert!(opts.combined_all_paths);
        assert_eq!(opts.remerge_diff, Some(true));
        assert!(opts.merge_base);
        assert!(opts.indent_heuristic);
        assert_eq!(opts.ws_error_highlight.as_deref(), Some("all"));
        assert!(opts.root);
        assert!(opts.no_commit_id);
        assert!(opts.always);
        assert!(opts.stdin);
        assert_eq!(rem, svec(&["HEAD", "--", "a.txt"]));

        // Verify alternative algorithms and --no-patch / --no-prefix / --no-abbrev / --staged
        let (o2, _) = parse_diff_cli_opts(&svec(&[
            "--staged",
            "-s",
            "--no-prefix",
            "--no-abbrev",
            "--histogram",
        ]))
        .unwrap();
        assert!(o2.cached);
        assert!(o2.no_patch);
        assert_eq!(o2.src_prefix, "");
        assert_eq!(o2.dst_prefix, "");
        assert!(o2.no_abbrev);
        assert_eq!(o2.algorithm, DiffAlgorithm::Histogram);

        let (o3, _) = parse_diff_cli_opts(&svec(&["--diff-algorithm=minimal"])).unwrap();
        assert_eq!(o3.algorithm, DiffAlgorithm::Minimal);
        let (o4, _) = parse_diff_cli_opts(&svec(&["--diff-algorithm=myers"])).unwrap();
        assert_eq!(o4.algorithm, DiffAlgorithm::Myers);

        // Reject unknown option
        assert!(parse_diff_cli_opts(&svec(&["--totally-bogus-diff-flag"])).is_err());

        // Verify invalid config values are rejected
        let cfg = Config::parse("[diff]\n\tinterHunkContext = -1\n").unwrap();
        let mut o5 = DiffCliOpts::default();
        assert!(o5.apply_config(&cfg, true).is_err());
    }

    #[test]
    fn diff_worktree_cached_formats_and_exit_codes() {
        let repo = TestRepo::new("worktree_cached");
        let _ = repo.commit_files(
            &[
                ("a.txt", 0o100644, b"line1\nline2\nline3\n"),
                ("b.txt", 0o100644, b"keep\n"),
            ],
            vec![],
            "initial\n",
            Some("main"),
        );

        // Clean repo: --exit-code and --quiet return 0 with empty output
        let (code, out) = repo.run_cmd("diff", &["--exit-code"]).unwrap();
        assert_eq!(code, 0);
        assert!(out.is_empty());
        let (code, out) = repo.run_cmd("diff", &["--quiet"]).unwrap();
        assert_eq!(code, 0);
        assert!(out.is_empty());

        // Modify worktree only
        repo.write_worktree("a.txt", b"line1\nLINE2\nline3\nline4\n");
        let (code, out) = repo.run_cmd("diff", &["--exit-code"]).unwrap();
        assert_eq!(code, 1);
        assert!(out.contains("diff --git a/a.txt b/a.txt"));
        assert!(out.contains("-line2\n+LINE2\n"));
        assert!(out.contains("+line4\n"));

        // --quiet returns 1 with empty output
        let (code, out) = repo.run_cmd("diff", &["--quiet"]).unwrap();
        assert_eq!(code, 1);
        assert!(out.is_empty());

        // Format flags: --stat, --shortstat, --numstat, --name-only, --name-status, --raw, -s, -z
        let (_, stat_out) = repo.run_cmd("diff", &["--stat"]).unwrap();
        assert!(stat_out.contains("a.txt | 3 ++-"));
        let (_, short_out) = repo.run_cmd("diff", &["--shortstat"]).unwrap();
        assert_eq!(short_out.trim(), "1 file changed, 2 insertions(+), 1 deletion(-)");
        let (_, num_out) = repo.run_cmd("diff", &["--numstat"]).unwrap();
        assert_eq!(num_out, "2\t1\ta.txt\n");
        let (_, no_out) = repo.run_cmd("diff", &["--name-only"]).unwrap();
        assert_eq!(no_out, "a.txt\n");
        let (_, ns_out) = repo.run_cmd("diff", &["--name-status"]).unwrap();
        assert_eq!(ns_out, "M\ta.txt\n");
        let (_, raw_out) = repo.run_cmd("diff", &["--raw"]).unwrap();
        assert!(raw_out.starts_with(":100644 100644 "));
        assert!(raw_out.ends_with(" M\ta.txt\n"));
        let (_, nopatch_out) = repo.run_cmd("diff", &["-s"]).unwrap();
        assert!(nopatch_out.is_empty());
        let (_, z_out) = repo.run_cmd("diff", &["--name-only", "-z"]).unwrap();
        assert_eq!(z_out, "a.txt\0");

        // --no-prefix, --src-prefix, --dst-prefix, --full-index, -R
        let (_, np_out) = repo.run_cmd("diff", &["--no-prefix"]).unwrap();
        assert!(np_out.contains("diff --git a.txt a.txt"));
        let (_, sp_out) = repo
            .run_cmd("diff", &["--src-prefix=SRC/", "--dst-prefix=DST/"])
            .unwrap();
        assert!(sp_out.contains("diff --git SRC/a.txt DST/a.txt"));
        let (_, rev_out) = repo.run_cmd("diff", &["-R"]).unwrap();
        assert!(rev_out.contains("-LINE2\n+line2\n"));
        assert!(rev_out.contains("-line4\n"));

        // Stage change into index and verify --cached / --staged
        repo.write_index_entries(&[
            ("a.txt", 0o100644, b"line1\nLINE2\nline3\nline4\n"),
            ("b.txt", 0o100644, b"keep\n"),
            ("c.txt", 0o100755, b"#!/bin/sh\necho hi\n"),
        ]);
        let (_, cached_out) = repo.run_cmd("diff", &["--cached", "--name-status"]).unwrap();
        assert_eq!(cached_out, "M\ta.txt\nA\tc.txt\n");
        let (_, summary_out) = repo.run_cmd("diff", &["--staged", "--summary"]).unwrap();
        assert!(summary_out.contains("create mode 100755 c.txt"));
        let (_, full_idx) = repo.run_cmd("diff", &["--cached", "--full-index", "--", "a.txt"]).unwrap();
        assert!(full_idx.contains("index "));
        let idx_line = full_idx.lines().find(|l| l.starts_with("index ")).unwrap();
        let hashes = idx_line.split_whitespace().nth(1).unwrap();
        let (h1, h2) = hashes.split_once("..").unwrap();
        assert_eq!(h1.len(), 40);
        assert_eq!(h2.len(), 40);
    }

    #[test]
    fn diff_symmetric_range_merge_base_and_algorithms() {
        let repo = TestRepo::new("ranges_algos");
        let (base_id, _) = repo.commit_files(
            &[
                ("common.txt", 0o100644, b"alpha\nbeta\ngamma\n"),
                ("shared.txt", 0o100644, b"1\n2\n3\n"),
            ],
            vec![],
            "base\n",
            Some("main"),
        );
        let (left_id, _) = repo.commit_files(
            &[
                ("common.txt", 0o100644, b"alpha\nbeta-left\ngamma\n"),
                ("shared.txt", 0o100644, b"1\n2\n3\n"),
                ("left.txt", 0o100644, b"from left\n"),
            ],
            vec![base_id],
            "left\n",
            Some("left"),
        );
        let (right_id, _) = repo.commit_files(
            &[
                ("common.txt", 0o100644, b"alpha\nbeta\ngamma\n"),
                ("shared.txt", 0o100644, b"1\n2\n3-right\n"),
                ("right.txt", 0o100644, b"from right\n"),
            ],
            vec![base_id],
            "right\n",
            Some("right"),
        );

        // Symmetric range left...right diffs merge-base(left, right) against right
        let (_, sym_out) = repo
            .run_cmd("diff", &["--name-status", &format!("{}...{}", left_id.to_hex(), right_id.to_hex())])
            .unwrap();
        assert_eq!(sym_out, "A\tright.txt\nM\tshared.txt\n");

        // --merge-base left right produces identical merge-base-to-right diff
        let (_, mb_out) = repo
            .run_cmd("diff", &["--merge-base", "--name-status", "left", "right"])
            .unwrap();
        assert_eq!(mb_out, sym_out);

        // Two-dot range left..right diffs left tree directly against right tree
        let (_, dot2_out) = repo
            .run_cmd("diff", &["--name-status", "left..right"])
            .unwrap();
        assert!(dot2_out.contains("M\tcommon.txt"));
        assert!(dot2_out.contains("D\tleft.txt"));
        assert!(dot2_out.contains("A\tright.txt"));
        assert!(dot2_out.contains("M\tshared.txt"));

        // Verify all diff algorithms and --anchored produce valid patches
        for algo_flag in &["--myers", "--patience", "--histogram", "--minimal"] {
            let (_, patch) = repo
                .run_cmd("diff", &[algo_flag, "--anchored=alpha", "left", "right", "--", "common.txt"])
                .unwrap();
            assert!(patch.contains("-beta-left\n+beta\n"), "failed for {}", algo_flag);
        }
    }

    #[test]
    fn diff_renames_copies_break_pickaxe_orderfile_and_filter() {
        let repo = TestRepo::new("rename_pickaxe_order");
        let original = b"line01\nline02\nline03\nline04\nline05\nline06\nline07\nline08\nline09\nline10\n";
        let renamed_mod = b"line01\nline02\nline03\nline04\nline05\nline06\nline07\nline08\nline09\nline10-mod\n";
        let copy_src = b"copy01\ncopy02\ncopy03\ncopy04\ncopy05\ncopy06\ncopy07\ncopy08\ncopy09\ncopy10\n";
        let (c1, _) = repo.commit_files(
            &[
                ("a_old.txt", 0o100644, original),
                ("b_keep.txt", 0o100644, copy_src),
                ("z_rewrite.txt", 0o100644, b"old1\nold2\nold3\nold4\nold5\n"),
            ],
            vec![],
            "c1\n",
            Some("main"),
        );
        let (c2, _) = repo.commit_files(
            &[
                ("a_new.txt", 0o100644, renamed_mod),
                ("b_keep.txt", 0o100644, copy_src),
                ("b_copy.txt", 0o100644, copy_src),
                ("z_rewrite.txt", 0o100644, b"completely\ndifferent\ncontents\nwith\nNEEDLE_TOKEN\n"),
            ],
            vec![c1],
            "c2\n",
            Some("main"),
        );

        let h1 = c1.to_hex();
        let h2 = c2.to_hex();

        // -M detects rename a_old.txt -> a_new.txt
        let (_, m_out) = repo.run_cmd("diff", &["-M", "--name-status", &h1, &h2]).unwrap();
        assert!(m_out.contains("R") && m_out.contains("a_old.txt\ta_new.txt"));

        // -C --find-copies-harder detects copy b_keep.txt -> b_copy.txt
        let (_, c_out) = repo
            .run_cmd("diff", &["-C", "--find-copies-harder", "--name-status", &h1, &h2])
            .unwrap();
        assert!(c_out.contains("C100\tb_keep.txt\tb_copy.txt"), "got: {}", c_out);

        // -B breaks complete rewrite in z_rewrite.txt
        let (_, b_out) = repo.run_cmd("diff", &["-B", "--raw", &h1, &h2]).unwrap();
        assert!(b_out.contains("z_rewrite.txt"));

        // --diff-filter=A shows only added files (with --no-renames)
        let (_, df_out) = repo
            .run_cmd("diff", &["--no-renames", "--diff-filter=A", "--name-only", &h1, &h2])
            .unwrap();
        assert_eq!(df_out, "a_new.txt\nb_copy.txt\n");

        // -S and -G pickaxe filtering
        let (_, s_out) = repo
            .run_cmd("diff", &["-SNEEDLE_TOKEN", "--name-only", &h1, &h2])
            .unwrap();
        assert_eq!(s_out, "z_rewrite.txt\n");
        let (_, g_out) = repo
            .run_cmd("diff", &["-Gline10-mod", "--name-only", &h1, &h2])
            .unwrap();
        assert_eq!(g_out, "a_new.txt\n");

        // -O orderfile puts z_rewrite.txt before a_new.txt
        let order_path = repo.root.join("orderfile.txt");
        fs::write(&order_path, "z_*\na_*\n").unwrap();
        let (_, o_out) = repo
            .run_cmd(
                "diff",
                &[
                    "--no-renames",
                    &format!("-O{}", order_path.display()),
                    "--name-only",
                    &h1,
                    &h2,
                ],
            )
            .unwrap();
        let lines: Vec<&str> = o_out.lines().collect();
        assert_eq!(lines[0], "z_rewrite.txt");
        assert!(lines.iter().position(|&l| l == "z_rewrite.txt") < lines.iter().position(|&l| l == "a_new.txt"));
    }

    #[test]
    fn diff_word_diff_binary_whitespace_check_and_dirstat() {
        let repo = TestRepo::new("word_bin_check");
        let (c1, _) = repo.commit_files(
            &[
                ("sub/words.txt", 0o100644, b"the quick brown fox\n"),
                ("sub/bin.dat", 0o100644, &[0, 1, 2, 3, 4]),
                ("ws.txt", 0o100644, b"hello world\n\nfoo\n"),
            ],
            vec![],
            "v1\n",
            Some("main"),
        );
        let (c2, _) = repo.commit_files(
            &[
                ("sub/words.txt", 0o100644, b"the slow brown fox\n"),
                ("sub/bin.dat", 0o100644, &[0, 1, 9, 3, 4, 5]),
                ("ws.txt", 0o100644, b"hello   world  \n\n\nfoo\r\n"),
            ],
            vec![c1],
            "v2\n",
            Some("main"),
        );

        let h1 = c1.to_hex();
        let h2 = c2.to_hex();

        // --word-diff=plain and --word-diff=porcelain
        let (_, wd_plain) = repo
            .run_cmd("diff", &["--word-diff=plain", &h1, &h2, "--", "sub/words.txt"])
            .unwrap();
        assert!(wd_plain.contains("[-quick-]{+slow+}"), "got: {}", wd_plain);
        let (_, wd_porc) = repo
            .run_cmd("diff", &["--word-diff=porcelain", &h1, &h2, "--", "sub/words.txt"])
            .unwrap();
        assert!(wd_porc.contains("-quick\n+slow\n"), "got: {}", wd_porc);

        // --binary emits GIT binary patch
        let (_, bin_out) = repo
            .run_cmd("diff", &["--binary", &h1, &h2, "--", "sub/bin.dat"])
            .unwrap();
        assert!(bin_out.contains("GIT binary patch"), "got: {}", bin_out);

        // Whitespace ignoring flags (-w, -b, --ignore-space-at-eol, --ignore-blank-lines, --ignore-cr-at-eol)
        let (_, w_out) = repo
            .run_cmd("diff", &["-w", "--ignore-blank-lines", &h1, &h2, "--", "ws.txt"])
            .unwrap();
        assert!(w_out.is_empty(), "expected empty with -w --ignore-blank-lines, got: {}", w_out);

        // --check detects trailing whitespace and exits with code 2
        repo.write_worktree("ws.txt", b"hello world   \n\nfoo\n\n");
        let check_err = repo.run_cmd("diff", &["--check"]).unwrap_err();
        assert_eq!(check_err.code, 2);

        // --dirstat reports sub/
        let (_, ds_out) = repo.run_cmd("diff", &["--dirstat=files", &h1, &h2]).unwrap();
        assert!(ds_out.contains("sub/"), "got: {}", ds_out);

        // --relative=sub strips sub/ prefix and filters out ws.txt
        let (_, rel_out) = repo
            .run_cmd("diff", &["--relative=sub", "--name-only", &h1, &h2])
            .unwrap();
        assert_eq!(rel_out, "bin.dat\nwords.txt\n");
    }

    #[test]
    fn diff_no_index_files_and_directories() {
        let n = TEST_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let tmp = env::temp_dir().join(format!("rgit-diff-no-index-{}-{}", std::process::id(), n));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("d1")).unwrap();
        fs::create_dir_all(tmp.join("d2")).unwrap();
        let f1 = tmp.join("d1/hello.txt");
        let f2 = tmp.join("d2/hello.txt");
        fs::write(&f1, "one\ntwo\n").unwrap();
        fs::write(&f2, "one\nTHREE\n").unwrap();
        fs::write(tmp.join("d2/extra.txt"), "added\n").unwrap();

        let out_file = tmp.join("out.diff");
        let opts = GlobalOpts::default();

        // Explicit --no-index file vs file returns exit code 1 when different
        let code = run(
            &opts,
            "diff",
            &[
                format!("--output={}", out_file.display()),
                "--no-index".into(),
                f1.display().to_string(),
                f2.display().to_string(),
            ],
        )
        .unwrap();
        assert_eq!(code, 1);
        let patch = fs::read_to_string(&out_file).unwrap();
        assert!(patch.contains("-two\n+THREE\n"), "got: {}", patch);

        // Identical files return exit code 0
        let code_eq = run(
            &opts,
            "diff",
            &[
                format!("--output={}", out_file.display()),
                "--no-index".into(),
                f1.display().to_string(),
                f1.display().to_string(),
            ],
        )
        .unwrap();
        assert_eq!(code_eq, 0);

        // Directory vs directory recursive diff
        let code_dir = run(
            &opts,
            "diff",
            &[
                format!("--output={}", out_file.display()),
                "--no-index".into(),
                "--name-status".into(),
                tmp.join("d1").display().to_string(),
                tmp.join("d2").display().to_string(),
            ],
        )
        .unwrap();
        assert_eq!(code_dir, 1);
        let dir_out = fs::read_to_string(&out_file).unwrap();
        assert!(dir_out.contains("extra.txt"));
        assert!(dir_out.contains("hello.txt"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn diff_tree_non_recursive_recursive_root_and_combined_merge() {
        let repo = TestRepo::new("diff_tree");
        let (root_c, _) = repo.commit_files(
            &[
                ("top.txt", 0o100644, b"a\nb\nc\n"),
                ("dir/nested.txt", 0o100644, b"n1\n"),
            ],
            vec![],
            "root\n",
            Some("main"),
        );
        let (c_left, _) = repo.commit_files(
            &[
                ("top.txt", 0o100644, b"a-left\nb\nc\n"),
                ("dir/nested.txt", 0o100644, b"n1\n"),
            ],
            vec![root_c],
            "left\n",
            Some("left"),
        );
        let (c_right, _) = repo.commit_files(
            &[
                ("top.txt", 0o100644, b"a\nb\nc-right\n"),
                ("dir/nested.txt", 0o100644, b"n2\n"),
            ],
            vec![root_c],
            "right\n",
            Some("right"),
        );
        let (c_merge, _) = repo.commit_files(
            &[
                ("top.txt", 0o100644, b"a-left\nb-evil\nc-right\n"),
                ("dir/nested.txt", 0o100644, b"n2\n"),
            ],
            vec![c_left, c_right],
            "merge\n",
            Some("main"),
        );

        // Non-recursive default shows `dir` as tree 040000
        let (_, non_rec) = repo
            .run_cmd("diff-tree", &[&root_c.to_hex(), &c_right.to_hex()])
            .unwrap();
        assert!(non_rec.contains("040000 040000 ") && non_rec.contains("\tdir\n"), "got: {}", non_rec);
        assert!(!non_rec.contains("dir/nested.txt"));

        // -r recurses into dir/nested.txt, -t includes both dir and dir/nested.txt
        let (_, rec) = repo
            .run_cmd("diff-tree", &["-r", &root_c.to_hex(), &c_right.to_hex()])
            .unwrap();
        assert!(rec.contains("dir/nested.txt"));
        assert!(!rec.contains("\tdir\n"));

        let (_, with_t) = repo
            .run_cmd("diff-tree", &["-t", &root_c.to_hex(), &c_right.to_hex()])
            .unwrap();
        assert!(with_t.contains("\tdir\n") && with_t.contains("dir/nested.txt"));

        // Root commit with --root and --no-commit-id
        let (_, root_empty) = repo.run_cmd("diff-tree", &[&root_c.to_hex()]).unwrap();
        assert!(root_empty.is_empty());
        let (_, root_always) = repo
            .run_cmd("diff-tree", &["--always", &root_c.to_hex()])
            .unwrap();
        assert_eq!(root_always.trim(), root_c.to_hex());
        let (_, root_shown) = repo
            .run_cmd("diff-tree", &["--root", "--no-commit-id", "-r", "--name-only", &root_c.to_hex()])
            .unwrap();
        assert_eq!(root_shown, "dir/nested.txt\ntop.txt\n");

        // Merge commit with -c (raw & -p), --cc -p --combined-all-paths, and --remerge-diff -p
        let (_, comb_raw) = repo
            .run_cmd("diff-tree", &["-c", "--no-commit-id", &c_merge.to_hex()])
            .unwrap();
        assert!(comb_raw.starts_with("::100644 100644 100644 "), "got: {}", comb_raw);
        assert!(comb_raw.ends_with(" MM\ttop.txt\n"), "got: {}", comb_raw);

        let (_, comb_c) = repo
            .run_cmd("diff-tree", &["-c", "-p", "--no-commit-id", &c_merge.to_hex()])
            .unwrap();
        assert!(comb_c.contains("diff --combined top.txt"), "got: {}", comb_c);
        assert!(comb_c.contains("++b-evil"), "got: {}", comb_c);

        let (_, comb_cc) = repo
            .run_cmd(
                "diff-tree",
                &["--cc", "-p", "--combined-all-paths", "--no-commit-id", &c_merge.to_hex()],
            )
            .unwrap();
        assert!(comb_cc.contains("diff --cc top.txt"), "got: {}", comb_cc);
        assert!(comb_cc.contains("++b-evil"), "got: {}", comb_cc);

        let (_, remerge) = repo
            .run_cmd("diff-tree", &["--remerge-diff", "-p", "--no-commit-id", &c_merge.to_hex()])
            .unwrap();
        assert!(remerge.contains("+b-evil"), "got: {}", remerge);
    }

    #[test]
    fn diff_index_and_diff_files_including_unmerged_stages() {
        let repo = TestRepo::new("diff_index_files");
        let (c1, _) = repo.commit_files(
            &[
                ("a.txt", 0o100644, b"v1\n"),
                ("b.txt", 0o100644, b"keep\n"),
            ],
            vec![],
            "c1\n",
            Some("main"),
        );

        // Modify worktree only: diff-index --cached is clean, diff-index without --cached sees M
        repo.write_worktree("a.txt", b"v2-wt\n");
        let (_, di_cached) = repo.run_cmd("diff-index", &["--cached", &c1.to_hex()]).unwrap();
        assert!(di_cached.is_empty());
        let (code, di_wt) = repo
            .run_cmd("diff-index", &["--exit-code", &c1.to_hex()])
            .unwrap();
        assert_eq!(code, 1);
        assert!(di_wt.contains(" M\ta.txt\n"));

        // diff-files sees modified worktree; -q ignores deleted files when -q is set
        let (_, df_out) = repo.run_cmd("diff-files", &[]).unwrap();
        assert!(df_out.contains(" M\ta.txt\n"));
        fs::remove_file(repo.root.join("b.txt")).unwrap();
        let (_, df_del) = repo.run_cmd("diff-files", &[]).unwrap();
        assert!(df_del.contains(" D\tb.txt\n"));
        let (_, df_q) = repo.run_cmd("diff-files", &["-q"]).unwrap();
        assert!(!df_q.contains(" D\tb.txt\n"), "got: {}", df_q);

        // Unmerged index stages (1, 2, 3) for diff-files -0 / -1 / -2 / -3
        let odb = repo.open_odb();
        let b1 = odb.write(ObjectKind::Blob, b"base\n").unwrap();
        let b2 = odb.write(ObjectKind::Blob, b"ours\n").unwrap();
        let b3 = odb.write(ObjectKind::Blob, b"theirs\n").unwrap();
        repo.write_worktree("conflict.txt", b"merged-wt\n");
        let mut idx = Index::new();
        for (stage, id) in [(1, b1), (2, b2), (3, b3)] {
            idx.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                id,
                stage,
                b"conflict.txt".as_slice(),
                EntryFlags::default(),
            ));
        }
        idx.write(&repo.git_dir().join("index"), &IndexWriteOptions::default())
            .unwrap();

        let (_, s0) = repo.run_cmd("diff-files", &["-0"]).unwrap();
        assert!(s0.contains(" U\tconflict.txt\n"));
        assert!(!s0.contains(&b1.to_hex()));

        let (_, s1) = repo.run_cmd("diff-files", &["-1"]).unwrap();
        assert!(s1.contains(" U\tconflict.txt\n") && s1.contains(&b1.to_hex()));

        let (_, s2) = repo.run_cmd("diff-files", &["-2"]).unwrap();
        assert!(s2.contains(" U\tconflict.txt\n") && s2.contains(&b2.to_hex()));

        let (_, s3) = repo.run_cmd("diff-files", &["-3"]).unwrap();
        assert!(s3.contains(" U\tconflict.txt\n") && s3.contains(&b3.to_hex()));
    }

    #[test]
    fn reusable_render_hooks_for_cmd_rev() {
        let repo_fixture = TestRepo::new("reusable_hooks");
        let (c1, t1) = repo_fixture.commit_files(
            &[("f.txt", 0o100644, b"hello\nworld\n")],
            vec![],
            "first\n",
            Some("main"),
        );
        let (c2, t2) = repo_fixture.commit_files(
            &[("f.txt", 0o100644, b"hello\nrust\n")],
            vec![c1],
            "second\n",
            Some("main"),
        );

        let repo = Repo::open(&repo_fixture.global_opts()).unwrap();
        let mut opts = DiffCliOpts::default();
        opts.patch = true;

        // render_tree_diff
        let mut buf = Vec::new();
        let has = render_tree_diff(&repo, Some(&t1), Some(&t2), None, &opts, &mut buf).unwrap();
        assert!(has);
        let s = String::from_utf8(buf).unwrap();
        assert!(s.contains("-world\n+rust\n"));

        // render_commit_diff (single parent + root commit with --root)
        let mut buf2 = Vec::new();
        let has2 = render_commit_diff(&repo, &c2, None, &opts, &mut buf2).unwrap();
        assert!(has2);
        assert!(String::from_utf8(buf2).unwrap().contains("-world\n+rust\n"));

        let mut root_opts = DiffCliOpts::default();
        root_opts.root = true;
        root_opts.stat = true;
        let mut buf_root = Vec::new();
        assert!(render_commit_diff(&repo, &c1, None, &root_opts, &mut buf_root).unwrap());
        assert!(String::from_utf8(buf_root).unwrap().contains("f.txt | 2 ++"));

        // render_diff_files directly from DiffFile slice
        let files = diff_trees_with_rename_options(
            repo.odb(),
            Some(&t1),
            Some(&t2),
            &DiffOptions::default(),
            Some(&RenameOptions::default()),
        )
        .unwrap();
        let mut buf3 = Vec::new();
        let mut ns_opts = DiffCliOpts::default();
        ns_opts.name_status = true;
        ns_opts.any_format_explicit = true;
        let has3 = render_diff_files(&files, Some(repo.odb()), Some(repo.config()), &ns_opts, &mut buf3).unwrap();
        assert!(has3);
        assert_eq!(String::from_utf8(buf3).unwrap(), "M\tf.txt\n");
    }

    #[test]
    fn tree_to_tree_shortstat_never_reads_worktree_or_index() {
        let repo = TestRepo::new("zero_worktree_reads");
        let (c1, _) = repo.commit_files(
            &[
                ("a.txt", 0o100644, b"alpha\nbeta\n"),
                ("sub/b.txt", 0o100644, b"one\ntwo\nthree\n"),
            ],
            vec![],
            "v1\n",
            Some("main"),
        );
        repo.create_annotated_tag("v1", c1);

        let (c2, _) = repo.commit_files(
            &[
                ("a.txt", 0o100644, b"alpha\nbeta2\ngamma\n"),
                ("sub/b.txt", 0o100644, b"one\ntwo\n"),
                ("c.txt", 0o100644, b"newfile\n"),
            ],
            vec![c1],
            "v2\n",
            Some("main"),
        );
        repo.create_annotated_tag("v2", c2);

        // Corrupt `.git/index` and chmod 000 all worktree files as canary traps.
        fs::write(repo.git_dir().join("index"), b"CORRUPT").unwrap();
        let canaries = [
            repo.root.join("a.txt"),
            repo.root.join("sub/b.txt"),
            repo.root.join("c.txt"),
        ];
        for p in &canaries {
            fs::set_permissions(p, fs::Permissions::from_mode(0o000)).unwrap();
        }

        let res = repo.run_cmd("diff", &["--shortstat", "v1", "v2"]);

        // Always restore permissions before asserting so Drop cleans up cleanly.
        for p in &canaries {
            let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o644));
        }

        let (code, out) = res.expect("tree-to-tree diff must not read worktree or index");
        assert_eq!(code, 0);
        assert_eq!(
            out.trim(),
            "3 files changed, 3 insertions(+), 2 deletions(-)"
        );
    }

    #[test]
    fn read_worktree_entry_handles_symlink_leading_path_and_nested_git_repo() {
        let repo = TestRepo::new("typechange_worktree_entry");
        let wt = repo.root.clone();

        // 1. Leading component replaced by symlink pointing to directory containing target file.
        fs::create_dir_all(wt.join("xyzzy")).unwrap();
        fs::write(wt.join("xyzzy/bozbar"), b"gnusto\n").unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("xyzzy", wt.join("rezrov")).unwrap();
            let entry = read_worktree_entry(
                &wt,
                &repo.git_dir(),
                b"rezrov/bozbar",
                0o100644,
                true,
            )
            .unwrap();
            assert!(
                entry.is_none(),
                "path beneath symlinked directory must be treated as deleted"
            );
        }

        // 2. Foreign nested git repo with valid HEAD replacing a regular tracked file -> 160000.
        let sub = TestRepo::new("typechange_nested_sub");
        let (sub_head, _) = sub.commit_files(
            &[("yomin", 0o100644, b"")],
            vec![],
            "sub initial\n",
            Some("main"),
        );
        let entry = read_worktree_entry(
            sub.root.parent().unwrap(),
            &repo.git_dir(),
            sub.root.file_name().unwrap().as_encoded_bytes(),
            0o100644,
            true,
        )
        .unwrap()
        .expect("foreign nested repo must report gitlink mode");
        assert_eq!(entry.0, 0o160000);
        assert_eq!(entry.2, Some(sub_head));
    }

    #[test]
    fn break_rewrites_stat_uses_full_delete_and_add_hunk() {
        let repo = TestRepo::new("break_rewrites_stat");
        let mut old_content = String::new();
        for n in 101..=200 {
            old_content.push_str(&format!("{}\n", n));
        }
        let mut new_content = String::new();
        for n in 200..=300 {
            new_content.push_str(&format!("{}\n", n));
        }

        let (c1, _) = repo.commit_files(
            &[("file", 0o100644, old_content.as_bytes())],
            vec![],
            "initial\n",
            Some("main"),
        );
        let (c2, _) = repo.commit_files(
            &[("file", 0o100644, new_content.as_bytes())],
            vec![c1],
            "rewrite\n",
            Some("main"),
        );

        let (code1, stat_normal) = repo
            .run_cmd("diff", &["--stat", &c1.to_hex(), &c2.to_hex()])
            .unwrap();
        let (code2, stat_broken) = repo
            .run_cmd(
                "diff",
                &["--stat", "--break-rewrites", &c1.to_hex(), &c2.to_hex()],
            )
            .unwrap();
        assert_eq!(code1, 0);
        assert_eq!(code2, 0);
        assert_ne!(stat_normal, stat_broken);
        assert!(stat_normal.contains("100 insertions(+), 99 deletions(-)"));
        assert!(stat_broken.contains("101 insertions(+), 100 deletions(-)"));
    }

    #[test]
    fn resolve_blob_spec_index_stages_and_diff() {
        let tr = TestRepo::new("blob_spec_stages");
        let base_bytes = b"1\n2\n3\n4\n5\n6\n7\n8\n";
        let ours_bytes = b"1\n3\n4\n5\n6\n7\n8\n";
        let theirs_bytes = b"1\nT\n3\n4\n5\n6\nS\n8\n";
        let (_c1, _) = tr.commit_files(
            &[("one", 0o100644, base_bytes)],
            vec![],
            "initial\n",
            Some("main"),
        );

        let opts = tr.global_opts();
        let repo = Repo::open(&opts).unwrap();
        let b_oid = repo.odb().write(ObjectKind::Blob, base_bytes).unwrap();
        let o_oid = repo.odb().write(ObjectKind::Blob, ours_bytes).unwrap();
        let t_oid = repo.odb().write(ObjectKind::Blob, theirs_bytes).unwrap();

        let mut idx = Index::new();
        idx.insert(rgit_index_worktree::IndexEntry::new(
            rgit_index_worktree::StatData::default(),
            0o100644,
            b_oid,
            0,
            b"one".to_vec(),
            rgit_index_worktree::EntryFlags::new(),
        ));
        idx.insert(rgit_index_worktree::IndexEntry::new(
            rgit_index_worktree::StatData::default(),
            0o100644,
            b_oid,
            1,
            b"uno".to_vec(),
            rgit_index_worktree::EntryFlags::new(),
        ));
        idx.insert(rgit_index_worktree::IndexEntry::new(
            rgit_index_worktree::StatData::default(),
            0o100644,
            o_oid,
            2,
            b"uno".to_vec(),
            rgit_index_worktree::EntryFlags::new(),
        ));
        idx.insert(rgit_index_worktree::IndexEntry::new(
            rgit_index_worktree::StatData::default(),
            0o100644,
            t_oid,
            3,
            b"uno".to_vec(),
            rgit_index_worktree::EntryFlags::new(),
        ));
        crate::cmd::worktree::write_index(&repo, &mut idx).unwrap();

        let s0 = resolve_blob_spec(&repo, ":one").unwrap().unwrap();
        assert_eq!(s0.data, base_bytes);
        let s1 = resolve_blob_spec(&repo, ":1:uno").unwrap().unwrap();
        assert_eq!(s1.data, base_bytes);
        let s2 = resolve_blob_spec(&repo, ":2:uno").unwrap().unwrap();
        assert_eq!(s2.data, ours_bytes);
        let s3 = resolve_blob_spec(&repo, ":3:uno").unwrap().unwrap();
        assert_eq!(s3.data, theirs_bytes);

        let (code_same, diff_same) = tr
            .run_cmd("diff", &["--exit-code", "main:one", ":1:uno"])
            .unwrap();
        assert_eq!(code_same, 0);
        assert!(diff_same.is_empty());

        let (code_diff, diff_out) = tr
            .run_cmd("diff", &["--exit-code", "main:one", ":3:uno"])
            .unwrap();
        assert_eq!(code_diff, 1);
        assert!(diff_out.contains("-2\n"));
        assert!(diff_out.contains("+T\n"));
        assert!(diff_out.contains("-7\n"));
        assert!(diff_out.contains("+S\n"));
    }

    #[test]
    fn merge_base_validation_errors_and_diff_tree_index() {
        let tr = TestRepo::new("merge_base_validation");
        let (b1, _) = tr.commit_files(
            &[("f.txt", 0o100644, b"base1\n")],
            vec![],
            "base1\n",
            Some("main"),
        );
        let (b2, _) = tr.commit_files(
            &[("f.txt", 0o100644, b"base2\n")],
            vec![],
            "base2\n",
            Some("unrelated"),
        );
        // Criss-cross merge with two merge bases (b1 and b2)
        let (cc1, _) = tr.commit_files(
            &[("f.txt", 0o100644, b"cc1\n")],
            vec![b1, b2],
            "cc1\n",
            Some("cc1"),
        );
        let (cc2, _) = tr.commit_files(
            &[("f.txt", 0o100644, b"cc2\n")],
            vec![b2, b1],
            "cc2\n",
            Some("cc2"),
        );
        let (side, _) = tr.commit_files(
            &[("f.txt", 0o100644, b"side\n")],
            vec![b1],
            "side\n",
            Some("side"),
        );

        let repo = Repo::open(&tr.global_opts()).unwrap();
        // Peel non-commit error
        let tree_oid = peel_to_tree(repo.odb(), &b1).unwrap();
        let err_non_commit = peel_commit_for_merge_base(repo.odb(), &tree_oid).unwrap_err();
        assert!(err_non_commit
            .to_string()
            .contains("--merge-base only works with commits"));

        // Zero merge bases -> "no merge base found"
        let err_none = resolve_unique_merge_base(repo.odb(), &b1, &b2).unwrap_err();
        assert!(err_none.to_string().contains("no merge base found"));

        // Multiple merge bases -> "multiple merge bases found"
        let err_multi = resolve_unique_merge_base(repo.odb(), &cc1, &cc2).unwrap_err();
        assert!(err_multi.to_string().contains("multiple merge bases found"));

        // Single merge base succeeds
        assert_eq!(resolve_unique_merge_base(repo.odb(), &b1, &side).unwrap(), b1);

        // diff --merge-base with range rejected
        let err_range = tr
            .run_cmd("diff", &["--merge-base", "main..side"])
            .unwrap_err();
        assert!(err_range
            .to_string()
            .contains("--merge-base does not work with ranges"));

        // diff --merge-base with 0 or 3 commits -> usage error
        assert!(tr.run_cmd("diff", &["--merge-base"]).is_err());
        assert!(tr
            .run_cmd("diff", &["--merge-base", "main", "side", "cc1"])
            .is_err());

        // diff-tree --merge-base requires strictly 2 commits
        let err_dt1 = tr
            .run_cmd("diff-tree", &["--merge-base", "main"])
            .unwrap_err();
        assert!(err_dt1
            .to_string()
            .contains("--merge-base only works with two commits"));
        let (_, dt_out) = tr
            .run_cmd("diff-tree", &["--merge-base", "--name-status", "main", "side"])
            .unwrap();
        assert_eq!(dt_out, "M\tf.txt\n");

        // diff-index --merge-base diffs merge_base(side, HEAD) against index; populate index from main
        tr.write_index_entries(&[("f.txt", 0o100644, b"base1\n")]);
        let (_, di_out) = tr
            .run_cmd("diff-index", &["--cached", "--merge-base", "--name-status", "side"])
            .unwrap();
        assert!(di_out.is_empty());
        tr.write_index_entries(&[("f.txt", 0o100644, b"staged\n")]);
        let (_, di_out2) = tr
            .run_cmd("diff-index", &["--cached", "--merge-base", "--name-status", "side"])
            .unwrap();
        assert_eq!(di_out2, "M\tf.txt\n");
    }

    #[test]
    fn remerge_diff_attaches_conflict_headers_and_synthesizes_unmerged() {
        let tr = TestRepo::new("remerge_diff_unit");
        let (base, _) = tr.commit_files(
            &[
                ("conflict.txt", 0o100644, b"line1\norig\nline3\n"),
                ("clean.txt", 0o100644, b"same\n"),
            ],
            vec![],
            "base\n",
            Some("main"),
        );
        let (p1, _) = tr.commit_files(
            &[
                ("conflict.txt", 0o100644, b"line1\nours\nline3\n"),
                ("clean.txt", 0o100644, b"same\n"),
            ],
            vec![base],
            "side1 change\n",
            Some("side1"),
        );
        let (p2, _) = tr.commit_files(
            &[
                ("conflict.txt", 0o100644, b"line1\ntheirs\nline3\n"),
                ("clean.txt", 0o100644, b"same\n"),
            ],
            vec![base],
            "side2 change\n",
            Some("side2"),
        );
        let (merge_id, _) = tr.commit_files(
            &[
                ("conflict.txt", 0o100644, b"line1\nresolved\nline3\n"),
                ("clean.txt", 0o100644, b"same\n"),
            ],
            vec![p1, p2],
            "merge resolution\n",
            Some("main"),
        );

        let repo = Repo::open(&tr.global_opts()).unwrap();
        let merge_tree = peel_to_tree(repo.odb(), &merge_id).unwrap();

        // Standard --remerge-diff emits `remerge CONFLICT (content)` header + parent labels in hunks
        let mut opts = DiffCliOpts::default();
        opts.remerge_diff = Some(true);
        let mut out = Vec::new();
        let emitted = crate::cmd::diff_combined::render_remerge_diff(
            &repo,
            &[p1, p2],
            &merge_tree,
            None,
            &opts,
            &mut out,
        )
        .unwrap();
        assert!(emitted);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("diff --git a/conflict.txt b/conflict.txt\n"));
        assert!(text.contains("remerge CONFLICT (content): Merge conflict in conflict.txt\n"));
        assert!(text.contains("(side1 change)"));
        assert!(text.contains("(side2 change)"));
        assert!(text.contains("+resolved\n"));

        // With --diff-filter=u (excluding U) and no matching modifications on clean.txt,
        // synthesized Unmerged entry is suppressed.
        let mut opts_u = opts.clone();
        opts_u.diff_filter = Some("u".to_string());
        let mut out_u = Vec::new();
        let _ = crate::cmd::diff_combined::render_remerge_diff(
            &repo,
            &[p1, p2],
            &merge_tree,
            None,
            &opts_u,
            &mut out_u,
        )
        .unwrap();
        let text_u = String::from_utf8(out_u).unwrap();
        // Modified file still survives --diff-filter=u and keeps its attached conflict header
        assert!(text_u.contains("remerge CONFLICT (content): Merge conflict in conflict.txt\n"));
    }

    #[test]
    fn diff_no_index_raw_emits_zero_oids_while_patch_keeps_content_oids() {
        let tr = TestRepo::new("no-index-raw");
        let d1 = tr.root.join("d1");
        let d2 = tr.root.join("d2");
        fs::create_dir_all(&d1).unwrap();
        fs::create_dir_all(&d2).unwrap();
        fs::write(d1.join("a.txt"), b"hello\n").unwrap();
        fs::write(d2.join("a.txt"), b"world\n").unwrap();

        let (opts, _) = parse_diff_cli_opts(&[
            "--raw".to_string(),
            "--no-abbrev".to_string(),
            "-p".to_string(),
        ])
        .unwrap();
        let paths = vec![
            d1.to_str().unwrap().to_string(),
            d2.to_str().unwrap().to_string(),
        ];
        let (files, extra, mut opts, _) =
            collect_no_index_diff(&tr.global_opts(), opts, &paths, None, true).unwrap();
        assert!(extra.no_index);
        let mut out = Vec::new();
        render_diff_files_internal(&files, None, None, &extra, &opts, true, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let zero40 = "0".repeat(40);
        // `--raw` emits zero old and new OIDs for `--no-index`.
        assert!(text.contains(&format!(":100644 100644 {} {} M\t", zero40, zero40)));
        // `-p` still emits non-zero content blob OIDs in `index a..b`.
        assert!(text.contains("index ce013625030ba8dba906f756967f9e9ca394464a..cc628ccd10742baea8241c5924df992b5c019f71 100644"));

        // With `--abbrev=4`, `--raw` emits `0000` (or `0000...` if ellipsis enabled).
        opts.no_abbrev = false;
        opts.abbrev = Some(4);
        opts.patch = false;
        let mut out_abbrev = Vec::new();
        render_diff_files_internal(&files, None, None, &extra, &opts, false, &mut out_abbrev)
            .unwrap();
        let abbrev_text = String::from_utf8(out_abbrev).unwrap();
        assert!(abbrev_text.starts_with(":100644 100644 0000"));
    }

    #[test]
    fn diff_index_match_missing_treats_missing_worktree_as_unchanged() {
        let tr = TestRepo::new("diff-index-m");
        tr.write_worktree("kept.txt", b"one\n");
        tr.write_worktree("gone.txt", b"two\n");
        let (c1, _) = tr.commit_files(
            &[
                ("kept.txt", 0o100644, b"one\n"),
                ("gone.txt", 0o100644, b"two\n"),
            ],
            vec![],
            "initial\n",
            Some("main"),
        );
        // Remove `gone.txt` from worktree only (still present in index and HEAD).
        fs::remove_file(tr.root.join("gone.txt")).unwrap();

        let repo = Repo::open(&tr.global_opts()).unwrap();
        let tree_id = peel_to_tree(repo.odb(), &c1).unwrap();
        let index = repo.index().unwrap();

        // Without `-m`, missing worktree file is reported as Deleted.
        let mut opts_default = DiffCliOpts::default();
        opts_default.plumbing = true;
        opts_default.recursive = true;
        let (files_default, _) = collect_tree_to_worktree_diff(
            &repo,
            Some(&tree_id),
            &index,
            None,
            &opts_default,
            false,
        )
        .unwrap();
        assert_eq!(files_default.len(), 1);
        assert_eq!(files_default[0].status, rgit_revwalk_diff::DiffStatus::Deleted);
        assert_eq!(files_default[0].old_path.as_deref(), Some(&b"gone.txt"[..]));

        // With `-m` (`match_missing`), missing worktree file matches index -> no diff.
        let mut opts_m = opts_default.clone();
        opts_m.match_missing = true;
        let (files_m, _) =
            collect_tree_to_worktree_diff(&repo, Some(&tree_id), &index, None, &opts_m, false)
                .unwrap();
        assert!(files_m.is_empty());
    }

    #[test]
    fn diff_tree_abbrev_combined_notes_and_pretty_separators() {
        let tr = TestRepo::new("diff-tree-fixes");
        let (base, _) = tr.commit_files(
            &[("sub/a.txt", 0o100644, b"line1\n")],
            vec![],
            "base\n",
            Some("main"),
        );
        let (p1, _) = tr.commit_files(
            &[("sub/a.txt", 0o100644, b"line1\np1\n")],
            vec![base],
            "p1\n",
            Some("main"),
        );
        let (p2, _) = tr.commit_files(
            &[("sub/a.txt", 0o100644, b"line1\np2\n")],
            vec![base],
            "p2\n",
            Some("side"),
        );
        let (merge_id, _) = tr.commit_files(
            &[("sub/a.txt", 0o100644, b"line1\np1\np2\n")],
            vec![p1, p2],
            "merge commit\n",
            Some("main"),
        );

        // Attach a commit note to `p1` under `refs/notes/commits`.
        let odb = tr.open_odb();
        let note_blob = odb.write(ObjectKind::Blob, b"my note\n").unwrap();
        let note_tree_entry = rgit_object::TreeEntry::new(
            rgit_object::FileMode::Regular,
            p1.to_hex().into_bytes(),
            note_blob,
        );
        let mut note_tree = rgit_object::Tree::new();
        note_tree.insert(note_tree_entry);
        let note_tree_id = odb.write(ObjectKind::Tree, &note_tree.serialize()).unwrap();
        let sig = Signature::new("A U Thor", "author@example.com", Timestamp::new(1_700_000_000, 0));
        let note_commit = Commit::new(
            note_tree_id,
            vec![],
            sig.clone(),
            sig,
            Vec::new(),
            "Notes added\n".to_string(),
        );
        let note_commit_id = odb
            .write(ObjectKind::Commit, &note_commit.serialize())
            .unwrap();
        fs::create_dir_all(tr.git_dir().join("refs/notes")).unwrap();
        fs::write(
            tr.git_dir().join("refs/notes/commits"),
            format!("{}\n", note_commit_id.to_hex()),
        )
        .unwrap();

        let repo = Repo::open(&tr.global_opts()).unwrap();

        // 1. `--abbrev=4` must NOT abbreviate commit OID header unless `--abbrev-commit` is set.
        let (mut opts_abbrev, _) =
            parse_diff_cli_opts(&["--abbrev=4".to_string(), "-r".to_string()]).unwrap();
        opts_abbrev.plumbing = true;
        let mut out1 = Vec::new();
        let mut first = true;
        emit_diff_tree_entry(&repo, &[p1.to_hex()], None, &opts_abbrev, &mut first, &mut out1)
            .unwrap();
        let s1 = String::from_utf8(out1).unwrap();
        assert!(s1.starts_with(&format!("{}\n", p1.to_hex())));

        // With `--abbrev-commit`, commit OID header IS abbreviated.
        opts_abbrev.abbrev_commit = Some(true);
        let mut out1b = Vec::new();
        first = true;
        emit_diff_tree_entry(
            &repo,
            &[p1.to_hex()],
            None,
            &opts_abbrev,
            &mut first,
            &mut out1b,
        )
        .unwrap();
        let s1b = String::from_utf8(out1b).unwrap();
        assert!(s1b.starts_with(&p1.to_hex()[..4]));
        assert!(!s1b.starts_with(&p1.to_hex()));

        // 2. `-c` and `--cc` imply `-r` in `run_diff_tree` (nested `sub/a.txt` shown without `-r`).
        let out_c_file = tr.root.join("diff-tree-c.out");
        run_diff_tree(
            &tr.global_opts(),
            &[
                "-c".to_string(),
                format!("--output={}", out_c_file.display()),
                merge_id.to_hex(),
            ],
        )
        .unwrap();
        let s_c = fs::read_to_string(&out_c_file).unwrap();
        assert!(s_c.contains("::100644 100644 100644") && s_c.contains("\tsub/a.txt\n"));

        let out_cc_file = tr.root.join("diff-tree-cc.out");
        run_diff_tree(
            &tr.global_opts(),
            &[
                "--cc".to_string(),
                format!("--output={}", out_cc_file.display()),
                merge_id.to_hex(),
            ],
        )
        .unwrap();
        let s_cc = fs::read_to_string(&out_cc_file).unwrap();
        assert!(s_cc.contains("diff --cc sub/a.txt\n"));

        // 3. `--pretty` hides notes by default, `--pretty --notes` shows them,
        //    `--format=%N` shows them unless `--no-notes`.
        let (mut opts_pretty, _) = parse_diff_cli_opts(&["--pretty".to_string()]).unwrap();
        opts_pretty.plumbing = true;
        opts_pretty.recursive = true;
        let mut out_p = Vec::new();
        first = true;
        emit_diff_tree_entry(&repo, &[p1.to_hex()], None, &opts_pretty, &mut first, &mut out_p)
            .unwrap();
        let sp = String::from_utf8(out_p).unwrap();
        assert!(!sp.contains("Notes:"));
        assert!(sp.contains("    p1\n\n:100644"));

        let (mut opts_notes, _) =
            parse_diff_cli_opts(&["--pretty".to_string(), "--notes".to_string()]).unwrap();
        opts_notes.plumbing = true;
        opts_notes.recursive = true;
        let mut out_n = Vec::new();
        first = true;
        emit_diff_tree_entry(&repo, &[p1.to_hex()], None, &opts_notes, &mut first, &mut out_n)
            .unwrap();
        let sn = String::from_utf8(out_n).unwrap();
        assert!(sn.contains("Notes:\n    my note\n"));

        let (mut opts_fmt_n, _) =
            parse_diff_cli_opts(&["--format=%N".to_string(), "-s".to_string()]).unwrap();
        opts_fmt_n.plumbing = true;
        opts_fmt_n.always = true;
        let mut out_fn = Vec::new();
        first = true;
        emit_diff_tree_entry(&repo, &[p1.to_hex()], None, &opts_fmt_n, &mut first, &mut out_fn)
            .unwrap();
        assert_eq!(String::from_utf8(out_fn).unwrap(), "my note\n\n");

        opts_fmt_n.notes = Some(None);
        let mut out_non = Vec::new();
        first = true;
        emit_diff_tree_entry(&repo, &[p1.to_hex()], None, &opts_fmt_n, &mut first, &mut out_non)
            .unwrap();
        assert_eq!(String::from_utf8(out_non).unwrap(), "\n");

        // 4. Exact separators: `--pretty --patch-with-stat` uses `---\n`, `--pretty=oneline` uses none.
        let (mut opts_pws, _) =
            parse_diff_cli_opts(&["--pretty".to_string(), "--patch-with-stat".to_string()])
                .unwrap();
        opts_pws.plumbing = true;
        opts_pws.recursive = true;
        let mut out_pws = Vec::new();
        first = true;
        emit_diff_tree_entry(&repo, &[p1.to_hex()], None, &opts_pws, &mut first, &mut out_pws)
            .unwrap();
        let spws = String::from_utf8(out_pws).unwrap();
        assert!(spws.contains("    p1\n---\n sub/a.txt | 1 +\n"));

        let (mut opts_one, _) =
            parse_diff_cli_opts(&["--pretty=oneline".to_string(), "-p".to_string()]).unwrap();
        opts_one.plumbing = true;
        opts_one.recursive = true;
        let mut out_one = Vec::new();
        first = true;
        emit_diff_tree_entry(&repo, &[p1.to_hex()], None, &opts_one, &mut first, &mut out_one)
            .unwrap();
        let sone = String::from_utf8(out_one).unwrap();
        assert!(sone.starts_with(&format!("{} p1\ndiff --git a/sub/a.txt", p1.to_hex())));
    }
}
