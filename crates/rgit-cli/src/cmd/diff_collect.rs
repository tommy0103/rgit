//! Diff collection engines covering all six diff modes:
//! 1. Tree-to-tree (`collect_tree_diff`) — strictly 0-byte worktree & index I/O
//! 2. Tree-to-index (`collect_tree_to_index_diff`) — `--cached` / `--staged` / `diff-index --cached`
//! 3. Tree-to-worktree (`collect_tree_to_worktree_diff`) — `diff <rev>` / `diff-index <tree>`
//! 4. Index-to-worktree (`collect_index_to_worktree_diff`) — `diff` / `diff-files`
//! 5. Filesystem `--no-index` (`collect_no_index_diff`)
//! 6. Blob-to-blob / blob-to-file (`resolve_blob_spec`, `collect_blob_diff`)
//!
//! Reuses `cmd/pathspec.rs` (`CliPathspec`, `is_dwim_pathspec`) and
//! `cmd/rev_parse.rs` (`resolve_rev_extended`, `split_range_expr`).

use crate::cli_util::{
    clean_crlf_for_checkin_with_cr_check, empty_tree_oid, has_symlink_leading_path,
    is_foreign_nested_git_repo,
    peel_to_tree, CliError,
};
use crate::cmd::diff_algo::{build_diff_file_from_payloads, compute_blob_hunks};
use crate::cmd::diff_opts::{
    is_gitlink_mode, is_tree_mode, load_worktree_attrs, DiffCliOpts, DiffExtra,
};
use crate::cmd::diff_rename::transform_diff_files;
use crate::cmd::pathspec::{is_dwim_pathspec, CliPathspec, CliPathspecFlags};
use crate::cmd::rev_parse::{resolve_rev_extended, split_range_expr as rev_split_range_expr};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::entry::canonical_mode_from_metadata;
use rgit_index_worktree::{Index, StatData};
use rgit_object::{compare_tree_names, hash_object, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, Config, Head, Pathspec};
use rgit_revwalk_diff::{
    diff_tree_to_index, diff_trees_with_rename_options, DiffFile, DiffOptions, DiffStatus,
    UnmodifiedSource,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Pathspec & argument classification helpers
// ---------------------------------------------------------------------------

/// Borrowed pathspec accepted by diff collectors: either a full [`CliPathspec`] (preserving
/// trailing-slash `dir_only` and `:(attr:...)` magic for `t4010` / `t6135`) or a library
/// [`Pathspec`] passed in by external callers (`cmd/rev.rs`, `cmd/merge.rs`, `cmd/sequencer.rs`).
#[derive(Clone, Copy)]
pub(crate) enum DiffPathspec<'a> {
    Cli(&'a CliPathspec),
    Lib(&'a Pathspec),
}

impl<'a> DiffPathspec<'a> {
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            DiffPathspec::Cli(c) => c.is_empty(),
            DiffPathspec::Lib(l) => l.is_empty(),
        }
    }

    pub(crate) fn matches(
        &self,
        path: &[u8],
        is_dir: bool,
        attrs: Option<&AttributeStack>,
    ) -> bool {
        match self {
            DiffPathspec::Cli(c) => c.matches_with_attrs(path, is_dir, attrs),
            DiffPathspec::Lib(l) => l.matches(path, is_dir),
        }
    }

    pub(crate) fn matches_prefix(&self, dir: &[u8]) -> bool {
        match self {
            DiffPathspec::Cli(c) => c.matches_prefix(dir),
            DiffPathspec::Lib(l) => l.matches_prefix(dir),
        }
    }

    pub(crate) fn to_lib_pathspec(&self) -> Result<Option<Pathspec>, CliError> {
        match self {
            DiffPathspec::Cli(c) => {
                if c.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(c.to_lib_pathspec()?))
                }
            }
            DiffPathspec::Lib(l) => {
                if l.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some((*l).clone()))
                }
            }
        }
    }

    pub(crate) fn needs_cli_postfilter(&self) -> bool {
        match self {
            DiffPathspec::Cli(c) => c.has_dir_only() || c.has_attrs(),
            DiffPathspec::Lib(_) => false,
        }
    }

    pub(crate) fn has_attrs(&self) -> bool {
        match self {
            DiffPathspec::Cli(c) => c.has_attrs(),
            DiffPathspec::Lib(_) => false,
        }
    }
}

/// Builds a [`CliPathspec`] from positional diff pathspec arguments relative to `repo.prefix()`.
pub(crate) fn make_cli_pathspec(
    global: &GlobalOpts,
    repo: &Repo,
    paths: &[String],
) -> Result<Option<CliPathspec>, CliError> {
    if paths.is_empty() {
        return Ok(None);
    }
    let ps = CliPathspec::parse(global, repo.prefix(), paths, CliPathspecFlags::prefer_full())?;
    Ok(Some(ps))
}

/// Checks whether `arg` is a diff range expression (`A..B` or `A...B`), returning
/// `Some((left, right, symmetric))`.
///
/// Reuses `cmd::rev_parse::split_range_expr` for standard commit/tree ranges while rejecting
/// filesystem relative paths (`../foo`, `dir/../bar`) and also supporting blob ranges such as
/// `HEAD:one..HEAD:two`.
pub(crate) fn split_diff_range(arg: &str) -> Option<(&str, &str, bool)> {
    if let Some((l, r, sym)) = rev_split_range_expr(arg) {
        if !r.starts_with('/') && !l.ends_with('/') {
            return Some((l, r, sym));
        }
        return None;
    }
    // `rev_parse::split_range_expr` stops at `:` so `<rev>:<path>..<rev>:<path>` is handled here.
    if let Some((l, r)) = arg.split_once("...") {
        if !r.starts_with('/') && !l.ends_with('/') && l.contains(':') {
            return Some((l, r, true));
        }
    }
    if let Some((l, r)) = arg.split_once("..") {
        if !r.starts_with('/') && !l.ends_with('/') && l.contains(':') {
            return Some((l, r, false));
        }
    }
    None
}

/// Separates range expressions (`A..B` / `A...B`), revision operands, and pathspec arguments
/// before `--`.
///
/// Tries `resolve_rev_extended` (ODB/refs only) FIRST so tree-to-tree `diff` never opens
/// `.git/index` or stats/reads worktree files. Falls back to `is_dwim_pathspec` and pathspec
/// collection when revision resolution fails.
pub(crate) fn classify_diff_args<'a>(
    repo: &Repo,
    global: &GlobalOpts,
    before_dd: &'a [String],
    after_dd: &[String],
    had_dd: bool,
) -> (Vec<(&'a str, &'a str, &'a str, bool)>, Vec<String>, Vec<String>) {
    let mut range_exprs: Vec<(&'a str, &'a str, &'a str, bool)> = Vec::new();
    let mut rev_exprs: Vec<String> = Vec::new();
    let mut path_args: Vec<String> = Vec::new();

    if had_dd {
        for arg in before_dd {
            if let Some((l_str, r_str, sym)) = split_diff_range(arg) {
                range_exprs.push((arg.as_str(), l_str, r_str, sym));
            } else {
                rev_exprs.push(arg.clone());
            }
        }
        path_args.extend_from_slice(after_dd);
        return (range_exprs, rev_exprs, path_args);
    }

    let mut saw_path = false;
    for arg in before_dd {
        if saw_path {
            path_args.push(arg.clone());
            continue;
        }
        if let Some((l_str, r_str, sym)) = split_diff_range(arg) {
            let l_expr = if l_str.is_empty() { "HEAD" } else { l_str };
            let r_expr = if r_str.is_empty() { "HEAD" } else { r_str };
            let endpoints_ok = (resolve_rev_extended(repo, None, l_expr).is_ok()
                && resolve_rev_extended(repo, None, r_expr).is_ok())
                || (!sym
                    && resolve_blob_spec(repo, l_expr).ok().flatten().is_some()
                    && resolve_blob_spec(repo, r_expr).ok().flatten().is_some());
            if endpoints_ok
                || (range_exprs.is_empty()
                    && rev_exprs.is_empty()
                    && !is_dwim_pathspec(repo, global, arg))
            {
                range_exprs.push((arg.as_str(), l_str, r_str, sym));
                continue;
            }
        }
        if resolve_rev_extended(repo, None, arg).is_ok()
            || (arg.starts_with(':')
                && !arg.starts_with(":(")
                && resolve_blob_spec(repo, arg).ok().flatten().is_some())
        {
            rev_exprs.push(arg.clone());
        } else {
            saw_path = true;
            path_args.push(arg.clone());
        }
    }
    (range_exprs, rev_exprs, path_args)
}

pub(crate) fn pathspec_matches_path(
    ps: Option<DiffPathspec<'_>>,
    path: &[u8],
    is_dir: bool,
    attrs: Option<&AttributeStack>,
) -> bool {
    match ps {
        None => true,
        Some(p) if p.is_empty() => true,
        Some(p) => p.matches(path, is_dir, attrs),
    }
}

pub(crate) fn pathspec_matches_dir(ps: Option<DiffPathspec<'_>>, dir: &[u8]) -> bool {
    match ps {
        None => true,
        Some(p) if p.is_empty() => true,
        Some(p) => p.matches_prefix(dir) || p.matches(dir, true, None),
    }
}

fn filter_files_with_cli_pathspec(
    files: &mut Vec<DiffFile>,
    ps: Option<DiffPathspec<'_>>,
    attrs: Option<&AttributeStack>,
) {
    let Some(p) = ps else {
        return;
    };
    if !p.needs_cli_postfilter() {
        return;
    }
    files.retain(|f| {
        let path = f
            .new_path
            .as_deref()
            .or(f.old_path.as_deref())
            .unwrap_or(b"");
        let is_dir = is_tree_mode(f.old_mode)
            || is_tree_mode(f.new_mode)
            || is_gitlink_mode(f.old_mode)
            || is_gitlink_mode(f.new_mode);
        p.matches(path, is_dir, attrs)
    });
}

// ---------------------------------------------------------------------------
// 1. Tree-to-tree collection (0-byte worktree & index I/O)
// ---------------------------------------------------------------------------

pub(crate) fn load_tree_obj(odb: &Odb, id: Option<&ObjectId>) -> Result<Tree, CliError> {
    let Some(tid) = id else {
        return Ok(Tree::new());
    };
    if *tid == empty_tree_oid() {
        return Ok(Tree::new());
    }
    let obj = odb
        .read(tid)?
        .ok_or_else(|| CliError::fatal(format!("unable to read tree {}", tid)))?;
    if obj.kind() != ObjectKind::Tree {
        return Err(CliError::fatal(format!("object {} is not a tree", tid)));
    }
    Tree::parse(obj.data()).map_err(CliError::from)
}

fn join_rel(prefix: &[u8], name: &[u8]) -> Vec<u8> {
    if prefix.is_empty() {
        name.to_vec()
    } else {
        let mut out = Vec::with_capacity(prefix.len() + 1 + name.len());
        out.extend_from_slice(prefix);
        out.push(b'/');
        out.extend_from_slice(name);
        out
    }
}

/// Recursive or non-recursive tree-pair walker supporting `-r` and `-t` (`show_trees`) for
/// `diff-tree`. Never touches the index or working tree.
#[allow(clippy::too_many_arguments)]
fn walk_tree_pair_custom(
    odb: &Odb,
    old_tree: Option<&ObjectId>,
    new_tree: Option<&ObjectId>,
    prefix: &[u8],
    ps: Option<DiffPathspec<'_>>,
    attrs: Option<&AttributeStack>,
    cli_opts: &DiffCliOpts,
    diff_opts: &DiffOptions,
    need_hunks: bool,
    out: &mut Vec<DiffFile>,
) -> Result<(), CliError> {
    if old_tree == new_tree {
        return Ok(());
    }
    let old_t = load_tree_obj(odb, old_tree)?;
    let new_t = load_tree_obj(odb, new_tree)?;
    let oe = old_t.entries();
    let ne = new_t.entries();
    let extra = DiffExtra::default();

    let mut i = 0;
    let mut j = 0;

    while i < oe.len() || j < ne.len() {
        let ord = match (oe.get(i), ne.get(j)) {
            (Some(a), Some(b)) => compare_tree_names(
                a.name(),
                a.mode().is_tree(),
                b.name(),
                b.mode().is_tree(),
            ),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => break,
        };

        match ord {
            Ordering::Less => {
                let a = &oe[i];
                i += 1;
                let path = join_rel(prefix, a.name());
                if a.mode().is_tree() {
                    if !pathspec_matches_dir(ps, &path) {
                        continue;
                    }
                    if !cli_opts.recursive || cli_opts.show_trees {
                        if pathspec_matches_path(ps, &path, true, attrs) || !cli_opts.recursive {
                            out.push(DiffFile {
                                old_path: Some(path.clone()),
                                new_path: None,
                                old_mode: Some(0o040000),
                                new_mode: None,
                                old_id: Some(*a.id()),
                                new_id: None,
                                status: DiffStatus::Deleted,
                                similarity: None,
                                hunks: Vec::new(),
                                binary: false,
                            });
                        }
                    }
                    if cli_opts.recursive {
                        walk_tree_pair_custom(
                            odb,
                            Some(a.id()),
                            None,
                            &path,
                            ps,
                            attrs,
                            cli_opts,
                            diff_opts,
                            need_hunks,
                            out,
                        )?;
                    }
                } else {
                    let am = a.mode().to_octal();
                    let is_dir = is_gitlink_mode(Some(am));
                    if pathspec_matches_path(ps, &path, is_dir, attrs) {
                        let old_bytes = if need_hunks {
                            extra.require_payload(Some(odb), Some(am), Some(a.id()))?
                        } else {
                            Vec::new()
                        };
                        out.push(build_diff_file_from_payloads(
                            Some(path),
                            None,
                            Some(am),
                            None,
                            Some(*a.id()),
                            None,
                            &old_bytes,
                            b"",
                            DiffStatus::Deleted,
                            cli_opts,
                            diff_opts,
                            need_hunks,
                        )?);
                    }
                }
            }
            Ordering::Greater => {
                let b = &ne[j];
                j += 1;
                let path = join_rel(prefix, b.name());
                if b.mode().is_tree() {
                    if !pathspec_matches_dir(ps, &path) {
                        continue;
                    }
                    if !cli_opts.recursive || cli_opts.show_trees {
                        if pathspec_matches_path(ps, &path, true, attrs) || !cli_opts.recursive {
                            out.push(DiffFile {
                                old_path: None,
                                new_path: Some(path.clone()),
                                old_mode: None,
                                new_mode: Some(0o040000),
                                old_id: None,
                                new_id: Some(*b.id()),
                                status: DiffStatus::Added,
                                similarity: None,
                                hunks: Vec::new(),
                                binary: false,
                            });
                        }
                    }
                    if cli_opts.recursive {
                        walk_tree_pair_custom(
                            odb,
                            None,
                            Some(b.id()),
                            &path,
                            ps,
                            attrs,
                            cli_opts,
                            diff_opts,
                            need_hunks,
                            out,
                        )?;
                    }
                } else {
                    let bm = b.mode().to_octal();
                    let is_dir = is_gitlink_mode(Some(bm));
                    if pathspec_matches_path(ps, &path, is_dir, attrs) {
                        let new_bytes = if need_hunks {
                            extra.require_payload(Some(odb), Some(bm), Some(b.id()))?
                        } else {
                            Vec::new()
                        };
                        out.push(build_diff_file_from_payloads(
                            None,
                            Some(path),
                            None,
                            Some(bm),
                            None,
                            Some(*b.id()),
                            b"",
                            &new_bytes,
                            DiffStatus::Added,
                            cli_opts,
                            diff_opts,
                            need_hunks,
                        )?);
                    }
                }
            }
            Ordering::Equal => {
                let a = &oe[i];
                let b = &ne[j];
                i += 1;
                j += 1;
                if a.mode() == b.mode() && a.id() == b.id() {
                    continue;
                }
                let path = join_rel(prefix, a.name());
                if a.mode().is_tree() && b.mode().is_tree() {
                    if !pathspec_matches_dir(ps, &path) {
                        continue;
                    }
                    if !cli_opts.recursive || cli_opts.show_trees {
                        if pathspec_matches_path(ps, &path, true, attrs) || !cli_opts.recursive {
                            out.push(DiffFile {
                                old_path: Some(path.clone()),
                                new_path: Some(path.clone()),
                                old_mode: Some(0o040000),
                                new_mode: Some(0o040000),
                                old_id: Some(*a.id()),
                                new_id: Some(*b.id()),
                                status: DiffStatus::Modified,
                                similarity: None,
                                hunks: Vec::new(),
                                binary: false,
                            });
                        }
                    }
                    if cli_opts.recursive {
                        walk_tree_pair_custom(
                            odb,
                            Some(a.id()),
                            Some(b.id()),
                            &path,
                            ps,
                            attrs,
                            cli_opts,
                            diff_opts,
                            need_hunks,
                            out,
                        )?;
                    }
                } else {
                    let om = a.mode().to_octal();
                    let nm = b.mode().to_octal();
                    let is_dir = is_tree_mode(Some(om))
                        || is_tree_mode(Some(nm))
                        || is_gitlink_mode(Some(om))
                        || is_gitlink_mode(Some(nm));
                    if pathspec_matches_path(ps, &path, is_dir, attrs) {
                        let status = if (om & 0o170000) != (nm & 0o170000) {
                            DiffStatus::TypeChanged
                        } else {
                            DiffStatus::Modified
                        };
                        let (old_bytes, new_bytes) = if need_hunks {
                            (
                                extra.require_payload(Some(odb), Some(om), Some(a.id()))?,
                                extra.require_payload(Some(odb), Some(nm), Some(b.id()))?,
                            )
                        } else {
                            (Vec::new(), Vec::new())
                        };
                        out.push(build_diff_file_from_payloads(
                            Some(path.clone()),
                            Some(path),
                            Some(om),
                            Some(nm),
                            Some(*a.id()),
                            Some(*b.id()),
                            &old_bytes,
                            &new_bytes,
                            status,
                            cli_opts,
                            diff_opts,
                            need_hunks,
                        )?);
                    }
                }
            }
        }
    }

    Ok(())
}

/// Flattens a tree into `BTreeMap<path, (mode, oid)>` (for unmodified sources, combined diffs,
/// or tree-to-worktree diffs).
pub(crate) fn flatten_tree(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &[u8],
    ps: Option<DiffPathspec<'_>>,
    attrs: Option<&AttributeStack>,
    out: &mut BTreeMap<Vec<u8>, (u32, ObjectId)>,
) -> Result<(), CliError> {
    let tree = load_tree_obj(odb, Some(tree_id))?;
    for entry in tree.entries() {
        let path = join_rel(prefix, entry.name());
        if entry.mode().is_tree() {
            if pathspec_matches_dir(ps, &path) {
                flatten_tree(odb, entry.id(), &path, ps, attrs, out)?;
            }
        } else {
            let mode = entry.mode().to_octal();
            let is_dir = is_gitlink_mode(Some(mode));
            if pathspec_matches_path(ps, &path, is_dir, attrs) {
                out.insert(path, (mode, *entry.id()));
            }
        }
    }
    Ok(())
}

/// Collects a tree-to-tree diff without touching `.git/index` or the working tree (except when
/// an explicit `:(attr:...)` pathspec requires `.gitattributes`).
pub(crate) fn collect_tree_diff(
    repo: &Repo,
    old_tree: Option<&ObjectId>,
    new_tree: Option<&ObjectId>,
    pathspec: Option<DiffPathspec<'_>>,
    cli_opts: &DiffCliOpts,
    need_hunks: bool,
) -> Result<(Vec<DiffFile>, DiffExtra), CliError> {
    let odb = repo.odb();
    let empty_tree = empty_tree_oid();
    let old_tree = old_tree.filter(|id| **id != empty_tree);
    let new_tree = new_tree.filter(|id| **id != empty_tree);
    let lib_ps = match pathspec {
        Some(p) => p.to_lib_pathspec()?,
        None => None,
    };
    let diff_opts = cli_opts.to_diff_options(lib_ps);
    let mut extra = DiffExtra::default();

    // Only load attributes on tree-to-tree diff when an explicit `:(attr:...)` pathspec is used.
    let ps_attrs = if pathspec.map_or(false, |p| p.has_attrs()) {
        crate::cmd::pathspec::load_repo_attributes_for_pathspec(repo, None, new_tree.or(old_tree))
            .ok()
    } else {
        None
    };

    let mut files = if cli_opts.recursive && !cli_opts.show_trees && need_hunks {
        // Fast path for hunk-producing recursive tree diffs: delegate tree diff + blob hunks to
        // `rgit-revwalk-diff`, but always run rename/copy/break detection in `diff_rename`.
        let mut core_opts = diff_opts.clone();
        core_opts.detect_renames = false;
        core_opts.detect_copies = false;
        let mut f = diff_trees_with_rename_options(odb, old_tree, new_tree, &core_opts, None)?;
        filter_files_with_cli_pathspec(&mut f, pathspec, ps_attrs.as_ref());
        f
    } else {
        let mut out = Vec::new();
        walk_tree_pair_custom(
            odb,
            old_tree,
            new_tree,
            b"",
            pathspec,
            ps_attrs.as_ref(),
            cli_opts,
            &diff_opts,
            need_hunks,
            &mut out,
        )?;
        out
    };

    // Recompute hunks if extended whitespace/anchor/indent-heuristic/`-I` flags were set.
    if need_hunks
        && (cli_opts.ignore_space_at_eol
            || cli_opts.ignore_cr_at_eol
            || !cli_opts.anchored.is_empty()
            || !cli_opts.indent_heuristic
            || !cli_opts.ignore_matching_lines.is_empty())
    {
        recompute_hunks_for_extended_flags(&mut files, Some(odb), &extra, cli_opts, &diff_opts)?;
    }

    // Collect unmodified sources whenever `--find-copies-harder` is active.
    let unmod = if !cli_opts.no_renames
        && cli_opts.detect_copies.is_some()
        && cli_opts.find_copies_harder
    {
        collect_unmodified_from_tree(odb, old_tree, &files, pathspec, ps_attrs.as_ref())?
    } else {
        Vec::new()
    };

    // Load worktree `.gitattributes` ONLY when patch or whitespace-check output is requested and
    // there are changed files; never load worktree attributes for `--shortstat`/`--stat`/`--raw`/
    // `--name-only` so tree-to-tree `diff --shortstat` preserves strictly 0-byte worktree reads.
    let (show_patch, _) = cli_opts.effective_formats(!cli_opts.plumbing);
    if !files.is_empty() && !cli_opts.text && (show_patch || cli_opts.check) {
        extra.attrs = load_worktree_attrs(repo);
    }

    transform_diff_files(
        &mut files,
        Some(repo),
        Some(odb),
        &mut extra,
        &unmod,
        cli_opts,
        &diff_opts,
        false,
        need_hunks,
    )?;

    Ok((files, extra))
}

fn collect_unmodified_from_tree(
    odb: &Odb,
    old_tree: Option<&ObjectId>,
    changed: &[DiffFile],
    ps: Option<DiffPathspec<'_>>,
    attrs: Option<&AttributeStack>,
) -> Result<Vec<UnmodifiedSource>, CliError> {
    let Some(tid) = old_tree else {
        return Ok(Vec::new());
    };
    let mut flat = BTreeMap::new();
    flatten_tree(odb, tid, b"", ps, attrs, &mut flat)?;
    let changed_old: HashSet<&[u8]> = changed
        .iter()
        .filter_map(|f| f.old_path.as_deref())
        .collect();
    let mut out = Vec::new();
    for (p, (m, id)) in flat {
        if !changed_old.contains(p.as_slice()) {
            out.push(UnmodifiedSource {
                path: p,
                mode: m,
                id,
            });
        }
    }
    Ok(out)
}

fn recompute_hunks_for_extended_flags(
    files: &mut [DiffFile],
    odb: Option<&Odb>,
    extra: &DiffExtra,
    cli_opts: &DiffCliOpts,
    diff_opts: &DiffOptions,
) -> Result<(), CliError> {
    for f in files.iter_mut() {
        if f.binary || f.status == DiffStatus::Unmerged || f.status == DiffStatus::TypeChanged {
            continue;
        }
        if f.old_id == f.new_id {
            continue;
        }
        let old_bytes = extra
            .read_payload(odb, f.old_mode, f.old_id.as_ref())
            .unwrap_or_default();
        let new_bytes = extra
            .read_payload(odb, f.new_mode, f.new_id.as_ref())
            .unwrap_or_default();
        f.hunks = compute_blob_hunks(&old_bytes, &new_bytes, cli_opts, diff_opts)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2–4. Worktree & Index inspection helpers
// ---------------------------------------------------------------------------

/// Reads a single worktree path (regular file, symlink, or gitlink/foreign nested repo) and
/// returns `(canonical_mode, bytes, optional_gitlink_oid)`.
/// Returns `Ok(None)` if a leading path component is a symlink, the path does not exist, or the
/// path is an ordinary (non-gitlink, non-nested-repo) directory.
pub(crate) fn read_worktree_entry(
    wt: &Path,
    our_git_dir: &Path,
    rel_path: &[u8],
    index_mode: u32,
    file_mode_enabled: bool,
) -> Result<Option<(u32, Vec<u8>, Option<ObjectId>)>, CliError> {
    if has_symlink_leading_path(wt, rel_path) {
        return Ok(None);
    }
    let full = wt.join(String::from_utf8_lossy(rel_path).as_ref());
    let meta = match fs::symlink_metadata(&full) {
        Ok(m) => m,
        Err(e)
            if e.kind() == io::ErrorKind::NotFound
                || e.raw_os_error() == Some(20) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(CliError::from(e)),
    };

    let mut mode = match canonical_mode_from_metadata(&meta) {
        Some(m) => m,
        None => return Ok(None),
    };

    // If core.fileMode = false and both index and worktree are regular files, preserve index mode.
    if !file_mode_enabled && (mode & 0o170000) == 0o100000 && (index_mode & 0o170000) == 0o100000 {
        mode = index_mode;
    }

    if (mode & 0o170000) == 0o120000 {
        let target = fs::read_link(&full)?;
        #[cfg(unix)]
        let bytes = {
            use std::os::unix::ffi::OsStrExt;
            target.as_os_str().as_bytes().to_vec()
        };
        #[cfg(not(unix))]
        let bytes = target.to_string_lossy().as_bytes().to_vec();
        Ok(Some((0o120000, bytes, None)))
    } else if (mode & 0o170000) == 0o160000 {
        // Directory on disk: if index entry is a gitlink, check if `.git` exists inside and resolve HEAD.
        if (index_mode & 0o170000) == 0o160000 {
            if let Some(sub_oid) = read_gitlink_head(&full) {
                return Ok(Some((
                    0o160000,
                    format!("Subproject commit {}\n", sub_oid.to_hex()).into_bytes(),
                    Some(sub_oid),
                )));
            }
            return Ok(Some((0o160000, Vec::new(), None)));
        }
        // Foreign nested git repository replacing a tracked non-gitlink entry (`t2201.3-4`).
        if is_foreign_nested_git_repo(&full, our_git_dir) {
            if let Some(sub_oid) = read_gitlink_head(&full) {
                return Ok(Some((
                    0o160000,
                    format!("Subproject commit {}\n", sub_oid.to_hex()).into_bytes(),
                    Some(sub_oid),
                )));
            }
        }
        Ok(None)
    } else {
        let bytes = fs::read(&full)?;
        Ok(Some((mode, bytes, None)))
    }
}

/// Lazily applies CRLF checkin normalization to regular-file worktree bytes when they contain
/// `\r\n`, avoiding any `.gitattributes` I/O for clean files or LF-only files (`t4035.22`).
fn maybe_clean_worktree_crlf(
    repo: &Repo,
    extra: &mut DiffExtra,
    rel_path: &[u8],
    wt_mode: u32,
    wt_bytes: Vec<u8>,
    index_oid: Option<&ObjectId>,
) -> Vec<u8> {
    if (wt_mode & 0o170000) != 0o100000 || !wt_bytes.windows(2).any(|w| w == b"\r\n") {
        return wt_bytes;
    }
    if extra.attrs.is_none() {
        extra.attrs = load_worktree_attrs(repo);
    }
    clean_crlf_for_checkin_with_cr_check(
        repo.config(),
        extra.attrs.as_ref(),
        rel_path,
        &wt_bytes,
        || {
            index_oid.is_some_and(|oid| {
                repo.odb()
                    .read(oid)
                    .ok()
                    .flatten()
                    .is_some_and(|obj| obj.data().contains(&b'\r'))
            })
        },
    )
    .unwrap_or(wt_bytes)
}

/// Attempts to read a submodule's HEAD OID from `<dir>/.git`.
fn read_gitlink_head(sub_dir: &Path) -> Option<ObjectId> {
    let opts = GlobalOpts::default();
    let sub_repo = Repo::open_at(&opts, sub_dir).ok()?;
    match sub_repo.refs().read_head().ok()? {
        Head::Attached { id, .. } | Head::Detached { id } => Some(id),
        Head::Unborn { .. } => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorktreeStatState {
    /// Stat cache matches disk and is not racy (0 bytes need to be read).
    Clean,
    /// Stat cache matches disk except for racy mtime or racily-clean `size == 0` smudging;
    /// content must be verified, and if content matches, the entry is considered clean even by
    /// `git diff-files`.
    RacyClean,
    /// Stat cache is zeroed, missing on disk, mode differs, or non-smudged stat fields differ;
    /// plumbing `git diff-files` considers this entry stat-dirty even if content hashes equal.
    StatDirty,
}

fn stat_matches_respecting_ctime(
    cached: &StatData,
    disk: &StatData,
    trust_ctime: bool,
    ignore_size: bool,
) -> bool {
    if cached.mtime_secs() != disk.mtime_secs()
        || cached.mtime_nsecs() != disk.mtime_nsecs()
        || cached.dev() != disk.dev()
        || cached.ino() != disk.ino()
        || cached.uid() != disk.uid()
        || cached.gid() != disk.gid()
    {
        return false;
    }
    if trust_ctime
        && (cached.ctime_secs() != disk.ctime_secs() || cached.ctime_nsecs() != disk.ctime_nsecs())
    {
        return false;
    }
    if !ignore_size && cached.size() != disk.size() {
        return false;
    }
    true
}

/// Classifies a worktree file relative to its `IndexEntry` using `lstat` alone (0 bytes read when
/// stat cache matches and entry is not smudged/racy).
fn classify_worktree_index_stat(
    wt: &Path,
    entry: &rgit_index_worktree::IndexEntry,
    index_mtime: Option<(i64, u32)>,
    file_mode_enabled: bool,
    trust_ctime: bool,
) -> WorktreeStatState {
    if entry.flags().assume_unchanged() || entry.flags().skip_worktree() {
        return WorktreeStatState::Clean;
    }
    if entry.stat().is_zero() || entry.flags().intent_to_add() {
        return WorktreeStatState::StatDirty;
    }
    let full = wt.join(String::from_utf8_lossy(entry.path()).as_ref());
    let meta = match fs::symlink_metadata(&full) {
        Ok(m) => m,
        Err(_) => return WorktreeStatState::StatDirty,
    };
    let Some(mut disk_mode) = canonical_mode_from_metadata(&meta) else {
        return WorktreeStatState::StatDirty;
    };
    if !file_mode_enabled
        && (disk_mode & 0o170000) == 0o100000
        && (entry.mode() & 0o170000) == 0o100000
    {
        disk_mode = entry.mode();
    }
    if disk_mode != entry.mode() {
        return WorktreeStatState::StatDirty;
    }
    let disk_stat = StatData::from_metadata(&meta);
    let cached = entry.stat();
    if stat_matches_respecting_ctime(cached, &disk_stat, trust_ctime, false) {
        // Racy-Git guard: if file mtime >= index file mtime, re-verify content.
        if let Some((idx_sec, idx_nsec)) = index_mtime {
            if (disk_stat.mtime_secs(), disk_stat.mtime_nsecs()) >= (idx_sec, idx_nsec) {
                return WorktreeStatState::RacyClean;
            }
        }
        return WorktreeStatState::Clean;
    }
    // Racily-clean smudging written by `do_write_index` sets `size == 0` while preserving other
    // stat fields. Content must be re-verified, but if it matches it is not stat-dirty.
    if cached.size() == 0 && stat_matches_respecting_ctime(cached, &disk_stat, trust_ctime, true) {
        return WorktreeStatState::RacyClean;
    }
    WorktreeStatState::StatDirty
}

fn index_file_mtime(index_path: &Path) -> Option<(i64, u32)> {
    let meta = fs::metadata(index_path).ok()?;
    let st = StatData::from_metadata(&meta);
    Some((st.mtime_secs(), st.mtime_nsecs()))
}

/// Collects an index-to-worktree diff (for `git diff` with 0 revs and `git diff-files`).
pub(crate) fn collect_index_to_worktree_diff(
    repo: &Repo,
    index: &Index,
    pathspec: Option<DiffPathspec<'_>>,
    cli_opts: &DiffCliOpts,
    need_hunks: bool,
) -> Result<(Vec<DiffFile>, DiffExtra), CliError> {
    let wt = repo.work_tree()?;
    let odb = repo.odb();
    let lib_ps = match pathspec {
        Some(p) => p.to_lib_pathspec()?,
        None => None,
    };
    let diff_opts = cli_opts.to_diff_options(lib_ps);
    let idx_mtime = index_file_mtime(repo.index_path());
    let mut extra = DiffExtra::default();
    let mut files = Vec::new();
    let mut unmodified = Vec::new();

    if pathspec.map_or(false, |p| p.has_attrs()) {
        extra.attrs =
            crate::cmd::pathspec::load_repo_attributes_for_pathspec(repo, Some(index), None).ok();
    }

    // Group index entries by path to handle unmerged stages cleanly.
    let mut by_path: BTreeMap<&[u8], Vec<&rgit_index_worktree::IndexEntry>> = BTreeMap::new();
    for entry in index.entries() {
        let is_dir = is_gitlink_mode(Some(entry.mode()));
        if !pathspec_matches_path(pathspec, entry.path(), is_dir, extra.attrs.as_ref()) {
            continue;
        }
        by_path.entry(entry.path()).or_default().push(entry);
    }

    for (path, entries) in by_path {
        let has_conflict = entries.iter().any(|e| e.stage() > 0);
        if has_conflict {
            let wt_mode = fs::symlink_metadata(wt.join(String::from_utf8_lossy(path).as_ref()))
                .ok()
                .and_then(|m| canonical_mode_from_metadata(&m));
            // Always emit the `U` entry first (matches `git diff-files` `-0`/`-1`/`-2`/`-3` and
            // default stage-2 behavior, as well as `git diff --raw`).
            files.push(DiffFile {
                old_path: Some(path.to_vec()),
                new_path: Some(path.to_vec()),
                old_mode: None,
                new_mode: wt_mode,
                old_id: None,
                new_id: None,
                status: DiffStatus::Unmerged,
                similarity: None,
                hunks: Vec::new(),
                binary: false,
            });
            // Unless `-0` was explicitly requested, also compare the selected stage (default 2 =
            // `--ours`) against the worktree when that stage exists in the index.
            if cli_opts.stage_filter != Some(0) {
                let target_stage = cli_opts.stage_filter.unwrap_or(2);
                if let Some(se) = entries.iter().find(|e| e.stage() == target_stage) {
                    emit_index_entry_vs_worktree(
                        repo,
                        odb,
                        wt,
                        se,
                        idx_mtime,
                        cli_opts,
                        &diff_opts,
                        need_hunks,
                        &mut extra,
                        &mut files,
                        None,
                    )?;
                }
            }
            continue;
        }

        let entry = entries[0];
        if entry.flags().assume_unchanged() || entry.flags().skip_worktree() {
            continue;
        }

        // Intent-to-add (`git add -N`) entry:
        // - If present in worktree: appears as Added (`new file mode ...`).
        // - If absent from worktree: appears as Deleted (`deleted file mode ...`, `t4140.1`).
        if entry.flags().intent_to_add() {
            if let Some((wt_mode, raw_bytes, sub_oid)) = read_worktree_entry(
                wt,
                repo.paths().git_dir(),
                path,
                entry.mode(),
                cli_opts.file_mode,
            )? {
                let wt_bytes =
                    maybe_clean_worktree_crlf(repo, &mut extra, path, wt_mode, raw_bytes, None);
                let wt_id = match sub_oid {
                    Some(id) => {
                        extra.blobs.entry(id).or_insert_with(|| wt_bytes.clone());
                        id
                    }
                    None => extra.insert_blob(wt_bytes.clone()),
                };
                extra.dirty_worktree_new.insert(path.to_vec());
                files.push(build_diff_file_from_payloads(
                    None,
                    Some(path.to_vec()),
                    None,
                    Some(wt_mode),
                    None,
                    Some(wt_id),
                    b"",
                    &wt_bytes,
                    DiffStatus::Added,
                    cli_opts,
                    &diff_opts,
                    need_hunks,
                )?);
            } else if !cli_opts.match_missing {
                files.push(build_diff_file_from_payloads(
                    Some(path.to_vec()),
                    None,
                    Some(entry.mode()),
                    None,
                    Some(*entry.id()),
                    None,
                    b"",
                    b"",
                    DiffStatus::Deleted,
                    cli_opts,
                    &diff_opts,
                    need_hunks,
                )?);
            }
            continue;
        }

        emit_index_entry_vs_worktree(
            repo,
            odb,
            wt,
            entry,
            idx_mtime,
            cli_opts,
            &diff_opts,
            need_hunks,
            &mut extra,
            &mut files,
            if cli_opts.find_copies_harder {
                Some(&mut unmodified)
            } else {
                None
            },
        )?;
    }

    if !files.is_empty() && extra.attrs.is_none() {
        extra.attrs = load_worktree_attrs(repo);
    }

    transform_diff_files(
        &mut files,
        Some(repo),
        Some(odb),
        &mut extra,
        &unmodified,
        cli_opts,
        &diff_opts,
        false,
        need_hunks,
    )?;

    Ok((files, extra))
}

#[allow(clippy::too_many_arguments)]
fn emit_index_entry_vs_worktree(
    repo: &Repo,
    odb: &Odb,
    wt: &Path,
    entry: &rgit_index_worktree::IndexEntry,
    idx_mtime: Option<(i64, u32)>,
    cli_opts: &DiffCliOpts,
    diff_opts: &DiffOptions,
    need_hunks: bool,
    extra: &mut DiffExtra,
    files: &mut Vec<DiffFile>,
    unmodified: Option<&mut Vec<UnmodifiedSource>>,
) -> Result<(), CliError> {
    let path = entry.path();
    let our_git_dir = repo.paths().git_dir();
    if is_gitlink_mode(Some(entry.mode())) {
        if cli_opts.ignore_submodules.as_deref() == Some("all") {
            return Ok(());
        }
        let full = wt.join(String::from_utf8_lossy(path).as_ref());
        if let Some(sub_oid) = read_gitlink_head(&full) {
            if sub_oid != *entry.id() {
                let old_bytes = format!("Subproject commit {}\n", entry.id().to_hex()).into_bytes();
                let new_bytes = format!("Subproject commit {}\n", sub_oid.to_hex()).into_bytes();
                extra.dirty_worktree_new.insert(path.to_vec());
                files.push(build_diff_file_from_payloads(
                    Some(path.to_vec()),
                    Some(path.to_vec()),
                    Some(0o160000),
                    Some(0o160000),
                    Some(*entry.id()),
                    Some(sub_oid),
                    &old_bytes,
                    &new_bytes,
                    DiffStatus::Modified,
                    cli_opts,
                    diff_opts,
                    need_hunks,
                )?);
            }
        }
        return Ok(());
    }

    // Fast zero-read check via lstat cache.
    let stat_state = classify_worktree_index_stat(
        wt,
        entry,
        idx_mtime,
        cli_opts.file_mode,
        cli_opts.trust_ctime,
    );
    if stat_state == WorktreeStatState::Clean {
        if let Some(unmod) = unmodified {
            unmod.push(UnmodifiedSource {
                path: path.to_vec(),
                mode: entry.mode(),
                id: *entry.id(),
            });
        }
        return Ok(());
    }

    let wt_entry = read_worktree_entry(wt, our_git_dir, path, entry.mode(), cli_opts.file_mode)?;
    match wt_entry {
        None => {
            if cli_opts.diff_files_quiet {
                return Ok(());
            }
            let old_bytes = extra
                .read_payload(Some(odb), Some(entry.mode()), Some(entry.id()))
                .unwrap_or_default();
            files.push(build_diff_file_from_payloads(
                Some(path.to_vec()),
                None,
                Some(entry.mode()),
                None,
                Some(*entry.id()),
                None,
                &old_bytes,
                b"",
                DiffStatus::Deleted,
                cli_opts,
                diff_opts,
                need_hunks,
            )?);
        }
        Some((wt_mode, raw_bytes, sub_oid)) => {
            let wt_bytes = maybe_clean_worktree_crlf(
                repo,
                extra,
                path,
                wt_mode,
                raw_bytes,
                Some(entry.id()),
            );
            let wt_id = sub_oid.unwrap_or_else(|| hash_object(ObjectKind::Blob, &wt_bytes));
            if wt_mode == entry.mode() && wt_id == *entry.id() {
                if cli_opts.plumbing && stat_state == WorktreeStatState::StatDirty {
                    extra.dirty_worktree_new.insert(path.to_vec());
                    files.push(DiffFile {
                        old_path: Some(path.to_vec()),
                        new_path: Some(path.to_vec()),
                        old_mode: Some(entry.mode()),
                        new_mode: Some(wt_mode),
                        old_id: Some(*entry.id()),
                        new_id: Some(wt_id),
                        status: DiffStatus::Modified,
                        similarity: None,
                        hunks: Vec::new(),
                        binary: false,
                    });
                    return Ok(());
                }
                if let Some(unmod) = unmodified {
                    unmod.push(UnmodifiedSource {
                        path: path.to_vec(),
                        mode: entry.mode(),
                        id: *entry.id(),
                    });
                }
                return Ok(());
            }
            extra.blobs.entry(wt_id).or_insert_with(|| wt_bytes.clone());
            extra.dirty_worktree_new.insert(path.to_vec());
            let old_bytes = extra
                .read_payload(Some(odb), Some(entry.mode()), Some(entry.id()))
                .unwrap_or_default();
            let status = if (entry.mode() & 0o170000) != (wt_mode & 0o170000) {
                DiffStatus::TypeChanged
            } else {
                DiffStatus::Modified
            };
            files.push(build_diff_file_from_payloads(
                Some(path.to_vec()),
                Some(path.to_vec()),
                Some(entry.mode()),
                Some(wt_mode),
                Some(*entry.id()),
                Some(wt_id),
                &old_bytes,
                &wt_bytes,
                status,
                cli_opts,
                diff_opts,
                need_hunks,
            )?);
        }
    }
    Ok(())
}

/// Collects a tree-to-worktree diff (for `git diff <commit>` and `git diff-index <tree>` without
/// `--cached`).
pub(crate) fn collect_tree_to_worktree_diff(
    repo: &Repo,
    tree_id: Option<&ObjectId>,
    index: &Index,
    pathspec: Option<DiffPathspec<'_>>,
    cli_opts: &DiffCliOpts,
    need_hunks: bool,
) -> Result<(Vec<DiffFile>, DiffExtra), CliError> {
    let wt = repo.work_tree()?;
    let odb = repo.odb();
    let empty_tree = empty_tree_oid();
    let tree_id = tree_id.filter(|id| **id != empty_tree);
    let lib_ps = match pathspec {
        Some(p) => p.to_lib_pathspec()?,
        None => None,
    };
    let diff_opts = cli_opts.to_diff_options(lib_ps);
    let idx_mtime = index_file_mtime(repo.index_path());
    let mut extra = DiffExtra::default();
    let mut files = Vec::new();
    let mut unmodified = Vec::new();

    if pathspec.map_or(false, |p| p.has_attrs()) {
        extra.attrs =
            crate::cmd::pathspec::load_repo_attributes_for_pathspec(repo, Some(index), tree_id)
                .ok();
    }

    let mut tree_entries = BTreeMap::new();
    if let Some(tid) = tree_id {
        flatten_tree(odb, tid, b"", pathspec, extra.attrs.as_ref(), &mut tree_entries)?;
    }

    let mut idx_by_path: BTreeMap<Vec<u8>, Vec<&rgit_index_worktree::IndexEntry>> = BTreeMap::new();
    for entry in index.entries() {
        let is_dir = is_gitlink_mode(Some(entry.mode()));
        if !pathspec_matches_path(pathspec, entry.path(), is_dir, extra.attrs.as_ref()) {
            continue;
        }
        idx_by_path
            .entry(entry.path().to_vec())
            .or_default()
            .push(entry);
    }

    let all_paths: BTreeSet<Vec<u8>> = tree_entries
        .keys()
        .chain(idx_by_path.keys())
        .cloned()
        .collect();

    for path in all_paths {
        let tree_side = tree_entries.get(&path).copied();
        let idx_entries = idx_by_path.get(&path);

        // Determine worktree side using the index stat cache to avoid reading clean files.
        // For unmerged index entries (`stage > 0`), `git diff <tree>` / `git diff-index <tree>`
        // compares `<tree>` directly against the working tree content (unlike `--cached`, which
        // reports `* Unmerged path`).
        let new_side: Option<(u32, ObjectId, Option<Vec<u8>>, bool, bool)> = match idx_entries {
            None => None,
            Some(entries) if entries.iter().any(|e| e.stage() > 0) => {
                let fallback_mode = entries
                    .iter()
                    .find(|e| e.stage() == 2)
                    .or_else(|| entries.first())
                    .map(|e| e.mode())
                    .unwrap_or(0o100644);
                match read_worktree_entry(
                    wt,
                    repo.paths().git_dir(),
                    &path,
                    fallback_mode,
                    cli_opts.file_mode,
                )? {
                    None => None,
                    Some((wt_mode, raw_bytes, sub_oid)) => {
                        let wt_bytes = maybe_clean_worktree_crlf(
                            repo, &mut extra, &path, wt_mode, raw_bytes, None,
                        );
                        let wt_id = sub_oid
                            .unwrap_or_else(|| hash_object(ObjectKind::Blob, &wt_bytes));
                        extra.blobs.entry(wt_id).or_insert_with(|| wt_bytes.clone());
                        let stat_dirty_plumbing = cli_opts.plumbing && !need_hunks;
                        Some((wt_mode, wt_id, Some(wt_bytes), true, stat_dirty_plumbing))
                    }
                }
            }
            Some(entries) => {
                let entry = entries[0];
                if entry.flags().assume_unchanged() || entry.flags().skip_worktree() {
                    Some((entry.mode(), *entry.id(), None, false, false))
                } else if is_gitlink_mode(Some(entry.mode())) {
                    let full = wt.join(String::from_utf8_lossy(&path).as_ref());
                    if let Some(sub_oid) = read_gitlink_head(&full) {
                        let dirty = sub_oid != *entry.id();
                        Some((0o160000, sub_oid, None, dirty, false))
                    } else {
                        Some((0o160000, *entry.id(), None, false, false))
                    }
                } else {
                    let stat_state = classify_worktree_index_stat(
                        wt,
                        entry,
                        idx_mtime,
                        cli_opts.file_mode,
                        cli_opts.trust_ctime,
                    );
                    if stat_state == WorktreeStatState::Clean {
                        Some((entry.mode(), *entry.id(), None, false, false))
                    } else {
                        match read_worktree_entry(
                            wt,
                            repo.paths().git_dir(),
                            &path,
                            entry.mode(),
                            cli_opts.file_mode,
                        )? {
                            None => {
                                if cli_opts.match_missing {
                                    Some((entry.mode(), *entry.id(), None, false, false))
                                } else {
                                    None
                                }
                            }
                            Some((wt_mode, raw_bytes, sub_oid)) => {
                                let idx_oid = if entry.flags().intent_to_add() {
                                    None
                                } else {
                                    Some(entry.id())
                                };
                                let wt_bytes = maybe_clean_worktree_crlf(
                                    repo, &mut extra, &path, wt_mode, raw_bytes, idx_oid,
                                );
                                let wt_id = sub_oid
                                    .unwrap_or_else(|| hash_object(ObjectKind::Blob, &wt_bytes));
                                let dirty = wt_mode != entry.mode()
                                    || wt_id != *entry.id()
                                    || entry.flags().intent_to_add();
                                if dirty {
                                    extra.blobs.entry(wt_id).or_insert_with(|| wt_bytes.clone());
                                }
                                let stat_dirty_plumbing = cli_opts.plumbing
                                    && stat_state == WorktreeStatState::StatDirty;
                                Some((wt_mode, wt_id, Some(wt_bytes), dirty, stat_dirty_plumbing))
                            }
                        }
                    }
                }
            }
        };

        match (tree_side, new_side) {
            (None, None) => {}
            (Some((om, oid)), None) => {
                let old_bytes = if need_hunks {
                    extra.require_payload(Some(odb), Some(om), Some(&oid))?
                } else {
                    Vec::new()
                };
                files.push(build_diff_file_from_payloads(
                    Some(path),
                    None,
                    Some(om),
                    None,
                    Some(oid),
                    None,
                    &old_bytes,
                    b"",
                    DiffStatus::Deleted,
                    cli_opts,
                    &diff_opts,
                    need_hunks,
                )?);
            }
            (None, Some((nm, nid, wt_bytes_opt, dirty, _))) => {
                if dirty {
                    extra.dirty_worktree_new.insert(path.clone());
                }
                let new_bytes = if need_hunks {
                    match wt_bytes_opt {
                        Some(b) => b,
                        None => extra.require_payload(Some(odb), Some(nm), Some(&nid))?,
                    }
                } else {
                    Vec::new()
                };
                files.push(build_diff_file_from_payloads(
                    None,
                    Some(path),
                    None,
                    Some(nm),
                    None,
                    Some(nid),
                    b"",
                    &new_bytes,
                    DiffStatus::Added,
                    cli_opts,
                    &diff_opts,
                    need_hunks,
                )?);
            }
            (Some((om, oid)), Some((nm, nid, wt_bytes_opt, dirty, stat_dirty_plumbing))) => {
                if om == nm && oid == nid {
                    if stat_dirty_plumbing {
                        extra.dirty_worktree_new.insert(path.clone());
                        files.push(DiffFile {
                            old_path: Some(path.clone()),
                            new_path: Some(path),
                            old_mode: Some(om),
                            new_mode: Some(nm),
                            old_id: Some(oid),
                            new_id: Some(nid),
                            status: DiffStatus::Modified,
                            similarity: None,
                            hunks: Vec::new(),
                            binary: false,
                        });
                        continue;
                    }
                    if cli_opts.find_copies_harder {
                        unmodified.push(UnmodifiedSource {
                            path,
                            mode: om,
                            id: oid,
                        });
                    }
                    continue;
                }
                if dirty {
                    extra.dirty_worktree_new.insert(path.clone());
                }
                let (old_bytes, new_bytes) = if need_hunks {
                    let ob = extra.require_payload(Some(odb), Some(om), Some(&oid))?;
                    let nb = match wt_bytes_opt {
                        Some(b) => b,
                        None => extra.require_payload(Some(odb), Some(nm), Some(&nid))?,
                    };
                    (ob, nb)
                } else {
                    (Vec::new(), Vec::new())
                };
                let status = if (om & 0o170000) != (nm & 0o170000) {
                    DiffStatus::TypeChanged
                } else {
                    DiffStatus::Modified
                };
                files.push(build_diff_file_from_payloads(
                    Some(path.clone()),
                    Some(path),
                    Some(om),
                    Some(nm),
                    Some(oid),
                    Some(nid),
                    &old_bytes,
                    &new_bytes,
                    status,
                    cli_opts,
                    &diff_opts,
                    need_hunks,
                )?);
            }
        }
    }

    if !files.is_empty() && extra.attrs.is_none() {
        extra.attrs = load_worktree_attrs(repo);
    }

    transform_diff_files(
        &mut files,
        Some(repo),
        Some(odb),
        &mut extra,
        &unmodified,
        cli_opts,
        &diff_opts,
        false,
        need_hunks,
    )?;

    Ok((files, extra))
}

/// Collects a tree-to-index diff (`--cached` / `--staged` / `diff-index --cached`).
/// Never touches working tree files (except `.gitattributes` when changed files exist).
pub(crate) fn collect_tree_to_index_diff(
    repo: &Repo,
    tree_id: Option<&ObjectId>,
    index: &Index,
    pathspec: Option<DiffPathspec<'_>>,
    cli_opts: &DiffCliOpts,
    need_hunks: bool,
) -> Result<(Vec<DiffFile>, DiffExtra), CliError> {
    let odb = repo.odb();
    let empty_tree = empty_tree_oid();
    let tree_id = tree_id.filter(|id| **id != empty_tree);
    let lib_ps = match pathspec {
        Some(p) => p.to_lib_pathspec()?,
        None => None,
    };
    let diff_opts = cli_opts.to_diff_options(lib_ps);
    let mut extra = DiffExtra::default();

    let mut core_opts = diff_opts.clone();
    // Run rename/copy detection in `transform_diff_files` so `-B` and `--find-copies-harder` work.
    core_opts.detect_renames = false;
    core_opts.detect_copies = false;

    let mut files = diff_tree_to_index(odb, tree_id, index, &core_opts)?;
    if pathspec.map_or(false, |p| p.has_attrs()) {
        extra.attrs =
            crate::cmd::pathspec::load_repo_attributes_for_pathspec(repo, Some(index), tree_id)
                .ok();
    }
    filter_files_with_cli_pathspec(&mut files, pathspec, extra.attrs.as_ref());

    if !files.is_empty() && extra.attrs.is_none() {
        extra.attrs = load_worktree_attrs(repo);
    }

    // Filter out intent-to-add entries when `--ita-invisible-in-index` is requested (or default
    // for `git diff --cached`).
    if cli_opts.ita_invisible_in_index || !cli_opts.plumbing {
        let ita_paths: HashSet<&[u8]> = index
            .entries()
            .iter()
            .filter(|e| e.flags().intent_to_add())
            .map(|e| e.path())
            .collect();
        if !ita_paths.is_empty() {
            files.retain(|f| {
                if f.status == DiffStatus::Added {
                    if let Some(np) = f.new_path.as_deref() {
                        return !ita_paths.contains(np);
                    }
                }
                true
            });
        }
    }

    if need_hunks
        && (cli_opts.ignore_space_at_eol
            || cli_opts.ignore_cr_at_eol
            || !cli_opts.anchored.is_empty()
            || !cli_opts.indent_heuristic
            || !cli_opts.ignore_matching_lines.is_empty())
    {
        recompute_hunks_for_extended_flags(&mut files, Some(odb), &extra, cli_opts, &diff_opts)?;
    }

    let unmod = if !cli_opts.no_renames
        && cli_opts.detect_copies.is_some()
        && cli_opts.find_copies_harder
    {
        collect_unmodified_from_tree(odb, tree_id, &files, pathspec, extra.attrs.as_ref())?
    } else {
        Vec::new()
    };

    transform_diff_files(
        &mut files,
        Some(repo),
        Some(odb),
        &mut extra,
        &unmod,
        cli_opts,
        &diff_opts,
        false,
        need_hunks,
    )?;

    Ok((files, extra))
}

// ---------------------------------------------------------------------------
// 5. `--no-index` collection
// ---------------------------------------------------------------------------

pub(crate) fn read_no_index_single(path: &str) -> Result<Option<(u32, Vec<u8>)>, CliError> {
    if path == "-" {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        return Ok(Some((0o100644, buf)));
    }
    if path == "/dev/null" {
        return Ok(None);
    }
    let p = Path::new(path);
    let meta = match fs::symlink_metadata(p) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(CliError::from(e)),
    };
    let mode = canonical_mode_from_metadata(&meta).unwrap_or(0o100644);
    if (mode & 0o170000) == 0o120000 {
        let target = fs::read_link(p)?;
        #[cfg(unix)]
        let bytes = {
            use std::os::unix::ffi::OsStrExt;
            target.as_os_str().as_bytes().to_vec()
        };
        #[cfg(not(unix))]
        let bytes = target.to_string_lossy().as_bytes().to_vec();
        Ok(Some((0o120000, bytes)))
    } else {
        let bytes = fs::read(p)?;
        Ok(Some((mode, bytes)))
    }
}

fn walk_dir_no_index(
    root: &Path,
    rel: &str,
    out: &mut BTreeMap<Vec<u8>, (u32, Vec<u8>)>,
) -> Result<(), CliError> {
    let dir_path = if rel.is_empty() {
        root.to_path_buf()
    } else {
        root.join(rel)
    };
    let mut entries: Vec<_> = fs::read_dir(&dir_path)?
        .collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let child_rel = if rel.is_empty() {
            name_str.into_owned()
        } else {
            format!("{}/{}", rel, name_str)
        };
        let child_full = entry.path();
        let meta = fs::symlink_metadata(&child_full)?;
        if meta.file_type().is_dir() {
            walk_dir_no_index(root, &child_rel, out)?;
        } else if meta.file_type().is_symlink() {
            let target = fs::read_link(&child_full)?;
            #[cfg(unix)]
            let bytes = {
                use std::os::unix::ffi::OsStrExt;
                target.as_os_str().as_bytes().to_vec()
            };
            #[cfg(not(unix))]
            let bytes = target.to_string_lossy().as_bytes().to_vec();
            out.insert(child_rel.into_bytes(), (0o120000, bytes));
        } else {
            let mode = canonical_mode_from_metadata(&meta).unwrap_or(0o100644);
            let bytes = fs::read(&child_full)?;
            out.insert(child_rel.into_bytes(), (mode, bytes));
        }
    }
    Ok(())
}

/// Returns true if `arg` refers to a filesystem path outside `work_tree` (relative to `cwd`).
pub(crate) fn path_is_outside_worktree(cwd: &Path, work_tree: &Path, arg: &str) -> bool {
    if arg == "-" || arg == "/dev/null" {
        return false;
    }
    let abs = if Path::new(arg).is_absolute() {
        Path::new(arg).to_path_buf()
    } else {
        cwd.join(arg)
    };
    let norm_abs = normalize_lexically(&abs);
    let norm_wt = normalize_lexically(work_tree);
    if norm_abs.starts_with(&norm_wt) {
        return false;
    }
    // Also check canonicalized forms (handles macOS `/var` -> `/private/var` symlinks).
    if let Ok(canon_wt) = fs::canonicalize(work_tree) {
        if let Ok(canon_abs) = fs::canonicalize(&abs) {
            return !canon_abs.starts_with(&canon_wt);
        }
        if let Some(parent) = abs.parent() {
            if let Ok(canon_parent) = fs::canonicalize(parent) {
                if let Some(name) = abs.file_name() {
                    return !canon_parent.join(name).starts_with(&canon_wt);
                }
            }
        }
    }
    true
}

fn normalize_lexically(p: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Collects a `--no-index` diff between two arbitrary filesystem paths (or `-` / `/dev/null`),
/// returning `(files, extra, finalized_opts, optional_loaded_config)`.
pub(crate) fn collect_no_index_diff(
    global: &GlobalOpts,
    mut opts: DiffCliOpts,
    paths: &[String],
    preloaded_config: Option<&Config>,
    chdirs_applied: bool,
) -> Result<(Vec<DiffFile>, DiffExtra, DiffCliOpts, Option<Config>), CliError> {
    if !chdirs_applied {
        Repo::apply_chdirs(global)?;
    }
    if paths.len() != 2 {
        return Err(CliError::usage(
            "usage: git diff --no-index [<options>] <path> <path>",
        ));
    }
    let loaded_config = if preloaded_config.is_none() {
        let mut g_no_chdir = global.clone();
        g_no_chdir.chdirs.clear();
        Repo::open_with_config_only(&g_no_chdir).ok()
    } else {
        None
    };
    let config_ref = preloaded_config.or(loaded_config.as_ref());
    if let Some(cfg) = config_ref {
        opts.apply_config(cfg, true)?;
    }
    // `--no-index` implies `--exit-code`.
    opts.exit_code = true;
    opts.recursive = true;

    let mut p1 = paths[0].clone();
    let mut p2 = paths[1].clone();

    let is_dir1 = p1 != "-" && p1 != "/dev/null" && Path::new(&p1).is_dir();
    let is_dir2 = p2 != "-" && p2 != "/dev/null" && Path::new(&p2).is_dir();

    // If one side is a directory and the other is a file, join the file's basename onto the dir.
    if is_dir1 && !is_dir2 && p2 != "-" && p2 != "/dev/null" {
        if let Some(base) = Path::new(&p2).file_name() {
            p1 = Path::new(&p1).join(base).to_string_lossy().into_owned();
        }
    } else if is_dir2 && !is_dir1 && p1 != "-" && p1 != "/dev/null" {
        if let Some(base) = Path::new(&p1).file_name() {
            p2 = Path::new(&p2).join(base).to_string_lossy().into_owned();
        }
    }

    let both_dirs = p1 != "-" && p2 != "-" && Path::new(&p1).is_dir() && Path::new(&p2).is_dir();
    let diff_opts = opts.to_diff_options(None);
    let mut extra = DiffExtra {
        no_index: true,
        attrs: crate::cmd::diff_userdiff::load_no_index_attrs(global, config_ref),
        ..DiffExtra::default()
    };
    let mut files = Vec::new();
    let need_hunks = true;

    if both_dirs {
        let mut m1 = BTreeMap::new();
        let mut m2 = BTreeMap::new();
        walk_dir_no_index(Path::new(&p1), "", &mut m1)?;
        walk_dir_no_index(Path::new(&p2), "", &mut m2)?;
        let all_keys: BTreeSet<Vec<u8>> = m1.keys().chain(m2.keys()).cloned().collect();
        let p1_trim = p1.trim_end_matches('/');
        let p2_trim = p2.trim_end_matches('/');
        for rel in all_keys {
            let rel_s = String::from_utf8_lossy(&rel);
            let old_disp = format!("{}/{}", p1_trim, rel_s).into_bytes();
            let new_disp = format!("{}/{}", p2_trim, rel_s).into_bytes();
            match (m1.remove(&rel), m2.remove(&rel)) {
                (Some((om, ob)), None) => {
                    let oid = extra.insert_blob(ob.clone());
                    files.push(build_diff_file_from_payloads(
                        Some(old_disp),
                        None,
                        Some(om),
                        None,
                        Some(oid),
                        None,
                        &ob,
                        b"",
                        DiffStatus::Deleted,
                        &opts,
                        &diff_opts,
                        need_hunks,
                    )?);
                }
                (None, Some((nm, nb))) => {
                    let nid = extra.insert_blob(nb.clone());
                    files.push(build_diff_file_from_payloads(
                        None,
                        Some(new_disp),
                        None,
                        Some(nm),
                        None,
                        Some(nid),
                        b"",
                        &nb,
                        DiffStatus::Added,
                        &opts,
                        &diff_opts,
                        need_hunks,
                    )?);
                }
                (Some((om, ob)), Some((nm, nb))) => {
                    let oid = extra.insert_blob(ob.clone());
                    let nid = extra.insert_blob(nb.clone());
                    if om == nm && oid == nid {
                        continue;
                    }
                    let status = if (om & 0o170000) != (nm & 0o170000) {
                        DiffStatus::TypeChanged
                    } else {
                        DiffStatus::Modified
                    };
                    files.push(build_diff_file_from_payloads(
                        Some(old_disp),
                        Some(new_disp),
                        Some(om),
                        Some(nm),
                        Some(oid),
                        Some(nid),
                        &ob,
                        &nb,
                        status,
                        &opts,
                        &diff_opts,
                        need_hunks,
                    )?);
                }
                (None, None) => {}
            }
        }
    } else {
        let s1 = read_no_index_single(&p1)?;
        let s2 = read_no_index_single(&p2)?;
        if s1.is_none() && p1 != "/dev/null" {
            return Err(CliError::fatal(format!("Could not access '{}'", p1)));
        }
        if s2.is_none() && p2 != "/dev/null" {
            return Err(CliError::fatal(format!("Could not access '{}'", p2)));
        }
        let clean_p1 = p1.trim_start_matches("./").as_bytes().to_vec();
        let clean_p2 = p2.trim_start_matches("./").as_bytes().to_vec();
        match (s1, s2) {
            (None, None) => {}
            (Some((om, ob)), None) => {
                let oid = extra.insert_blob(ob.clone());
                files.push(build_diff_file_from_payloads(
                    Some(clean_p1),
                    None,
                    Some(om),
                    None,
                    Some(oid),
                    None,
                    &ob,
                    b"",
                    DiffStatus::Deleted,
                    &opts,
                    &diff_opts,
                    need_hunks,
                )?);
            }
            (None, Some((nm, nb))) => {
                let nid = extra.insert_blob(nb.clone());
                files.push(build_diff_file_from_payloads(
                    None,
                    Some(clean_p2),
                    None,
                    Some(nm),
                    None,
                    Some(nid),
                    b"",
                    &nb,
                    DiffStatus::Added,
                    &opts,
                    &diff_opts,
                    need_hunks,
                )?);
            }
            (Some((om, ob)), Some((nm, nb))) => {
                let oid = extra.insert_blob(ob.clone());
                let nid = extra.insert_blob(nb.clone());
                if om != nm || oid != nid {
                    let status = if (om & 0o170000) != (nm & 0o170000) {
                        DiffStatus::TypeChanged
                    } else {
                        DiffStatus::Modified
                    };
                    files.push(build_diff_file_from_payloads(
                        Some(clean_p1),
                        Some(clean_p2),
                        Some(om),
                        Some(nm),
                        Some(oid),
                        Some(nid),
                        &ob,
                        &nb,
                        status,
                        &opts,
                        &diff_opts,
                        need_hunks,
                    )?);
                }
            }
        }
    }

    transform_diff_files(
        &mut files,
        None,
        None,
        &mut extra,
        &[],
        &opts,
        &diff_opts,
        false,
        need_hunks,
    )?;

    Ok((files, extra, opts, loaded_config))
}

// ---------------------------------------------------------------------------
// 6. Blob-to-blob & blob-to-file diff collection
// ---------------------------------------------------------------------------

pub(crate) struct BlobSpec {
    pub(crate) display_path: Vec<u8>,
    pub(crate) mode: u32,
    pub(crate) id: ObjectId,
    pub(crate) data: Vec<u8>,
    pub(crate) has_path: bool,
}

/// Resolves `<rev>:<path>` (retrieving tree entry mode + display path), `:stage:path` / `:path`
/// index entries, or raw blob OID using `cmd::rev_parse::resolve_rev_extended`.
pub(crate) fn resolve_blob_spec(repo: &Repo, expr: &str) -> Result<Option<BlobSpec>, CliError> {
    let odb = repo.odb();
    // Handle index stage expressions like `:3:uno`, `:2:file`, `:0:foo`, `:foo`.
    if let Some(rest) = expr.strip_prefix(':') {
        if !rest.starts_with('(') {
            if let Ok(index) = repo.index() {
                let (stage_opt, path_str) = if let Some((st, p)) = rest.split_once(':') {
                    if st.len() == 1 && matches!(st.as_bytes()[0], b'0'..=b'3') {
                        (Some(st.as_bytes()[0] - b'0'), p)
                    } else {
                        (None, rest)
                    }
                } else {
                    (None, rest)
                };
                if !path_str.is_empty() {
                    let path_bytes = path_str.as_bytes();
                    let entry = match stage_opt {
                        Some(st) => index.get(path_bytes, st),
                        None => index
                            .get(path_bytes, 0)
                            .or_else(|| index.get(path_bytes, 2))
                            .or_else(|| index.get(path_bytes, 3))
                            .or_else(|| index.get(path_bytes, 1)),
                    };
                    if let Some(ent) = entry {
                        if let Some(obj) = odb.read(ent.id())? {
                            if obj.kind() == ObjectKind::Blob {
                                return Ok(Some(BlobSpec {
                                    display_path: path_bytes.to_vec(),
                                    mode: ent.mode(),
                                    id: *ent.id(),
                                    data: obj.into_data(),
                                    has_path: true,
                                }));
                            }
                        }
                    }
                }
            }
        }
    }

    // Try `<treeish>:<path>` first so we preserve tree entry mode & filename.
    if let Some((tree_expr, path_expr)) = expr.split_once(':') {
        if !tree_expr.is_empty() && !path_expr.is_empty() {
            if let Ok(tree_oid) =
                resolve_rev_extended(repo, None, tree_expr).and_then(|o| peel_to_tree(odb, &o))
            {
                if let Some((mode, oid)) = lookup_tree_entry(odb, &tree_oid, path_expr)? {
                    if let Some(obj) = odb.read(&oid)? {
                        if obj.kind() == ObjectKind::Blob {
                            return Ok(Some(BlobSpec {
                                display_path: path_expr.as_bytes().to_vec(),
                                mode,
                                id: oid,
                                data: obj.into_data(),
                                has_path: true,
                            }));
                        }
                    }
                }
            }
        }
    }

    // Fallback: resolve as generic object and check if it is a Blob.
    if let Ok(oid) = resolve_rev_extended(repo, None, expr) {
        if let Some(obj) = odb.read(&oid)? {
            if obj.kind() == ObjectKind::Blob {
                return Ok(Some(BlobSpec {
                    display_path: expr.as_bytes().to_vec(),
                    mode: 0o100644,
                    id: oid,
                    data: obj.into_data(),
                    has_path: false,
                }));
            }
        }
    }

    Ok(None)
}

fn lookup_tree_entry(
    odb: &Odb,
    tree_id: &ObjectId,
    rel_path: &str,
) -> Result<Option<(u32, ObjectId)>, CliError> {
    let parts: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        return Ok(None);
    }
    let mut cur_tree = *tree_id;
    for (i, comp) in parts.iter().enumerate() {
        let tree = load_tree_obj(odb, Some(&cur_tree))?;
        let Some(entry) = tree.entries().iter().find(|e| e.name() == comp.as_bytes()) else {
            return Ok(None);
        };
        if i + 1 == parts.len() {
            return Ok(Some((entry.mode().to_octal(), *entry.id())));
        }
        if !entry.mode().is_tree() {
            return Ok(None);
        }
        cur_tree = *entry.id();
    }
    Ok(None)
}

/// Collects a blob-to-blob or blob-to-worktree-file diff.
pub(crate) fn collect_blob_diff(
    repo: &Repo,
    mut b1: BlobSpec,
    mut b2: BlobSpec,
    opts: &DiffCliOpts,
) -> Result<(Vec<DiffFile>, DiffExtra), CliError> {
    if !b1.has_path && b2.has_path {
        b1.display_path = b2.display_path.clone();
        b1.mode = b2.mode;
    } else if b1.has_path && !b2.has_path {
        b2.display_path = b1.display_path.clone();
        b2.mode = b1.mode;
    }
    let diff_opts = opts.to_diff_options(None);
    let mut extra = DiffExtra::default();
    extra.blobs.insert(b1.id, b1.data.clone());
    extra.blobs.insert(b2.id, b2.data.clone());

    let mut files = Vec::new();
    if b1.mode != b2.mode || b1.id != b2.id {
        let status = if (b1.mode & 0o170000) != (b2.mode & 0o170000) {
            DiffStatus::TypeChanged
        } else {
            DiffStatus::Modified
        };
        files.push(build_diff_file_from_payloads(
            Some(b1.display_path),
            Some(b2.display_path),
            Some(b1.mode),
            Some(b2.mode),
            Some(b1.id),
            Some(b2.id),
            &b1.data,
            &b2.data,
            status,
            opts,
            &diff_opts,
            true,
        )?);
    }

    transform_diff_files(
        &mut files,
        Some(repo),
        Some(repo.odb()),
        &mut extra,
        &[],
        opts,
        &diff_opts,
        true,
        true,
    )?;

    Ok((files, extra))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::diff_opts::strip_relative_prefix;

    #[test]
    fn split_diff_range_handles_commits_blobs_and_rejects_fs_paths() {
        assert_eq!(split_diff_range("A..B"), Some(("A", "B", false)));
        assert_eq!(split_diff_range("A...B"), Some(("A", "B", true)));
        assert_eq!(split_diff_range("..HEAD"), Some(("", "HEAD", false)));
        assert_eq!(
            split_diff_range("HEAD:one..HEAD:two"),
            Some(("HEAD:one", "HEAD:two", false))
        );
        assert_eq!(split_diff_range("../foo"), None);
        assert_eq!(split_diff_range("dir/../bar"), None);
    }

    #[test]
    fn diff_pathspec_cli_respects_wildcards_and_trailing_slash() {
        let g = GlobalOpts::default();
        let ps = CliPathspec::parse(&g, "", &["path2/".to_string()], CliPathspecFlags::prefer_full())
            .unwrap();
        let dp = Some(DiffPathspec::Cli(&ps));
        assert!(!pathspec_matches_path(dp, b"path2", false, None));
        assert!(pathspec_matches_path(dp, b"path2", true, None));
        assert!(pathspec_matches_path(dp, b"path2/file", false, None));
        assert!(pathspec_matches_dir(dp, b"path2"));
        assert!(!pathspec_matches_dir(dp, b"path3"));
    }

    #[test]
    fn relative_prefix_distinguishes_trailing_slash_vs_raw_prefix() {
        assert_eq!(
            strip_relative_prefix(b"subdir/file2", b"subdir/"),
            Some(b"file2".to_vec())
        );
        assert_eq!(strip_relative_prefix(b"subdir2/file2", b"subdir/"), None);
        assert_eq!(
            strip_relative_prefix(b"subdir/file2", b"sub"),
            Some(b"dir/file2".to_vec())
        );
        assert_eq!(
            strip_relative_prefix(b"subdir/file2", b"subdir"),
            Some(b"file2".to_vec())
        );
    }
}
