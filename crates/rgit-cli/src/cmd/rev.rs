//! Revision parsing, graph walking, log, show, and history subcommands:
//! `rev-parse`, `rev-list`, `shortlog`, `merge-base`, `log`, `whatchanged`, `show`,
//! `name-rev`, `describe`, `show-branch`, `cherry`, `patch-id`, `format-patch`.

use crate::cli_util::{
    abbrev_oid, build_pathspec, normalize_repo_pathspec_args, peel_to_commit, peel_to_tree,
    CliError, IdentResolver,
};
#[cfg(test)]
use crate::cli_util::{empty_tree_oid, resolve_rev_with_index};
use crate::cmd::diff::{
    parse_diff_opt, render_commit_diff, render_commit_per_parent_diffs, render_tree_diff,
    DiffCliOpts,
};
use crate::cmd::diff_opts::{parse_diff_merges_value, DiffMergesMode};
use crate::cmd::line_log::{run_line_log, validate_pickaxe_opts};
use crate::cmd::pretty::{
    contains_decoration_placeholder, display_width, format_raw_commit_cli_bytes,
    lookup_tree_path_oid, resolve_pretty_alias_checked, write_pretty_commit_record_with_sep,
    CliFormatContext, DecorateMode, DecorationMap, LenientCommit,
};
#[cfg(test)]
use crate::cmd::pretty::{expand_tabs_in_text, format_commit_cli};
use crate::cmd::rev_list::{
    add_sha1_to_sum, cmd_rev_list, cmd_shortlog, collect_all_refs, commit_passes_filters,
    compute_commit_patch_id, compute_symmetric_side_info, feed_patch_id_line, glob_match,
    has_post_commit_filters, parse_walk_args, read_commit_time, ref_pattern_matches,
    resolve_ref_entry, CommitGraph,
};
#[cfg(test)]
use crate::cmd::rev_list::estimate_bisect_steps;
pub(crate) use crate::cmd::rev_list::{
    commit_passes_filters_ignoring_age, emit_rev_list_commit, WalkOpts,
};
use crate::cmd::rev_parse::{
    cmd_rev_parse, resolve_full_refname, resolve_rev_extended, resolve_upstream_refname,
    split_range_expr,
};
use crate::cmd::rev_simplify::{needs_history_simplification, run_simplified_walk};
pub(crate) use crate::cmd::rev_parse::parse_rev_spec_extended;
#[cfg(test)]
use crate::cmd::rev_parse::emit_rev_parse_arg;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_hash_zlib::Sha1;
use rgit_index_worktree::{status as worktree_status, Index, StatusOptions};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Head, IgnoreStack, Pathspec};
use rgit_revwalk_diff::{
    diff_trees_with_rename_options, fork_point, format_tag_with_context,
    format_timestamp, independent, is_ancestor, merge_base, merge_base_all,
    merge_base_octopus, merge_bases_many, DiffOptions, DiffStatus, IndexView,
    Order, PrettyContext, PrettyOptions, RevWalk,
};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;

/// Dispatches revision and history subcommands.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "rev-parse" => cmd_rev_parse(opts, args),
        "rev-list" => cmd_rev_list(opts, args),
        "merge-base" => cmd_merge_base(opts, args),
        "log" => cmd_log(opts, args, false),
        "whatchanged" => cmd_log(opts, args, true),
        "shortlog" => cmd_shortlog(opts, args),
        "show" => cmd_show(opts, args),
        "name-rev" => cmd_name_rev(opts, args),
        "describe" => cmd_describe(opts, args),
        "show-branch" => crate::cmd::show_branch::cmd_show_branch(opts, args),
        "cherry" => cmd_cherry(opts, args),
        "patch-id" => cmd_patch_id(opts, args),
        "format-patch" => cmd_format_patch(opts, args),
        _ => Err(CliError::usage(format!(
            "git: '{}' is not a git command",
            command
        ))),
    }
}

// ===========================================================================
// Shared helpers: glob matching, ref collection, extended rev resolution,
// decorations, pretty formatting, and patch-id calculation.
// ===========================================================================

fn current_head_refname(repo: &Repo) -> Option<String> {
    match repo.refs().read_head().ok()? {
        Head::Attached { refname, .. } | Head::Unborn { refname } => Some(refname),
        Head::Detached { .. } => None,
    }
}

pub(crate) fn load_index_view_if_needed(repo: &Repo, expr: &str) -> Option<Index> {
    if expr.starts_with(':') {
        repo.index().ok()
    } else {
        None
    }
}

fn is_zero_oid(oid: &ObjectId) -> bool {
    *oid == ObjectId::from_bytes([0u8; 20])
}

// ===========================================================================
// 2. `merge-base`
// ===========================================================================

fn cmd_merge_base(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let mut show_all = false;
    let mut octopus = false;
    let mut is_ancestor_mode = false;
    let mut independent_mode = false;
    let mut fork_point_mode = false;
    let mut revs: Vec<String> = Vec::new();
    let mut after_dashdash = false;

    for arg in args {
        if after_dashdash {
            revs.push(arg.clone());
            continue;
        }
        match arg.as_str() {
            "--" => after_dashdash = true,
            "-a" | "--all" => show_all = true,
            "--octopus" => octopus = true,
            "--is-ancestor" => is_ancestor_mode = true,
            "--independent" => independent_mode = true,
            "--fork-point" => fork_point_mode = true,
            other if other.starts_with('-') => {
                return Err(CliError::usage(format!(
                    "unknown option '{}' for merge-base",
                    other
                )));
            }
            _ => revs.push(arg.clone()),
        }
    }

    let odb = repo.odb();

    if is_ancestor_mode {
        if revs.len() != 2 {
            return Err(CliError::usage(
                "usage: git merge-base --is-ancestor <commit> <commit>",
            ));
        }
        let a = peel_to_commit(odb, &resolve_rev_extended(&repo, None, &revs[0])?)?;
        let b = peel_to_commit(odb, &resolve_rev_extended(&repo, None, &revs[1])?)?;
        return Ok(if is_ancestor(odb, &a, &b)? { 0 } else { 1 });
    }

    if independent_mode {
        if revs.is_empty() {
            return Err(CliError::usage(
                "usage: git merge-base --independent <commit>...",
            ));
        }
        let mut oids = Vec::with_capacity(revs.len());
        for r in &revs {
            oids.push(peel_to_commit(odb, &resolve_rev_extended(&repo, None, r)?)?);
        }
        let result = independent(odb, &oids)?;
        for id in result {
            println!("{}", id);
        }
        return Ok(0);
    }

    if fork_point_mode {
        if revs.is_empty() || revs.len() > 2 {
            return Err(CliError::usage(
                "usage: git merge-base --fork-point <ref> [<commit>]",
            ));
        }
        let ref_arg = &revs[0];
        let commit_arg = revs.get(1).map(|s| s.as_str()).unwrap_or("HEAD");
        let commit_id = peel_to_commit(odb, &resolve_rev_extended(&repo, None, commit_arg)?)?;
        let full_ref = resolve_full_refname(&repo, ref_arg)?
            .unwrap_or_else(|| ref_arg.clone());
        let tip_id = peel_to_commit(odb, &resolve_rev_extended(&repo, None, ref_arg)?)?;

        let mut reflog_oids = Vec::new();
        if let Ok(entries) = repo.refs().reflog(&full_ref) {
            for e in entries.iter().rev() {
                if !is_zero_oid(e.new_id()) {
                    if let Ok(cid) = peel_to_commit(odb, e.new_id()) {
                        if !reflog_oids.contains(&cid) {
                            reflog_oids.push(cid);
                        }
                    }
                }
                if !is_zero_oid(e.old()) {
                    if let Ok(cid) = peel_to_commit(odb, e.old()) {
                        if !reflog_oids.contains(&cid) {
                            reflog_oids.push(cid);
                        }
                    }
                }
            }
        }
        if !reflog_oids.contains(&tip_id) {
            reflog_oids.insert(0, tip_id);
        }
        match fork_point(odb, &reflog_oids, &commit_id)? {
            Some(fp) => {
                println!("{}", fp);
                return Ok(0);
            }
            None => return Ok(1),
        }
    }

    if octopus {
        if revs.is_empty() {
            return Err(CliError::usage(
                "usage: git merge-base --octopus <commit>...",
            ));
        }
        let mut oids = Vec::with_capacity(revs.len());
        for r in &revs {
            oids.push(peel_to_commit(odb, &resolve_rev_extended(&repo, None, r)?)?);
        }
        let bases = merge_base_octopus(odb, &oids)?;
        if bases.is_empty() {
            return Ok(1);
        }
        if show_all {
            for b in bases {
                println!("{}", b);
            }
        } else {
            println!("{}", bases[0]);
        }
        return Ok(0);
    }

    // Standard merge-base: 2 or more commits.
    if revs.len() < 2 {
        return Err(CliError::usage(
            "usage: git merge-base [-a | --all] <commit> <commit>...",
        ));
    }
    let mut oids = Vec::with_capacity(revs.len());
    for r in &revs {
        oids.push(peel_to_commit(odb, &resolve_rev_extended(&repo, None, r)?)?);
    }
    let bases = if oids.len() == 2 {
        if show_all {
            merge_base_all(odb, &oids[0], &oids[1])?
        } else {
            match merge_base(odb, &oids[0], &oids[1])? {
                Some(b) => vec![b],
                None => Vec::new(),
            }
        }
    } else {
        merge_bases_many(odb, &oids[0], &oids[1..])?
    };

    if bases.is_empty() {
        return Ok(1);
    }
    if show_all {
        for b in bases {
            println!("{}", b);
        }
    } else {
        println!("{}", bases[0]);
    }
    Ok(0)
}

pub(crate) fn cmd_log(opts: &GlobalOpts, args: &[String], whatchanged: bool) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let mut w = parse_walk_args(&repo, opts, args, true)?;
    w.diff_opts.pickaxe_ignore_case = w.regexp_ignore_case;
    validate_pickaxe_opts(&w.diff_opts)?;

    // Parse `log.diffMerges` config early so invalid config always exits 128 (`t4013.198`).
    let config_diff_merges: Option<DiffMergesMode> =
        if let Some(val) = repo.config().get("log.diffmerges") {
            Some(parse_diff_merges_value(&val, true)?)
        } else {
            None
        };

    // Resolve effective merge-diff mode honouring `--diff-merges`, `--no-diff-merges`,
    // `-m`/`-c`/`--cc`/`--remerge-diff`, `--first-parent`, and `log.diffMerges`.
    let effective_merge_mode = match w.diff_opts.diff_merges_mode {
        Some(DiffMergesMode::Off) => DiffMergesMode::Off,
        Some(DiffMergesMode::Default) => {
            if w.first_parent {
                DiffMergesMode::FirstParent
            } else {
                config_diff_merges.unwrap_or(DiffMergesMode::Separate)
            }
        }
        Some(other) => other,
        None => {
            if w.first_parent {
                DiffMergesMode::FirstParent
            } else {
                DiffMergesMode::Off
            }
        }
    };
    w.diff_opts.apply_diff_merges_mode(effective_merge_mode, false);

    // Apply diff config (porcelain mode for `log`, plumbing-ish raw for `whatchanged`)
    w.diff_opts.apply_config(repo.config(), !whatchanged)?;
    w.diff_opts.rotate_to_strict = false;
    if whatchanged {
        w.diff_opts.recursive = true;
        if !w.diff_opts.no_abbrev {
            w.diff_opts.abbrev = w.diff_opts.abbrev.or(Some(7));
        }
        if !w.diff_opts.any_format_explicit {
            w.diff_opts.raw = true;
        }
        if effective_merge_mode == DiffMergesMode::Off && w.max_parents.is_none() {
            w.max_parents = Some(1);
        }
    }

    // Handle `-g` / `--walk-reflogs` mode before default-HEAD commit checks so reflog walk
    // prefers reflog entries over the ref tip (`t1414.11`).
    if w.walk_reflogs {
        return crate::cmd::reflog::run_log_walk_reflogs(&repo, opts, &w, whatchanged);
    }

    // Default tip is HEAD if no positive revisions were provided.
    if w.include.is_empty() && !w.stdin {
        match repo.refs().resolve("HEAD")? {
            Some(head_oid) => {
                w.include.push(head_oid);
                w.source_map.entry(head_oid).or_insert_with(|| "HEAD".to_string());
            }
            None => {
                return Err(CliError::fatal(
                    "your current branch does not have any commits yet",
                ));
            }
        }
    }

    // Handle `-L` line-log mode if requested.
    if !w.line_logs.is_empty() {
        return run_line_log(&repo, opts, &w);
    }

    // Determine effective pretty format, decorations, abbrev-commit, and tab expansion.
    let fmt_spec = w
        .pretty
        .clone()
        .or_else(|| repo.config().get("format.pretty"))
        .unwrap_or_else(|| "medium".to_string());
    let resolved_fmt = resolve_pretty_alias_checked(repo.config(), &fmt_spec)?;

    let abbrev_commit = match w.abbrev_commit {
        Some(v) => v,
        None => repo
            .config()
            .get_bool("log.abbrevcommit")
            .and_then(|r| r.ok())
            .unwrap_or(false),
    };

    let decorate_mode = match w.decorate {
        Some(m) => m,
        None => match repo.config().get("log.decorate").map(|s| s.to_ascii_lowercase()) {
            Some(ref s) if s == "full" => DecorateMode::Full,
            Some(ref s) if s == "short" || s == "true" || s == "yes" || s == "1" => {
                DecorateMode::Short
            }
            Some(ref s) if s == "no" || s == "false" || s == "0" || s == "off" => {
                DecorateMode::No
            }
            _ => DecorateMode::No, // non-TTY default in upstream tests is no decoration unless requested
        },
    };

    let need_decorations = decorate_mode != DecorateMode::No
        || w.simplify_by_decoration
        || contains_decoration_placeholder(&resolved_fmt);

    let dec_map = if need_decorations {
        Some(DecorationMap::build_with_options(
            &repo,
            &w.decorate_refs,
            &w.decorate_refs_exclude,
            w.clear_decorations,
        )?)
    } else {
        None
    };

    let date_format = w
        .date_format
        .clone()
        .or_else(|| repo.config().get("log.date"))
        .unwrap_or_else(|| "default".to_string());

    let expand_tabs = w.expand_tabs;

    let merges_only_diff = !w.diff_opts.no_patch
        && !w.diff_opts.any_format_explicit
        && !whatchanged
        && w.diff_opts.diff_merges_implies_patch
        && effective_merge_mode != DiffMergesMode::Off;
    if merges_only_diff {
        w.diff_opts.patch = true;
    }

    let show_diff = !w.diff_opts.no_patch
        && (w.diff_opts.any_format_explicit
            || whatchanged
            || merges_only_diff
            || w.diff_opts.remerge_diff == Some(true));
    let skip_empty_diff = whatchanged && !w.diff_opts.always;

    // Respect `log.showroot` (default `true`) unless `--root`/`--no-root` was passed on CLI.
    if !w.diff_opts.root_explicit {
        w.diff_opts.root = repo
            .config()
            .get_bool("log.showroot")
            .and_then(|r| r.ok())
            .unwrap_or(true);
    }

    let pathspec = if !w.pathspec_args.is_empty() {
        let normalized = normalize_repo_pathspec_args(&repo, &w.pathspec_args)?;
        Some(build_pathspec(
            opts,
            repo.prefix(),
            &normalized,
            None,
            false,
        )?)
    } else {
        None
    };

    // Handle `--follow` for a single file pathspec.
    if w.follow && w.pathspec_args.len() == 1 {
        return run_log_follow(
            &repo,
            opts,
            &w,
            &fmt_spec,
            &resolved_fmt,
            abbrev_commit,
            dec_map.as_ref(),
            decorate_mode,
            &date_format,
            expand_tabs,
            show_diff,
        );
    }

    let use_simplify = needs_history_simplification(&w, pathspec.as_ref())
        && w.diff_opts.remerge_diff != Some(true);

    let can_stream_lazily = !use_simplify
        && !skip_empty_diff
        && w.no_walk.is_none()
        && !w.children
        && !w.boundary
        && !has_post_commit_filters(&w)
        && !w.graph;

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let popts = PrettyOptions {
        abbrev: w.abbrev.unwrap_or(7),
        date_format: date_format.clone(),
        use_commit_tz: false,
        mailmap: false,
    };

    let mut source_map = std::mem::take(&mut w.source_map);

    // Build lazy RevWalk when not using exact simplification or `--no-walk`.
    if can_stream_lazily {
        let mut walk = RevWalk::new(repo.odb());
        for &id in &w.include {
            walk.push(id);
        }
        for &id in &w.exclude {
            walk.hide(id);
        }
        walk.set_order(w.order);
        walk.set_reverse(w.reverse);
        walk.set_first_parent(w.first_parent);
        walk.set_boundary(w.boundary);
        walk.set_symmetric(w.symmetric);
        if let Some(max) = w.max_count {
            walk.set_max_count(Some(max));
        }

        // Ultra-fast lazy path: `log -n 200 --format=%H <tag>` (zero redundant reads, bounded pack I/O!)
        if !show_diff
            && (resolved_fmt == "%H"
                || resolved_fmt == "format:%H"
                || resolved_fmt == "tformat:%H")
        {
            let is_tformat = !resolved_fmt.starts_with("format:");
            let mut first = true;
            let mut emitted = 0usize;
            let mut emit_hex = |cid: ObjectId, first: &mut bool| -> Result<(), CliError> {
                if !*first && !is_tformat {
                    if w.nul_sep {
                        out.write_all(&[0u8])?;
                    } else {
                        writeln!(out)?;
                    }
                }
                write!(out, "{}", cid.to_hex())?;
                if is_tformat {
                    if w.nul_sep {
                        out.write_all(&[0u8])?;
                    } else {
                        writeln!(out)?;
                    }
                }
                *first = false;
                Ok(())
            };
            loop {
                match walk.next() {
                    Ok(Some(cid)) => {
                        emit_hex(cid, &mut first)?;
                        emitted += 1;
                    }
                    Ok(None) => break,
                    Err(rgit_revwalk_diff::Error::Other(_)) => {
                        let fallback = lenient_walk_commits(
                            repo.odb(),
                            &w.include,
                            &w.exclude,
                            w.first_parent,
                            w.symmetric,
                            w.reverse,
                            w.max_count,
                        )?;
                        for cid in fallback.into_iter().skip(emitted) {
                            emit_hex(cid, &mut first)?;
                        }
                        break;
                    }
                    Err(e) => return Err(e.into()),
                }
            }
            out.flush()?;
            return Ok(0);
        }

        let mut first = true;
        let mut emitted = 0usize;
        loop {
            match walk.next() {
                Ok(Some(cid)) => {
                    propagate_commit_source(repo.odb(), &cid, None, &mut source_map);
                    let src_name = source_map.get(&cid).map(|s| s.as_str());
                    let _ = emit_log_commit(
                        &repo,
                        &w,
                        &cid,
                        &fmt_spec,
                        &resolved_fmt,
                        &popts,
                        abbrev_commit,
                        dec_map.as_ref(),
                        decorate_mode,
                        src_name,
                        None,
                        None,
                        None,
                        expand_tabs,
                        show_diff,
                        merges_only_diff,
                        skip_empty_diff,
                        pathspec.as_ref(),
                        None,
                        &mut first,
                        &mut out,
                    )?;
                    emitted += 1;
                }
                Ok(None) => break,
                Err(rgit_revwalk_diff::Error::Other(_)) => {
                    let fallback = lenient_walk_commits(
                        repo.odb(),
                        &w.include,
                        &w.exclude,
                        w.first_parent,
                        w.symmetric,
                        w.reverse,
                        w.max_count,
                    )?;
                    for cid in fallback.into_iter().skip(emitted) {
                        propagate_commit_source(repo.odb(), &cid, None, &mut source_map);
                        let src_name = source_map.get(&cid).map(|s| s.as_str());
                        let _ = emit_log_commit(
                            &repo,
                            &w,
                            &cid,
                            &fmt_spec,
                            &resolved_fmt,
                            &popts,
                            abbrev_commit,
                            dec_map.as_ref(),
                            decorate_mode,
                            src_name,
                            None,
                            None,
                            None,
                            expand_tabs,
                            show_diff,
                            merges_only_diff,
                            skip_empty_diff,
                            pathspec.as_ref(),
                            None,
                            &mut first,
                            &mut out,
                        )?;
                    }
                    break;
                }
                Err(e) => return Err(e.into()),
            }
        }
        out.flush()?;
        return Ok(0);
    }

    // Materialized / simplified / filtered path
    let (mut commits, rewritten_parents): (Vec<ObjectId>, HashMap<ObjectId, Vec<ObjectId>>) =
        if let Some(sorted) = w.no_walk {
            let mut list = Vec::new();
            for &id in &w.include {
                if let Ok(cid) = peel_to_commit(repo.odb(), &id) {
                    if !list.contains(&cid) {
                        list.push(cid);
                    }
                }
            }
            if sorted {
                list.sort_by(|a, b| {
                    read_commit_time(repo.odb(), b).cmp(&read_commit_time(repo.odb(), a))
                });
            }
            if w.reverse {
                list.reverse();
            }
            (list, HashMap::new())
        } else if use_simplify {
            let res = run_simplified_walk(repo.odb(), &w, pathspec.as_ref())?;
            (res.commits, res.rewritten_parents)
        } else {
            let mut walk = RevWalk::new(repo.odb());
            for &id in &w.include {
                walk.push(id);
            }
            for &id in &w.exclude {
                walk.hide(id);
            }
            walk.set_order(w.order);
            walk.set_reverse(w.reverse);
            walk.set_first_parent(w.first_parent);
            walk.set_boundary(w.boundary);
            walk.set_symmetric(w.symmetric);
            if w.diff_opts.remerge_diff != Some(true) {
                if let Some(ps) = pathspec.clone() {
                    walk.set_pathspec(Some(ps));
                }
            }
            let list = match walk.collect_all() {
                Ok(v) => v,
                Err(rgit_revwalk_diff::Error::Other(_)) => lenient_walk_commits(
                    repo.odb(),
                    &w.include,
                    &w.exclude,
                    w.first_parent,
                    w.symmetric,
                    w.reverse,
                    None,
                )?,
                Err(e) => return Err(e.into()),
            };
            (list, HashMap::new())
        };

    if w.simplify_by_decoration {
        if let Some(ref dmap) = dec_map {
            let tip_set: HashSet<ObjectId> = w.include.iter().copied().collect();
            commits.retain(|cid| dmap.is_decorated(cid) || tip_set.contains(cid));
        }
    }

    let side_info = if w.left_right || w.left_only || w.right_only || w.cherry_mark || w.cherry_pick
    {
        Some(compute_symmetric_side_info(
            repo.odb(),
            &w,
            &commits,
            pathspec.as_ref(),
        )?)
    } else {
        None
    };

    let children_map = if w.children {
        let mut cmap: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
        for &cid in &commits {
            if let Some(rps) = rewritten_parents.get(&cid) {
                for p in rps {
                    cmap.entry(*p).or_default().push(cid);
                }
            } else if let Some(obj) = repo.odb().read(&cid)? {
                if let Ok(c) = Commit::parse(obj.data()) {
                    for p in c.parents() {
                        cmap.entry(*p).or_default().push(cid);
                    }
                } else {
                    let lc = LenientCommit::parse(obj.data());
                    for p in &lc.parents {
                        cmap.entry(*p).or_default().push(cid);
                    }
                }
            }
        }
        Some(cmap)
    } else {
        None
    };

    let has_pickaxe = w.diff_opts.pickaxe_s.is_some()
        || w.diff_opts.pickaxe_g.is_some()
        || w.diff_opts.find_object.is_some()
        || w.diff_opts.diff_filter.is_some();

    // Propagate `%S` source names across parents in forward walk order.
    if !source_map.is_empty() {
        if w.reverse {
            for cid in commits.iter().rev() {
                let rparents = rewritten_parents.get(cid).map(|v| v.as_slice());
                propagate_commit_source(repo.odb(), cid, rparents, &mut source_map);
            }
        } else {
            for cid in &commits {
                let rparents = rewritten_parents.get(cid).map(|v| v.as_slice());
                propagate_commit_source(repo.odb(), cid, rparents, &mut source_map);
            }
        }
    }

    let mut graph = if w.graph {
        Some(CommitGraph::new())
    } else {
        None
    };

    let mut skipped = 0usize;
    let mut emitted = 0usize;
    let mut first = true;

    for cid in &commits {
        if let Some(max) = w.max_count {
            if emitted >= max {
                break;
            }
        }
        if let Some(ref si) = side_info {
            if si.omitted.contains(cid) {
                continue;
            }
        }
        let Some(obj) = repo.odb().read(cid)? else {
            continue;
        };
        if obj.kind() != ObjectKind::Commit {
            continue;
        }
        let commit = match Commit::parse(obj.data()) {
            Ok(c) => c,
            Err(_) => LenientCommit::parse(obj.data()).to_compat_commit(),
        };
        if !commit_passes_filters(&commit, &w)? {
            continue;
        }

        // If pickaxe or diff-filter is active, skip commits whose diff produces no match
        if has_pickaxe {
            let mut probe = Vec::new();
            let mut probe_opts = w.diff_opts.clone();
            probe_opts.root = true;
            probe_opts.no_patch = false;
            if !probe_opts.any_format_explicit {
                probe_opts.name_status = true;
            }
            let matched =
                render_commit_diff(&repo, cid, pathspec.as_ref(), &probe_opts, &mut probe)?;
            if !matched {
                continue;
            }
        }

        if skipped < w.skip {
            skipped += 1;
            continue;
        }

        let mark = side_info.as_ref().and_then(|si| si.display_mark(cid, &w));
        let rparents = rewritten_parents.get(cid).map(|v| v.as_slice());
        let src_name = source_map.get(cid).map(|s| s.as_str());
        if emit_log_commit(
            &repo,
            &w,
            cid,
            &fmt_spec,
            &resolved_fmt,
            &popts,
            abbrev_commit,
            dec_map.as_ref(),
            decorate_mode,
            src_name,
            mark,
            rparents,
            children_map.as_ref(),
            expand_tabs,
            show_diff,
            merges_only_diff,
            skip_empty_diff,
            pathspec.as_ref(),
            graph.as_mut(),
            &mut first,
            &mut out,
        )? {
            emitted += 1;
        }
    }

    out.flush()?;
    Ok(0)
}

/// Lenient priority-queue commit walker fallback used when `RevWalk` encounters a commit
/// whose `author`/`committer` header fails strict `Commit::parse` (e.g., unparsable or
/// overflowing timestamps in `t4212`). Preserves the fast `RevWalk` path on valid commits.
fn lenient_walk_commits(
    odb: &Odb,
    include: &[ObjectId],
    exclude: &[ObjectId],
    first_parent: bool,
    symmetric: bool,
    reverse: bool,
    max_count: Option<usize>,
) -> Result<Vec<ObjectId>, CliError> {
    if max_count == Some(0) {
        return Ok(Vec::new());
    }

    let read_lenient = |cid: &ObjectId| -> Result<LenientCommit, CliError> {
        let obj = odb
            .read(cid)?
            .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;
        if obj.kind() != ObjectKind::Commit {
            return Err(CliError::fatal(format!(
                "expected commit {}, got {}",
                cid,
                obj.kind()
            )));
        }
        Ok(LenientCommit::parse(obj.data()))
    };

    // 1. Mark excluded commits and all their ancestors hidden.
    let mut hidden: HashSet<ObjectId> = HashSet::new();
    let mut hide_stack: Vec<ObjectId> = Vec::new();
    for id in exclude {
        if let Ok(cid) = peel_to_commit(odb, id) {
            if hidden.insert(cid) {
                hide_stack.push(cid);
            }
        }
    }
    while let Some(cid) = hide_stack.pop() {
        if let Ok(lc) = read_lenient(&cid) {
            for p in lc.parents {
                if hidden.insert(p) {
                    hide_stack.push(p);
                }
            }
        }
    }

    // 2. Peel positive tips; if symmetric (`A...B`), hide commits reachable from all tips.
    let mut tips: Vec<ObjectId> = Vec::new();
    for id in include {
        let cid = peel_to_commit(odb, id)?;
        tips.push(cid);
    }

    if symmetric && tips.len() >= 2 {
        let mut common: Option<HashSet<ObjectId>> = None;
        for &tip in &tips {
            let mut seen = HashSet::new();
            let mut stack = vec![tip];
            seen.insert(tip);
            while let Some(cid) = stack.pop() {
                if let Ok(lc) = read_lenient(&cid) {
                    for p in lc.parents {
                        if seen.insert(p) {
                            stack.push(p);
                        }
                    }
                }
            }
            common = Some(match common {
                None => seen,
                Some(prev) => prev.intersection(&seen).copied().collect(),
            });
        }
        if let Some(c) = common {
            hidden.extend(c);
        }
    }

    // 3. Priority-queue walk ordered by committer timestamp descending.
    let mut heap: BinaryHeap<(i64, Reverse<usize>, ObjectId)> = BinaryHeap::new();
    let mut queued: HashSet<ObjectId> = HashSet::new();
    let mut parents_cache: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
    let mut seq = 0usize;

    for cid in tips {
        if hidden.contains(&cid) || !queued.insert(cid) {
            continue;
        }
        let lc = read_lenient(&cid)?;
        let ts = lc.committer_time();
        parents_cache.insert(cid, lc.parents);
        heap.push((ts, Reverse(seq), cid));
        seq += 1;
    }

    let mut out = Vec::new();
    while let Some((_, _, cid)) = heap.pop() {
        if !reverse {
            if let Some(max) = max_count {
                if out.len() >= max {
                    break;
                }
            }
        }
        out.push(cid);
        if let Some(parents) = parents_cache.remove(&cid) {
            let iter_len = if first_parent {
                parents.len().min(1)
            } else {
                parents.len()
            };
            for &pid in &parents[..iter_len] {
                if hidden.contains(&pid) || !queued.insert(pid) {
                    continue;
                }
                let lc = read_lenient(&pid)?;
                let ts = lc.committer_time();
                parents_cache.insert(pid, lc.parents);
                heap.push((ts, Reverse(seq), pid));
                seq += 1;
            }
        }
    }

    if reverse {
        out.reverse();
        if let Some(max) = max_count {
            out.truncate(max);
        }
    }
    Ok(out)
}

fn propagate_commit_source(
    odb: &Odb,
    cid: &ObjectId,
    rewritten_parents: Option<&[ObjectId]>,
    source_map: &mut HashMap<ObjectId, String>,
) {
    let Some(src) = source_map.get(cid).cloned() else {
        return;
    };
    if let Some(rps) = rewritten_parents {
        for &p in rps {
            source_map.entry(p).or_insert_with(|| src.clone());
        }
        return;
    }
    if let Ok(Some(obj)) = odb.read(cid) {
        if obj.kind() == ObjectKind::Commit {
            if let Ok(c) = Commit::parse(obj.data()) {
                for &p in c.parents() {
                    source_map.entry(p).or_insert_with(|| src.clone());
                }
            } else {
                let lc = LenientCommit::parse(obj.data());
                for &p in &lc.parents {
                    source_map.entry(p).or_insert_with(|| src.clone());
                }
            }
        }
    }
}

/// Injects ` (from <parent_oid>)` into standard commit headers for `-m` / `--diff-merges=separate`
/// per-parent merge diffs, leaving custom `--format`/`--tformat` templates untouched (`t4048`).
fn inject_from_parent_in_header(
    formatted: &[u8],
    resolved_fmt: &str,
    parent_oid: &ObjectId,
    abbrev_commit: bool,
    abbrev_len: usize,
) -> Vec<u8> {
    let is_std = matches!(
        resolved_fmt,
        "medium" | "short" | "full" | "fuller" | "raw" | "oneline"
    );
    if !is_std {
        return formatted.to_vec();
    }
    let parent_hex = parent_oid.to_hex();
    let p_disp = if abbrev_commit {
        &parent_hex[..abbrev_len.min(parent_hex.len())]
    } else {
        &parent_hex
    };
    let tag = format!(" (from {})", p_disp);
    if resolved_fmt == "oneline" {
        if let Some(sp) = formatted.iter().position(|&b| b == b' ') {
            let mut out = Vec::with_capacity(formatted.len() + tag.len());
            out.extend_from_slice(&formatted[..sp]);
            out.extend_from_slice(tag.as_bytes());
            out.extend_from_slice(&formatted[sp..]);
            return out;
        }
    } else if let Some(nl) = formatted.iter().position(|&b| b == b'\n') {
        let first_line = &formatted[..nl];
        let insert_pos = first_line
            .windows(2)
            .position(|win| win == b" (")
            .unwrap_or(nl);
        let mut out = Vec::with_capacity(formatted.len() + tag.len());
        out.extend_from_slice(&formatted[..insert_pos]);
        out.extend_from_slice(tag.as_bytes());
        out.extend_from_slice(&formatted[insert_pos..]);
        return out;
    }
    let mut out = Vec::with_capacity(formatted.len() + tag.len());
    out.extend_from_slice(formatted);
    out.extend_from_slice(tag.as_bytes());
    out
}

#[allow(clippy::too_many_arguments)]
fn emit_log_commit(
    repo: &Repo,
    w: &WalkOpts,
    cid: &ObjectId,
    fmt_spec: &str,
    resolved_fmt: &str,
    popts: &PrettyOptions,
    abbrev_commit: bool,
    dec_map: Option<&DecorationMap>,
    decorate_mode: DecorateMode,
    source_name: Option<&str>,
    mark: Option<char>,
    rewritten_parents: Option<&[ObjectId]>,
    children_map: Option<&HashMap<ObjectId, Vec<ObjectId>>>,
    expand_tabs: Option<usize>,
    show_diff: bool,
    merges_only_diff: bool,
    skip_empty_diff: bool,
    pathspec: Option<&Pathspec>,
    mut graph: Option<&mut CommitGraph>,
    first: &mut bool,
    out: &mut dyn Write,
) -> Result<bool, CliError> {
    let obj = repo
        .odb()
        .read(cid)?
        .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;

    // Compute `--graph` prefix before formatting so `graph_prefix_width` is available to
    // absolute column padding (`%<|(N)`, `%>|(N)`, `%><|(N)`).
    let graph_step = if let Some(ref mut gr) = graph {
        let owned_parents;
        let graph_parents = match rewritten_parents {
            Some(rps) => rps,
            None => {
                owned_parents = match Commit::parse(obj.data()) {
                    Ok(c) => c.parents().to_vec(),
                    Err(_) => LenientCommit::parse(obj.data()).parents,
                };
                &owned_parents
            }
        };
        Some(gr.advance(cid, graph_parents))
    } else {
        None
    };
    let graph_prefix_width = graph_step
        .as_ref()
        .map(|(fp, _, _)| display_width(fp))
        .unwrap_or(0);

    let notes_ref = w.notes.as_ref().map(|o| o.as_deref());
    let fctx = CliFormatContext {
        pretty_opts: popts,
        abbrev_commit,
        abbrev_req: w.abbrev,
        decorations: dec_map,
        decorate_mode,
        source_name,
        show_source_in_header: w.source,
        mark,
        expand_tabs,
        show_parents: w.parents,
        rewritten_parents,
        children_map,
        notes_opt: notes_ref,
        color_enabled: w.diff_opts.color,
        explicit_cli_date: w.date_format.is_some(),
        graph_prefix_width,
    };
    let (formatted_bytes, is_tformat) =
        format_raw_commit_cli_bytes(repo, obj.data(), cid, fmt_spec, &fctx)?;

    let parent_count = commit_parent_count(obj.data());
    let show_diff_for_commit = show_diff && (!merges_only_diff || parent_count >= 2);

    if show_diff_for_commit && graph_step.is_none() {
        let diff_ps = if w.full_diff { None } else { pathspec };
        if let Some(parent_diffs) =
            render_commit_per_parent_diffs(repo, cid, diff_ps, &w.diff_opts)?
        {
            let (show_patch, _) = w.diff_opts.effective_formats(!w.diff_opts.plumbing);
            let stat_sep = w.diff_opts.stat && show_patch;
            let mut emitted_any = false;
            for (pid, has_diff, p_buf) in parent_diffs {
                if has_diff && !p_buf.is_empty() {
                    let hdr = inject_from_parent_in_header(
                        &formatted_bytes,
                        resolved_fmt,
                        &pid,
                        abbrev_commit,
                        popts.abbrev,
                    );
                    write_pretty_commit_record_with_sep(
                        out,
                        &hdr,
                        resolved_fmt,
                        is_tformat,
                        w.nul_sep,
                        &p_buf,
                        stat_sep,
                        first,
                    )?;
                    emitted_any = true;
                }
            }
            if !emitted_any {
                if skip_empty_diff {
                    return Ok(false);
                }
                write_pretty_commit_record_with_sep(
                    out,
                    &formatted_bytes,
                    resolved_fmt,
                    is_tformat,
                    w.nul_sep,
                    &[],
                    false,
                    first,
                )?;
            }
            return Ok(true);
        }
    }

    let mut diff_buf = Vec::new();
    if show_diff_for_commit {
        let diff_ps = if w.full_diff { None } else { pathspec };
        let _ = render_commit_diff(repo, cid, diff_ps, &w.diff_opts, &mut diff_buf)?;
    }

    if skip_empty_diff && show_diff_for_commit && diff_buf.is_empty() {
        return Ok(false);
    }

    if let Some((first_pfx, cont_pfx, post_lines)) = graph_step {
        let is_oneline = resolved_fmt == "oneline";
        let is_reference = resolved_fmt == "reference";
        for (idx, line) in formatted_bytes.split(|&b| b == b'\n').enumerate() {
            if idx == 0 {
                out.write_all(first_pfx.as_bytes())?;
            } else {
                out.write_all(cont_pfx.as_bytes())?;
            }
            out.write_all(line)?;
            out.write_all(b"\n")?;
        }
        for pl in &post_lines {
            writeln!(out, "{}", pl)?;
        }
        if !diff_buf.is_empty() {
            writeln!(out, "{}", cont_pfx.trim_end())?;
            let trimmed = diff_buf.strip_suffix(b"\n").unwrap_or(&diff_buf);
            for dline in trimmed.split(|&b| b == b'\n') {
                out.write_all(cont_pfx.as_bytes())?;
                out.write_all(dline)?;
                out.write_all(b"\n")?;
            }
        } else if !is_oneline && !is_tformat && !is_reference {
            writeln!(out, "{}", cont_pfx.trim_end())?;
        }
        *first = false;
        return Ok(true);
    }

    let stat_sep = show_diff_for_commit && should_use_stat_sep(&w.diff_opts, parent_count);
    write_pretty_commit_record_with_sep(
        out,
        &formatted_bytes,
        resolved_fmt,
        is_tformat,
        w.nul_sep,
        &diff_buf,
        stat_sep,
        first,
    )?;
    Ok(true)
}

fn commit_parent_count(raw: &[u8]) -> usize {
    match Commit::parse(raw) {
        Ok(c) => c.parents().len(),
        Err(_) => LenientCommit::parse(raw).parents.len(),
    }
}

fn should_use_stat_sep(opts: &DiffCliOpts, parent_count: usize) -> bool {
    let (show_patch, _) = opts.effective_formats(!opts.plumbing);
    let is_combined = parent_count >= 2
        && matches!(
            opts.first_parent_or_combined.as_deref(),
            Some("c") | Some("cc")
        )
        && opts.remerge_diff != Some(true);
    opts.stat && show_patch && !is_combined
}

/// Implements `git log --follow <single-file>`: walks history following renames of a single path.
#[allow(clippy::too_many_arguments)]
fn run_log_follow(
    repo: &Repo,
    opts: &GlobalOpts,
    w: &WalkOpts,
    fmt_spec: &str,
    resolved_fmt: &str,
    abbrev_commit: bool,
    dec_map: Option<&DecorationMap>,
    decorate_mode: DecorateMode,
    date_format: &str,
    expand_tabs: Option<usize>,
    show_diff: bool,
) -> Result<i32, CliError> {
    let odb = repo.odb();
    let mut current_path = repo.rel_path(&w.pathspec_args[0])?;

    let mut walk = RevWalk::new(odb);
    for &id in &w.include {
        walk.push(id);
    }
    for &id in &w.exclude {
        walk.hide(id);
    }
    walk.set_order(w.order);
    walk.set_first_parent(w.first_parent);

    let popts = PrettyOptions {
        abbrev: w.abbrev.unwrap_or(7),
        date_format: date_format.to_string(),
        use_commit_tz: false,
        mailmap: false,
    };

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut skipped = 0usize;
    let mut emitted = 0usize;
    let mut first = true;

    let mut rename_opts = w.diff_opts.to_rename_options();
    if rename_opts.rename_threshold == 0 {
        rename_opts.rename_threshold = 50;
    }

    while let Some(cid) = walk.next()? {
        if let Some(max) = w.max_count {
            if emitted >= max {
                break;
            }
        }
        let Some(obj) = odb.read(&cid)? else {
            continue;
        };
        let commit = Commit::parse(obj.data())?;
        if !commit_passes_filters(&commit, w)? {
            continue;
        }
        let parent_tree = match commit.parents().first() {
            Some(p) => Some(peel_to_tree(odb, p)?),
            None => None,
        };
        let cur_oid = lookup_tree_path_oid(odb, commit.tree(), &current_path)?;
        let par_oid = match parent_tree {
            Some(ref pt) => lookup_tree_path_oid(odb, pt, &current_path)?,
            None => None,
        };

        if cur_oid == par_oid {
            continue;
        }

        // Check if `current_path` was added here by rename/copy from another path in parent_tree.
        let mut next_path = current_path.clone();
        if par_oid.is_none() && cur_oid.is_some() && parent_tree.is_some() {
            let mut dopts = DiffOptions::default();
            dopts.detect_renames = true;
            dopts.detect_copies = w.diff_opts.detect_copies.is_some();
            dopts.rename_threshold = rename_opts.rename_threshold;
            dopts.copy_threshold = rename_opts.copy_threshold;
            let files = diff_trees_with_rename_options(
                odb,
                parent_tree.as_ref(),
                Some(commit.tree()),
                &dopts,
                Some(&rename_opts),
            )?;
            for f in &files {
                if matches!(f.status, DiffStatus::Renamed | DiffStatus::Copied) {
                    if f.new_path.as_deref() == Some(current_path.as_bytes()) {
                        if let Some(ref op) = f.old_path {
                            next_path = String::from_utf8_lossy(op).into_owned();
                            break;
                        }
                    }
                }
            }
        }

        if skipped < w.skip {
            skipped += 1;
            current_path = next_path;
            continue;
        }

        let ps = if next_path != current_path {
            build_pathspec(opts, "", &[current_path.clone(), next_path.clone()], None, false)?
        } else {
            build_pathspec(opts, "", &[current_path.clone()], None, false)?
        };
        let _ = emit_log_commit(
            repo,
            w,
            &cid,
            fmt_spec,
            resolved_fmt,
            &popts,
            abbrev_commit,
            dec_map,
            decorate_mode,
            w.source_map.get(&cid).map(|s| s.as_str()),
            None,
            None,
            None,
            expand_tabs,
            show_diff,
            false,
            false,
            Some(&ps),
            None,
            &mut first,
            &mut out,
        )?;
        emitted += 1;
        current_path = next_path;
    }

    out.flush()?;
    Ok(0)
}

// ===========================================================================
// 5. `show`
// ===========================================================================

fn cmd_show(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let mut diff_opts = DiffCliOpts::default();
    let mut pretty: Option<String> = None;
    let mut abbrev_commit: Option<bool> = None;
    let mut abbrev: Option<usize> = None;
    let mut date_format: Option<String> = None;
    let mut decorate: Option<DecorateMode> = None;
    let mut expand_tabs: Option<usize> = None;
    let mut quiet = false;
    let mut max_count: Option<usize> = None;
    let mut negated = false;
    let mut has_negative_or_range = false;
    let mut rev_args: Vec<(String, bool)> = Vec::new();
    let mut pathspec_args: Vec<String> = Vec::new();
    let mut seen_dashdash = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if seen_dashdash {
            pathspec_args.push(arg.to_string());
            i += 1;
            continue;
        }
        if arg == "--" {
            seen_dashdash = true;
            i += 1;
            continue;
        }
        match arg {
            "-q" | "--quiet" => {
                quiet = true;
                diff_opts.no_patch = true;
                i += 1;
                continue;
            }
            "--not" => {
                negated = !negated;
                i += 1;
                continue;
            }
            "--all" => {
                let list = collect_all_refs(repo.refs(), &[], None, true)?;
                if negated {
                    has_negative_or_range = true;
                }
                let mut seen: HashSet<ObjectId> = HashSet::new();
                for (_name, oid) in list {
                    if seen.insert(oid) {
                        rev_args.push((oid.to_hex(), negated));
                    }
                }
                i += 1;
                continue;
            }
            "-n" | "--max-count" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("-n requires an integer argument"))?;
                let n = val
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --max-count '{}'", val)))?;
                max_count = Some(n);
                i += 1;
                continue;
            }
            "--oneline" => {
                pretty = Some("oneline".to_string());
                abbrev_commit = Some(true);
                i += 1;
                continue;
            }
            "--abbrev-commit" => {
                abbrev_commit = Some(true);
                i += 1;
                continue;
            }
            "--no-abbrev-commit" => {
                abbrev_commit = Some(false);
                i += 1;
                continue;
            }
            "--decorate" | "--decorate=short" => {
                decorate = Some(DecorateMode::Short);
                i += 1;
                continue;
            }
            "--decorate=full" => {
                decorate = Some(DecorateMode::Full);
                i += 1;
                continue;
            }
            "--decorate=no" | "--no-decorate" => {
                decorate = Some(DecorateMode::No);
                i += 1;
                continue;
            }
            "--expand-tabs" => {
                expand_tabs = Some(8);
                i += 1;
                continue;
            }
            "--no-expand-tabs" => {
                expand_tabs = Some(0);
                i += 1;
                continue;
            }
            "--pretty" => {
                pretty = Some("medium".to_string());
                i += 1;
                continue;
            }
            "--format" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--format requires a value"))?;
                pretty = Some(val.clone());
                i += 1;
                continue;
            }
            "--date" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--date requires a format"))?;
                date_format = Some(val.clone());
                i += 1;
                continue;
            }
            _ => {}
        }
        if let Some(rest) = arg.strip_prefix("--max-count=") {
            let n = rest
                .parse::<usize>()
                .map_err(|_| CliError::usage(format!("invalid --max-count '{}'", rest)))?;
            max_count = Some(n);
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("-n") {
            if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                let n = rest
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid -n '{}'", rest)))?;
                max_count = Some(n);
                i += 1;
                continue;
            }
        }
        if arg.len() >= 2
            && arg.starts_with('-')
            && arg[1..].bytes().all(|b| b.is_ascii_digit())
        {
            let n = arg[1..]
                .parse::<usize>()
                .map_err(|_| CliError::usage(format!("invalid count '{}'", arg)))?;
            max_count = Some(n);
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--pretty=").or_else(|| arg.strip_prefix("--format=")) {
            pretty = Some(rest.to_string());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--date=") {
            date_format = Some(rest.to_string());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--abbrev=") {
            let n = rest
                .parse::<usize>()
                .map_err(|_| CliError::usage(format!("invalid --abbrev '{}'", rest)))?;
            abbrev = Some(n);
            diff_opts.abbrev = Some(n);
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--expand-tabs=") {
            let n = rest
                .parse::<usize>()
                .map_err(|_| CliError::usage(format!("invalid --expand-tabs '{}'", rest)))?;
            expand_tabs = Some(n);
            i += 1;
            continue;
        }
        if arg.starts_with('-') && arg != "-" {
            if parse_diff_opt(args, &mut i, &mut diff_opts)? {
                continue;
            }
            return Err(CliError::usage(format!("unrecognized argument: {}", arg)));
        }
        if let Some(neg_rev) = arg.strip_prefix('^') {
            if !neg_rev.is_empty() && resolve_rev_extended(&repo, None, neg_rev).is_ok() {
                has_negative_or_range = true;
                rev_args.push((neg_rev.to_string(), !negated));
                i += 1;
                continue;
            }
        }
        let is_range = split_range_expr(arg).is_some();
        let is_rev = if is_range {
            parse_rev_spec_extended(&repo, None, arg).is_ok()
        } else {
            let idx_view = load_index_view_if_needed(&repo, arg);
            let idx_ref = idx_view.as_ref().map(|v| v as &dyn IndexView);
            resolve_rev_extended(&repo, idx_ref, arg).is_ok()
        };
        if is_rev {
            if is_range || negated {
                has_negative_or_range = true;
            }
            rev_args.push((arg.to_string(), negated));
        } else if crate::cmd::pathspec::is_dwim_pathspec(&repo, opts, arg) {
            pathspec_args.push(arg.to_string());
            seen_dashdash = true;
        } else if let Some(neg_rev) = arg.strip_prefix('^') {
            has_negative_or_range = true;
            rev_args.push((neg_rev.to_string(), !negated));
        } else {
            if is_range || negated {
                has_negative_or_range = true;
            }
            rev_args.push((arg.to_string(), negated));
        }
        i += 1;
    }

    diff_opts.apply_config(repo.config(), true)?;
    diff_opts.rotate_to_strict = false;
    validate_pickaxe_opts(&diff_opts)?;
    if !diff_opts.root_explicit {
        diff_opts.root = repo
            .config()
            .get_bool("log.showroot")
            .and_then(|r| r.ok())
            .unwrap_or(true);
    }
    if !diff_opts.any_format_explicit && !diff_opts.no_patch && !quiet {
        diff_opts.patch = true;
    }
    let config_diff_merges: Option<DiffMergesMode> =
        if let Some(val) = repo.config().get("log.diffmerges") {
            Some(parse_diff_merges_value(&val, true)?)
        } else {
            None
        };
    let effective_show_merge_mode = match diff_opts.diff_merges_mode {
        Some(DiffMergesMode::Default) => config_diff_merges.unwrap_or(DiffMergesMode::Separate),
        Some(other) => other,
        None => DiffMergesMode::DenseCombined,
    };
    diff_opts.apply_diff_merges_mode(effective_show_merge_mode, false);

    if rev_args.is_empty() {
        rev_args.push(("HEAD".to_string(), false));
    }

    let pathspec = if !pathspec_args.is_empty() {
        Some(build_pathspec(opts, repo.prefix(), &pathspec_args, None, false)?)
    } else {
        None
    };

    let fmt_spec = pretty
        .or_else(|| repo.config().get("format.pretty"))
        .unwrap_or_else(|| "medium".to_string());
    let resolved_fmt = resolve_pretty_alias_checked(repo.config(), &fmt_spec)?;
    let abbrev_commit_flag = abbrev_commit.unwrap_or(false);
    let decorate_mode = decorate.unwrap_or(DecorateMode::No);
    let need_dec = decorate_mode != DecorateMode::No
        || contains_decoration_placeholder(&resolved_fmt);
    let dec_map = if need_dec {
        Some(DecorationMap::build(&repo, &[], &[])?)
    } else {
        None
    };
    let explicit_cli_date = date_format.is_some();
    let popts = PrettyOptions {
        abbrev: abbrev.unwrap_or(7),
        date_format: date_format
            .or_else(|| repo.config().get("log.date"))
            .unwrap_or_else(|| "default".to_string()),
        use_commit_tz: false,
        mailmap: false,
    };

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut first_obj = true;

    let should_walk = has_negative_or_range || max_count.is_some();
    if should_walk {
        let mut include: Vec<ObjectId> = Vec::new();
        let mut exclude: Vec<ObjectId> = Vec::new();
        let mut symmetric = false;

        for (raw_rev, is_neg) in &rev_args {
            if split_range_expr(raw_rev).is_some() {
                let spec = parse_rev_spec_extended(&repo, None, raw_rev)?;
                if spec.symmetric {
                    symmetric = true;
                }
                let (pos_list, neg_list) = if *is_neg {
                    (&spec.exclude, &spec.include)
                } else {
                    (&spec.include, &spec.exclude)
                };
                for oid in pos_list {
                    include.push(peel_to_commit(repo.odb(), oid)?);
                }
                for oid in neg_list {
                    exclude.push(peel_to_commit(repo.odb(), oid)?);
                }
            } else {
                let idx_view = load_index_view_if_needed(&repo, raw_rev);
                let idx_ref = idx_view.as_ref().map(|v| v as &dyn IndexView);
                let oid = resolve_rev_extended(&repo, idx_ref, raw_rev)?;
                let cid = peel_to_commit(repo.odb(), &oid)?;
                if *is_neg {
                    exclude.push(cid);
                } else {
                    include.push(cid);
                }
            }
        }

        let mut walk = RevWalk::new(repo.odb());
        for &id in &include {
            walk.push(id);
        }
        for &id in &exclude {
            walk.hide(id);
        }
        walk.set_symmetric(symmetric);
        if let Some(max) = max_count {
            walk.set_max_count(Some(max));
        }

        let mut emitted = 0usize;
        loop {
            match walk.next() {
                Ok(Some(cid)) => {
                    let cid_hex = cid.to_hex();
                    show_single_object(
                        &repo,
                        &cid,
                        &cid_hex,
                        &fmt_spec,
                        &resolved_fmt,
                        &popts,
                        explicit_cli_date,
                        abbrev_commit_flag,
                        abbrev,
                        dec_map.as_ref(),
                        decorate_mode,
                        expand_tabs,
                        &diff_opts,
                        pathspec.as_ref(),
                        quiet,
                        &mut first_obj,
                        &mut out,
                    )?;
                    emitted += 1;
                }
                Ok(None) => break,
                Err(rgit_revwalk_diff::Error::Other(_)) => {
                    let fallback = lenient_walk_commits(
                        repo.odb(),
                        &include,
                        &exclude,
                        false,
                        symmetric,
                        false,
                        max_count,
                    )?;
                    for cid in fallback.into_iter().skip(emitted) {
                        let cid_hex = cid.to_hex();
                        show_single_object(
                            &repo,
                            &cid,
                            &cid_hex,
                            &fmt_spec,
                            &resolved_fmt,
                            &popts,
                            explicit_cli_date,
                            abbrev_commit_flag,
                            abbrev,
                            dec_map.as_ref(),
                            decorate_mode,
                            expand_tabs,
                            &diff_opts,
                            pathspec.as_ref(),
                            quiet,
                            &mut first_obj,
                            &mut out,
                        )?;
                    }
                    break;
                }
                Err(e) => return Err(e.into()),
            }
        }

        out.flush()?;
        return Ok(0);
    }

    for (raw_rev, _) in &rev_args {
        let idx_view = load_index_view_if_needed(&repo, raw_rev);
        let idx_ref = idx_view.as_ref().map(|v| v as &dyn IndexView);
        let oid = resolve_rev_extended(&repo, idx_ref, raw_rev)?;
        show_single_object(
            &repo,
            &oid,
            raw_rev,
            &fmt_spec,
            &resolved_fmt,
            &popts,
            explicit_cli_date,
            abbrev_commit_flag,
            abbrev,
            dec_map.as_ref(),
            decorate_mode,
            expand_tabs,
            &diff_opts,
            pathspec.as_ref(),
            quiet,
            &mut first_obj,
            &mut out,
        )?;
    }

    out.flush()?;
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn show_single_object(
    repo: &Repo,
    oid: &ObjectId,
    display_name: &str,
    fmt_spec: &str,
    resolved_fmt: &str,
    popts: &PrettyOptions,
    explicit_cli_date: bool,
    abbrev_commit: bool,
    abbrev: Option<usize>,
    dec_map: Option<&DecorationMap>,
    decorate_mode: DecorateMode,
    expand_tabs: Option<usize>,
    diff_opts: &DiffCliOpts,
    pathspec: Option<&Pathspec>,
    quiet: bool,
    first_obj: &mut bool,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let obj = repo
        .odb()
        .read(oid)?
        .ok_or_else(|| CliError::fatal(format!("bad object {}", display_name)))?;

    match obj.kind() {
        ObjectKind::Blob => {
            out.write_all(obj.data())?;
            *first_obj = false;
            Ok(())
        }
        ObjectKind::Tree => {
            if !*first_obj {
                writeln!(out)?;
            }
            writeln!(out, "tree {}\n", display_name)?;
            let tree = Tree::parse(obj.data())?;
            for ent in tree.entries() {
                let name = String::from_utf8_lossy(ent.name());
                if ent.mode() == FileMode::Tree {
                    writeln!(out, "{}/", name)?;
                } else {
                    writeln!(out, "{}", name)?;
                }
            }
            *first_obj = false;
            Ok(())
        }
        ObjectKind::Tag => {
            let tag = Tag::parse(obj.data())?;
            if !*first_obj {
                writeln!(out)?;
            }
            if !quiet {
                let ctx = PrettyContext {
                    note: None,
                    color: Some(false),
                    now_seconds: None,
                };
                let tag_text = format_tag_with_context(&tag, "default", popts, &ctx)?;
                writeln!(out, "{}\n", tag_text.trim_end_matches('\n'))?;
            }
            *first_obj = true; // target follows directly after tag header
            let target_id = *tag.object();
            show_single_object(
                repo,
                &target_id,
                &target_id.to_hex(),
                fmt_spec,
                resolved_fmt,
                popts,
                explicit_cli_date,
                abbrev_commit,
                abbrev,
                dec_map,
                decorate_mode,
                expand_tabs,
                diff_opts,
                pathspec,
                quiet,
                first_obj,
                out,
            )
        }
        ObjectKind::Commit => {
            let fctx = CliFormatContext {
                pretty_opts: popts,
                abbrev_commit,
                abbrev_req: abbrev,
                decorations: dec_map,
                decorate_mode,
                source_name: None,
                show_source_in_header: false,
                mark: None,
                expand_tabs,
                show_parents: false,
                rewritten_parents: None,
                children_map: None,
                notes_opt: None,
                color_enabled: diff_opts.color,
                explicit_cli_date,
                graph_prefix_width: 0,
            };
            let (formatted_bytes, is_tformat) =
                format_raw_commit_cli_bytes(repo, obj.data(), oid, fmt_spec, &fctx)?;

            let show_diff = !diff_opts.no_patch && !quiet;
            let has_diff_filter_or_pickaxe = diff_opts.diff_filter.is_some()
                || diff_opts.pickaxe_s.is_some()
                || diff_opts.pickaxe_g.is_some()
                || diff_opts.find_object.is_some();
            if show_diff {
                if let Some(parent_diffs) =
                    render_commit_per_parent_diffs(repo, oid, pathspec, diff_opts)?
                {
                    let (show_patch, _) = diff_opts.effective_formats(!diff_opts.plumbing);
                    let stat_sep = diff_opts.stat && show_patch;
                    let mut emitted_any = false;
                    for (pid, has_diff, p_buf) in parent_diffs {
                        if has_diff && !p_buf.is_empty() {
                            let hdr = inject_from_parent_in_header(
                                &formatted_bytes,
                                resolved_fmt,
                                &pid,
                                abbrev_commit,
                                popts.abbrev,
                            );
                            write_pretty_commit_record_with_sep(
                                out,
                                &hdr,
                                resolved_fmt,
                                is_tformat,
                                diff_opts.nul_terminated,
                                &p_buf,
                                stat_sep,
                                first_obj,
                            )?;
                            emitted_any = true;
                        }
                    }
                    if !emitted_any && !has_diff_filter_or_pickaxe {
                        write_pretty_commit_record_with_sep(
                            out,
                            &formatted_bytes,
                            resolved_fmt,
                            is_tformat,
                            diff_opts.nul_terminated,
                            &[],
                            false,
                            first_obj,
                        )?;
                    }
                    return Ok(());
                }
            }

            let mut diff_buf = Vec::new();
            let mut has_diff = false;
            if show_diff {
                has_diff = render_commit_diff(repo, oid, pathspec, diff_opts, &mut diff_buf)?;
            }
            if show_diff && has_diff_filter_or_pickaxe && !has_diff {
                return Ok(());
            }

            let stat_sep =
                show_diff && should_use_stat_sep(diff_opts, commit_parent_count(obj.data()));
            write_pretty_commit_record_with_sep(
                out,
                &formatted_bytes,
                resolved_fmt,
                is_tformat,
                diff_opts.nul_terminated,
                &diff_buf,
                stat_sep,
                first_obj,
            )?;
            Ok(())
        }
    }
}

fn commit_subject(c: &Commit) -> String {
    let msg = c.message();
    let first = msg.split('\n').next().unwrap_or("");
    first.trim_end_matches('\r').to_string()
}

// ===========================================================================
// `name-rev`
// ===========================================================================

#[derive(Clone, Debug)]
struct NameRevEntry {
    tip_name: String,
    taggerdate: i64,
    from_tag: bool,
    distance: u64,
    generation: usize,
    // Relative path from tip: Vec of (is_merge_parent_idx, count)
    // E.g. base tip_name + suffix string
    suffix: String,
}

impl NameRevEntry {
    fn format_name(&self) -> String {
        if self.generation > 0 {
            format!("{}{}~{}", self.tip_name, self.suffix, self.generation)
        } else {
            format!("{}{}", self.tip_name, self.suffix)
        }
    }

    fn is_better_than(&self, other: &NameRevEntry) -> bool {
        if self.distance != other.distance {
            return self.distance < other.distance;
        }
        if self.from_tag != other.from_tag {
            return self.from_tag;
        }
        if self.taggerdate != other.taggerdate {
            return self.taggerdate < other.taggerdate;
        }
        self.tip_name < other.tip_name
    }
}

fn build_name_rev_map(
    repo: &Repo,
    tags_only: bool,
    ref_patterns: &[String],
    exclude_patterns: &[String],
    strip_tags_prefix: bool,
) -> Result<HashMap<ObjectId, NameRevEntry>, CliError> {
    let odb = repo.odb();
    let refs = repo.refs();
    let mut best: HashMap<ObjectId, NameRevEntry> = HashMap::new();

    #[derive(Clone, Eq, PartialEq)]
    struct QueueItem {
        distance: u64,
        commit_time: i64,
        oid: ObjectId,
    }
    impl Ord for QueueItem {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            // Min-heap by distance, then older commit time last
            other
                .distance
                .cmp(&self.distance)
                .then_with(|| self.commit_time.cmp(&other.commit_time))
                .then_with(|| other.oid.cmp(&self.oid))
        }
    }
    impl PartialOrd for QueueItem {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    let mut heap: BinaryHeap<QueueItem> = BinaryHeap::new();
    let all_refs = refs.list("refs/")?;

    for entry in all_refs {
        let name = entry.name().as_str();
        if tags_only && !name.starts_with("refs/tags/") {
            continue;
        }
        if !tags_only
            && !name.starts_with("refs/heads/")
            && !name.starts_with("refs/tags/")
            && !name.starts_with("refs/remotes/")
        {
            if ref_patterns.is_empty() {
                continue;
            }
        }
        if !ref_patterns.is_empty() {
            let mut matched = false;
            for pat in ref_patterns {
                let short = name.strip_prefix("refs/").unwrap_or(name);
                if ref_pattern_matches(pat, name)
                    || glob_match(pat, short, false)
                    || (tags_only
                        && name
                            .strip_prefix("refs/tags/")
                            .map(|t| glob_match(pat, t, false))
                            .unwrap_or(false))
                {
                    matched = true;
                    break;
                }
            }
            if !matched {
                continue;
            }
        }
        if !exclude_patterns.is_empty() {
            let short = name.strip_prefix("refs/").unwrap_or(name);
            let mut excluded = false;
            for pat in exclude_patterns {
                if ref_pattern_matches(pat, name)
                    || glob_match(pat, short, false)
                    || (tags_only
                        && name
                            .strip_prefix("refs/tags/")
                            .map(|t| glob_match(pat, t, false))
                            .unwrap_or(false))
                {
                    excluded = true;
                    break;
                }
            }
            if excluded {
                continue;
            }
        }

        let Some(mut oid) = resolve_ref_entry(refs, &entry)? else {
            continue;
        };
        let from_tag = name.starts_with("refs/tags/");
        let mut taggerdate = i64::MAX;
        let mut deref_tag = false;

        if let Some(obj) = odb.read(&oid)? {
            if obj.kind() == ObjectKind::Tag {
                if let Ok(tag) = Tag::parse(obj.data()) {
                    if let Some(tagger) = tag.tagger() {
                        taggerdate = tagger.when().seconds();
                    }
                }
                deref_tag = true;
                if let Ok(peeled) = peel_to_commit(odb, &oid) {
                    oid = peeled;
                } else {
                    continue;
                }
            } else if obj.kind() != ObjectKind::Commit {
                continue;
            }
        } else {
            continue;
        }

        let commit_time = read_commit_time(odb, &oid);
        if taggerdate == i64::MAX {
            taggerdate = commit_time;
        }

        let display_name = if let Some(h) = name.strip_prefix("refs/heads/") {
            h.to_string()
        } else if let Some(t) = name.strip_prefix("refs/tags/") {
            if strip_tags_prefix {
                t.to_string()
            } else {
                format!("tags/{}", t)
            }
        } else if let Some(r) = name.strip_prefix("refs/remotes/") {
            format!("remotes/{}", r)
        } else if let Some(s) = name.strip_prefix("refs/") {
            s.to_string()
        } else {
            name.to_string()
        };

        let mut base_dist: u64 = 0;
        if name.starts_with("refs/remotes/") {
            base_dist = 2;
        } else if !from_tag && !name.starts_with("refs/heads/") {
            base_dist = 3;
        }
        let suffix = if deref_tag {
            String::new()
        } else {
            String::new()
        };

        let cand = NameRevEntry {
            tip_name: display_name,
            taggerdate,
            from_tag,
            distance: base_dist,
            generation: 0,
            suffix,
        };

        let replace = match best.get(&oid) {
            Some(existing) => cand.is_better_than(existing),
            None => true,
        };
        if replace {
            best.insert(oid, cand);
            heap.push(QueueItem {
                distance: base_dist,
                commit_time,
                oid,
            });
        }
    }

    const MERGE_TRAVERSAL_WEIGHT: u64 = 65535;
    let mut parents_cache: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();

    while let Some(item) = heap.pop() {
        let Some(cur_entry) = best.get(&item.oid).cloned() else {
            continue;
        };
        if item.distance > cur_entry.distance {
            continue;
        }

        let parents = if let Some(ps) = parents_cache.get(&item.oid) {
            ps.clone()
        } else {
            let ps = if let Some(obj) = odb.read(&item.oid)? {
                if obj.kind() == ObjectKind::Commit {
                    Commit::parse(obj.data())
                        .map(|c| c.parents().to_vec())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            parents_cache.insert(item.oid, ps.clone());
            ps
        };

        for (pidx, &pid) in parents.iter().enumerate() {
            let (new_dist, new_gen, new_suffix) = if pidx == 0 {
                (
                    cur_entry.distance.saturating_add(1),
                    cur_entry.generation + 1,
                    cur_entry.suffix.clone(),
                )
            } else {
                let mut s = cur_entry.suffix.clone();
                if cur_entry.generation > 0 {
                    s.push_str(&format!("~{}", cur_entry.generation));
                }
                s.push_str(&format!("^{}", pidx + 1));
                (
                    cur_entry.distance.saturating_add(MERGE_TRAVERSAL_WEIGHT),
                    0,
                    s,
                )
            };

            let cand = NameRevEntry {
                tip_name: cur_entry.tip_name.clone(),
                taggerdate: cur_entry.taggerdate,
                from_tag: cur_entry.from_tag,
                distance: new_dist,
                generation: new_gen,
                suffix: new_suffix,
            };

            let replace = match best.get(&pid) {
                Some(existing) => cand.is_better_than(existing),
                None => true,
            };
            if replace {
                best.insert(pid, cand);
                let pt = read_commit_time(odb, &pid);
                heap.push(QueueItem {
                    distance: new_dist,
                    commit_time: pt,
                    oid: pid,
                });
            }
        }
    }

    Ok(best)
}

fn cmd_name_rev(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let mut tags_only = false;
    let mut all = false;
    let mut stdin_mode = false;
    let mut name_only = false;
    let mut no_undefined = false;
    let mut always = false;
    let mut ref_patterns: Vec<String> = Vec::new();
    let mut exclude_patterns: Vec<String> = Vec::new();
    let mut revs: Vec<String> = Vec::new();

    let mut i = 0;
    let mut end_opts = false;
    while i < args.len() {
        let a = &args[i];
        if !end_opts && a == "--" {
            end_opts = true;
            i += 1;
            continue;
        }
        if !end_opts && a.starts_with('-') && a.len() > 1 {
            match a.as_str() {
                "--tags" => tags_only = true,
                "--no-tags" => tags_only = false,
                "--all" => all = true,
                "--stdin" | "--annotate-stdin" => stdin_mode = true,
                "--name-only" => name_only = true,
                "--no-undefined" => no_undefined = true,
                "--undefined" => no_undefined = false,
                "--always" => always = true,
                "--no-always" => always = false,
                "--peel-tag" => {}
                "--no-refs" => ref_patterns.clear(),
                "--no-exclude" => exclude_patterns.clear(),
                "--refs" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--refs requires an argument"))?;
                    ref_patterns.push(v.clone());
                }
                "--exclude" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--exclude requires an argument"))?;
                    exclude_patterns.push(v.clone());
                }
                s if s.starts_with("--refs=") => {
                    ref_patterns.push(s["--refs=".len()..].to_string());
                }
                s if s.starts_with("--exclude=") => {
                    exclude_patterns.push(s["--exclude=".len()..].to_string());
                }
                other => {
                    return Err(CliError::usage(format!(
                        "error: unknown option `{}`",
                        other
                    )));
                }
            }
            i += 1;
            continue;
        }
        revs.push(a.clone());
        i += 1;
    }

    if (all || stdin_mode) && !revs.is_empty() {
        return Err(CliError::usage(
            "error: specify either a list, or --all, not both!",
        ));
    }

    let name_map = build_name_rev_map(&repo, tags_only, &ref_patterns, &exclude_patterns, false)?;
    let odb = repo.odb();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let format_one = |oid: &ObjectId| -> Result<String, CliError> {
        let target = peel_to_commit(odb, oid).unwrap_or(*oid);
        if let Some(entry) = name_map.get(&target) {
            let mut s = entry.format_name();
            // If exact tag target is an annotated tag object, or `--name-only` with `^0`:
            if entry.distance == 0 && entry.generation == 0 && entry.from_tag {
                if let Some(obj) = odb.read(oid)? {
                    if obj.kind() == ObjectKind::Commit && s.starts_with("tags/") {
                        // Upstream emits `tags/<t>^0` only if an annotated tag points to it and
                        // we're naming the commit itself — wait: upstream outputs `tags/<t>^0`
                        // for annotated tags and `tags/<t>` for lightweight tags!
                        let tag_short = &s["tags/".len()..];
                        let full = format!("refs/tags/{}", tag_short);
                        if let Ok(Some(tag_oid)) = repo.refs().resolve(&full) {
                            if let Ok(Some(tobj)) = odb.read(&tag_oid) {
                                if tobj.kind() == ObjectKind::Tag {
                                    s.push_str("^0");
                                }
                            }
                        }
                    }
                }
            }
            Ok(s)
        } else if always {
            Ok(abbrev_oid(odb, repo.config(), &target, None))
        } else if no_undefined {
            Err(CliError::fatal(format!("cannot describe '{}'", oid)))
        } else {
            Ok("undefined".to_string())
        }
    };

    if stdin_mode {
        let stdin = io::stdin();
        for line_res in stdin.lock().lines() {
            let line = line_res?;
            let bytes = line.as_bytes();
            let mut pos = 0usize;
            while pos < bytes.len() {
                if pos + 40 <= bytes.len()
                    && bytes[pos..pos + 40].iter().all(|b| b.is_ascii_hexdigit())
                    && (pos == 0 || !bytes[pos - 1].is_ascii_hexdigit())
                    && (pos + 40 == bytes.len() || !bytes[pos + 40].is_ascii_hexdigit())
                {
                    let hex = &line[pos..pos + 40];
                    if let Ok(oid) = ObjectId::from_hex(hex) {
                        if let Some(entry) = name_map.get(&oid) {
                            let name = entry.format_name();
                            if name_only {
                                write!(out, "{}", name)?;
                            } else {
                                write!(out, "{} ({})", hex, name)?;
                            }
                            pos += 40;
                            continue;
                        }
                    }
                }
                write!(out, "{}", bytes[pos] as char)?;
                pos += 1;
            }
            writeln!(out)?;
        }
        out.flush()?;
        return Ok(0);
    }

    if all {
        // Walk all reachable commits from all refs
        let mut walk = RevWalk::new(odb);
        for entry in repo.refs().list("refs/")? {
            if let Some(oid) = resolve_ref_entry(repo.refs(), &entry)? {
                if let Ok(cid) = peel_to_commit(odb, &oid) {
                    walk.push(cid);
                }
            }
        }
        walk.set_order(Order::CommitDate);
        for cid in walk.collect_all()? {
            let name = format_one(&cid)?;
            if name_only {
                writeln!(out, "{}", name)?;
            } else {
                writeln!(out, "{} {}", cid, name)?;
            }
        }
        out.flush()?;
        return Ok(0);
    }

    for rev in &revs {
        let oid = resolve_rev_extended(&repo, None, rev)?;
        let name = format_one(&oid)?;
        if name_only {
            writeln!(out, "{}", name)?;
        } else {
            writeln!(out, "{} {}", rev, name)?;
        }
    }
    out.flush()?;
    Ok(0)
}

// ===========================================================================
// `describe`
// ===========================================================================

#[derive(Clone, Debug)]
pub(crate) struct DescribeCliOpts {
    pub(crate) use_tags: bool,
    pub(crate) use_all: bool,
    pub(crate) long_fmt: bool,
    pub(crate) abbrev: Option<usize>,
    pub(crate) max_candidates: usize,
    pub(crate) exact_match: bool,
    pub(crate) first_parent: bool,
    pub(crate) always: bool,
    pub(crate) debug: bool,
    pub(crate) match_pats: Vec<String>,
    pub(crate) exclude_pats: Vec<String>,
}

impl Default for DescribeCliOpts {
    fn default() -> Self {
        DescribeCliOpts {
            use_tags: false,
            use_all: false,
            long_fmt: false,
            abbrev: None,
            max_candidates: 10,
            exact_match: false,
            first_parent: false,
            always: false,
            debug: false,
            match_pats: Vec::new(),
            exclude_pats: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
struct DescribeTagCandidate {
    name: String,
    prio: u8,
    date: i64,
}

enum DescribeOutcome {
    Described(String),
    NoExactMatch,
    NoNamesFound,
}

fn collect_describe_tag_map(
    repo: &Repo,
    dopts: &DescribeCliOpts,
) -> Result<HashMap<ObjectId, DescribeTagCandidate>, CliError> {
    let odb = repo.odb();
    // Priority: annotated tag (2) > lightweight tag (1) > other ref (0).
    let mut tag_map: HashMap<ObjectId, DescribeTagCandidate> = HashMap::new();
    for entry in repo.refs().list("refs/")? {
        let full = entry.name().as_str();
        let is_tag = full.starts_with("refs/tags/");
        if !is_tag && !dopts.use_all {
            continue;
        }
        let Some(oid) = resolve_ref_entry(repo.refs(), &entry)? else {
            continue;
        };
        let Some(obj) = odb.read(&oid)? else {
            continue;
        };
        let (is_annotated, tag_date, commit_oid) = if obj.kind() == ObjectKind::Tag {
            let td = Tag::parse(obj.data())
                .ok()
                .and_then(|t| t.tagger().map(|s| s.when().seconds()))
                .unwrap_or(0);
            let Ok(cid) = peel_to_commit(odb, &oid) else {
                continue;
            };
            (true, td, cid)
        } else if obj.kind() == ObjectKind::Commit {
            let cd = Commit::parse(obj.data())
                .ok()
                .map(|c| c.committer().when().seconds())
                .unwrap_or(0);
            (false, cd, oid)
        } else {
            continue;
        };

        if is_tag && !is_annotated && !dopts.use_tags && !dopts.use_all {
            continue;
        }

        let short_name = if let Some(t) = full.strip_prefix("refs/tags/") {
            if dopts.use_all {
                format!("tags/{}", t)
            } else {
                t.to_string()
            }
        } else if let Some(h) = full.strip_prefix("refs/heads/") {
            format!("heads/{}", h)
        } else if let Some(r) = full.strip_prefix("refs/remotes/") {
            format!("remotes/{}", r)
        } else {
            full.strip_prefix("refs/").unwrap_or(full).to_string()
        };

        let match_target = full.strip_prefix("refs/tags/").unwrap_or(&short_name);
        if !dopts.match_pats.is_empty()
            && !dopts
                .match_pats
                .iter()
                .any(|p| glob_match(p, match_target, false))
        {
            continue;
        }
        if !dopts.exclude_pats.is_empty()
            && dopts
                .exclude_pats
                .iter()
                .any(|p| glob_match(p, match_target, false))
        {
            continue;
        }

        let prio = if is_tag && is_annotated {
            2
        } else if is_tag {
            1
        } else {
            0
        };
        let cand = DescribeTagCandidate {
            name: short_name,
            prio,
            date: tag_date,
        };
        let replace = match tag_map.get(&commit_oid) {
            None => true,
            Some(old) => (cand.prio, cand.date, &cand.name) > (old.prio, old.date, &old.name),
        };
        if replace {
            tag_map.insert(commit_oid, cand);
        }
    }
    Ok(tag_map)
}

fn describe_commit_with_map(
    repo: &Repo,
    commit_oid: &ObjectId,
    dopts: &DescribeCliOpts,
    tag_map: &HashMap<ObjectId, DescribeTagCandidate>,
    default_abbrev: Option<usize>,
) -> Result<DescribeOutcome, CliError> {
    let odb = repo.odb();
    let abbrev_len = default_abbrev;
    let short_hash = if abbrev_len == Some(0) {
        String::new()
    } else {
        abbrev_oid(odb, repo.config(), commit_oid, abbrev_len)
    };

    // Check exact match first
    if let Some(cand) = tag_map.get(commit_oid) {
        let out = if dopts.long_fmt && abbrev_len != Some(0) {
            format!("{}-0-g{}", cand.name, short_hash)
        } else {
            cand.name.clone()
        };
        return Ok(DescribeOutcome::Described(out));
    }

    if dopts.exact_match || dopts.max_candidates == 0 {
        if dopts.always {
            return Ok(DescribeOutcome::Described(abbrev_oid(
                odb,
                repo.config(),
                commit_oid,
                default_abbrev,
            )));
        }
        return Ok(DescribeOutcome::NoExactMatch);
    }

    // Walk backwards from commit_oid (priority queue by commit date descending)
    // to find up to `max_candidates` reachable tagged commits, then compute exact
    // `commit ^tag` depth for each candidate and choose the one with minimal depth.
    let mut found_tags: Vec<(ObjectId, DescribeTagCandidate)> = Vec::new();
    let mut seen: HashSet<ObjectId> = HashSet::new();
    let mut queue: BinaryHeap<(i64, ObjectId)> = BinaryHeap::new();
    seen.insert(*commit_oid);
    queue.push((read_commit_time(odb, commit_oid), *commit_oid));

    while let Some((_, cur)) = queue.pop() {
        if cur != *commit_oid {
            if let Some(cand) = tag_map.get(&cur) {
                found_tags.push((cur, cand.clone()));
                if found_tags.len() >= dopts.max_candidates {
                    break;
                }
            }
        }
        if let Some(obj) = odb.read(&cur)? {
            if obj.kind() == ObjectKind::Commit {
                if let Ok(c) = Commit::parse(obj.data()) {
                    let ps: &[ObjectId] = if dopts.first_parent {
                        &c.parents()[..c.parents().len().min(1)]
                    } else {
                        c.parents()
                    };
                    for &p in ps {
                        if seen.insert(p) {
                            queue.push((read_commit_time(odb, &p), p));
                        }
                    }
                }
            }
        }
    }

    if found_tags.is_empty() {
        if dopts.always {
            return Ok(DescribeOutcome::Described(abbrev_oid(
                odb,
                repo.config(),
                commit_oid,
                default_abbrev,
            )));
        }
        return Ok(DescribeOutcome::NoNamesFound);
    }

    // Score each candidate by exact number of commits in `commit_oid ^tag_oid`.
    let mut best_cand: Option<(usize, DescribeTagCandidate)> = None;
    for (tag_oid, cand) in found_tags {
        let mut walk = RevWalk::new(odb);
        walk.push(*commit_oid);
        walk.hide(tag_oid);
        if dopts.first_parent {
            walk.set_first_parent(true);
        }
        let depth = walk.collect_all()?.len();
        if dopts.debug {
            eprintln!("  {} ({})", cand.name, depth);
        }
        let better = match &best_cand {
            None => true,
            Some((bd, bc)) => {
                if depth != *bd {
                    depth < *bd
                } else if cand.prio != bc.prio {
                    cand.prio > bc.prio
                } else {
                    cand.date > bc.date
                }
            }
        };
        if better {
            best_cand = Some((depth, cand));
        }
    }

    let (depth, cand) = best_cand.expect("non-empty");
    let out = if abbrev_len == Some(0) {
        cand.name
    } else {
        format!("{}-{}-g{}", cand.name, depth, short_hash)
    };
    Ok(DescribeOutcome::Described(out))
}

/// Describes a single commit OID silently (returns `Ok(None)` if no matching tag is found)
/// for `%(describe[:options])` pretty formatting.
pub(crate) fn describe_commit_oid(
    repo: &Repo,
    commit_oid: &ObjectId,
    dopts: &DescribeCliOpts,
) -> Result<Option<String>, CliError> {
    let tag_map = collect_describe_tag_map(repo, dopts)?;
    let default_abbrev = dopts.abbrev.or_else(|| {
        repo.config()
            .get("core.abbrev")
            .and_then(|s| s.parse::<usize>().ok())
    });
    match describe_commit_with_map(repo, commit_oid, dopts, &tag_map, default_abbrev)? {
        DescribeOutcome::Described(s) => Ok(Some(s)),
        DescribeOutcome::NoExactMatch | DescribeOutcome::NoNamesFound => Ok(None),
    }
}

fn cmd_describe(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let mut dopts = DescribeCliOpts::default();
    let mut contains = false;
    let mut dirty_mark: Option<String> = None;
    let mut broken_mark: Option<String> = None;
    let mut revs: Vec<String> = Vec::new();

    let mut i = 0;
    let mut end_opts = false;
    while i < args.len() {
        let a = &args[i];
        if !end_opts && a == "--" {
            end_opts = true;
            i += 1;
            continue;
        }
        if !end_opts && a.starts_with('-') && a.len() > 1 {
            match a.as_str() {
                "--tags" => dopts.use_tags = true,
                "--no-tags" => dopts.use_tags = false,
                "--all" => dopts.use_all = true,
                "--no-all" => dopts.use_all = false,
                "--long" => dopts.long_fmt = true,
                "--no-long" => dopts.long_fmt = false,
                "--exact-match" => dopts.exact_match = true,
                "--no-exact-match" => dopts.exact_match = false,
                "--first-parent" => dopts.first_parent = true,
                "--no-first-parent" => dopts.first_parent = false,
                "--always" => dopts.always = true,
                "--no-always" => dopts.always = false,
                "--contains" => contains = true,
                "--no-contains" => contains = false,
                "--debug" => dopts.debug = true,
                "--no-debug" => dopts.debug = false,
                "--dirty" => dirty_mark = Some("-dirty".to_string()),
                "--broken" => broken_mark = Some("-broken".to_string()),
                "--abbrev" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--abbrev requires a value"))?;
                    dopts.abbrev = Some(
                        v.parse::<usize>()
                            .map_err(|_| CliError::usage(format!("invalid --abbrev '{}'", v)))?,
                    );
                }
                "--candidates" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--candidates requires a value"))?;
                    dopts.max_candidates = v
                        .parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid --candidates '{}'", v)))?;
                }
                "--match" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--match requires a pattern"))?;
                    dopts.match_pats.push(v.clone());
                }
                "--exclude" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--exclude requires a pattern"))?;
                    dopts.exclude_pats.push(v.clone());
                }
                s if s.starts_with("--abbrev=") => {
                    let v = &s["--abbrev=".len()..];
                    dopts.abbrev = Some(
                        v.parse::<usize>()
                            .map_err(|_| CliError::usage(format!("invalid --abbrev '{}'", v)))?,
                    );
                }
                s if s.starts_with("--candidates=") => {
                    let v = &s["--candidates=".len()..];
                    dopts.max_candidates = v
                        .parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid --candidates '{}'", v)))?;
                }
                s if s.starts_with("--dirty=") => {
                    dirty_mark = Some(s["--dirty=".len()..].to_string());
                }
                s if s.starts_with("--broken=") => {
                    broken_mark = Some(s["--broken=".len()..].to_string());
                }
                s if s.starts_with("--match=") => {
                    dopts.match_pats.push(s["--match=".len()..].to_string());
                }
                s if s.starts_with("--exclude=") => {
                    dopts.exclude_pats.push(s["--exclude=".len()..].to_string());
                }
                other => {
                    return Err(CliError::usage(format!(
                        "error: unknown option `{}`",
                        other
                    )));
                }
            }
            i += 1;
            continue;
        }
        revs.push(a.clone());
        i += 1;
    }

    if (dirty_mark.is_some() || broken_mark.is_some()) && !revs.is_empty() {
        return Err(CliError::fatal(
            "--dirty is incompatible with commit-ishes",
        ));
    }

    let odb = repo.odb();
    let targets: Vec<String> = if revs.is_empty() {
        vec!["HEAD".to_string()]
    } else {
        revs.clone()
    };

    if contains {
        let name_map = build_name_rev_map(
            &repo,
            !dopts.use_all,
            &dopts.match_pats,
            &dopts.exclude_pats,
            !dopts.use_all,
        )?;
        for rev in &targets {
            let oid = resolve_rev_extended(&repo, None, rev)?;
            let cid = peel_to_commit(odb, &oid)?;
            if let Some(entry) = name_map.get(&cid) {
                println!("{}", entry.format_name());
            } else if dopts.always {
                println!("{}", abbrev_oid(odb, repo.config(), &cid, dopts.abbrev));
            } else {
                return Err(CliError::fatal(format!("cannot describe '{}'", cid)));
            }
        }
        return Ok(0);
    }

    let tag_map = collect_describe_tag_map(&repo, &dopts)?;

    // Check dirty state if `--dirty` / `--broken` requested (only when revs is empty).
    let mut suffix_mark = String::new();
    if revs.is_empty() && (dirty_mark.is_some() || broken_mark.is_some()) {
        let is_dirty_res = (|| -> Result<bool, CliError> {
            let mut idx = repo.index()?;
            let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
            let sopts = StatusOptions {
                untracked: None,
                may_write_index: !opts.no_optional_locks,
                ..StatusOptions::default()
            };
            let report =
                worktree_status(repo.paths(), odb, repo.refs(), &mut idx, &ignore, &sopts)?;
            Ok(!report.is_clean())
        })();
        match is_dirty_res {
            Ok(true) => {
                if let Some(ref m) = dirty_mark {
                    suffix_mark = m.clone();
                }
            }
            Ok(false) => {}
            Err(_) => {
                if let Some(ref m) = broken_mark {
                    suffix_mark = m.clone();
                } else if let Some(ref m) = dirty_mark {
                    suffix_mark = m.clone();
                }
            }
        }
    }

    let default_abbrev = dopts.abbrev.or_else(|| {
        repo.config()
            .get("core.abbrev")
            .and_then(|s| s.parse::<usize>().ok())
    });

    for rev in &targets {
        let oid = resolve_rev_extended(&repo, None, rev)?;
        let commit_oid = peel_to_commit(odb, &oid)?;
        match describe_commit_with_map(&repo, &commit_oid, &dopts, &tag_map, default_abbrev)? {
            DescribeOutcome::Described(s) => println!("{}{}", s, suffix_mark),
            DescribeOutcome::NoExactMatch => {
                return Err(CliError::fatal(format!(
                    "no tag exactly matches '{}'",
                    commit_oid
                )));
            }
            DescribeOutcome::NoNamesFound => {
                return Err(CliError::fatal(
                    "No names found, cannot describe anything.",
                ));
            }
        }
    }

    Ok(0)
}

// ===========================================================================
// `cherry`
// ===========================================================================

fn cmd_cherry(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let odb = repo.odb();

    let mut verbose = false;
    let mut abbrev: Option<usize> = None;
    let mut pos: Vec<String> = Vec::new();

    let mut i = 0;
    let mut end_opts = false;
    while i < args.len() {
        let a = &args[i];
        if !end_opts && a == "--" {
            end_opts = true;
            i += 1;
            continue;
        }
        if !end_opts && a.starts_with('-') && a.len() > 1 {
            match a.as_str() {
                "-v" => verbose = true,
                "--abbrev" => abbrev = Some(7),
                s if s.starts_with("--abbrev=") => {
                    let v = &s["--abbrev=".len()..];
                    abbrev = Some(
                        v.parse::<usize>()
                            .map_err(|_| CliError::usage(format!("invalid --abbrev '{}'", v)))?,
                    );
                }
                other => {
                    return Err(CliError::usage(format!(
                        "error: unknown option `{}`",
                        other
                    )));
                }
            }
            i += 1;
            continue;
        }
        pos.push(a.clone());
        i += 1;
    }

    if pos.len() > 3 {
        return Err(CliError::usage("usage: git cherry [-v] [<upstream> [<head> [<limit>]]]"));
    }

    let upstream_spec = if let Some(u) = pos.first() {
        u.clone()
    } else {
        // Use @{upstream} of current branch
        let cur = current_head_refname(&repo)
            .and_then(|r| r.strip_prefix("refs/heads/").map(|s| s.to_string()))
            .ok_or_else(|| CliError::fatal("Could not find a tracked remote branch, please specify <upstream> manually."))?;
        resolve_upstream_refname(&repo, &cur).map_err(|_| {
            CliError::fatal(
                "Could not find a tracked remote branch, please specify <upstream> manually.",
            )
        })?
    };

    let head_spec = pos.get(1).map(|s| s.as_str()).unwrap_or("HEAD");
    let limit_spec = pos.get(2).map(|s| s.as_str());

    let upstream_oid = peel_to_commit(odb, &resolve_rev_extended(&repo, None, &upstream_spec)?)?;
    let head_oid = peel_to_commit(odb, &resolve_rev_extended(&repo, None, head_spec)?)?;
    let limit_oid = match limit_spec {
        Some(l) => Some(peel_to_commit(odb, &resolve_rev_extended(&repo, None, l)?)?),
        None => None,
    };

    // Upstream commits: `upstream ^head`
    let mut up_walk = RevWalk::new(odb);
    up_walk.push(upstream_oid);
    up_walk.hide(head_oid);
    let up_commits = up_walk.collect_all()?;
    let mut up_patch_ids: HashSet<ObjectId> = HashSet::new();
    for cid in &up_commits {
        if let Some(obj) = odb.read(cid)? {
            if let Ok(c) = Commit::parse(obj.data()) {
                if c.parents().len() > 1 {
                    continue;
                }
            }
        }
        if let Some(pid) = compute_commit_patch_id(odb, cid, None)? {
            up_patch_ids.insert(pid);
        }
    }

    // Head commits: `head ^upstream [^limit]`, emitted oldest-first
    let mut head_walk = RevWalk::new(odb);
    head_walk.push(head_oid);
    head_walk.hide(upstream_oid);
    if let Some(l) = limit_oid {
        head_walk.hide(l);
    }
    head_walk.set_order(Order::Topo);
    let mut head_commits = head_walk.collect_all()?;
    head_commits.reverse();

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for cid in &head_commits {
        let Some(obj) = odb.read(cid)? else {
            continue;
        };
        let Ok(c) = Commit::parse(obj.data()) else {
            continue;
        };
        if c.parents().len() > 1 {
            continue;
        }
        let pid = compute_commit_patch_id(odb, cid, None)?;
        let sign = match pid {
            Some(ref id) if up_patch_ids.contains(id) => '-',
            _ => '+',
        };
        let oid_str = match abbrev {
            Some(n) => abbrev_oid(odb, repo.config(), cid, Some(n)),
            None => cid.to_string(),
        };
        if verbose {
            let subj = commit_subject(&c);
            writeln!(out, "{} {} {}", sign, oid_str, subj)?;
        } else {
            writeln!(out, "{} {}", sign, oid_str)?;
        }
    }
    out.flush()?;
    Ok(0)
}

// ===========================================================================
// `patch-id`
// ===========================================================================

fn cmd_patch_id(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    // Check config `patchid.stable` and `patchid.verbatim` if inside a repo
    let mut stable = false;
    let mut verbatim = false;
    if let Ok(repo) = Repo::open(opts) {
        if let Some(Ok(v)) = repo.config().get_bool("patchid.stable") {
            stable = v;
        }
        if let Some(Ok(v)) = repo.config().get_bool("patchid.verbatim") {
            verbatim = v;
            if v {
                stable = true;
            }
        }
    }

    for a in args {
        match a.as_str() {
            "--stable" => {
                stable = true;
                verbatim = false;
            }
            "--unstable" => {
                stable = false;
                verbatim = false;
            }
            "--verbatim" => {
                verbatim = true;
                stable = true;
            }
            other => {
                return Err(CliError::usage(format!(
                    "usage: git patch-id [--stable | --unstable | --verbatim] (unexpected '{}')",
                    other
                )));
            }
        }
    }

    let stdin = io::stdin();
    let mut reader = io::BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    run_patch_id_stream(&mut reader, &mut out, stable, verbatim)?;
    out.flush()?;
    Ok(0)
}

fn run_patch_id_stream<R: BufRead, W: Write>(
    reader: &mut R,
    out: &mut W,
    stable: bool,
    verbatim: bool,
) -> Result<(), CliError> {
    let mut current_commit = "0000000000000000000000000000000000000000".to_string();
    let mut in_diff = false;
    let mut in_hunk = false;
    let mut hunk_before: usize = 0;
    let mut hunk_after: usize = 0;
    let mut unstable_hasher = Sha1::new();
    let mut file_hasher = Sha1::new();
    let mut file_has_hunk = false;
    let mut stable_sum = [0u8; 20];
    let mut patch_has_diff = false;
    let mut last_index_oids: Option<(Vec<u8>, Vec<u8>)> = None;

    let flush_file = |file_hasher: &mut Sha1,
                      file_has_hunk: &mut bool,
                      stable_sum: &mut [u8; 20],
                      patch_has_diff: &mut bool| {
        if *file_has_hunk {
            let h = std::mem::replace(file_hasher, Sha1::new());
            let d = h.finish();
            add_sha1_to_sum(stable_sum, &d);
            *patch_has_diff = true;
            *file_has_hunk = false;
        } else {
            *file_hasher = Sha1::new();
        }
    };

    let flush_patch = |out: &mut W,
                       stable: bool,
                       current_commit: &str,
                       unstable_hasher: &mut Sha1,
                       file_hasher: &mut Sha1,
                       file_has_hunk: &mut bool,
                       stable_sum: &mut [u8; 20],
                       patch_has_diff: &mut bool|
     -> Result<(), CliError> {
        if stable {
            flush_file(file_hasher, file_has_hunk, stable_sum, patch_has_diff);
        }
        if *patch_has_diff {
            let oid = if stable {
                ObjectId::from_bytes(*stable_sum)
            } else {
                let h = std::mem::replace(unstable_hasher, Sha1::new());
                ObjectId::from_bytes(h.finish())
            };
            writeln!(out, "{} {}", oid, current_commit)?;
        }
        *unstable_hasher = Sha1::new();
        *file_hasher = Sha1::new();
        *file_has_hunk = false;
        *stable_sum = [0u8; 20];
        *patch_has_diff = false;
        Ok(())
    };

    let parse_commit_hex = |line: &[u8]| -> Option<String> {
        let rest = if let Some(r) = line.strip_prefix(b"commit ") {
            r
        } else if let Some(r) = line.strip_prefix(b"From ") {
            r
        } else {
            return None;
        };
        let rest = rest.strip_prefix(b"-").unwrap_or(rest);
        if rest.len() >= 40 && rest[..40].iter().all(|b| b.is_ascii_hexdigit()) {
            let after_ok = rest.len() == 40
                || rest[40] == b' '
                || rest[40] == b'\t'
                || rest[40] == b'\r'
                || rest[40] == b'\n';
            if after_ok {
                return Some(String::from_utf8_lossy(&rest[..40]).to_ascii_lowercase());
            }
        }
        None
    };

    let parse_hunk_counts = |line: &[u8]| -> Option<(usize, usize)> {
        // @@ -a,b +c,d @@
        let s = std::str::from_utf8(line).ok()?;
        let rest = s.strip_prefix("@@ -")?;
        let end = rest.find(" @@")?;
        let header = &rest[..end];
        let mut parts = header.split_whitespace();
        let old_p = parts.next()?;
        let new_p = parts.next()?.strip_prefix('+')?;
        let old_c = match old_p.split_once(',') {
            Some((_, c)) => c.parse::<usize>().ok()?,
            None => 1,
        };
        let new_c = match new_p.split_once(',') {
            Some((_, c)) => c.parse::<usize>().ok()?,
            None => 1,
        };
        Some((old_c, new_c))
    };

    let mut raw_line = Vec::new();
    loop {
        raw_line.clear();
        let n = reader.read_until(b'\n', &mut raw_line)?;
        if n == 0 {
            break;
        }

        // Check for new commit boundary when not in the middle of a hunk
        if !in_hunk {
            if let Some(hex) = parse_commit_hex(&raw_line) {
                if patch_has_diff || file_has_hunk {
                    flush_patch(
                        out,
                        stable,
                        &current_commit,
                        &mut unstable_hasher,
                        &mut file_hasher,
                        &mut file_has_hunk,
                        &mut stable_sum,
                        &mut patch_has_diff,
                    )?;
                }
                current_commit = hex;
                in_diff = false;
                continue;
            }
        }

        if raw_line.starts_with(b"diff --git ")
            || raw_line.starts_with(b"diff --cc ")
            || raw_line.starts_with(b"diff --combined ")
        {
            if stable {
                flush_file(
                    &mut file_hasher,
                    &mut file_has_hunk,
                    &mut stable_sum,
                    &mut patch_has_diff,
                );
            }
            in_diff = true;
            in_hunk = false;
            last_index_oids = None;
            let h = if stable {
                &mut file_hasher
            } else {
                &mut unstable_hasher
            };
            feed_patch_id_line(h, &raw_line, verbatim);
            continue;
        }

        // Signature / MIME footer terminates diff body
        if !in_hunk
            && (raw_line == b"-- \n"
                || raw_line == b"--\n"
                || raw_line == b"-- \r\n"
                || raw_line == b"--\r\n")
        {
            in_diff = false;
            last_index_oids = None;
            continue;
        }

        if in_diff && !in_hunk && raw_line.starts_with(b"index ") {
            if let Ok(s) = std::str::from_utf8(&raw_line[6..]) {
                let tok = s.split_whitespace().next().unwrap_or("");
                if let Some((a, b)) = tok.split_once("..") {
                    if !a.is_empty()
                        && !b.is_empty()
                        && a.bytes().all(|c| c.is_ascii_hexdigit())
                        && b.bytes().all(|c| c.is_ascii_hexdigit())
                    {
                        last_index_oids = Some((a.as_bytes().to_vec(), b.as_bytes().to_vec()));
                    }
                }
            }
            continue;
        }

        if in_diff
            && !in_hunk
            && (raw_line.starts_with(b"Binary files ")
                || raw_line.starts_with(b"GIT binary patch"))
        {
            if let Some((ref a, ref b)) = last_index_oids {
                let h = if stable {
                    &mut file_hasher
                } else {
                    &mut unstable_hasher
                };
                h.update(a);
                h.update(b);
                if stable {
                    file_has_hunk = true;
                } else {
                    patch_has_diff = true;
                }
                last_index_oids = None;
            }
            continue;
        }

        if in_diff && raw_line.starts_with(b"\\ ") {
            if verbatim {
                let h = if stable {
                    &mut file_hasher
                } else {
                    &mut unstable_hasher
                };
                feed_patch_id_line(h, &raw_line, verbatim);
            }
            continue;
        }

        if raw_line.starts_with(b"--- ") && !in_hunk {
            if !in_diff {
                if stable {
                    flush_file(
                        &mut file_hasher,
                        &mut file_has_hunk,
                        &mut stable_sum,
                        &mut patch_has_diff,
                    );
                }
                in_diff = true;
            }
            let h = if stable {
                &mut file_hasher
            } else {
                &mut unstable_hasher
            };
            feed_patch_id_line(h, &raw_line, verbatim);
            continue;
        }

        if raw_line.starts_with(b"+++ ") && in_diff && !in_hunk {
            let h = if stable {
                &mut file_hasher
            } else {
                &mut unstable_hasher
            };
            feed_patch_id_line(h, &raw_line, verbatim);
            continue;
        }

        if in_diff && raw_line.starts_with(b"@@ ") {
            if let Some((b, a)) = parse_hunk_counts(&raw_line) {
                hunk_before = b;
                hunk_after = a;
                in_hunk = hunk_before > 0 || hunk_after > 0;
                if stable {
                    file_has_hunk = true;
                } else {
                    patch_has_diff = true;
                }
            }
            continue;
        }

        if in_hunk {
            if raw_line.starts_with(b"\\ ") {
                // `\ No newline at end of file` does not decrement hunk line counts
                continue;
            }
            let first = raw_line.first().copied().unwrap_or(0);
            match first {
                b' ' | b'\n' | b'\r' => {
                    hunk_before = hunk_before.saturating_sub(1);
                    hunk_after = hunk_after.saturating_sub(1);
                }
                b'-' => {
                    hunk_before = hunk_before.saturating_sub(1);
                }
                b'+' => {
                    hunk_after = hunk_after.saturating_sub(1);
                }
                _ => {
                    in_hunk = false;
                    continue;
                }
            }
            let h = if stable {
                &mut file_hasher
            } else {
                &mut unstable_hasher
            };
            feed_patch_id_line(h, &raw_line, verbatim);
            if stable {
                file_has_hunk = true;
            } else {
                patch_has_diff = true;
            }
            if hunk_before == 0 && hunk_after == 0 {
                in_hunk = false;
            }
            continue;
        }

        // Ignore `index `, `old mode`, `new mode`, `similarity index`, etc.
    }

    flush_patch(
        out,
        stable,
        &current_commit,
        &mut unstable_hasher,
        &mut file_hasher,
        &mut file_has_hunk,
        &mut stable_sum,
        &mut patch_has_diff,
    )?;
    Ok(())
}

// ===========================================================================
// `format-patch`
// ===========================================================================

fn sanitize_patch_subject(subject: &str, max_len: usize) -> String {
    let mut out = String::new();
    let mut prev_dash = true;
    for ch in subject.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_dash = false;
        } else if ch == '.' && !out.is_empty() && !prev_dash {
            out.push('.');
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') || out.ends_with('.') {
        out.pop();
    }
    if out.len() > max_len {
        out.truncate(max_len);
        while out.ends_with('-') || out.ends_with('.') {
            out.pop();
        }
    }
    if out.is_empty() {
        "patch".to_string()
    } else {
        out
    }
}

fn cmd_format_patch(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let odb = repo.odb();
    let config = repo.config();

    let mut out_dir: Option<PathBuf> = None;
    let mut to_stdout = false;
    let mut numbered: Option<bool> = None;
    let mut start_number: usize = 1;
    let mut subject_prefix = config
        .get("format.subjectprefix")
        .unwrap_or_else(|| "PATCH".to_string());
    let mut reroll_count: Option<String> = None;
    let mut signoff = config
        .get_bool("format.signoff")
        .and_then(|r| r.ok())
        .unwrap_or(false);
    let mut cover_letter = false;
    let mut numbered_files = false;
    let mut suffix = config
        .get("format.suffix")
        .unwrap_or_else(|| ".patch".to_string());
    let mut keep_subject = false;
    let mut show_stat = true;
    let mut quiet = false;
    let mut root_mode = false;
    let mut zero_commit = false;
    let mut max_count: Option<usize> = None;
    let mut base_commit_opt: Option<String> = None;
    let mut signature: Option<String> = match config.get("format.signature").as_deref() {
        Some("") => None,
        Some(s) => Some(s.to_string()),
        None => Some("2.39.5".to_string()),
    };
    let mut extra_headers: Vec<String> = Vec::new();
    let mut in_reply_to: Option<String> = None;
    let mut filename_max_len: usize = 64;
    let mut diff_opts = DiffCliOpts::default();
    diff_opts.patch = true;
    diff_opts.root = true;
    diff_opts.rotate_to_strict = false;

    let mut rev_args: Vec<String> = Vec::new();
    let mut path_args: Vec<String> = Vec::new();

    let mut i = 0;
    let mut seen_dashdash = false;
    while i < args.len() {
        let a = &args[i];
        if !seen_dashdash && a == "--" {
            seen_dashdash = true;
            i += 1;
            continue;
        }
        if seen_dashdash {
            path_args.push(a.clone());
            i += 1;
            continue;
        }
        if a.starts_with('-') && a.len() > 1 {
            // Check `-<N>` numeric count
            if a.len() >= 2 && a[1..].bytes().all(|b| b.is_ascii_digit()) {
                max_count = Some(
                    a[1..]
                        .parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid count '{}'", a)))?,
                );
                i += 1;
                continue;
            }
            match a.as_str() {
                "-o" | "--output-directory" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("-o requires a directory"))?;
                    out_dir = Some(PathBuf::from(v));
                }
                "--stdout" => to_stdout = true,
                "-n" | "--numbered" => numbered = Some(true),
                "-N" | "--no-numbered" => numbered = Some(false),
                "--start-number" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--start-number requires a number"))?;
                    start_number = v
                        .parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid --start-number '{}'", v)))?;
                }
                "--subject-prefix" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--subject-prefix requires a value"))?;
                    subject_prefix = v.clone();
                }
                "--rfc" => subject_prefix = "RFC PATCH".to_string(),
                "-v" | "--reroll-count" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("-v requires a value"))?;
                    reroll_count = Some(v.clone());
                }
                "-s" | "--signoff" => signoff = true,
                "--no-signoff" => signoff = false,
                "--cover-letter" => cover_letter = true,
                "--no-cover-letter" => cover_letter = false,
                "--numbered-files" => numbered_files = true,
                "--no-numbered-files" => numbered_files = false,
                "-k" | "--keep-subject" => keep_subject = true,
                "--no-keep-subject" => keep_subject = false,
                "--stat" => show_stat = true,
                "--no-stat" => show_stat = false,
                "-q" | "--quiet" => quiet = true,
                "--root" => root_mode = true,
                "--zero-commit" => zero_commit = true,
                "--no-signature" => signature = None,
                "--no-thread" | "--thread" | "--attach" | "--no-attach" | "--inline" => {}
                "--in-reply-to" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--in-reply-to requires a value"))?;
                    in_reply_to = Some(v.clone());
                }
                "--to" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--to requires a value"))?;
                    extra_headers.push(format!("To: {}", v));
                }
                "--cc" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--cc requires a value"))?;
                    extra_headers.push(format!("Cc: {}", v));
                }
                "--add-header" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--add-header requires a value"))?;
                    extra_headers.push(v.clone());
                }
                "--base" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--base requires a value"))?;
                    base_commit_opt = Some(v.clone());
                }
                "--max-count" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--max-count requires a value"))?;
                    max_count = Some(
                        v.parse::<usize>()
                            .map_err(|_| CliError::usage(format!("invalid --max-count '{}'", v)))?,
                    );
                }
                s if s.starts_with("--output-directory=") => {
                    out_dir = Some(PathBuf::from(&s["--output-directory=".len()..]));
                }
                s if s.starts_with("-o") && s.len() > 2 => {
                    out_dir = Some(PathBuf::from(&s[2..]));
                }
                s if s.starts_with("--start-number=") => {
                    let v = &s["--start-number=".len()..];
                    start_number = v
                        .parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid --start-number '{}'", v)))?;
                }
                s if s.starts_with("--subject-prefix=") => {
                    subject_prefix = s["--subject-prefix=".len()..].to_string();
                }
                s if s.starts_with("--reroll-count=") => {
                    reroll_count = Some(s["--reroll-count=".len()..].to_string());
                }
                s if s.starts_with("-v") && s.len() > 2 => {
                    reroll_count = Some(s[2..].to_string());
                }
                s if s.starts_with("--suffix=") => {
                    suffix = s["--suffix=".len()..].to_string();
                }
                s if s.starts_with("--signature=") => {
                    let v = &s["--signature=".len()..];
                    signature = if v.is_empty() {
                        None
                    } else {
                        Some(v.to_string())
                    };
                }
                s if s.starts_with("--signature-file=") => {
                    let p = &s["--signature-file=".len()..];
                    let content = fs::read_to_string(p)?;
                    signature = Some(content.trim_end_matches('\n').to_string());
                }
                s if s.starts_with("--in-reply-to=") => {
                    in_reply_to = Some(s["--in-reply-to=".len()..].to_string());
                }
                s if s.starts_with("--to=") => {
                    extra_headers.push(format!("To: {}", &s["--to=".len()..]));
                }
                s if s.starts_with("--cc=") => {
                    extra_headers.push(format!("Cc: {}", &s["--cc=".len()..]));
                }
                s if s.starts_with("--add-header=") => {
                    extra_headers.push(s["--add-header=".len()..].to_string());
                }
                s if s.starts_with("--base=") => {
                    base_commit_opt = Some(s["--base=".len()..].to_string());
                }
                s if s.starts_with("--max-count=") => {
                    let v = &s["--max-count=".len()..];
                    max_count = Some(
                        v.parse::<usize>()
                            .map_err(|_| CliError::usage(format!("invalid --max-count '{}'", v)))?,
                    );
                }
                s if s.starts_with("--filename-max-length=") => {
                    let v = &s["--filename-max-length=".len()..];
                    filename_max_len = v.parse::<usize>().unwrap_or(64);
                }
                s if s.starts_with("--thread=")
                    || s.starts_with("--attach=")
                    || s.starts_with("--inline=") => {}
                _ => {
                    if parse_diff_opt(args, &mut i, &mut diff_opts)? {
                        continue;
                    }
                    return Err(CliError::usage(format!(
                        "error: unknown option `{}`",
                        a
                    )));
                }
            }
            i += 1;
            continue;
        }
        rev_args.push(a.clone());
        i += 1;
    }

    if to_stdout && out_dir.is_some() {
        return Err(CliError::fatal(
            "options '--stdout' and '--output-directory' cannot be used together",
        ));
    }

    // Build revision walk according to format-patch semantics:
    // - No rev args + max_count -> walk from HEAD with max_count
    // - Single rev arg without range/negation, no max_count, no --root -> `<rev>..HEAD`
    // - Single rev arg with max_count or --root -> walk from `<rev>`
    // - Range or multiple revs -> standard RevSpec parsing
    let mut walk = RevWalk::new(odb);
    walk.set_order(Order::Topo);

    if rev_args.is_empty() {
        let head = peel_to_commit(odb, &resolve_rev_extended(&repo, None, "HEAD")?)?;
        walk.push(head);
    } else if rev_args.len() == 1
        && !rev_args[0].starts_with('^')
        && split_range_expr(&rev_args[0]).is_none()
        && max_count.is_none()
        && !root_mode
    {
        let base = peel_to_commit(odb, &resolve_rev_extended(&repo, None, &rev_args[0])?)?;
        let head = peel_to_commit(odb, &resolve_rev_extended(&repo, None, "HEAD")?)?;
        walk.push(head);
        walk.hide(base);
    } else {
        for r in &rev_args {
            if let Some(neg) = r.strip_prefix('^') {
                let cid = peel_to_commit(odb, &resolve_rev_extended(&repo, None, neg)?)?;
                walk.hide(cid);
            } else if let Some((a, b, sym)) = split_range_expr(r) {
                let a_spec = if a.is_empty() { "HEAD" } else { a };
                let b_spec = if b.is_empty() { "HEAD" } else { b };
                let a_oid = peel_to_commit(odb, &resolve_rev_extended(&repo, None, a_spec)?)?;
                let b_oid = peel_to_commit(odb, &resolve_rev_extended(&repo, None, b_spec)?)?;
                if sym {
                    walk.push(a_oid);
                    walk.push(b_oid);
                    for mb in merge_base_all(odb, &a_oid, &b_oid)? {
                        walk.hide(mb);
                    }
                } else {
                    walk.push(b_oid);
                    walk.hide(a_oid);
                }
            } else {
                let cid = peel_to_commit(odb, &resolve_rev_extended(&repo, None, r)?)?;
                walk.push(cid);
            }
        }
    }

    let pathspec = if !path_args.is_empty() {
        Some(build_pathspec(opts, repo.prefix(), &path_args, None, false)?)
    } else {
        None
    };

    let mut commits: Vec<ObjectId> = Vec::new();
    for cid in walk.collect_all()? {
        let Some(obj) = odb.read(&cid)? else {
            continue;
        };
        let Ok(c) = Commit::parse(obj.data()) else {
            continue;
        };
        // Skip merge commits (upstream format-patch skips merges)
        if c.parents().len() > 1 {
            continue;
        }
        commits.push(cid);
        if let Some(limit) = max_count {
            if commits.len() >= limit {
                break;
            }
        }
    }

    if commits.is_empty() {
        return Ok(0);
    }

    // Oldest commit first
    commits.reverse();
    let total = commits.len();
    let use_numbers = numbered.unwrap_or(total > 1 || cover_letter);

    let signoff_line = if signoff {
        let ident = IdentResolver::new(config).resolve_committer(None)?;
        Some(format!(
            "Signed-off-by: {} <{}>",
            ident.name(),
            ident.email()
        ))
    } else {
        None
    };

    let resolved_base: Option<ObjectId> = match base_commit_opt.as_deref() {
        None => None,
        Some("auto") => {
            // Base is first parent of the oldest commit
            odb.read(&commits[0])?
                .and_then(|o| Commit::parse(o.data()).ok())
                .and_then(|c| c.parents().first().copied())
        }
        Some(spec) => Some(peel_to_commit(
            odb,
            &resolve_rev_extended(&repo, None, spec)?,
        )?),
    };

    if let Some(ref dir) = out_dir {
        fs::create_dir_all(dir)?;
    }

    let format_subject_prefix = |nr: usize| -> String {
        if keep_subject {
            return String::new();
        }
        let mut pfx = subject_prefix.clone();
        if let Some(ref v) = reroll_count {
            if !pfx.is_empty() {
                pfx.push(' ');
            }
            pfx.push('v');
            pfx.push_str(v);
        }
        if use_numbers {
            let width = total.to_string().len().max(1);
            if !pfx.is_empty() {
                pfx.push(' ');
            }
            pfx.push_str(&format!("{:0width$}/{}", nr, total, width = width));
        }
        if pfx.is_empty() {
            String::new()
        } else {
            format!("[{}] ", pfx)
        }
    };

    let stdout = io::stdout();
    let mut stdout_w = BufWriter::new(stdout.lock());

    // Optional cover letter
    if cover_letter {
        let mut buf = Vec::new();
        let ident = IdentResolver::new(config).resolve_committer(None)?;
        let date_str = format_timestamp(ident.when(), "rfc2822", None)?;
        let zero = "0000000000000000000000000000000000000000";
        writeln!(buf, "From {} Mon Sep 17 00:00:00 2001", zero)?;
        writeln!(buf, "From: {} <{}>", ident.name(), ident.email())?;
        writeln!(buf, "Date: {}", date_str)?;
        let pfx = format_subject_prefix(0);
        writeln!(buf, "Subject: {}*** SUBJECT HERE ***", pfx)?;
        for h in &extra_headers {
            writeln!(buf, "{}", h)?;
        }
        if let Some(ref irt) = in_reply_to {
            writeln!(buf, "In-Reply-To: {}", irt)?;
            writeln!(buf, "References: {}", irt)?;
        }
        writeln!(buf)?;
        writeln!(buf, "*** BLURB HERE ***")?;
        writeln!(buf)?;
        // Shortlog summary
        let mut by_author: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for cid in &commits {
            if let Some(obj) = odb.read(cid)? {
                if let Ok(c) = Commit::parse(obj.data()) {
                    let aname = c.author().name().to_string();
                    let subj = commit_subject(&c);
                    by_author.entry(aname).or_default().push(subj);
                }
            }
        }
        for (author, subjects) in &by_author {
            writeln!(buf, "{} ({}):", author, subjects.len())?;
            for s in subjects {
                writeln!(buf, "  {}", s)?;
            }
            writeln!(buf)?;
        }
        // Overall diffstat from first commit's parent to last commit
        let base_tree = odb
            .read(&commits[0])?
            .and_then(|o| Commit::parse(o.data()).ok())
            .and_then(|c| c.parents().first().copied())
            .and_then(|p| peel_to_tree(odb, &p).ok());
        let tip_tree = peel_to_tree(odb, commits.last().expect("non-empty")).ok();
        if let Some(tt) = tip_tree {
            let mut stat_opts = diff_opts.clone();
            stat_opts.patch = false;
            stat_opts.stat = true;
            let _ = render_tree_diff(
                &repo,
                base_tree.as_ref(),
                Some(&tt),
                pathspec.as_ref(),
                &stat_opts,
                &mut buf,
            )?;
        }
        if let Some(ref base_id) = resolved_base {
            writeln!(buf, "\nbase-commit: {}", base_id)?;
        }
        if let Some(ref sig) = signature {
            writeln!(buf, "-- ")?;
            writeln!(buf, "{}", sig)?;
            writeln!(buf)?;
        }
        if to_stdout {
            stdout_w.write_all(&buf)?;
        } else {
            let fname = if numbered_files {
                "0".to_string()
            } else {
                format!("0000-cover-letter{}", suffix)
            };
            let full_path = match out_dir {
                Some(ref d) => d.join(&fname),
                None => PathBuf::from(&fname),
            };
            fs::write(&full_path, &buf)?;
            if !quiet {
                writeln!(stdout_w, "{}", full_path.display())?;
            }
        }
    }

    for (idx, cid) in commits.iter().enumerate() {
        let nr = start_number + idx;
        let obj = odb
            .read(cid)?
            .ok_or_else(|| CliError::fatal(format!("unable to read commit {}", cid)))?;
        let commit = Commit::parse(obj.data())?;

        let raw_msg = commit.message();
        let (subject, rest_body) = match raw_msg.split_once('\n') {
            Some((s, b)) => (s.trim_end_matches('\r'), b.trim_start_matches('\n')),
            None => (raw_msg.trim_end_matches('\r'), ""),
        };

        let mut buf = Vec::new();
        let from_oid = if zero_commit {
            "0000000000000000000000000000000000000000".to_string()
        } else {
            cid.to_string()
        };
        writeln!(buf, "From {} Mon Sep 17 00:00:00 2001", from_oid)?;
        writeln!(
            buf,
            "From: {} <{}>",
            commit.author().name(),
            commit.author().email()
        )?;
        let date_str = format_timestamp(commit.author().when(), "rfc2822", None)?;
        writeln!(buf, "Date: {}", date_str)?;
        let pfx = format_subject_prefix(nr);
        writeln!(buf, "Subject: {}{}", pfx, subject)?;
        for h in &extra_headers {
            writeln!(buf, "{}", h)?;
        }
        if let Some(ref irt) = in_reply_to {
            writeln!(buf, "In-Reply-To: {}", irt)?;
            writeln!(buf, "References: {}", irt)?;
        }
        writeln!(buf)?;

        let mut body = rest_body.trim_end_matches('\n').to_string();
        if let Some(ref sob) = signoff_line {
            if !body.lines().any(|l| l == sob) {
                if !body.is_empty() {
                    body.push('\n');
                    // Add blank line unless last line already looks like a trailer
                    let last_line = body.trim_end().lines().last().unwrap_or("");
                    let looks_trailer = last_line.contains(": ")
                        && last_line
                            .split(':')
                            .next()
                            .map(|k| {
                                !k.is_empty()
                                    && k.chars()
                                        .all(|c| c.is_ascii_alphanumeric() || c == '-')
                            })
                            .unwrap_or(false);
                    if !looks_trailer {
                        body.push('\n');
                    }
                }
                body.push_str(sob);
            }
        }
        if !body.is_empty() {
            writeln!(buf, "{}", body)?;
        }

        writeln!(buf, "---")?;

        let mut patch_opts = diff_opts.clone();
        patch_opts.patch = true;
        patch_opts.stat = show_stat;
        let _ = render_commit_diff(&repo, cid, pathspec.as_ref(), &patch_opts, &mut buf)?;

        if idx == 0 && !cover_letter {
            if let Some(ref base_id) = resolved_base {
                writeln!(buf, "\nbase-commit: {}", base_id)?;
            }
        }

        if let Some(ref sig) = signature {
            writeln!(buf, "-- ")?;
            writeln!(buf, "{}", sig)?;
            writeln!(buf)?;
        }

        if to_stdout {
            stdout_w.write_all(&buf)?;
        } else {
            let fname = if numbered_files {
                format!("{}", nr)
            } else {
                let slug = sanitize_patch_subject(subject, filename_max_len.saturating_sub(12));
                format!("{:04}-{}{}", nr, slug, suffix)
            };
            let full_path = match out_dir {
                Some(ref d) => d.join(&fname),
                None => PathBuf::from(&fname),
            };
            fs::write(&full_path, &buf)?;
            if !quiet {
                writeln!(stdout_w, "{}", full_path.display())?;
            }
        }
    }

    stdout_w.flush()?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Signature, Tag, Timestamp, TreeEntry};
    use rgit_refs_config::RefName;
    use std::sync::atomic::{AtomicU64, Ordering};

    static REV_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestFixture {
        root: PathBuf,
        opts: GlobalOpts,
        c1: ObjectId,
        c2: ObjectId,
        c3: ObjectId,
        side1: ObjectId,
        tag_oid: ObjectId,
    }

    impl Drop for TestFixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn make_sig(ts: i64) -> Signature {
        Signature::new("Test Author", "test@example.com", Timestamp::new(ts, 0))
    }

    fn write_tree(odb: &Odb, files: &[(&str, &[u8])]) -> ObjectId {
        let mut tree = Tree::new();
        for &(name, data) in files {
            let blob = odb.write(ObjectKind::Blob, data).unwrap();
            tree.insert(TreeEntry::new(FileMode::Regular, name.as_bytes().to_vec(), blob));
        }
        odb.write(ObjectKind::Tree, &tree.serialize()).unwrap()
    }

    fn write_commit(
        odb: &Odb,
        tree: ObjectId,
        parents: Vec<ObjectId>,
        msg: &str,
        ts: i64,
    ) -> ObjectId {
        let sig = make_sig(ts);
        let commit = Commit::new(tree, parents, sig.clone(), sig, Vec::new(), msg.to_string());
        odb.write(ObjectKind::Commit, &commit.serialize()).unwrap()
    }

    fn make_fixture(tag_name: &str) -> TestFixture {
        let n = REV_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-rev-test-{}-{}-{}",
            std::process::id(),
            tag_name,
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
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Test Author\n\temail = test@example.com\n",
        )
        .unwrap();

        let opts = GlobalOpts {
            git_dir: Some(gd.clone()),
            work_tree: Some(root.clone()),
            ..GlobalOpts::default()
        };
        let repo = Repo::open(&opts).unwrap();
        let odb = repo.odb();
        let refs = repo.refs();

        let t1 = write_tree(odb, &[("a.txt", b"line1\nline2\n")]);
        let c1 = write_commit(odb, t1, vec![], "initial commit\n", 1700000100);

        let t2 = write_tree(odb, &[("a.txt", b"line1\nline2\nline3\n"), ("b.txt", b"beta\n")]);
        let c2 = write_commit(odb, t2, vec![c1], "second commit\n\nBody line\n", 1700000200);

        let t3 = write_tree(odb, &[("a.txt", b"line1\nline2\nline3\n"), ("b.txt", b"beta2\n")]);
        let c3 = write_commit(odb, t3, vec![c2], "third commit\n", 1700000300);

        let ts1 = write_tree(odb, &[("a.txt", b"line1\nline2\n"), ("s.txt", b"side\n")]);
        let side1 = write_commit(odb, ts1, vec![c1], "side commit\n", 1700000250);

        let tm = write_tree(
            odb,
            &[
                ("a.txt", b"line1\nline2\nline3\n"),
                ("b.txt", b"beta2\n"),
                ("s.txt", b"side\n"),
            ],
        );
        let merge_c = write_commit(odb, tm, vec![c3, side1], "merge side into main\n", 1700000400);

        refs.update(&RefName::new("refs/heads/main").unwrap(), &merge_c, None, None)
            .unwrap();
        refs.update(&RefName::new("refs/heads/side").unwrap(), &side1, None, None)
            .unwrap();
        refs.update(&RefName::new("refs/heads/base").unwrap(), &c3, None, None)
            .unwrap();

        let tag_obj = Tag::new(
            c2,
            ObjectKind::Commit,
            "v1.0".to_string(),
            Some(make_sig(1700000210)),
            "release v1.0\n".to_string(),
        );
        let tag_oid = odb.write(ObjectKind::Tag, &tag_obj.serialize()).unwrap();
        refs.update(&RefName::new("refs/tags/v1.0").unwrap(), &tag_oid, None, None)
            .unwrap();
        refs.update(&RefName::new("refs/tags/light").unwrap(), &c1, None, None)
            .unwrap();

        TestFixture {
            root,
            opts,
            c1,
            c2,
            c3,
            side1,
            tag_oid,
        }
    }

    #[test]
    fn test_rev_parse_queries_and_verify() {
        let fx = make_fixture("rev_parse");
        let repo = Repo::open(&fx.opts).unwrap();

        assert_eq!(run(&fx.opts, "rev-parse", &v(&["HEAD"])).unwrap(), 0);
        assert_eq!(
            run(&fx.opts, "rev-parse", &v(&["--verify", "v1.0^{commit}"])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "rev-parse", &v(&["--short", "--abbrev-ref", "HEAD"])).unwrap(),
            0
        );
        assert_eq!(
            run(
                &fx.opts,
                "rev-parse",
                &v(&[
                    "--git-dir",
                    "--absolute-git-dir",
                    "--git-common-dir",
                    "--is-inside-work-tree",
                    "--is-bare-repository",
                    "--is-shallow-repository",
                    "--show-toplevel",
                    "--show-object-format",
                    "--local-env-vars",
                ]),
            )
            .unwrap(),
            0
        );
        // Invalid revision fails with --verify and silently returns exit 1 with -q --verify
        assert!(run(&fx.opts, "rev-parse", &v(&["--verify", "no-such-ref"])).is_err());
        assert_eq!(
            run(&fx.opts, "rev-parse", &v(&["-q", "--verify", "no-such-ref"])).unwrap(),
            1
        );

        // Extended revision resolution checks
        assert_eq!(
            resolve_rev_extended(&repo, None, "v1.0^{commit}").unwrap(),
            fx.c2
        );
        assert_eq!(resolve_rev_extended(&repo, None, "v1.0").unwrap(), fx.tag_oid);
        assert_eq!(resolve_rev_extended(&repo, None, "HEAD^2").unwrap(), fx.side1);
    }

    #[test]
    fn test_rev_list_walk_objects_bisect_and_hidden() {
        let fx = make_fixture("rev_list");
        let repo = Repo::open(&fx.opts).unwrap();

        assert_eq!(run(&fx.opts, "rev-list", &v(&["--count", "HEAD"])).unwrap(), 0);
        assert_eq!(
            run(
                &fx.opts,
                "rev-list",
                &v(&["--topo-order", "--parents", "--children", "--reverse", "HEAD"]),
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(
                &fx.opts,
                "rev-list",
                &v(&["--left-right", "--cherry-mark", "base...side"]),
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "rev-list", &v(&["--objects", "--in-commit-order", "HEAD"])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "rev-list", &v(&["--objects", "--no-object-names", "HEAD"])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "rev-list", &v(&["--disk-usage", "HEAD"])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "rev-list", &v(&["--bisect", "base", &format!("^{}", fx.c1)])).unwrap(),
            0
        );
        assert_eq!(
            run(
                &fx.opts,
                "rev-list",
                &v(&["--bisect-vars", "--first-parent", "base", &format!("^{}", fx.c1)]),
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(
                &fx.opts,
                "rev-list",
                &v(&["--bisect-all", "--first-parent", "base", &format!("^{}", fx.c1)]),
            )
            .unwrap(),
            0
        );
        // --graph + --no-walk must be rejected
        assert!(run(&fx.opts, "rev-list", &v(&["--graph", "--no-walk", "HEAD"])).is_err());

        // HiddenRefFilter & --exclude-hidden error checks
        assert!(run(
            &fx.opts,
            "rev-list",
            &v(&["--exclude-hidden=receive", "--exclude-hidden=receive", "--all"]),
        )
        .is_err());
        assert!(run(
            &fx.opts,
            "rev-list",
            &v(&["--exclude-hidden=receive", "--branches"]),
        )
        .is_err());
        assert!(parse_walk_args(&repo, &fx.opts, &v(&["--end-of-options", "HEAD"]), false).is_ok());
        assert_eq!(estimate_bisect_steps(1), 0);
        assert_eq!(estimate_bisect_steps(2), 0);
        assert_eq!(estimate_bisect_steps(5), 1);
        assert_eq!(estimate_bisect_steps(6), 2);
        assert_eq!(estimate_bisect_steps(9), 2);
        assert_eq!(estimate_bisect_steps(11), 3);
    }

    #[test]
    fn test_merge_base_modes() {
        let fx = make_fixture("merge_base");

        assert_eq!(run(&fx.opts, "merge-base", &v(&["base", "side"])).unwrap(), 0);
        assert_eq!(
            run(&fx.opts, "merge-base", &v(&["--all", "base", "side"])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "merge-base", &v(&["--octopus", "base", "side", "HEAD"])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "merge-base", &v(&["--independent", "base", "side", "HEAD"])).unwrap(),
            0
        );
        // c1 is ancestor of base -> exit 0; side is not ancestor of base -> exit 1
        assert_eq!(
            run(
                &fx.opts,
                "merge-base",
                &v(&["--is-ancestor", &fx.c1.to_hex(), "base"]),
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "merge-base", &v(&["--is-ancestor", "side", "base"])).unwrap(),
            1
        );
    }

    #[test]
    fn test_log_whatchanged_and_show() {
        let fx = make_fixture("log_show");
        let repo = Repo::open(&fx.opts).unwrap();

        assert_eq!(
            run(
                &fx.opts,
                "log",
                &v(&["--oneline", "--decorate", "--graph", "-n", "3", "HEAD"]),
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "log", &v(&["--stat", "-p", "-n", "2", "base"])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "log", &v(&["--format=%H %s%d", "--follow", "--", "a.txt"])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "whatchanged", &v(&["-n", "2", "base"])).unwrap(),
            0
        );
        assert_eq!(run(&fx.opts, "show", &v(&["v1.0"])).unwrap(), 0);
        assert_eq!(run(&fx.opts, "show", &v(&["HEAD:a.txt"])).unwrap(), 0);
        assert_eq!(run(&fx.opts, "show", &v(&["HEAD^{tree}"])).unwrap(), 0);
        assert_eq!(
            run(&fx.opts, "show", &v(&["--stat", "--oneline", "base"])).unwrap(),
            0
        );

        // Verify tab expansion helper & format-specific default tabwidth
        assert_eq!(expand_tabs_in_text("a\tb", 8), "a       b");
        assert_eq!(expand_tabs_in_text("ab\tc", 4), "ab  c");
        let popts = PrettyOptions::default();
        let c2_obj = repo.odb().read(&fx.c2).unwrap().unwrap();
        let c2_commit = Commit::parse(c2_obj.data()).unwrap();
        let (med, _) = format_commit_cli(
            &repo,
            &c2_commit,
            &fx.c2,
            "medium",
            &popts,
            false,
            None,
            None,
            DecorateMode::No,
            None,
            None,
            None,
            false,
            None,
            None,
        )
        .unwrap();
        assert!(med.contains("second commit"));
    }

    #[test]
    fn test_name_rev_describe_show_branch_cherry() {
        let fx = make_fixture("misc_history");

        assert_eq!(
            run(&fx.opts, "name-rev", &v(&["--tags", &fx.c2.to_hex()])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "name-rev", &v(&["--name-only", "HEAD"])).unwrap(),
            0
        );
        assert_eq!(run(&fx.opts, "describe", &v(&["base"])).unwrap(), 0);
        assert_eq!(
            run(&fx.opts, "describe", &v(&["--tags", "--long", "--always", "side"])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "describe", &v(&["--contains", &fx.c2.to_hex()])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "show-branch", &v(&["--all"])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "show-branch", &v(&["--merge-base", "base", "side"])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "cherry", &v(&["-v", "side", "base"])).unwrap(),
            0
        );
    }

    #[test]
    fn test_patch_id_and_format_patch() {
        let fx = make_fixture("patch_format");
        let out_dir = fx.root.join("patches");

        // format-patch writing to output directory and to stdout
        assert_eq!(
            run(
                &fx.opts,
                "format-patch",
                &v(&[
                    "-o",
                    out_dir.to_str().unwrap(),
                    "--cover-letter",
                    "-s",
                    &format!("{}..base", fx.c1),
                ]),
            )
            .unwrap(),
            0
        );
        let patch_files: Vec<PathBuf> = fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(patch_files.len(), 3); // cover letter + c2 + c3
        let p1 = fs::read_to_string(out_dir.join("0001-second-commit.patch")).unwrap();
        assert!(p1.contains("Subject: [PATCH 1/2] second commit"));
        assert!(p1.contains("Signed-off-by: Test Author <test@example.com>"));
        assert!(p1.contains("diff --git a/a.txt b/a.txt"));
        assert_eq!(
            p1.matches("diff --git a/a.txt b/a.txt").count(),
            1,
            "format-patch must not emit duplicate diffs"
        );

        // patch-id stream: stable file-order invariance, verbatim whitespace sensitivity,
        // binary diff index OID hashing, and footer termination.
        let diff_ab = concat!(
            "commit 1111111111111111111111111111111111111111\n",
            "diff --git a/a b/a\n",
            "--- a/a\n",
            "+++ b/a\n",
            "@@ -1 +1 @@\n",
            "-old\n",
            "+new line\n",
            "diff --git a/b b/b\n",
            "--- a/b\n",
            "+++ b/b\n",
            "@@ -1 +1 @@\n",
            "-x\n",
            "+y\n",
            "-- \n",
            "2.39.5\n",
        );
        let diff_ba = concat!(
            "commit 1111111111111111111111111111111111111111\n",
            "diff --git a/b b/b\n",
            "--- a/b\n",
            "+++ b/b\n",
            "@@ -1 +1 @@\n",
            "-x\n",
            "+y\n",
            "diff --git a/a b/a\n",
            "--- a/a\n",
            "+++ b/a\n",
            "@@ -1 +1 @@\n",
            "-old\n",
            "+new  line\n",
            "--\n",
            "2.39.5\n",
        );

        let calc = |src: &str, stable: bool, verbatim: bool| -> String {
            let mut r = io::Cursor::new(src.as_bytes());
            let mut out = Vec::new();
            run_patch_id_stream(&mut r, &mut out, stable, verbatim).unwrap();
            String::from_utf8(out).unwrap()
        };

        // Stable ignores both file order and whitespace
        assert_eq!(calc(diff_ab, true, false), calc(diff_ba, true, false));
        // Unstable is sensitive to file order
        assert_ne!(calc(diff_ab, false, false), calc(diff_ba, false, false));
        // Verbatim is sensitive to whitespace
        assert_ne!(calc(diff_ab, true, true), calc(diff_ba, true, true));

        // Binary diff patch-id matches index OIDs
        let bin_diff = concat!(
            "diff --git a/foo b/foo\n",
            "index 78981922613b2afb6025042ff6bd878ac1994e85..422c2b7ab3b3c668038da977e4e93a5fc623169c 100644\n",
            "Binary files a/foo and b/foo differ\n",
        );
        let bin_out = calc(bin_diff, false, false);
        assert!(bin_out.starts_with("4334a104d1f60f9d4c2b042e891f1e9ace57d4ba "));

        assert_eq!(sanitize_patch_subject("Fix bug #42: foo/bar!", 64), "Fix-bug-42-foo-bar");
    }

    #[test]
    fn test_fetch_head_rev_spec_and_zero_arg_rev_parse_discovery() {
        let fx = make_fixture("fetch_head_rev");
        let repo = Repo::open(&fx.opts).unwrap();

        fs::write(
            repo.paths().git_dir().join("FETCH_HEAD"),
            format!("{}\t\tbranch 'side' of /tmp/origin\n", fx.side1.to_hex()),
        )
        .unwrap();

        let single = parse_rev_spec_extended(&repo, None, "FETCH_HEAD").unwrap();
        assert_eq!(single.include, vec![fx.side1]);
        assert!(single.exclude.is_empty());

        let negated = parse_rev_spec_extended(&repo, None, "^FETCH_HEAD").unwrap();
        assert_eq!(negated.exclude, vec![fx.side1]);

        let range = parse_rev_spec_extended(&repo, None, "base..FETCH_HEAD").unwrap();
        assert_eq!(range.include, vec![fx.side1]);
        assert_eq!(range.exclude, vec![fx.c3]);

        // Zero-arg `rev-parse` must still run repo discovery and reject invalid work-tree (exit 128).
        let mut bad_opts = fx.opts.clone();
        bad_opts.chdirs.clear();
        bad_opts.git_dir = Some(repo.paths().git_dir().to_path_buf());
        bad_opts.work_tree = Some(PathBuf::from("/.invalid/work/tree"));
        let err = run(&bad_opts, "rev-parse", &[]).expect_err("invalid work tree must fail");
        assert_eq!(err.code, 128);
    }

    #[test]
    fn test_rev_list_objects_handles_virtual_empty_tree() {
        let fx = make_fixture("virtual_empty_tree");
        let repo = Repo::open(&fx.opts).unwrap();
        let empty_tree = empty_tree_oid();
        assert_eq!(
            empty_tree.to_hex(),
            "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
        );
        // Ensure the empty tree is NOT physically present in `.git/objects`.
        assert!(!repo.odb().exists(&empty_tree).unwrap());

        // `resolve_rev_with_index` and `peel_to_tree` must recognize the virtual empty tree.
        assert_eq!(
            resolve_rev_with_index(&repo, None, &empty_tree.to_hex()).unwrap(),
            empty_tree
        );
        assert_eq!(peel_to_tree(repo.odb(), &empty_tree).unwrap(), empty_tree);

        // Write a commit referencing the missing virtual empty tree and walk with `--objects`.
        let sig = rgit_object::Signature::new(
            "Tester",
            "t@example.com",
            rgit_object::Timestamp::new(1_700_000_000, 0),
        );
        let commit = Commit::new(empty_tree, vec![], sig.clone(), sig, vec![], "empty\n");
        let cid = repo
            .odb()
            .write(ObjectKind::Commit, &commit.serialize())
            .unwrap();

        assert_eq!(
            run(&fx.opts, "rev-list", &v(&["--objects", &cid.to_hex()])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "rev-list", &v(&["--objects", &empty_tree.to_hex()])).unwrap(),
            0
        );
    }

    #[test]
    fn test_rev_parse_bare_40_hex_not_in_odb() {
        let fx = make_fixture("bare_40_hex_rev_parse");
        let repo = Repo::open(&fx.opts).unwrap();
        let missing_hex = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";
        let missing_oid = ObjectId::from_hex(missing_hex).unwrap();
        assert!(!repo.odb().exists(&missing_oid).unwrap());

        let lines = emit_rev_parse_arg(
            &repo,
            None,
            missing_hex,
            false,
            Some(None),
            false,
            false,
            None,
        )
        .unwrap();
        assert_eq!(lines, vec!["a1b2c3d".to_string()]);

        let neg_lines = emit_rev_parse_arg(
            &repo,
            None,
            &format!("^{}", missing_hex),
            false,
            Some(Some(8)),
            false,
            false,
            None,
        )
        .unwrap();
        assert_eq!(neg_lines, vec!["^a1b2c3d4".to_string()]);

        // Non-40-hex unknown revision still fails.
        assert!(emit_rev_parse_arg(
            &repo,
            None,
            "deadbeef",
            false,
            Some(None),
            false,
            false,
            None,
        )
        .is_err());
    }

    #[test]
    fn test_numeric_reflog_ranges_paths_and_missing_reflog() {
        let fx = make_fixture("numeric_reflog_check");
        let repo = Repo::open(&fx.opts).unwrap();

        // Add a commit with a file literally named `file@{0}` and message containing `@{0}`.
        let tree_at = write_tree(repo.odb(), &[("file@{0}", b"literal at-brace\n")]);
        let expected_blob = repo.odb().write(ObjectKind::Blob, b"literal at-brace\n").unwrap();
        let c4 = write_commit(repo.odb(), tree_at, vec![fx.c3], "msg @{0} literal\n", 1_700_000_500);
        repo.refs()
            .update(&RefName::new("refs/heads/main").unwrap(), &c4, None, None)
            .unwrap();

        // Give `refs/heads/main` a valid reflog entry, while `refs/heads/noreflog` has no reflog.
        let sig = make_sig(1_700_000_500);
        repo.refs()
            .append_reflog(
                "refs/heads/main",
                &fx.c3,
                &c4,
                &sig,
                "commit: msg @{0} literal",
            )
            .unwrap();
        repo.refs()
            .update(&RefName::new("refs/heads/noreflog").unwrap(), &c4, None, None)
            .unwrap();
        assert!(repo.refs().reflog_exists("refs/heads/main"));
        assert!(!repo.refs().reflog_exists("refs/heads/noreflog"));

        // 1. Valid range with reflog selector on RHS succeeds.
        let spec = parse_rev_spec_extended(&repo, None, "HEAD~1..main@{0}").unwrap();
        assert_eq!(spec.include, vec![c4]);
        assert_eq!(spec.exclude, vec![fx.c3]);

        // 2. Range with missing reflog on either endpoint fails.
        assert!(parse_rev_spec_extended(&repo, None, "main@{0}..noreflog@{0}").is_err());
        assert!(parse_rev_spec_extended(&repo, None, "noreflog@{0}..main@{0}").is_err());
        assert!(parse_rev_spec_extended(&repo, None, "..noreflog@{0}").is_err());

        // 3. `<rev>:<path>` containing `@{0}` succeeds via both rev-spec and single-rev resolution.
        let path_oid = resolve_rev_with_index(&repo, None, "HEAD:file@{0}").unwrap();
        assert_eq!(path_oid, expected_blob);
        let path_spec = parse_rev_spec_extended(&repo, None, "HEAD:file@{0}").unwrap();
        assert_eq!(path_spec.include, vec![expected_blob]);

        // 4. `<branch>@{0}:file@{0}` succeeds when branch has reflog, fails when branch lacks reflog.
        assert_eq!(
            resolve_rev_with_index(&repo, None, "main@{0}:file@{0}").unwrap(),
            expected_blob
        );
        assert!(resolve_rev_with_index(&repo, None, "noreflog@{0}:file@{0}").is_err());

        // 5. Commit-message search containing `@{0}` is not rejected by reflog prefix guard.
        assert!(crate::cli_util::check_missing_numeric_reflog(&repo, "HEAD^{/msg @{0}}").is_ok());
        assert!(crate::cli_util::check_missing_numeric_reflog(&repo, ":/msg @{0}").is_ok());

        // 6. Direct and negated `<noreflog>@{0}` fail, while `main@{0}` succeeds.
        assert!(resolve_rev_with_index(&repo, None, "noreflog@{0}").is_err());
        assert!(parse_rev_spec_extended(&repo, None, "noreflog@{0}").is_err());
        assert!(parse_rev_spec_extended(&repo, None, "^noreflog@{0}").is_err());
        assert_eq!(resolve_rev_with_index(&repo, None, "main@{0}").unwrap(), c4);
    }

    #[test]
    fn test_corrupt_commit_walk_format_and_fsck() {
        let fx = make_fixture("corrupt_commit_tolerance");
        let repo = Repo::open(&fx.opts).unwrap();
        let tree = peel_to_tree(repo.odb(), &fx.c1).unwrap();

        // 1. Broken email `>-<>`
        let broken_email_raw = format!(
            "tree {}\nparent {}\nauthor A U Thor <author@example.com>-<> 1112911993 -0700\ncommitter C O Mitter <committer@example.com> 1112911993 -0700\n\nfoo\n",
            tree, fx.c1
        );
        let broken_email_oid = repo
            .odb()
            .write(ObjectKind::Commit, broken_email_raw.as_bytes())
            .unwrap();
        let fsck_errs = crate::cmd::pretty::validate_commit_ident_headers_fsck(
            &broken_email_oid,
            broken_email_raw.as_bytes(),
        );
        assert!(
            fsck_errs.iter().any(|e| e.contains("invalid author")),
            "expected invalid author error, got {:?}",
            fsck_errs
        );

        // 2. Unparsable date `totally_bogus` and 64-bit / time_t overflow dates
        let bogus_raw = format!(
            "tree {}\nparent {}\nauthor A U Thor <author@example.com> totally_bogus -0700\ncommitter C O Mitter <committer@example.com> 1112911993 -0700\n\nbogus\n",
            tree, fx.c1
        );
        let bogus_oid = repo
            .odb()
            .write(ObjectKind::Commit, bogus_raw.as_bytes())
            .unwrap();

        let overflow_raw = format!(
            "tree {}\nparent {}\nauthor A U Thor <author@example.com> 18446744073709551617 -0700\ncommitter C O Mitter <committer@example.com> 1112911993 -0700\n\noverflow\n",
            tree, bogus_oid
        );
        let overflow_oid = repo
            .odb()
            .write(ObjectKind::Commit, overflow_raw.as_bytes())
            .unwrap();

        // Lenient walker traverses corrupt commits & honors exclusions and max_count.
        let walked = lenient_walk_commits(
            repo.odb(),
            &[overflow_oid],
            &[fx.c1],
            false,
            false,
            false,
            None,
        )
        .unwrap();
        assert_eq!(walked, vec![overflow_oid, bogus_oid]);
        let limited = lenient_walk_commits(
            repo.odb(),
            &[overflow_oid],
            &[],
            false,
            false,
            false,
            Some(1),
        )
        .unwrap();
        assert_eq!(limited, vec![overflow_oid]);

        // Formatting checks matching t4212 expectations.
        let popts = PrettyOptions {
            abbrev: 7,
            date_format: "default".to_string(),
            use_commit_tz: false,
            mailmap: false,
        };
        let fctx = CliFormatContext {
            pretty_opts: &popts,
            abbrev_commit: false,
            abbrev_req: None,
            decorations: None,
            decorate_mode: DecorateMode::No,
            source_name: None,
            show_source_in_header: false,
            mark: None,
            expand_tabs: None,
            show_parents: false,
            rewritten_parents: None,
            children_map: None,
            notes_opt: None,
            color_enabled: false,
            explicit_cli_date: false,
            graph_prefix_width: 0,
        };
        let (broken_fmt, _) = format_raw_commit_cli_bytes(
            &repo,
            broken_email_raw.as_bytes(),
            &broken_email_oid,
            "%an+%ae+%ad",
            &fctx,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(broken_fmt).unwrap(),
            "A U Thor+author@example.com+Thu Apr 7 15:13:13 2005 -0700"
        );

        let (bogus_ad, _) = format_raw_commit_cli_bytes(
            &repo,
            bogus_raw.as_bytes(),
            &bogus_oid,
            "%ad",
            &fctx,
        )
        .unwrap();
        assert!(bogus_ad.is_empty());

        let (overflow_ad, _) = format_raw_commit_cli_bytes(
            &repo,
            overflow_raw.as_bytes(),
            &overflow_oid,
            "%ad",
            &fctx,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(overflow_ad).unwrap(),
            "Thu Jan 1 00:00:00 1970 +0000"
        );

        // `cmd_log` succeeds on corrupt commits via lenient fallback.
        assert_eq!(
            run(&fx.opts, "log", &v(&["-1", "--format=%ad", &bogus_oid.to_hex()])).unwrap(),
            0
        );
        assert_eq!(
            run(&fx.opts, "log", &v(&["-1", "--format=%ad", &overflow_oid.to_hex()])).unwrap(),
            0
        );
    }

    #[test]
    fn test_show_range_negative_count_and_graph_rejection() {
        let fx = make_fixture("show_range_walk");
        let repo = Repo::open(&fx.opts).unwrap();

        // Create annotated tag pointing to `fx.c3` (tip of `base`).
        let tag_obj = Tag::new(
            fx.c3,
            ObjectKind::Commit,
            "annotated_base".to_string(),
            Some(make_sig(1_700_000_400)),
            "annotated tag\n".to_string(),
        );
        let tag_oid = repo
            .odb()
            .write(ObjectKind::Tag, &tag_obj.serialize())
            .unwrap();
        repo.refs()
            .update(
                &RefName::new("refs/tags/annotated_base").unwrap(),
                &tag_oid,
                None,
                None,
            )
            .unwrap();

        assert_eq!(run(&fx.opts, "show", &v(&["^side", "base"])).unwrap(), 0);
        assert_eq!(run(&fx.opts, "show", &v(&["base", "^side"])).unwrap(), 0);
        assert_eq!(run(&fx.opts, "show", &v(&["-2", "base"])).unwrap(), 0);
        assert_eq!(
            run(&fx.opts, "show", &v(&["^side", "annotated_base"])).unwrap(),
            0
        );
        assert!(run(&fx.opts, "show", &v(&["--graph", "HEAD"])).is_err());
    }

    #[test]
    fn test_diff_merges_config_from_parent_header_and_notes_decoration() {
        // 1. `parse_diff_merges_value` validates CLI and config values (invalid -> exit 128).
        assert_eq!(
            parse_diff_merges_value("first-parent", false).unwrap(),
            DiffMergesMode::FirstParent
        );
        assert_eq!(
            parse_diff_merges_value("1", true).unwrap(),
            DiffMergesMode::FirstParent
        );
        assert_eq!(
            parse_diff_merges_value("on", false).unwrap(),
            DiffMergesMode::Default
        );
        assert_eq!(
            parse_diff_merges_value("off", true).unwrap(),
            DiffMergesMode::Off
        );
        let bad_cfg = parse_diff_merges_value("wrong-value", true).unwrap_err();
        assert_eq!(bad_cfg.code, 128);
        let bad_on_cfg = parse_diff_merges_value("on", true).unwrap_err();
        assert_eq!(bad_on_cfg.code, 128);

        // 2. Last-flag-wins across `-c`, `--cc`, `-m`, `--diff-merges=...`, `--no-diff-merges`.
        let (o1, _) = crate::cmd::diff_opts::parse_diff_cli_opts(&v(&["--cc", "-m"])).unwrap();
        assert_eq!(o1.diff_merges_mode, Some(DiffMergesMode::Default));
        assert_eq!(o1.first_parent_or_combined.as_deref(), Some("m"));
        assert!(!o1.diff_merges_implies_patch);

        let (o2, _) =
            crate::cmd::diff_opts::parse_diff_cli_opts(&v(&["--diff-merges=first-parent"]))
                .unwrap();
        assert_eq!(o2.diff_merges_mode, Some(DiffMergesMode::FirstParent));
        assert!(o2.diff_merges_implies_patch);

        let (o3, _) = crate::cmd::diff_opts::parse_diff_cli_opts(&v(&[
            "--diff-merges=first-parent",
            "--no-diff-merges",
        ]))
        .unwrap();
        assert_eq!(o3.diff_merges_mode, Some(DiffMergesMode::Off));
        assert!(!o3.diff_merges_implies_patch);

        // 3. `inject_from_parent_in_header` injects `(from <parent>)` for standard formats only.
        let fx = make_fixture("diff_merges_and_notes");
        let p_hex = fx.c1.to_hex();
        let std_hdr = format!("commit {}\nAuthor: A\n\n    Msg", fx.c2.to_hex());
        let with_from = inject_from_parent_in_header(std_hdr.as_bytes(), "medium", &fx.c1, false, 7);
        assert!(
            String::from_utf8(with_from)
                .unwrap()
                .starts_with(&format!("commit {} (from {})\n", fx.c2.to_hex(), p_hex))
        );
        let custom_hdr = b"Merge branch 'side'";
        assert_eq!(
            inject_from_parent_in_header(custom_hdr, "%s", &fx.c1, false, 7),
            custom_hdr
        );

        // 4. `DecorationMap` excludes `refs/notes/*` by default and includes with
        // `--clear-decorations` keeping the `refs/notes/...` short name.
        let repo = Repo::open(&fx.opts).unwrap();
        repo.refs()
            .update(
                &RefName::new("refs/notes/commits").unwrap(),
                &fx.c1,
                None,
                None,
            )
            .unwrap();
        let default_map = DecorationMap::build_with_options(&repo, &[], &[], false).unwrap();
        let default_dec = default_map.format_for(
            &fx.c1,
            DecorateMode::Short,
            true,
            " (",
            ")",
            ", ",
            " -> ",
            "tag: ",
        );
        assert!(!default_dec.contains("refs/notes/commits"));

        let cleared_map = DecorationMap::build_with_options(&repo, &[], &[], true).unwrap();
        let cleared_dec = cleared_map.format_for(
            &fx.c1,
            DecorateMode::Short,
            true,
            " (",
            ")",
            ", ",
            " -> ",
            "tag: ",
        );
        assert!(
            cleared_dec.contains("refs/notes/commits"),
            "expected refs/notes/commits in '{}'",
            cleared_dec
        );
    }
}
