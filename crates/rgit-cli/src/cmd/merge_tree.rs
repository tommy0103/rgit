//! `git merge-tree` (`--write-tree` and `--trivial-merge`) and
//! `git merge-recursive` / `merge-recursive-ours` / `merge-recursive-theirs` subcommands.

use crate::cli_util::{peel_to_commit, peel_to_tree, quote_path_for_config, resolve_rev, CliError};
use crate::cmd::merge::{empty_tree_oid, flatten_tree_leaves};
use crate::cmd::merge_ort::{merge_commits_cli, merge_trees_cli, parse_cli_merge_opts};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_merge_rebase::{
    apply_merge_to_worktree, merge_blobs, merge_trees, BlobMergeOptions, MergeFavor, MergeOptions,
    MergeStatus,
};
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_revwalk_diff::{diff_blobs, DiffOptions, LineKind};
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::io::{self, BufRead, Write};

// ===========================================================================
// 1. `git merge-tree` (`--write-tree` and `--trivial-merge`)
// ===========================================================================

pub(crate) fn cmd_merge_tree(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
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
pub(crate) fn run_single_merge_tree_write(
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

    let cli_opts = parse_cli_merge_opts(
        repo.config(),
        "ort",
        &[],
        allow_unrelated,
        b1_spec,
        b2_spec,
    )?;

    let result = if let Some(base_spec) = merge_base_spec {
        let base_oid = resolve_rev(repo, base_spec)?;
        let base_tree = peel_to_tree(repo.odb(), &base_oid)?;
        let t1 = peel_to_tree(repo.odb(), &b1_oid)?;
        let t2 = peel_to_tree(repo.odb(), &b2_oid)?;
        merge_trees_cli(repo, Some(&base_tree), &t1, &t2, &cli_opts)?
    } else {
        let c1 = peel_to_commit(repo.odb(), &b1_oid)?;
        let c2 = peel_to_commit(repo.odb(), &b2_oid)?;
        merge_commits_cli(repo, &c1, &c2, &cli_opts)?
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

pub(crate) fn classify_merge_tree_message(msg: &str) -> (Vec<String>, &'static str) {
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
            return (
                vec![new.to_string(), old.to_string()],
                "CONFLICT (rename/delete)",
            );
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
            return (
                vec![new.to_string(), old.to_string()],
                "CONFLICT (rename involved in collision)",
            );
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

pub(crate) fn cmp_trivial_merge_paths(a: &[u8], b: &[u8]) -> Ordering {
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

pub(crate) fn emit_trivial_diff_bytes(old: &[u8], new: &[u8], out: &mut dyn Write) -> Result<(), CliError> {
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
// 2. `git merge-recursive` / `-ours` / `-theirs`
// ===========================================================================

pub(crate) fn cmd_merge_recursive(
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

    let mut cli_opts = parse_cli_merge_opts(
        repo.config(),
        "recursive",
        &strategy_opts,
        true,
        head_spec,
        remote_spec,
    )?;
    if default_favor != MergeFavor::None && cli_opts.favor == MergeFavor::None {
        cli_opts.favor = default_favor;
    }

    let h_tree = peel_to_tree(repo.odb(), &head_oid)?;
    let r_tree = peel_to_tree(repo.odb(), &remote_oid)?;

    let mut result = if bases.is_empty() {
        merge_trees_cli(&repo, None, &h_tree, &r_tree, &cli_opts)?
    } else if bases.len() == 1 {
        let b_oid = resolve_rev(&repo, &bases[0])?;
        let b_tree = peel_to_tree(repo.odb(), &b_oid)?;
        merge_trees_cli(&repo, Some(&b_tree), &h_tree, &r_tree, &cli_opts)?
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
        cli_opts.base_label_override = Some("merged common ancestors".to_string());
        merge_trees_cli(&repo, Some(&base_tree), &h_tree, &r_tree, &cli_opts)?
    };

    for m in &result.messages {
        println!("{}", m);
    }

    if repo.paths().work_tree().is_some() {
        apply_merge_to_worktree(repo.paths(), repo.odb(), &mut result)?;
    }

    Ok(if result.status == MergeStatus::Conflicts {
        1
    } else {
        0
    })
}
