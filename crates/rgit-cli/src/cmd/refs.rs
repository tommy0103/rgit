//! Reference plumbing subcommands:
//! `check-ref-format`, `symbolic-ref`, `update-ref`, `show-ref`, `for-each-ref`, `pack-refs`,
//! `reflog`.

use crate::cli_util::{
    abbrev_oid, adjust_shared_perm, current_unix_seconds, parse_git_date_now, peel_to_commit,
    read_reflog_for_spec, resolve_rev, resolve_worktree_ref_store, should_log_ref,
    unquote_c_style, CliError, IdentResolver,
};
use crate::cmd::refs_packed;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::{Commit, ObjectId, ObjectKind, Signature, Tag, Timestamp};
use rgit_odb_pack::Odb;
use rgit_refs_config::refname::CheckRefFormatOptions;
use rgit_refs_config::{Head, LockFile, RefName, RefStore, RefValue, ReflogEntry};
use rgit_revwalk_diff::pretty::format_timestamp;
use rgit_revwalk_diff::{is_ancestor, peel_to_non_tag, RevWalk};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;

/// Dispatches reference plumbing subcommands.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "check-ref-format" => cmd_check_ref_format(opts, args),
        "symbolic-ref" => cmd_symbolic_ref(opts, args),
        "update-ref" => cmd_update_ref(opts, args),
        "show-ref" => cmd_show_ref(opts, args),
        "for-each-ref" => cmd_for_each_ref(opts, args),
        "pack-refs" => cmd_pack_refs(opts, args),
        "reflog" => cmd_reflog(opts, args),
        _ => Err(CliError::usage(format!(
            "git: '{}' is not a git command. See 'git --help'.",
            command
        ))),
    }
}

// ============================================================================
// `git check-ref-format`
// ============================================================================

fn cmd_check_ref_format(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut branch_mode = false;
    let mut normalize = false;
    let mut allow_onelevel = false;
    let mut refspec_pattern = false;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--branch" => {
                branch_mode = true;
                i += 1;
            }
            "--normalize" | "--print" => {
                normalize = true;
                i += 1;
            }
            "--allow-onelevel" => {
                allow_onelevel = true;
                i += 1;
            }
            "--no-allow-onelevel" => {
                allow_onelevel = false;
                i += 1;
            }
            "--refspec-pattern" => {
                refspec_pattern = true;
                i += 1;
            }
            "--no-refspec-pattern" => {
                refspec_pattern = false;
                i += 1;
            }
            "-h" | "--help" => {
                println!(
                    "usage: git check-ref-format [--normalize] [--[no-]allow-onelevel]\n\
                     \t\t[--[no-]refspec-pattern] <refname>\n\
                     \t\tor: git check-ref-format --branch <branchname-shorthand>"
                );
                return Ok(0);
            }
            "--" => {
                positional.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                positional.push(args[i].clone());
                i += 1;
            }
        }
    }

    if positional.len() != 1 {
        return Err(CliError::usage(
            "usage: git check-ref-format [--normalize] [--[no-]allow-onelevel] [--[no-]refspec-pattern] <refname>",
        ));
    }

    let raw = &positional[0];

    if branch_mode {
        if normalize || allow_onelevel || refspec_pattern {
            return Err(CliError::usage(
                "--branch cannot be combined with other options",
            ));
        }
        let expanded = expand_branch_shorthand(opts, raw)?;
        let normalized = normalize_branch_name(&expanded).ok_or_else(|| {
            CliError::fatal(format!("'{}' is not a valid branch name", raw))
        })?;
        println!("{}", normalized);
        return Ok(0);
    }

    match check_ref_format_cli(raw, allow_onelevel, refspec_pattern, normalize) {
        Some(norm) => {
            if normalize {
                println!("{}", norm);
            }
            Ok(0)
        }
        None => Ok(1),
    }
}

/// Exact upstream Git `check_refname_format` semantics (allowing intermediate components ending in
/// `.` such as `foo./bar`, while forbidding the full refname ending in `.`).
fn check_ref_format_cli(
    name: &str,
    allow_onelevel: bool,
    refspec_pattern: bool,
    normalize: bool,
) -> Option<String> {
    let candidate = if normalize {
        let mut out = String::with_capacity(name.len());
        let mut prev_slash = true; // strips leading slashes
        for ch in name.chars() {
            if ch == '/' {
                if !prev_slash {
                    out.push('/');
                    prev_slash = true;
                }
            } else {
                out.push(ch);
                prev_slash = false;
            }
        }
        out
    } else {
        name.to_string()
    };

    if validate_ref_format_cli(&candidate, allow_onelevel, refspec_pattern) {
        Some(candidate)
    } else {
        None
    }
}

fn validate_ref_format_cli(name: &str, allow_onelevel: bool, refspec_pattern: bool) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes == b"@" || bytes.starts_with(b"/") || bytes.ends_with(b"/") || bytes.ends_with(b".") {
        return false;
    }

    let mut star_count = 0usize;
    let mut component_count = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let comp_start = i;
        let mut last = 0u8;
        while i < bytes.len() && bytes[i] != b'/' {
            let ch = bytes[i];
            if ch <= 0x20 || ch == 0x7f {
                return false;
            }
            match ch {
                b'~' | b'^' | b':' | b'?' | b'[' | b'\\' => return false,
                b'*' => {
                    if !refspec_pattern {
                        return false;
                    }
                    star_count += 1;
                    if star_count > 1 {
                        return false;
                    }
                }
                b'.' => {
                    if last == b'.' {
                        return false;
                    }
                }
                b'{' => {
                    if last == b'@' {
                        return false;
                    }
                }
                _ => {}
            }
            last = ch;
            i += 1;
        }

        let comp = &name[comp_start..i];
        if comp.is_empty() || comp.starts_with('.') || comp.ends_with(".lock") {
            return false;
        }
        component_count += 1;

        if i < bytes.len() {
            i += 1;
            if i == bytes.len() {
                return false;
            }
        }
    }

    if component_count < 2 && !allow_onelevel {
        return false;
    }
    true
}

fn expand_branch_shorthand(opts: &GlobalOpts, raw: &str) -> Result<String, CliError> {
    if raw == "-" {
        return resolve_prior_branch_name(opts, 1);
    }
    if let Some(rest) = raw.strip_prefix("@{-") {
        if let Some(num_str) = rest.strip_suffix('}') {
            if let Ok(n) = num_str.parse::<usize>() {
                if n >= 1 {
                    return resolve_prior_branch_name(opts, n);
                }
            }
        }
    }
    Ok(raw.to_string())
}

fn resolve_prior_branch_name(opts: &GlobalOpts, nth: usize) -> Result<String, CliError> {
    let repo = Repo::open(opts)?;
    let entries = repo.refs().reflog("HEAD")?;
    let mut seen = 0usize;
    for entry in entries.iter().rev() {
        if let Some(rest) = entry.message().strip_prefix("checkout: moving from ") {
            if let Some((from, _to)) = rest.split_once(" to ") {
                seen += 1;
                if seen == nth {
                    return Ok(from.to_string());
                }
            }
        }
    }
    Err(CliError::fatal(format!(
        "not a valid branch name: '@{{-{}}}'",
        nth
    )))
}

fn normalize_branch_name(name: &str) -> Option<String> {
    if name.is_empty() || name == "HEAD" || name.starts_with('-') {
        return None;
    }
    let full = format!("refs/heads/{}", name);
    let norm = RefName::check_format(
        &full,
        CheckRefFormatOptions {
            allow_onelevel: false,
            refspec_pattern: false,
            normalize: true,
        },
    )
    .ok()?;
    let short = norm.strip_prefix("refs/heads/")?;
    if short.is_empty() || short == "HEAD" || short.starts_with('-') {
        return None;
    }
    Some(short.to_string())
}

// ============================================================================
// `git symbolic-ref`
// ============================================================================

fn cmd_symbolic_ref(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut quiet = false;
    let mut delete = false;
    let mut short = false;
    let mut recurse = true;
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
            "-q" | "--quiet" => {
                quiet = true;
                i += 1;
            }
            "-d" | "--delete" => {
                delete = true;
                i += 1;
            }
            "--short" => {
                short = true;
                i += 1;
            }
            "--no-short" => {
                short = false;
                i += 1;
            }
            "--recurse" => {
                recurse = true;
                i += 1;
            }
            "--no-recurse" => {
                recurse = false;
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
                println!(
                    "usage: git symbolic-ref [-m <reason>] <name> <ref>\n\
                     \t\tor: git symbolic-ref [-q] [--short] [--no-recurse] <name>\n\
                     \t\tor: git symbolic-ref --delete [-q] <name>"
                );
                return Ok(0);
            }
            other if other.starts_with("-m") && other.len() > 2 => {
                reason = Some(other[2..].to_string());
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                positional.push(args[i].clone());
                i += 1;
            }
        }
    }

    let repo = Repo::open(opts)?;

    if delete {
        if positional.len() != 1 {
            return Err(CliError::usage("usage: git symbolic-ref --delete [-q] <name>"));
        }
        let name = &positional[0];
        if name == "HEAD" {
            return Err(CliError::fatal("deleting 'HEAD' is not allowed"));
        }
        if !matches!(repo.refs().read(name)?, Some(RefValue::Symbolic(_))) {
            if quiet {
                return Ok(1);
            }
            return Err(CliError::fatal(format!(
                "Cannot delete {}, not a symbolic ref",
                name
            )));
        }
        let ref_name = RefName::from_raw(name);
        repo.refs().delete(&ref_name, None)?;
        return Ok(0);
    }

    match positional.len() {
        1 => {
            let name = &positional[0];
            let target = if recurse {
                let mut cur = name.clone();
                let mut found_sym = None;
                for _ in 0..32 {
                    match repo.refs().read(&cur)? {
                        Some(RefValue::Symbolic(next)) => {
                            found_sym = Some(next.clone());
                            cur = next;
                        }
                        _ => break,
                    }
                }
                found_sym
            } else {
                match repo.refs().read(name)? {
                    Some(RefValue::Symbolic(t)) => Some(t),
                    _ => None,
                }
            };

            match target {
                Some(t) => {
                    if short {
                        println!("{}", shorten_refname(&t));
                    } else {
                        println!("{}", t);
                    }
                    Ok(0)
                }
                None => {
                    if quiet {
                        Ok(1)
                    } else {
                        Err(CliError::fatal(format!(
                            "ref {} is not a symbolic ref",
                            name
                        )))
                    }
                }
            }
        }
        2 => {
            let name = &positional[0];
            let target = &positional[1];
            if name == "HEAD" && !target.starts_with("refs/") {
                return Err(CliError::fatal(format!(
                    "Refusing to point {} outside of refs/",
                    name
                )));
            }
            if !RefName::is_valid(target) {
                return Err(CliError::fatal(format!(
                    "Refusing to set '{}' to invalid ref '{}'",
                    name, target
                )));
            }
            let log_msg = reason.as_deref();
            let ref_name = RefName::from_raw(name);
            let old_oid = repo.refs().resolve(name)?.unwrap_or_else(ObjectId::null);
            let new_oid = repo.refs().resolve(target)?.unwrap_or_else(ObjectId::null);
            repo.refs().set_symbolic(&ref_name, target, None)?;
            if should_log_ref(&repo, name, false) && !new_oid.is_null() {
                if let Ok(who) = IdentResolver::new(repo.config()).resolve_committer(None) {
                    let _ = repo.refs().append_reflog(
                        name,
                        &old_oid,
                        &new_oid,
                        &who,
                        log_msg.unwrap_or(""),
                    );
                }
            }
            Ok(0)
        }
        _ => Err(CliError::usage(
            "usage: git symbolic-ref [-m <reason>] <name> <ref>",
        )),
    }
}

fn shorten_refname(refname: &str) -> &str {
    refname
        .strip_prefix("refs/heads/")
        .or_else(|| refname.strip_prefix("refs/tags/"))
        .or_else(|| refname.strip_prefix("refs/remotes/"))
        .or_else(|| refname.strip_prefix("refs/"))
        .unwrap_or(refname)
}

// ============================================================================
// `git update-ref`
// ============================================================================

#[derive(Clone, Debug)]
enum BatchOp {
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

fn cmd_update_ref(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut delete_mode = false;
    let mut no_deref = false;
    let mut create_reflog = false;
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
                create_reflog = true;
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
                println!(
                    "usage: git update-ref [<options>] -d <refname> [<old-val>]\n\
                     \t\tor: git update-ref [<options>] <refname> <new-val> [<old-val>]\n\
                     \t\tor: git update-ref [<options>] --stdin [-z]"
                );
                return Ok(0);
            }
            other if other.starts_with("-m") && other.len() > 2 => {
                reason = Some(other[2..].to_string());
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                positional.push(args[i].clone());
                i += 1;
            }
        }
    }

    if nul_mode && !stdin_mode {
        return Err(CliError::usage("option '-z' requires '--stdin'"));
    }

    let repo = Repo::open(opts)?;

    if stdin_mode {
        if delete_mode || !positional.is_empty() {
            return Err(CliError::usage(
                "cannot combine --stdin with -d or positional arguments",
            ));
        }
        return run_update_ref_stdin(&repo, no_deref, create_reflog, nul_mode, reason.as_deref());
    }

    if delete_mode {
        if positional.is_empty() || positional.len() > 2 {
            return Err(CliError::usage(
                "usage: git update-ref -d <refname> [<oldvalue>]",
            ));
        }
        let refname = &positional[0];
        let old_oid = match positional.get(1) {
            Some(s) => Some(parse_ref_oid(&repo, s, true)?),
            None => None,
        };
        let op = BatchOp::Delete {
            refname: refname.clone(),
            old_oid,
            no_deref,
        };
        execute_ref_transaction(&repo, &[op], create_reflog, reason.as_deref())?;
        return Ok(0);
    }

    if positional.len() < 2 || positional.len() > 3 {
        return Err(CliError::usage(
            "usage: git update-ref <refname> <newvalue> [<oldvalue>]",
        ));
    }

    let refname = &positional[0];
    let new_oid = parse_ref_oid(&repo, &positional[1], true)?;
    let old_oid = match positional.get(2) {
        Some(s) => Some(parse_ref_oid(&repo, s, true)?),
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

    execute_ref_transaction(&repo, &[op], create_reflog, reason.as_deref())?;
    Ok(0)
}

fn parse_ref_oid(repo: &Repo, spec: &str, allow_zero: bool) -> Result<ObjectId, CliError> {
    if spec.is_empty() {
        if allow_zero {
            return Ok(ObjectId::null());
        }
        return Err(CliError::fatal("missing object id"));
    }
    if spec.len() == 40 && spec.bytes().all(|b| b == b'0') {
        if allow_zero {
            return Ok(ObjectId::null());
        }
        return Err(CliError::fatal("zero object id not allowed here"));
    }
    resolve_rev(repo, spec)
}

fn validate_update_refname(name: &str) -> Result<(), CliError> {
    if name == "HEAD" || RefName::is_pseudoref(name) || RefName::is_valid(name) {
        Ok(())
    } else {
        Err(CliError::fatal(format!(
            "cannot lock ref '{}': invalid refname",
            name
        )))
    }
}

fn resolve_target_ref(refs: &RefStore, name: &str, no_deref: bool) -> Result<(String, Vec<String>), CliError> {
    if no_deref {
        return Ok((name.to_string(), Vec::new()));
    }
    let mut cur = name.to_string();
    let mut chain = Vec::new();
    for _ in 0..32 {
        match refs.read(&cur)? {
            Some(RefValue::Symbolic(next)) => {
                chain.push(cur);
                cur = next;
            }
            _ => return Ok((cur, chain)),
        }
    }
    Err(CliError::fatal(format!(
        "symbolic ref loop resolving '{}'",
        name
    )))
}

struct PreparedTx<'a> {
    repo: &'a Repo,
    locks: Vec<(String, LockFile)>,
    ops: Vec<(BatchOp, String, Vec<String>)>,
}

impl<'a> PreparedTx<'a> {
    fn prepare(repo: &'a Repo, ops: &[BatchOp]) -> Result<Self, CliError> {
        let refs = repo.refs();
        let mut resolved_ops = Vec::with_capacity(ops.len());
        let mut touched_refs: BTreeSet<String> = BTreeSet::new();
        let mut updating_refs: BTreeSet<String> = BTreeSet::new();

        for op in ops {
            let (raw_name, no_deref, is_update) = match op {
                BatchOp::Update {
                    refname, no_deref, ..
                } => (refname.as_str(), *no_deref, true),
                BatchOp::Delete {
                    refname, no_deref, ..
                } => (refname.as_str(), *no_deref, false),
                BatchOp::Verify {
                    refname, no_deref, ..
                } => (refname.as_str(), *no_deref, false),
            };
            validate_update_refname(raw_name)?;
            let (target, sym_chain) = resolve_target_ref(refs, raw_name, no_deref)?;
            validate_update_refname(&target)?;

            if !touched_refs.insert(target.clone()) {
                return Err(CliError::fatal(format!(
                    "multiple updates for ref '{}' not allowed",
                    target
                )));
            }
            if is_update {
                updating_refs.insert(target.clone());
            }
            resolved_ops.push((op.clone(), target, sym_chain));
        }

        // Check D/F conflicts among refs being created/updated and all existing refs
        // (matching Git's files backend, where locks are acquired during prepare before deletes).
        let existing_refs: BTreeSet<String> = refs
            .list("")?
            .into_iter()
            .map(|e| e.name().as_str().to_string())
            .collect();

        let mut final_refs = existing_refs;
        for u in &updating_refs {
            for other in &final_refs {
                if other != u && refs_df_conflict(u, other) {
                    return Err(CliError::fatal(format!(
                        "cannot lock ref '{}': '{}' exists; cannot create '{}'",
                        u, other, u
                    )));
                }
            }
            final_refs.insert(u.clone());
        }

        // Verify all old-value expectations BEFORE mutating anything.
        for (op, target, _) in &resolved_ops {
            let cur_oid = if matches!(
                op,
                BatchOp::Update { no_deref: true, .. }
                    | BatchOp::Delete { no_deref: true, .. }
                    | BatchOp::Verify { no_deref: true, .. }
            ) {
                match refs.read(target)? {
                    Some(RefValue::Direct(oid)) => Some(oid),
                    Some(RefValue::Symbolic(_)) => refs.resolve(target)?,
                    None => None,
                }
            } else {
                refs.resolve(target)?
            };

            let expected = match op {
                BatchOp::Update { old_oid, .. }
                | BatchOp::Delete { old_oid, .. }
                | BatchOp::Verify { old_oid, .. } => *old_oid,
            };

            if let Some(exp) = expected {
                if exp.is_null() {
                    if let Some(actual) = cur_oid {
                        return Err(CliError::fatal(format!(
                            "cannot lock ref '{}': reference already exists (is at {})",
                            target, actual
                        )));
                    }
                } else {
                    match cur_oid {
                        Some(actual) if actual == exp => {}
                        Some(actual) => {
                            return Err(CliError::fatal(format!(
                                "cannot lock ref '{}': is at {} but expected {}",
                                target, actual, exp
                            )));
                        }
                        None => {
                            return Err(CliError::fatal(format!(
                                "cannot lock ref '{}': unable to resolve reference (expected {})",
                                target, exp
                            )));
                        }
                    }
                }
            }

            if let BatchOp::Update { new_oid, .. } = op {
                if !repo.odb().exists(new_oid)? {
                    return Err(CliError::fatal(format!(
                        "trying to write ref '{}' with nonexistent object {}",
                        target, new_oid
                    )));
                }
            }
        }

        // Acquire locks for all non-verify targets in sorted order (prevents deadlocks).
        let mut locks: Vec<(String, LockFile)> = Vec::new();
        let mut lock_names: Vec<String> = resolved_ops
            .iter()
            .filter(|(op, _, _)| !matches!(op, BatchOp::Verify { .. }))
            .map(|(_, t, _)| t.clone())
            .collect();
        lock_names.sort();
        for name in lock_names {
            // Note: we release locks cleanly if any acquisition fails (LockFile Drop rolls back).
            let rn = RefName::from_raw(&name);
            let lock = refs.lock(&rn)?;
            locks.push((name, lock));
        }

        Ok(PreparedTx {
            repo,
            locks,
            ops: resolved_ops,
        })
    }

    fn commit(mut self, create_reflog: bool, reason: Option<&str>) -> Result<(), CliError> {
        let refs = self.repo.refs();
        // Drop pre-acquired locks just before delegating atomic single-ref operations so
        // `RefStore::delete` / `RefStore::update_no_deref` can acquire its own locks without
        // self-contention. (For deletes first, then updates, so D/F swaps succeed cleanly!)
        let mut lock_map: BTreeMap<String, LockFile> = self.locks.drain(..).collect();

        // Phase 1: Deletes first (allows D/F replacement within one transaction).
        for (op, target, _) in &self.ops {
            if let BatchOp::Delete { .. } = op {
                if let Some(l) = lock_map.remove(target) {
                    l.rollback();
                }
                let rn = RefName::from_raw(target);
                match refs.delete(&rn, None) {
                    Ok(()) => {}
                    Err(rgit_refs_config::Error::RefNotFound(_)) => {}
                    Err(e) => return Err(CliError::from(e)),
                }
            }
        }

        // Phase 2: Updates (commit directly via held LockFile for atomic swap + custom reflog).
        let who = IdentResolver::new(self.repo.config())
            .resolve_committer(None)
            .ok();
        let msg = reason.unwrap_or("");

        for (op, target, sym_chain) in &self.ops {
            if let BatchOp::Update { new_oid, .. } = op {
                let old_oid = refs.resolve(target)?.unwrap_or_else(ObjectId::null);
                if let Some(ref sig) = who {
                    if should_log_ref(self.repo, target, create_reflog) {
                        let _ = refs.append_reflog(target, &old_oid, new_oid, sig, msg);
                    }
                    for sym in sym_chain {
                        if should_log_ref(self.repo, sym, create_reflog) {
                            let _ = refs.append_reflog(sym, &old_oid, new_oid, sig, msg);
                        }
                    }
                }
                let loose_base = if RefName::is_per_worktree(target) {
                    self.repo.paths().git_dir()
                } else {
                    self.repo.paths().common_dir()
                };
                let loose_path = loose_base.join(target);
                let preserve_packed =
                    loose_path.symlink_metadata().is_err() && !old_oid.is_null() && old_oid == *new_oid;

                if preserve_packed {
                    if let Some(lock) = lock_map.remove(target) {
                        lock.rollback();
                        refs_packed::prune_empty_parents_until(
                            &loose_path,
                            &loose_base.join("refs"),
                        );
                    }
                } else if let Some(mut lock) = lock_map.remove(target) {
                    let payload = format!("{}\n", new_oid.to_hex());
                    lock.write_all(payload.as_bytes())?;
                    lock.commit()?;
                } else {
                    let rn = RefName::from_raw(target);
                    refs.update_no_deref(&rn, new_oid, None, None)?;
                }
            }
        }

        Ok(())
    }

    fn abort(mut self) {
        for (_, lock) in self.locks.drain(..) {
            lock.rollback();
        }
    }
}

fn refs_df_conflict(a: &str, b: &str) -> bool {
    (a.len() > b.len() && a.starts_with(b) && a.as_bytes()[b.len()] == b'/')
        || (b.len() > a.len() && b.starts_with(a) && b.as_bytes()[a.len()] == b'/')
}

fn execute_ref_transaction(
    repo: &Repo,
    ops: &[BatchOp],
    create_reflog: bool,
    reason: Option<&str>,
) -> Result<(), CliError> {
    let tx = PreparedTx::prepare(repo, ops)?;
    tx.commit(create_reflog, reason)
}

fn run_update_ref_stdin(
    repo: &Repo,
    initial_no_deref: bool,
    create_reflog: bool,
    nul_mode: bool,
    reason: Option<&str>,
) -> Result<i32, CliError> {
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());

    let mut cur_no_deref = initial_no_deref;
    let mut pending_ops: Vec<BatchOp> = Vec::new();
    let mut prepared: Option<PreparedTx<'_>> = None;
    let mut explicit_tx = false;
    let mut stdout = io::stdout();

    if nul_mode {
        let read_nul_field = |rdr: &mut BufReader<io::StdinLock<'_>>| -> Result<Option<String>, CliError> {
            let mut buf = Vec::new();
            let n = rdr.read_until(b'\0', &mut buf)?;
            if n == 0 {
                return Ok(None);
            }
            if buf.last() == Some(&b'\0') {
                buf.pop();
            }
            Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
        };

        while let Some(first) = read_nul_field(&mut reader)? {
            if first.is_empty() {
                continue;
            }
            let (cmd, rest_arg) = match first.split_once(' ') {
                Some((c, r)) => (c, Some(r.to_string())),
                None => (first.as_str(), None),
            };
            match cmd {
                "start" => {
                    explicit_tx = true;
                    pending_ops.clear();
                    writeln!(stdout, "start: ok")?;
                    stdout.flush()?;
                }
                "prepare" => {
                    let tx = PreparedTx::prepare(repo, &pending_ops)?;
                    prepared = Some(tx);
                    writeln!(stdout, "prepare: ok")?;
                    stdout.flush()?;
                }
                "commit" => {
                    let tx = match prepared.take() {
                        Some(t) => t,
                        None => PreparedTx::prepare(repo, &pending_ops)?,
                    };
                    tx.commit(create_reflog, reason)?;
                    pending_ops.clear();
                    explicit_tx = false;
                    writeln!(stdout, "commit: ok")?;
                    stdout.flush()?;
                }
                "abort" => {
                    if let Some(tx) = prepared.take() {
                        tx.abort();
                    }
                    pending_ops.clear();
                    explicit_tx = false;
                    writeln!(stdout, "abort: ok")?;
                    stdout.flush()?;
                }
                "option" => {
                    let opt = rest_arg.ok_or_else(|| CliError::fatal("option: missing value"))?;
                    if opt == "no-deref" {
                        cur_no_deref = true;
                    } else {
                        return Err(CliError::fatal(format!("option unknown: {}", opt)));
                    }
                }
                "update" => {
                    let refname = rest_arg.ok_or_else(|| CliError::fatal("update: missing <ref>"))?;
                    let new_s = read_nul_field(&mut reader)?
                        .ok_or_else(|| CliError::fatal("update: missing <newvalue>"))?;
                    let old_s = read_nul_field(&mut reader)?
                        .ok_or_else(|| CliError::fatal("update: missing <oldvalue>"))?;
                    let new_oid = parse_ref_oid(repo, &new_s, true)?;
                    let old_oid = if old_s.is_empty() {
                        None
                    } else {
                        Some(parse_ref_oid(repo, &old_s, true)?)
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
                "create" => {
                    let refname = rest_arg.ok_or_else(|| CliError::fatal("create: missing <ref>"))?;
                    let new_s = read_nul_field(&mut reader)?
                        .ok_or_else(|| CliError::fatal("create: missing <newvalue>"))?;
                    let new_oid = parse_ref_oid(repo, &new_s, false)?;
                    pending_ops.push(BatchOp::Update {
                        refname,
                        new_oid,
                        old_oid: Some(ObjectId::null()),
                        no_deref: cur_no_deref,
                    });
                }
                "delete" => {
                    let refname = rest_arg.ok_or_else(|| CliError::fatal("delete: missing <ref>"))?;
                    let old_s = read_nul_field(&mut reader)?
                        .ok_or_else(|| CliError::fatal("delete: missing <oldvalue>"))?;
                    let old_oid = if old_s.is_empty() {
                        None
                    } else {
                        Some(parse_ref_oid(repo, &old_s, true)?)
                    };
                    pending_ops.push(BatchOp::Delete {
                        refname,
                        old_oid,
                        no_deref: cur_no_deref,
                    });
                }
                "verify" => {
                    let refname = rest_arg.ok_or_else(|| CliError::fatal("verify: missing <ref>"))?;
                    let old_s = read_nul_field(&mut reader)?
                        .ok_or_else(|| CliError::fatal("verify: missing <oldvalue>"))?;
                    let old_oid = if old_s.is_empty() {
                        Some(ObjectId::null())
                    } else {
                        Some(parse_ref_oid(repo, &old_s, true)?)
                    };
                    pending_ops.push(BatchOp::Verify {
                        refname,
                        old_oid,
                        no_deref: cur_no_deref,
                    });
                }
                other => {
                    return Err(CliError::fatal(format!("unknown command: {}", other)));
                }
            }
        }
    } else {
        let mut raw_line = String::new();
        loop {
            raw_line.clear();
            let n = reader.read_line(&mut raw_line)?;
            if n == 0 {
                break;
            }
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let tokens = parse_update_ref_line_tokens(line)?;
            if tokens.is_empty() {
                continue;
            }
            match tokens[0].as_str() {
                "start" => {
                    explicit_tx = true;
                    pending_ops.clear();
                    writeln!(stdout, "start: ok")?;
                    stdout.flush()?;
                }
                "prepare" => {
                    let tx = PreparedTx::prepare(repo, &pending_ops)?;
                    prepared = Some(tx);
                    writeln!(stdout, "prepare: ok")?;
                    stdout.flush()?;
                }
                "commit" => {
                    let tx = match prepared.take() {
                        Some(t) => t,
                        None => PreparedTx::prepare(repo, &pending_ops)?,
                    };
                    tx.commit(create_reflog, reason)?;
                    pending_ops.clear();
                    explicit_tx = false;
                    writeln!(stdout, "commit: ok")?;
                    stdout.flush()?;
                }
                "abort" => {
                    if let Some(tx) = prepared.take() {
                        tx.abort();
                    }
                    pending_ops.clear();
                    explicit_tx = false;
                    writeln!(stdout, "abort: ok")?;
                    stdout.flush()?;
                }
                "option" => {
                    if tokens.len() != 2 {
                        return Err(CliError::fatal("option: unexpected arguments"));
                    }
                    if tokens[1] == "no-deref" {
                        cur_no_deref = true;
                    } else {
                        return Err(CliError::fatal(format!("option unknown: {}", tokens[1])));
                    }
                }
                "update" => {
                    if tokens.len() < 3 || tokens.len() > 4 {
                        return Err(CliError::fatal(format!(
                            "update: unexpected number of arguments in '{}'",
                            line
                        )));
                    }
                    let refname = tokens[1].clone();
                    let new_oid = parse_ref_oid(repo, &tokens[2], true)?;
                    let old_oid = match tokens.get(3) {
                        Some(s) => Some(parse_ref_oid(repo, s, true)?),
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
                "create" => {
                    if tokens.len() != 3 {
                        return Err(CliError::fatal("create: requires <ref> <newvalue>"));
                    }
                    let new_oid = parse_ref_oid(repo, &tokens[2], false)?;
                    pending_ops.push(BatchOp::Update {
                        refname: tokens[1].clone(),
                        new_oid,
                        old_oid: Some(ObjectId::null()),
                        no_deref: cur_no_deref,
                    });
                }
                "delete" => {
                    if tokens.len() < 2 || tokens.len() > 3 {
                        return Err(CliError::fatal("delete: requires <ref> [<oldvalue>]"));
                    }
                    let old_oid = match tokens.get(2) {
                        Some(s) => Some(parse_ref_oid(repo, s, true)?),
                        None => None,
                    };
                    pending_ops.push(BatchOp::Delete {
                        refname: tokens[1].clone(),
                        old_oid,
                        no_deref: cur_no_deref,
                    });
                }
                "verify" => {
                    if tokens.len() < 2 || tokens.len() > 3 {
                        return Err(CliError::fatal("verify: requires <ref> [<oldvalue>]"));
                    }
                    let old_oid = match tokens.get(2) {
                        Some(s) => Some(parse_ref_oid(repo, s, true)?),
                        None => Some(ObjectId::null()),
                    };
                    pending_ops.push(BatchOp::Verify {
                        refname: tokens[1].clone(),
                        old_oid,
                        no_deref: cur_no_deref,
                    });
                }
                other => {
                    return Err(CliError::fatal(format!("unknown command: {}", other)));
                }
            }
        }
    }

    if let Some(tx) = prepared.take() {
        tx.abort();
    } else if !explicit_tx && !pending_ops.is_empty() {
        execute_ref_transaction(repo, &pending_ops, create_reflog, reason)?;
    }

    Ok(0)
}

fn parse_update_ref_line_tokens(line: &str) -> Result<Vec<String>, CliError> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'"' {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i >= bytes.len() {
                return Err(CliError::fatal("unclosed quote in update-ref input"));
            }
            i += 1;
            let unq = unquote_c_style(&line[start..i])?;
            out.push(String::from_utf8_lossy(&unq).into_owned());
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(line[start..i].to_string());
        }
    }
    Ok(out)
}

// ============================================================================
// `git show-ref`
// ============================================================================

fn cmd_show_ref(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut heads_only = false;
    let mut tags_only = false;
    let mut include_head = false;
    let mut dereference = false;
    let mut hash_only = false;
    let mut abbrev_len: Option<usize> = None;
    let mut quiet = false;
    let mut verify = false;
    let mut exclude_existing: Option<Option<String>> = None;
    let mut patterns: Vec<String> = Vec::new();

    let mut i = 0;
    let mut end_opts = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if end_opts {
            patterns.push(args[i].clone());
            i += 1;
            continue;
        }
        match arg {
            "--" => {
                end_opts = true;
                i += 1;
            }
            "--heads" => {
                heads_only = true;
                i += 1;
            }
            "--tags" => {
                tags_only = true;
                i += 1;
            }
            "--head" => {
                include_head = true;
                i += 1;
            }
            "-d" | "--dereference" => {
                dereference = true;
                i += 1;
            }
            "-s" | "--hash" => {
                hash_only = true;
                i += 1;
            }
            "--abbrev" => {
                abbrev_len = Some(7);
                i += 1;
            }
            "-q" | "--quiet" => {
                quiet = true;
                i += 1;
            }
            "--verify" => {
                verify = true;
                i += 1;
            }
            "--exclude-existing" => {
                exclude_existing = Some(None);
                i += 1;
            }
            "-h" | "--help" => {
                println!(
                    "usage: git show-ref [-q | --quiet] [--verify] [--head] [-d | --dereference]\n\
                     \t\t[-s | --hash[=<n>]] [--abbrev[=<n>]] [--tags] [--heads]\n\
                     \t\t[--] [<pattern>...]"
                );
                return Ok(0);
            }
            other if other.starts_with("--hash=") => {
                hash_only = true;
                let n = other["--hash=".len()..].parse::<usize>().map_err(|_| {
                    CliError::usage(format!("invalid --hash value: {}", other))
                })?;
                abbrev_len = Some(n);
                i += 1;
            }
            other if other.starts_with("--abbrev=") => {
                let n = other["--abbrev=".len()..].parse::<usize>().map_err(|_| {
                    CliError::usage(format!("invalid --abbrev value: {}", other))
                })?;
                abbrev_len = Some(n);
                i += 1;
            }
            other if other.starts_with("--exclude-existing=") => {
                exclude_existing = Some(Some(other["--exclude-existing=".len()..].to_string()));
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                patterns.push(args[i].clone());
                i += 1;
            }
        }
    }

    let repo = Repo::open(opts)?;

    if let Some(match_prefix) = exclude_existing {
        return run_show_ref_exclude_existing(&repo, match_prefix.as_deref());
    }

    let format_oid = |oid: &ObjectId| -> String {
        match abbrev_len {
            Some(n) => abbrev_oid(repo.odb(), repo.config(), oid, Some(n)),
            None => oid.to_hex(),
        }
    };

    if verify {
        if patterns.is_empty() {
            return Err(CliError::fatal("--verify requires a reference"));
        }
        let mut stdout = io::stdout();
        for p in &patterns {
            let resolved = repo.refs().resolve(p)?;
            let Some(oid) = resolved else {
                if quiet {
                    return Ok(1);
                }
                return Err(CliError::fatal(format!("'{}' - not a valid ref", p)));
            };
            if !repo.odb().exists(&oid)? {
                return Err(CliError::fatal(format!(
                    "git show-ref: bad ref {} ({})",
                    p, oid
                )));
            }
            if !quiet {
                if hash_only {
                    writeln!(stdout, "{}", format_oid(&oid))?;
                } else {
                    writeln!(stdout, "{} {}", format_oid(&oid), p)?;
                }
                if dereference {
                    if let Some(peeled) = peel_tag_only(repo.odb(), &oid) {
                        if hash_only {
                            writeln!(stdout, "{}", format_oid(&peeled))?;
                        } else {
                            writeln!(stdout, "{} {}^{{}}", format_oid(&peeled), p)?;
                        }
                    }
                }
            }
        }
        return Ok(0);
    }

    let mut matched_any = false;
    let mut stdout = io::stdout();

    // `--head` always displays HEAD regardless of `--heads`, `--tags`, or `<pattern>` filters.
    if include_head {
        if let Some(head_oid) = repo.refs().resolve("HEAD")? {
            matched_any = true;
            if !quiet {
                if hash_only {
                    writeln!(stdout, "{}", format_oid(&head_oid))?;
                } else {
                    writeln!(stdout, "{} HEAD", format_oid(&head_oid))?;
                }
                if dereference {
                    if let Some(p_oid) = peel_tag_only(repo.odb(), &head_oid) {
                        if hash_only {
                            writeln!(stdout, "{}", format_oid(&p_oid))?;
                        } else {
                            writeln!(stdout, "{} HEAD^{{}}", format_oid(&p_oid))?;
                        }
                    }
                }
            }
        }
    }

    let mut items: Vec<(String, ObjectId, Option<ObjectId>)> = Vec::new();
    let all_refs = repo.refs().list("refs/")?;
    for entry in all_refs {
        let name = entry.name().as_str();
        if (heads_only || tags_only)
            && !((heads_only && name.starts_with("refs/heads/"))
                || (tags_only && name.starts_with("refs/tags/")))
        {
            continue;
        }
        let oid = match entry.value() {
            RefValue::Direct(o) => *o,
            RefValue::Symbolic(_) => match repo.refs().resolve(name)? {
                Some(o) => o,
                None => continue,
            },
        };
        items.push((name.to_string(), oid, entry.peeled().copied()));
    }

    for (name, oid, cached_peeled) in items {
        if !patterns.is_empty() && !show_ref_matches_any(&name, &patterns) {
            continue;
        }
        matched_any = true;
        if quiet {
            continue;
        }
        if hash_only {
            writeln!(stdout, "{}", format_oid(&oid))?;
        } else {
            writeln!(stdout, "{} {}", format_oid(&oid), name)?;
        }
        if dereference {
            let peeled = cached_peeled.or_else(|| peel_tag_only(repo.odb(), &oid));
            if let Some(p_oid) = peeled {
                if hash_only {
                    writeln!(stdout, "{}", format_oid(&p_oid))?;
                } else {
                    writeln!(stdout, "{} {}^{{}}", format_oid(&p_oid), name)?;
                }
            }
        }
    }

    Ok(if matched_any { 0 } else { 1 })
}

fn show_ref_matches_any(refname: &str, patterns: &[String]) -> bool {
    for pat in patterns {
        if refname == pat {
            return true;
        }
        if refname.len() > pat.len()
            && refname.ends_with(pat.as_str())
            && refname.as_bytes()[refname.len() - pat.len() - 1] == b'/'
        {
            return true;
        }
    }
    false
}

fn run_show_ref_exclude_existing(repo: &Repo, match_prefix: Option<&str>) -> Result<i32, CliError> {
    let existing: HashSet<String> = repo
        .refs()
        .list("refs/")?
        .into_iter()
        .map(|e| e.name().as_str().to_string())
        .collect();

    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut stdout = io::stdout();

    for raw_line in input.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let ref_part = match line.split_once(|c: char| c == ' ' || c == '\t') {
            Some((_oid, rest)) => rest.trim_start(),
            None => line,
        };
        if let Some(pref) = match_prefix {
            if !pref.is_empty() && !ref_part.starts_with(pref) {
                continue;
            }
        }
        if !RefName::is_valid(ref_part) {
            eprintln!("warning: ref '{}' ignored", ref_part);
            continue;
        }
        if !existing.contains(ref_part) {
            writeln!(stdout, "{}", line)?;
        }
    }
    Ok(0)
}

fn peel_tag_only(odb: &Odb, oid: &ObjectId) -> Option<ObjectId> {
    let (kind, _) = odb.read_header(oid).ok()??;
    if kind != ObjectKind::Tag {
        return None;
    }
    peel_to_non_tag(odb, oid).ok()
}

// ============================================================================
// `git pack-refs`
// ============================================================================

fn cmd_pack_refs(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut all = false;
    let mut prune = true;

    for arg in args {
        match arg.as_str() {
            "--all" => all = true,
            "--no-all" => all = false,
            "--prune" => prune = true,
            "--no-prune" => prune = false,
            "-h" | "--help" => {
                println!("usage: git pack-refs [--all] [--no-prune]");
                return Ok(0);
            }
            other => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
        }
    }

    let repo = Repo::open(opts)?;
    let odb = repo.odb();
    refs_packed::pack_refs_atomic(&repo, all, prune, |oid| peel_tag_only(odb, oid))?;
    Ok(0)
}

// ============================================================================
// `git reflog`
// ============================================================================

fn cmd_reflog(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let first = args.first().map(String::as_str);
    match first {
        Some("show") => cmd_reflog_show(opts, &args[1..]),
        Some("exists") => cmd_reflog_exists(opts, &args[1..]),
        Some("delete") => cmd_reflog_delete(opts, &args[1..]),
        Some("expire") => cmd_reflog_expire(opts, &args[1..]),
        Some("list") => cmd_reflog_list(opts, &args[1..]),
        Some("-h") | Some("--help") => {
            println!("usage: git reflog [show | expire | delete | exists | list] [<options>]");
            Ok(0)
        }
        _ => cmd_reflog_show(opts, args),
    }
}

fn cmd_reflog_exists(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut positional: Vec<String> = Vec::new();
    let mut end_opts = false;
    for arg in args {
        if end_opts {
            positional.push(arg.clone());
            continue;
        }
        match arg.as_str() {
            "--" | "--end-of-options" => {
                end_opts = true;
            }
            "-h" | "--help" => {
                return Err(CliError::usage("usage: git reflog exists <ref>"));
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => positional.push(arg.clone()),
        }
    }
    if positional.len() != 1 {
        return Err(CliError::usage("usage: git reflog exists <ref>"));
    }
    let repo = Repo::open(opts)?;
    let exists = if let Some((store, inner)) = resolve_worktree_ref_store(&repo, &positional[0]) {
        store.reflog_exists(&inner)
    } else {
        repo.refs().reflog_exists(&positional[0])
    };
    Ok(if exists { 0 } else { 1 })
}

fn cmd_reflog_list(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    if !args.is_empty() {
        return Err(CliError::usage("usage: git reflog list"));
    }
    let repo = Repo::open(opts)?;
    let refs = collect_all_reflog_names(&repo)?;
    let mut stdout = io::stdout();
    for r in refs {
        writeln!(stdout, "{}", r)?;
    }
    Ok(0)
}

fn collect_all_reflog_names(repo: &Repo) -> Result<Vec<String>, CliError> {
    let mut names = BTreeSet::new();
    let common_logs = repo.paths().common_dir().join("logs");
    if common_logs.is_dir() {
        walk_reflog_dir(&common_logs, "", &mut names)?;
    }
    let wt_logs = repo.paths().git_dir().join("logs");
    if wt_logs != common_logs && wt_logs.is_dir() {
        walk_reflog_dir(&wt_logs, "", &mut names)?;
    }
    Ok(names.into_iter().collect())
}

fn walk_reflog_dir(dir: &Path, prefix: &str, out: &mut BTreeSet<String>) -> Result<(), CliError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".lock") {
            continue;
        }
        let rel = if prefix.is_empty() {
            name
        } else {
            format!("{}/{}", prefix, name)
        };
        let path = entry.path();
        if path.is_dir() {
            walk_reflog_dir(&path, &rel, out)?;
        } else if path.is_file() {
            out.insert(rel);
        }
    }
    Ok(())
}

fn resolve_reflog_refname(repo: &Repo, spec: &str) -> String {
    if repo.refs().reflog_exists(spec) || spec == "HEAD" || spec.starts_with("refs/") {
        return spec.to_string();
    }
    for prefix in ["refs/heads/", "refs/remotes/", "refs/tags/"] {
        let candidate = format!("{}{}", prefix, spec);
        if repo.refs().reflog_exists(&candidate)
            || repo.refs().read(&candidate).ok().flatten().is_some()
        {
            return candidate;
        }
    }
    spec.to_string()
}

fn cmd_reflog_show(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut max_count: Option<usize> = None;
    let mut abbrev: Option<usize> = None;
    let mut target_ref: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-n" | "--max-count" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '-n' requires a number"))?;
                max_count = Some(v.parse::<usize>().map_err(|_| {
                    CliError::usage(format!("invalid count: {}", v))
                })?);
                i += 2;
            }
            "--oneline" | "--abbrev-commit" => {
                i += 1;
            }
            "--no-abbrev-commit" => {
                abbrev = Some(40);
                i += 1;
            }
            "--" => {
                break;
            }
            other if other.starts_with("-n") && other.len() > 2 => {
                max_count = Some(other[2..].parse::<usize>().map_err(|_| {
                    CliError::usage(format!("invalid count: {}", other))
                })?);
                i += 1;
            }
            other if other.starts_with("--max-count=") => {
                max_count = Some(
                    other["--max-count=".len()..]
                        .parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid count: {}", other)))?,
                );
                i += 1;
            }
            other if other.starts_with("--abbrev=") => {
                abbrev = Some(
                    other["--abbrev=".len()..]
                        .parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid abbrev: {}", other)))?,
                );
                i += 1;
            }
            other if other.starts_with('-') && other[1..].bytes().all(|b| b.is_ascii_digit()) => {
                max_count = Some(other[1..].parse::<usize>().unwrap_or(0));
                i += 1;
            }
            other if other.starts_with('-') => {
                // Ignore common log display options that may be passed to `reflog show`.
                i += 1;
            }
            other => {
                if target_ref.is_none() {
                    target_ref = Some(other.to_string());
                }
                i += 1;
            }
        }
    }

    let repo = Repo::open(opts)?;
    let display_ref = target_ref.unwrap_or_else(|| "HEAD".to_string());
    let (_full_ref, entries) = read_reflog_for_spec(&repo, &display_ref)?;
    let mut stdout = io::stdout();

    let limit = max_count.unwrap_or(entries.len());
    for (rev_idx, entry) in entries.iter().rev().take(limit).enumerate() {
        let oid_str = abbrev_oid(repo.odb(), repo.config(), entry.new_id(), abbrev);
        writeln!(
            stdout,
            "{} {}@{{{}}}: {}",
            oid_str,
            display_ref,
            rev_idx,
            entry.message()
        )?;
    }

    Ok(0)
}

fn cmd_reflog_delete(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut rewrite = false;
    let mut updateref = false;
    let mut dry_run = false;
    let mut verbose = false;
    let mut specs: Vec<String> = Vec::new();

    for arg in args {
        match arg.as_str() {
            "--rewrite" => rewrite = true,
            "--updateref" => updateref = true,
            "-n" | "--dry-run" => dry_run = true,
            "--verbose" => verbose = true,
            "--" => {}
            other if other.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            other => specs.push(other.to_string()),
        }
    }

    if specs.is_empty() {
        return Err(CliError::fatal("no reflog specified to delete"));
    }

    let repo = Repo::open(opts)?;
    for spec in &specs {
        let (ref_part, selector) = parse_reflog_spec(spec)?;
        let full_ref = resolve_reflog_refname(&repo, &ref_part);
        let mut entries = repo.refs().reflog(&full_ref)?;
        if entries.is_empty() {
            return Err(CliError::fatal(format!(
                "reflog for '{}' is empty",
                ref_part
            )));
        }

        let drop_idx = match selector.parse::<usize>() {
            Ok(rev_n) => {
                if rev_n >= entries.len() {
                    return Err(CliError::fatal(format!(
                        "log for {} only has {} entries",
                        ref_part,
                        entries.len()
                    )));
                }
                entries.len() - 1 - rev_n
            }
            Err(_) => {
                let ts = parse_git_date_now(&selector)?.seconds();
                entries
                    .iter()
                    .rposition(|e| e.who().when().seconds() <= ts)
                    .ok_or_else(|| {
                        CliError::fatal(format!("no reflog entry matching '{}'", spec))
                    })?
            }
        };

        let removed_top = drop_idx + 1 == entries.len();
        if verbose {
            println!("prune {}", entries[drop_idx].message());
        }
        entries.remove(drop_idx);

        if rewrite {
            rewrite_reflog_continuity(&mut entries);
        }

        if !dry_run {
            write_reflog_atomic(&repo, &full_ref, &entries)?;
            if updateref && removed_top && full_ref != "HEAD" {
                if let Some(last) = entries.last() {
                    let rn = RefName::from_raw(&full_ref);
                    repo.refs().update_no_deref(&rn, last.new_id(), None, None)?;
                }
            }
        }
    }
    Ok(0)
}

fn parse_reflog_spec(spec: &str) -> Result<(String, String), CliError> {
    let Some(at) = spec.rfind("@{") else {
        return Err(CliError::fatal(format!(
            "not a reflog: {}",
            spec
        )));
    };
    let Some(inner) = spec[at + 2..].strip_suffix('}') else {
        return Err(CliError::fatal(format!("not a reflog: {}", spec)));
    };
    let ref_part = if at == 0 {
        "HEAD".to_string()
    } else {
        spec[..at].to_string()
    };
    Ok((ref_part, inner.to_string()))
}

fn cmd_reflog_expire(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut expire_str: Option<String> = None;
    let mut expire_unreach_str: Option<String> = None;
    let mut all = false;
    let mut rewrite = false;
    let mut updateref = false;
    let mut stale_fix = false;
    let mut dry_run = false;
    let mut verbose = false;
    let mut targets: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--all" => {
                all = true;
                i += 1;
            }
            "--single-worktree" => {
                i += 1;
            }
            "--rewrite" => {
                rewrite = true;
                i += 1;
            }
            "--updateref" => {
                updateref = true;
                i += 1;
            }
            "--stale-fix" => {
                stale_fix = true;
                i += 1;
            }
            "-n" | "--dry-run" => {
                dry_run = true;
                i += 1;
            }
            "--verbose" => {
                verbose = true;
                i += 1;
            }
            "--expire" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--expire' requires a value"))?;
                expire_str = Some(v.clone());
                i += 2;
            }
            "--expire-unreachable" => {
                let v = args.get(i + 1).ok_or_else(|| {
                    CliError::usage("option '--expire-unreachable' requires a value")
                })?;
                expire_unreach_str = Some(v.clone());
                i += 2;
            }
            "--" => {
                targets.extend(args[i + 1..].iter().cloned());
                break;
            }
            other if other.starts_with("--expire=") => {
                expire_str = Some(other["--expire=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--expire-unreachable=") => {
                expire_unreach_str = Some(other["--expire-unreachable=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with('-') => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            other => {
                targets.push(other.to_string());
                i += 1;
            }
        }
    }

    let repo = Repo::open(opts)?;
    let now = current_unix_seconds();

    let default_exp = repo
        .config()
        .get("gc.reflogexpire")
        .unwrap_or_else(|| "90.days.ago".to_string());
    let default_unreach = repo
        .config()
        .get("gc.reflogexpireunreachable")
        .unwrap_or_else(|| "30.days.ago".to_string());

    let expire_cutoff = parse_expire_cutoff(
        expire_str.as_deref().unwrap_or(&default_exp),
        now,
    )?;
    let unreach_cutoff = parse_expire_cutoff(
        expire_unreach_str.as_deref().unwrap_or(&default_unreach),
        now,
    )?;

    let refs_to_process: Vec<String> = if all {
        collect_all_reflog_names(&repo)?
    } else {
        targets
            .iter()
            .map(|t| resolve_reflog_refname(&repo, t))
            .collect()
    };

    for refname in refs_to_process {
        let entries = repo.refs().reflog(&refname)?;
        if entries.is_empty() {
            continue;
        }
        let tip_oid = repo.refs().resolve(&refname)?;
        let tip_commit = tip_oid
            .as_ref()
            .and_then(|o| peel_to_commit(repo.odb(), o).ok());
        let head_commit = repo
            .refs()
            .resolve("HEAD")?
            .and_then(|o| peel_to_commit(repo.odb(), &o).ok());

        let need_reach = unreach_cutoff != expire_cutoff;
        let mut kept: Vec<ReflogEntry> = Vec::with_capacity(entries.len());

        for entry in &entries {
            let ts = entry.who().when().seconds();
            let mut prune_it = false;

            if stale_fix {
                let old_ok = entry.old().is_null() || repo.odb().exists(entry.old()).unwrap_or(false);
                let new_ok = entry.new_id().is_null() || repo.odb().exists(entry.new_id()).unwrap_or(false);
                if !old_ok || !new_ok {
                    prune_it = true;
                }
            }

            if !prune_it {
                if let Some(cut) = expire_cutoff {
                    if ts < cut {
                        prune_it = true;
                    }
                }
            }

            if !prune_it && need_reach {
                if let Some(ucut) = unreach_cutoff {
                    if ts < ucut {
                        let reachable = is_entry_reachable(
                            repo.odb(),
                            entry.new_id(),
                            tip_commit.as_ref(),
                            head_commit.as_ref(),
                        );
                        if !reachable {
                            prune_it = true;
                        }
                    }
                }
            }

            if prune_it {
                if verbose {
                    println!("prune {}", entry.message());
                }
            } else {
                kept.push(entry.clone());
            }
        }

        if rewrite {
            rewrite_reflog_continuity(&mut kept);
        }

        if !dry_run {
            write_reflog_atomic(&repo, &refname, &kept)?;
            if updateref && kept.len() != entries.len() && refname != "HEAD" {
                if let Some(last) = kept.last() {
                    let rn = RefName::from_raw(&refname);
                    repo.refs().update_no_deref(&rn, last.new_id(), None, None)?;
                }
            }
        }
    }

    Ok(0)
}

/// Returns `Some(cutoff_secs)` (entries with `ts < cutoff` expire), or `None` for "never".
fn parse_expire_cutoff(spec: &str, now: i64) -> Result<Option<i64>, CliError> {
    let s = spec.trim();
    if s.eq_ignore_ascii_case("never") || s.eq_ignore_ascii_case("false") {
        return Ok(None);
    }
    if s.eq_ignore_ascii_case("all") || s.eq_ignore_ascii_case("now") {
        // Expire everything up to and including `now`.
        return Ok(Some(now.saturating_add(1)));
    }
    let ts = parse_git_date_now(s)?;
    Ok(Some(ts.seconds()))
}

fn is_entry_reachable(
    odb: &Odb,
    oid: &ObjectId,
    tip_commit: Option<&ObjectId>,
    head_commit: Option<&ObjectId>,
) -> bool {
    if oid.is_null() {
        return false;
    }
    let Ok(commit_oid) = peel_to_commit(odb, oid) else {
        return false;
    };
    if let Some(tip) = tip_commit {
        if tip == &commit_oid || is_ancestor(odb, &commit_oid, tip).unwrap_or(false) {
            return true;
        }
    }
    if let Some(head) = head_commit {
        if head == &commit_oid || is_ancestor(odb, &commit_oid, head).unwrap_or(false) {
            return true;
        }
    }
    false
}

fn rewrite_reflog_continuity(entries: &mut [ReflogEntry]) {
    let mut prev_new = ObjectId::null();
    for entry in entries.iter_mut() {
        let new_id = *entry.new_id();
        let who = entry.who().clone();
        let msg = entry.message().to_string();
        *entry = ReflogEntry::new(prev_new, new_id, who, msg);
        prev_new = new_id;
    }
}

fn write_reflog_atomic(
    repo: &Repo,
    refname: &str,
    entries: &[ReflogEntry],
) -> Result<(), CliError> {
    let base = if RefName::is_per_worktree(refname) {
        repo.paths().git_dir()
    } else {
        repo.paths().common_dir()
    };
    let path = base.join("logs").join(refname);
    let mut buf = String::new();
    for e in entries {
        let clean_msg = e.message().replace(['\r', '\n'], " ");
        let clean_msg = clean_msg.trim_end();
        if clean_msg.is_empty() {
            buf.push_str(&format!(
                "{} {} {}\n",
                e.old().to_hex(),
                e.new_id().to_hex(),
                e.who().format()
            ));
        } else {
            buf.push_str(&format!(
                "{} {} {}\t{}\n",
                e.old().to_hex(),
                e.new_id().to_hex(),
                e.who().format(),
                clean_msg
            ));
        }
    }
    let mut lock = LockFile::acquire(&path)?;
    lock.write_all(buf.as_bytes())?;
    lock.commit()?;
    let logs_root = base.join("logs");
    let mut cur = path.parent();
    while let Some(dir) = cur {
        adjust_shared_perm(repo.config(), dir)?;
        if dir == logs_root {
            break;
        }
        cur = dir.parent();
    }
    adjust_shared_perm(repo.config(), &path)?;
    Ok(())
}

// ============================================================================
// `git for-each-ref`
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuoteStyle {
    None,
    Shell,
    Perl,
    Python,
    Tcl,
}

#[derive(Clone, Debug)]
struct SortSpec {
    atom: String,
    reverse: bool,
    version_sort: bool,
}

#[derive(Clone, Debug)]
struct RefItem {
    name: String,
    oid: ObjectId,
    symref: Option<String>,
    peeled_hint: Option<ObjectId>,
    is_head: bool,
}

fn cmd_for_each_ref(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut format = "%(objectname) %(objecttype)\t%(refname)".to_string();
    let mut sort_keys: Vec<SortSpec> = Vec::new();
    let mut max_count: Option<usize> = None;
    let mut quote = QuoteStyle::None;
    let mut quote_count = 0usize;
    let mut ignore_case = false;
    let mut omit_empty = false;
    let mut contains: Vec<String> = Vec::new();
    let mut no_contains: Vec<String> = Vec::new();
    let mut merged: Option<String> = None;
    let mut no_merged: Option<String> = None;
    let mut points_at: Vec<String> = Vec::new();
    let mut patterns: Vec<String> = Vec::new();

    let mut i = 0;
    let mut end_opts = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if end_opts {
            patterns.push(args[i].clone());
            i += 1;
            continue;
        }
        match arg {
            "--" => {
                end_opts = true;
                i += 1;
            }
            "-s" | "--shell" => {
                quote = QuoteStyle::Shell;
                quote_count += 1;
                i += 1;
            }
            "-p" | "--perl" => {
                quote = QuoteStyle::Perl;
                quote_count += 1;
                i += 1;
            }
            "--python" => {
                quote = QuoteStyle::Python;
                quote_count += 1;
                i += 1;
            }
            "--tcl" => {
                quote = QuoteStyle::Tcl;
                quote_count += 1;
                i += 1;
            }
            "-i" | "--ignore-case" => {
                ignore_case = true;
                i += 1;
            }
            "--omit-empty" => {
                omit_empty = true;
                i += 1;
            }
            "--format" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--format' requires a value"))?;
                format = v.clone();
                i += 2;
            }
            "--sort" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--sort' requires a value"))?;
                sort_keys.push(parse_sort_spec(v));
                i += 2;
            }
            "--count" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| CliError::usage("option '--count' requires a value"))?;
                max_count = Some(v.parse::<usize>().map_err(|_| {
                    CliError::usage(format!("invalid --count value: {}", v))
                })?);
                i += 2;
            }
            "--contains" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    contains.push(v.clone());
                    i += 2;
                } else {
                    contains.push("HEAD".to_string());
                    i += 1;
                }
            }
            "--no-contains" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    no_contains.push(v.clone());
                    i += 2;
                } else {
                    no_contains.push("HEAD".to_string());
                    i += 1;
                }
            }
            "--merged" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    merged = Some(v.clone());
                    i += 2;
                } else {
                    merged = Some("HEAD".to_string());
                    i += 1;
                }
            }
            "--no-merged" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    no_merged = Some(v.clone());
                    i += 2;
                } else {
                    no_merged = Some("HEAD".to_string());
                    i += 1;
                }
            }
            "--points-at" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    points_at.push(v.clone());
                    i += 2;
                } else {
                    points_at.push("HEAD".to_string());
                    i += 1;
                }
            }
            "--color" => {
                i += 1;
            }
            "-h" | "--help" => {
                println!(
                    "usage: git for-each-ref [<options>] [<pattern>...]\n\
                     \t\t[--count=<n>] [--format=<format>] [--sort=<key>]"
                );
                return Ok(0);
            }
            other if other.starts_with("--format=") => {
                format = other["--format=".len()..].to_string();
                i += 1;
            }
            other if other.starts_with("--sort=") => {
                sort_keys.push(parse_sort_spec(&other["--sort=".len()..]));
                i += 1;
            }
            other if other.starts_with("--count=") => {
                let v = &other["--count=".len()..];
                max_count = Some(v.parse::<usize>().map_err(|_| {
                    CliError::usage(format!("invalid --count value: {}", v))
                })?);
                i += 1;
            }
            other if other.starts_with("--contains=") => {
                contains.push(other["--contains=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--no-contains=") => {
                no_contains.push(other["--no-contains=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--merged=") => {
                merged = Some(other["--merged=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--no-merged=") => {
                no_merged = Some(other["--no-merged=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--points-at=") => {
                points_at.push(other["--points-at=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--color=") => {
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(CliError::usage(format!("unknown option: {}", other)));
            }
            _ => {
                patterns.push(args[i].clone());
                i += 1;
            }
        }
    }

    if quote_count > 1 {
        return Err(CliError::fatal(
            "more than one quoting style specified",
        ));
    }

    let parsed_fmt = parse_ref_format(&format)?;
    let repo = Repo::open(opts)?;

    // Resolve filter commits/objects upfront.
    let contains_oids: Vec<ObjectId> = contains
        .iter()
        .map(|s| resolve_rev(&repo, s).and_then(|o| peel_to_commit(repo.odb(), &o)))
        .collect::<Result<_, _>>()?;
    let no_contains_oids: Vec<ObjectId> = no_contains
        .iter()
        .map(|s| resolve_rev(&repo, s).and_then(|o| peel_to_commit(repo.odb(), &o)))
        .collect::<Result<_, _>>()?;
    let merged_oid: Option<ObjectId> = match merged {
        Some(ref s) => Some(peel_to_commit(repo.odb(), &resolve_rev(&repo, s)?)?),
        None => None,
    };
    let no_merged_oid: Option<ObjectId> = match no_merged {
        Some(ref s) => Some(peel_to_commit(repo.odb(), &resolve_rev(&repo, s)?)?),
        None => None,
    };
    let points_at_oids: Vec<ObjectId> = points_at
        .iter()
        .map(|s| resolve_rev(&repo, s))
        .collect::<Result<_, _>>()?;

    let head_target = match repo.refs().read_head()? {
        Head::Attached { refname, .. } | Head::Unborn { refname } => Some(refname),
        Head::Detached { .. } => None,
    };

    // Collect refs matching patterns, warning on broken/null loose refs instead of aborting.
    let all_refs = list_refs_tolerant(&repo, "refs/")?;
    let mut items: Vec<RefItem> = Vec::new();
    for (name, val, peeled_hint) in all_refs {
        if !patterns.is_empty() && !for_each_ref_matches(&name, &patterns, ignore_case) {
            continue;
        }
        let (oid, symref) = match val {
            RefValue::Direct(o) => {
                if o.is_null() {
                    eprintln!("warning: ignoring broken ref {}", name);
                    continue;
                }
                (o, None)
            }
            RefValue::Symbolic(target) => {
                let Some(resolved) = repo.refs().resolve(&name).ok().flatten() else {
                    eprintln!("warning: ignoring broken ref {}", name);
                    continue;
                };
                if resolved.is_null() {
                    eprintln!("warning: ignoring broken ref {}", name);
                    continue;
                }
                (resolved, Some(target))
            }
        };

        // Apply --points-at filter.
        if !points_at_oids.is_empty() {
            let peeled = peeled_hint.or_else(|| peel_tag_only(repo.odb(), &oid));
            let matched = points_at_oids
                .iter()
                .any(|want| want == &oid || peeled.as_ref() == Some(want));
            if !matched {
                continue;
            }
        }

        // Apply --contains / --no-contains / --merged / --no-merged filters.
        if !contains_oids.is_empty()
            || !no_contains_oids.is_empty()
            || merged_oid.is_some()
            || no_merged_oid.is_some()
        {
            let Ok(ref_commit) = peel_to_commit(repo.odb(), &oid) else {
                continue;
            };
            if !contains_oids.is_empty()
                && !contains_oids
                    .iter()
                    .any(|c| c == &ref_commit || is_ancestor(repo.odb(), c, &ref_commit).unwrap_or(false))
            {
                continue;
            }
            if !no_contains_oids.is_empty()
                && no_contains_oids
                    .iter()
                    .any(|c| c == &ref_commit || is_ancestor(repo.odb(), c, &ref_commit).unwrap_or(false))
            {
                continue;
            }
            if let Some(ref target_c) = merged_oid {
                if target_c != &ref_commit
                    && !is_ancestor(repo.odb(), &ref_commit, target_c).unwrap_or(false)
                {
                    continue;
                }
            }
            if let Some(ref target_c) = no_merged_oid {
                if target_c == &ref_commit
                    || is_ancestor(repo.odb(), &ref_commit, target_c).unwrap_or(false)
                {
                    continue;
                }
            }
        }

        let is_head = head_target.as_deref() == Some(name.as_str());
        items.push(RefItem {
            name,
            oid,
            symref,
            peeled_hint,
            is_head,
        });
    }

    // Sort items. Upstream applies sort keys in reverse order (last `--sort` is primary,
    // with `refname` as final tie-breaker).
    if sort_keys.is_empty() {
        sort_keys.push(SortSpec {
            atom: "refname".to_string(),
            reverse: false,
            version_sort: false,
        });
    }
    let now = current_unix_seconds();
    let mut sort_cache: Vec<(usize, Vec<SortKeyVal>)> = items
        .iter()
        .enumerate()
        .map(|(idx, item)| {
            let keys: Vec<SortKeyVal> = sort_keys
                .iter()
                .rev()
                .map(|sk| eval_sort_key(&repo, item, &sk.atom, now))
                .collect();
            (idx, keys)
        })
        .collect();

    let specs_rev: Vec<&SortSpec> = sort_keys.iter().rev().collect();
    sort_cache.sort_by(|(idx_a, ka), (idx_b, kb)| {
        for ((va, vb), spec) in ka.iter().zip(kb.iter()).zip(specs_rev.iter()) {
            let mut ord = compare_sort_val(va, vb, spec.version_sort, ignore_case);
            if spec.reverse {
                ord = ord.reverse();
            }
            if ord != Ordering::Equal {
                return ord;
            }
        }
        // Final deterministic tie-breaker: refname ascending.
        compare_strings(&items[*idx_a].name, &items[*idx_b].name, ignore_case)
    });

    let mut stdout = io::stdout();
    let mut emitted = 0usize;
    for (idx, _) in sort_cache {
        if let Some(limit) = max_count {
            if emitted >= limit {
                break;
            }
        }
        let item = &items[idx];
        let rendered = eval_ref_format(&repo, item, &parsed_fmt, quote, now)?;
        if omit_empty && rendered.is_empty() {
            continue;
        }
        writeln!(stdout, "{}", rendered)?;
        emitted += 1;
    }

    Ok(0)
}

fn list_refs_tolerant(
    repo: &Repo,
    prefix: &str,
) -> Result<Vec<(String, RefValue, Option<ObjectId>)>, CliError> {
    let mut map: BTreeMap<String, (RefValue, Option<ObjectId>)> = BTreeMap::new();

    // 1. Packed refs first (strictly validated; loose refs override).
    for entry in refs_packed::read_packed_refs_strict(repo)? {
        if entry.name.starts_with(prefix) {
            map.insert(entry.name, (RefValue::Direct(entry.oid), entry.peeled));
        }
    }

    // 2. Loose refs under `<common_dir>/refs` (warn & skip broken files).
    let common_refs = repo.paths().common_dir().join("refs");
    if common_refs.is_dir() {
        walk_loose_refs_tolerant(&common_refs, "refs", prefix, &mut map)?;
    }

    // 3. Per-worktree refs if linked worktree (`refs/bisect`, `refs/worktree`, `refs/rewritten`).
    if repo.paths().git_dir() != repo.paths().common_dir() {
        let wt_refs = repo.paths().git_dir().join("refs");
        if wt_refs.is_dir() {
            walk_loose_refs_tolerant(&wt_refs, "refs", prefix, &mut map)?;
        }
    }

    Ok(map
        .into_iter()
        .map(|(name, (val, peeled))| (name, val, peeled))
        .collect())
}

fn walk_loose_refs_tolerant(
    dir: &Path,
    cur_prefix: &str,
    want_prefix: &str,
    out: &mut BTreeMap<String, (RefValue, Option<ObjectId>)>,
) -> Result<(), CliError> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());
    for ent in entries {
        let fname = ent.file_name().to_string_lossy().into_owned();
        if fname.ends_with(".lock") {
            continue;
        }
        let full_name = format!("{}/{}", cur_prefix, fname);
        let path = ent.path();
        if path.is_dir() {
            walk_loose_refs_tolerant(&path, &full_name, want_prefix, out)?;
        } else if path.is_file() && full_name.starts_with(want_prefix) {
            let Ok(bytes) = fs::read(&path) else {
                eprintln!("warning: ignoring broken ref {}", full_name);
                out.remove(&full_name);
                continue;
            };
            let text = String::from_utf8_lossy(&bytes);
            let trimmed = text.trim();
            if let Some(sym) = trimmed.strip_prefix("ref:") {
                let target = sym.trim();
                if target.is_empty() {
                    eprintln!("warning: ignoring broken ref {}", full_name);
                    out.remove(&full_name);
                } else {
                    out.insert(full_name, (RefValue::Symbolic(target.to_string()), None));
                }
            } else if trimmed.len() == 40 {
                if let Ok(oid) = ObjectId::from_hex(trimmed) {
                    out.insert(full_name, (RefValue::Direct(oid), None));
                } else {
                    eprintln!("warning: ignoring broken ref {}", full_name);
                    out.remove(&full_name);
                }
            } else {
                eprintln!("warning: ignoring broken ref {}", full_name);
                out.remove(&full_name);
            }
        }
    }
    Ok(())
}

fn parse_sort_spec(raw: &str) -> SortSpec {
    let (reverse, rest) = match raw.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, raw),
    };
    let (version_sort, atom) = if let Some(r) = rest.strip_prefix("version:") {
        (true, r.to_string())
    } else if let Some(r) = rest.strip_prefix("v:") {
        (true, r.to_string())
    } else {
        (false, rest.to_string())
    };
    SortSpec {
        atom,
        reverse,
        version_sort,
    }
}

fn for_each_ref_matches(refname: &str, patterns: &[String], ignore_case: bool) -> bool {
    let has_glob = |s: &str| s.bytes().any(|b| matches!(b, b'*' | b'?' | b'['));
    for pat in patterns {
        let pat_clean = pat.trim_end_matches('/');
        if pat_clean.is_empty() {
            return true;
        }
        if has_glob(pat_clean) {
            if ref_glob_match(pat_clean, refname, ignore_case) {
                return true;
            }
        } else if ignore_case {
            let rn_l = refname.to_ascii_lowercase();
            let p_l = pat_clean.to_ascii_lowercase();
            if rn_l == p_l
                || (rn_l.starts_with(&p_l) && rn_l.as_bytes().get(p_l.len()) == Some(&b'/'))
            {
                return true;
            }
        } else if refname == pat_clean
            || (refname.starts_with(pat_clean)
                && refname.as_bytes().get(pat_clean.len()) == Some(&b'/'))
        {
            return true;
        }
    }
    false
}

/// Simple glob matcher for `for-each-ref` patterns (`*`, `?`, `[...]`, where `*` matches
/// non-`/` characters except trailing `*` or `**` matching across `/`).
fn ref_glob_match(pat: &str, text: &str, ignore_case: bool) -> bool {
    let p_str = if ignore_case {
        pat.to_ascii_lowercase()
    } else {
        pat.to_string()
    };
    let t_str = if ignore_case {
        text.to_ascii_lowercase()
    } else {
        text.to_string()
    };
    let p = p_str.as_bytes();
    let t = t_str.as_bytes();
    glob_rec(p, t)
}

fn glob_rec(p: &[u8], t: &[u8]) -> bool {
    let mut pi = 0;
    let mut ti = 0;
    while pi < p.len() {
        match p[pi] {
            b'*' => {
                let double = pi + 1 < p.len() && p[pi + 1] == b'*';
                let next_pi = if double { pi + 2 } else { pi + 1 };
                // Match 0 or more chars (Git's for-each-ref fnmatch without FNM_PATHNAME allows `*` across `/`).
                for k in ti..=t.len() {
                    if glob_rec(&p[next_pi..], &t[k..]) {
                        return true;
                    }
                }
                return false;
            }
            b'?' => {
                if ti >= t.len() {
                    return false;
                }
                pi += 1;
                ti += 1;
            }
            b'[' => {
                if ti >= t.len() {
                    return false;
                }
                if let Some(close) = p[pi + 1..].iter().position(|&b| b == b']') {
                    let class = &p[pi + 1..pi + 1 + close];
                    let neg = class.first() == Some(&b'!') || class.first() == Some(&b'^');
                    let body = if neg { &class[1..] } else { class };
                    let ch = t[ti];
                    let mut hit = false;
                    let mut ci = 0;
                    while ci < body.len() {
                        if ci + 2 < body.len() && body[ci + 1] == b'-' {
                            if ch >= body[ci] && ch <= body[ci + 2] {
                                hit = true;
                            }
                            ci += 3;
                        } else {
                            if ch == body[ci] {
                                hit = true;
                            }
                            ci += 1;
                        }
                    }
                    if hit == neg {
                        return false;
                    }
                    pi += close + 2;
                    ti += 1;
                } else {
                    if t[ti] != b'[' {
                        return false;
                    }
                    pi += 1;
                    ti += 1;
                }
            }
            b => {
                if ti >= t.len() || t[ti] != b {
                    return false;
                }
                pi += 1;
                ti += 1;
            }
        }
    }
    ti == t.len()
}

// ----------------------------------------------------------------------------
// Format AST & Evaluator
// ----------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum FmtNode {
    Literal(String),
    Atom(String),
    If {
        cond_atom: String,
        cond_mode: IfCondMode,
        then_branch: Vec<FmtNode>,
        else_branch: Vec<FmtNode>,
    },
    Align {
        width: usize,
        position: AlignPos,
        body: Vec<FmtNode>,
    },
}

#[derive(Clone, Debug)]
enum IfCondMode {
    NonEmpty,
    Equals(String),
    NotEquals(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AlignPos {
    Left,
    Middle,
    Right,
}

#[derive(Clone, Debug)]
enum RawFmtToken {
    Literal(String),
    Atom(String),
}

fn tokenize_ref_format(fmt: &str) -> Result<Vec<RawFmtToken>, CliError> {
    let mut tokens = Vec::new();
    let bytes = fmt.as_bytes();
    let mut lit = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            lit.push(bytes[i]);
            i += 1;
            continue;
        }
        if i + 1 >= bytes.len() {
            lit.push(b'%');
            break;
        }
        match bytes[i + 1] {
            b'%' => {
                lit.push(b'%');
                i += 2;
            }
            b'(' => {
                if !lit.is_empty() {
                    tokens.push(RawFmtToken::Literal(
                        String::from_utf8_lossy(&lit).into_owned(),
                    ));
                    lit.clear();
                }
                let start = i + 2;
                let Some(rel_end) = bytes[start..].iter().position(|&b| b == b')') else {
                    return Err(CliError::fatal(format!(
                        "malformed format string: missing ')' in '{}'",
                        fmt
                    )));
                };
                let atom = String::from_utf8_lossy(&bytes[start..start + rel_end]).into_owned();
                tokens.push(RawFmtToken::Atom(atom));
                i = start + rel_end + 1;
            }
            h1 if h1.is_ascii_hexdigit() && i + 2 < bytes.len() && bytes[i + 2].is_ascii_hexdigit() => {
                let hex = &fmt[i + 1..i + 3];
                if let Ok(byte) = u8::from_str_radix(hex, 16) {
                    lit.push(byte);
                    i += 3;
                } else {
                    lit.push(b'%');
                    i += 1;
                }
            }
            _ => {
                lit.push(b'%');
                i += 1;
            }
        }
    }

    if !lit.is_empty() {
        tokens.push(RawFmtToken::Literal(
            String::from_utf8_lossy(&lit).into_owned(),
        ));
    }
    Ok(tokens)
}

fn parse_ref_format(fmt: &str) -> Result<Vec<FmtNode>, CliError> {
    let tokens = tokenize_ref_format(fmt)?;
    let mut idx = 0;
    let nodes = parse_fmt_block(&tokens, &mut idx, false)?;
    if idx < tokens.len() {
        return Err(CliError::fatal("format: unexpected %(end) or %(else)"));
    }
    Ok(nodes)
}

fn parse_fmt_block(
    tokens: &[RawFmtToken],
    idx: &mut usize,
    stop_at_control: bool,
) -> Result<Vec<FmtNode>, CliError> {
    let mut out = Vec::new();
    while *idx < tokens.len() {
        match &tokens[*idx] {
            RawFmtToken::Literal(s) => {
                out.push(FmtNode::Literal(s.clone()));
                *idx += 1;
            }
            RawFmtToken::Atom(atom) => {
                if atom == "end" || atom == "then" || atom == "else" {
                    if stop_at_control {
                        return Ok(out);
                    }
                    return Err(CliError::fatal(format!(
                        "format: %({}) atom used without a %(if) or %(align) atom",
                        atom
                    )));
                }
                if atom == "if" || atom.starts_with("if:") {
                    let cond_mode = if atom == "if" {
                        IfCondMode::NonEmpty
                    } else if let Some(eq) = atom.strip_prefix("if:equals=") {
                        IfCondMode::Equals(eq.to_string())
                    } else if let Some(neq) = atom.strip_prefix("if:notequals=") {
                        IfCondMode::NotEquals(neq.to_string())
                    } else {
                        return Err(CliError::fatal(format!(
                            "unrecognized %(if) argument: {}",
                            atom
                        )));
                    };
                    *idx += 1;
                    // Collect condition expression until `%(then)`.
                    let cond_nodes = parse_fmt_block(tokens, idx, true)?;
                    if !matches!(tokens.get(*idx), Some(RawFmtToken::Atom(a)) if a == "then") {
                        return Err(CliError::fatal(
                            "format: %(if) atom missing %(then)",
                        ));
                    }
                    *idx += 1;
                    let then_branch = parse_fmt_block(tokens, idx, true)?;
                    let else_branch =
                        if matches!(tokens.get(*idx), Some(RawFmtToken::Atom(a)) if a == "else") {
                            *idx += 1;
                            parse_fmt_block(tokens, idx, true)?
                        } else {
                            Vec::new()
                        };
                    if !matches!(tokens.get(*idx), Some(RawFmtToken::Atom(a)) if a == "end") {
                        return Err(CliError::fatal(
                            "format: %(if) atom missing %(end)",
                        ));
                    }
                    *idx += 1;
                    let cond_atom = cond_nodes_to_string(&cond_nodes);
                    out.push(FmtNode::If {
                        cond_atom,
                        cond_mode,
                        then_branch,
                        else_branch,
                    });
                } else if let Some(spec) = atom.strip_prefix("align:") {
                    let (width, position) = parse_align_spec(spec)?;
                    *idx += 1;
                    let body = parse_fmt_block(tokens, idx, true)?;
                    if !matches!(tokens.get(*idx), Some(RawFmtToken::Atom(a)) if a == "end") {
                        return Err(CliError::fatal(
                            "format: %(align) atom missing %(end)",
                        ));
                    }
                    *idx += 1;
                    out.push(FmtNode::Align {
                        width,
                        position,
                        body,
                    });
                } else {
                    out.push(FmtNode::Atom(atom.clone()));
                    *idx += 1;
                }
            }
        }
    }
    Ok(out)
}

fn cond_nodes_to_string(nodes: &[FmtNode]) -> String {
    let mut s = String::new();
    for n in nodes {
        match n {
            FmtNode::Literal(l) => s.push_str(l),
            FmtNode::Atom(a) => {
                s.push_str("%(");
                s.push_str(a);
                s.push(')');
            }
            _ => {}
        }
    }
    s
}

fn parse_align_spec(spec: &str) -> Result<(usize, AlignPos), CliError> {
    let mut width: Option<usize> = None;
    let mut pos = AlignPos::Left;
    for part in spec.split(',') {
        if let Some(w) = part.strip_prefix("width=") {
            width = Some(w.parse::<usize>().map_err(|_| {
                CliError::fatal(format!("positive width expected with align: {}", spec))
            })?);
        } else if let Some(p) = part.strip_prefix("position=") {
            pos = parse_align_pos(p)?;
        } else if let Ok(w) = part.parse::<usize>() {
            width = Some(w);
        } else {
            pos = parse_align_pos(part)?;
        }
    }
    let w = width.ok_or_else(|| {
        CliError::fatal(format!("positive width expected with align: {}", spec))
    })?;
    Ok((w, pos))
}

fn parse_align_pos(s: &str) -> Result<AlignPos, CliError> {
    match s {
        "left" => Ok(AlignPos::Left),
        "middle" => Ok(AlignPos::Middle),
        "right" => Ok(AlignPos::Right),
        other => Err(CliError::fatal(format!(
            "improper format entered align:{}",
            other
        ))),
    }
}

fn eval_ref_format(
    repo: &Repo,
    item: &RefItem,
    nodes: &[FmtNode],
    quote: QuoteStyle,
    now: i64,
) -> Result<String, CliError> {
    let mut out = String::new();
    for node in nodes {
        match node {
            FmtNode::Literal(s) => out.push_str(s),
            FmtNode::Atom(atom) => {
                let raw = eval_atom(repo, item, atom, now)?;
                out.push_str(&quote_atom_value(&raw, quote));
            }
            FmtNode::If {
                cond_atom,
                cond_mode,
                then_branch,
                else_branch,
            } => {
                let cond_parsed = parse_ref_format(cond_atom)?;
                let val = eval_ref_format(repo, item, &cond_parsed, QuoteStyle::None, now)?;
                let matched = match cond_mode {
                    IfCondMode::NonEmpty => !val.trim().is_empty(),
                    IfCondMode::Equals(expected) => val == *expected,
                    IfCondMode::NotEquals(expected) => val != *expected,
                };
                let branch = if matched { then_branch } else { else_branch };
                out.push_str(&eval_ref_format(repo, item, branch, quote, now)?);
            }
            FmtNode::Align {
                width,
                position,
                body,
            } => {
                let inner = eval_ref_format(repo, item, body, QuoteStyle::None, now)?;
                let aligned = apply_alignment(&inner, *width, *position);
                out.push_str(&quote_atom_value(&aligned, quote));
            }
        }
    }
    Ok(out)
}

fn apply_alignment(s: &str, width: usize, pos: AlignPos) -> String {
    let len = s.chars().count();
    if len >= width {
        return s.to_string();
    }
    let pad = width - len;
    match pos {
        AlignPos::Left => format!("{}{}", s, " ".repeat(pad)),
        AlignPos::Right => format!("{}{}", " ".repeat(pad), s),
        AlignPos::Middle => {
            let left = pad / 2;
            let right = pad - left;
            format!("{}{}{}", " ".repeat(left), s, " ".repeat(right))
        }
    }
}

fn quote_atom_value(val: &str, quote: QuoteStyle) -> String {
    match quote {
        QuoteStyle::None => val.to_string(),
        QuoteStyle::Shell => {
            let mut out = String::with_capacity(val.len() + 2);
            out.push('\'');
            for ch in val.chars() {
                if ch == '\'' {
                    out.push_str("'\\''");
                } else {
                    out.push(ch);
                }
            }
            out.push('\'');
            out
        }
        QuoteStyle::Perl => {
            let mut out = String::with_capacity(val.len() + 2);
            out.push('\'');
            for ch in val.chars() {
                match ch {
                    '\\' => out.push_str("\\\\"),
                    '\'' => out.push_str("\\'"),
                    other => out.push(other),
                }
            }
            out.push('\'');
            out
        }
        QuoteStyle::Python => {
            let mut out = String::with_capacity(val.len() + 2);
            out.push('\'');
            for b in val.bytes() {
                match b {
                    b'\\' => out.push_str("\\\\"),
                    b'\'' => out.push_str("\\'"),
                    b'\n' => out.push_str("\\n"),
                    b'\r' => out.push_str("\\r"),
                    b'\t' => out.push_str("\\t"),
                    c if c < 0x20 || c >= 0x7f => out.push_str(&format!("\\x{:02x}", c)),
                    c => out.push(c as char),
                }
            }
            out.push('\'');
            out
        }
        QuoteStyle::Tcl => {
            let mut out = String::with_capacity(val.len() + 2);
            out.push('"');
            for b in val.bytes() {
                match b {
                    b'\\' => out.push_str("\\\\"),
                    b'"' => out.push_str("\\\""),
                    b'$' => out.push_str("\\$"),
                    b'[' => out.push_str("\\["),
                    b']' => out.push_str("\\]"),
                    b'\n' => out.push_str("\\n"),
                    b'\r' => out.push_str("\\r"),
                    b'\t' => out.push_str("\\t"),
                    c if c < 0x20 || c >= 0x7f => out.push_str(&format!("\\{:03o}", c)),
                    c => out.push(c as char),
                }
            }
            out.push('"');
            out
        }
    }
}

fn eval_atom(repo: &Repo, item: &RefItem, raw_atom: &str, now: i64) -> Result<String, CliError> {
    let (deref, atom_body) = match raw_atom.strip_prefix('*') {
        Some(rest) => (true, rest),
        None => (false, raw_atom),
    };
    let (name, modifier) = match atom_body.split_once(':') {
        Some((n, m)) => (n, Some(m)),
        None => (atom_body, None),
    };

    // Ref-level atoms (not affected by object deref).
    match name {
        "refname" => return Ok(apply_refname_modifier(&item.name, modifier)),
        "symref" => {
            return Ok(match item.symref {
                Some(ref s) => apply_refname_modifier(s, modifier),
                None => String::new(),
            });
        }
        "HEAD" => return Ok(if item.is_head { "*" } else { " " }.to_string()),
        "flag" => return Ok(String::new()),
        "upstream" => return Ok(eval_tracking_atom(repo, &item.name, false, modifier)),
        "push" => return Ok(eval_tracking_atom(repo, &item.name, true, modifier)),
        "color" => {
            let spec = modifier.unwrap_or("reset");
            return eval_color_atom(spec);
        }
        _ => {}
    }

    // Object-level atoms: if `deref` (`*`), only produce values when the ref points to an
    // annotated tag (matching Git's `%(*...)` semantics!).
    let target_oid = if deref {
        let Some(peeled) = item
            .peeled_hint
            .or_else(|| peel_tag_only(repo.odb(), &item.oid))
        else {
            return Ok(String::new());
        };
        peeled
    } else {
        item.oid
    };

    match name {
        "objectname" => {
            return Ok(format_oid_modifier(repo, &target_oid, modifier));
        }
        "objecttype" => {
            let (kind, _) = repo.odb().read_header(&target_oid)?.ok_or_else(|| {
                CliError::fatal(format!("missing object {} for {}", target_oid, item.name))
            })?;
            return Ok(kind.as_str().to_string());
        }
        "objectsize" => {
            let (_, size) = repo.odb().read_header(&target_oid)?.ok_or_else(|| {
                CliError::fatal(format!("missing object {} for {}", target_oid, item.name))
            })?;
            return Ok(size.to_string());
        }
        "deltabase" => {
            return Ok(ObjectId::null().to_hex());
        }
        "raw" => {
            let obj = repo.odb().read(&target_oid)?.ok_or_else(|| {
                CliError::fatal(format!("missing object {} for {}", target_oid, item.name))
            })?;
            if modifier == Some("size") {
                return Ok(obj.data().len().to_string());
            }
            return Ok(String::from_utf8_lossy(obj.data()).into_owned());
        }
        _ => {}
    }

    // Read full object for commit/tag metadata atoms.
    let Some(obj) = repo.odb().read(&target_oid)? else {
        return Ok(String::new());
    };

    match obj.kind() {
        ObjectKind::Commit => {
            let commit = Commit::parse(obj.data())?;
            eval_commit_atom(repo, &commit, name, modifier, now)
        }
        ObjectKind::Tag => {
            let tag = Tag::parse(obj.data())?;
            eval_tag_atom(repo, &tag, name, modifier, now)
        }
        ObjectKind::Tree | ObjectKind::Blob => Ok(String::new()),
    }
}

fn format_oid_modifier(repo: &Repo, oid: &ObjectId, modifier: Option<&str>) -> String {
    match modifier {
        None => oid.to_hex(),
        Some("short") => abbrev_oid(repo.odb(), repo.config(), oid, None),
        Some(m) if m.starts_with("short=") => {
            let n = m["short=".len()..].parse::<usize>().ok();
            abbrev_oid(repo.odb(), repo.config(), oid, n)
        }
        _ => oid.to_hex(),
    }
}

fn apply_refname_modifier(refname: &str, modifier: Option<&str>) -> String {
    let Some(m) = modifier else {
        return refname.to_string();
    };
    if m == "short" {
        return shorten_refname(refname).to_string();
    }
    if let Some(n_str) = m.strip_prefix("strip=").or_else(|| m.strip_prefix("lstrip=")) {
        if let Ok(n) = n_str.parse::<isize>() {
            let parts: Vec<&str> = refname.split('/').collect();
            if n >= 0 {
                let skip = (n as usize).min(parts.len());
                return parts[skip..].join("/");
            } else {
                let keep = (-n) as usize;
                let skip = parts.len().saturating_sub(keep);
                return parts[skip..].join("/");
            }
        }
    }
    if let Some(n_str) = m.strip_prefix("rstrip=") {
        if let Ok(n) = n_str.parse::<isize>() {
            let parts: Vec<&str> = refname.split('/').collect();
            if n >= 0 {
                let take = parts.len().saturating_sub(n as usize);
                return parts[..take].join("/");
            } else {
                let take = ((-n) as usize).min(parts.len());
                return parts[..take].join("/");
            }
        }
    }
    refname.to_string()
}

fn eval_tracking_atom(repo: &Repo, refname: &str, is_push: bool, modifier: Option<&str>) -> String {
    let Some(branch) = refname.strip_prefix("refs/heads/") else {
        return String::new();
    };
    let remote_name = if is_push {
        repo.config()
            .get(&format!("branch.{}.pushremote", branch))
            .or_else(|| repo.config().get("remote.pushdefault"))
            .or_else(|| repo.config().get(&format!("branch.{}.remote", branch)))
    } else {
        repo.config().get(&format!("branch.{}.remote", branch))
    };
    let Some(remote) = remote_name else {
        return String::new();
    };

    let merge_ref = repo
        .config()
        .get(&format!("branch.{}.merge", branch))
        .unwrap_or_else(|| format!("refs/heads/{}", branch));
    let remote_short = merge_ref.strip_prefix("refs/heads/").unwrap_or(&merge_ref);
    let tracking_ref = if remote == "." {
        merge_ref.clone()
    } else {
        format!("refs/remotes/{}/{}", remote, remote_short)
    };

    match modifier {
        None => tracking_ref,
        Some("remotename") => remote,
        Some("remoteref") => merge_ref,
        Some("track") | Some("track,nobracket") | Some("trackshort") => {
            let nobracket = modifier == Some("track,nobracket");
            let short_mode = modifier == Some("trackshort");
            let local_oid = repo.refs().resolve(refname).ok().flatten();
            let remote_oid = repo.refs().resolve(&tracking_ref).ok().flatten();
            let (Some(lo), Some(ro)) = (local_oid, remote_oid) else {
                return if short_mode {
                    String::new()
                } else if nobracket {
                    "gone".to_string()
                } else {
                    "[gone]".to_string()
                };
            };
            let (ahead, behind) = count_ahead_behind(repo.odb(), &lo, &ro);
            if short_mode {
                return match (ahead, behind) {
                    (0, 0) => "=".to_string(),
                    (_, 0) => ">".to_string(),
                    (0, _) => "<".to_string(),
                    (_, _) => "<>".to_string(),
                };
            }
            let text = match (ahead, behind) {
                (0, 0) => return String::new(),
                (a, 0) => format!("ahead {}", a),
                (0, b) => format!("behind {}", b),
                (a, b) => format!("ahead {}, behind {}", a, b),
            };
            if nobracket {
                text
            } else {
                format!("[{}]", text)
            }
        }
        other => apply_refname_modifier(&tracking_ref, other),
    }
}

fn count_ahead_behind(odb: &Odb, local: &ObjectId, remote: &ObjectId) -> (usize, usize) {
    if local == remote {
        return (0, 0);
    }
    let Ok(lc) = peel_to_commit(odb, local) else {
        return (0, 0);
    };
    let Ok(rc) = peel_to_commit(odb, remote) else {
        return (0, 0);
    };
    let mut w_ahead = RevWalk::new(odb);
    let _ = w_ahead.push(lc);
    let _ = w_ahead.hide(rc);
    let ahead = w_ahead.collect_all().map(|v| v.len()).unwrap_or(0);

    let mut w_behind = RevWalk::new(odb);
    let _ = w_behind.push(rc);
    let _ = w_behind.hide(lc);
    let behind = w_behind.collect_all().map(|v| v.len()).unwrap_or(0);

    (ahead, behind)
}

fn eval_commit_atom(
    repo: &Repo,
    commit: &Commit,
    name: &str,
    modifier: Option<&str>,
    now: i64,
) -> Result<String, CliError> {
    match name {
        "tree" => Ok(format_oid_modifier(repo, commit.tree(), modifier)),
        "parent" => {
            let parts: Vec<String> = commit
                .parents()
                .iter()
                .map(|p| format_oid_modifier(repo, p, modifier))
                .collect();
            Ok(parts.join(" "))
        }
        "numparent" => Ok(commit.parents().len().to_string()),
        "author" => Ok(commit.author().format()),
        "authorname" => Ok(commit.author().name().to_string()),
        "authoremail" => Ok(format_email_modifier(commit.author().email(), modifier)),
        "authordate" => format_date_modifier(commit.author().when(), modifier, now),
        "committer" | "creator" => Ok(commit.committer().format()),
        "committername" => Ok(commit.committer().name().to_string()),
        "committeremail" => Ok(format_email_modifier(commit.committer().email(), modifier)),
        "committerdate" | "creatordate" => {
            format_date_modifier(commit.committer().when(), modifier, now)
        }
        "subject" => Ok(extract_subject(commit.message_bytes(), modifier)),
        "body" => Ok(extract_body(commit.message_bytes())),
        "contents" => Ok(extract_contents(commit.message_bytes(), modifier)),
        "trailers" => Ok(extract_trailers(commit.message_bytes(), modifier)),
        _ => Ok(String::new()),
    }
}

fn eval_tag_atom(
    repo: &Repo,
    tag: &Tag,
    name: &str,
    modifier: Option<&str>,
    now: i64,
) -> Result<String, CliError> {
    match name {
        "object" => Ok(format_oid_modifier(repo, tag.object(), modifier)),
        "type" => Ok(tag.target_kind().as_str().to_string()),
        "tag" => Ok(String::from_utf8_lossy(tag.name_bytes()).into_owned()),
        "tagger" | "creator" => Ok(tag.tagger().map(Signature::format).unwrap_or_default()),
        "taggername" => Ok(tag
            .tagger()
            .map(|s| s.name().to_string())
            .unwrap_or_default()),
        "taggeremail" => Ok(tag
            .tagger()
            .map(|s| format_email_modifier(s.email(), modifier))
            .unwrap_or_default()),
        "taggerdate" | "creatordate" => match tag.tagger() {
            Some(sig) => format_date_modifier(sig.when(), modifier, now),
            None => Ok(String::new()),
        },
        "subject" => Ok(extract_subject(tag.message_bytes(), modifier)),
        "body" => Ok(extract_body(tag.message_bytes())),
        "contents" => Ok(extract_contents(tag.message_bytes(), modifier)),
        "trailers" => Ok(extract_trailers(tag.message_bytes(), modifier)),
        _ => Ok(String::new()),
    }
}

fn format_email_modifier(email: &str, modifier: Option<&str>) -> String {
    match modifier {
        Some("trim") => email.to_string(),
        Some("localpart") => email.split('@').next().unwrap_or(email).to_string(),
        _ => format!("<{}>", email),
    }
}

fn format_date_modifier(
    ts: &Timestamp,
    modifier: Option<&str>,
    now: i64,
) -> Result<String, CliError> {
    let fmt = modifier.unwrap_or("default");
    format_timestamp(ts, fmt, Some(now)).map_err(CliError::from)
}

fn split_subject_and_body(msg_bytes: &[u8]) -> (String, String) {
    let msg = String::from_utf8_lossy(msg_bytes);
    let trimmed = msg.trim_start_matches('\n');
    if let Some(idx) = trimmed.find("\n\n") {
        let subj = trimmed[..idx]
            .lines()
            .map(str::trim_end)
            .collect::<Vec<_>>()
            .join(" ");
        let body = trimmed[idx + 2..].trim_start_matches('\n').to_string();
        (subj, body)
    } else {
        let subj = trimmed
            .lines()
            .map(str::trim_end)
            .collect::<Vec<_>>()
            .join(" ");
        (subj, String::new())
    }
}

fn extract_subject(msg_bytes: &[u8], modifier: Option<&str>) -> String {
    let (subj, _) = split_subject_and_body(msg_bytes);
    if modifier == Some("sanitize") {
        let mut out = String::new();
        let mut prev_dash = false;
        for ch in subj.chars() {
            if ch.is_ascii_alphanumeric() || ch == '.' {
                out.push(ch);
                prev_dash = false;
            } else if !prev_dash && !out.is_empty() {
                out.push('-');
                prev_dash = true;
            }
        }
        out.trim_matches(['-', '.']).to_string()
    } else {
        subj
    }
}

fn extract_body(msg_bytes: &[u8]) -> String {
    let (_, body) = split_subject_and_body(msg_bytes);
    body
}

fn extract_contents(msg_bytes: &[u8], modifier: Option<&str>) -> String {
    match modifier {
        None => String::from_utf8_lossy(msg_bytes).into_owned(),
        Some("subject") => extract_subject(msg_bytes, None),
        Some("body") => extract_body(msg_bytes),
        Some("size") => msg_bytes.len().to_string(),
        Some("signature") => {
            let msg = String::from_utf8_lossy(msg_bytes);
            if let Some(pos) = msg.find("-----BEGIN PGP SIGNATURE-----") {
                msg[pos..].to_string()
            } else {
                String::new()
            }
        }
        Some(m) if m.starts_with("lines=") => {
            let n = m["lines=".len()..].parse::<usize>().unwrap_or(0);
            let msg = String::from_utf8_lossy(msg_bytes);
            msg.lines().take(n).collect::<Vec<_>>().join("\n")
        }
        _ => String::from_utf8_lossy(msg_bytes).into_owned(),
    }
}

fn extract_trailers(msg_bytes: &[u8], modifier: Option<&str>) -> String {
    let msg = String::from_utf8_lossy(msg_bytes);
    let mut only = false;
    let mut value_only = false;
    let mut filter_key: Option<String> = None;
    let mut sep = "\n".to_string();
    if let Some(m) = modifier {
        for part in m.split(',') {
            if part == "only" || part == "only=true" {
                only = true;
            } else if part == "valueonly" || part == "valueonly=true" {
                value_only = true;
            } else if let Some(k) = part.strip_prefix("key=") {
                filter_key = Some(k.trim_end_matches(':').to_ascii_lowercase());
            } else if let Some(s) = part.strip_prefix("separator=") {
                sep = s.to_string();
            }
        }
    }
    let _ = only;
    // Extract trailers from the last paragraph of the message.
    let trimmed = msg.trim_end();
    let last_para = trimmed.rsplit("\n\n").next().unwrap_or(trimmed);
    let mut lines = Vec::new();
    for line in last_para.lines() {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let k_trim = k.trim();
        if k_trim.is_empty()
            || !k_trim
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            continue;
        }
        if let Some(ref fk) = filter_key {
            if k_trim.to_ascii_lowercase() != *fk {
                continue;
            }
        }
        if value_only {
            lines.push(v.trim().to_string());
        } else {
            lines.push(format!("{}: {}", k_trim, v.trim()));
        }
    }
    if lines.is_empty() {
        String::new()
    } else if sep == "\n" {
        format!("{}\n", lines.join("\n"))
    } else {
        lines.join(&sep)
    }
}

fn eval_color_atom(spec: &str) -> Result<String, CliError> {
    if spec == "reset" {
        return Ok("\x1b[m".to_string());
    }
    // Reuse simple ANSI mapping for common for-each-ref color names.
    let code = match spec.to_ascii_lowercase().as_str() {
        "black" => "30",
        "red" => "31",
        "green" => "32",
        "yellow" => "33",
        "blue" => "34",
        "magenta" => "35",
        "cyan" => "36",
        "white" => "37",
        "bold" => "1",
        "bold red" => "1;31",
        "bold green" => "1;32",
        "bold yellow" => "1;33",
        "bold blue" => "1;34",
        "bold cyan" => "1;36",
        _ => return Ok(String::new()),
    };
    Ok(format!("\x1b[{}m", code))
}

// ----------------------------------------------------------------------------
// Sorting helpers (`for-each-ref --sort`)
// ----------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum SortKeyVal {
    Num(i64),
    Str(String),
}

fn eval_sort_key(repo: &Repo, item: &RefItem, atom: &str, now: i64) -> SortKeyVal {
    let base_atom = atom.strip_prefix('*').unwrap_or(atom);
    let base_name = base_atom.split(':').next().unwrap_or(base_atom);
    match base_name {
        "authordate" | "committerdate" | "taggerdate" | "creatordate" => {
            let unix_atom = format!("{}:unix", base_atom.split(':').next().unwrap_or(base_atom));
            let full = if atom.starts_with('*') {
                format!("*{}", unix_atom)
            } else {
                unix_atom
            };
            let s = eval_atom(repo, item, &full, now).unwrap_or_default();
            SortKeyVal::Num(s.parse::<i64>().unwrap_or(0))
        }
        "objectsize" | "numparent" => {
            let s = eval_atom(repo, item, atom, now).unwrap_or_default();
            SortKeyVal::Num(s.parse::<i64>().unwrap_or(0))
        }
        _ => {
            let s = eval_atom(repo, item, atom, now).unwrap_or_default();
            SortKeyVal::Str(s)
        }
    }
}

fn compare_sort_val(
    a: &SortKeyVal,
    b: &SortKeyVal,
    version_sort: bool,
    ignore_case: bool,
) -> Ordering {
    match (a, b) {
        (SortKeyVal::Num(na), SortKeyVal::Num(nb)) => na.cmp(nb),
        (SortKeyVal::Str(sa), SortKeyVal::Str(sb)) => {
            if version_sort {
                version_cmp(sa, sb, ignore_case)
            } else {
                compare_strings(sa, sb, ignore_case)
            }
        }
        (SortKeyVal::Num(_), SortKeyVal::Str(_)) => Ordering::Less,
        (SortKeyVal::Str(_), SortKeyVal::Num(_)) => Ordering::Greater,
    }
}

fn compare_strings(a: &str, b: &str, ignore_case: bool) -> Ordering {
    if ignore_case {
        a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase())
    } else {
        a.cmp(b)
    }
}

/// Version comparison matching Git's `versioncmp` (numeric runs compared numerically).
fn version_cmp(a: &str, b: &str, ignore_case: bool) -> Ordering {
    let ab = if ignore_case {
        a.to_ascii_lowercase().into_bytes()
    } else {
        a.as_bytes().to_vec()
    };
    let bb = if ignore_case {
        b.to_ascii_lowercase().into_bytes()
    } else {
        b.as_bytes().to_vec()
    };
    let mut i = 0;
    let mut j = 0;
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let i0 = i;
            let j0 = j;
            while i < ab.len() && ab[i] == b'0' {
                i += 1;
            }
            while j < bb.len() && bb[j] == b'0' {
                j += 1;
            }
            let i1 = i;
            let j1 = j;
            while i < ab.len() && ab[i].is_ascii_digit() {
                i += 1;
            }
            while j < bb.len() && bb[j].is_ascii_digit() {
                j += 1;
            }
            let na = &ab[i1..i];
            let nb = &bb[j1..j];
            let ord = na.len().cmp(&nb.len()).then_with(|| na.cmp(nb));
            if ord != Ordering::Equal {
                return ord;
            }
            // Equal numeric values: fewer leading zeros sorts first, or compare raw length.
            let lz_ord = (i1 - i0).cmp(&(j1 - j0));
            if lz_ord != Ordering::Equal {
                return lz_ord;
            }
        } else {
            let ord = ab[i].cmp(&bb[j]);
            if ord != Ordering::Equal {
                return ord;
            }
            i += 1;
            j += 1;
        }
    }
    ab.len().cmp(&bb.len())
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::Tree;
    use std::env;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| x.to_string()).collect()
    }

    fn make_repo_with_commits(tag: &str) -> (TempDir, ObjectId, ObjectId, ObjectId) {
        let n = TEST_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let root = env::temp_dir().join(format!(
            "rgit-refs-cmd-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&root);
        let init_opts = GlobalOpts::default();
        crate::cmd::setup::run(
            &init_opts,
            "init",
            &s(&["-q", "--template=", "-b", "main", root.to_str().unwrap()]),
        )
        .expect("init");

        let opts = GlobalOpts {
            git_dir: Some(root.join(".git")),
            work_tree: Some(root.clone()),
            ..GlobalOpts::default()
        };
        let repo = Repo::open(&opts).expect("open");

        let tree = Tree::new();
        let tree_oid = repo
            .odb()
            .write(ObjectKind::Tree, &tree.serialize())
            .expect("tree");

        let sig1 = Signature::new("Alice", "alice@example.com", Timestamp::new(1_700_000_000, 0));
        let c1 = Commit::new(tree_oid, vec![], sig1.clone(), sig1, vec![], "first commit\n");
        let c1_oid = repo
            .odb()
            .write(ObjectKind::Commit, &c1.serialize())
            .expect("c1");

        let sig2 = Signature::new("Bob", "bob@example.com", Timestamp::new(1_700_000_100, 0));
        let c2 = Commit::new(
            tree_oid,
            vec![c1_oid],
            sig2.clone(),
            sig2,
            vec![],
            "second commit\n\nBody text here.\nSigned-off-by: Bob <bob@example.com>\n",
        );
        let c2_oid = repo
            .odb()
            .write(ObjectKind::Commit, &c2.serialize())
            .expect("c2");

        let sig_tag = Signature::new("Tagger", "tag@example.com", Timestamp::new(1_700_000_200, 0));
        let tag_obj = Tag::new(
            c2_oid,
            ObjectKind::Commit,
            "v1.0",
            Some(sig_tag),
            "Release v1.0\n",
        );
        let tag_oid = repo
            .odb()
            .write(ObjectKind::Tag, &tag_obj.serialize())
            .expect("tag");

        (TempDir(root), c1_oid, c2_oid, tag_oid)
    }

    #[test]
    fn check_ref_format_modes() {
        let opts = GlobalOpts::default();
        assert_eq!(run(&opts, "check-ref-format", &s(&["refs/heads/main"])).unwrap(), 0);
        assert_eq!(run(&opts, "check-ref-format", &s(&["refs/heads/bad..ref"])).unwrap(), 1);
        assert_eq!(
            run(&opts, "check-ref-format", &s(&["--allow-onelevel", "HEAD"])).unwrap(),
            0
        );
        assert_eq!(
            run(
                &opts,
                "check-ref-format",
                &s(&["--refspec-pattern", "refs/heads/*"])
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(
                &opts,
                "check-ref-format",
                &s(&["--normalize", "//refs///heads//topic"])
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "check-ref-format", &s(&["--branch", "feat/x"])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "check-ref-format", &s(&["foo./bar"])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "check-ref-format", &s(&["foo/bar."])).unwrap(),
            1
        );
        assert_eq!(
            run(&opts, "check-ref-format", &s(&["--branch", "HEAD"]))
                .unwrap_err()
                .code,
            128
        );
    }

    #[test]
    fn symbolic_ref_update_ref_show_ref_pack_refs_and_reflog() {
        let (root_dir, c1, c2, tag_oid) = make_repo_with_commits("refs_all");
        let root = &root_dir.0;
        let opts = GlobalOpts {
            git_dir: Some(root.join(".git")),
            work_tree: Some(root.clone()),
            config_overrides: vec![
                ("user.name".into(), Some("Tester".into())),
                ("user.email".into(), Some("t@example.com".into())),
            ],
            ..GlobalOpts::default()
        };

        // symbolic-ref read & set & delete
        assert_eq!(run(&opts, "symbolic-ref", &s(&["HEAD"])).unwrap(), 0);
        assert_eq!(run(&opts, "symbolic-ref", &s(&["--short", "HEAD"])).unwrap(), 0);
        assert_eq!(
            run(&opts, "symbolic-ref", &s(&["-q", "NO_SUCH"])).unwrap(),
            1
        );
        assert_eq!(
            run(&opts, "symbolic-ref", &s(&["MY_SYM", "refs/heads/main"])).unwrap(),
            0
        );
        assert_eq!(run(&opts, "symbolic-ref", &s(&["-d", "MY_SYM"])).unwrap(), 0);

        // update-ref create, update, reflog, and delete
        assert_eq!(
            run(
                &opts,
                "update-ref",
                &s(&["-m", "init main", "refs/heads/main", &c1.to_hex()])
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(
                &opts,
                "update-ref",
                &s(&[
                    "-m",
                    "advance main",
                    "refs/heads/main",
                    &c2.to_hex(),
                    &c1.to_hex()
                ])
            )
            .unwrap(),
            0
        );
        // CAS mismatch fails atomically
        assert_eq!(
            run(
                &opts,
                "update-ref",
                &s(&["refs/heads/main", &c1.to_hex(), &c1.to_hex()])
            )
            .unwrap_err()
            .code,
            128
        );

        // Create annotated tag ref & another branch
        assert_eq!(
            run(&opts, "update-ref", &s(&["refs/tags/v1.0", &tag_oid.to_hex()])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "update-ref", &s(&["refs/heads/old", &c1.to_hex()])).unwrap(),
            0
        );

        // show-ref
        assert_eq!(run(&opts, "show-ref", &s(&["--heads", "--tags", "-d"])).unwrap(), 0);
        assert_eq!(
            run(&opts, "show-ref", &s(&["--verify", "-q", "refs/heads/main"])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "show-ref", &s(&["--verify", "-q", "refs/heads/nope"])).unwrap(),
            1
        );

        // reflog exists, show, delete, expire
        assert_eq!(
            run(&opts, "reflog", &s(&["exists", "refs/heads/main"])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "reflog", &s(&["exists", "--", "refs/heads/main"])).unwrap(),
            0
        );
        assert_eq!(
            run(
                &opts,
                "reflog",
                &s(&["exists", "--end-of-options", "refs/heads/main"])
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "reflog", &s(&["exists", "-h"]))
                .unwrap_err()
                .code,
            129
        );
        assert_eq!(
            run(&opts, "reflog", &s(&["exists", "refs/heads/nope"])).unwrap(),
            1
        );
        assert_eq!(run(&opts, "reflog", &s(&["show", "main"])).unwrap(), 0);
        assert_eq!(
            run(&opts, "reflog", &s(&["delete", "--rewrite", "refs/heads/main@{1}"])).unwrap(),
            0
        );
        assert_eq!(
            run(
                &opts,
                "reflog",
                &s(&["expire", "--expire=never", "--all"])
            )
            .unwrap(),
            0
        );

        // pack-refs --all --prune
        assert_eq!(run(&opts, "pack-refs", &s(&["--all", "--prune"])).unwrap(), 0);
        assert!(root.join(".git/packed-refs").is_file());
        let packed_txt = fs::read_to_string(root.join(".git/packed-refs")).unwrap();
        assert!(packed_txt.contains("refs/heads/main"));
        assert!(packed_txt.contains(&format!("^{}", c2.to_hex())));

        // Delete packed ref cleanly
        assert_eq!(
            run(&opts, "update-ref", &s(&["-d", "refs/heads/old"])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "show-ref", &s(&["--verify", "-q", "refs/heads/old"])).unwrap(),
            1
        );
    }

    #[test]
    fn for_each_ref_atoms_conditionals_sorting_and_filters() {
        let (root_dir, c1, c2, tag_oid) = make_repo_with_commits("fer");
        let root = &root_dir.0;
        let opts = GlobalOpts {
            git_dir: Some(root.join(".git")),
            work_tree: Some(root.clone()),
            ..GlobalOpts::default()
        };
        let repo = Repo::open(&opts).unwrap();
        repo.refs()
            .update(&RefName::new("refs/heads/main").unwrap(), &c2, None, None)
            .unwrap();
        repo.refs()
            .update(&RefName::new("refs/heads/v2").unwrap(), &c1, None, None)
            .unwrap();
        repo.refs()
            .update(&RefName::new("refs/heads/v10").unwrap(), &c2, None, None)
            .unwrap();
        repo.refs()
            .update(&RefName::new("refs/tags/v1.0").unwrap(), &tag_oid, None, None)
            .unwrap();

        // Direct evaluator checks for format AST, deref, conditionals, align, trailers, quoting
        let item_main = RefItem {
            name: "refs/heads/main".into(),
            oid: c2,
            symref: None,
            peeled_hint: None,
            is_head: true,
        };
        let ast = parse_ref_format(
            "%(HEAD)|%(refname:short)|%(objecttype)|%(authorname)|%(subject)|%(if:equals=main)%(refname:short)%(then)YES%(else)NO%(end)",
        )
        .unwrap();
        let out = eval_ref_format(&repo, &item_main, &ast, QuoteStyle::None, 1_700_000_500).unwrap();
        assert_eq!(out, "*|main|commit|Bob|second commit|YES");

        // Tag deref `%(*objecttype)` and `%(*subject)`
        let item_tag = RefItem {
            name: "refs/tags/v1.0".into(),
            oid: tag_oid,
            symref: None,
            peeled_hint: None,
            is_head: false,
        };
        let tag_ast = parse_ref_format("%(objecttype):%(*objecttype):%(*subject)").unwrap();
        let tag_out =
            eval_ref_format(&repo, &item_tag, &tag_ast, QuoteStyle::None, 1_700_000_500).unwrap();
        assert_eq!(tag_out, "tag:commit:second commit");

        // Shell quoting & version sort
        assert_eq!(quote_atom_value("a'b", QuoteStyle::Shell), "'a'\\''b'");
        assert_eq!(version_cmp("v2", "v10", false), Ordering::Less);

        // Full CLI invocation with filters & sorting
        assert_eq!(
            run(
                &opts,
                "for-each-ref",
                &s(&[
                    "--sort=version:refname",
                    "--contains",
                    &c1.to_hex(),
                    "--format=%(refname:short)",
                    "refs/heads"
                ])
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(
                &opts,
                "for-each-ref",
                &s(&["--points-at", &c2.to_hex(), "--count=2"])
            )
            .unwrap(),
            0
        );
    }

    #[test]
    fn update_ref_tx_df_delete_and_create_reports_clean_lock_error() {
        let (root_dir, c1, c2, _) = make_repo_with_commits("df-tx");
        let root = &root_dir.0;
        let opts = GlobalOpts {
            git_dir: Some(root.join(".git")),
            work_tree: Some(root.clone()),
            ..GlobalOpts::default()
        };
        let repo = Repo::open(&opts).unwrap();
        repo.refs()
            .update(&RefName::new("refs/heads/tx1").unwrap(), &c1, None, None)
            .unwrap();

        let ops = vec![
            BatchOp::Delete {
                refname: "refs/heads/tx1".to_string(),
                old_oid: None,
                no_deref: false,
            },
            BatchOp::Update {
                refname: "refs/heads/tx1/sub".to_string(),
                new_oid: c2,
                old_oid: None,
                no_deref: false,
            },
        ];
        let err = match PreparedTx::prepare(&repo, &ops) {
            Ok(_) => panic!("expected D/F conflict error"),
            Err(e) => e,
        };
        assert!(
            err.message
                .contains("cannot lock ref 'refs/heads/tx1/sub': 'refs/heads/tx1' exists; cannot create 'refs/heads/tx1/sub'"),
            "unexpected D/F error message: {}",
            err.message
        );
    }

    #[test]
    fn symbolic_ref_and_show_ref_edge_cases() {
        let (root_dir, c1, _c2, _t1) = make_repo_with_commits("sym-show-edge");
        let root = &root_dir.0;
        let opts = GlobalOpts {
            git_dir: Some(root.join(".git")),
            work_tree: Some(root.clone()),
            ..GlobalOpts::default()
        };

        // 1. `symbolic-ref -d HEAD` must fail.
        let err = run(&opts, "symbolic-ref", &s(&["-d", "HEAD"])).unwrap_err();
        assert!(err.message.contains("HEAD"));

        // 2. Non-HEAD symref permits valid top-level target (`FETCH_HEAD`) while rejecting invalid names.
        assert_eq!(
            run(
                &opts,
                "symbolic-ref",
                &s(&["refs/heads/top-level", "FETCH_HEAD"])
            )
            .unwrap(),
            0
        );
        assert!(run(
            &opts,
            "symbolic-ref",
            &s(&["refs/heads/bad-sym", "foo..bar"])
        )
        .is_err());

        // 3. `show-ref --head` on unborn HEAD with non-matching pattern returns 1,
        //    and once HEAD resolves to a commit, `--head` emits HEAD and returns 0.
        assert_eq!(
            run(&opts, "show-ref", &s(&["--head", "nonexistent"])).unwrap(),
            1
        );
        assert_eq!(
            run(&opts, "update-ref", &s(&["refs/heads/main", &c1.to_hex()])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "show-ref", &s(&["--head", "nonexistent"])).unwrap(),
            0
        );

        // 4. `show-ref --verify` fails on dangling ref whose object is missing from ODB.
        let missing_oid = ObjectId::from_hex("deadbeefdeadbeefdeadbeefdeadbeefdeadbeef").unwrap();
        fs::write(
            root.join(".git/refs/tags/dangling"),
            format!("{}\n", missing_oid.to_hex()),
        )
        .unwrap();
        let err = run(&opts, "show-ref", &s(&["--verify", "refs/tags/dangling"])).unwrap_err();
        assert!(err.message.contains("bad ref"));

        // 5. Up-to-date packed ref is preserved without creating a loose ref file on no-op update-ref.
        assert_eq!(
            run(&opts, "update-ref", &s(&["refs/heads/packed-q", &c1.to_hex()])).unwrap(),
            0
        );
        assert_eq!(
            run(&opts, "pack-refs", &s(&["--all", "--prune"])).unwrap(),
            0
        );
        assert!(!root.join(".git/refs/heads/packed-q").exists());
        assert_eq!(
            run(
                &opts,
                "update-ref",
                &s(&["refs/heads/packed-q", &c1.to_hex()])
            )
            .unwrap(),
            0
        );
        assert!(!root.join(".git/refs/heads/packed-q").exists());
    }
}
