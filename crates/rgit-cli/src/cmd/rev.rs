//! Revision parsing, graph walking, log, show, and history subcommands:
//! `rev-parse`, `rev-list`, `merge-base`, `log`, `whatchanged`, `show`, `name-rev`,
//! `describe`, `show-branch`, `cherry`, `patch-id`, `format-patch`.

use crate::cli_util::{
    abbrev_oid, build_pathspec, empty_tree_oid, expand_fetch_head_expr, expand_worktree_ref_expr,
    normalize_repo_pathspec_args, parse_git_date_now, peel_to_commit, peel_to_tree,
    resolve_reflog_date_expr, resolve_rev_with_index, CliError, IdentResolver, EMPTY_TREE_HEX,
};
use crate::cmd::diff::{
    parse_diff_opt, render_commit_diff, render_tree_diff, DiffCliOpts,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_hash_zlib::Sha1;
use rgit_index_worktree::{status as worktree_status, Index, StatusOptions};
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head, IgnoreStack, Pathspec, RefEntry, RefStore, RefValue};
use rgit_revwalk_diff::{
    diff_blobs, diff_trees_with_rename_options, fork_point, format_commit_with_context,
    format_tag_with_context, format_timestamp, grep_bytes, independent, is_ancestor, merge_base,
    merge_base_all, merge_base_octopus, merge_bases_many, parse_revision_with_index, peel,
    DiffOptions, DiffStatus, GrepOptions, IndexView, LineKind, Order, PrettyContext,
    PrettyOptions, RenameOptions, RevSpec, RevWalk,
};
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque};
use std::env;
use std::fs;
use std::io::{self, BufRead, BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};

/// Dispatches revision and history subcommands.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> Result<i32, CliError> {
    match command {
        "rev-parse" => cmd_rev_parse(opts, args),
        "rev-list" => cmd_rev_list(opts, args),
        "merge-base" => cmd_merge_base(opts, args),
        "log" => cmd_log(opts, args, false),
        "whatchanged" => cmd_log(opts, args, true),
        "show" => cmd_show(opts, args),
        "name-rev" => cmd_name_rev(opts, args),
        "describe" => cmd_describe(opts, args),
        "show-branch" => cmd_show_branch(opts, args),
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

fn load_index_view_if_needed(repo: &Repo, expr: &str) -> Option<Index> {
    if expr.starts_with(':') {
        repo.index().ok()
    } else {
        None
    }
}

fn is_zero_oid(oid: &ObjectId) -> bool {
    *oid == ObjectId::from_bytes([0u8; 20])
}

/// Simple fnmatch-style glob matching supporting `*`, `?`, `[...]`, and `\` escapes.
/// When `pathname_mode` is true, `*` and `?` do not cross `/`.
fn glob_match(pattern: &str, text: &str, pathname_mode: bool) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    glob_match_bytes(p, t, pathname_mode)
}

fn glob_match_bytes(p: &[u8], t: &[u8], pathname_mode: bool) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < t.len() {
        if pi < p.len() {
            match p[pi] {
                b'\\' if pi + 1 < p.len() => {
                    if p[pi + 1] == t[ti] {
                        pi += 2;
                        ti += 1;
                        continue;
                    }
                }
                b'?' if !pathname_mode || t[ti] != b'/' => {
                    pi += 1;
                    ti += 1;
                    continue;
                }
                b'*' => {
                    // Collapse consecutive `*`
                    while pi < p.len() && p[pi] == b'*' {
                        pi += 1;
                    }
                    star_pi = Some(pi);
                    star_ti = ti;
                    continue;
                }
                b'[' => {
                    if let Some((matched, next_pi)) = match_char_class(p, pi, t[ti], pathname_mode) {
                        if matched {
                            pi = next_pi;
                            ti += 1;
                            continue;
                        }
                    } else if t[ti] == b'[' {
                        pi += 1;
                        ti += 1;
                        continue;
                    }
                }
                c if c == t[ti] => {
                    pi += 1;
                    ti += 1;
                    continue;
                }
                _ => {}
            }
        }
        if let Some(sp) = star_pi {
            if pathname_mode && t[star_ti] == b'/' {
                return false;
            }
            star_ti += 1;
            ti = star_ti;
            pi = sp;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn match_char_class(p: &[u8], start: usize, ch: u8, pathname_mode: bool) -> Option<(bool, usize)> {
    if pathname_mode && ch == b'/' {
        return None;
    }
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
        let c1 = if p[i] == b'\\' && i + 1 < p.len() {
            i += 1;
            p[i]
        } else {
            p[i]
        };
        if i + 2 < p.len() && p[i + 1] == b'-' && p[i + 2] != b']' {
            let mut c2 = p[i + 2];
            i += 3;
            if c2 == b'\\' && i < p.len() {
                c2 = p[i];
                i += 1;
            }
            if ch >= c1 && ch <= c2 {
                matched = true;
            }
        } else {
            if ch == c1 {
                matched = true;
            }
            i += 1;
        }
    }
    None
}

/// Matches a Git ref glob pattern (`--branches=pat`, `--glob=pat`, `--exclude=pat`).
/// If the pattern has no glob metacharacters and does not end with `/*`, matches exact ref
/// or any ref under `<pattern>/`.
fn ref_pattern_matches(pattern: &str, refname: &str) -> bool {
    let has_meta = pattern.bytes().any(|b| matches!(b, b'*' | b'?' | b'['));
    if has_meta {
        glob_match(pattern, refname, false)
    } else if pattern.ends_with('/') {
        refname.starts_with(pattern)
    } else {
        refname == pattern
            || (refname.starts_with(pattern)
                && refname.as_bytes().get(pattern.len()) == Some(&b'/'))
    }
}

fn ref_is_excluded(refname: &str, excludes: &[String]) -> bool {
    excludes.iter().any(|ex| ref_pattern_matches(ex, refname))
}

fn collect_refs_for_prefix(
    refs: &RefStore,
    prefix: &str,
    subpattern: Option<&str>,
    excludes: &[String],
) -> Result<Vec<(String, ObjectId)>, CliError> {
    let entries = refs.list(prefix)?;
    let full_pat = subpattern.map(|pat| {
        if pat.is_empty() {
            format!("{}*", prefix)
        } else if pat.starts_with(prefix) {
            pat.to_string()
        } else {
            format!("{}{}", prefix, pat)
        }
    });
    let mut out = Vec::new();
    for entry in entries {
        let name = entry.name().as_str();
        if let Some(ref pat) = full_pat {
            if !ref_pattern_matches(pat, name) {
                continue;
            }
        }
        if ref_is_excluded(name, excludes) {
            continue;
        }
        if let Some(oid) = resolve_ref_entry(refs, &entry)? {
            out.push((name.to_string(), oid));
        }
    }
    Ok(out)
}

fn collect_refs_for_glob(
    refs: &RefStore,
    pattern: &str,
    excludes: &[String],
    hidden: Option<&HiddenRefFilter>,
) -> Result<Vec<(String, ObjectId)>, CliError> {
    let full_pat = if pattern.starts_with("refs/") {
        pattern.to_string()
    } else {
        format!("refs/{}", pattern)
    };
    let entries = refs.list("refs/")?;
    let mut out = Vec::new();
    for entry in entries {
        let name = entry.name().as_str();
        if !ref_pattern_matches(&full_pat, name) {
            continue;
        }
        if ref_is_excluded(name, excludes) {
            continue;
        }
        if hidden.is_some_and(|h| h.is_hidden(name)) {
            continue;
        }
        if let Some(oid) = resolve_ref_entry(refs, &entry)? {
            out.push((name.to_string(), oid));
        }
    }
    Ok(out)
}

fn collect_all_refs(
    refs: &RefStore,
    excludes: &[String],
    hidden: Option<&HiddenRefFilter>,
) -> Result<Vec<(String, ObjectId)>, CliError> {
    let mut out = Vec::new();
    if let Ok(Some(oid)) = refs.resolve("HEAD") {
        if !ref_is_excluded("HEAD", excludes) && !hidden.is_some_and(|h| h.is_hidden("HEAD")) {
            out.push(("HEAD".to_string(), oid));
        }
    }
    for entry in refs.list("refs/")? {
        let name = entry.name().as_str();
        if ref_is_excluded(name, excludes) {
            continue;
        }
        if hidden.is_some_and(|h| h.is_hidden(name)) {
            continue;
        }
        if let Some(oid) = resolve_ref_entry(refs, &entry)? {
            out.push((name.to_string(), oid));
        }
    }
    Ok(out)
}

fn resolve_ref_entry(refs: &RefStore, entry: &RefEntry) -> Result<Option<ObjectId>, CliError> {
    match entry.value() {
        RefValue::Direct(id) => Ok(Some(*id)),
        RefValue::Symbolic(target) => Ok(refs.resolve(target.as_str())?),
    }
}

/// Resolves `<section>.hideRefs` patterns for `--exclude-hidden=<section>`.
#[derive(Clone, Debug)]
struct HiddenRefRule {
    negated: bool,
    unstripped: bool,
    pattern: String,
}

#[derive(Clone, Debug, Default)]
struct HiddenRefFilter {
    rules: Vec<HiddenRefRule>,
    namespace_prefix: Option<String>,
}

impl HiddenRefFilter {
    fn from_config(config: &Config, section: &str) -> Result<Self, CliError> {
        if !matches!(section, "fetch" | "receive" | "uploadpack") {
            return Err(CliError::fatal(format!(
                "unsupported section for hidden refs: {}",
                section
            )));
        }
        let mut rules = Vec::new();
        for key in ["transfer.hiderefs", &format!("{}.hiderefs", section)] {
            for raw in config.get_all(key) {
                let mut s = raw.trim();
                if s.is_empty() {
                    continue;
                }
                let negated = if let Some(rest) = s.strip_prefix('!') {
                    s = rest;
                    true
                } else {
                    false
                };
                let unstripped = if let Some(rest) = s.strip_prefix('^') {
                    s = rest;
                    true
                } else {
                    false
                };
                if !s.is_empty() {
                    rules.push(HiddenRefRule {
                        negated,
                        unstripped,
                        pattern: s.to_string(),
                    });
                }
            }
        }
        let namespace_prefix = env::var("GIT_NAMESPACE").ok().and_then(|ns| {
            let parts: Vec<&str> = ns.split('/').filter(|p| !p.is_empty()).collect();
            if parts.is_empty() {
                None
            } else {
                let mut pfx = String::new();
                for part in parts {
                    pfx.push_str("refs/namespaces/");
                    pfx.push_str(part);
                    pfx.push('/');
                }
                Some(pfx)
            }
        });
        Ok(HiddenRefFilter {
            rules,
            namespace_prefix,
        })
    }

    fn is_hidden(&self, full_refname: &str) -> bool {
        if self.rules.is_empty() {
            return false;
        }
        let stripped = match &self.namespace_prefix {
            Some(pfx) => full_refname.strip_prefix(pfx.as_str()),
            None => Some(full_refname),
        };
        let mut hidden = false;
        for rule in &self.rules {
            let target = if rule.unstripped {
                Some(full_refname)
            } else {
                stripped
            };
            let Some(cand) = target else {
                continue;
            };
            let matches = if rule.pattern.ends_with('/') {
                cand.starts_with(&rule.pattern)
            } else {
                cand == rule.pattern
                    || (cand.starts_with(&rule.pattern)
                        && cand.as_bytes().get(rule.pattern.len()) == Some(&b'/'))
            };
            if matches {
                hidden = !rule.negated;
            }
        }
        hidden
    }
}

fn hidden_ref_excludes(config: &Config, section: &str) -> Result<HiddenRefFilter, CliError> {
    HiddenRefFilter::from_config(config, section)
}

/// Resolves a branch's upstream refname (`refs/remotes/...` or `refs/heads/...`) from config.
fn resolve_upstream_refname(repo: &Repo, branch_short: &str) -> Result<String, CliError> {
    let cfg = repo.config();
    let remote = cfg
        .get(&format!("branch.{}.remote", branch_short))
        .ok_or_else(|| {
            CliError::fatal(format!(
                "no upstream configured for branch '{}'",
                branch_short
            ))
        })?;
    let merge = cfg
        .get(&format!("branch.{}.merge", branch_short))
        .ok_or_else(|| {
            CliError::fatal(format!(
                "no upstream configured for branch '{}'",
                branch_short
            ))
        })?;
    if remote == "." {
        return Ok(merge);
    }
    // Map through `remote.<remote>.fetch` refspecs.
    let fetch_specs = cfg.get_all(&format!("remote.{}.fetch", remote));
    for spec in &fetch_specs {
        let spec = spec.strip_prefix('+').unwrap_or(spec);
        if let Some((src, dst)) = spec.split_once(':') {
            if let Some(mapped) = apply_simple_refspec(src, dst, &merge) {
                return Ok(mapped);
            }
        }
    }
    // Fallback to standard remote tracking ref.
    let tail = merge.strip_prefix("refs/heads/").unwrap_or(&merge);
    Ok(format!("refs/remotes/{}/{}", remote, tail))
}

/// Resolves a branch's push destination refname (`@{push}`) from config.
fn resolve_push_refname(repo: &Repo, branch_short: &str) -> Result<String, CliError> {
    let cfg = repo.config();
    let push_remote = cfg
        .get(&format!("branch.{}.pushremote", branch_short))
        .or_else(|| cfg.get("remote.pushdefault"))
        .or_else(|| cfg.get(&format!("branch.{}.remote", branch_short)))
        .or_else(|| {
            // Check if remote "origin" exists in config
            if cfg.get("remote.origin.url").is_some()
                || !cfg.get_all("remote.origin.fetch").is_empty()
            {
                Some("origin".to_string())
            } else {
                None
            }
        })
        .ok_or_else(|| {
            CliError::fatal(format!(
                "no push destination configured for branch '{}'",
                branch_short
            ))
        })?;

    let src_ref = format!("refs/heads/{}", branch_short);
    if push_remote == "." {
        // Triangular or local push: check branch.<name>.merge under upstream/simple
        if let Some(merge) = cfg.get(&format!("branch.{}.merge", branch_short)) {
            return Ok(merge);
        }
        return Ok(src_ref);
    }

    // Determine remote target ref via push refspecs or push.default.
    let mut remote_dst: Option<String> = None;
    for spec in cfg.get_all(&format!("remote.{}.push", push_remote)) {
        let spec = spec.strip_prefix('+').unwrap_or(&spec);
        if let Some((src, dst)) = spec.split_once(':') {
            let full_src = if src.starts_with("refs/") {
                src.to_string()
            } else {
                format!("refs/heads/{}", src)
            };
            let full_dst = if dst.starts_with("refs/") {
                dst.to_string()
            } else {
                format!("refs/heads/{}", dst)
            };
            if let Some(mapped) = apply_simple_refspec(&full_src, &full_dst, &src_ref) {
                remote_dst = Some(mapped);
                break;
            }
        }
    }

    let remote_ref = if let Some(d) = remote_dst {
        d
    } else {
        let push_default = cfg
            .get("push.default")
            .unwrap_or_else(|| "simple".to_string())
            .to_ascii_lowercase();
        match push_default.as_str() {
            "upstream" | "tracking" => cfg
                .get(&format!("branch.{}.merge", branch_short))
                .ok_or_else(|| {
                    CliError::fatal(format!(
                        "the current branch {} has no upstream branch",
                        branch_short
                    ))
                })?,
            "simple" => {
                let upstream_remote = cfg.get(&format!("branch.{}.remote", branch_short));
                let triangular = upstream_remote
                    .as_deref()
                    .map(|r| r != push_remote)
                    .unwrap_or(true);
                if triangular {
                    src_ref.clone()
                } else if let Some(merge) = cfg.get(&format!("branch.{}.merge", branch_short)) {
                    if merge != src_ref {
                        return Err(CliError::fatal(format!(
                            "cannot push '{}' to '{}' with push.default=simple",
                            branch_short, merge
                        )));
                    }
                    merge
                } else {
                    return Err(CliError::fatal(format!(
                        "the current branch {} has no upstream branch",
                        branch_short
                    )));
                }
            }
            "current" | "matching" | "" => src_ref.clone(),
            "nothing" => {
                return Err(CliError::fatal(
                    "push has no destination (push.default is 'nothing')",
                ));
            }
            _ => src_ref.clone(),
        }
    };

    // Map remote_ref to local remote-tracking ref via remote.<push_remote>.fetch
    let fetch_specs = cfg.get_all(&format!("remote.{}.fetch", push_remote));
    for spec in &fetch_specs {
        let spec = spec.strip_prefix('+').unwrap_or(spec);
        if let Some((src, dst)) = spec.split_once(':') {
            if let Some(mapped) = apply_simple_refspec(src, dst, &remote_ref) {
                return Ok(mapped);
            }
        }
    }
    let tail = remote_ref
        .strip_prefix("refs/heads/")
        .unwrap_or(&remote_ref);
    Ok(format!("refs/remotes/{}/{}", push_remote, tail))
}

fn apply_simple_refspec(src: &str, dst: &str, candidate: &str) -> Option<String> {
    if let (Some(src_prefix), Some(dst_prefix)) = (src.strip_suffix('*'), dst.strip_suffix('*')) {
        let rest = candidate.strip_prefix(src_prefix)?;
        Some(format!("{}{}", dst_prefix, rest))
    } else if src == candidate {
        Some(dst.to_string())
    } else {
        None
    }
}

/// Resolves `@{-N}` (the Nth previous branch from HEAD reflog) to its short branch name or OID.
fn resolve_previous_branch(repo: &Repo, n: usize) -> Result<String, CliError> {
    if n == 0 {
        return Err(CliError::fatal("invalid @{-0} revision"));
    }
    let entries = repo.refs().reflog("HEAD")?;
    let mut count = 0usize;
    for entry in entries.iter().rev() {
        let msg = entry.message();
        if let Some(rest) = msg.strip_prefix("checkout: moving from ") {
            if let Some((from, _to)) = rest.split_once(" to ") {
                count += 1;
                if count == n {
                    return Ok(from.to_string());
                }
            }
        }
    }
    Err(CliError::fatal(format!(
        "not a valid object name: '@{{-{}}}'",
        n
    )))
}

/// Expands `@{push}`, `@{u}`/`@{upstream}`, and `@{-N}` prefixes in an expression into a
/// concrete refname + remaining suffix (e.g. `@{push}~2` -> `("refs/remotes/origin/main", "~2")`).
/// Returns `Ok(None)` when the expression does not start with one of those shorthands.
fn try_expand_at_shorthand(repo: &Repo, expr: &str) -> Result<Option<(String, String)>, CliError> {
    // Handle `@{-N}` at the start of `expr` (possibly followed by `@{u}`, `@{push}`, `~`, `^`, etc.).
    if let Some(rest) = expr.strip_prefix("@{-") {
        if let Some(close) = rest.find('}') {
            let num_str = &rest[..close];
            if let Ok(n) = num_str.parse::<usize>() {
                let prev = resolve_previous_branch(repo, n)?;
                let tail = &rest[close + 1..];
                let expanded = format!("{}{}", prev, tail);
                // Recursively check if followed by `@{u}` or `@{push}`.
                if let Some((refn, t2)) = try_expand_at_shorthand(repo, &expanded)? {
                    return Ok(Some((refn, t2)));
                }
                let full_ref = if repo
                    .refs()
                    .read(&format!("refs/heads/{}", prev))
                    .ok()
                    .flatten()
                    .is_some()
                {
                    format!("refs/heads/{}", prev)
                } else {
                    prev
                };
                return Ok(Some((full_ref, tail.to_string())));
            }
        }
    }

    // Handle `<branch>@{push}` / `@{push}` / `<branch>@{u}` / `<branch>@{upstream}` / `@{u}` / `@{upstream}`
    if let Some(at_pos) = expr.find("@{") {
        let before = &expr[..at_pos];
        let after = &expr[at_pos + 2..];
        if let Some(close) = after.find('}') {
            let inside = &after[..close];
            let tail = &after[close + 1..];
            let kind = match inside.to_ascii_lowercase().as_str() {
                "u" | "upstream" => Some("u"),
                "push" => Some("push"),
                _ => None,
            };
            if let Some(kind) = kind {
                let branch_short = if before.is_empty() || before == "HEAD" || before == "@" {
                    match repo.refs().read_head()? {
                        Head::Attached { refname, .. } | Head::Unborn { refname } => refname
                            .strip_prefix("refs/heads/")
                            .unwrap_or(&refname)
                            .to_string(),
                        Head::Detached { .. } => {
                            return Err(CliError::fatal("HEAD does not point to a branch"));
                        }
                    }
                } else {
                    before
                        .strip_prefix("refs/heads/")
                        .unwrap_or(before)
                        .to_string()
                };
                let target_ref = if kind == "u" {
                    resolve_upstream_refname(repo, &branch_short)?
                } else {
                    resolve_push_refname(repo, &branch_short)?
                };
                return Ok(Some((target_ref, tail.to_string())));
            }
        }
    }

    Ok(None)
}

fn rewrite_relative_tree_path(expr: &str, active_prefix: &str) -> Option<String> {
    // Handles `<rev>:./<path>`, `<rev>:../<path>`, `:./<path>`, `:../<path>`,
    // `:<stage>:./<path>`, `:<stage>:../<path>`.
    let colon = expr.find(':')?;
    let left = &expr[..colon];
    let right = &expr[colon + 1..];
    // Handle `:<stage>:<path>`
    let (prefix_part, path_part) = if left.is_empty() {
        if let Some((stage_s, rest)) = right.split_once(':') {
            if stage_s.len() == 1 && matches!(stage_s.as_bytes()[0], b'0'..=b'3') {
                (format!(":{}:", stage_s), rest)
            } else {
                (":".to_string(), right)
            }
        } else {
            (":".to_string(), right)
        }
    } else {
        (format!("{}:", left), right)
    };

    if !(path_part == "."
        || path_part == ".."
        || path_part.starts_with("./")
        || path_part.starts_with("../"))
    {
        return None;
    }

    let joined = if active_prefix.is_empty() {
        PathBuf::from(path_part)
    } else {
        PathBuf::from(active_prefix).join(path_part)
    };
    let normalized = normalize_path_lexical(&joined);
    let rel_str = normalized.to_string_lossy();
    if rel_str.starts_with("..") {
        return None;
    }
    let clean = if rel_str == "." { "" } else { rel_str.as_ref() };
    Some(format!("{}{}", prefix_part, clean))
}

/// Resolves a revision expression (supporting `@{push}`, `@{u}`, `@{-N}`, `@{<date>}`,
/// and all `rgit-revwalk-diff` revision syntax).
fn resolve_rev_extended(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    expr: &str,
) -> Result<ObjectId, CliError> {
    if let Some((refname, tail)) = try_expand_at_shorthand(repo, expr)? {
        let rewritten = format!("{}{}", refname, tail);
        return resolve_rev_with_index(repo, index, &rewritten);
    }
    resolve_rev_with_index(repo, index, expr)
}

fn expand_reflog_date_for_rev_spec(repo: &Repo, expr: &str) -> Option<String> {
    let (lookup, tail) = resolve_reflog_date_expr(repo, expr)?;
    if let Some(ref w) = lookup.warning {
        eprintln!("{}", w);
    }
    Some(format!("{}{}", lookup.oid.to_hex(), tail))
}

/// Parses a single revision or range expression with extended `@{-N}` / `@{push}` / `@{u}` /
/// `<ref>@{<date>}` support.
pub(crate) fn parse_rev_spec_extended(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    expr: &str,
) -> Result<RevSpec, CliError> {
    let head_name = current_head_refname(repo);
    // Check leading `^`
    if let Some(rest) = expr.strip_prefix('^') {
        if let Some((refname, tail)) = try_expand_at_shorthand(repo, rest)? {
            let rewritten = format!("^{}{}", refname, tail);
            crate::cli_util::check_missing_numeric_reflog(repo, &rewritten).map_err(|_| {
                CliError::fatal(format!(
                    "ambiguous argument '{}': unknown revision or path not in the working tree.",
                    expr
                ))
            })?;
            return parse_revision_with_index(
                repo.odb(),
                repo.refs(),
                index,
                &rewritten,
                head_name.as_deref(),
            )
            .map_err(|e| CliError::fatal(format!("ambiguous argument '{}': {}", expr, e)));
        }
        if let Some(fh) = expand_fetch_head_expr(repo, rest)
            .or_else(|| expand_worktree_ref_expr(repo, rest))
            .or_else(|| expand_reflog_date_for_rev_spec(repo, rest))
        {
            let rewritten = format!("^{}", fh);
            crate::cli_util::check_missing_numeric_reflog(repo, &rewritten).map_err(|_| {
                CliError::fatal(format!(
                    "ambiguous argument '{}': unknown revision or path not in the working tree.",
                    expr
                ))
            })?;
            return parse_revision_with_index(
                repo.odb(),
                repo.refs(),
                index,
                &rewritten,
                head_name.as_deref(),
            )
            .map_err(|e| CliError::fatal(format!("ambiguous argument '{}': {}", expr, e)));
        }
    }
    // Check range `lhs..rhs` or `lhs...rhs` with shorthands on either side
    if let Some((lhs, rhs, sym)) = split_range_expr(expr) {
        let lhs_exp = if lhs.is_empty() {
            "HEAD".to_string()
        } else if let Some((r, t)) = try_expand_at_shorthand(repo, lhs)? {
            format!("{}{}", r, t)
        } else if let Some(fh) = expand_fetch_head_expr(repo, lhs)
            .or_else(|| expand_worktree_ref_expr(repo, lhs))
            .or_else(|| expand_reflog_date_for_rev_spec(repo, lhs))
        {
            fh
        } else {
            lhs.to_string()
        };
        let rhs_exp = if rhs.is_empty() {
            "HEAD".to_string()
        } else if let Some((r, t)) = try_expand_at_shorthand(repo, rhs)? {
            format!("{}{}", r, t)
        } else if let Some(fh) = expand_fetch_head_expr(repo, rhs)
            .or_else(|| expand_worktree_ref_expr(repo, rhs))
            .or_else(|| expand_reflog_date_for_rev_spec(repo, rhs))
        {
            fh
        } else {
            rhs.to_string()
        };
        if !lhs.is_empty() {
            crate::cli_util::check_missing_numeric_reflog(repo, &lhs_exp).map_err(|_| {
                CliError::fatal(format!(
                    "ambiguous argument '{}': unknown revision or path not in the working tree.",
                    expr
                ))
            })?;
        }
        if !rhs.is_empty() {
            crate::cli_util::check_missing_numeric_reflog(repo, &rhs_exp).map_err(|_| {
                CliError::fatal(format!(
                    "ambiguous argument '{}': unknown revision or path not in the working tree.",
                    expr
                ))
            })?;
        }
        let op = if sym { "..." } else { ".." };
        let rewritten = format!("{}{}{}", lhs_exp, op, rhs_exp);
        return parse_revision_with_index(
            repo.odb(),
            repo.refs(),
            index,
            &rewritten,
            head_name.as_deref(),
        )
        .map_err(|e| CliError::fatal(format!("ambiguous argument '{}': {}", expr, e)));
    }
    if let Some((refname, tail)) = try_expand_at_shorthand(repo, expr)? {
        let rewritten = format!("{}{}", refname, tail);
        crate::cli_util::check_missing_numeric_reflog(repo, &rewritten).map_err(|_| {
            CliError::fatal(format!(
                "ambiguous argument '{}': unknown revision or path not in the working tree.",
                expr
            ))
        })?;
        return parse_revision_with_index(
            repo.odb(),
            repo.refs(),
            index,
            &rewritten,
            head_name.as_deref(),
        )
        .map_err(|e| CliError::fatal(format!("ambiguous argument '{}': {}", expr, e)));
    }
    if let Some(fh) = expand_fetch_head_expr(repo, expr)
        .or_else(|| expand_worktree_ref_expr(repo, expr))
        .or_else(|| expand_reflog_date_for_rev_spec(repo, expr))
    {
        crate::cli_util::check_missing_numeric_reflog(repo, &fh).map_err(|_| {
            CliError::fatal(format!(
                "ambiguous argument '{}': unknown revision or path not in the working tree.",
                expr
            ))
        })?;
        return parse_revision_with_index(
            repo.odb(),
            repo.refs(),
            index,
            &fh,
            head_name.as_deref(),
        )
        .map_err(|e| CliError::fatal(format!("ambiguous argument '{}': {}", expr, e)));
    }
    crate::cli_util::check_missing_numeric_reflog(repo, expr)?;
    match parse_revision_with_index(repo.odb(), repo.refs(), index, expr, head_name.as_deref()) {
        Ok(spec) => Ok(spec),
        Err(e) => {
            let trimmed = expr.trim();
            let (negated, inner) = match trimmed.strip_prefix('^') {
                Some(rest) => (true, rest),
                None => (false, trimmed),
            };
            let base = inner
                .strip_suffix("^{tree}")
                .or_else(|| inner.strip_suffix("^{}"))
                .unwrap_or(inner);
            if base.eq_ignore_ascii_case(EMPTY_TREE_HEX) {
                let mut spec = RevSpec::new();
                if negated {
                    spec.exclude.push(empty_tree_oid());
                } else {
                    spec.include.push(empty_tree_oid());
                }
                return Ok(spec);
            }
            Err(CliError::fatal(format!(
                "ambiguous argument '{}': {}",
                expr, e
            )))
        }
    }
}

fn split_range_expr(expr: &str) -> Option<(&str, &str, bool)> {
    let bytes = expr.as_bytes();
    let mut brace_depth = 0usize;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => brace_depth += 1,
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            b':' if brace_depth == 0 => return None,
            b'.' if brace_depth == 0 && i + 1 < bytes.len() && bytes[i + 1] == b'.' => {
                if i + 2 < bytes.len() && bytes[i + 2] == b'.' {
                    return Some((&expr[..i], &expr[i + 3..], true));
                } else {
                    return Some((&expr[..i], &expr[i + 2..], false));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Resolves a ref name via Git's DWIM rules, returning its full refname (e.g. `refs/heads/main`,
/// `HEAD`, `refs/tags/v1`, `refs/remotes/origin/main`) if `name` names a ref.
fn resolve_full_refname(repo: &Repo, name: &str) -> Result<Option<String>, CliError> {
    if let Some((refname, tail)) = try_expand_at_shorthand(repo, name)? {
        if tail.is_empty() {
            return Ok(Some(refname));
        }
        return Ok(None);
    }
    let refs = repo.refs();
    if name == "HEAD" || name == "@" {
        return match refs.read_head()? {
            Head::Attached { refname, .. } | Head::Unborn { refname } => Ok(Some(refname)),
            Head::Detached { .. } => Ok(None),
        };
    }
    let candidates = [
        name.to_string(),
        format!("refs/{}", name),
        format!("refs/tags/{}", name),
        format!("refs/heads/{}", name),
        format!("refs/remotes/{}", name),
        format!("refs/remotes/{}/HEAD", name),
    ];
    for cand in candidates {
        if let Ok(Some(_)) = refs.read(&cand) {
            return Ok(Some(cand));
        }
    }
    Ok(None)
}

/// Abbreviates a full refname for `--abbrev-ref` (e.g. `refs/heads/main` -> `main`).
fn abbreviate_refname(repo: &Repo, full_ref: &str, strict: bool) -> String {
    let short = if let Some(s) = full_ref.strip_prefix("refs/heads/") {
        s
    } else if let Some(s) = full_ref.strip_prefix("refs/tags/") {
        s
    } else if let Some(s) = full_ref.strip_prefix("refs/remotes/") {
        s
    } else if let Some(s) = full_ref.strip_prefix("refs/") {
        s
    } else {
        full_ref
    };
    if !strict {
        // Check for ambiguity across refs/heads, refs/tags, refs/remotes
        let mut count = 0usize;
        for prefix in ["refs/heads/", "refs/tags/", "refs/remotes/"] {
            let cand = format!("{}{}", prefix, short);
            if repo.refs().read(&cand).ok().flatten().is_some() {
                count += 1;
            }
        }
        if count > 1 {
            return full_ref.strip_prefix("refs/").unwrap_or(full_ref).to_string();
        }
    }
    short.to_string()
}

/// Shell single-quote helper matching Git's `sq_quote_buf`.
fn sq_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else if ch == '!' {
            out.push_str("'\\!'");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Computes a relative path from `base` to `target` (both assumed absolute/normalized).
fn relative_path_between(base: &Path, target: &Path) -> PathBuf {
    let b_comps: Vec<Component<'_>> = base.components().collect();
    let t_comps: Vec<Component<'_>> = target.components().collect();
    let mut common = 0usize;
    while common < b_comps.len() && common < t_comps.len() && b_comps[common] == t_comps[common] {
        common += 1;
    }
    let mut out = PathBuf::new();
    for _ in common..b_comps.len() {
        out.push("..");
    }
    for c in &t_comps[common..] {
        out.push(c.as_os_str());
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

fn normalize_path_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(Component::ParentDir);
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

fn is_worktree_specific_git_path(rel: &str) -> bool {
    let rel = rel.trim_start_matches('/');
    matches!(
        rel,
        "HEAD"
            | "index"
            | "FETCH_HEAD"
            | "ORIG_HEAD"
            | "MERGE_HEAD"
            | "MERGE_MSG"
            | "MERGE_MODE"
            | "MERGE_RR"
            | "CHERRY_PICK_HEAD"
            | "REVERT_HEAD"
            | "AUTO_MERGE"
            | "BISECT_LOG"
            | "BISECT_NAMES"
            | "BISECT_START"
            | "BISECT_RUN"
            | "BISECT_TERMS"
            | "BISECT_EXPECTED_REV"
            | "BISECT_ANCESTORS_OK"
            | "BISECT_FIRST_PARENT"
            | "logs/HEAD"
            | "config.worktree"
            | "commondir"
            | "gitdir"
    ) || rel.starts_with("rebase-merge")
        || rel.starts_with("rebase-apply")
        || rel.starts_with("sequencer")
        || rel.starts_with("refs/bisect")
        || rel.starts_with("refs/worktree")
        || rel.starts_with("refs/rewritten")
        || rel.starts_with("logs/refs/bisect")
        || rel.starts_with("logs/refs/worktree")
        || rel.starts_with("logs/refs/rewritten")
}

// ===========================================================================
// 1. `rev-parse`
// ===========================================================================

const LOCAL_ENV_VARS: &[&str] = &[
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CONFIG",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
    "GIT_OBJECT_DIRECTORY",
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_GRAFT_FILE",
    "GIT_INDEX_FILE",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_REPLACE_REF_BASE",
    "GIT_PREFIX",
    "GIT_SHALLOW_FILE",
    "GIT_COMMON_DIR",
];

fn cmd_rev_parse(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    // Handle standalone modes first (may run outside a Git repository).
    if args.first().map(|s| s.as_str()) == Some("--parseopt") {
        return cmd_rev_parse_parseopt(&args[1..]);
    }
    if args.first().map(|s| s.as_str()) == Some("--sq-quote") {
        let mut out = String::new();
        for a in &args[1..] {
            out.push(' ');
            out.push_str(&sq_quote(a));
        }
        println!("{}", out);
        return Ok(0);
    }

    // Apply `-C` early; open repo lazily only when an option/arg actually needs it.
    Repo::apply_chdirs(opts)?;
    let cwd = env::current_dir()?;
    struct LazyRepo<'a> {
        repo: Option<Repo>,
        opts: &'a GlobalOpts,
        cwd: &'a Path,
    }
    let mut repo_cache = LazyRepo {
        repo: None,
        opts,
        cwd: &cwd,
    };
    fn get_repo<'a>(cache: &'a mut LazyRepo<'_>) -> Result<&'a Repo, CliError> {
        if cache.repo.is_none() {
            let mut opts_no_chdir = cache.opts.clone();
            opts_no_chdir.chdirs.clear();
            cache.repo = Some(Repo::open_at(&opts_no_chdir, cache.cwd)?);
        }
        Ok(cache.repo.as_ref().expect("initialized"))
    }

    // Options state
    let mut verify = false;
    let mut quiet = false;
    let mut short: Option<Option<usize>> = None;
    let mut symbolic = false;
    let mut symbolic_full_name = false;
    let mut abbrev_ref: Option<bool> = None; // Some(strict)
    let mut revs_only = false;
    let mut no_revs = false;
    let mut show_flags = true;
    let mut show_non_flags = true;
    let mut sq = false;
    let mut negated = false;
    let mut default_arg: Option<String> = None;
    let mut arg_prefix: Option<String> = None;
    let mut path_format_absolute: Option<bool> = None;
    let mut excludes: Vec<String> = Vec::new();
    let mut end_of_options = false;
    let mut seen_dashdash = false;
    let mut saw_any_rev = false;
    let mut saw_any_output = false;
    let mut saw_standalone_only = false;

    let mut out_lines: Vec<String> = Vec::new();
    let mut verify_args: Vec<String> = Vec::new();
    let mut non_revs: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();

        if seen_dashdash {
            if !revs_only {
                let p = if let Some(ref pfx) = arg_prefix {
                    format!("{}{}", pfx, arg)
                } else {
                    arg.to_string()
                };
                out_lines.push(p);
                saw_any_output = true;
            }
            i += 1;
            continue;
        }

        if verify {
            if !end_of_options {
                match arg {
                    "-q" | "--quiet" => {
                        quiet = true;
                        i += 1;
                        continue;
                    }
                    "--short" => {
                        short = Some(None);
                        i += 1;
                        continue;
                    }
                    s if s.starts_with("--short=") => {
                        let n = s["--short=".len()..].parse::<usize>().map_err(|_| {
                            CliError::fatal(format!("invalid --short value: {}", s))
                        })?;
                        short = Some(Some(n));
                        i += 1;
                        continue;
                    }
                    "--symbolic" => {
                        symbolic = true;
                        i += 1;
                        continue;
                    }
                    "--symbolic-full-name" => {
                        symbolic_full_name = true;
                        i += 1;
                        continue;
                    }
                    "--abbrev-ref" | "--abbrev-ref=loose" => {
                        abbrev_ref = Some(false);
                        i += 1;
                        continue;
                    }
                    "--abbrev-ref=strict" => {
                        abbrev_ref = Some(true);
                        i += 1;
                        continue;
                    }
                    "--default" => {
                        let val = args
                            .get(i + 1)
                            .ok_or_else(|| CliError::usage("--default requires an argument"))?;
                        default_arg = Some(val.clone());
                        i += 2;
                        continue;
                    }
                    "--end-of-options" => {
                        end_of_options = true;
                        i += 1;
                        continue;
                    }
                    "--" => {
                        seen_dashdash = true;
                        i += 1;
                        continue;
                    }
                    _ => {}
                }
            }
            verify_args.push(arg.to_string());
            i += 1;
            continue;
        }

        if !end_of_options && arg == "--" {
            seen_dashdash = true;
            if !revs_only && !no_revs {
                out_lines.push("--".to_string());
                saw_any_output = true;
            }
            i += 1;
            continue;
        }

        if !end_of_options && arg.starts_with('-') && arg != "-" {
            match arg {
                "--verify" => {
                    verify = true;
                    i += 1;
                    continue;
                }
                "-q" | "--quiet" => {
                    quiet = true;
                    i += 1;
                    continue;
                }
                "--short" => {
                    short = Some(None);
                    i += 1;
                    continue;
                }
                s if s.starts_with("--short=") => {
                    let n = s["--short=".len()..].parse::<usize>().map_err(|_| {
                        CliError::fatal(format!("invalid --short value: {}", s))
                    })?;
                    short = Some(Some(n));
                    i += 1;
                    continue;
                }
                "--symbolic" => {
                    symbolic = true;
                    i += 1;
                    continue;
                }
                "--symbolic-full-name" => {
                    symbolic_full_name = true;
                    i += 1;
                    continue;
                }
                "--abbrev-ref" | "--abbrev-ref=loose" => {
                    abbrev_ref = Some(false);
                    i += 1;
                    continue;
                }
                "--abbrev-ref=strict" => {
                    abbrev_ref = Some(true);
                    i += 1;
                    continue;
                }
                "--revs-only" => {
                    revs_only = true;
                    i += 1;
                    continue;
                }
                "--no-revs" => {
                    no_revs = true;
                    i += 1;
                    continue;
                }
                "--flags" => {
                    show_flags = true;
                    show_non_flags = false;
                    i += 1;
                    continue;
                }
                "--no-flags" => {
                    show_flags = false;
                    i += 1;
                    continue;
                }
                "--sq" => {
                    sq = true;
                    i += 1;
                    continue;
                }
                "--not" => {
                    negated = !negated;
                    i += 1;
                    continue;
                }
                "--default" => {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| CliError::usage("--default requires an argument"))?;
                    default_arg = Some(val.clone());
                    i += 2;
                    continue;
                }
                "--prefix" => {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| CliError::usage("--prefix requires an argument"))?;
                    arg_prefix = Some(val.clone());
                    i += 2;
                    continue;
                }
                "--end-of-options" => {
                    end_of_options = true;
                    i += 1;
                    continue;
                }
                "--path-format=absolute" => {
                    path_format_absolute = Some(true);
                    i += 1;
                    continue;
                }
                "--path-format=relative" => {
                    path_format_absolute = Some(false);
                    i += 1;
                    continue;
                }
                "--local-env-vars" => {
                    for v in LOCAL_ENV_VARS {
                        out_lines.push((*v).to_string());
                    }
                    saw_standalone_only = true;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--resolve-git-dir" => {
                    let target = args.get(i + 1).ok_or_else(|| {
                        CliError::usage("--resolve-git-dir requires a path argument")
                    })?;
                    let resolved = resolve_git_dir_arg(&cwd, Path::new(target))?;
                    out_lines.push(resolved.to_string_lossy().into_owned());
                    saw_standalone_only = true;
                    saw_any_output = true;
                    i += 2;
                    continue;
                }
                "--show-object-format"
                | "--show-object-format=storage"
                | "--show-object-format=input"
                | "--show-object-format=output" => {
                    let _ = get_repo(&mut repo_cache)?;
                    out_lines.push("sha1".to_string());
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                s if s.starts_with("--show-object-format=") => {
                    return Err(CliError::fatal(format!(
                        "unknown mode for --show-object-format: {}",
                        &s["--show-object-format=".len()..]
                    )));
                }
                "--git-dir" => {
                    let repo = get_repo(&mut repo_cache)?;
                    let formatted = format_git_dir_output(
                        opts,
                        repo,
                        &cwd,
                        path_format_absolute,
                    );
                    out_lines.push(formatted);
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--absolute-git-dir" => {
                    let repo = get_repo(&mut repo_cache)?;
                    let gd = fs::canonicalize(repo.paths().git_dir())
                        .unwrap_or_else(|_| normalize_path_lexical(repo.paths().git_dir()));
                    out_lines.push(gd.to_string_lossy().into_owned());
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--git-common-dir" => {
                    let repo = get_repo(&mut repo_cache)?;
                    let cd = repo.paths().common_dir();
                    let norm_cd = normalize_path_lexical(cd);
                    let norm_gd = normalize_path_lexical(repo.paths().git_dir());
                    let formatted = match path_format_absolute {
                        Some(true) => fs::canonicalize(cd)
                            .unwrap_or(norm_cd)
                            .to_string_lossy()
                            .into_owned(),
                        Some(false) => relative_path_between(&cwd, cd)
                            .to_string_lossy()
                            .into_owned(),
                        None => {
                            if norm_cd != norm_gd {
                                fs::canonicalize(cd)
                                    .unwrap_or(norm_cd)
                                    .to_string_lossy()
                                    .into_owned()
                            } else if let Some(ref explicit) = opts.git_dir {
                                explicit.to_string_lossy().into_owned()
                            } else if let Some(env_gd) =
                                env::var("GIT_DIR").ok().filter(|s| !s.is_empty())
                            {
                                env_gd
                            } else {
                                let norm_cwd = normalize_path_lexical(&cwd);
                                let canon_cwd =
                                    fs::canonicalize(&cwd).unwrap_or_else(|_| norm_cwd.clone());
                                let canon_gd =
                                    fs::canonicalize(cd).unwrap_or_else(|_| norm_cd.clone());
                                if canon_cwd == canon_gd {
                                    ".".to_string()
                                } else if let Some(wt) = repo.paths().work_tree() {
                                    let canon_wt = fs::canonicalize(wt)
                                        .unwrap_or_else(|_| normalize_path_lexical(wt));
                                    if canon_gd == canon_wt.join(".git")
                                        && !canon_cwd.starts_with(&canon_gd)
                                    {
                                        relative_path_between(&cwd, cd)
                                            .to_string_lossy()
                                            .into_owned()
                                    } else {
                                        canon_gd.to_string_lossy().into_owned()
                                    }
                                } else {
                                    canon_gd.to_string_lossy().into_owned()
                                }
                            }
                        }
                    };
                    out_lines.push(formatted);
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--git-path" => {
                    let rel = args
                        .get(i + 1)
                        .ok_or_else(|| CliError::usage("--git-path requires a path argument"))?;
                    let repo = get_repo(&mut repo_cache)?;
                    let base = if is_worktree_specific_git_path(rel) {
                        repo.paths().git_dir()
                    } else {
                        repo.paths().common_dir()
                    };
                    let norm_cd = normalize_path_lexical(repo.paths().common_dir());
                    let norm_gd = normalize_path_lexical(repo.paths().git_dir());
                    let joined = normalize_path_lexical(&base.join(rel));
                    let formatted = match path_format_absolute {
                        Some(true) => {
                            let canon_base = fs::canonicalize(base)
                                .unwrap_or_else(|_| normalize_path_lexical(base));
                            normalize_path_lexical(&canon_base.join(rel))
                                .to_string_lossy()
                                .into_owned()
                        }
                        Some(false) => relative_path_between(&cwd, &joined)
                            .to_string_lossy()
                            .into_owned(),
                        None => {
                            if norm_cd != norm_gd {
                                // Inside a linked worktree, Git formats `--git-path` using the
                                // absolute git_dir/common_dir path (`t2402.3`).
                                let canon_base = fs::canonicalize(base)
                                    .unwrap_or_else(|_| normalize_path_lexical(base));
                                normalize_path_lexical(&canon_base.join(rel))
                                    .to_string_lossy()
                                    .into_owned()
                            } else if let Some(ref explicit) = opts.git_dir {
                                normalize_path_lexical(&explicit.join(rel))
                                    .to_string_lossy()
                                    .into_owned()
                            } else if let Some(env_gd) =
                                env::var("GIT_DIR").ok().filter(|s| !s.is_empty())
                            {
                                normalize_path_lexical(&Path::new(&env_gd).join(rel))
                                    .to_string_lossy()
                                    .into_owned()
                            } else {
                                relative_path_between(&cwd, &joined)
                                    .to_string_lossy()
                                    .into_owned()
                            }
                        }
                    };
                    out_lines.push(formatted);
                    saw_any_output = true;
                    i += 2;
                    continue;
                }
                "--is-inside-git-dir" => {
                    let repo = get_repo(&mut repo_cache)?;
                    let inside = is_path_inside(&cwd, repo.paths().git_dir());
                    out_lines.push(if inside { "true" } else { "false" }.to_string());
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--is-inside-work-tree" => {
                    let repo = get_repo(&mut repo_cache)?;
                    let inside = match repo.paths().work_tree() {
                        Some(wt) => is_path_inside(&cwd, wt),
                        None => false,
                    };
                    out_lines.push(if inside { "true" } else { "false" }.to_string());
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--is-bare-repository" => {
                    let repo = get_repo(&mut repo_cache)?;
                    out_lines.push(if repo.paths().is_bare() { "true" } else { "false" }.to_string());
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--is-shallow-repository" => {
                    let repo = get_repo(&mut repo_cache)?;
                    let shallow = repo.paths().common_dir().join("shallow").exists();
                    out_lines.push(if shallow { "true" } else { "false" }.to_string());
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--show-toplevel" => {
                    let repo = get_repo(&mut repo_cache)?;
                    let wt = repo.work_tree()?;
                    let formatted = match path_format_absolute {
                        Some(false) => relative_path_between(&cwd, wt)
                            .to_string_lossy()
                            .into_owned(),
                        _ => normalize_path_lexical(wt).to_string_lossy().into_owned(),
                    };
                    out_lines.push(formatted);
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--show-prefix" => {
                    let repo = get_repo(&mut repo_cache)?;
                    out_lines.push(repo.prefix().to_string());
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--show-cdup" => {
                    let repo = get_repo(&mut repo_cache)?;
                    let depth = repo
                        .prefix()
                        .split('/')
                        .filter(|s| !s.is_empty())
                        .count();
                    let mut s = String::new();
                    for _ in 0..depth {
                        s.push_str("../");
                    }
                    out_lines.push(s);
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--show-superproject-working-tree" => {
                    let _ = get_repo(&mut repo_cache)?;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--shared-index-path" => {
                    let _ = get_repo(&mut repo_cache)?;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--all" => {
                    let repo = get_repo(&mut repo_cache)?;
                    let list = collect_all_refs(repo.refs(), &excludes, None)?;
                    excludes.clear();
                    for (name, oid) in list {
                        out_lines.push(format_rev_parse_item(
                            repo,
                            &oid,
                            Some(&name),
                            negated,
                            short,
                            symbolic,
                            symbolic_full_name,
                            abbrev_ref,
                        ));
                    }
                    saw_any_rev = true;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--branches" => {
                    let repo = get_repo(&mut repo_cache)?;
                    let list = collect_refs_for_prefix(repo.refs(), "refs/heads/", None, &excludes)?;
                    excludes.clear();
                    for (name, oid) in list {
                        out_lines.push(format_rev_parse_item(
                            repo,
                            &oid,
                            Some(&name),
                            negated,
                            short,
                            symbolic,
                            symbolic_full_name,
                            abbrev_ref,
                        ));
                    }
                    saw_any_rev = true;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                s if s.starts_with("--branches=") => {
                    let pat = &s["--branches=".len()..];
                    let repo = get_repo(&mut repo_cache)?;
                    let list =
                        collect_refs_for_prefix(repo.refs(), "refs/heads/", Some(pat), &excludes)?;
                    excludes.clear();
                    for (name, oid) in list {
                        out_lines.push(format_rev_parse_item(
                            repo,
                            &oid,
                            Some(&name),
                            negated,
                            short,
                            symbolic,
                            symbolic_full_name,
                            abbrev_ref,
                        ));
                    }
                    saw_any_rev = true;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--tags" => {
                    let repo = get_repo(&mut repo_cache)?;
                    let list = collect_refs_for_prefix(repo.refs(), "refs/tags/", None, &excludes)?;
                    excludes.clear();
                    for (name, oid) in list {
                        out_lines.push(format_rev_parse_item(
                            repo,
                            &oid,
                            Some(&name),
                            negated,
                            short,
                            symbolic,
                            symbolic_full_name,
                            abbrev_ref,
                        ));
                    }
                    saw_any_rev = true;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                s if s.starts_with("--tags=") => {
                    let pat = &s["--tags=".len()..];
                    let repo = get_repo(&mut repo_cache)?;
                    let list =
                        collect_refs_for_prefix(repo.refs(), "refs/tags/", Some(pat), &excludes)?;
                    excludes.clear();
                    for (name, oid) in list {
                        out_lines.push(format_rev_parse_item(
                            repo,
                            &oid,
                            Some(&name),
                            negated,
                            short,
                            symbolic,
                            symbolic_full_name,
                            abbrev_ref,
                        ));
                    }
                    saw_any_rev = true;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--remotes" => {
                    let repo = get_repo(&mut repo_cache)?;
                    let list =
                        collect_refs_for_prefix(repo.refs(), "refs/remotes/", None, &excludes)?;
                    excludes.clear();
                    for (name, oid) in list {
                        out_lines.push(format_rev_parse_item(
                            repo,
                            &oid,
                            Some(&name),
                            negated,
                            short,
                            symbolic,
                            symbolic_full_name,
                            abbrev_ref,
                        ));
                    }
                    saw_any_rev = true;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                s if s.starts_with("--remotes=") => {
                    let pat = &s["--remotes=".len()..];
                    let repo = get_repo(&mut repo_cache)?;
                    let list = collect_refs_for_prefix(
                        repo.refs(),
                        "refs/remotes/",
                        Some(pat),
                        &excludes,
                    )?;
                    excludes.clear();
                    for (name, oid) in list {
                        out_lines.push(format_rev_parse_item(
                            repo,
                            &oid,
                            Some(&name),
                            negated,
                            short,
                            symbolic,
                            symbolic_full_name,
                            abbrev_ref,
                        ));
                    }
                    saw_any_rev = true;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                s if s.starts_with("--glob=") => {
                    let pat = &s["--glob=".len()..];
                    let repo = get_repo(&mut repo_cache)?;
                    let list = collect_refs_for_glob(repo.refs(), pat, &excludes, None)?;
                    excludes.clear();
                    for (name, oid) in list {
                        out_lines.push(format_rev_parse_item(
                            repo,
                            &oid,
                            Some(&name),
                            negated,
                            short,
                            symbolic,
                            symbolic_full_name,
                            abbrev_ref,
                        ));
                    }
                    saw_any_rev = true;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                "--bisect" => {
                    let repo = get_repo(&mut repo_cache)?;
                    if let Ok(Some(bad)) = repo.refs().resolve("refs/bisect/bad") {
                        out_lines.push(format_oid_with_short(repo, &bad, short));
                        saw_any_rev = true;
                        saw_any_output = true;
                    }
                    if let Ok(entries) = repo.refs().list("refs/bisect/good-") {
                        for ent in entries {
                            if let Some(good) = resolve_ref_entry(repo.refs(), &ent)? {
                                out_lines.push(format!(
                                    "^{}",
                                    format_oid_with_short(repo, &good, short)
                                ));
                                saw_any_rev = true;
                                saw_any_output = true;
                            }
                        }
                    }
                    i += 1;
                    continue;
                }
                s if s.starts_with("--exclude=") => {
                    excludes.push(s["--exclude=".len()..].to_string());
                    i += 1;
                    continue;
                }
                s if s.starts_with("--exclude-hidden=") => {
                    let sec = &s["--exclude-hidden=".len()..];
                    let repo = get_repo(&mut repo_cache)?;
                    let filt = hidden_ref_excludes(repo.config(), sec)?;
                    for rule in filt.rules {
                        if !rule.negated {
                            excludes.push(rule.pattern);
                        }
                    }
                    i += 1;
                    continue;
                }
                s if s.starts_with("--disambiguate=") => {
                    let prefix = &s["--disambiguate=".len()..];
                    if prefix.len() < 4 || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return Err(CliError::fatal(format!(
                            "invalid --disambiguate prefix '{}'",
                            prefix
                        )));
                    }
                    let repo = get_repo(&mut repo_cache)?;
                    let mut matches = repo.odb().resolve_prefix(prefix)?;
                    matches.sort();
                    matches.dedup();
                    for oid in matches {
                        out_lines.push(oid.to_hex());
                    }
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                s if s.starts_with("--since=") || s.starts_with("--after=") => {
                    let val = s.split_once('=').unwrap().1;
                    let ts = parse_git_date_now(val)?;
                    if show_flags {
                        out_lines.push(format!("--max-age={}", ts.seconds()));
                        saw_any_output = true;
                    }
                    i += 1;
                    continue;
                }
                s if s.starts_with("--until=") || s.starts_with("--before=") => {
                    let val = s.split_once('=').unwrap().1;
                    let ts = parse_git_date_now(val)?;
                    if show_flags {
                        out_lines.push(format!("--min-age={}", ts.seconds()));
                        saw_any_output = true;
                    }
                    i += 1;
                    continue;
                }
                _ => {
                    // Pass-through flag for shell scripts (unless --no-flags or --revs-only).
                    if show_flags && !revs_only {
                        out_lines.push(arg.to_string());
                        saw_any_output = true;
                    }
                    i += 1;
                    continue;
                }
            }
        }

        // Positional revision or non-rev argument.
        if !no_revs {
            let repo = get_repo(&mut repo_cache)?;
            let active_prefix = arg_prefix.as_deref().unwrap_or_else(|| repo.prefix());
            let rewritten_arg = rewrite_relative_tree_path(arg, active_prefix);
            let effective_arg = rewritten_arg.as_deref().unwrap_or(arg);
            let idx_view = load_index_view_if_needed(repo, effective_arg);
            let idx_ref = idx_view.as_ref().map(|v| v as &dyn IndexView);
            match emit_rev_parse_arg(
                repo,
                idx_ref,
                effective_arg,
                negated,
                short,
                symbolic,
                symbolic_full_name,
                abbrev_ref,
            ) {
                Ok(lines) => {
                    out_lines.extend(lines);
                    saw_any_rev = true;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                Err(err) => {
                    // Check if argument refers to an existing file relative to work_tree + active_prefix
                    if !revs_only {
                        if let Some(wt) = repo.paths().work_tree() {
                            let rel = if active_prefix.is_empty() {
                                arg.to_string()
                            } else {
                                format!("{}{}", active_prefix, arg)
                            };
                            if wt.join(&rel).exists() {
                                if show_non_flags {
                                    non_revs.push(rel);
                                    saw_any_output = true;
                                }
                                i += 1;
                                continue;
                            }
                        }
                    }
                    if revs_only {
                        i += 1;
                        continue;
                    }
                    return Err(err);
                }
            }
        } else if show_non_flags {
            let p = if let Some(ref pfx) = arg_prefix {
                format!("{}{}", pfx, arg)
            } else {
                arg.to_string()
            };
            non_revs.push(p);
        }
        i += 1;
    }

    if verify {
        let target = if verify_args.is_empty() {
            match default_arg {
                Some(ref d) => d.clone(),
                None => {
                    if quiet {
                        return Ok(1);
                    }
                    return Err(CliError::fatal("Needed a single revision"));
                }
            }
        } else if verify_args.len() > 1 {
            if quiet {
                return Ok(1);
            }
            return Err(CliError::fatal("Needed a single revision"));
        } else {
            verify_args[0].clone()
        };

        let repo = match get_repo(&mut repo_cache) {
            Ok(r) => r,
            Err(e) => {
                if quiet {
                    return Ok(1);
                }
                return Err(e);
            }
        };

        // `--verify --symbolic-full-name` or `--verify --abbrev-ref` may succeed even on unborn
        // branch if pointing to a valid ref, or resolve the object.
        let idx_view = load_index_view_if_needed(repo, &target);
        let idx_ref = idx_view.as_ref().map(|v| v as &dyn IndexView);

        // Reject ranges in --verify mode (upstream rejects `A..B`, `A...B`, `^A`).
        if target.starts_with('^') || split_range_expr(&target).is_some() {
            if quiet {
                return Ok(1);
            }
            return Err(CliError::fatal("Needed a single revision"));
        }

        let resolved = resolve_rev_extended(repo, idx_ref, &target)
            .or_else(|e| parse_bare_full_oid(&target).ok_or(e));
        match resolved {
            Ok(oid) => {
                // Note: `-q` with `--verify` only suppresses error messages on invalid revs;
                // valid revs still print to stdout!
                let full_ref = resolve_full_refname(repo, &target)?;
                if symbolic_full_name {
                    if let Some(ref rf) = full_ref {
                        println!("{}", rf);
                    }
                } else if let Some(strict) = abbrev_ref {
                    if let Some(ref rf) = full_ref {
                        println!("{}", abbreviate_refname(repo, rf, strict));
                    } else if target == "HEAD" || target == "@" {
                        println!("HEAD");
                    } else {
                        println!("{}", target);
                    }
                } else if symbolic {
                    println!("{}", target);
                } else {
                    println!("{}", format_oid_with_short(repo, &oid, short));
                }
                return Ok(0);
            }
            Err(_) => {
                if quiet {
                    return Ok(1);
                }
                return Err(CliError::fatal("Needed a single revision"));
            }
        }
    }

    // Apply `--default` if no revisions were provided.
    if !saw_any_rev && !no_revs {
        if let Some(ref def) = default_arg {
            let repo = get_repo(&mut repo_cache)?;
            let idx_view = load_index_view_if_needed(repo, def);
            let idx_ref = idx_view.as_ref().map(|v| v as &dyn IndexView);
            if let Ok(lines) = emit_rev_parse_arg(
                repo,
                idx_ref,
                def,
                negated,
                short,
                symbolic,
                symbolic_full_name,
                abbrev_ref,
            ) {
                out_lines.extend(lines);
                saw_any_output = true;
            }
        }
    }

    // Ensure zero-arg `git rev-parse` (or non-standalone invocations) still runs repo discovery
    // so invalid gitfiles and invalid `GIT_WORK_TREE` exit 128 (`t0002.2`, `t0002.3`, `t1501.38`).
    if repo_cache.repo.is_none() && !saw_standalone_only {
        let _ = get_repo(&mut repo_cache)?;
    }

    out_lines.extend(non_revs);

    let stdout = io::stdout();
    let mut w = BufWriter::new(stdout.lock());
    if sq {
        for line in &out_lines {
            write!(w, "{} ", sq_quote(line))?;
        }
        if !out_lines.is_empty() || saw_any_output {
            writeln!(w)?;
        }
    } else {
        for line in &out_lines {
            writeln!(w, "{}", line)?;
        }
    }
    w.flush()?;
    Ok(0)
}

fn format_oid_with_short(repo: &Repo, oid: &ObjectId, short: Option<Option<usize>>) -> String {
    match short {
        Some(len) => abbrev_oid(repo.odb(), repo.config(), oid, len),
        None => oid.to_hex(),
    }
}

#[allow(clippy::too_many_arguments)]
fn format_rev_parse_item(
    repo: &Repo,
    oid: &ObjectId,
    full_ref: Option<&str>,
    negated: bool,
    short: Option<Option<usize>>,
    symbolic: bool,
    symbolic_full_name: bool,
    abbrev_ref: Option<bool>,
) -> String {
    let prefix = if negated { "^" } else { "" };
    if symbolic_full_name {
        if let Some(rf) = full_ref {
            return format!("{}{}", prefix, rf);
        }
        return String::new();
    }
    if let Some(strict) = abbrev_ref {
        if let Some(rf) = full_ref {
            return format!("{}{}", prefix, abbreviate_refname(repo, rf, strict));
        }
    }
    if symbolic {
        if let Some(rf) = full_ref {
            let trimmed = rf
                .strip_prefix("refs/heads/")
                .or_else(|| rf.strip_prefix("refs/"))
                .unwrap_or(rf);
            return format!("{}{}", prefix, trimmed);
        }
    }
    format!("{}{}", prefix, format_oid_with_short(repo, oid, short))
}

/// Parses a bare 40-hex SHA-1 object id even when the object is not present in the ODB
/// (matching upstream `git rev-parse [--short] <40-hex>`, e.g. `t2203.17-18`).
fn parse_bare_full_oid(s: &str) -> Option<ObjectId> {
    if s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
        ObjectId::from_hex(s).ok()
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_rev_parse_arg(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    arg: &str,
    negated: bool,
    short: Option<Option<usize>>,
    symbolic: bool,
    symbolic_full_name: bool,
    abbrev_ref: Option<bool>,
) -> Result<Vec<String>, CliError> {
    let spec = match parse_rev_spec_extended(repo, index, arg) {
        Ok(s) => s,
        Err(err) => {
            let (raw_hex, is_neg) = if let Some(rest) = arg.strip_prefix('^') {
                (rest, !negated)
            } else {
                (arg, negated)
            };
            if let Some(oid) = parse_bare_full_oid(raw_hex) {
                let pfx = if is_neg { "^" } else { "" };
                if symbolic_full_name {
                    return Ok(Vec::new());
                }
                if abbrev_ref.is_some() || symbolic {
                    return Ok(vec![format!("{}{}", pfx, raw_hex)]);
                }
                return Ok(vec![format!(
                    "{}{}",
                    pfx,
                    format_oid_with_short(repo, &oid, short)
                )]);
            }
            return Err(err);
        }
    };
    let mut lines = Vec::new();

    // Handle symmetric range `A...B`: upstream emits B, A, and ^<merge-base>...
    if spec.symmetric {
        if let Some((lhs, rhs)) = spec.range {
            let bases = merge_base_all(repo.odb(), &lhs, &rhs)?;
            if negated {
                lines.push(format!("^{}", format_oid_with_short(repo, &rhs, short)));
                lines.push(format!("^{}", format_oid_with_short(repo, &lhs, short)));
                for b in bases {
                    lines.push(format_oid_with_short(repo, &b, short));
                }
            } else {
                lines.push(format_oid_with_short(repo, &rhs, short));
                lines.push(format_oid_with_short(repo, &lhs, short));
                for b in bases {
                    lines.push(format!("^{}", format_oid_with_short(repo, &b, short)));
                }
            }
            return Ok(lines);
        }
    }

    // Simple single-argument symbolic/abbrev handling
    if spec.include.len() + spec.exclude.len() == 1
        && (symbolic || symbolic_full_name || abbrev_ref.is_some())
    {
        let (raw_name, is_neg) = if let Some(rest) = arg.strip_prefix('^') {
            (rest, !negated)
        } else {
            (arg, negated)
        };
        let pfx = if is_neg { "^" } else { "" };
        let full_ref = resolve_full_refname(repo, raw_name)?;
        if symbolic_full_name {
            if let Some(rf) = full_ref {
                lines.push(format!("{}{}", pfx, rf));
            }
            return Ok(lines);
        }
        if let Some(strict) = abbrev_ref {
            if let Some(rf) = full_ref {
                lines.push(format!("{}{}", pfx, abbreviate_refname(repo, &rf, strict)));
            } else if raw_name == "HEAD" || raw_name == "@" {
                lines.push(format!("{}HEAD", pfx));
            } else {
                lines.push(format!("{}{}", pfx, raw_name));
            }
            return Ok(lines);
        }
        if symbolic {
            lines.push(format!("{}{}", pfx, raw_name));
            return Ok(lines);
        }
    }

    for id in &spec.include {
        let pfx = if negated { "^" } else { "" };
        lines.push(format!("{}{}", pfx, format_oid_with_short(repo, id, short)));
    }
    for id in &spec.exclude {
        let pfx = if negated { "" } else { "^" };
        lines.push(format!("{}{}", pfx, format_oid_with_short(repo, id, short)));
    }
    Ok(lines)
}

fn format_git_dir_output(
    opts: &GlobalOpts,
    repo: &Repo,
    cwd: &Path,
    path_format_absolute: Option<bool>,
) -> String {
    let gd = repo.paths().git_dir();
    if path_format_absolute == Some(true) {
        return normalize_path_lexical(gd).to_string_lossy().into_owned();
    }
    if path_format_absolute == Some(false) {
        return relative_path_between(cwd, gd).to_string_lossy().into_owned();
    }
    // Upstream default: if GIT_DIR / --git-dir was explicitly set, echo it as given;
    // else if cwd == work_tree and git_dir == cwd/.git, print ".git";
    // else if cwd == git_dir (bare or inside .git root), print ".";
    // else print absolute git_dir.
    if let Some(ref explicit) = opts.git_dir {
        return explicit.to_string_lossy().into_owned();
    }
    if let Ok(env_gd) = env::var("GIT_DIR") {
        if !env_gd.is_empty() {
            return env_gd;
        }
    }
    let norm_cwd = normalize_path_lexical(cwd);
    let norm_gd = normalize_path_lexical(gd);
    if norm_cwd == norm_gd {
        return ".".to_string();
    }
    if norm_gd == norm_cwd.join(".git") {
        return ".git".to_string();
    }
    norm_gd.to_string_lossy().into_owned()
}

fn is_path_inside(child: &Path, parent: &Path) -> bool {
    let c = fs::canonicalize(child).unwrap_or_else(|_| normalize_path_lexical(child));
    let p = fs::canonicalize(parent).unwrap_or_else(|_| normalize_path_lexical(parent));
    c == p || c.starts_with(&p)
}

fn resolve_git_dir_arg(cwd: &Path, target: &Path) -> Result<PathBuf, CliError> {
    let full = if target.is_absolute() {
        target.to_path_buf()
    } else {
        cwd.join(target)
    };
    let meta = fs::metadata(&full).map_err(|_| {
        CliError::fatal(format!("not a gitdir '{}'", target.display()))
    })?;
    if meta.is_file() {
        let text = fs::read_to_string(&full).map_err(|e| CliError::fatal(e.to_string()))?;
        let line = text.lines().next().unwrap_or("").trim_end_matches('\r');
        let Some(rest) = line.strip_prefix("gitdir:") else {
            return Err(CliError::fatal(format!(
                "invalid gitfile format: {}",
                target.display()
            )));
        };
        let p = PathBuf::from(rest.trim());
        let resolved = if p.is_absolute() {
            normalize_path_lexical(&p)
        } else {
            normalize_path_lexical(&full.parent().unwrap_or(cwd).join(p))
        };
        if resolved.join("HEAD").exists() && resolved.join("objects").is_dir() {
            return Ok(resolved);
        }
        return Err(CliError::fatal(format!(
            "not a git repository: {}",
            resolved.display()
        )));
    }
    if meta.is_dir() && full.join("HEAD").exists() && full.join("objects").is_dir() {
        return Ok(normalize_path_lexical(&full));
    }
    Err(CliError::fatal(format!(
        "not a gitdir '{}'",
        target.display()
    )))
}

/// Implements `git rev-parse --parseopt` (stdin spec parser for shell scripts).
fn cmd_rev_parse_parseopt(args: &[String]) -> Result<i32, CliError> {
    let mut keep_dashdash = false;
    let mut stop_at_non_option = false;
    let mut stuck_long = false;
    let mut idx = 0usize;

    while idx < args.len() {
        match args[idx].as_str() {
            "--keep-dashdash" => keep_dashdash = true,
            "--stop-at-non-option" => stop_at_non_option = true,
            "--stuck-long" => stuck_long = true,
            "--" => {
                idx += 1;
                break;
            }
            _ => break,
        }
        idx += 1;
    }
    let user_args = &args[idx..];

    let mut stdin_buf = String::new();
    io::stdin().read_to_string(&mut stdin_buf)?;

    #[derive(Clone, Debug)]
    struct OptSpec {
        short: Option<char>,
        long: Option<String>,
        has_arg: bool,
        opt_arg: bool,
        negatable: bool,
        arg_hint: Option<String>,
        help: String,
    }

    let mut synopsis = Vec::new();
    let mut specs: Vec<OptSpec> = Vec::new();
    let mut in_opts = false;
    let mut section_headers: Vec<(usize, String)> = Vec::new();

    for raw_line in stdin_buf.lines() {
        if !in_opts {
            if raw_line.trim() == "--" {
                in_opts = true;
            } else {
                synopsis.push(raw_line.to_string());
            }
            continue;
        }
        let line = raw_line.trim_end();
        if line.is_empty() {
            continue;
        }
        // Group header line (starts with space)
        if line.starts_with(' ') || line.starts_with('\t') {
            section_headers.push((specs.len(), line.trim().to_string()));
            continue;
        }
        // Split spec token and help text (separated by whitespace)
        let (spec_part, help_part) = match line.find(|c: char| c.is_ascii_whitespace()) {
            Some(pos) => (&line[..pos], line[pos..].trim()),
            None => (line, ""),
        };
        let mut s = spec_part;
        let mut has_arg = false;
        let mut opt_arg = false;
        let mut negatable = true;
        // Trailing flags: `=`, `?`, `*`, `!`
        loop {
            if let Some(r) = s.strip_suffix('=') {
                has_arg = true;
                s = r;
            } else if let Some(r) = s.strip_suffix('?') {
                opt_arg = true;
                s = r;
            } else if let Some(r) = s.strip_suffix('!') {
                negatable = false;
                s = r;
            } else if let Some(r) = s.strip_suffix('*') {
                s = r;
            } else {
                break;
            }
        }
        let (names_part, arg_hint) = match s.split_once(' ') {
            Some((a, b)) => (a, Some(b.to_string())),
            None => (s, None),
        };
        let mut short = None;
        let mut long = None;
        for part in names_part.split(',') {
            if part.len() == 1 && short.is_none() {
                short = part.chars().next();
            } else if !part.is_empty() {
                long = Some(part.to_string());
            }
        }
        specs.push(OptSpec {
            short,
            long,
            has_arg,
            opt_arg,
            negatable,
            arg_hint,
            help: help_part.to_string(),
        });
    }

    let format_usage = || -> String {
        let mut msg = String::new();
        for (i, line) in synopsis.iter().enumerate() {
            if i == 0 {
                msg.push_str(&format!("usage: {}\n", line));
            } else if line.is_empty() {
                msg.push('\n');
            } else {
                msg.push_str(&format!("   or: {}\n", line));
            }
        }
        if !specs.is_empty() {
            msg.push('\n');
            for (idx, sp) in specs.iter().enumerate() {
                for (pos, hdr) in &section_headers {
                    if *pos == idx {
                        msg.push_str(&format!("{}\n", hdr));
                    }
                }
                let mut left = String::from("    ");
                if let Some(c) = sp.short {
                    left.push('-');
                    left.push(c);
                    if sp.long.is_some() {
                        left.push_str(", ");
                    }
                }
                if let Some(ref l) = sp.long {
                    left.push_str("--");
                    left.push_str(l);
                }
                if sp.has_arg || sp.opt_arg {
                    if let Some(ref h) = sp.arg_hint {
                        left.push(' ');
                        left.push_str(h);
                    } else {
                        left.push_str(" <arg>");
                    }
                }
                if sp.help.is_empty() {
                    msg.push_str(&format!("{}\n", left));
                } else {
                    msg.push_str(&format!("{:<26}{}\n", left, sp.help));
                }
            }
        }
        msg
    };

    let mut parsed_opts: Vec<String> = Vec::new();
    let mut parsed_pos: Vec<String> = Vec::new();
    let mut i = 0usize;
    let mut only_pos = false;

    while i < user_args.len() {
        let a = user_args[i].as_str();
        if only_pos {
            parsed_pos.push(a.to_string());
            i += 1;
            continue;
        }
        if a == "--" {
            only_pos = true;
            if keep_dashdash {
                parsed_pos.push("--".to_string());
            }
            i += 1;
            continue;
        }
        if a == "-h" || a == "--help-all" {
            let usage = format_usage();
            println!("cat <<\\EOF\n{}EOF\nexit 129", usage);
            return Ok(0);
        }
        if let Some(long_raw) = a.strip_prefix("--") {
            let (name, attached_val) = match long_raw.split_once('=') {
                Some((k, v)) => (k, Some(v)),
                None => (long_raw, None),
            };
            let (is_no, lookup_name) = if let Some(stripped) = name.strip_prefix("no-") {
                (true, stripped)
            } else {
                (false, name)
            };
            let matched = specs.iter().find(|sp| {
                sp.long.as_deref() == Some(name)
                    || (is_no && sp.negatable && sp.long.as_deref() == Some(lookup_name))
            });
            let Some(sp) = matched else {
                return Err(CliError::usage(format!("unknown option `{}`", a)));
            };
            let canonical = sp.long.as_deref().unwrap_or(name);
            let emitted_flag = if is_no && sp.long.as_deref() != Some(name) {
                format!("--no-{}", canonical)
            } else {
                format!("--{}", canonical)
            };
            if sp.has_arg && !is_no {
                let val = if let Some(v) = attached_val {
                    v.to_string()
                } else {
                    i += 1;
                    user_args
                        .get(i)
                        .ok_or_else(|| {
                            CliError::usage(format!("option `{}` requires a value", emitted_flag))
                        })?
                        .clone()
                };
                if stuck_long {
                    parsed_opts.push(format!("{}={}", emitted_flag, val));
                } else {
                    parsed_opts.push(emitted_flag);
                    parsed_opts.push(val);
                }
            } else if sp.opt_arg && !is_no {
                if let Some(v) = attached_val {
                    if stuck_long {
                        parsed_opts.push(format!("{}={}", emitted_flag, v));
                    } else {
                        parsed_opts.push(emitted_flag);
                        parsed_opts.push(v.to_string());
                    }
                } else {
                    parsed_opts.push(emitted_flag);
                }
            } else {
                parsed_opts.push(emitted_flag);
            }
            i += 1;
            continue;
        }
        if a.starts_with('-') && a.len() > 1 {
            let chars: Vec<char> = a[1..].chars().collect();
            let mut ci = 0usize;
            while ci < chars.len() {
                let ch = chars[ci];
                let Some(sp) = specs.iter().find(|sp| sp.short == Some(ch)) else {
                    return Err(CliError::usage(format!("unknown switch `{}`", ch)));
                };
                let flag = if stuck_long {
                    if let Some(ref l) = sp.long {
                        format!("--{}", l)
                    } else {
                        format!("-{}", ch)
                    }
                } else {
                    format!("-{}", ch)
                };
                if sp.has_arg {
                    let rest: String = chars[ci + 1..].iter().collect();
                    let val = if !rest.is_empty() {
                        rest
                    } else {
                        i += 1;
                        user_args
                            .get(i)
                            .ok_or_else(|| {
                                CliError::usage(format!("switch `{}` requires a value", ch))
                            })?
                            .clone()
                    };
                    if stuck_long && sp.long.is_some() {
                        parsed_opts.push(format!("{}={}", flag, val));
                    } else {
                        parsed_opts.push(flag);
                        parsed_opts.push(val);
                    }
                    break;
                } else if sp.opt_arg {
                    let rest: String = chars[ci + 1..].iter().collect();
                    if !rest.is_empty() {
                        if stuck_long && sp.long.is_some() {
                            parsed_opts.push(format!("{}={}", flag, rest));
                        } else {
                            parsed_opts.push(flag);
                            parsed_opts.push(rest);
                        }
                        break;
                    } else {
                        parsed_opts.push(flag);
                    }
                } else {
                    parsed_opts.push(flag);
                }
                ci += 1;
            }
            i += 1;
            continue;
        }

        // Positional argument
        if stop_at_non_option {
            only_pos = true;
        }
        parsed_pos.push(a.to_string());
        i += 1;
    }

    let mut out = String::from("set --");
    for o in &parsed_opts {
        out.push(' ');
        out.push_str(&sq_quote(o));
    }
    if !keep_dashdash || parsed_pos.first().map(|s| s.as_str()) != Some("--") {
        out.push_str(" --");
    }
    for p in &parsed_pos {
        out.push(' ');
        out.push_str(&sq_quote(p));
    }
    println!("{}", out);
    Ok(0)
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

// ===========================================================================
// Shared commit/walk helpers: decorations, pretty CLI formatting, patch-id,
// regex filtering, and WalkOpts parser.
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecorateMode {
    No,
    Short,
    Full,
    Auto,
}

#[derive(Clone, Debug)]
struct DecorationEntry {
    full_name: String,
    short_name: String,
    is_tag: bool,
    is_head: bool,
    head_target: Option<String>,
}

pub(crate) struct DecorationMap {
    by_oid: HashMap<ObjectId, Vec<DecorationEntry>>,
}

impl DecorationMap {
    fn build(
        repo: &Repo,
        include_pats: &[String],
        exclude_pats: &[String],
    ) -> Result<Self, CliError> {
        let mut by_oid: HashMap<ObjectId, Vec<DecorationEntry>> = HashMap::new();
        let refs = repo.refs();
        let odb = repo.odb();

        let head = refs.read_head()?;
        let mut head_target_ref: Option<String> = None;
        match &head {
            Head::Attached { refname, id } => {
                head_target_ref = Some(refname.clone());
                if let Ok(cid) = peel_to_commit(odb, id) {
                    let short = refname
                        .strip_prefix("refs/heads/")
                        .or_else(|| refname.strip_prefix("refs/"))
                        .unwrap_or(refname)
                        .to_string();
                    by_oid.entry(cid).or_default().push(DecorationEntry {
                        full_name: refname.clone(),
                        short_name: short,
                        is_tag: false,
                        is_head: true,
                        head_target: Some(refname.clone()),
                    });
                }
            }
            Head::Detached { id } => {
                if let Ok(cid) = peel_to_commit(odb, id) {
                    by_oid.entry(cid).or_default().push(DecorationEntry {
                        full_name: "HEAD".to_string(),
                        short_name: "HEAD".to_string(),
                        is_tag: false,
                        is_head: true,
                        head_target: None,
                    });
                }
            }
            Head::Unborn { .. } => {}
        }

        for entry in refs.list("refs/")? {
            let name = entry.name().as_str();
            if head_target_ref.as_deref() == Some(name) {
                continue;
            }
            if !include_pats.is_empty()
                && !include_pats.iter().any(|p| ref_pattern_matches(p, name))
            {
                continue;
            }
            if exclude_pats.iter().any(|p| ref_pattern_matches(p, name)) {
                continue;
            }
            let Some(oid) = resolve_ref_entry(refs, &entry)? else {
                continue;
            };
            let peeled = peel(odb, &oid, ObjectKind::Commit)
                .ok()
                .flatten()
                .unwrap_or(oid);
            let (is_tag, short_name) = if let Some(s) = name.strip_prefix("refs/tags/") {
                (true, s.to_string())
            } else if let Some(s) = name.strip_prefix("refs/heads/") {
                (false, s.to_string())
            } else if let Some(s) = name.strip_prefix("refs/remotes/") {
                (false, s.to_string())
            } else if let Some(s) = name.strip_prefix("refs/") {
                (false, s.to_string())
            } else {
                (false, name.to_string())
            };
            by_oid.entry(peeled).or_default().push(DecorationEntry {
                full_name: name.to_string(),
                short_name,
                is_tag,
                is_head: false,
                head_target: None,
            });
        }

        Ok(DecorationMap { by_oid })
    }

    fn format_for(
        &self,
        oid: &ObjectId,
        mode: DecorateMode,
        wrap_parens: bool,
        prefix: &str,
        suffix: &str,
        separator: &str,
        pointer: &str,
        tag_prefix: &str,
    ) -> String {
        if mode == DecorateMode::No {
            return String::new();
        }
        let Some(entries) = self.by_oid.get(oid) else {
            return String::new();
        };
        if entries.is_empty() {
            return String::new();
        }
        let full = mode == DecorateMode::Full;
        let mut parts = Vec::with_capacity(entries.len());
        for e in entries {
            if e.is_head {
                if let Some(ref target) = e.head_target {
                    let label = if full { target } else { &e.short_name };
                    parts.push(format!("HEAD{}{}", pointer, label));
                } else {
                    parts.push("HEAD".to_string());
                }
            } else if e.is_tag {
                let label = if full { &e.full_name } else { &e.short_name };
                parts.push(format!("{}{}", tag_prefix, label));
            } else {
                let label = if full { &e.full_name } else { &e.short_name };
                parts.push(label.to_string());
            }
        }
        let joined = parts.join(separator);
        if wrap_parens {
            format!("{}{}{}", prefix, joined, suffix)
        } else {
            joined
        }
    }

    fn is_decorated(&self, oid: &ObjectId) -> bool {
        self.by_oid
            .get(oid)
            .map(|v| !v.is_empty())
            .unwrap_or(false)
    }
}

fn expand_tabs_in_text(text: &str, tabwidth: usize) -> String {
    if tabwidth == 0 || !text.contains('\t') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + 16);
    for (idx, line) in text.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let mut col = 0usize;
        for ch in line.chars() {
            if ch == '\t' {
                let spaces = tabwidth - (col % tabwidth);
                for _ in 0..spaces {
                    out.push(' ');
                }
                col += spaces;
            } else {
                out.push(ch);
                col += 1;
            }
        }
    }
    out
}

pub(crate) fn escape_percent(s: &str) -> String {
    if s.contains('%') {
        s.replace('%', "%%")
    } else {
        s.to_string()
    }
}

fn parse_trailers_from_message(msg: &str) -> Vec<(String, String)> {
    let trimmed = msg.trim_end_matches('\n');
    let Some(last_para_start) = trimmed.rfind("\n\n").map(|p| p + 2).or(Some(0)) else {
        return Vec::new();
    };
    let block = &trimmed[last_para_start..];
    let mut trailers = Vec::new();
    for line in block.lines() {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            if !key.is_empty()
                && key
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            {
                trailers.push((key.to_string(), v.trim().to_string()));
            }
        }
    }
    trailers
}

/// Resolves `pretty.<name>` aliases from config (with cycle guard).
pub(crate) fn resolve_pretty_alias(config: &Config, name: &str) -> String {
    let mut cur = name.to_string();
    for _ in 0..16 {
        if matches!(
            cur.as_str(),
            "oneline" | "short" | "medium" | "full" | "fuller" | "raw" | "email" | "reference"
        ) || cur.starts_with("format:")
            || cur.starts_with("tformat:")
        {
            return cur;
        }
        let key = format!("pretty.{}", cur);
        match config.get(&key) {
            Some(val) => cur = val,
            None => return cur,
        }
    }
    cur
}

fn read_commit_note(repo: &Repo, oid: &ObjectId, notes_ref: Option<&str>) -> Option<String> {
    let refname = notes_ref
        .map(str::to_string)
        .or_else(|| repo.config().get("notes.displayref"))
        .or_else(|| repo.config().get("core.notesref"))
        .unwrap_or_else(|| "refs/notes/commits".to_string());
    let full_ref = if refname.starts_with("refs/") {
        refname
    } else {
        format!("refs/notes/{}", refname)
    };
    let notes_tip = repo.refs().resolve(&full_ref).ok().flatten()?;
    let tree_id = peel_to_tree(repo.odb(), &notes_tip).ok()?;
    let hex = oid.to_hex();
    // Look up both flat `<40hex>` and fanout `<2>/<38>` or `<2>/<2>/<36>`
    for candidate in [
        hex.clone(),
        format!("{}/{}", &hex[..2], &hex[2..]),
        format!("{}/{}/{}", &hex[..2], &hex[2..4], &hex[4..]),
    ] {
        if let Ok(Some(blob_id)) = lookup_tree_path_oid(repo.odb(), &tree_id, &candidate) {
            if let Ok(Some(obj)) = repo.odb().read(&blob_id) {
                if obj.kind() == ObjectKind::Blob {
                    return Some(String::from_utf8_lossy(obj.data()).into_owned());
                }
            }
        }
    }
    None
}

fn lookup_tree_path_oid(
    odb: &Odb,
    root_tree: &ObjectId,
    path: &str,
) -> Result<Option<ObjectId>, CliError> {
    let mut cur = *root_tree;
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    for (idx, part) in parts.iter().enumerate() {
        let Some(obj) = odb.read(&cur)? else {
            return Ok(None);
        };
        if obj.kind() != ObjectKind::Tree {
            return Ok(None);
        }
        let tree = Tree::parse(obj.data())?;
        let Some(ent) = tree.entries().iter().find(|e| e.name() == part.as_bytes()) else {
            return Ok(None);
        };
        if idx + 1 == parts.len() {
            return Ok(Some(*ent.id()));
        }
        cur = *ent.id();
    }
    Ok(Some(cur))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn format_commit_cli(
    repo: &Repo,
    commit: &Commit,
    oid: &ObjectId,
    format_spec: &str,
    pretty_opts: &PrettyOptions,
    abbrev_commit: bool,
    abbrev_req: Option<usize>,
    decorations: Option<&DecorationMap>,
    decorate_mode: DecorateMode,
    source_name: Option<&str>,
    mark: Option<char>,
    expand_tabs: Option<usize>,
    show_parents: bool,
    children_map: Option<&HashMap<ObjectId, Vec<ObjectId>>>,
    notes_opt: Option<Option<&str>>,
) -> Result<(String, bool), CliError> {
    // Returns `(formatted_text, is_tformat_or_named_line_terminated)`.
    let resolved_spec = resolve_pretty_alias(repo.config(), format_spec);
    let note_text = match notes_opt {
        Some(None) => None,
        Some(Some(r)) => read_commit_note(repo, oid, Some(r)),
        None => read_commit_note(repo, oid, None),
    };
    let ctx = PrettyContext {
        note: note_text.clone(),
        color: Some(false),
        now_seconds: None,
    };

    // Named presets
    match resolved_spec.as_str() {
        "reference" => {
            let short_oid = abbrev_oid(repo.odb(), repo.config(), oid, abbrev_req);
            let subj = commit
                .message()
                .lines()
                .next()
                .unwrap_or("")
                .trim_end_matches('\r');
            let date = format_timestamp(commit.author().when(), "short", None)?;
            return Ok((format!("{} ({}, {})", short_oid, subj, date), false));
        }
        "oneline" | "short" | "medium" | "full" | "fuller" | "raw" | "email" => {
            let mut popts = pretty_opts.clone();
            popts.abbrev = abbrev_oid(repo.odb(), repo.config(), oid, abbrev_req).len();
            let mut rendered =
                format_commit_with_context(commit, &resolved_spec, &popts, Some(oid), &ctx)?;

            // Apply --abbrev-commit, --parents, --children, --source, --decorate to the commit header line
            let display_oid = if abbrev_commit {
                abbrev_oid(repo.odb(), repo.config(), oid, abbrev_req)
            } else {
                oid.to_hex()
            };
            let full_hex = oid.to_hex();

            let mut header_extra = String::new();
            if show_parents {
                for p in commit.parents() {
                    let pid = if abbrev_commit {
                        abbrev_oid(repo.odb(), repo.config(), p, abbrev_req)
                    } else {
                        p.to_hex()
                    };
                    header_extra.push(' ');
                    header_extra.push_str(&pid);
                }
            }
            if let Some(cmap) = children_map {
                if let Some(ch) = cmap.get(oid) {
                    for c in ch {
                        let cid = if abbrev_commit {
                            abbrev_oid(repo.odb(), repo.config(), c, abbrev_req)
                        } else {
                            c.to_hex()
                        };
                        header_extra.push(' ');
                        header_extra.push_str(&cid);
                    }
                }
            }
            if let Some(src) = source_name {
                header_extra.push('\t');
                header_extra.push_str(src);
            }
            let dec = decorations
                .map(|d| d.format_for(oid, decorate_mode, true, " (", ")", ", ", " -> ", "tag: "))
                .unwrap_or_default();
            header_extra.push_str(&dec);

            let effective_tw = expand_tabs.unwrap_or_else(|| match resolved_spec.as_str() {
                "medium" | "full" | "fuller" => 8,
                _ => 0,
            });

            if resolved_spec == "oneline" {
                let mark_pfx = mark.map(|c| format!("{}", c)).unwrap_or_default();
                if let Some(rest) = rendered.strip_prefix(&full_hex) {
                    rendered = format!("{}{}{}{}", mark_pfx, display_oid, header_extra, rest);
                }
            } else if resolved_spec == "email" {
                if effective_tw > 0 {
                    let mut out_lines = Vec::new();
                    let mut in_body = false;
                    for line in rendered.split('\n') {
                        if !in_body && line.is_empty() {
                            in_body = true;
                            out_lines.push(line.to_string());
                        } else if in_body {
                            out_lines.push(expand_tabs_in_text(line, effective_tw));
                        } else {
                            out_lines.push(line.to_string());
                        }
                    }
                    rendered = out_lines.join("\n");
                }
            } else {
                let mark_pfx = mark.map(|c| format!("{} ", c)).unwrap_or_default();
                let prefix = format!("commit {}", full_hex);
                if let Some(rest) = rendered.strip_prefix(&prefix) {
                    rendered = format!(
                        "commit {}{}{}{}",
                        mark_pfx, display_oid, header_extra, rest
                    );
                }
                if effective_tw > 0 {
                    // Expand tabs in the indented message body lines (lines starting with 4 spaces)
                    let mut out_lines = Vec::new();
                    let mut in_body = false;
                    for line in rendered.split('\n') {
                        if !in_body && line.is_empty() {
                            in_body = true;
                            out_lines.push(line.to_string());
                        } else if in_body && line.starts_with("    ") {
                            let expanded = expand_tabs_in_text(&line[4..], effective_tw);
                            out_lines.push(format!("    {}", expanded));
                        } else {
                            out_lines.push(line.to_string());
                        }
                    }
                    rendered = out_lines.join("\n");
                }
                if let Some(ref nt) = note_text {
                    if !nt.is_empty() && notes_opt != Some(None) {
                        rendered.push_str("\n\nNotes:\n");
                        for line in nt.trim_end_matches('\n').lines() {
                            rendered.push_str("    ");
                            rendered.push_str(line);
                            rendered.push('\n');
                        }
                        while rendered.ends_with('\n') {
                            rendered.pop();
                        }
                    }
                }
            }
            return Ok((rendered, false));
        }
        _ => {}
    }

    // Custom format: `format:<tpl>`, `tformat:<tpl>`, or raw `<tpl>` (defaults to tformat in --format)
    let (is_tformat, tpl) = if let Some(rest) = resolved_spec.strip_prefix("format:") {
        (false, rest)
    } else if let Some(rest) = resolved_spec.strip_prefix("tformat:") {
        (true, rest)
    } else {
        (true, resolved_spec.as_str())
    };

    // Fast path for `%H` (used heavily by `log -n 200 --format=%H`)
    if tpl == "%H" {
        return Ok((oid.to_hex(), is_tformat));
    }

    // Pre-expand CLI-context placeholders (`%d`, `%D`, `%S`, `%m`, `%(decorate...)`, `%(trailers...)`,
    // `%h` with unique repo abbrev, `%p` with unique repo abbrev) before delegating to pretty crate.
    let expanded_tpl = pre_expand_cli_placeholders(
        repo,
        commit,
        oid,
        tpl,
        abbrev_req,
        decorations,
        decorate_mode,
        source_name,
        mark,
    );

    let mut popts = pretty_opts.clone();
    popts.abbrev = abbrev_oid(repo.odb(), repo.config(), oid, abbrev_req).len();
    let wrapped = format!("format:{}", expanded_tpl);
    let rendered = format_commit_with_context(commit, &wrapped, &popts, Some(oid), &ctx)?;
    Ok((rendered, is_tformat))
}

#[allow(clippy::too_many_arguments)]
fn pre_expand_cli_placeholders(
    repo: &Repo,
    commit: &Commit,
    oid: &ObjectId,
    tpl: &str,
    abbrev_req: Option<usize>,
    decorations: Option<&DecorationMap>,
    decorate_mode: DecorateMode,
    source_name: Option<&str>,
    mark: Option<char>,
) -> String {
    let bytes = tpl.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 32);
    let mut i = 0usize;

    while i < len {
        if bytes[i] != b'%' {
            let ch = tpl[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if i + 1 >= len {
            out.push('%');
            break;
        }
        if bytes[i + 1] == b'%' {
            out.push_str("%%");
            i += 2;
            continue;
        }

        // Check magic modifier (%+, %-, %<space>)
        let (magic, idx) = if matches!(bytes[i + 1], b'+' | b'-' | b' ') && i + 2 < len {
            (Some(bytes[i + 1]), i + 2)
        } else {
            (None, i + 1)
        };

        let apply_val = |out: &mut String, val: &str, magic: Option<u8>| {
            let esc = escape_percent(val);
            match magic {
                Some(b'+') => {
                    if !esc.is_empty() {
                        out.push('\n');
                        out.push_str(&esc);
                    }
                }
                Some(b' ') => {
                    if !esc.is_empty() {
                        out.push(' ');
                        out.push_str(&esc);
                    }
                }
                Some(b'-') => {
                    if esc.is_empty() {
                        while out.ends_with('\n') {
                            out.pop();
                        }
                    } else {
                        out.push_str(&esc);
                    }
                }
                _ => out.push_str(&esc),
            }
        };

        match bytes[idx] {
            b'h' => {
                let s = abbrev_oid(repo.odb(), repo.config(), oid, abbrev_req);
                apply_val(&mut out, &s, magic);
                i = idx + 1;
            }
            b'p' => {
                let s = commit
                    .parents()
                    .iter()
                    .map(|p| abbrev_oid(repo.odb(), repo.config(), p, abbrev_req))
                    .collect::<Vec<_>>()
                    .join(" ");
                apply_val(&mut out, &s, magic);
                i = idx + 1;
            }
            b't' => {
                let s = abbrev_oid(repo.odb(), repo.config(), commit.tree(), abbrev_req);
                apply_val(&mut out, &s, magic);
                i = idx + 1;
            }
            b'd' => {
                let eff_mode = if decorate_mode == DecorateMode::No {
                    DecorateMode::Short
                } else {
                    decorate_mode
                };
                let dec = decorations
                    .map(|d| d.format_for(oid, eff_mode, true, " (", ")", ", ", " -> ", "tag: "))
                    .unwrap_or_default();
                apply_val(&mut out, &dec, magic);
                i = idx + 1;
            }
            b'D' => {
                let eff_mode = if decorate_mode == DecorateMode::No {
                    DecorateMode::Short
                } else {
                    decorate_mode
                };
                let dec = decorations
                    .map(|d| d.format_for(oid, eff_mode, false, "", "", ", ", " -> ", "tag: "))
                    .unwrap_or_default();
                apply_val(&mut out, &dec, magic);
                i = idx + 1;
            }
            b'S' => {
                apply_val(&mut out, source_name.unwrap_or(""), magic);
                i = idx + 1;
            }
            b'm' => {
                let s = mark.map(|c| c.to_string()).unwrap_or_else(|| ">".to_string());
                apply_val(&mut out, &s, magic);
                i = idx + 1;
            }
            b'(' => {
                if let Some(close_rel) = tpl[idx + 1..].find(')') {
                    let atom = &tpl[idx + 1..idx + 1 + close_rel];
                    if atom == "decorate" || atom.starts_with("decorate:") {
                        let mut pfx = " (".to_string();
                        let mut sfx = ")".to_string();
                        let mut sep = ", ".to_string();
                        let mut ptr = " -> ".to_string();
                        let mut tag = "tag: ".to_string();
                        if let Some(opts_str) = atom.strip_prefix("decorate:") {
                            for kv in opts_str.split(',') {
                                if let Some((k, v)) = kv.split_once('=') {
                                    match k {
                                        "prefix" => pfx = v.to_string(),
                                        "suffix" => sfx = v.to_string(),
                                        "separator" => sep = v.to_string(),
                                        "pointer" => ptr = v.to_string(),
                                        "tag" => tag = v.to_string(),
                                        _ => {}
                                    }
                                }
                            }
                        }
                        let eff_mode = if decorate_mode == DecorateMode::No {
                            DecorateMode::Short
                        } else {
                            decorate_mode
                        };
                        let val = decorations
                            .map(|d| d.format_for(oid, eff_mode, true, &pfx, &sfx, &sep, &ptr, &tag))
                            .unwrap_or_default();
                        apply_val(&mut out, &val, magic);
                        i = idx + 1 + close_rel + 1;
                        continue;
                    }
                    if atom == "trailers" || atom.starts_with("trailers:") {
                        let trailers = parse_trailers_from_message(commit.message());
                        let mut only_val = false;
                        let mut filter_key: Option<String> = None;
                        let mut sep = "\n".to_string();
                        let mut key_value_sep = ": ".to_string();
                        if let Some(opts_str) = atom.strip_prefix("trailers:") {
                            for part in opts_str.split(',') {
                                if part == "valueonly" {
                                    only_val = true;
                                } else if let Some(k) = part.strip_prefix("key=") {
                                    filter_key = Some(k.to_ascii_lowercase());
                                } else if let Some(s) = part.strip_prefix("separator=") {
                                    sep = s.to_string();
                                } else if let Some(s) = part.strip_prefix("key_value_separator=") {
                                    key_value_sep = s.to_string();
                                }
                            }
                        }
                        let mut parts = Vec::new();
                        for (k, v) in trailers {
                            if let Some(ref fk) = filter_key {
                                if k.to_ascii_lowercase() != *fk {
                                    continue;
                                }
                            }
                            if only_val {
                                parts.push(v);
                            } else {
                                parts.push(format!("{}{}{}", k, key_value_sep, v));
                            }
                        }
                        let joined = if parts.is_empty() {
                            String::new()
                        } else {
                            format!("{}\n", parts.join(&sep))
                        };
                        apply_val(&mut out, &joined, magic);
                        i = idx + 1 + close_rel + 1;
                        continue;
                    }
                }
                // Unknown `%(...)` — pass through unchanged
                out.push('%');
                i += 1;
            }
            _ => {
                // Pass through intact for `format_commit_with_context`.
                out.push('%');
                i += 1;
            }
        }
    }

    out
}

/// Computes a commit's stable patch-id (matching `git patch-id --stable`) from its diff against
/// its first parent (or empty tree for root commits). Returns `None` for merge commits or
/// empty diffs.
fn compute_commit_patch_id(odb: &Odb, oid: &ObjectId) -> Result<Option<ObjectId>, CliError> {
    let Some(obj) = odb.read(oid)? else {
        return Ok(None);
    };
    if obj.kind() != ObjectKind::Commit {
        return Ok(None);
    }
    let commit = Commit::parse(obj.data())?;
    if commit.parents().len() > 1 {
        return Ok(None);
    }
    let parent_tree = if let Some(p) = commit.parents().first() {
        Some(peel_to_tree(odb, p)?)
    } else {
        None
    };
    let diff_opts = DiffOptions::default();
    let rename_opts = RenameOptions::default();
    let files = diff_trees_with_rename_options(
        odb,
        parent_tree.as_ref(),
        Some(commit.tree()),
        &diff_opts,
        Some(&rename_opts),
    )?;
    if files.is_empty() {
        return Ok(None);
    }

    let mut sum = [0u8; 20];
    let mut any_hunk = false;
    for file in &files {
        let mut h = Sha1::new();
        let old_p = file.old_path.as_deref().unwrap_or(b"/dev/null");
        let new_p = file.new_path.as_deref().unwrap_or(b"/dev/null");
        let old_s = String::from_utf8_lossy(old_p);
        let new_s = String::from_utf8_lossy(new_p);
        let hdr = format!("diff --git a/{} b/{}\n", old_s, new_s);
        feed_patch_id_line(&mut h, hdr.as_bytes(), false);
        let minus_hdr = if file.old_path.is_some() {
            format!("--- a/{}\n", old_s)
        } else {
            "--- /dev/null\n".to_string()
        };
        let plus_hdr = if file.new_path.is_some() {
            format!("+++ b/{}\n", new_s)
        } else {
            "+++ /dev/null\n".to_string()
        };
        feed_patch_id_line(&mut h, minus_hdr.as_bytes(), false);
        feed_patch_id_line(&mut h, plus_hdr.as_bytes(), false);
        let mut file_has_change = false;
        for hunk in &file.hunks {
            for line in &hunk.lines {
                let prefix = match line.kind {
                    LineKind::Context => b' ',
                    LineKind::Added => b'+',
                    LineKind::Removed => b'-',
                };
                let mut buf = Vec::with_capacity(line.content.len() + 1);
                buf.push(prefix);
                buf.extend_from_slice(&line.content);
                feed_patch_id_line(&mut h, &buf, false);
                file_has_change = true;
            }
        }
        if file_has_change {
            any_hunk = true;
            let digest = h.finish();
            add_sha1_to_sum(&mut sum, &digest);
        }
    }
    if !any_hunk {
        return Ok(None);
    }
    Ok(Some(ObjectId::from_bytes(sum)))
}

fn feed_patch_id_line(hasher: &mut Sha1, line: &[u8], verbatim: bool) {
    if verbatim {
        hasher.update(line);
        return;
    }
    let mut cleaned = Vec::with_capacity(line.len());
    for &b in line {
        if !matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c) {
            cleaned.push(b);
        }
    }
    hasher.update(&cleaned);
}

fn add_sha1_to_sum(sum: &mut [u8; 20], digest: &[u8; 20]) {
    let mut carry: u16 = 0;
    for i in 0..20 {
        let v = sum[i] as u16 + digest[i] as u16 + carry;
        sum[i] = (v & 0xff) as u8;
        carry = v >> 8;
    }
}

fn pattern_matches_text(
    text: &str,
    pattern: &str,
    ignore_case: bool,
    fixed_strings: bool,
    _extended_regexp: bool,
) -> Result<bool, CliError> {
    let gopts = GrepOptions {
        ignore_case,
        fixed_strings,
        ..GrepOptions::default()
    };
    let matches = grep_bytes("", text.as_bytes(), pattern, &gopts)?;
    Ok(!matches.is_empty())
}

// ===========================================================================
// Shared WalkOpts & revision argument parser for rev-list / log / whatchanged
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MissingMode {
    Error,
    AllowAny,
    Print,
    AllowPromisor,
}

#[derive(Clone, Debug)]
pub(crate) enum ObjectFilter {
    BlobNone,
    BlobLimit(u64),
    TreeDepth(usize),
    ObjectType(ObjectKind),
    Combine(Vec<ObjectFilter>),
}

impl ObjectFilter {
    fn parse(spec: &str) -> Result<Self, CliError> {
        if spec == "blob:none" {
            return Ok(ObjectFilter::BlobNone);
        }
        if let Some(lim) = spec.strip_prefix("blob:limit=") {
            let bytes = parse_size_unit(lim)?;
            return Ok(ObjectFilter::BlobLimit(bytes));
        }
        if let Some(depth_str) = spec.strip_prefix("tree:") {
            let d = depth_str
                .parse::<usize>()
                .map_err(|_| CliError::fatal(format!("invalid tree filter depth '{}'", spec)))?;
            return Ok(ObjectFilter::TreeDepth(d));
        }
        if let Some(kind_str) = spec.strip_prefix("object:type=") {
            let kind = match kind_str {
                "blob" => ObjectKind::Blob,
                "tree" => ObjectKind::Tree,
                "commit" => ObjectKind::Commit,
                "tag" => ObjectKind::Tag,
                _ => {
                    return Err(CliError::fatal(format!(
                        "invalid object type in filter '{}'",
                        spec
                    )));
                }
            };
            return Ok(ObjectFilter::ObjectType(kind));
        }
        if let Some(rest) = spec.strip_prefix("combine:") {
            let mut sub = Vec::new();
            for part in rest.split('+') {
                sub.push(ObjectFilter::parse(part)?);
            }
            return Ok(ObjectFilter::Combine(sub));
        }
        Err(CliError::fatal(format!("invalid filter-spec '{}'", spec)))
    }

    fn allows(&self, kind: ObjectKind, size: u64, tree_depth: usize) -> bool {
        match self {
            ObjectFilter::BlobNone => kind != ObjectKind::Blob,
            ObjectFilter::BlobLimit(limit) => kind != ObjectKind::Blob || size < *limit,
            ObjectFilter::TreeDepth(max_d) => match kind {
                ObjectKind::Commit | ObjectKind::Tag => true,
                ObjectKind::Tree => tree_depth < *max_d,
                ObjectKind::Blob => tree_depth < *max_d,
            },
            ObjectFilter::ObjectType(req) => kind == *req,
            ObjectFilter::Combine(filters) => {
                filters.iter().all(|f| f.allows(kind, size, tree_depth))
            }
        }
    }
}

fn parse_size_unit(raw: &str) -> Result<u64, CliError> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(CliError::fatal("empty size value"));
    }
    let last = s.as_bytes()[s.len() - 1];
    let (num_str, mult) = match last {
        b'k' | b'K' => (&s[..s.len() - 1], 1024u64),
        b'm' | b'M' => (&s[..s.len() - 1], 1024u64 * 1024),
        b'g' | b'G' => (&s[..s.len() - 1], 1024u64 * 1024 * 1024),
        _ => (s, 1u64),
    };
    let n = num_str
        .parse::<u64>()
        .map_err(|_| CliError::fatal(format!("invalid size value '{}'", raw)))?;
    Ok(n.saturating_mul(mult))
}

pub(crate) struct WalkOpts {
    pub(crate) include: Vec<ObjectId>,
    pub(crate) exclude: Vec<ObjectId>,
    pub(crate) symmetric: bool,
    pub(crate) left_tips: Vec<ObjectId>,
    pub(crate) right_tips: Vec<ObjectId>,
    pub(crate) source_map: HashMap<ObjectId, String>,

    pub(crate) order: Order,
    pub(crate) reverse: bool,
    pub(crate) max_count: Option<usize>,
    pub(crate) skip: usize,
    pub(crate) first_parent: bool,
    pub(crate) min_parents: Option<usize>,
    pub(crate) max_parents: Option<usize>,
    pub(crate) parents: bool,
    pub(crate) children: bool,
    pub(crate) no_walk: Option<bool>, // Some(sorted)
    pub(crate) boundary: bool,
    pub(crate) ancestry_path: Option<Option<ObjectId>>,
    pub(crate) full_history: bool,
    pub(crate) simplify_merges: bool,
    pub(crate) simplify_by_decoration: bool,
    pub(crate) dense: bool,
    pub(crate) sparse: bool,
    pub(crate) remove_empty: bool,

    pub(crate) left_right: bool,
    pub(crate) left_only: bool,
    pub(crate) right_only: bool,
    pub(crate) cherry_mark: bool,
    pub(crate) cherry_pick: bool,

    pub(crate) max_age: Option<i64>, // --since / --after (commit_time >= max_age)
    pub(crate) min_age: Option<i64>, // --until / --before (commit_time <= min_age)
    pub(crate) author_pats: Vec<String>,
    pub(crate) committer_pats: Vec<String>,
    pub(crate) grep_pats: Vec<String>,
    pub(crate) all_match: bool,
    pub(crate) invert_grep: bool,
    pub(crate) regexp_ignore_case: bool,
    pub(crate) fixed_strings: bool,
    pub(crate) extended_regexp: bool,

    pub(crate) pretty: Option<String>,
    pub(crate) oneline: bool,
    pub(crate) abbrev_commit: Option<bool>,
    pub(crate) abbrev: Option<usize>,
    pub(crate) date_format: Option<String>,
    pub(crate) header: bool,
    pub(crate) timestamp: bool,
    pub(crate) nul_sep: bool,
    pub(crate) commit_header: Option<bool>,
    pub(crate) expand_tabs: Option<usize>,
    pub(crate) notes: Option<Option<String>>,

    pub(crate) decorate: Option<DecorateMode>,
    pub(crate) decorate_refs: Vec<String>,
    pub(crate) decorate_refs_exclude: Vec<String>,
    pub(crate) source: bool,
    pub(crate) graph: bool,

    // rev-list specific
    pub(crate) count: bool,
    pub(crate) objects: bool,
    pub(crate) objects_edge: bool,
    pub(crate) objects_edge_aggressive: bool,
    pub(crate) no_object_names: bool,
    pub(crate) unpacked: bool,
    pub(crate) in_commit_order: bool,
    pub(crate) missing_mode: MissingMode,
    pub(crate) filter_spec: Option<ObjectFilter>,
    pub(crate) filter_print_omitted: bool,
    pub(crate) disk_usage: Option<bool>, // Some(human)
    pub(crate) verify_objects: bool,
    pub(crate) bisect: bool,
    pub(crate) bisect_vars: bool,
    pub(crate) bisect_all: bool,
    pub(crate) ignore_missing: bool,
    pub(crate) stdin: bool,
    pub(crate) saw_rev_arg: bool,

    // log / diff specific
    pub(crate) follow: bool,
    pub(crate) walk_reflogs: bool,
    pub(crate) raw_rev_args: Vec<String>,
    pub(crate) line_logs: Vec<String>,
    pub(crate) diff_opts: DiffCliOpts,
    pub(crate) pathspec_args: Vec<String>,
}

impl Default for WalkOpts {
    fn default() -> Self {
        WalkOpts {
            include: Vec::new(),
            exclude: Vec::new(),
            symmetric: false,
            left_tips: Vec::new(),
            right_tips: Vec::new(),
            source_map: HashMap::new(),
            order: Order::CommitDate,
            reverse: false,
            max_count: None,
            skip: 0,
            first_parent: false,
            min_parents: None,
            max_parents: None,
            parents: false,
            children: false,
            no_walk: None,
            boundary: false,
            ancestry_path: None,
            full_history: false,
            simplify_merges: false,
            simplify_by_decoration: false,
            dense: true,
            sparse: false,
            remove_empty: false,
            left_right: false,
            left_only: false,
            right_only: false,
            cherry_mark: false,
            cherry_pick: false,
            max_age: None,
            min_age: None,
            author_pats: Vec::new(),
            committer_pats: Vec::new(),
            grep_pats: Vec::new(),
            all_match: false,
            invert_grep: false,
            regexp_ignore_case: false,
            fixed_strings: false,
            extended_regexp: false,
            pretty: None,
            oneline: false,
            abbrev_commit: None,
            abbrev: None,
            date_format: None,
            header: false,
            timestamp: false,
            nul_sep: false,
            commit_header: None,
            expand_tabs: None,
            notes: None,
            decorate: None,
            decorate_refs: Vec::new(),
            decorate_refs_exclude: Vec::new(),
            source: false,
            graph: false,
            count: false,
            objects: false,
            objects_edge: false,
            objects_edge_aggressive: false,
            no_object_names: false,
            unpacked: false,
            in_commit_order: false,
            missing_mode: MissingMode::Error,
            filter_spec: None,
            filter_print_omitted: false,
            disk_usage: None,
            verify_objects: false,
            bisect: false,
            bisect_vars: false,
            bisect_all: false,
            ignore_missing: false,
            stdin: false,
            saw_rev_arg: false,
            follow: false,
            walk_reflogs: false,
            raw_rev_args: Vec::new(),
            line_logs: Vec::new(),
            diff_opts: DiffCliOpts::default(),
            pathspec_args: Vec::new(),
        }
    }
}

fn push_rev_spec_into_walk_opts(
    walk: &mut WalkOpts,
    spec: &RevSpec,
    negated: bool,
    label: Option<&str>,
) {
    if spec.symmetric {
        walk.symmetric = true;
        if let Some((lhs, rhs)) = spec.range {
            if negated {
                walk.exclude.push(lhs);
                walk.exclude.push(rhs);
            } else {
                walk.left_tips.push(lhs);
                walk.right_tips.push(rhs);
                walk.include.push(lhs);
                walk.include.push(rhs);
                if let Some(l) = label {
                    walk.source_map.entry(lhs).or_insert_with(|| l.to_string());
                    walk.source_map.entry(rhs).or_insert_with(|| l.to_string());
                }
            }
            return;
        }
    }
    if negated {
        for &id in &spec.include {
            walk.exclude.push(id);
        }
        for &id in &spec.exclude {
            walk.include.push(id);
            if let Some(l) = label {
                walk.source_map.entry(id).or_insert_with(|| l.to_string());
            }
        }
    } else {
        for &id in &spec.include {
            walk.include.push(id);
            if let Some(l) = label {
                walk.source_map.entry(id).or_insert_with(|| l.to_string());
            }
        }
        for &id in &spec.exclude {
            walk.exclude.push(id);
        }
    }
}

fn parse_walk_args(
    repo: &Repo,
    args: &[String],
    allow_diff_opts: bool,
) -> Result<WalkOpts, CliError> {
    let mut w = WalkOpts::default();
    let mut negated = false;
    let mut excludes: Vec<String> = Vec::new();
    let mut pending_hidden: Option<HiddenRefFilter> = None;
    let mut seen_dashdash = false;
    let mut end_of_options = false;
    let mut i = 0usize;

    while i < args.len() {
        let arg = args[i].as_str();
        if seen_dashdash {
            w.pathspec_args.push(arg.to_string());
            i += 1;
            continue;
        }
        if arg == "--" {
            seen_dashdash = true;
            i += 1;
            continue;
        }
        if !end_of_options && arg == "--end-of-options" {
            end_of_options = true;
            i += 1;
            continue;
        }

        if end_of_options {
            match parse_rev_spec_extended(repo, None, arg) {
                Ok(spec) => {
                    w.saw_rev_arg = true;
                    w.raw_rev_args.push(arg.to_string());
                    push_rev_spec_into_walk_opts(&mut w, &spec, negated, Some(arg));
                }
                Err(err) => {
                    if !w.ignore_missing {
                        let path_exists = repo
                            .paths()
                            .work_tree()
                            .map(|wt| wt.join(repo.prefix()).join(arg).exists())
                            .unwrap_or(false);
                        if path_exists {
                            w.pathspec_args.push(arg.to_string());
                            seen_dashdash = true;
                        } else {
                            return Err(err);
                        }
                    }
                }
            }
            i += 1;
            continue;
        }

        // Numeric shorthand `-<N>` (e.g. `-5`, `-200`)
        if arg.len() > 1
            && arg.starts_with('-')
            && arg[1..].bytes().all(|b| b.is_ascii_digit())
        {
            let n = arg[1..].parse::<usize>().map_err(|_| {
                CliError::usage(format!("invalid count '{}'", arg))
            })?;
            w.max_count = Some(n);
            i += 1;
            continue;
        }

        // Handle revwalk / log / rev-list flags first
        let mut consumed = true;
        match arg {
            "--not" => negated = !negated,
            "--count" => w.count = true,
            "--reverse" => w.reverse = true,
            "--topo-order" => w.order = Order::Topo,
            "--date-order" => w.order = Order::CommitDate,
            "--author-date-order" => w.order = Order::AuthorDate,
            "--first-parent" => w.first_parent = true,
            "-g" | "--walk-reflogs" => w.walk_reflogs = true,
            "--merges" => w.min_parents = Some(2),
            "--no-merges" => w.max_parents = Some(1),
            "--no-min-parents" => w.min_parents = None,
            "--no-max-parents" => w.max_parents = None,
            "--parents" => w.parents = true,
            "--children" => w.children = true,
            "--left-right" => w.left_right = true,
            "--left-only" => w.left_only = true,
            "--right-only" => w.right_only = true,
            "--cherry-mark" => w.cherry_mark = true,
            "--cherry-pick" => w.cherry_pick = true,
            "--cherry" => {
                w.right_only = true;
                w.cherry_mark = true;
                w.max_parents = Some(1);
            }
            "--boundary" => w.boundary = true,
            "--stdin" => w.stdin = true,
            "--objects" => w.objects = true,
            "--objects-edge" => {
                w.objects = true;
                w.objects_edge = true;
            }
            "--objects-edge-aggressive" => {
                w.objects = true;
                w.objects_edge = true;
                w.objects_edge_aggressive = true;
            }
            "--no-object-names" => w.no_object_names = true,
            "--object-names" => w.no_object_names = false,
            "--unpacked" => w.unpacked = true,
            "--in-commit-order" => w.in_commit_order = true,
            "--verify-objects" => {
                w.objects = true;
                w.verify_objects = true;
            }
            "--filter-print-omitted" => w.filter_print_omitted = true,
            "--disk-usage" => w.disk_usage = Some(false),
            "--disk-usage=human" => w.disk_usage = Some(true),
            "--ancestry-path" => w.ancestry_path = Some(None),
            "--full-history" => w.full_history = true,
            "--simplify-merges" => w.simplify_merges = true,
            "--simplify-by-decoration" => w.simplify_by_decoration = true,
            "--dense" => {
                w.dense = true;
                w.sparse = false;
            }
            "--sparse" => {
                w.sparse = true;
                w.dense = false;
            }
            "--remove-empty" => w.remove_empty = true,
            "--bisect" => w.bisect = true,
            "--bisect-vars" => {
                w.bisect = true;
                w.bisect_vars = true;
            }
            "--bisect-all" => {
                w.bisect = true;
                w.bisect_all = true;
            }
            "--ignore-missing" => w.ignore_missing = true,
            "--header" => w.header = true,
            "--timestamp" => w.timestamp = true,
            "--no-commit-header" => w.commit_header = Some(false),
            "--commit-header" => w.commit_header = Some(true),
            "--oneline" => {
                w.oneline = true;
                w.pretty = Some("oneline".to_string());
                w.abbrev_commit = Some(true);
            }
            "--abbrev-commit" => w.abbrev_commit = Some(true),
            "--no-abbrev-commit" => w.abbrev_commit = Some(false),
            "--no-walk" | "--no-walk=sorted" => w.no_walk = Some(true),
            "--no-walk=unsorted" => w.no_walk = Some(false),
            "--do-walk" => w.no_walk = None,
            "--all-match" => w.all_match = true,
            "--invert-grep" => w.invert_grep = true,
            "-i" | "--regexp-ignore-case" => w.regexp_ignore_case = true,
            "-F" | "--fixed-strings" => w.fixed_strings = true,
            "-E" | "--extended-regexp" => w.extended_regexp = true,
            "--basic-regexp" => {
                w.extended_regexp = false;
                w.fixed_strings = false;
            }
            "--decorate" | "--decorate=short" => w.decorate = Some(DecorateMode::Short),
            "--decorate=full" => w.decorate = Some(DecorateMode::Full),
            "--decorate=auto" => w.decorate = Some(DecorateMode::Auto),
            "--decorate=no" | "--no-decorate" => w.decorate = Some(DecorateMode::No),
            "--source" => w.source = true,
            "--graph" => w.graph = true,
            "--follow" => w.follow = true,
            "--expand-tabs" => w.expand_tabs = Some(8),
            "--no-expand-tabs" => w.expand_tabs = Some(0),
            "--notes" | "--show-notes" => w.notes = Some(Some("refs/notes/commits".to_string())),
            "--no-notes" | "--no-standard-notes" => w.notes = Some(None),
            "-z" => {
                w.nul_sep = true;
                w.diff_opts.nul_terminated = true;
            }
            "--all" => {
                w.saw_rev_arg = true;
                let list = collect_all_refs(repo.refs(), &excludes, pending_hidden.as_ref())?;
                excludes.clear();
                pending_hidden = None;
                for (name, oid) in list {
                    if negated {
                        w.exclude.push(oid);
                    } else {
                        w.include.push(oid);
                        w.source_map.entry(oid).or_insert(name);
                    }
                }
            }
            "--branches" => {
                if pending_hidden.is_some() {
                    return Err(CliError::new(
                        128,
                        "error: --exclude-hidden cannot be used together with --branches",
                    ));
                }
                w.saw_rev_arg = true;
                let list = collect_refs_for_prefix(repo.refs(), "refs/heads/", None, &excludes)?;
                excludes.clear();
                for (name, oid) in list {
                    if negated {
                        w.exclude.push(oid);
                    } else {
                        w.include.push(oid);
                        w.source_map.entry(oid).or_insert(name);
                    }
                }
            }
            "--tags" => {
                if pending_hidden.is_some() {
                    return Err(CliError::new(
                        128,
                        "error: --exclude-hidden cannot be used together with --tags",
                    ));
                }
                w.saw_rev_arg = true;
                let list = collect_refs_for_prefix(repo.refs(), "refs/tags/", None, &excludes)?;
                excludes.clear();
                for (name, oid) in list {
                    if negated {
                        w.exclude.push(oid);
                    } else {
                        w.include.push(oid);
                        w.source_map.entry(oid).or_insert(name);
                    }
                }
            }
            "--remotes" => {
                if pending_hidden.is_some() {
                    return Err(CliError::new(
                        128,
                        "error: --exclude-hidden cannot be used together with --remotes",
                    ));
                }
                w.saw_rev_arg = true;
                let list = collect_refs_for_prefix(repo.refs(), "refs/remotes/", None, &excludes)?;
                excludes.clear();
                for (name, oid) in list {
                    if negated {
                        w.exclude.push(oid);
                    } else {
                        w.include.push(oid);
                        w.source_map.entry(oid).or_insert(name);
                    }
                }
            }
            "-n" | "--max-count" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("-n requires an integer argument"))?;
                w.max_count = Some(val.parse::<usize>().map_err(|_| {
                    CliError::usage(format!("invalid --max-count '{}'", val))
                })?);
            }
            "--skip" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--skip requires an integer argument"))?;
                w.skip = val
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --skip '{}'", val)))?;
            }
            "--since" | "--after" | "--since-as-filter" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--since requires a date argument"))?;
                w.max_age = Some(parse_git_date_now(val)?.seconds());
            }
            "--until" | "--before" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--until requires a date argument"))?;
                w.min_age = Some(parse_git_date_now(val)?.seconds());
            }
            "--author" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--author requires a pattern"))?;
                w.author_pats.push(val.clone());
            }
            "--committer" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--committer requires a pattern"))?;
                w.committer_pats.push(val.clone());
            }
            "--grep" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--grep requires a pattern"))?;
                w.grep_pats.push(val.clone());
            }
            "--pretty" => {
                w.pretty = Some("medium".to_string());
            }
            "--format" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--format requires a value"))?;
                w.pretty = Some(val.clone());
            }
            "--date" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--date requires a format"))?;
                w.date_format = Some(val.clone());
            }
            "-L" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("-L requires a range:file argument"))?;
                w.line_logs.push(val.clone());
            }
            "--glob" => {
                i += 1;
                let pat = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--glob requires a pattern"))?;
                w.saw_rev_arg = true;
                let list = collect_refs_for_glob(repo.refs(), pat, &excludes, pending_hidden.as_ref())?;
                excludes.clear();
                pending_hidden = None;
                for (name, oid) in list {
                    if negated {
                        w.exclude.push(oid);
                    } else {
                        w.include.push(oid);
                        w.source_map.entry(oid).or_insert(name);
                    }
                }
            }
            "--exclude" => {
                i += 1;
                let pat = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--exclude requires a pattern"))?;
                excludes.push(pat.clone());
            }
            "--filter" => {
                i += 1;
                let spec = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("--filter requires a filter spec"))?;
                w.filter_spec = Some(ObjectFilter::parse(spec)?);
            }
            _ => {
                consumed = false;
            }
        }

        if consumed {
            i += 1;
            continue;
        }

        // Prefix-form options (`--foo=bar`, `-n5`, `-L...`)
        if let Some(rest) = arg.strip_prefix("--max-count=") {
            w.max_count = Some(rest.parse::<usize>().map_err(|_| {
                CliError::usage(format!("invalid --max-count '{}'", rest))
            })?);
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("-n") {
            if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                w.max_count = Some(rest.parse::<usize>().map_err(|_| {
                    CliError::usage(format!("invalid -n '{}'", rest))
                })?);
                i += 1;
                continue;
            }
        }
        if let Some(rest) = arg.strip_prefix("--skip=") {
            w.skip = rest
                .parse::<usize>()
                .map_err(|_| CliError::usage(format!("invalid --skip '{}'", rest)))?;
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--min-parents=") {
            let n = rest
                .parse::<i64>()
                .map_err(|_| CliError::usage(format!("invalid --min-parents '{}'", rest)))?;
            w.min_parents = if n <= 0 { None } else { Some(n as usize) };
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--max-parents=") {
            let n = rest
                .parse::<i64>()
                .map_err(|_| CliError::usage(format!("invalid --max-parents '{}'", rest)))?;
            w.max_parents = if n < 0 { None } else { Some(n as usize) };
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--pretty=") {
            w.pretty = Some(rest.to_string());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--format=") {
            w.pretty = Some(rest.to_string());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--date=") {
            w.date_format = Some(rest.to_string());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--abbrev=") {
            let n = rest
                .parse::<usize>()
                .map_err(|_| CliError::usage(format!("invalid --abbrev '{}'", rest)))?;
            w.abbrev = Some(n);
            w.diff_opts.abbrev = Some(n);
            i += 1;
            continue;
        }
        if arg == "--abbrev" {
            w.abbrev = Some(7);
            w.diff_opts.abbrev = Some(7);
            i += 1;
            continue;
        }
        if let Some(rest) = arg
            .strip_prefix("--since=")
            .or_else(|| arg.strip_prefix("--after="))
            .or_else(|| arg.strip_prefix("--since-as-filter="))
        {
            w.max_age = Some(parse_git_date_now(rest)?.seconds());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--until=").or_else(|| arg.strip_prefix("--before=")) {
            w.min_age = Some(parse_git_date_now(rest)?.seconds());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--max-age=") {
            w.max_age = Some(
                rest.parse::<i64>()
                    .map_err(|_| CliError::usage(format!("invalid --max-age '{}'", rest)))?,
            );
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--min-age=") {
            w.min_age = Some(
                rest.parse::<i64>()
                    .map_err(|_| CliError::usage(format!("invalid --min-age '{}'", rest)))?,
            );
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--author=") {
            w.author_pats.push(rest.to_string());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--committer=") {
            w.committer_pats.push(rest.to_string());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--grep=") {
            w.grep_pats.push(rest.to_string());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--branches=") {
            if pending_hidden.is_some() {
                return Err(CliError::new(
                    128,
                    "error: --exclude-hidden cannot be used together with --branches",
                ));
            }
            w.saw_rev_arg = true;
            let list =
                collect_refs_for_prefix(repo.refs(), "refs/heads/", Some(rest), &excludes)?;
            excludes.clear();
            for (name, oid) in list {
                if negated {
                    w.exclude.push(oid);
                } else {
                    w.include.push(oid);
                    w.source_map.entry(oid).or_insert(name);
                }
            }
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--tags=") {
            if pending_hidden.is_some() {
                return Err(CliError::new(
                    128,
                    "error: --exclude-hidden cannot be used together with --tags",
                ));
            }
            w.saw_rev_arg = true;
            let list = collect_refs_for_prefix(repo.refs(), "refs/tags/", Some(rest), &excludes)?;
            excludes.clear();
            for (name, oid) in list {
                if negated {
                    w.exclude.push(oid);
                } else {
                    w.include.push(oid);
                    w.source_map.entry(oid).or_insert(name);
                }
            }
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--remotes=") {
            if pending_hidden.is_some() {
                return Err(CliError::new(
                    128,
                    "error: --exclude-hidden cannot be used together with --remotes",
                ));
            }
            w.saw_rev_arg = true;
            let list =
                collect_refs_for_prefix(repo.refs(), "refs/remotes/", Some(rest), &excludes)?;
            excludes.clear();
            for (name, oid) in list {
                if negated {
                    w.exclude.push(oid);
                } else {
                    w.include.push(oid);
                    w.source_map.entry(oid).or_insert(name);
                }
            }
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--glob=") {
            w.saw_rev_arg = true;
            let list =
                collect_refs_for_glob(repo.refs(), rest, &excludes, pending_hidden.as_ref())?;
            excludes.clear();
            pending_hidden = None;
            for (name, oid) in list {
                if negated {
                    w.exclude.push(oid);
                } else {
                    w.include.push(oid);
                    w.source_map.entry(oid).or_insert(name);
                }
            }
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--exclude=") {
            excludes.push(rest.to_string());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--exclude-hidden=") {
            if pending_hidden.is_some() {
                return Err(CliError::fatal("--exclude-hidden= passed more than once"));
            }
            pending_hidden = Some(hidden_ref_excludes(repo.config(), rest)?);
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--decorate-refs=") {
            w.decorate_refs.push(rest.to_string());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--decorate-refs-exclude=") {
            w.decorate_refs_exclude.push(rest.to_string());
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--expand-tabs=") {
            let n = rest
                .parse::<usize>()
                .map_err(|_| CliError::usage(format!("invalid --expand-tabs '{}'", rest)))?;
            w.expand_tabs = Some(n);
            i += 1;
            continue;
        }
        if let Some(rest) = arg
            .strip_prefix("--notes=")
            .or_else(|| arg.strip_prefix("--show-notes="))
        {
            w.notes = Some(Some(rest.to_string()));
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--missing=") {
            w.missing_mode = match rest {
                "error" => MissingMode::Error,
                "allow-any" => MissingMode::AllowAny,
                "print" => MissingMode::Print,
                "allow-promisor" => MissingMode::AllowPromisor,
                _ => {
                    return Err(CliError::fatal(format!(
                        "invalid value for --missing: '{}'",
                        rest
                    )));
                }
            };
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--filter=") {
            w.filter_spec = Some(ObjectFilter::parse(rest)?);
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--ancestry-path=") {
            let cid = peel_to_commit(repo.odb(), &resolve_rev_extended(repo, None, rest)?)?;
            w.ancestry_path = Some(Some(cid));
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("-L") {
            if !rest.is_empty() {
                w.line_logs.push(rest.to_string());
                i += 1;
                continue;
            }
        }

        // Delegate diff options to cmd::diff::parse_diff_opt when allowed (log / whatchanged / show)
        if allow_diff_opts && arg.starts_with('-') && arg != "-" {
            if parse_diff_opt(args, &mut i, &mut w.diff_opts)? {
                continue;
            }
        }

        if arg.starts_with('-') && arg != "-" {
            return Err(CliError::usage(format!("unrecognized argument: {}", arg)));
        }

        // Positional revision or pathspec (when no `--` was seen yet).
        match parse_rev_spec_extended(repo, None, arg) {
            Ok(spec) => {
                w.saw_rev_arg = true;
                w.raw_rev_args.push(arg.to_string());
                push_rev_spec_into_walk_opts(&mut w, &spec, negated, Some(arg));
            }
            Err(err) => {
                if w.ignore_missing {
                    i += 1;
                    continue;
                }
                // If it exists as a path in the worktree (or looks like a file path in log),
                // treat this and subsequent positional args as pathspecs when allow_diff_opts.
                let path_exists = repo
                    .paths()
                    .work_tree()
                    .map(|wt| wt.join(repo.prefix()).join(arg).exists())
                    .unwrap_or(false);
                if path_exists {
                    w.pathspec_args.push(arg.to_string());
                    seen_dashdash = true;
                } else {
                    return Err(err);
                }
            }
        }
        i += 1;
    }

    // Read `--stdin` if requested.
    if w.stdin {
        let stdin = io::stdin();
        let mut in_paths = false;
        let mut stdin_negated = negated;
        for line_res in stdin.lock().lines() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if in_paths {
                w.pathspec_args.push(trimmed.to_string());
                continue;
            }
            if trimmed == "--" {
                in_paths = true;
                continue;
            }
            if trimmed == "--not" {
                stdin_negated = !stdin_negated;
                continue;
            }
            match parse_rev_spec_extended(repo, None, trimmed) {
                Ok(spec) => {
                    push_rev_spec_into_walk_opts(&mut w, &spec, stdin_negated, Some(trimmed));
                }
                Err(err) => {
                    if !w.ignore_missing {
                        return Err(err);
                    }
                }
            }
        }
    }

    Ok(w)
}

/// Fast-path commit counter for `rev-list --count <tip>` when no complex exclusions/filters are
/// needed. Parses only `parent <40-hex>` lines from commit objects without full commit/body
/// decoding or priority-queue sorting.
fn fast_count_reachable_commits(odb: &Odb, tips: &[ObjectId]) -> Result<usize, CliError> {
    let mut visited: HashSet<ObjectId> = HashSet::with_capacity(4096);
    let mut queue: VecDeque<ObjectId> = VecDeque::with_capacity(256);

    for tip in tips {
        let cid = match peel(odb, tip, ObjectKind::Commit)? {
            Some(c) => c,
            None => continue,
        };
        if visited.insert(cid) {
            queue.push_back(cid);
        }
    }

    while let Some(cid) = queue.pop_front() {
        let Some(obj) = odb.read(&cid)? else {
            return Err(CliError::fatal(format!("bad object {}", cid)));
        };
        if obj.kind() != ObjectKind::Commit {
            continue;
        }
        let data = obj.data();
        let mut pos = 0usize;
        while pos < data.len() {
            let line_end = data[pos..]
                .iter()
                .position(|&b| b == b'\n')
                .map(|p| pos + p)
                .unwrap_or(data.len());
            let line = &data[pos..line_end];
            if line.is_empty() {
                break;
            }
            if line.starts_with(b"parent ") && line.len() >= 47 {
                if let Ok(hex_str) = std::str::from_utf8(&line[7..47]) {
                    if let Ok(pid) = ObjectId::from_hex(hex_str) {
                        if visited.insert(pid) {
                            queue.push_back(pid);
                        }
                    }
                }
            } else if line.starts_with(b"author ") {
                break;
            }
            pos = line_end + 1;
        }
    }
    Ok(visited.len())
}

fn commit_passes_filters(
    commit: &Commit,
    w: &WalkOpts,
) -> Result<bool, CliError> {
    let ct = commit.committer().when().seconds();
    if let Some(max_age) = w.max_age {
        if ct < max_age {
            return Ok(false);
        }
    }
    if let Some(min_age) = w.min_age {
        if ct > min_age {
            return Ok(false);
        }
    }
    commit_passes_filters_ignoring_age(commit, w)
}

pub(crate) fn commit_passes_filters_ignoring_age(
    commit: &Commit,
    w: &WalkOpts,
) -> Result<bool, CliError> {
    let num_parents = commit.parents().len();
    if let Some(min_p) = w.min_parents {
        if num_parents < min_p {
            return Ok(false);
        }
    }
    if let Some(max_p) = w.max_parents {
        if num_parents > max_p {
            return Ok(false);
        }
    }
    if !w.author_pats.is_empty() {
        let author_str = format!("{} <{}>", commit.author().name(), commit.author().email());
        let mut any = false;
        for pat in &w.author_pats {
            if pattern_matches_text(
                &author_str,
                pat,
                w.regexp_ignore_case,
                w.fixed_strings,
                w.extended_regexp,
            )? {
                any = true;
                break;
            }
        }
        if !any {
            return Ok(false);
        }
    }
    if !w.committer_pats.is_empty() {
        let comm_str = format!(
            "{} <{}>",
            commit.committer().name(),
            commit.committer().email()
        );
        let mut any = false;
        for pat in &w.committer_pats {
            if pattern_matches_text(
                &comm_str,
                pat,
                w.regexp_ignore_case,
                w.fixed_strings,
                w.extended_regexp,
            )? {
                any = true;
                break;
            }
        }
        if !any {
            return Ok(false);
        }
    }
    if !w.grep_pats.is_empty() {
        let msg = commit.message();
        let matched = if w.all_match {
            let mut all_ok = true;
            for pat in &w.grep_pats {
                if !pattern_matches_text(
                    msg,
                    pat,
                    w.regexp_ignore_case,
                    w.fixed_strings,
                    w.extended_regexp,
                )? {
                    all_ok = false;
                    break;
                }
            }
            all_ok
        } else {
            let mut any_ok = false;
            for pat in &w.grep_pats {
                if pattern_matches_text(
                    msg,
                    pat,
                    w.regexp_ignore_case,
                    w.fixed_strings,
                    w.extended_regexp,
                )? {
                    any_ok = true;
                    break;
                }
            }
            any_ok
        };
        let keep = if w.invert_grep { !matched } else { matched };
        if !keep {
            return Ok(false);
        }
    }
    Ok(true)
}

fn has_post_commit_filters(w: &WalkOpts) -> bool {
    w.min_parents.is_some()
        || w.max_parents.is_some()
        || w.max_age.is_some()
        || w.min_age.is_some()
        || !w.author_pats.is_empty()
        || !w.committer_pats.is_empty()
        || !w.grep_pats.is_empty()
        || w.ancestry_path.is_some()
        || w.simplify_by_decoration
        || w.left_right
        || w.left_only
        || w.right_only
        || w.cherry_mark
        || w.cherry_pick
        || w.skip > 0
        || w.diff_opts.pickaxe_s.is_some()
        || w.diff_opts.pickaxe_g.is_some()
        || w.diff_opts.find_object.is_some()
}

/// Computes which commits belong to the left vs right side of a symmetric range (`A...B`), plus
/// patch-id equivalence when `--cherry-mark` / `--cherry-pick` is enabled.
struct SideInfo {
    side: HashMap<ObjectId, char>, // '<', '>', or '='
    omitted: HashSet<ObjectId>,
}

fn compute_symmetric_side_info(
    odb: &Odb,
    w: &WalkOpts,
    commits: &[ObjectId],
) -> Result<SideInfo, CliError> {
    let mut left_set: HashSet<ObjectId> = HashSet::new();
    let mut right_set: HashSet<ObjectId> = HashSet::new();

    if !w.left_tips.is_empty() || !w.right_tips.is_empty() {
        let mut wl = RevWalk::new(odb);
        for &l in &w.left_tips {
            wl.push(l);
        }
        for &r in &w.right_tips {
            wl.hide(r);
        }
        for id in wl.collect_all()? {
            left_set.insert(id);
        }

        let mut wr = RevWalk::new(odb);
        for &r in &w.right_tips {
            wr.push(r);
        }
        for &l in &w.left_tips {
            wr.hide(l);
        }
        for id in wr.collect_all()? {
            right_set.insert(id);
        }
    }

    let mut side: HashMap<ObjectId, char> = HashMap::new();
    let mut omitted: HashSet<ObjectId> = HashSet::new();

    for &cid in commits {
        if left_set.contains(&cid) {
            side.insert(cid, '<');
        } else if right_set.contains(&cid) {
            side.insert(cid, '>');
        }
    }

    if w.cherry_mark || w.cherry_pick {
        let mut left_pids: HashSet<ObjectId> = HashSet::new();
        let mut right_pids: HashSet<ObjectId> = HashSet::new();
        let mut commit_pids: HashMap<ObjectId, ObjectId> = HashMap::new();

        for &cid in commits {
            if let Some(pid) = compute_commit_patch_id(odb, &cid)? {
                commit_pids.insert(cid, pid);
                if left_set.contains(&cid) {
                    left_pids.insert(pid);
                } else if right_set.contains(&cid) {
                    right_pids.insert(pid);
                }
            }
        }

        for &cid in commits {
            if let Some(&pid) = commit_pids.get(&cid) {
                let is_dup = if left_set.contains(&cid) {
                    right_pids.contains(&pid)
                } else if right_set.contains(&cid) {
                    left_pids.contains(&pid)
                } else {
                    false
                };
                if is_dup {
                    if w.cherry_pick {
                        omitted.insert(cid);
                    } else if w.cherry_mark {
                        side.insert(cid, '=');
                    }
                }
            }
        }
    }

    if w.left_only {
        for &cid in commits {
            if side.get(&cid) == Some(&'>') {
                omitted.insert(cid);
            }
        }
    }
    if w.right_only {
        for &cid in commits {
            if side.get(&cid) == Some(&'<') {
                omitted.insert(cid);
            }
        }
    }

    Ok(SideInfo { side, omitted })
}

/// Filters commits to those on an ancestry path between excluded and included tips (or passing
/// through the optional anchor commit `--ancestry-path=<commit>`).
fn filter_ancestry_path(
    odb: &Odb,
    w: &WalkOpts,
    commits: Vec<ObjectId>,
) -> Result<Vec<ObjectId>, CliError> {
    let Some(anchor_opt) = w.ancestry_path else {
        return Ok(commits);
    };
    let bases: Vec<ObjectId> = match anchor_opt {
        Some(a) => vec![a],
        None => {
            let mut b = Vec::new();
            for e in &w.exclude {
                if let Ok(cid) = peel_to_commit(odb, e) {
                    b.push(cid);
                }
            }
            b
        }
    };
    if bases.is_empty() {
        return Ok(commits);
    }
    let mut out = Vec::new();
    for cid in commits {
        let mut ok = false;
        for b in &bases {
            if cid == *b || is_ancestor(odb, b, &cid)? {
                ok = true;
                break;
            }
        }
        if ok {
            out.push(cid);
        }
    }
    Ok(out)
}

// ===========================================================================
// 3. `rev-list`
// ===========================================================================

fn cmd_rev_list(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let w = parse_walk_args(&repo, args, false)?;

    if w.graph && w.no_walk.is_some() {
        return Err(CliError::fatal("cannot combine --no-walk with --graph"));
    }

    if w.walk_reflogs {
        return crate::cmd::reflog::run_rev_list_walk_reflogs(&repo, opts, &w);
    }

    if w.include.is_empty() && w.exclude.is_empty() && !w.stdin && !w.bisect && !w.saw_rev_arg {
        return Err(CliError::usage("usage: git rev-list [OPTION] <commit-id>..."));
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

    // Fast path: `rev-list --count <tip>` with no exclusions, pathspecs, or complex filters.
    if w.count
        && !w.objects
        && !w.bisect
        && w.exclude.is_empty()
        && !w.symmetric
        && !w.first_parent
        && w.max_count.is_none()
        && pathspec.is_none()
        && w.no_walk.is_none()
        && !has_post_commit_filters(&w)
    {
        let n = fast_count_reachable_commits(repo.odb(), &w.include)?;
        println!("{}", n);
        return Ok(0);
    }

    // `--bisect` / `--bisect-vars` / `--bisect-all`
    if w.bisect {
        return run_rev_list_bisect(&repo, &w);
    }

    // Build commit list (via `--no-walk` or `RevWalk`)
    let mut walk = RevWalk::new(repo.odb());
    let empty_tree = empty_tree_oid();
    for &id in &w.include {
        if id != empty_tree {
            walk.push(id);
        }
    }
    for &id in &w.exclude {
        if id != empty_tree {
            walk.hide(id);
        }
    }
    walk.set_order(w.order);
    walk.set_reverse(w.reverse);
    walk.set_first_parent(w.first_parent);
    walk.set_boundary(w.boundary);
    walk.set_symmetric(w.symmetric);
    if let Some(ps) = pathspec.clone() {
        walk.set_pathspec(Some(ps));
    }

    let can_stream_directly = w.no_walk.is_none()
        && !w.objects
        && !w.children
        && w.disk_usage.is_none()
        && !w.boundary
        && !has_post_commit_filters(&w);

    if can_stream_directly {
        if let Some(max) = w.max_count {
            walk.set_max_count(Some(max));
        }
        if w.count {
            let mut n = 0usize;
            while walk.next()?.is_some() {
                n += 1;
            }
            println!("{}", n);
            return Ok(0);
        }
        let stdout = io::stdout();
        let mut out = BufWriter::new(stdout.lock());
        let mut first = true;
        while let Some(cid) = walk.next()? {
            emit_rev_list_commit(&repo, &w, &cid, None, None, &mut first, &mut out)?;
        }
        out.flush()?;
        return Ok(0);
    }

    // Materialize commits when filters, --no-walk, --objects, --children, --boundary,
    // --left-right, --cherry*, --disk-usage, or --ancestry-path are active.
    let mut commits: Vec<ObjectId> = if let Some(sorted) = w.no_walk {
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
                let ta = read_commit_time(repo.odb(), a);
                let tb = read_commit_time(repo.odb(), b);
                tb.cmp(&ta)
            });
        }
        if w.reverse {
            list.reverse();
        }
        list
    } else {
        walk.collect_all()?
    };

    let boundaries: Vec<ObjectId> = if w.boundary && w.no_walk.is_none() {
        walk.boundary_commits().to_vec()
    } else {
        Vec::new()
    };

    // Ancestry-path filter
    commits = filter_ancestry_path(repo.odb(), &w, commits)?;

    // Simplify-by-decoration filter
    let dec_map_opt = if w.simplify_by_decoration || w.decorate.is_some() {
        Some(DecorationMap::build(
            &repo,
            &w.decorate_refs,
            &w.decorate_refs_exclude,
        )?)
    } else {
        None
    };
    if w.simplify_by_decoration {
        if let Some(ref dmap) = dec_map_opt {
            let tip_set: HashSet<ObjectId> = w.include.iter().copied().collect();
            commits.retain(|cid| {
                if dmap.is_decorated(cid) || tip_set.contains(cid) {
                    return true;
                }
                // Keep root commits
                repo.odb()
                    .read(cid)
                    .ok()
                    .flatten()
                    .and_then(|o| Commit::parse(o.data()).ok())
                    .map(|c| c.parents().is_empty())
                    .unwrap_or(false)
            });
        }
    }

    // Left-right / cherry-mark / cherry-pick
    let side_info = if w.left_right || w.left_only || w.right_only || w.cherry_mark || w.cherry_pick
    {
        Some(compute_symmetric_side_info(repo.odb(), &w, &commits)?)
    } else {
        None
    };

    // Apply per-commit filters (parents, age, author, committer, grep) + side omissions
    let mut filtered = Vec::with_capacity(commits.len());
    for cid in commits {
        if let Some(ref si) = side_info {
            if si.omitted.contains(&cid) {
                continue;
            }
        }
        if w.min_parents.is_some()
            || w.max_parents.is_some()
            || w.max_age.is_some()
            || w.min_age.is_some()
            || !w.author_pats.is_empty()
            || !w.committer_pats.is_empty()
            || !w.grep_pats.is_empty()
        {
            if let Some(obj) = repo.odb().read(&cid)? {
                if obj.kind() == ObjectKind::Commit {
                    let c = Commit::parse(obj.data())?;
                    if !commit_passes_filters(&c, &w)? {
                        continue;
                    }
                }
            }
        }
        filtered.push(cid);
    }

    // Apply `--skip` and `--max-count`
    if w.skip > 0 {
        if w.skip >= filtered.len() {
            filtered.clear();
        } else {
            filtered.drain(0..w.skip);
        }
    }
    if let Some(max) = w.max_count {
        filtered.truncate(max);
    }

    // `--objects` / `--disk-usage` / `--verify-objects`
    if w.objects || w.disk_usage.is_some() {
        return run_rev_list_objects(&repo, &w, &filtered, &boundaries, pathspec.as_ref());
    }

    // `--count`
    if w.count {
        if w.left_right {
            let mut left = 0usize;
            let mut right = 0usize;
            let mut same = 0usize;
            if let Some(ref si) = side_info {
                for cid in &filtered {
                    match si.side.get(cid) {
                        Some('<') => left += 1,
                        Some('>') => right += 1,
                        Some('=') => same += 1,
                        _ => {}
                    }
                }
            }
            if w.cherry_mark {
                println!("{}\t{}\t{}", left, right, same);
            } else {
                println!("{}\t{}", left, right);
            }
        } else {
            println!("{}", filtered.len());
        }
        return Ok(0);
    }

    // Build `--children` map if needed
    let children_map = if w.children {
        let mut cmap: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
        for &cid in &filtered {
            if let Some(obj) = repo.odb().read(&cid)? {
                if obj.kind() == ObjectKind::Commit {
                    if let Ok(c) = Commit::parse(obj.data()) {
                        for p in c.parents() {
                            cmap.entry(*p).or_default().push(cid);
                        }
                    }
                }
            }
        }
        Some(cmap)
    } else {
        None
    };

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut first = true;
    for cid in &filtered {
        let mark = side_info.as_ref().and_then(|si| si.side.get(cid).copied());
        emit_rev_list_commit(
            &repo,
            &w,
            cid,
            mark,
            children_map.as_ref(),
            &mut first,
            &mut out,
        )?;
    }
    if w.boundary {
        for bid in &boundaries {
            writeln!(out, "-{}", bid)?;
        }
    }
    out.flush()?;
    Ok(0)
}

fn read_commit_time(odb: &Odb, oid: &ObjectId) -> i64 {
    odb.read(oid)
        .ok()
        .flatten()
        .and_then(|o| Commit::parse(o.data()).ok())
        .map(|c| c.committer().when().seconds())
        .unwrap_or(0)
}

pub(crate) fn emit_rev_list_commit(
    repo: &Repo,
    w: &WalkOpts,
    cid: &ObjectId,
    mark: Option<char>,
    children_map: Option<&HashMap<ObjectId, Vec<ObjectId>>>,
    first: &mut bool,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let abbrev_commit = w.abbrev_commit.unwrap_or(false);
    let display_oid = if abbrev_commit {
        abbrev_oid(repo.odb(), repo.config(), cid, w.abbrev)
    } else {
        cid.to_hex()
    };

    if w.header {
        let obj = repo
            .odb()
            .read(cid)?
            .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;
        write!(out, "{}\n", display_oid)?;
        out.write_all(obj.data())?;
        out.write_all(&[0u8])?;
        *first = false;
        return Ok(());
    }

    if let Some(ref fmt) = w.pretty {
        let obj = repo
            .odb()
            .read(cid)?
            .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;
        let commit = Commit::parse(obj.data())?;
        let popts = PrettyOptions {
            abbrev: w.abbrev.unwrap_or(7),
            date_format: w.date_format.clone().unwrap_or_else(|| "default".to_string()),
            use_commit_tz: false,
            mailmap: false,
        };
        let is_named = matches!(
            fmt.as_str(),
            "oneline" | "short" | "medium" | "full" | "fuller" | "raw" | "email" | "reference"
        );
        let show_commit_hdr = match w.commit_header {
            Some(v) => v,
            None => !is_named && fmt != "oneline",
        };
        let (formatted, is_tformat) = format_commit_cli(
            repo,
            &commit,
            cid,
            fmt,
            &popts,
            abbrev_commit,
            w.abbrev,
            None,
            DecorateMode::No,
            w.source_map.get(cid).map(|s| s.as_str()),
            mark,
            w.expand_tabs,
            w.parents,
            children_map,
            None,
        )?;
        if show_commit_hdr {
            if !*first && !is_tformat {
                writeln!(out)?;
            }
            write!(out, "commit {}", display_oid)?;
            if w.parents {
                for p in commit.parents() {
                    write!(out, " {}", p)?;
                }
            }
            writeln!(out)?;
            write!(out, "{}", formatted)?;
            if is_tformat || !formatted.ends_with('\n') {
                writeln!(out)?;
            }
        } else {
            if !*first && !is_tformat && fmt != "oneline" {
                writeln!(out)?;
            }
            write!(out, "{}", formatted)?;
            writeln!(out)?;
        }
        *first = false;
        return Ok(());
    }

    // Default `rev-list` one-line output
    if w.timestamp {
        let ts = read_commit_time(repo.odb(), cid);
        write!(out, "{} ", ts)?;
    }
    if let Some(m) = mark {
        write!(out, "{}", m)?;
    }
    write!(out, "{}", display_oid)?;
    if w.parents {
        if let Some(obj) = repo.odb().read(cid)? {
            if obj.kind() == ObjectKind::Commit {
                if let Ok(c) = Commit::parse(obj.data()) {
                    for p in c.parents() {
                        let pid = if abbrev_commit {
                            abbrev_oid(repo.odb(), repo.config(), p, w.abbrev)
                        } else {
                            p.to_hex()
                        };
                        write!(out, " {}", pid)?;
                    }
                }
            }
        }
    }
    if let Some(cmap) = children_map {
        if let Some(ch) = cmap.get(cid) {
            for c in ch {
                let cid_str = if abbrev_commit {
                    abbrev_oid(repo.odb(), repo.config(), c, w.abbrev)
                } else {
                    c.to_hex()
                };
                write!(out, " {}", cid_str)?;
            }
        }
    }
    writeln!(out)?;
    *first = false;
    Ok(())
}

fn estimate_bisect_steps(all: usize) -> usize {
    if all < 3 {
        return 0;
    }
    let k = (usize::BITS - 1 - all.leading_zeros()) as usize;
    if 3 * all < (1usize << (k + 2)) {
        k - 1
    } else {
        k
    }
}

fn run_rev_list_bisect(repo: &Repo, w: &WalkOpts) -> Result<i32, CliError> {
    let mut bad_tips: Vec<ObjectId> = Vec::new();
    let mut good: Vec<ObjectId> = Vec::new();

    if w.include.is_empty() && w.exclude.is_empty() {
        // Default to refs/bisect/bad and refs/bisect/good-*
        if let Ok(Some(bad_oid)) = repo.refs().resolve("refs/bisect/bad") {
            if let Ok(cid) = peel_to_commit(repo.odb(), &bad_oid) {
                bad_tips.push(cid);
            }
        }
        if let Ok(entries) = repo.refs().list("refs/bisect/good-") {
            for ent in entries {
                if let Some(g_oid) = resolve_ref_entry(repo.refs(), &ent)? {
                    if let Ok(cid) = peel_to_commit(repo.odb(), &g_oid) {
                        good.push(cid);
                    }
                }
            }
        }
    } else {
        for &b in &w.include {
            bad_tips.push(peel_to_commit(repo.odb(), &b)?);
        }
        for &g in &w.exclude {
            if let Ok(cid) = peel_to_commit(repo.odb(), &g) {
                good.push(cid);
            }
        }
    }

    if bad_tips.is_empty() {
        return Ok(0);
    }

    // Compute candidate commits and their bisect weights (min(reach, total - reach))
    let mut walk = RevWalk::new(repo.odb());
    for &b in &bad_tips {
        walk.push(b);
    }
    for &g in &good {
        walk.hide(g);
    }
    if w.first_parent {
        walk.set_first_parent(true);
    }
    let candidates = walk.collect_all()?;
    if candidates.is_empty() {
        return Ok(0);
    }
    let total = candidates.len();
    let cand_set: HashSet<ObjectId> = candidates.iter().copied().collect();

    // Compute reachability count within candidate DAG for each commit.
    let mut parents_map: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
    for &cid in &candidates {
        if let Some(obj) = repo.odb().read(&cid)? {
            if let Ok(c) = Commit::parse(obj.data()) {
                let ps: Vec<ObjectId> = if w.first_parent {
                    c.parents().first().copied().into_iter().collect()
                } else {
                    c.parents().to_vec()
                };
                parents_map.insert(
                    cid,
                    ps.into_iter().filter(|p| cand_set.contains(p)).collect(),
                );
            }
        }
    }

    // Tuple: (oid, reach, dist)
    let mut scored: Vec<(ObjectId, usize, usize)> = Vec::with_capacity(total);
    for &cid in &candidates {
        // Count ancestors in candidate set (including self)
        let mut seen = HashSet::new();
        let mut stack = vec![cid];
        seen.insert(cid);
        while let Some(cur) = stack.pop() {
            if let Some(ps) = parents_map.get(&cur) {
                for &p in ps {
                    if seen.insert(p) {
                        stack.push(p);
                    }
                }
            }
        }
        let reach = seen.len();
        let dist = reach.min(total.saturating_sub(reach));
        scored.push((cid, reach, dist));
    }

    if w.bisect_all {
        let dec_map = DecorationMap::build(repo, &[], &[])?;
        scored.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.to_hex().cmp(&b.0.to_hex())));
        for (cid, _, dist) in &scored {
            let dec =
                dec_map.format_for(cid, DecorateMode::Short, false, "", "", ", ", " -> ", "tag: ");
            if dec.is_empty() {
                println!("{} (dist={})", cid, dist);
            } else {
                println!("{} ({}, dist={})", cid, dec, dist);
            }
        }
        return Ok(0);
    }

    if w.bisect_vars {
        // Prefer commits with reach <= total / 2 when tied on dist (matching Git bisect.c)
        scored.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| (b.1 <= total / 2).cmp(&(a.1 <= total / 2)))
        });
        let best = scored[0];
        let reaches = best.1 as isize;
        let all_i = total as isize;
        let good_cnt = all_i - reaches - 1;
        let bad_cnt = reaches - 1;
        let nr = good_cnt.max(bad_cnt);
        let steps = estimate_bisect_steps(total);
        println!("bisect_rev='{}'", best.0);
        println!("bisect_nr={}", nr);
        println!("bisect_good={}", good_cnt);
        println!("bisect_bad={}", bad_cnt);
        println!("bisect_all={}", total);
        println!("bisect_steps={}", steps);
    } else {
        scored.sort_by(|a, b| b.2.cmp(&a.2));
        println!("{}", scored[0].0);
    }
    Ok(0)
}

fn run_rev_list_objects(
    repo: &Repo,
    w: &WalkOpts,
    commits: &[ObjectId],
    boundaries: &[ObjectId],
    pathspec: Option<&Pathspec>,
) -> Result<i32, CliError> {
    let odb = repo.odb();

    // Collect excluded objects from negative tips / boundary commits so `--objects` matches Git.
    let mut excluded_objs: HashSet<ObjectId> = HashSet::new();
    let mut exclude_trees: Vec<ObjectId> = Vec::new();
    for &ex in &w.exclude {
        if let Ok(Some(obj)) = odb.read(&ex) {
            match obj.kind() {
                ObjectKind::Commit => {
                    if let Ok(c) = Commit::parse(obj.data()) {
                        exclude_trees.push(*c.tree());
                    }
                }
                ObjectKind::Tree => exclude_trees.push(ex),
                ObjectKind::Tag => {
                    if let Ok(Some(cid)) = peel(odb, &ex, ObjectKind::Commit) {
                        if let Ok(Some(co)) = odb.read(&cid) {
                            if let Ok(c) = Commit::parse(co.data()) {
                                exclude_trees.push(*c.tree());
                            }
                        }
                    }
                }
                ObjectKind::Blob => {
                    excluded_objs.insert(ex);
                }
            }
        } else if ex == empty_tree_oid() {
            excluded_objs.insert(ex);
        }
    }
    for &b in boundaries {
        if let Ok(Some(co)) = odb.read(&b) {
            if co.kind() == ObjectKind::Commit {
                if let Ok(c) = Commit::parse(co.data()) {
                    exclude_trees.push(*c.tree());
                }
            }
        }
    }
    for t in exclude_trees {
        mark_tree_excluded(odb, &t, &mut excluded_objs);
    }

    let mut seen: HashSet<ObjectId> = HashSet::new();
    let mut emitted: Vec<(ObjectId, Option<String>, u64)> = Vec::new();
    let mut omitted: Vec<ObjectId> = Vec::new();
    let mut missing: Vec<ObjectId> = Vec::new();
    let mut total_du: u64 = 0;

    if w.in_commit_order {
        // Emit non-commit positive tips first, then each commit immediately followed by its tree/blobs.
        for &tip in &w.include {
            emit_non_commit_tip(
                odb,
                &tip,
                &excluded_objs,
                &mut seen,
                w,
                pathspec,
                &mut emitted,
                &mut omitted,
                &mut missing,
                &mut total_du,
            )?;
        }
        for &cid in commits {
            match odb.read(&cid)? {
                Some(obj) => {
                    if seen.insert(cid) {
                        let sz = object_disk_size(odb, &cid, obj.data().len() as u64);
                        if filter_allows(
                            w.filter_spec.as_ref(),
                            ObjectKind::Commit,
                            obj.data().len() as u64,
                            0,
                        ) {
                            total_du = total_du.saturating_add(sz);
                            emitted.push((cid, None, sz));
                        } else {
                            omitted.push(cid);
                        }
                    }
                    if obj.kind() == ObjectKind::Commit {
                        let commit = Commit::parse(obj.data())?;
                        collect_tree_objects(
                            odb,
                            commit.tree(),
                            "",
                            0,
                            &excluded_objs,
                            &mut seen,
                            w,
                            pathspec,
                            &mut emitted,
                            &mut omitted,
                            &mut missing,
                            &mut total_du,
                        )?;
                    }
                }
                None => handle_missing_obj(w.missing_mode, &cid, &mut missing)?,
            }
        }
    } else {
        // Default Git ordering: emit ALL commits first, then non-commit tips & trees/blobs.
        let mut commit_trees: Vec<ObjectId> = Vec::with_capacity(commits.len());
        for &cid in commits {
            match odb.read(&cid)? {
                Some(obj) => {
                    if seen.insert(cid) {
                        let sz = object_disk_size(odb, &cid, obj.data().len() as u64);
                        if filter_allows(
                            w.filter_spec.as_ref(),
                            ObjectKind::Commit,
                            obj.data().len() as u64,
                            0,
                        ) {
                            total_du = total_du.saturating_add(sz);
                            emitted.push((cid, None, sz));
                        } else {
                            omitted.push(cid);
                        }
                    }
                    if obj.kind() == ObjectKind::Commit {
                        let commit = Commit::parse(obj.data())?;
                        commit_trees.push(*commit.tree());
                    }
                }
                None => handle_missing_obj(w.missing_mode, &cid, &mut missing)?,
            }
        }
        for &tip in &w.include {
            emit_non_commit_tip(
                odb,
                &tip,
                &excluded_objs,
                &mut seen,
                w,
                pathspec,
                &mut emitted,
                &mut omitted,
                &mut missing,
                &mut total_du,
            )?;
        }
        for tree_id in commit_trees {
            collect_tree_objects(
                odb,
                &tree_id,
                "",
                0,
                &excluded_objs,
                &mut seen,
                w,
                pathspec,
                &mut emitted,
                &mut omitted,
                &mut missing,
                &mut total_du,
            )?;
        }
    }

    if w.verify_objects {
        return Ok(0);
    }
    if let Some(human) = w.disk_usage {
        if human {
            println!("{}", format_human_bytes(total_du));
        } else {
            println!("{}", total_du);
        }
        return Ok(0);
    }
    if w.count {
        println!("{}", emitted.len());
        return Ok(0);
    }

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for (oid, path, _) in &emitted {
        if w.no_object_names {
            writeln!(out, "{}", oid)?;
        } else if let Some(p) = path {
            writeln!(out, "{} {}", oid, p)?;
        } else {
            writeln!(out, "{}", oid)?;
        }
    }
    if w.filter_print_omitted {
        for oid in &omitted {
            writeln!(out, "~{}", oid)?;
        }
    }
    for oid in &missing {
        writeln!(out, "?{}", oid)?;
    }
    out.flush()?;
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn emit_non_commit_tip(
    odb: &Odb,
    tip: &ObjectId,
    excluded_objs: &HashSet<ObjectId>,
    seen: &mut HashSet<ObjectId>,
    w: &WalkOpts,
    pathspec: Option<&Pathspec>,
    emitted: &mut Vec<(ObjectId, Option<String>, u64)>,
    omitted: &mut Vec<ObjectId>,
    missing: &mut Vec<ObjectId>,
    total_du: &mut u64,
) -> Result<(), CliError> {
    match odb.read(tip)? {
        Some(obj) => match obj.kind() {
            ObjectKind::Tag => {
                if seen.insert(*tip) && !excluded_objs.contains(tip) {
                    let sz = object_disk_size(odb, tip, obj.data().len() as u64);
                    if filter_allows(w.filter_spec.as_ref(), ObjectKind::Tag, sz, 0) {
                        *total_du = total_du.saturating_add(sz);
                        emitted.push((*tip, None, sz));
                    } else {
                        omitted.push(*tip);
                    }
                }
            }
            ObjectKind::Tree => {
                collect_tree_objects(
                    odb,
                    tip,
                    "",
                    0,
                    excluded_objs,
                    seen,
                    w,
                    pathspec,
                    emitted,
                    omitted,
                    missing,
                    total_du,
                )?;
            }
            ObjectKind::Blob => {
                if seen.insert(*tip) && !excluded_objs.contains(tip) {
                    let sz = object_disk_size(odb, tip, obj.data().len() as u64);
                    if filter_allows(
                        w.filter_spec.as_ref(),
                        ObjectKind::Blob,
                        obj.data().len() as u64,
                        0,
                    ) {
                        *total_du = total_du.saturating_add(sz);
                        emitted.push((*tip, None, sz));
                    } else {
                        omitted.push(*tip);
                    }
                }
            }
            ObjectKind::Commit => {}
        },
        None if *tip == empty_tree_oid() => {
            collect_tree_objects(
                odb,
                tip,
                "",
                0,
                excluded_objs,
                seen,
                w,
                pathspec,
                emitted,
                omitted,
                missing,
                total_du,
            )?;
        }
        None => handle_missing_obj(w.missing_mode, tip, missing)?,
    }
    Ok(())
}

fn filter_allows(
    filter: Option<&ObjectFilter>,
    kind: ObjectKind,
    raw_size: u64,
    depth: usize,
) -> bool {
    match filter {
        Some(f) => f.allows(kind, raw_size, depth),
        None => true,
    }
}

fn handle_missing_obj(
    mode: MissingMode,
    oid: &ObjectId,
    missing: &mut Vec<ObjectId>,
) -> Result<(), CliError> {
    match mode {
        MissingMode::Error => Err(CliError::fatal(format!("missing object {}", oid))),
        MissingMode::AllowAny | MissingMode::AllowPromisor => Ok(()),
        MissingMode::Print => {
            if !missing.contains(oid) {
                missing.push(*oid);
            }
            Ok(())
        }
    }
}

fn object_disk_size(odb: &Odb, oid: &ObjectId, raw_len: u64) -> u64 {
    // Check loose object file size first; otherwise approximate from compressed/raw size.
    let hex = oid.to_hex();
    let loose = odb.objects_dir().join(&hex[..2]).join(&hex[2..]);
    if let Ok(meta) = fs::metadata(&loose) {
        return meta.len();
    }
    raw_len
}

fn format_human_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{} bytes", bytes)
    } else if bytes < 1024 * 1024 {
        format!("{:.2} KiB", bytes as f64 / 1024.0)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}

fn mark_tree_excluded(odb: &Odb, tree_id: &ObjectId, excluded: &mut HashSet<ObjectId>) {
    if !excluded.insert(*tree_id) {
        return;
    }
    let Ok(Some(obj)) = odb.read(tree_id) else {
        return;
    };
    if obj.kind() != ObjectKind::Tree {
        return;
    }
    let Ok(tree) = Tree::parse(obj.data()) else {
        return;
    };
    for ent in tree.entries() {
        if ent.mode() == FileMode::Gitlink {
            continue;
        }
        if ent.mode() == FileMode::Tree {
            mark_tree_excluded(odb, ent.id(), excluded);
        } else {
            excluded.insert(*ent.id());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_tree_objects(
    odb: &Odb,
    tree_id: &ObjectId,
    prefix: &str,
    depth: usize,
    excluded: &HashSet<ObjectId>,
    seen: &mut HashSet<ObjectId>,
    w: &WalkOpts,
    pathspec: Option<&Pathspec>,
    emitted: &mut Vec<(ObjectId, Option<String>, u64)>,
    omitted: &mut Vec<ObjectId>,
    missing: &mut Vec<ObjectId>,
    total_du: &mut u64,
) -> Result<(), CliError> {
    if excluded.contains(tree_id) || !seen.insert(*tree_id) {
        return Ok(());
    }
    let (raw_len, tree_obj) = match odb.read(tree_id)? {
        Some(obj) => {
            if obj.kind() != ObjectKind::Tree {
                return Err(CliError::fatal(format!(
                    "object {} is {}, expected tree",
                    tree_id,
                    obj.kind()
                )));
            }
            (obj.data().len() as u64, Some(obj))
        }
        // Git treats the canonical empty tree (`4b825dc642cb6eb9a060e54bf8d69288fbee4904`)
        // as an internal virtual tree object even when not physically stored in `.git/objects`.
        None if *tree_id == empty_tree_oid() => (0, None),
        None => return handle_missing_obj(w.missing_mode, tree_id, missing),
    };
    let sz = if tree_obj.is_some() {
        object_disk_size(odb, tree_id, raw_len)
    } else {
        0
    };
    if filter_allows(w.filter_spec.as_ref(), ObjectKind::Tree, raw_len, depth) {
        *total_du = total_du.saturating_add(sz);
        emitted.push((*tree_id, Some(prefix.to_string()), sz));
    } else {
        omitted.push(*tree_id);
        // For `tree:<depth>`, do not descend further once depth limit is reached
        if matches!(w.filter_spec, Some(ObjectFilter::TreeDepth(_))) {
            return Ok(());
        }
    }

    let Some(obj) = tree_obj else {
        return Ok(());
    };
    let tree = Tree::parse(obj.data())?;
    for ent in tree.entries() {
        if ent.mode() == FileMode::Gitlink {
            continue;
        }
        let name = String::from_utf8_lossy(ent.name());
        let child_path = if prefix.is_empty() {
            name.into_owned()
        } else {
            format!("{}/{}", prefix, name)
        };
        if ent.mode() == FileMode::Tree {
            if let Some(ps) = pathspec {
                if !ps.matches_prefix(child_path.as_bytes())
                    && !ps.matches(child_path.as_bytes(), true)
                {
                    continue;
                }
            }
            collect_tree_objects(
                odb,
                ent.id(),
                &child_path,
                depth + 1,
                excluded,
                seen,
                w,
                pathspec,
                emitted,
                omitted,
                missing,
                total_du,
            )?;
        } else {
            if let Some(ps) = pathspec {
                if !ps.matches(child_path.as_bytes(), false) {
                    continue;
                }
            }
            let blob_id = *ent.id();
            if excluded.contains(&blob_id) || !seen.insert(blob_id) {
                continue;
            }
            match odb.read(&blob_id)? {
                Some(bobj) => {
                    let blen = bobj.data().len() as u64;
                    let bsz = object_disk_size(odb, &blob_id, blen);
                    if filter_allows(w.filter_spec.as_ref(), bobj.kind(), blen, depth + 1) {
                        *total_du = total_du.saturating_add(bsz);
                        emitted.push((blob_id, Some(child_path), bsz));
                    } else {
                        omitted.push(blob_id);
                    }
                }
                None => handle_missing_obj(w.missing_mode, &blob_id, missing)?,
            }
        }
    }
    Ok(())
}

// ===========================================================================
// 4. `log` & `whatchanged` (including `--graph`, `--follow`, `-L` line-log)
// ===========================================================================

/// ASCII commit-graph column tracker matching upstream `graph.c` layout for linear,
/// branching, 2-parent merge, and octopus merge commits.
struct CommitGraph {
    columns: Vec<ObjectId>,
}

impl CommitGraph {
    fn new() -> Self {
        CommitGraph {
            columns: Vec::new(),
        }
    }

    /// Advances graph state for `commit` with `parents`, returning `(commit_line_prefix,
    /// continuation_prefix, post_merge_lines)`.
    fn advance(&mut self, oid: &ObjectId, parents: &[ObjectId]) -> (String, String, Vec<String>) {
        // Locate commit's column (or insert at end if new tip)
        let col = match self.columns.iter().position(|c| c == oid) {
            Some(idx) => idx,
            None => {
                self.columns.push(*oid);
                self.columns.len() - 1
            }
        };

        // First line: `*` at `col`, `|` at all other columns
        let mut commit_pfx = String::new();
        for i in 0..self.columns.len() {
            if i == col {
                commit_pfx.push_str("* ");
            } else {
                commit_pfx.push_str("| ");
            }
        }

        // Compute new columns after replacing `oid` with its parents (and collapsing duplicates)
        let mut new_cols: Vec<ObjectId> = Vec::with_capacity(self.columns.len() + parents.len());
        let mut seen: HashSet<ObjectId> = HashSet::new();
        for (i, c) in self.columns.iter().enumerate() {
            if i == col {
                for p in parents {
                    if seen.insert(*p) {
                        new_cols.push(*p);
                    }
                }
            } else if *c != *oid && seen.insert(*c) {
                new_cols.push(*c);
            }
        }

        let mut post_lines: Vec<String> = Vec::new();
        if parents.len() >= 2 {
            // Draw merge expansion row (`|\` or `|-\.` for octopus)
            let mut mline = String::new();
            for i in 0..self.columns.len() {
                if i < col {
                    mline.push_str("| ");
                } else if i == col {
                    mline.push('|');
                    if parents.len() == 2 {
                        mline.push('\\');
                    } else {
                        for pi in 1..parents.len() {
                            if pi + 1 == parents.len() {
                                mline.push_str("-.");
                            } else {
                                mline.push_str("-.");
                            }
                        }
                        // Standard octopus style: `|-\.` / `|\ \`
                        mline.clear();
                        for _ in 0..col {
                            mline.push_str("| ");
                        }
                        mline.push('|');
                        for pi in 1..parents.len() {
                            if pi == 1 {
                                mline.push('\\');
                            } else {
                                mline.push_str(" \\");
                            }
                        }
                    }
                } else {
                    mline.push_str(" \\");
                }
            }
            post_lines.push(mline);
        } else if new_cols.len() < self.columns.len() {
            // Collapse row (`|/`)
            let mut cline = String::new();
            for i in 0..self.columns.len() {
                if i < col {
                    cline.push_str("| ");
                } else if i == col {
                    if parents.is_empty() {
                        cline.push_str("  ");
                    } else {
                        cline.push_str("| ");
                    }
                } else if self.columns[i] == *oid {
                    // Merged into current column
                    if cline.ends_with(' ') {
                        cline.pop();
                    }
                    cline.push_str("/ ");
                } else {
                    cline.push_str("| ");
                }
            }
            if cline.contains('/') {
                post_lines.push(cline.trim_end().to_string());
            }
        }

        self.columns = new_cols;

        // Continuation prefix for body/diff lines
        let mut cont_pfx = String::new();
        for _ in 0..self.columns.len() {
            cont_pfx.push_str("| ");
        }

        (commit_pfx, cont_pfx, post_lines)
    }
}

pub(crate) fn cmd_log(opts: &GlobalOpts, args: &[String], whatchanged: bool) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let mut w = parse_walk_args(&repo, args, true)?;

    // Apply diff config (porcelain mode for `log`, plumbing-ish raw for `whatchanged`)
    w.diff_opts.apply_config(repo.config(), !whatchanged)?;
    if whatchanged {
        if !w.diff_opts.any_format_explicit {
            w.diff_opts.raw = true;
            w.diff_opts.recursive = true;
            w.diff_opts.abbrev = w.diff_opts.abbrev.or(Some(7));
        }
        if w.diff_opts.first_parent_or_combined.is_none() && w.max_parents.is_none() {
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
        return run_line_log(&repo, &w);
    }

    // Determine effective pretty format, decorations, abbrev-commit, and tab expansion.
    let fmt_spec = w
        .pretty
        .clone()
        .or_else(|| repo.config().get("format.pretty"))
        .unwrap_or_else(|| "medium".to_string());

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
        || fmt_spec.contains("%d")
        || fmt_spec.contains("%D")
        || fmt_spec.contains("%(decorate");

    let dec_map = if need_decorations {
        Some(DecorationMap::build(
            &repo,
            &w.decorate_refs,
            &w.decorate_refs_exclude,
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

    let show_diff = !w.diff_opts.no_patch
        && (w.diff_opts.any_format_explicit
            || whatchanged
            || w.diff_opts.diff_filter.is_some()
            || w.diff_opts.pickaxe_s.is_some()
            || w.diff_opts.pickaxe_g.is_some()
            || w.diff_opts.find_object.is_some());

    // In `log`, root commits show creation diff by default when showing patches/diffs!
    if show_diff {
        w.diff_opts.root = true;
        if w.diff_opts.first_parent_or_combined.is_none() && w.diff_opts.flag_m {
            w.diff_opts.first_parent_or_combined = Some("m".to_string());
        }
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
            abbrev_commit,
            dec_map.as_ref(),
            decorate_mode,
            &date_format,
            expand_tabs,
            show_diff,
        );
    }

    // Build lazy RevWalk!
    let mut walk = RevWalk::new(repo.odb());
    for &id in &w.include {
        walk.push(id);
    }
    for &id in &w.exclude {
        walk.hide(id);
    }
    if w.graph {
        walk.set_order(Order::Topo);
    } else {
        walk.set_order(w.order);
    }
    walk.set_reverse(w.reverse);
    walk.set_first_parent(w.first_parent);
    walk.set_boundary(w.boundary);
    walk.set_symmetric(w.symmetric);
    if let Some(ps) = pathspec.clone() {
        walk.set_pathspec(Some(ps));
    }

    let can_stream_lazily = w.no_walk.is_none()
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

    // Ultra-fast lazy path: `log -n 200 --format=%H <tag>` (zero redundant reads, bounded pack I/O!)
    if can_stream_lazily
        && !show_diff
        && (fmt_spec == "%H" || fmt_spec == "format:%H" || fmt_spec == "tformat:%H")
    {
        if let Some(max) = w.max_count {
            walk.set_max_count(Some(max));
        }
        let is_tformat = !fmt_spec.starts_with("format:");
        let mut first = true;
        while let Some(cid) = walk.next()? {
            if !first && !is_tformat {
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
            first = false;
        }
        if !first && !is_tformat {
            if w.nul_sep {
                out.write_all(&[0u8])?;
            } else {
                writeln!(out)?;
            }
        }
        out.flush()?;
        return Ok(0);
    }

    if can_stream_lazily {
        if let Some(max) = w.max_count {
            walk.set_max_count(Some(max));
        }
        let mut first = true;
        while let Some(cid) = walk.next()? {
            emit_log_commit(
                &repo,
                &w,
                &cid,
                &fmt_spec,
                &popts,
                abbrev_commit,
                dec_map.as_ref(),
                decorate_mode,
                None,
                None,
                expand_tabs,
                show_diff,
                pathspec.as_ref(),
                None,
                &mut first,
                &mut out,
            )?;
        }
        out.flush()?;
        return Ok(0);
    }

    // Materialized / filtered path
    let mut commits: Vec<ObjectId> = if let Some(sorted) = w.no_walk {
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
        list
    } else {
        walk.collect_all()?
    };

    commits = filter_ancestry_path(repo.odb(), &w, commits)?;

    if w.simplify_by_decoration {
        if let Some(ref dmap) = dec_map {
            let tip_set: HashSet<ObjectId> = w.include.iter().copied().collect();
            commits.retain(|cid| dmap.is_decorated(cid) || tip_set.contains(cid));
        }
    }

    let side_info = if w.left_right || w.left_only || w.right_only || w.cherry_mark || w.cherry_pick
    {
        Some(compute_symmetric_side_info(repo.odb(), &w, &commits)?)
    } else {
        None
    };

    let children_map = if w.children {
        let mut cmap: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
        for &cid in &commits {
            if let Some(obj) = repo.odb().read(&cid)? {
                if let Ok(c) = Commit::parse(obj.data()) {
                    for p in c.parents() {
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
        let commit = Commit::parse(obj.data())?;
        if !commit_passes_filters(&commit, &w)? {
            continue;
        }

        // If pickaxe or diff-filter is active, skip commits whose diff produces no match
        if has_pickaxe {
            let mut probe = Vec::new();
            let mut probe_opts = w.diff_opts.clone();
            probe_opts.root = true;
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

        let mark = side_info.as_ref().and_then(|si| si.side.get(cid).copied());
        emit_log_commit(
            &repo,
            &w,
            cid,
            &fmt_spec,
            &popts,
            abbrev_commit,
            dec_map.as_ref(),
            decorate_mode,
            mark,
            children_map.as_ref(),
            expand_tabs,
            show_diff,
            pathspec.as_ref(),
            graph.as_mut(),
            &mut first,
            &mut out,
        )?;
        emitted += 1;
    }

    out.flush()?;
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn emit_log_commit(
    repo: &Repo,
    w: &WalkOpts,
    cid: &ObjectId,
    fmt_spec: &str,
    popts: &PrettyOptions,
    abbrev_commit: bool,
    dec_map: Option<&DecorationMap>,
    decorate_mode: DecorateMode,
    mark: Option<char>,
    children_map: Option<&HashMap<ObjectId, Vec<ObjectId>>>,
    expand_tabs: Option<usize>,
    show_diff: bool,
    pathspec: Option<&Pathspec>,
    mut graph: Option<&mut CommitGraph>,
    first: &mut bool,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let obj = repo
        .odb()
        .read(cid)?
        .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;
    let commit = Commit::parse(obj.data())?;

    let src_name = if w.source {
        w.source_map.get(cid).map(|s| s.as_str())
    } else {
        None
    };

    let notes_ref = w.notes.as_ref().map(|o| o.as_deref());
    let (formatted, is_tformat) = format_commit_cli(
        repo,
        &commit,
        cid,
        fmt_spec,
        popts,
        abbrev_commit,
        w.abbrev,
        dec_map,
        decorate_mode,
        src_name,
        mark,
        expand_tabs,
        w.parents,
        children_map,
        notes_ref,
    )?;

    let resolved_name = resolve_pretty_alias(repo.config(), fmt_spec);
    let is_oneline = resolved_name == "oneline";
    let is_format_not_tformat = resolved_name.starts_with("format:");

    let mut diff_buf = Vec::new();
    if show_diff {
        let _ = render_commit_diff(repo, cid, pathspec, &w.diff_opts, &mut diff_buf)?;
    }

    if let Some(ref mut gr) = graph {
        let (first_pfx, cont_pfx, post_lines) = gr.advance(cid, commit.parents());
        let lines: Vec<&str> = formatted.split('\n').collect();
        for (idx, line) in lines.iter().enumerate() {
            if idx == 0 {
                writeln!(out, "{}{}", first_pfx, line)?;
            } else {
                writeln!(out, "{}{}", cont_pfx, line)?;
            }
        }
        for pl in &post_lines {
            writeln!(out, "{}", pl)?;
        }
        if !diff_buf.is_empty() {
            writeln!(out, "{}", cont_pfx.trim_end())?;
            for dline in String::from_utf8_lossy(&diff_buf).lines() {
                writeln!(out, "{}{}", cont_pfx, dline)?;
            }
        } else if !is_oneline && !is_tformat {
            writeln!(out, "{}", cont_pfx.trim_end())?;
        }
        *first = false;
        return Ok(());
    }

    // Separator between consecutive commits
    if !*first {
        if w.nul_sep {
            out.write_all(&[0u8])?;
        } else if !is_oneline && !is_tformat {
            writeln!(out)?;
        }
    }

    write!(out, "{}", formatted)?;
    if !is_format_not_tformat || !diff_buf.is_empty() {
        writeln!(out)?;
    }

    if !diff_buf.is_empty() {
        if !is_oneline {
            writeln!(out)?;
        }
        out.write_all(&diff_buf)?;
    }

    *first = false;
    Ok(())
}

/// Implements `git log --follow <single-file>`: walks history following renames of a single path.
#[allow(clippy::too_many_arguments)]
fn run_log_follow(
    repo: &Repo,
    opts: &GlobalOpts,
    w: &WalkOpts,
    fmt_spec: &str,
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
        emit_log_commit(
            repo,
            w,
            &cid,
            fmt_spec,
            &popts,
            abbrev_commit,
            dec_map,
            decorate_mode,
            None,
            None,
            expand_tabs,
            show_diff,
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

/// Implements `git log -L <start>,<end>:<file>` and `-L :<funcname>:<file>`.
fn run_line_log(repo: &Repo, w: &WalkOpts) -> Result<i32, CliError> {
    let odb = repo.odb();
    let spec = &w.line_logs[0];

    // Parse `-L :<funcname>:<file>` or `-L <start>,<end>:<file>`
    let (range_spec, file_arg) = if let Some(rest) = spec.strip_prefix(':') {
        let Some((func, file)) = rest.rsplit_once(':') else {
            return Err(CliError::fatal(format!(
                "-L argument not 'start,end:file' or ':funcname:file': {}",
                spec
            )));
        };
        (format!(":{}", func), file.to_string())
    } else {
        let Some((rng, file)) = spec.rsplit_once(':') else {
            return Err(CliError::fatal(format!(
                "-L argument not 'start,end:file' or ':funcname:file': {}",
                spec
            )));
        };
        (rng.to_string(), file.to_string())
    };
    let rel_file = repo.rel_path(&file_arg)?;

    let mut walk = RevWalk::new(odb);
    for &id in &w.include {
        walk.push(id);
    }
    for &id in &w.exclude {
        walk.hide(id);
    }
    walk.set_first_parent(true);

    let Some(start_cid) = walk.next()? else {
        return Ok(0);
    };
    let start_tree = peel_to_tree(odb, &start_cid)?;
    let Some(start_blob_id) = lookup_tree_path_oid(odb, &start_tree, &rel_file)? else {
        return Err(CliError::fatal(format!(
            "cannot find file '{}' in commit {}",
            rel_file, start_cid
        )));
    };
    let start_blob = odb
        .read(&start_blob_id)?
        .ok_or_else(|| CliError::fatal("missing blob"))?;
    let total_lines = start_blob.data().split(|&b| b == b'\n').count().max(1);

    let (mut cur_start, mut cur_end) = resolve_line_range(&range_spec, start_blob.data(), total_lines)?;

    // Walk first-parent chain from start_cid backwards, mapping `[cur_start, cur_end]` across diffs.
    let mut cur_cid_opt = Some(start_cid);
    let mut emitted = 0usize;
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let popts = PrettyOptions {
        abbrev: w.abbrev.unwrap_or(7),
        date_format: w.date_format.clone().unwrap_or_else(|| "default".to_string()),
        use_commit_tz: false,
        mailmap: false,
    };
    let fmt_spec = w.pretty.as_deref().unwrap_or("medium");

    while let Some(cid) = cur_cid_opt {
        if let Some(max) = w.max_count {
            if emitted >= max {
                break;
            }
        }
        if cur_start > cur_end || cur_end == 0 {
            break;
        }
        let obj = odb
            .read(&cid)?
            .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;
        let commit = Commit::parse(obj.data())?;
        let cur_blob_opt = lookup_tree_path_oid(odb, commit.tree(), &rel_file)?
            .and_then(|bid| odb.read(&bid).ok().flatten())
            .map(|o| o.data().to_vec());
        let parent_id = commit.parents().first().copied();
        let parent_blob_opt = match parent_id {
            Some(pid) => {
                let ptree = peel_to_tree(odb, &pid)?;
                lookup_tree_path_oid(odb, &ptree, &rel_file)?
                    .and_then(|bid| odb.read(&bid).ok().flatten())
                    .map(|o| o.data().to_vec())
            }
            None => None,
        };

        let cur_bytes = cur_blob_opt.unwrap_or_default();
        let par_bytes = parent_blob_opt.unwrap_or_default();

        if cur_bytes != par_bytes {
            let hunks = diff_blobs(&par_bytes, &cur_bytes, &DiffOptions::default())?;
            // Check if any hunk overlaps `[cur_start, cur_end]` (1-indexed lines in new file)
            let mut overlapping = Vec::new();
            let mut delta_before_start: isize = 0;
            let mut delta_in_range: isize = 0;

            for h in &hunks {
                let new_lo = h.new_start.max(1);
                let new_hi = if h.new_count == 0 {
                    new_lo
                } else {
                    h.new_start + h.new_count - 1
                };
                let net = (h.new_count as isize) - (h.old_count as isize);
                if new_hi < cur_start {
                    delta_before_start += net;
                } else if new_lo <= cur_end {
                    overlapping.push(h);
                    delta_in_range += net;
                }
            }

            if !overlapping.is_empty() {
                if emitted > 0 {
                    writeln!(out)?;
                }
                let (hdr, _) = format_commit_cli(
                    repo,
                    &commit,
                    &cid,
                    fmt_spec,
                    &popts,
                    w.abbrev_commit.unwrap_or(false),
                    w.abbrev,
                    None,
                    DecorateMode::No,
                    None,
                    None,
                    w.expand_tabs,
                    false,
                    None,
                    None,
                )?;
                writeln!(out, "{}\n", hdr)?;
                writeln!(out, "diff --git a/{} b/{}", rel_file, rel_file)?;
                writeln!(out, "--- a/{}", rel_file)?;
                writeln!(out, "+++ b/{}", rel_file)?;
                for h in overlapping {
                    writeln!(
                        out,
                        "@@ -{},{} +{},{} @@",
                        h.old_start, h.old_count, h.new_start, h.new_count
                    )?;
                    for line in &h.lines {
                        let pfx = match line.kind {
                            LineKind::Context => ' ',
                            LineKind::Added => '+',
                            LineKind::Removed => '-',
                        };
                        write!(out, "{}", pfx)?;
                        out.write_all(&line.content)?;
                        writeln!(out)?;
                    }
                }
                emitted += 1;

                // Map range back to parent coordinates
                let new_start = (cur_start as isize - delta_before_start).max(1) as usize;
                let new_end = (cur_end as isize - delta_before_start - delta_in_range).max(0) as usize;
                cur_start = new_start;
                cur_end = new_end;
            }
        }

        cur_cid_opt = parent_id;
    }

    out.flush()?;
    Ok(0)
}

fn resolve_line_range(
    spec: &str,
    blob: &[u8],
    total_lines: usize,
) -> Result<(usize, usize), CliError> {
    if let Some(func_pat) = spec.strip_prefix(':') {
        let lines: Vec<&[u8]> = blob.split(|&b| b == b'\n').collect();
        let gopts = GrepOptions::default();
        for (idx, line) in lines.iter().enumerate() {
            if !grep_bytes("", line, func_pat, &gopts)?.is_empty() {
                let start = idx + 1;
                let mut end = start;
                // Extend until next top-level block boundary or closing brace
                for j in (idx + 1)..lines.len() {
                    end = j + 1;
                    if lines[j].starts_with(b"}") {
                        break;
                    }
                }
                return Ok((start, end));
            }
        }
        return Err(CliError::fatal(format!(
            "-L pattern '{}' not found",
            func_pat
        )));
    }

    let (s_str, e_str) = match spec.split_once(',') {
        Some((a, b)) => (a, b),
        None => (spec, spec),
    };
    let start = s_str
        .parse::<usize>()
        .map_err(|_| CliError::fatal(format!("invalid line number '{}'", s_str)))?
        .clamp(1, total_lines);
    let end = if let Some(rel) = e_str.strip_prefix('+') {
        let delta = rel
            .parse::<usize>()
            .map_err(|_| CliError::fatal(format!("invalid line offset '{}'", e_str)))?;
        start.saturating_add(delta.saturating_sub(1)).min(total_lines)
    } else if let Some(rel) = e_str.strip_prefix('-') {
        let delta = rel
            .parse::<usize>()
            .map_err(|_| CliError::fatal(format!("invalid line offset '{}'", e_str)))?;
        let lo = start.saturating_sub(delta.saturating_sub(1)).max(1);
        return Ok((lo, start));
    } else {
        e_str
            .parse::<usize>()
            .map_err(|_| CliError::fatal(format!("invalid line number '{}'", e_str)))?
            .min(total_lines)
    };
    Ok((start, end))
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
    let mut rev_args: Vec<String> = Vec::new();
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
        rev_args.push(arg.to_string());
        i += 1;
    }

    diff_opts.apply_config(repo.config(), true)?;
    diff_opts.root = true;
    if !diff_opts.any_format_explicit && !diff_opts.no_patch && !quiet {
        diff_opts.patch = true;
    }
    if diff_opts.first_parent_or_combined.is_none() {
        if diff_opts.flag_m {
            diff_opts.first_parent_or_combined = Some("m".to_string());
        } else {
            // `git show` defaults to `--cc` dense combined diff on merge commits
            diff_opts.first_parent_or_combined = Some("cc".to_string());
        }
    }

    if rev_args.is_empty() {
        rev_args.push("HEAD".to_string());
    }

    let pathspec = if !pathspec_args.is_empty() {
        Some(build_pathspec(opts, repo.prefix(), &pathspec_args, None, false)?)
    } else {
        None
    };

    let fmt_spec = pretty
        .or_else(|| repo.config().get("format.pretty"))
        .unwrap_or_else(|| "medium".to_string());
    let abbrev_commit_flag = abbrev_commit.unwrap_or(false);
    let decorate_mode = decorate.unwrap_or(DecorateMode::No);
    let need_dec = decorate_mode != DecorateMode::No
        || fmt_spec.contains("%d")
        || fmt_spec.contains("%D")
        || fmt_spec.contains("%(decorate");
    let dec_map = if need_dec {
        Some(DecorationMap::build(&repo, &[], &[])?)
    } else {
        None
    };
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

    for raw_rev in &rev_args {
        // Range expressions like `A..B` walk commits
        if split_range_expr(raw_rev).is_some() {
            let spec = parse_rev_spec_extended(&repo, None, raw_rev)?;
            let mut walk = RevWalk::new(repo.odb());
            walk.push_spec(&spec);
            while let Some(cid) = walk.next()? {
                show_single_object(
                    &repo,
                    &cid,
                    raw_rev,
                    &fmt_spec,
                    &popts,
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
            continue;
        }

        let idx_view = load_index_view_if_needed(&repo, raw_rev);
        let idx_ref = idx_view.as_ref().map(|v| v as &dyn IndexView);
        let oid = resolve_rev_extended(&repo, idx_ref, raw_rev)?;
        show_single_object(
            &repo,
            &oid,
            raw_rev,
            &fmt_spec,
            &popts,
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
    popts: &PrettyOptions,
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
                popts,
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
            let commit = Commit::parse(obj.data())?;
            let (formatted, is_tformat) = format_commit_cli(
                repo,
                &commit,
                oid,
                fmt_spec,
                popts,
                abbrev_commit,
                abbrev,
                dec_map,
                decorate_mode,
                None,
                None,
                expand_tabs,
                false,
                None,
                None,
            )?;
            let resolved_name = resolve_pretty_alias(repo.config(), fmt_spec);
            let is_oneline = resolved_name == "oneline";

            if !*first_obj && !is_oneline && !is_tformat {
                writeln!(out)?;
            }
            write!(out, "{}", formatted)?;
            writeln!(out)?;

            if !diff_opts.no_patch && !quiet {
                let mut diff_buf = Vec::new();
                let _ = render_commit_diff(repo, oid, pathspec, diff_opts, &mut diff_buf)?;
                if !diff_buf.is_empty() {
                    if !is_oneline {
                        writeln!(out)?;
                    }
                    out.write_all(&diff_buf)?;
                }
            }
            *first_obj = false;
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

fn cmd_describe(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let mut use_tags = false;
    let mut use_all = false;
    let mut long_fmt = false;
    let mut abbrev: Option<usize> = None;
    let mut max_candidates: usize = 10;
    let mut exact_match = false;
    let mut first_parent = false;
    let mut always = false;
    let mut contains = false;
    let mut debug = false;
    let mut dirty_mark: Option<String> = None;
    let mut broken_mark: Option<String> = None;
    let mut match_pats: Vec<String> = Vec::new();
    let mut exclude_pats: Vec<String> = Vec::new();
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
                "--tags" => use_tags = true,
                "--no-tags" => use_tags = false,
                "--all" => use_all = true,
                "--no-all" => use_all = false,
                "--long" => long_fmt = true,
                "--no-long" => long_fmt = false,
                "--exact-match" => exact_match = true,
                "--no-exact-match" => exact_match = false,
                "--first-parent" => first_parent = true,
                "--no-first-parent" => first_parent = false,
                "--always" => always = true,
                "--no-always" => always = false,
                "--contains" => contains = true,
                "--no-contains" => contains = false,
                "--debug" => debug = true,
                "--no-debug" => debug = false,
                "--dirty" => dirty_mark = Some("-dirty".to_string()),
                "--broken" => broken_mark = Some("-broken".to_string()),
                "--abbrev" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--abbrev requires a value"))?;
                    abbrev = Some(
                        v.parse::<usize>()
                            .map_err(|_| CliError::usage(format!("invalid --abbrev '{}'", v)))?,
                    );
                }
                "--candidates" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--candidates requires a value"))?;
                    max_candidates = v
                        .parse::<usize>()
                        .map_err(|_| CliError::usage(format!("invalid --candidates '{}'", v)))?;
                }
                "--match" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--match requires a pattern"))?;
                    match_pats.push(v.clone());
                }
                "--exclude" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("--exclude requires a pattern"))?;
                    exclude_pats.push(v.clone());
                }
                s if s.starts_with("--abbrev=") => {
                    let v = &s["--abbrev=".len()..];
                    abbrev = Some(
                        v.parse::<usize>()
                            .map_err(|_| CliError::usage(format!("invalid --abbrev '{}'", v)))?,
                    );
                }
                s if s.starts_with("--candidates=") => {
                    let v = &s["--candidates=".len()..];
                    max_candidates = v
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
                    match_pats.push(s["--match=".len()..].to_string());
                }
                s if s.starts_with("--exclude=") => {
                    exclude_pats.push(s["--exclude=".len()..].to_string());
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
            !use_all,
            &match_pats,
            &exclude_pats,
            !use_all,
        )?;
        for rev in &targets {
            let oid = resolve_rev_extended(&repo, None, rev)?;
            let cid = peel_to_commit(odb, &oid)?;
            if let Some(entry) = name_map.get(&cid) {
                println!("{}", entry.format_name());
            } else if always {
                println!("{}", abbrev_oid(odb, repo.config(), &cid, abbrev));
            } else {
                return Err(CliError::fatal(format!("cannot describe '{}'", cid)));
            }
        }
        return Ok(0);
    }

    // Collect candidate refs/tags mapped by target commit OID.
    // Priority: annotated tag (2) > lightweight tag (1) > other ref (0).
    #[derive(Clone, Debug)]
    struct TagCandidate {
        name: String,
        prio: u8,
        date: i64,
    }

    let mut tag_map: HashMap<ObjectId, TagCandidate> = HashMap::new();
    for entry in repo.refs().list("refs/")? {
        let full = entry.name().as_str();
        let is_tag = full.starts_with("refs/tags/");
        if !is_tag && !use_all {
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

        if is_tag && !is_annotated && !use_tags && !use_all {
            continue;
        }

        let short_name = if let Some(t) = full.strip_prefix("refs/tags/") {
            if use_all {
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
        if !match_pats.is_empty()
            && !match_pats.iter().any(|p| glob_match(p, match_target, false))
        {
            continue;
        }
        if !exclude_pats.is_empty()
            && exclude_pats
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
        let cand = TagCandidate {
            name: short_name,
            prio,
            date: tag_date,
        };
        let replace = match tag_map.get(&commit_oid) {
            None => true,
            Some(old) => {
                (cand.prio, cand.date, &cand.name) > (old.prio, old.date, &old.name)
            }
        };
        if replace {
            tag_map.insert(commit_oid, cand);
        }
    }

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
            let report = worktree_status(repo.paths(), odb, repo.refs(), &mut idx, &ignore, &sopts)?;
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

    let default_abbrev = abbrev.or_else(|| {
        repo.config()
            .get("core.abbrev")
            .and_then(|s| s.parse::<usize>().ok())
    });

    for rev in &targets {
        let oid = resolve_rev_extended(&repo, None, rev)?;
        let commit_oid = peel_to_commit(odb, &oid)?;
        let abbrev_len = default_abbrev;
        let short_hash = if abbrev_len == Some(0) {
            String::new()
        } else {
            abbrev_oid(odb, repo.config(), &commit_oid, abbrev_len)
        };

        // Check exact match first
        if let Some(cand) = tag_map.get(&commit_oid) {
            if long_fmt && abbrev_len != Some(0) {
                println!("{}-0-g{}{}", cand.name, short_hash, suffix_mark);
            } else {
                println!("{}{}", cand.name, suffix_mark);
            }
            continue;
        }

        if exact_match || max_candidates == 0 {
            if always {
                println!(
                    "{}{}",
                    abbrev_oid(odb, repo.config(), &commit_oid, default_abbrev),
                    suffix_mark
                );
                continue;
            }
            return Err(CliError::fatal(format!(
                "no tag exactly matches '{}'",
                commit_oid
            )));
        }

        // Walk backwards from commit_oid (priority queue by commit date descending)
        // to find up to `max_candidates` reachable tagged commits, then compute exact
        // `commit ^tag` depth for each candidate and choose the one with minimal depth.
        let mut found_tags: Vec<(ObjectId, TagCandidate)> = Vec::new();
        let mut seen: HashSet<ObjectId> = HashSet::new();
        let mut queue: BinaryHeap<(i64, ObjectId)> = BinaryHeap::new();
        seen.insert(commit_oid);
        queue.push((read_commit_time(odb, &commit_oid), commit_oid));

        while let Some((_, cur)) = queue.pop() {
            if cur != commit_oid {
                if let Some(cand) = tag_map.get(&cur) {
                    found_tags.push((cur, cand.clone()));
                    if found_tags.len() >= max_candidates {
                        break;
                    }
                }
            }
            if let Some(obj) = odb.read(&cur)? {
                if obj.kind() == ObjectKind::Commit {
                    if let Ok(c) = Commit::parse(obj.data()) {
                        let ps: &[ObjectId] = if first_parent {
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
            if always {
                println!(
                    "{}{}",
                    abbrev_oid(odb, repo.config(), &commit_oid, default_abbrev),
                    suffix_mark
                );
                continue;
            }
            return Err(CliError::fatal(
                "No names found, cannot describe anything.",
            ));
        }

        // Score each candidate by exact number of commits in `commit_oid ^tag_oid`.
        let mut best_cand: Option<(usize, TagCandidate)> = None;
        for (tag_oid, cand) in found_tags {
            let mut walk = RevWalk::new(odb);
            walk.push(commit_oid);
            walk.hide(tag_oid);
            if first_parent {
                walk.set_first_parent(true);
            }
            let depth = walk.collect_all()?.len();
            if debug {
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
        if abbrev_len == Some(0) {
            println!("{}{}", cand.name, suffix_mark);
        } else {
            println!("{}-{}-g{}{}", cand.name, depth, short_hash, suffix_mark);
        }
    }

    Ok(0)
}

// ===========================================================================
// `show-branch`
// ===========================================================================

fn cmd_show_branch(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let odb = repo.odb();
    let refs = repo.refs();

    let mut show_all = false;
    let mut show_remotes = false;
    let mut include_current = false;
    let mut topo_order = false;
    let mut more: isize = 0;
    let mut list_only = false;
    let mut do_merge_base = false;
    let mut do_independent = false;
    let mut no_name = false;
    let mut sha1_name = false;
    let mut topics = false;
    let mut sparse = false;
    let mut rev_args: Vec<String> = Vec::new();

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
                "-a" | "--all" => show_all = true,
                "-r" | "--remotes" => show_remotes = true,
                "--current" => include_current = true,
                "--topo-order" => topo_order = true,
                "--date-order" => topo_order = false,
                "--list" => {
                    list_only = true;
                    more = -1;
                }
                "--more" => more = 1,
                "--merge-base" => do_merge_base = true,
                "--independent" => do_independent = true,
                "--no-name" => no_name = true,
                "--sha1-name" => sha1_name = true,
                "--topics" => topics = true,
                "--sparse" => sparse = true,
                "--no-color" | "--color" => {}
                s if s.starts_with("--color=") => {}
                s if s.starts_with("--more=") => {
                    let v = &s["--more=".len()..];
                    more = v
                        .parse::<isize>()
                        .map_err(|_| CliError::usage(format!("invalid --more '{}'", v)))?;
                    if more < 0 {
                        list_only = true;
                    }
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
        rev_args.push(a.clone());
        i += 1;
    }

    let head_branch = current_head_refname(&repo)
        .and_then(|r| r.strip_prefix("refs/heads/").map(|s| s.to_string()));

    // Collect (display_name, oid)
    let mut branches: Vec<(String, ObjectId)> = Vec::new();
    if rev_args.is_empty() {
        if show_all || !show_remotes {
            for entry in refs.list("refs/heads/")? {
                if let Some(oid) = resolve_ref_entry(refs, &entry)? {
                    if let Ok(cid) = peel_to_commit(odb, &oid) {
                        let short = entry
                            .name()
                            .as_str()
                            .strip_prefix("refs/heads/")
                            .unwrap_or(entry.name().as_str())
                            .to_string();
                        branches.push((short, cid));
                    }
                }
            }
        }
        if show_all || show_remotes {
            for entry in refs.list("refs/remotes/")? {
                if let Some(oid) = resolve_ref_entry(refs, &entry)? {
                    if let Ok(cid) = peel_to_commit(odb, &oid) {
                        let short = entry
                            .name()
                            .as_str()
                            .strip_prefix("refs/remotes/")
                            .unwrap_or(entry.name().as_str())
                            .to_string();
                        branches.push((short, cid));
                    }
                }
            }
        }
    } else {
        for r in &rev_args {
            if r.contains('*') || r.contains('?') || r.contains('[') {
                let mut matched = false;
                for entry in refs.list("refs/")? {
                    let full = entry.name().as_str();
                    let short = full
                        .strip_prefix("refs/heads/")
                        .or_else(|| full.strip_prefix("refs/remotes/"))
                        .or_else(|| full.strip_prefix("refs/tags/"))
                        .unwrap_or(full);
                    if glob_match(r, short, false) || glob_match(r, full, false) {
                        if let Some(oid) = resolve_ref_entry(refs, &entry)? {
                            if let Ok(cid) = peel_to_commit(odb, &oid) {
                                branches.push((short.to_string(), cid));
                                matched = true;
                            }
                        }
                    }
                }
                if !matched {
                    return Err(CliError::fatal(format!("bad sha1 reference {}", r)));
                }
            } else {
                let oid = resolve_rev_extended(&repo, None, r)?;
                let cid = peel_to_commit(odb, &oid)?;
                branches.push((r.clone(), cid));
            }
        }
    }

    if include_current {
        if let Some(ref hb) = head_branch {
            if !branches.iter().any(|(n, _)| n == hb) {
                if let Ok(oid) = resolve_rev_extended(&repo, None, "HEAD") {
                    if let Ok(cid) = peel_to_commit(odb, &oid) {
                        branches.push((hb.clone(), cid));
                    }
                }
            }
        }
    }

    if branches.is_empty() {
        return Ok(0);
    }

    if do_independent {
        let oids: Vec<ObjectId> = branches.iter().map(|(_, id)| *id).collect();
        for id in independent(odb, &oids)? {
            println!("{}", id);
        }
        return Ok(0);
    }

    if do_merge_base {
        let oids: Vec<ObjectId> = branches.iter().map(|(_, id)| *id).collect();
        let bases = if oids.len() == 1 {
            vec![oids[0]]
        } else if oids.len() == 2 {
            merge_base_all(odb, &oids[0], &oids[1])?
        } else {
            merge_base_octopus(odb, &oids)?.into_iter().collect()
        };
        for b in &bases {
            println!("{}", b);
        }
        return Ok(if bases.is_empty() { 1 } else { 0 });
    }

    let n = branches.len();
    let get_subject = |oid: &ObjectId| -> String {
        if let Ok(Some(obj)) = odb.read(oid) {
            if let Ok(c) = Commit::parse(obj.data()) {
                return commit_subject(&c);
            }
        }
        String::new()
    };

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    // Single branch without explicit --more defaults to listing just that branch if --list,
    // or showing commits.
    let head_oid = resolve_rev_extended(&repo, None, "HEAD")
        .ok()
        .and_then(|o| peel_to_commit(odb, &o).ok());

    let mut head_col: Option<usize> = None;
    for (idx, (name, oid)) in branches.iter().enumerate() {
        let is_cur = head_branch.as_deref() == Some(name.as_str())
            || (head_branch.is_none() && head_oid == Some(*oid));
        if is_cur && head_col.is_none() {
            head_col = Some(idx);
        }
        if n > 1 {
            for _ in 0..idx {
                write!(out, " ")?;
            }
            write!(out, "{}", if is_cur { '*' } else { '!' })?;
            for _ in (idx + 1)..n {
                write!(out, " ")?;
            }
            write!(out, " ")?;
        }
        writeln!(out, "[{}] {}", name, get_subject(oid))?;
    }

    if list_only || (n == 1 && more == 0 && !rev_args.is_empty() && false) {
        out.flush()?;
        return Ok(0);
    }

    if n > 1 {
        for _ in 0..n {
            write!(out, "-")?;
        }
        writeln!(out)?;
    }

    // Walk commits from all tips and compute reachability bitsets.
    let mut walk = RevWalk::new(odb);
    for (_, oid) in &branches {
        walk.push(*oid);
    }
    walk.set_order(if topo_order {
        Order::Topo
    } else {
        Order::CommitDate
    });
    let commits = walk.collect_all()?;

    // Precompute reachability from each tip.
    let mut reach: Vec<HashSet<ObjectId>> = Vec::with_capacity(n);
    for (_, tip) in &branches {
        let mut seen = HashSet::new();
        let mut stack = vec![*tip];
        seen.insert(*tip);
        while let Some(cur) = stack.pop() {
            if let Some(obj) = odb.read(&cur)? {
                if let Ok(c) = Commit::parse(obj.data()) {
                    for &p in c.parents() {
                        if seen.insert(p) {
                            stack.push(p);
                        }
                    }
                }
            }
        }
        reach.push(seen);
    }

    // Build simple relative names from tips (BFS from each tip)
    let mut rel_names: HashMap<ObjectId, String> = HashMap::new();
    for (name, tip) in &branches {
        let mut q: VecDeque<(ObjectId, String, usize)> = VecDeque::new();
        let mut visited: HashSet<ObjectId> = HashSet::new();
        q.push_back((*tip, name.clone(), 0));
        visited.insert(*tip);
        while let Some((cur, base, gen)) = q.pop_front() {
            let label = if gen == 0 {
                base.clone()
            } else {
                format!("{}~{}", base, gen)
            };
            rel_names.entry(cur).or_insert(label);
            if let Some(obj) = odb.read(&cur)? {
                if let Ok(c) = Commit::parse(obj.data()) {
                    for (pidx, &p) in c.parents().iter().enumerate() {
                        if visited.insert(p) {
                            if pidx == 0 {
                                q.push_back((p, base.clone(), gen + 1));
                            } else {
                                let new_base = if gen == 0 {
                                    format!("{}^{}", base, pidx + 1)
                                } else {
                                    format!("{}~{}^{}", base, gen, pidx + 1)
                                };
                                q.push_back((p, new_base, 0));
                            }
                        }
                    }
                }
            }
        }
    }

    let mut remaining_after_common: isize = more + 1;
    let mut hit_common = false;

    for cid in &commits {
        let mut is_common = true;
        for rset in &reach {
            if !rset.contains(cid) {
                is_common = false;
                break;
            }
        }
        if topics && n > 1 && reach[0].contains(cid) && !is_common {
            continue;
        }
        let is_merge = odb
            .read(cid)?
            .and_then(|o| Commit::parse(o.data()).ok())
            .map(|c| c.parents().len() > 1)
            .unwrap_or(false);

        if is_common && !hit_common {
            hit_common = true;
        }

        if hit_common {
            if remaining_after_common <= 0 {
                break;
            }
            if is_common && (!is_merge || sparse) {
                remaining_after_common -= 1;
            }
        }

        if n > 1 {
            for col in 0..n {
                if reach[col].contains(cid) {
                    let ch = if is_merge {
                        '-'
                    } else if head_col == Some(col) {
                        '*'
                    } else {
                        '+'
                    };
                    write!(out, "{}", ch)?;
                } else {
                    write!(out, " ")?;
                }
            }
            write!(out, " ")?;
        }

        if !no_name {
            let label = if sha1_name {
                abbrev_oid(odb, repo.config(), cid, None)
            } else {
                rel_names
                    .get(cid)
                    .cloned()
                    .unwrap_or_else(|| abbrev_oid(odb, repo.config(), cid, None))
            };
            write!(out, "[{}] ", label)?;
        }
        writeln!(out, "{}", get_subject(cid))?;

        if hit_common && remaining_after_common <= 0 {
            break;
        }
    }

    out.flush()?;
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
        if let Some(pid) = compute_commit_patch_id(odb, cid)? {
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
        let pid = compute_commit_patch_id(odb, cid)?;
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
        assert!(parse_walk_args(&repo, &v(&["--end-of-options", "HEAD"]), false).is_ok());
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
}
