//! `rev-list`, `shortlog`, shared revision-walk argument parsing (`WalkOpts` / `parse_walk_args`),
//! ref-glob/exclude/hidden-ref collection, two-stage pathspec-scoped `--cherry-pick` patch-id
//! equivalence, object-walk (`--objects` / `--indexed-objects`), bisect, and `CommitGraph`.

use crate::cli_util::{
    abbrev_oid, build_pathspec, empty_tree_oid, normalize_repo_pathspec_args, parse_git_date_now,
    peel_to_commit, peel_to_tree, CliError,
};
use crate::cmd::diff::{parse_diff_opt, DiffCliOpts};
use crate::cmd::rev::{format_commit_cli_with_parents, DecorateMode, DecorationMap};
use crate::cmd::rev_parse::{parse_rev_spec_with_hint, resolve_rev_with_hint, DisambiguateHint};
use crate::cmd::rev_simplify::{needs_history_simplification, run_simplified_walk, SortMode};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_hash_zlib::Sha1;
use rgit_index_worktree::cache_tree::CacheTreeEntry;
use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Pathspec, RefEntry, RefStore, RefValue};
use rgit_revwalk_diff::{
    diff_blobs, grep_bytes, peel, DiffOptions, GrepOptions, LineKind, Order, PrettyOptions,
    RevSpec, RevWalk,
};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::env;
use std::fs;
use std::io::{self, BufRead, BufWriter, Write};

// ===========================================================================
// Glob matching, ref collection, and `--exclude-hidden` filtering
// ===========================================================================

/// Simple fnmatch-style glob matching supporting `*`, `?`, `[...]`, and `\` escapes.
/// When `pathname_mode` is true, `*` and `?` do not cross `/`.
pub(crate) fn glob_match(pattern: &str, text: &str, pathname_mode: bool) -> bool {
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
                    while pi < p.len() && p[pi] == b'*' {
                        pi += 1;
                    }
                    star_pi = Some(pi);
                    star_ti = ti;
                    continue;
                }
                b'[' => {
                    if let Some((matched, next_pi)) = match_char_class(p, pi, t[ti], pathname_mode)
                    {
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
pub(crate) fn ref_pattern_matches(pattern: &str, refname: &str) -> bool {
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

/// Collects refs under `prefix` (`refs/heads/`, `refs/tags/`, `refs/remotes/`), matching both
/// `subpattern` and `--exclude` patterns against the prefix-stripped refname (matching Git).
pub(crate) fn collect_refs_for_prefix(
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
        let short_name = name.strip_prefix(prefix).unwrap_or(name);
        if ref_is_excluded(short_name, excludes) {
            continue;
        }
        if let Some(oid) = resolve_ref_entry(refs, &entry)? {
            out.push((name.to_string(), oid));
        }
    }
    Ok(out)
}

pub(crate) fn collect_refs_for_glob(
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

/// Collects all refs for `--all`. Pass `include_head = false` for `rev-parse --all` (which emits
/// only `refs/...`) and `include_head = true` for `rev-list`/`log`/`shortlog --all` (which also
/// includes `HEAD` unless excluded).
pub(crate) fn collect_all_refs(
    refs: &RefStore,
    excludes: &[String],
    hidden: Option<&HiddenRefFilter>,
    include_head: bool,
) -> Result<Vec<(String, ObjectId)>, CliError> {
    let mut out = Vec::new();
    if include_head {
        if let Ok(Some(oid)) = refs.resolve("HEAD") {
            if !ref_is_excluded("HEAD", excludes) && !hidden.is_some_and(|h| h.is_hidden("HEAD")) {
                out.push(("HEAD".to_string(), oid));
            }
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

pub(crate) fn resolve_ref_entry(
    refs: &RefStore,
    entry: &RefEntry,
) -> Result<Option<ObjectId>, CliError> {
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
pub(crate) struct HiddenRefFilter {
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

    pub(crate) fn is_hidden(&self, full_refname: &str) -> bool {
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

pub(crate) fn hidden_ref_excludes(
    config: &Config,
    section: &str,
) -> Result<HiddenRefFilter, CliError> {
    HiddenRefFilter::from_config(config, section)
}

// ===========================================================================
// Two-stage pathspec-scoped patch-id calculation & symmetric side info
// ===========================================================================

#[derive(Clone, Debug)]
struct TreeDiffEntry {
    path: String,
    old: Option<(FileMode, ObjectId)>,
    new: Option<(FileMode, ObjectId)>,
}

fn cmp_tree_entries(
    a_name: &[u8],
    a_is_tree: bool,
    b_name: &[u8],
    b_is_tree: bool,
) -> std::cmp::Ordering {
    let min_len = a_name.len().min(b_name.len());
    match a_name[..min_len].cmp(&b_name[..min_len]) {
        std::cmp::Ordering::Equal => {
            let a_next = a_name
                .get(min_len)
                .copied()
                .or(if a_is_tree { Some(b'/') } else { None });
            let b_next = b_name
                .get(min_len)
                .copied()
                .or(if b_is_tree { Some(b'/') } else { None });
            a_next.cmp(&b_next)
        }
        ord => ord,
    }
}

fn load_tree_for_diff(odb: &Odb, tree_id: Option<&ObjectId>) -> Result<Option<Tree>, CliError> {
    let Some(id) = tree_id else {
        return Ok(None);
    };
    if *id == empty_tree_oid() {
        return Ok(None);
    }
    let Some(obj) = odb.read(id)? else {
        return Err(CliError::fatal(format!("missing tree object {}", id)));
    };
    if obj.kind() != ObjectKind::Tree {
        return Err(CliError::fatal(format!(
            "object {} is {}, expected tree",
            id,
            obj.kind()
        )));
    }
    Ok(Some(Tree::parse(obj.data())?))
}

/// Walks two trees in canonical Git sort order and records pathspec-matching changed leaf entries
/// WITHOUT reading any blob objects.
fn diff_trees_entries_filtered(
    odb: &Odb,
    old_tree_id: Option<&ObjectId>,
    new_tree_id: Option<&ObjectId>,
    prefix: &str,
    pathspec: Option<&Pathspec>,
    out: &mut Vec<TreeDiffEntry>,
) -> Result<(), CliError> {
    if old_tree_id == new_tree_id {
        return Ok(());
    }
    let old_tree = load_tree_for_diff(odb, old_tree_id)?;
    let new_tree = load_tree_for_diff(odb, new_tree_id)?;
    let old_entries = old_tree.as_ref().map(|t| t.entries()).unwrap_or(&[]);
    let new_entries = new_tree.as_ref().map(|t| t.entries()).unwrap_or(&[]);

    let (mut oi, mut ni) = (0usize, 0usize);
    while oi < old_entries.len() || ni < new_entries.len() {
        let ord = match (old_entries.get(oi), new_entries.get(ni)) {
            (Some(o), Some(n)) => cmp_tree_entries(
                o.name(),
                o.mode() == FileMode::Tree,
                n.name(),
                n.mode() == FileMode::Tree,
            ),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => break,
        };
        match ord {
            std::cmp::Ordering::Less => {
                let o = &old_entries[oi];
                oi += 1;
                let name = String::from_utf8_lossy(o.name());
                let child = if prefix.is_empty() {
                    name.into_owned()
                } else {
                    format!("{}/{}", prefix, name)
                };
                if o.mode() == FileMode::Tree {
                    if let Some(ps) = pathspec {
                        if !ps.matches_prefix(child.as_bytes())
                            && !ps.matches(child.as_bytes(), true)
                        {
                            continue;
                        }
                    }
                    diff_trees_entries_filtered(odb, Some(o.id()), None, &child, pathspec, out)?;
                } else {
                    if let Some(ps) = pathspec {
                        if !ps.matches(child.as_bytes(), false) {
                            continue;
                        }
                    }
                    out.push(TreeDiffEntry {
                        path: child,
                        old: Some((o.mode(), *o.id())),
                        new: None,
                    });
                }
            }
            std::cmp::Ordering::Greater => {
                let n = &new_entries[ni];
                ni += 1;
                let name = String::from_utf8_lossy(n.name());
                let child = if prefix.is_empty() {
                    name.into_owned()
                } else {
                    format!("{}/{}", prefix, name)
                };
                if n.mode() == FileMode::Tree {
                    if let Some(ps) = pathspec {
                        if !ps.matches_prefix(child.as_bytes())
                            && !ps.matches(child.as_bytes(), true)
                        {
                            continue;
                        }
                    }
                    diff_trees_entries_filtered(odb, None, Some(n.id()), &child, pathspec, out)?;
                } else {
                    if let Some(ps) = pathspec {
                        if !ps.matches(child.as_bytes(), false) {
                            continue;
                        }
                    }
                    out.push(TreeDiffEntry {
                        path: child,
                        old: None,
                        new: Some((n.mode(), *n.id())),
                    });
                }
            }
            std::cmp::Ordering::Equal => {
                let o = &old_entries[oi];
                let n = &new_entries[ni];
                oi += 1;
                ni += 1;
                if o.mode() == n.mode() && o.id() == n.id() {
                    continue;
                }
                let name = String::from_utf8_lossy(o.name());
                let child = if prefix.is_empty() {
                    name.into_owned()
                } else {
                    format!("{}/{}", prefix, name)
                };
                if o.mode() == FileMode::Tree && n.mode() == FileMode::Tree {
                    if let Some(ps) = pathspec {
                        if !ps.matches_prefix(child.as_bytes())
                            && !ps.matches(child.as_bytes(), true)
                        {
                            continue;
                        }
                    }
                    diff_trees_entries_filtered(
                        odb,
                        Some(o.id()),
                        Some(n.id()),
                        &child,
                        pathspec,
                        out,
                    )?;
                } else {
                    // Both non-trees (same name, different mode or oid)
                    if let Some(ps) = pathspec {
                        if !ps.matches(child.as_bytes(), false) {
                            continue;
                        }
                    }
                    out.push(TreeDiffEntry {
                        path: child,
                        old: Some((o.mode(), *o.id())),
                        new: Some((n.mode(), *n.id())),
                    });
                }
            }
        }
    }
    Ok(())
}

fn collect_commit_diff_entries(
    odb: &Odb,
    oid: &ObjectId,
    pathspec: Option<&Pathspec>,
) -> Result<Option<Vec<TreeDiffEntry>>, CliError> {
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
    let mut entries = Vec::new();
    diff_trees_entries_filtered(
        odb,
        parent_tree.as_ref(),
        Some(commit.tree()),
        "",
        pathspec,
        &mut entries,
    )?;
    if entries.is_empty() {
        return Ok(None);
    }
    Ok(Some(entries))
}

fn feed_entry_patch_headers(h: &mut Sha1, e: &TreeDiffEntry) {
    let hdr = format!("diff --git a/{0} b/{0}\n", e.path);
    feed_patch_id_line(h, hdr.as_bytes(), false);
    match (e.old, e.new) {
        (None, Some((nm, _))) => {
            let m = format!("new file mode {:06o}\n", nm.to_octal());
            feed_patch_id_line(h, m.as_bytes(), false);
            feed_patch_id_line(h, b"--- /dev/null\n", false);
            let p = format!("+++ b/{}\n", e.path);
            feed_patch_id_line(h, p.as_bytes(), false);
        }
        (Some((om, _)), None) => {
            let m = format!("deleted file mode {:06o}\n", om.to_octal());
            feed_patch_id_line(h, m.as_bytes(), false);
            let p = format!("--- a/{}\n", e.path);
            feed_patch_id_line(h, p.as_bytes(), false);
            feed_patch_id_line(h, b"+++ /dev/null\n", false);
        }
        (Some((om, _)), Some((nm, _))) => {
            if om != nm {
                let o = format!("old mode {:06o}\n", om.to_octal());
                let n = format!("new mode {:06o}\n", nm.to_octal());
                feed_patch_id_line(h, o.as_bytes(), false);
                feed_patch_id_line(h, n.as_bytes(), false);
            }
            let minus = format!("--- a/{}\n", e.path);
            let plus = format!("+++ b/{}\n", e.path);
            feed_patch_id_line(h, minus.as_bytes(), false);
            feed_patch_id_line(h, plus.as_bytes(), false);
        }
        (None, None) => {}
    }
}

/// Stage 1 patch-id: hashes only diff headers (paths and file modes) without reading any blobs.
fn compute_stage1_header_hash(entries: &[TreeDiffEntry]) -> Option<ObjectId> {
    if entries.is_empty() {
        return None;
    }
    let mut sum = [0u8; 20];
    for e in entries {
        let mut h = Sha1::new();
        feed_entry_patch_headers(&mut h, e);
        add_sha1_to_sum(&mut sum, &h.finish());
    }
    Some(ObjectId::from_bytes(sum))
}

fn read_entry_blob_bytes(
    odb: &Odb,
    entry: Option<(FileMode, ObjectId)>,
) -> Result<Vec<u8>, CliError> {
    let Some((mode, id)) = entry else {
        return Ok(Vec::new());
    };
    if mode == FileMode::Gitlink {
        return Ok(format!("Subproject commit {}\n", id).into_bytes());
    }
    let Some(obj) = odb.read(&id)? else {
        return Err(CliError::fatal(format!("missing blob object {}", id)));
    };
    Ok(obj.data().to_vec())
}

fn is_binary_bytes(data: &[u8]) -> bool {
    let check_len = data.len().min(8000);
    data[..check_len].contains(&0)
}

/// Stage 2 patch-id: reads blobs and computes full whitespace-insensitive diff patch-id over
/// `entries` (already filtered by any active pathspec).
fn compute_stage2_full_patch_id(
    odb: &Odb,
    entries: &[TreeDiffEntry],
) -> Result<Option<ObjectId>, CliError> {
    if entries.is_empty() {
        return Ok(None);
    }
    let diff_opts = DiffOptions::default();
    let mut sum = [0u8; 20];
    let mut any_change = false;
    for e in entries {
        let mut h = Sha1::new();
        feed_entry_patch_headers(&mut h, e);

        let same_blob = match (e.old, e.new) {
            (Some((_, oid1)), Some((_, oid2))) => oid1 == oid2,
            _ => false,
        };
        if !same_blob {
            let old_bytes = read_entry_blob_bytes(odb, e.old)?;
            let new_bytes = read_entry_blob_bytes(odb, e.new)?;
            if is_binary_bytes(&old_bytes) || is_binary_bytes(&new_bytes) {
                if let Some((_, oid)) = e.old {
                    h.update(oid.as_bytes());
                }
                if let Some((_, oid)) = e.new {
                    h.update(oid.as_bytes());
                }
            } else {
                let hunks = diff_blobs(&old_bytes, &new_bytes, &diff_opts)?;
                for hunk in &hunks {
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
                    }
                }
            }
        }
        any_change = true;
        add_sha1_to_sum(&mut sum, &h.finish());
    }
    if !any_change {
        return Ok(None);
    }
    Ok(Some(ObjectId::from_bytes(sum)))
}

/// Computes the full patch-id of a single-parent (or root) commit against its first parent,
/// scoped to `pathspec` if present. Returns `None` for merge commits or empty diffs.
pub(crate) fn compute_commit_patch_id(
    odb: &Odb,
    oid: &ObjectId,
    pathspec: Option<&Pathspec>,
) -> Result<Option<ObjectId>, CliError> {
    let Some(entries) = collect_commit_diff_entries(odb, oid, pathspec)? else {
        return Ok(None);
    };
    compute_stage2_full_patch_id(odb, &entries)
}

pub(crate) fn feed_patch_id_line(hasher: &mut Sha1, line: &[u8], verbatim: bool) {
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

pub(crate) fn add_sha1_to_sum(sum: &mut [u8; 20], digest: &[u8; 20]) {
    let mut carry: u16 = 0;
    for i in 0..20 {
        let v = sum[i] as u16 + digest[i] as u16 + carry;
        sum[i] = (v & 0xff) as u8;
        carry = v >> 8;
    }
}

pub(crate) fn pattern_matches_text(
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

/// Computes which commits belong to the left vs right side of a symmetric range (`A...B`), plus
/// two-stage pathspec-scoped patch-id equivalence for `--cherry-mark` / `--cherry-pick` / `--cherry`.
pub(crate) struct SideInfo {
    /// Original symmetric side (`'<'` for left, `'>'` for right), preserved even when `patch_same`.
    pub(crate) side: HashMap<ObjectId, char>,
    /// Commits whose patch-id matched an opposite-side commit.
    pub(crate) patch_same: HashSet<ObjectId>,
    /// Commits omitted by `--cherry-pick`, `--left-only`, or `--right-only`.
    pub(crate) omitted: HashSet<ObjectId>,
}

impl SideInfo {
    /// Returns the prefix marker (`<`, `>`, `+`, `=`) to display for `cid` according to Git's
    /// `--left-right` and `--cherry-mark` precedence rules, or `None` if no prefix applies.
    pub(crate) fn display_mark(&self, cid: &ObjectId, w: &WalkOpts) -> Option<char> {
        if w.cherry_mark && self.patch_same.contains(cid) {
            Some('=')
        } else if w.left_right {
            self.side.get(cid).copied()
        } else if w.cherry_mark {
            Some('+')
        } else {
            None
        }
    }
}

pub(crate) fn compute_symmetric_side_info(
    odb: &Odb,
    w: &WalkOpts,
    commits: &[ObjectId],
    pathspec: Option<&Pathspec>,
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
    let mut patch_same: HashSet<ObjectId> = HashSet::new();
    let mut omitted: HashSet<ObjectId> = HashSet::new();

    for &cid in commits {
        if left_set.contains(&cid) {
            side.insert(cid, '<');
        } else if right_set.contains(&cid) {
            side.insert(cid, '>');
        }
    }

    if w.cherry_mark || w.cherry_pick {
        // Stage 1: compute header-only hash over pathspec-filtered tree diff WITHOUT reading blobs.
        let mut left_hdrs: HashSet<ObjectId> = HashSet::new();
        let mut right_hdrs: HashSet<ObjectId> = HashSet::new();
        let mut stage1_entries: HashMap<ObjectId, (ObjectId, Vec<TreeDiffEntry>)> = HashMap::new();

        for &cid in commits {
            let is_left = left_set.contains(&cid);
            let is_right = right_set.contains(&cid);
            if !is_left && !is_right {
                continue;
            }
            if let Some(entries) = collect_commit_diff_entries(odb, &cid, pathspec)? {
                if let Some(hdr_hash) = compute_stage1_header_hash(&entries) {
                    if is_left {
                        left_hdrs.insert(hdr_hash);
                    } else if is_right {
                        right_hdrs.insert(hdr_hash);
                    }
                    stage1_entries.insert(cid, (hdr_hash, entries));
                }
            }
        }

        // Stage 2: compute full blob diff patch-id ONLY for commits whose Stage-1 header hash
        // appears on BOTH the left and right sides.
        let mut left_pids: HashSet<ObjectId> = HashSet::new();
        let mut right_pids: HashSet<ObjectId> = HashSet::new();
        let mut commit_pids: HashMap<ObjectId, ObjectId> = HashMap::new();

        for &cid in commits {
            let Some((hdr_hash, entries)) = stage1_entries.get(&cid) else {
                continue;
            };
            let collides = if left_set.contains(&cid) {
                right_hdrs.contains(hdr_hash)
            } else if right_set.contains(&cid) {
                left_hdrs.contains(hdr_hash)
            } else {
                false
            };
            if !collides {
                continue;
            }
            if let Some(pid) = compute_stage2_full_patch_id(odb, entries)? {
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
                    patch_same.insert(cid);
                    if w.cherry_pick {
                        omitted.insert(cid);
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

    Ok(SideInfo {
        side,
        patch_same,
        omitted,
    })
}

// ===========================================================================
// Shared WalkOpts & revision argument parser for rev-list / log / shortlog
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
                ObjectKind::Tree | ObjectKind::Blob => tree_depth < *max_d,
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
    pub(crate) indexed_include: Vec<(ObjectId, String, bool)>,
    pub(crate) indexed_exclude: Vec<(ObjectId, bool)>,
    pub(crate) symmetric: bool,
    pub(crate) left_tips: Vec<ObjectId>,
    pub(crate) right_tips: Vec<ObjectId>,
    pub(crate) source_map: HashMap<ObjectId, String>,

    pub(crate) order: Order,
    pub(crate) order_explicit: bool,
    pub(crate) sort_mode: SortMode,
    pub(crate) reverse: bool,
    pub(crate) max_count: Option<usize>,
    pub(crate) skip: usize,
    pub(crate) first_parent: bool,
    pub(crate) exclude_first_parent_only: bool,
    pub(crate) min_parents: Option<usize>,
    pub(crate) max_parents: Option<usize>,
    pub(crate) parents: bool,
    pub(crate) children: bool,
    pub(crate) no_walk: Option<bool>, // Some(sorted)
    pub(crate) boundary: bool,
    pub(crate) ancestry_path: bool,
    pub(crate) ancestry_path_implicit_bottoms: bool,
    pub(crate) ancestry_path_commits: Vec<ObjectId>,
    pub(crate) full_history: bool,
    pub(crate) simplify_merges: bool,
    pub(crate) show_pulls: bool,
    pub(crate) full_diff: bool,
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
            indexed_include: Vec::new(),
            indexed_exclude: Vec::new(),
            symmetric: false,
            left_tips: Vec::new(),
            right_tips: Vec::new(),
            source_map: HashMap::new(),
            order: Order::CommitDate,
            order_explicit: false,
            sort_mode: SortMode::DefaultCommitDate,
            reverse: false,
            max_count: None,
            skip: 0,
            first_parent: false,
            exclude_first_parent_only: false,
            min_parents: None,
            max_parents: None,
            parents: false,
            children: false,
            no_walk: None,
            boundary: false,
            ancestry_path: false,
            ancestry_path_implicit_bottoms: false,
            ancestry_path_commits: Vec::new(),
            full_history: false,
            simplify_merges: false,
            show_pulls: false,
            full_diff: false,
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

fn collect_cache_tree_nodes(
    node: &CacheTreeEntry,
    prefix: &str,
    out: &mut Vec<(ObjectId, String, bool)>,
) {
    let comp = String::from_utf8_lossy(node.path());
    let full_path = if prefix.is_empty() {
        comp.into_owned()
    } else if comp.is_empty() {
        prefix.to_string()
    } else {
        format!("{}/{}", prefix, comp)
    };
    if node.is_valid() {
        if let Some(&tid) = node.id() {
            out.push((tid, full_path.clone(), true));
        }
    }
    for sub in node.subtrees() {
        collect_cache_tree_nodes(sub, &full_path, out);
    }
}

/// Collects index blobs (skipping gitlinks) followed by valid `CACHE_TREE` subtree OIDs.
fn collect_index_objects(repo: &Repo) -> Vec<(ObjectId, String, bool)> {
    let Ok(index) = repo.index() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in index.entries() {
        if entry.is_gitlink() {
            continue;
        }
        let path = String::from_utf8_lossy(entry.path()).into_owned();
        out.push((*entry.id(), path, false));
    }
    if let Some(ct) = index.cache_tree() {
        if let Some(root) = ct.root() {
            collect_cache_tree_nodes(root, "", &mut out);
        }
    }
    out
}

pub(crate) fn push_rev_spec_into_walk_opts(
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

pub(crate) fn parse_walk_args(
    repo: &Repo,
    opts: &GlobalOpts,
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
            match parse_rev_spec_with_hint(repo, None, arg, DisambiguateHint::Committish) {
                Ok(spec) => {
                    w.saw_rev_arg = true;
                    w.raw_rev_args.push(arg.to_string());
                    push_rev_spec_into_walk_opts(&mut w, &spec, negated, Some(arg));
                }
                Err(err) => {
                    if w.ignore_missing {
                        w.saw_rev_arg = true;
                    } else if crate::cmd::pathspec::is_dwim_pathspec(repo, opts, arg) {
                        w.pathspec_args.push(arg.to_string());
                        seen_dashdash = true;
                    } else {
                        return Err(err);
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

        let mut consumed = true;
        match arg {
            "--not" => negated = !negated,
            "--count" => w.count = true,
            "--reverse" => w.reverse = true,
            "--topo-order" => {
                w.order = Order::Topo;
                w.order_explicit = true;
                w.sort_mode = SortMode::Topo;
            }
            "--date-order" => {
                w.order = Order::CommitDate;
                w.order_explicit = true;
                w.sort_mode = SortMode::Date;
            }
            "--author-date-order" => {
                w.order = Order::AuthorDate;
                w.order_explicit = true;
                w.sort_mode = SortMode::AuthorDate;
            }
            "--first-parent" => w.first_parent = true,
            "--exclude-first-parent-only" => w.exclude_first_parent_only = true,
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
            "--indexed-objects" => {
                w.saw_rev_arg = true;
                for (oid, path, is_tree) in collect_index_objects(repo) {
                    if negated {
                        w.indexed_exclude.push((oid, is_tree));
                    } else {
                        w.indexed_include.push((oid, path, is_tree));
                    }
                }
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
            "--ancestry-path" => {
                w.ancestry_path = true;
                w.ancestry_path_implicit_bottoms = true;
            }
            "--full-history" => w.full_history = true,
            "--simplify-merges" => w.simplify_merges = true,
            "--show-pulls" => w.show_pulls = true,
            "--full-diff" => w.full_diff = true,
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
                let list = collect_all_refs(repo.refs(), &excludes, pending_hidden.as_ref(), true)?;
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
                let list =
                    collect_refs_for_glob(repo.refs(), pat, &excludes, pending_hidden.as_ref())?;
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
        if let Some(rest) = arg
            .strip_prefix("--until=")
            .or_else(|| arg.strip_prefix("--before="))
        {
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
            let cid = peel_to_commit(
                repo.odb(),
                &resolve_rev_with_hint(repo, None, rest, DisambiguateHint::Committish)?,
            )?;
            w.ancestry_path = true;
            w.ancestry_path_commits.push(cid);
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
        match parse_rev_spec_with_hint(repo, None, arg, DisambiguateHint::Committish) {
            Ok(spec) => {
                w.saw_rev_arg = true;
                w.raw_rev_args.push(arg.to_string());
                push_rev_spec_into_walk_opts(&mut w, &spec, negated, Some(arg));
            }
            Err(err) => {
                if w.ignore_missing {
                    w.saw_rev_arg = true;
                    i += 1;
                    continue;
                }
                if crate::cmd::pathspec::is_dwim_pathspec(repo, opts, arg) {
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
            match parse_rev_spec_with_hint(repo, None, trimmed, DisambiguateHint::Committish) {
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

// ===========================================================================
// Commit filtering, fast counter, ancestry-path, and `rev-list`
// ===========================================================================

/// Fast-path commit counter for `rev-list --count <tip>` when no complex exclusions/filters are
/// needed. Parses only `parent <40-hex>` lines from commit objects without full commit/body
/// decoding or priority-queue sorting.
pub(crate) fn fast_count_reachable_commits(odb: &Odb, tips: &[ObjectId]) -> Result<usize, CliError> {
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

pub(crate) fn commit_passes_filters(commit: &Commit, w: &WalkOpts) -> Result<bool, CliError> {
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

pub(crate) fn has_post_commit_filters(w: &WalkOpts) -> bool {
    w.min_parents.is_some()
        || w.max_parents.is_some()
        || w.max_age.is_some()
        || w.min_age.is_some()
        || !w.author_pats.is_empty()
        || !w.committer_pats.is_empty()
        || !w.grep_pats.is_empty()
        || w.ancestry_path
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

pub(crate) fn read_commit_time(odb: &Odb, oid: &ObjectId) -> i64 {
    odb.read(oid)
        .ok()
        .flatten()
        .and_then(|o| Commit::parse(o.data()).ok())
        .map(|c| c.committer().when().seconds())
        .unwrap_or(0)
}

pub(crate) fn cmd_rev_list(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let w = parse_walk_args(&repo, opts, args, false)?;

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
        && w.indexed_include.is_empty()
        && w.indexed_exclude.is_empty()
        && !w.symmetric
        && !w.first_parent
        && !w.exclude_first_parent_only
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

    let use_simplify = needs_history_simplification(&w, pathspec.as_ref());

    let can_stream_directly = !use_simplify
        && w.no_walk.is_none()
        && !w.objects
        && !w.children
        && w.disk_usage.is_none()
        && !w.boundary
        && w.indexed_include.is_empty()
        && w.indexed_exclude.is_empty()
        && !has_post_commit_filters(&w);

    if can_stream_directly {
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

    // Materialize commits via `--no-walk`, exact history-simplification engine, or `RevWalk`.
    let (mut commits, rewritten_parents, boundaries): (
        Vec<ObjectId>,
        HashMap<ObjectId, Vec<ObjectId>>,
        Vec<ObjectId>,
    ) = if let Some(sorted) = w.no_walk {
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
        (list, HashMap::new(), Vec::new())
    } else if use_simplify {
        let res = run_simplified_walk(repo.odb(), &w, pathspec.as_ref())?;
        (res.commits, res.rewritten_parents, res.boundaries)
    } else {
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
        let list = walk.collect_all()?;
        let bounds = if w.boundary {
            walk.boundary_commits().to_vec()
        } else {
            Vec::new()
        };
        (list, HashMap::new(), bounds)
    };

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

    // Left-right / cherry-mark / cherry-pick (two-stage pathspec-scoped patch-ids)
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
        if w.left_right || w.cherry_mark {
            let mut left = 0usize;
            let mut right = 0usize;
            let mut same = 0usize;
            if let Some(ref si) = side_info {
                for cid in &filtered {
                    if w.cherry_mark && si.patch_same.contains(cid) {
                        same += 1;
                    } else {
                        match si.side.get(cid) {
                            Some('<') => left += 1,
                            Some('>') => right += 1,
                            _ => left += 1,
                        }
                    }
                }
            }
            if w.left_right && w.cherry_mark {
                println!("{}\t{}\t{}", left, right, same);
            } else if w.left_right {
                println!("{}\t{}", left, right);
            } else {
                println!("{}\t{}", left + right, same);
            }
        } else {
            println!("{}", filtered.len());
        }
        return Ok(0);
    }

    // Build `--children` map if needed (using rewritten parents when available)
    let children_map = if w.children {
        let mut cmap: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
        for &cid in &filtered {
            if let Some(rps) = rewritten_parents.get(&cid) {
                for p in rps {
                    cmap.entry(*p).or_default().push(cid);
                }
            } else if let Some(obj) = repo.odb().read(&cid)? {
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

    // When `--reverse` is active with `--boundary`, boundary commits come first (in reverse order)
    // followed by the already-reversed commits, matching upstream Git (`t6013.3`).
    if w.boundary && w.reverse {
        for bid in boundaries.iter().rev() {
            emit_rev_list_commit_with_parents(
                &repo,
                &w,
                bid,
                Some('-'),
                None,
                children_map.as_ref(),
                &mut first,
                &mut out,
            )?;
        }
    }

    for cid in &filtered {
        let mark = side_info.as_ref().and_then(|si| si.display_mark(cid, &w));
        let rps = rewritten_parents.get(cid).map(|v| v.as_slice());
        emit_rev_list_commit_with_parents(
            &repo,
            &w,
            cid,
            mark,
            rps,
            children_map.as_ref(),
            &mut first,
            &mut out,
        )?;
    }

    if w.boundary && !w.reverse {
        for bid in &boundaries {
            emit_rev_list_commit_with_parents(
                &repo,
                &w,
                bid,
                Some('-'),
                None,
                children_map.as_ref(),
                &mut first,
                &mut out,
            )?;
        }
    }
    out.flush()?;
    Ok(0)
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
    emit_rev_list_commit_with_parents(repo, w, cid, mark, None, children_map, first, out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_rev_list_commit_with_parents(
    repo: &Repo,
    w: &WalkOpts,
    cid: &ObjectId,
    mark: Option<char>,
    rewritten_parents: Option<&[ObjectId]>,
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
        let (formatted, is_tformat) = format_commit_cli_with_parents(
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
            rewritten_parents,
            children_map,
            None,
        )?;
        if show_commit_hdr {
            if !*first && !is_tformat {
                writeln!(out)?;
            }
            write!(out, "commit {}", display_oid)?;
            if w.parents {
                let ps = rewritten_parents.unwrap_or_else(|| commit.parents());
                for p in ps {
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
        if let Some(rps) = rewritten_parents {
            for p in rps {
                let pid = if abbrev_commit {
                    abbrev_oid(repo.odb(), repo.config(), p, w.abbrev)
                } else {
                    p.to_hex()
                };
                write!(out, " {}", pid)?;
            }
        } else if let Some(obj) = repo.odb().read(cid)? {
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

// ===========================================================================
// `--bisect` / `--bisect-vars` / `--bisect-all`
// ===========================================================================

pub(crate) fn estimate_bisect_steps(all: usize) -> usize {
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

    let mut scored: Vec<(ObjectId, usize, usize)> = Vec::with_capacity(total);
    for &cid in &candidates {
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

// ===========================================================================
// `--objects` / `--indexed-objects` / `--disk-usage` / `--verify-objects`
// ===========================================================================

#[allow(clippy::too_many_arguments)]
fn emit_indexed_objects(
    odb: &Odb,
    w: &WalkOpts,
    excluded_objs: &HashSet<ObjectId>,
    seen: &mut HashSet<ObjectId>,
    pathspec: Option<&Pathspec>,
    emitted: &mut Vec<(ObjectId, Option<String>, u64)>,
    omitted: &mut Vec<ObjectId>,
    missing: &mut Vec<ObjectId>,
    total_du: &mut u64,
) -> Result<(), CliError> {
    for (oid, path, is_tree) in &w.indexed_include {
        if *is_tree {
            if let Some(ps) = pathspec {
                if !path.is_empty()
                    && !ps.matches_prefix(path.as_bytes())
                    && !ps.matches(path.as_bytes(), true)
                {
                    continue;
                }
            }
            collect_tree_objects(
                odb,
                oid,
                path,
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
        } else {
            if let Some(ps) = pathspec {
                if !ps.matches(path.as_bytes(), false) {
                    continue;
                }
            }
            if excluded_objs.contains(oid) || !seen.insert(*oid) {
                continue;
            }
            match odb.read(oid)? {
                Some(bobj) => {
                    let blen = bobj.data().len() as u64;
                    let bsz = object_disk_size(odb, oid, blen);
                    if filter_allows(w.filter_spec.as_ref(), bobj.kind(), blen, 0) {
                        *total_du = total_du.saturating_add(bsz);
                        emitted.push((*oid, Some(path.clone()), bsz));
                    } else {
                        omitted.push(*oid);
                    }
                }
                None => handle_missing_obj(w.missing_mode, oid, missing)?,
            }
        }
    }
    Ok(())
}

fn run_rev_list_objects(
    repo: &Repo,
    w: &WalkOpts,
    commits: &[ObjectId],
    boundaries: &[ObjectId],
    pathspec: Option<&Pathspec>,
) -> Result<i32, CliError> {
    let odb = repo.odb();

    // Collect excluded objects from negative tips, boundary commits, and `--not --indexed-objects`.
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
    for &(oid, is_tree) in &w.indexed_exclude {
        if is_tree {
            exclude_trees.push(oid);
        } else {
            excluded_objs.insert(oid);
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
        emit_indexed_objects(
            odb,
            w,
            &excluded_objs,
            &mut seen,
            pathspec,
            &mut emitted,
            &mut omitted,
            &mut missing,
            &mut total_du,
        )?;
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
        // Default Git ordering: emit ALL commits first, then non-commit tips, indexed objects & trees/blobs.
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
        emit_indexed_objects(
            odb,
            w,
            &excluded_objs,
            &mut seen,
            pathspec,
            &mut emitted,
            &mut omitted,
            &mut missing,
            &mut total_du,
        )?;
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
// `CommitGraph` (`--graph`)
// ===========================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum GraphState {
    Commit,
    PostMerge,
    Collapsing,
}

/// ASCII commit-graph column tracker matching upstream `graph.c` layout for linear,
/// branching, 2-parent merge, octopus merge, width padding, and diagonal collapsing.
pub(crate) struct CommitGraph {
    columns: Vec<ObjectId>,
    prev_state: GraphState,
    prev_collapsed_cols: HashSet<usize>,
}

impl CommitGraph {
    pub(crate) fn new() -> Self {
        CommitGraph {
            columns: Vec::new(),
            prev_state: GraphState::Commit,
            prev_collapsed_cols: HashSet::new(),
        }
    }

    /// Advances graph state for `commit` with `parents`, returning `(commit_line_prefix,
    /// continuation_prefix, post_merge_lines)`.
    pub(crate) fn advance(
        &mut self,
        oid: &ObjectId,
        parents: &[ObjectId],
    ) -> (String, String, Vec<String>) {
        let col = match self.columns.iter().position(|c| c == oid) {
            Some(idx) => idx,
            None => {
                self.columns.push(*oid);
                self.columns.len() - 1
            }
        };

        // Compute `new_cols` preserving track order and deduplicating.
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

        let width = 2 * self.columns.len().max(new_cols.len()).max(1);

        // Commit line prefix, using `/` for tracks that arrived diagonally on the previous
        // collapsing line and continue collapsing leftward on this commit (matching `graph.c`).
        let mut commit_pfx = String::with_capacity(width);
        for i in 0..self.columns.len() {
            if i == col {
                commit_pfx.push_str("* ");
            } else if i > col
                && self.prev_state == GraphState::Collapsing
                && self.prev_collapsed_cols.contains(&i)
                && new_cols
                    .iter()
                    .position(|c| c == &self.columns[i])
                    .map_or(false, |nc| nc < i)
            {
                commit_pfx.push_str("/ ");
            } else {
                commit_pfx.push_str("| ");
            }
        }
        while commit_pfx.len() < width {
            commit_pfx.push(' ');
        }

        let mut post_lines: Vec<String> = Vec::new();
        let mut next_state = GraphState::Commit;
        let mut next_collapsed_cols: HashSet<usize> = HashSet::new();

        if parents.len() >= 2 {
            let mut mline = String::with_capacity(width);
            for i in 0..self.columns.len() {
                if i < col {
                    mline.push_str("| ");
                } else if i == col {
                    mline.push('|');
                    for pi in 1..parents.len() {
                        if pi == 1 {
                            mline.push('\\');
                        } else {
                            mline.push_str(" \\");
                        }
                    }
                } else {
                    mline.push_str(" \\");
                }
            }
            while mline.len() < width {
                mline.push(' ');
            }
            post_lines.push(mline);
            next_state = GraphState::PostMerge;
        } else if new_cols.len() < self.columns.len() {
            // Character-level collapsing loop matching `graph_output_collapsing_line`.
            let map_len = (2 * self.columns.len()).max(width);
            let mut mapping: Vec<Option<usize>> = vec![None; map_len];
            for (i, c) in self.columns.iter().enumerate() {
                if i == col {
                    if let Some(p) = parents.first() {
                        mapping[2 * i] = new_cols.iter().position(|nc| nc == p);
                    }
                } else if *c != *oid {
                    mapping[2 * i] = new_cols.iter().position(|nc| nc == c);
                }
            }

            let needs_collapse = mapping
                .iter()
                .enumerate()
                .any(|(pos, opt)| opt.map_or(false, |t| pos != 2 * t));

            if needs_collapse {
                let mut guard = 0usize;
                while guard < map_len + 2 {
                    guard += 1;
                    let mut line = vec![' '; width];
                    let mut next_mapping: Vec<Option<usize>> = vec![None; map_len];
                    let mut step_collapsed: HashSet<usize> = HashSet::new();
                    let mut more_steps = false;

                    for pos in 0..mapping.len() {
                        let Some(target) = mapping[pos] else {
                            continue;
                        };
                        let target_pos = 2 * target;
                        if pos > target_pos {
                            let new_pos = pos - 1;
                            if new_pos < line.len() {
                                line[new_pos] = '/';
                            }
                            if new_pos > target_pos + 1 {
                                next_mapping[new_pos] = Some(target);
                                more_steps = true;
                            } else {
                                // Track has reached `target_pos` or `target_pos + 1` (diagonally aligned).
                                step_collapsed.insert(target);
                            }
                        } else if pos == target_pos {
                            if pos < line.len() {
                                line[pos] = '|';
                            }
                            next_mapping[pos] = Some(target);
                        } else {
                            let new_pos = pos + 1;
                            if new_pos < line.len() {
                                line[new_pos] = '\\';
                            }
                            if new_pos + 1 < target_pos {
                                next_mapping[new_pos] = Some(target);
                                more_steps = true;
                            }
                        }
                    }

                    post_lines.push(line.into_iter().collect());
                    next_state = GraphState::Collapsing;
                    next_collapsed_cols = step_collapsed;
                    if !more_steps {
                        break;
                    }
                    mapping = next_mapping;
                }
            }
        }

        self.columns = new_cols;
        self.prev_state = next_state;
        self.prev_collapsed_cols = next_collapsed_cols;

        let mut cont_pfx = String::new();
        for _ in 0..self.columns.len() {
            cont_pfx.push_str("| ");
        }

        (commit_pfx, cont_pfx, post_lines)
    }
}

// ===========================================================================
// `shortlog`
// ===========================================================================

/// Implements `git shortlog` using `parse_walk_args` for revision/pseudo-ref arguments.
pub(crate) fn cmd_shortlog(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let mut numbered = false;
    let mut summary = false;
    let mut show_email = false;
    let mut use_committer = false;
    let mut walk_args: Vec<String> = Vec::new();
    let mut seen_dashdash = false;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if seen_dashdash {
            walk_args.push(a.to_string());
            i += 1;
            continue;
        }
        if a == "--" {
            seen_dashdash = true;
            walk_args.push(a.to_string());
            i += 1;
            continue;
        }
        match a {
            "-n" | "--numbered" => numbered = true,
            "--no-numbered" => numbered = false,
            "-s" | "--summary" => summary = true,
            "--no-summary" => summary = false,
            "-e" | "--email" => show_email = true,
            "--no-email" => show_email = false,
            "-c" | "--committer" => use_committer = true,
            "--no-committer" => use_committer = false,
            "-w" => {
                // Optional wrap argument ignored if separate or default
            }
            s if s.starts_with("-w") => {}
            // Match upstream Git 2.39.5 `parse_options` before `setup_revisions`: detached `--glob`
            // is not accepted as a shortlog option (only `--glob=<pattern>` is forwarded).
            "--glob" => {
                return Err(CliError::usage("error: unknown option `glob'"));
            }
            s if s.starts_with('-')
                && !s.starts_with("--")
                && s.len() > 2
                && s[1..].bytes().all(|b| matches!(b, b'n' | b's' | b'e' | b'c')) =>
            {
                for b in s[1..].bytes() {
                    match b {
                        b'n' => numbered = true,
                        b's' => summary = true,
                        b'e' => show_email = true,
                        b'c' => use_committer = true,
                        _ => {}
                    }
                }
            }
            _ => {
                walk_args.push(a.to_string());
            }
        }
        i += 1;
    }

    let mut w = parse_walk_args(&repo, opts, &walk_args, false)?;
    if !w.saw_rev_arg && w.include.is_empty() && w.exclude.is_empty() && !w.stdin {
        if let Some(head_oid) = repo.refs().resolve("HEAD")? {
            w.include.push(head_oid);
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

    let commits = if needs_history_simplification(&w, pathspec.as_ref()) {
        run_simplified_walk(repo.odb(), &w, pathspec.as_ref())?.commits
    } else {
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
        walk.set_symmetric(w.symmetric);
        if let Some(ps) = pathspec.clone() {
            walk.set_pathspec(Some(ps));
        }
        walk.collect_all()?
    };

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

    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut skipped = 0usize;
    let mut count = 0usize;

    for cid in &commits {
        if let Some(max) = w.max_count {
            if count >= max {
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
        if skipped < w.skip {
            skipped += 1;
            continue;
        }
        count += 1;

        let ident = if use_committer {
            commit.committer()
        } else {
            commit.author()
        };
        let key = if show_email {
            format!("{} <{}>", ident.name(), ident.email())
        } else {
            ident.name().to_string()
        };
        let subject = commit.subject().trim().to_string();
        groups.entry(key).or_default().push(subject);
    }

    let mut ordered: Vec<(String, Vec<String>)> = groups.into_iter().collect();
    if numbered {
        ordered.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
    }

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for (author, mut subjects) in ordered {
        if summary {
            writeln!(out, "{:6}\t{}", subjects.len(), author)?;
        } else {
            writeln!(out, "{} ({}):", author, subjects.len())?;
            // Upstream Git prints each author's commits oldest-first (reversing walk order).
            subjects.reverse();
            for subj in subjects {
                writeln!(out, "      {}", subj)?;
            }
            writeln!(out)?;
        }
    }
    out.flush()?;
    Ok(0)
}

