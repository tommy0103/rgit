//! `git rev-parse`, `--parseopt`, and extended CLI revision resolution.
//!
//! Deep-module responsibilities:
//! - Extended revision resolution (`resolve_rev_extended`, `parse_rev_spec_extended`) adding
//!   `@{u}`/`@{upstream}`, `@{push}`, `@{-N}`, `.git/info/grafts` (`$GIT_GRAFT_FILE`) parent
//!   overrides, and full POSIX regex / `!` / `!!` / `!-` semantics for `^{/...}` and `:/...`.
//! - `git rev-parse` CLI command (`cmd_rev_parse`), including symbolic `^@`/`^!`/`^-`/range
//!   formatting in `emit_rev_parse_arg`.
//! - `git rev-parse --parseopt` (`cmd_rev_parse_parseopt`) matching Git 2.39.5 usage wrapping,
//!   4-space blurbs, group headers, column-26 option alignment, hidden (`*`) switches, exit code
//!   `129`, and shell-quoting rules.

use crate::cli_util::{
    abbrev_oid, empty_tree_oid, parse_git_date_now, resolve_rev_with_index, CliError,
    EMPTY_TREE_HEX,
};
use crate::cmd::rev::load_index_view_if_needed;
use crate::cmd::rev_list::{
    collect_all_refs, collect_refs_for_glob, collect_refs_for_prefix, hidden_ref_excludes,
    resolve_ref_entry, HiddenRefFilter,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_hash_zlib::InflateStream;
use rgit_object::{Commit, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Head, RefValue};
use rgit_revwalk_diff::pretty::format_timestamp;
use rgit_revwalk_diff::{
    grep_bytes, merge_base_all, peel, peel_to_non_tag, GrepOptions, IndexView, RevSpec,
};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{self, BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};

// ===========================================================================
// Upstream / push / @{-N} shorthand helpers
// ===========================================================================

/// Resolves a branch's upstream refname (`refs/remotes/...` or `refs/heads/...`) from config.
pub(crate) fn resolve_upstream_refname(repo: &Repo, branch_short: &str) -> Result<String, CliError> {
    let full_branch = format!("refs/heads/{}", branch_short);
    let is_current_unborn = matches!(
        repo.refs().read_head()?,
        Head::Unborn { refname } if refname == full_branch
    );
    if repo.refs().read(&full_branch)?.is_none() && !is_current_unborn {
        return Err(CliError::fatal(format!(
            "no such branch: '{}'",
            branch_short
        )));
    }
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
        if merge.starts_with("refs/") {
            return Ok(merge);
        }
        return Ok(format!("refs/heads/{}", merge));
    }
    // Map through `remote.<remote>.fetch` refspecs.
    let fetch_specs = cfg.get_all(&format!("remote.{}.fetch", remote));
    let full_merge = if merge.starts_with("refs/") {
        merge.clone()
    } else {
        format!("refs/heads/{}", merge)
    };
    for spec in &fetch_specs {
        if spec.starts_with('^') {
            continue;
        }
        let spec = spec.strip_prefix('+').unwrap_or(spec);
        if let Some((src, dst)) = spec.split_once(':') {
            if let Some(mapped) = apply_simple_refspec(src, dst, &merge)
                .or_else(|| apply_simple_refspec(src, dst, &full_merge))
            {
                return Ok(mapped);
            }
        }
    }
    Err(CliError::fatal(format!(
        "upstream branch '{}' not stored as a remote-tracking branch",
        merge
    )))
}

/// Resolves a branch's push destination refname (`@{push}`) from config.
pub(crate) fn resolve_push_refname(repo: &Repo, branch_short: &str) -> Result<String, CliError> {
    let cfg = repo.config();
    let push_remote = cfg
        .get(&format!("branch.{}.pushremote", branch_short))
        .or_else(|| cfg.get("remote.pushdefault"))
        .or_else(|| cfg.get(&format!("branch.{}.remote", branch_short)))
        .or_else(|| {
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
    if let (Some((src_prefix, src_suffix)), Some((dst_prefix, dst_suffix))) =
        (src.split_once('*'), dst.split_once('*'))
    {
        let mid = candidate
            .strip_prefix(src_prefix)?
            .strip_suffix(src_suffix)?;
        Some(format!("{}{}{}", dst_prefix, mid, dst_suffix))
    } else if src == candidate {
        Some(dst.to_string())
    } else {
        None
    }
}

/// Resolves `@{-N}` (the Nth previous branch from HEAD reflog) to its short branch name or OID.
pub(crate) fn resolve_previous_branch(repo: &Repo, n: usize) -> Result<String, CliError> {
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
pub(crate) fn try_expand_at_shorthand(
    repo: &Repo,
    expr: &str,
) -> Result<Option<(String, String)>, CliError> {
    // Never expand shorthands past a top-level `:` (e.g. `HEAD:@{upstream}` is a tree path).
    let search_end = find_top_level_colon(expr).unwrap_or(expr.len());
    if search_end == 0 {
        return Ok(None);
    }
    let prefix = &expr[..search_end];

    if let Some(rest) = prefix.strip_prefix("@{-") {
        if let Some(close) = rest.find('}') {
            let num_str = &rest[..close];
            if let Ok(n) = num_str.parse::<usize>() {
                let prev = resolve_previous_branch(repo, n)?;
                let tail = &expr[3 + close + 1..];
                let expanded = format!("{}{}", prev, tail);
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

    if let Some(at_pos) = prefix.find("@{") {
        let before = &prefix[..at_pos];
        let after = &prefix[at_pos + 2..];
        if let Some(close) = after.find('}') {
            let inside = &after[..close];
            let tail = &expr[at_pos + 2 + close + 1..];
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
                    // Do NOT strip `refs/heads/`; `refs/heads/my-side@{upstream}` must fail
                    // with `fatal: no such branch: 'refs/heads/my-side'`.
                    before.to_string()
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

// ===========================================================================
// Grafts (`.git/info/grafts` / `$GIT_GRAFT_FILE`) & `^{/...}` regex search
// ===========================================================================

/// Reads commit parent overrides from `$GIT_GRAFT_FILE` (if set and non-empty) or
/// `<common_dir>/info/grafts`. Returns an empty map if no grafts file exists.
pub(crate) fn read_grafts_map(repo: &Repo) -> HashMap<ObjectId, Vec<ObjectId>> {
    let path = match env::var("GIT_GRAFT_FILE").ok().filter(|s| !s.is_empty()) {
        Some(p) => PathBuf::from(p),
        None => repo.paths().common_dir().join("info").join("grafts"),
    };
    let Ok(text) = fs::read_to_string(&path) else {
        return HashMap::new();
    };
    let mut map = HashMap::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut toks = line.split_ascii_whitespace();
        let Some(commit_hex) = toks.next() else {
            continue;
        };
        let Ok(commit_oid) = ObjectId::from_hex(commit_hex) else {
            continue;
        };
        let mut parents = Vec::new();
        let mut valid = true;
        for p_hex in toks {
            match ObjectId::from_hex(p_hex) {
                Ok(p_oid) => parents.push(p_oid),
                Err(_) => {
                    valid = false;
                    break;
                }
            }
        }
        if valid {
            map.insert(commit_oid, parents);
        }
    }
    map
}

fn commit_parents_with_grafts(
    repo: &Repo,
    grafts_cache: &mut Option<HashMap<ObjectId, Vec<ObjectId>>>,
    commit_id: &ObjectId,
) -> Result<Vec<ObjectId>, CliError> {
    let grafts = grafts_cache.get_or_insert_with(|| read_grafts_map(repo));
    if let Some(parents) = grafts.get(commit_id) {
        return Ok(parents.clone());
    }
    let obj = repo
        .odb()
        .read(commit_id)?
        .ok_or_else(|| CliError::fatal(format!("missing commit {}", commit_id)))?;
    let commit = Commit::parse(obj.data())?;
    Ok(commit.parents().to_vec())
}

/// Parses the `<needle>` after `^{/` or `:/` into `(negated, regex_pattern)`:
/// - `!!<pat>` -> literal `!` prefix: `(false, "!<pat>")`
/// - `!-<pat>` -> negated regex (empty `<pat>` rejected): `(true, "<pat>")`
/// - `!` or `!<other>` -> invalid syntax error
/// - `<pat>` -> positive regex: `(false, "<pat>")`
fn parse_caret_slash_pattern(needle: &str) -> Result<(bool, &str), CliError> {
    if let Some(rest) = needle.strip_prefix('!') {
        if rest.starts_with('!') {
            Ok((false, rest))
        } else if let Some(neg_pat) = rest.strip_prefix('-') {
            if neg_pat.is_empty() {
                return Err(CliError::fatal(format!(
                    "invalid commit search pattern '^{{/{}}}'",
                    needle
                )));
            }
            Ok((true, neg_pat))
        } else {
            Err(CliError::fatal(format!(
                "invalid commit search pattern '^{{/{}}}'",
                needle
            )))
        }
    } else {
        Ok((false, needle))
    }
}

fn commit_message_matches(msg: &str, pattern: &str) -> Result<bool, CliError> {
    if pattern.is_empty() {
        return Ok(true);
    }
    let opts = GrepOptions {
        text: true,
        max_count: Some(1),
        ..Default::default()
    };
    let haystack = if msg.is_empty() {
        b"\n".as_slice()
    } else {
        msg.as_bytes()
    };
    let matches = grep_bytes("", haystack, pattern, &opts)
        .map_err(|e| CliError::fatal(format!("invalid regex '{}': {}", pattern, e)))?;
    Ok(!matches.is_empty())
}

fn search_commits_for_message_regex(
    repo: &Repo,
    grafts_cache: &mut Option<HashMap<ObjectId, Vec<ObjectId>>>,
    tips: &[ObjectId],
    needle: &str,
    full_expr: &str,
) -> Result<ObjectId, CliError> {
    let (negate, pattern) = parse_caret_slash_pattern(needle)?;
    // Validate regex upfront even if tips is empty.
    if !pattern.is_empty() {
        let _ = commit_message_matches("", pattern)?;
    }
    if tips.is_empty() {
        return Err(CliError::fatal(format!(
            "ambiguous argument '{}': no commits found",
            full_expr
        )));
    }

    let odb = repo.odb();
    let mut heap: BinaryHeap<(i64, ObjectId)> = BinaryHeap::new();
    let mut seen: HashSet<ObjectId> = HashSet::new();

    for &tip in tips {
        if seen.insert(tip) {
            if let Some(obj) = odb.read(&tip)? {
                if obj.kind() == ObjectKind::Commit {
                    let c = Commit::parse(obj.data())?;
                    heap.push((c.committer().when().seconds(), tip));
                }
            }
        }
    }

    while let Some((_ts, cid)) = heap.pop() {
        let obj = odb
            .read(&cid)?
            .ok_or_else(|| CliError::fatal(format!("missing commit {}", cid)))?;
        let commit = Commit::parse(obj.data())?;
        let matched = commit_message_matches(commit.message(), pattern)?;
        if matched ^ negate {
            return Ok(cid);
        }
        let parents = commit_parents_with_grafts(repo, grafts_cache, &cid)?;
        for p in parents {
            if seen.insert(p) {
                if let Some(pobj) = odb.read(&p)? {
                    if pobj.kind() == ObjectKind::Commit {
                        let pc = Commit::parse(pobj.data())?;
                        heap.push((pc.committer().when().seconds(), p));
                    }
                }
            }
        }
    }

    Err(CliError::fatal(format!(
        "ambiguous argument '{}': no commit message matching '{}' found",
        full_expr, needle
    )))
}

fn search_all_refs_for_message_regex(
    repo: &Repo,
    grafts_cache: &mut Option<HashMap<ObjectId, Vec<ObjectId>>>,
    needle: &str,
) -> Result<ObjectId, CliError> {
    let odb = repo.odb();
    let refs = repo.refs();
    let mut tips = Vec::new();
    let mut seen = HashSet::new();

    if let Some(head_id) = refs.resolve("HEAD")? {
        if let Some(cid) = peel(odb, &head_id, ObjectKind::Commit)? {
            if seen.insert(cid) {
                tips.push(cid);
            }
        }
    }
    for entry in refs.list("refs/")? {
        if let Some(oid) = refs.resolve(entry.name().as_str())? {
            if let Some(cid) = peel(odb, &oid, ObjectKind::Commit)? {
                if seen.insert(cid) {
                    tips.push(cid);
                }
            }
        }
    }

    search_commits_for_message_regex(repo, grafts_cache, &tips, needle, &format!(":/{}", needle))
}

fn find_top_level_colon(expr: &str) -> Option<usize> {
    let mut brace_depth = 0usize;
    for (i, &b) in expr.as_bytes().iter().enumerate() {
        match b {
            b'{' => brace_depth += 1,
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            b':' if brace_depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

fn find_matching_brace(s: &str, open_pos: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.get(open_pos) != Some(&b'{') {
        return None;
    }
    let mut depth = 0usize;
    for (i, &b) in bytes.iter().enumerate().skip(open_pos) {
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

fn split_base_and_suffixes(expr: &str) -> (&str, usize) {
    let bytes = expr.as_bytes();
    for i in 0..bytes.len() {
        match bytes[i] {
            b'^' | b'~' => return (&expr[..i], i),
            b'@' if i + 1 < bytes.len() && bytes[i + 1] == b'{' => return (&expr[..i], i),
            _ => {}
        }
    }
    (expr, expr.len())
}

/// Finds a trailing top-level `^-` or `^-<digits>` suffix outside `{...}`.
fn find_top_level_trailing_caret_minus(expr: &str) -> Option<usize> {
    let bytes = expr.as_bytes();
    let mut brace_depth = 0usize;
    let mut last_pos = None;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => brace_depth += 1,
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            b'^' if brace_depth == 0 && bytes.get(i + 1) == Some(&b'-') => {
                last_pos = Some(i);
            }
            _ => {}
        }
        i += 1;
    }
    let pos = last_pos?;
    let after = &expr[pos + 2..];
    if after.is_empty() || after.bytes().all(|b| b.is_ascii_digit()) {
        Some(pos)
    } else {
        None
    }
}

// ===========================================================================
// Object & ref disambiguation (`t1512`) + colon-path diagnosis (`t1506`)
// ===========================================================================

/// Context hint controlling short object ID disambiguation (overrides `core.disambiguate`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DisambiguateHint {
    /// No caller context hint: consult `core.disambiguate`, falling back to `Any`.
    None,
    /// Explicitly accept any object type without filtering.
    Any,
    /// Exact commit object (e.g. `commit-tree -p <parent>`, describe `-g<hex>`).
    Commit,
    /// Commit or tag peeling to a commit (e.g. `^{commit}`, `^0`, `A..B`, `log`, `reset`).
    Committish,
    /// Exact tree object (e.g. `commit-tree <tree>`).
    Tree,
    /// Tree, commit, or tag peeling to a tree (e.g. `<rev>:<path>`, `^{tree}`).
    Treeish,
    /// Exact blob object (e.g. `^{blob}`, `apply --build-fake-ancestor`).
    Blob,
    /// Exact tag object (e.g. `^{tag}`).
    Tag,
}

/// Outcome of prefix disambiguation against the ODB.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DisambiguateResult {
    Unique(ObjectId),
    Ambiguous,
    NotFound,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CandidateKind {
    CorruptZlib,
    InvalidType,
    Tag,
    Commit,
    Tree,
    Blob,
}

impl CandidateKind {
    fn sort_rank(self) -> u8 {
        match self {
            CandidateKind::CorruptZlib | CandidateKind::InvalidType => 0,
            CandidateKind::Tag => 1,
            CandidateKind::Commit => 2,
            CandidateKind::Tree => 3,
            CandidateKind::Blob => 4,
        }
    }
}

/// Internal error carrying whether ambiguity diagnostics or a fatal diagnosis were already produced.
#[derive(Debug)]
enum RevResolveErr {
    /// Ambiguity error + candidate hints were already emitted (never re-emit or retry).
    Ambiguous,
    /// Specific fatal diagnostic (invalid object name, path diagnosis, reflog bounds, invalid
    /// object type, outside repository, etc.) that MUST be reported directly.
    Fatal(CliError),
    /// Revision did not match any ref or object (caller may fall back to filename/wildcard check).
    NotFound(CliError),
}

impl RevResolveErr {
    fn into_cli_error(self, expr: &str) -> CliError {
        match self {
            RevResolveErr::Fatal(e) => e,
            RevResolveErr::Ambiguous => CliError::fatal(format!(
                "ambiguous argument '{}': unknown revision or path not in the working tree.\n\
                 Use '--' to separate paths from revisions, like this:\n\
                 'git <command> [<revision>...] -- [<file>...]'",
                expr
            )),
            RevResolveErr::NotFound(e) => e,
        }
    }
}

impl From<rgit_odb_pack::Error> for RevResolveErr {
    fn from(e: rgit_odb_pack::Error) -> Self {
        RevResolveErr::Fatal(CliError::from(e))
    }
}

impl From<rgit_refs_config::Error> for RevResolveErr {
    fn from(e: rgit_refs_config::Error) -> Self {
        RevResolveErr::Fatal(CliError::from(e))
    }
}

impl From<rgit_object::Error> for RevResolveErr {
    fn from(e: rgit_object::Error) -> Self {
        RevResolveErr::Fatal(CliError::from(e))
    }
}

impl From<rgit_revwalk_diff::Error> for RevResolveErr {
    fn from(e: rgit_revwalk_diff::Error) -> Self {
        RevResolveErr::Fatal(CliError::from(e))
    }
}

fn resolve_effective_hint(repo: &Repo, caller_hint: DisambiguateHint) -> DisambiguateHint {
    if caller_hint != DisambiguateHint::None {
        return caller_hint;
    }
    let Some(val) = repo.config().get("core.disambiguate") else {
        return DisambiguateHint::Any;
    };
    match val.trim().to_ascii_lowercase().as_str() {
        "commit" => DisambiguateHint::Commit,
        "committish" => DisambiguateHint::Committish,
        "tree" => DisambiguateHint::Tree,
        "treeish" => DisambiguateHint::Treeish,
        "blob" => DisambiguateHint::Blob,
        "tag" => DisambiguateHint::Tag,
        _ => DisambiguateHint::Any,
    }
}

fn find_loose_object_path(odb: &Odb, oid: &ObjectId) -> Option<PathBuf> {
    let p = odb.loose().path_for(oid);
    if p.exists() {
        return Some(p);
    }
    for alt in odb.alternates() {
        if let Some(ap) = find_loose_object_path(alt, oid) {
            return Some(ap);
        }
    }
    None
}

fn inspect_loose_corrupt_or_bad_type(odb: &Odb, oid: &ObjectId) -> CandidateKind {
    let Some(path) = find_loose_object_path(odb, oid) else {
        return CandidateKind::CorruptZlib;
    };
    let Ok(mut file) = fs::File::open(&path) else {
        return CandidateKind::CorruptZlib;
    };
    let mut raw = [0u8; 256];
    let Ok(n) = file.read(&mut raw) else {
        return CandidateKind::CorruptZlib;
    };
    if n == 0 {
        return CandidateKind::CorruptZlib;
    }
    let mut inflate = InflateStream::new();
    let mut header_buf = Vec::with_capacity(64);
    let mut scratch = Vec::with_capacity(128);
    for chunk in raw[..n].chunks(16) {
        scratch.clear();
        if inflate.update_into(chunk, &mut scratch).is_err() {
            return CandidateKind::CorruptZlib;
        }
        if let Some(nul) = scratch.iter().position(|&b| b == 0) {
            header_buf.extend_from_slice(&scratch[..nul]);
            if let Some(sp) = header_buf.iter().position(|&b| b == b' ') {
                let kind_bytes = &header_buf[..sp];
                if !matches!(kind_bytes, b"blob" | b"tree" | b"commit" | b"tag") {
                    return CandidateKind::InvalidType;
                }
            } else {
                return CandidateKind::InvalidType;
            }
            return CandidateKind::CorruptZlib;
        }
        header_buf.extend_from_slice(&scratch);
        if header_buf.len() > 64 {
            return CandidateKind::CorruptZlib;
        }
    }
    CandidateKind::CorruptZlib
}

fn inspect_candidate_kind(repo: &Repo, oid: &ObjectId) -> CandidateKind {
    match repo.odb().read_header(oid) {
        Ok(Some((ObjectKind::Tag, _))) => CandidateKind::Tag,
        Ok(Some((ObjectKind::Commit, _))) => CandidateKind::Commit,
        Ok(Some((ObjectKind::Tree, _))) => CandidateKind::Tree,
        Ok(Some((ObjectKind::Blob, _))) => CandidateKind::Blob,
        Ok(None) | Err(_) => inspect_loose_corrupt_or_bad_type(repo.odb(), oid),
    }
}

fn candidate_matches_hint(
    repo: &Repo,
    oid: &ObjectId,
    kind: CandidateKind,
    hint: DisambiguateHint,
) -> bool {
    match hint {
        DisambiguateHint::None | DisambiguateHint::Any => true,
        DisambiguateHint::Commit => kind == CandidateKind::Commit,
        DisambiguateHint::Committish => {
            kind == CandidateKind::Commit
                || (kind == CandidateKind::Tag
                    && peel(repo.odb(), oid, ObjectKind::Commit)
                        .ok()
                        .flatten()
                        .is_some())
        }
        DisambiguateHint::Tree => kind == CandidateKind::Tree,
        DisambiguateHint::Treeish => {
            matches!(kind, CandidateKind::Tree | CandidateKind::Commit)
                || (kind == CandidateKind::Tag
                    && peel(repo.odb(), oid, ObjectKind::Tree)
                        .ok()
                        .flatten()
                        .is_some())
        }
        DisambiguateHint::Blob => kind == CandidateKind::Blob,
        DisambiguateHint::Tag => kind == CandidateKind::Tag,
    }
}

fn format_candidate_hint_line(repo: &Repo, oid: &ObjectId, kind: CandidateKind) -> String {
    let abbrev = abbrev_oid(repo.odb(), repo.config(), oid, None);
    match kind {
        CandidateKind::CorruptZlib | CandidateKind::InvalidType => {
            format!("hint:   {} [bad object]", abbrev)
        }
        CandidateKind::Blob => format!("hint:   {} blob", abbrev),
        CandidateKind::Tree => format!("hint:   {} tree", abbrev),
        CandidateKind::Commit => {
            if let Ok(Some(obj)) = repo.odb().read(oid) {
                if let Ok(commit) = Commit::parse(obj.data()) {
                    let date =
                        format_timestamp(commit.author().when(), "short", None).unwrap_or_default();
                    let subject = commit.message().lines().next().unwrap_or("");
                    return format!("hint:   {} commit {} - {}", abbrev, date, subject);
                }
            }
            format!("hint:   {} commit", abbrev)
        }
        CandidateKind::Tag => {
            if let Ok(Some(obj)) = repo.odb().read(oid) {
                if let Ok(tag) = Tag::parse(obj.data()) {
                    if let Some(tagger) = tag.tagger() {
                        let date =
                            format_timestamp(tagger.when(), "short", None).unwrap_or_default();
                        return format!("hint:   {} tag {} - {}", abbrev, date, tag.name());
                    }
                    return format!("hint:   {} tag - {}", abbrev, tag.name());
                }
            }
            format!("hint:   {} tag", abbrev)
        }
    }
}

/// Disambiguates a short hex object prefix against both loose and packed objects, honouring
/// `caller_hint` (or `core.disambiguate` when `caller_hint == DisambiguateHint::None`).
///
/// When `emit_diag` is `true` and the prefix remains ambiguous:
/// - Emits `error: short object ID <prefix> is ambiguous` once.
/// - Returns `Err(CliError::fatal("invalid object type"))` if any candidate has an invalid
///   loose object header type (e.g. `OBJ_BAD`).
/// - Sorts candidates by type rank (`[bad object]` < `tag` < `commit` < `tree` < `blob`) then
///   OID hex, emits inflate errors for corrupt loose objects, and prints `hint: The candidates are:`.
pub(crate) fn disambiguate_prefix(
    repo: &Repo,
    prefix: &str,
    caller_hint: DisambiguateHint,
    emit_diag: bool,
) -> Result<DisambiguateResult, CliError> {
    if prefix.len() < 4
        || prefix.len() > 40
        || !prefix.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Ok(DisambiguateResult::NotFound);
    }

    let mut matches = repo.odb().resolve_prefix(prefix)?;
    matches.sort();
    matches.dedup();

    if matches.is_empty() {
        return Ok(DisambiguateResult::NotFound);
    }
    if matches.len() == 1 {
        return Ok(DisambiguateResult::Unique(matches[0]));
    }

    let all: Vec<(ObjectId, CandidateKind)> = matches
        .iter()
        .map(|oid| (*oid, inspect_candidate_kind(repo, oid)))
        .collect();

    let effective_hint = resolve_effective_hint(repo, caller_hint);
    let mut shown: Vec<(ObjectId, CandidateKind)> = match effective_hint {
        DisambiguateHint::None | DisambiguateHint::Any => all,
        _ => {
            let filtered: Vec<(ObjectId, CandidateKind)> = all
                .iter()
                .copied()
                .filter(|(oid, kind)| candidate_matches_hint(repo, oid, *kind, effective_hint))
                .collect();
            if filtered.len() == 1 {
                return Ok(DisambiguateResult::Unique(filtered[0].0));
            }
            if filtered.is_empty() {
                all
            } else {
                filtered
            }
        }
    };

    if emit_diag {
        eprintln!("error: short object ID {} is ambiguous", prefix);
        if shown.iter().any(|(_, k)| *k == CandidateKind::InvalidType) {
            return Err(CliError::fatal("invalid object type"));
        }
        shown.sort_by(|(oid_a, kind_a), (oid_b, kind_b)| {
            kind_a.sort_rank().cmp(&kind_b.sort_rank()).then_with(|| oid_a.cmp(oid_b))
        });
        // Sort-phase inspection diagnostics for corrupt loose objects (matching upstream Git's
        // `sort_ambiguous` + `show_ambiguous_object` sequence).
        for (oid, kind) in &shown {
            if *kind == CandidateKind::CorruptZlib {
                eprintln!("error: inflate: data stream error (incorrect header check)");
                eprintln!("error: unable to unpack {} header", oid.to_hex());
            }
        }
        let mut hint_lines = Vec::with_capacity(shown.len());
        for (oid, kind) in &shown {
            if *kind == CandidateKind::CorruptZlib {
                eprintln!("error: inflate: data stream error (incorrect header check)");
                eprintln!("error: unable to unpack {} header", oid.to_hex());
            }
            hint_lines.push(format_candidate_hint_line(repo, oid, *kind));
        }
        eprintln!("hint: The candidates are:");
        for line in hint_lines {
            eprintln!("{}", line);
        }
    }

    Ok(DisambiguateResult::Ambiguous)
}

/// Parses a `git describe` output name `<tag>-<gen>-g<hex>` and returns the `<hex>` slice.
pub(crate) fn parse_describe_name(name: &str) -> Option<&str> {
    let g_pos = name.rfind("-g")?;
    let hex = &name[g_pos + 2..];
    if !(4..=40).contains(&hex.len()) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let before_g = &name[..g_pos];
    let dash_pos = before_g.rfind('-')?;
    if dash_pos == 0 {
        return None;
    }
    let gen_str = &before_g[dash_pos + 1..];
    if gen_str.is_empty() || !gen_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(hex)
}

/// Returns `true` if `arg` contains an unescaped glob wildcard (`*`, `?`, `[`).
/// Backslash-escaped characters (e.g. `\*`, `\\`) do NOT trigger the wildcard rule.
pub(crate) fn has_unescaped_glob_wildcard(arg: &str) -> bool {
    crate::cmd::pathspec::has_unescaped_glob_wildcard(arg)
}

fn warn_ambiguous_refs(repo: &Repo) -> bool {
    repo.config()
        .get_bool("core.warnambiguousrefs")
        .and_then(|r| r.ok())
        .unwrap_or(true)
}

fn resolve_ref_dwim_oid(repo: &Repo, name: &str) -> Result<Option<ObjectId>, CliError> {
    if name == "FETCH_HEAD" {
        return Ok(None);
    }
    let refs = repo.refs();
    let candidates = [
        name.to_string(),
        format!("refs/{}", name),
        format!("refs/tags/{}", name),
        format!("refs/heads/{}", name),
        format!("refs/remotes/{}", name),
        format!("refs/remotes/{}/HEAD", name),
    ];
    for cand in &candidates {
        if let Ok(Some(oid)) = refs.resolve(cand) {
            return Ok(Some(oid));
        }
    }
    Ok(None)
}

fn find_dangling_dwim_symref(repo: &Repo, name: &str) -> Option<String> {
    if name == "FETCH_HEAD" || name.contains("@{") || name == "@" {
        return None;
    }
    let refs = repo.refs();
    let candidates = [
        name.to_string(),
        format!("refs/{}", name),
        format!("refs/tags/{}", name),
        format!("refs/heads/{}", name),
        format!("refs/remotes/{}", name),
        format!("refs/remotes/{}/HEAD", name),
    ];
    for cand in candidates {
        if matches!(refs.read(&cand), Ok(Some(RefValue::Symbolic(_))))
            && matches!(refs.resolve(&cand), Ok(None))
        {
            return Some(cand);
        }
    }
    None
}

fn resolve_base_with_hint(
    repo: &Repo,
    base: &str,
    hint: DisambiguateHint,
    emit_diag: bool,
) -> Result<ObjectId, RevResolveErr> {
    let is_all_hex = !base.is_empty() && base.bytes().all(|b| b.is_ascii_hexdigit());

    // 1. Full 40-hex OID takes precedence over any ref with the same 40-hex name (`t1512.27`).
    if base.len() == 40 && is_all_hex {
        if let Ok(oid) = ObjectId::from_hex(base) {
            if repo.odb().exists(&oid)? || oid == empty_tree_oid() {
                if emit_diag
                    && warn_ambiguous_refs(repo)
                    && resolve_ref_dwim_oid(repo, base)
                        .map_err(RevResolveErr::Fatal)?
                        .is_some()
                {
                    eprintln!("warning: refname '{}' is ambiguous.", base);
                }
                return Ok(oid);
            }
        }
    }

    // 1b. Worktree-scoped refs (`main-worktree/<ref>`, `worktrees/<wt>/<ref>`) take
    //     precedence over DWIM refs and warn if a matching `refs/...` exists (`t1415`).
    if let Some((oid, ambiguous)) = crate::cli_util::resolve_worktree_ref(repo, base) {
        if ambiguous && emit_diag && warn_ambiguous_refs(repo) {
            eprintln!("warning: refname '{}' is ambiguous.", base);
        }
        return Ok(oid);
    }

    // 2. Ref DWIM lookup (short-hex ref wins over ODB prefix, with ambiguity warning `t1512.28`).
    if !base.contains("@{") && base != "@" {
        if let Some(ref_oid) = resolve_ref_dwim_oid(repo, base).map_err(RevResolveErr::Fatal)? {
            if (4..40).contains(&base.len())
                && is_all_hex
                && emit_diag
                && warn_ambiguous_refs(repo)
                && !repo.odb().resolve_prefix(base)?.is_empty()
            {
                eprintln!("warning: refname '{}' is ambiguous.", base);
            }
            return Ok(ref_oid);
        }
    }

    // 3. Short hex prefix disambiguation (4..40 hex chars).
    if (4..40).contains(&base.len()) && is_all_hex {
        match disambiguate_prefix(repo, base, hint, emit_diag) {
            Ok(DisambiguateResult::Unique(oid)) => return Ok(oid),
            Ok(DisambiguateResult::Ambiguous) => return Err(RevResolveErr::Ambiguous),
            Ok(DisambiguateResult::NotFound) => {}
            Err(e) => return Err(RevResolveErr::Fatal(e)),
        }
    }

    // 4. `git describe` output name `<tag>-<gen>-g<hex>` (disambiguated as exact `Commit`).
    if let Some(hex) = parse_describe_name(base) {
        if hex.len() == 40 {
            if let Ok(oid) = ObjectId::from_hex(hex) {
                if matches!(repo.odb().read_header(&oid)?, Some((ObjectKind::Commit, _))) {
                    return Ok(oid);
                }
            }
        } else {
            match disambiguate_prefix(repo, hex, DisambiguateHint::Commit, emit_diag) {
                Ok(DisambiguateResult::Unique(oid)) => {
                    if matches!(repo.odb().read_header(&oid)?, Some((ObjectKind::Commit, _))) {
                        return Ok(oid);
                    }
                }
                Ok(DisambiguateResult::Ambiguous) => return Err(RevResolveErr::Ambiguous),
                Ok(DisambiguateResult::NotFound) => {}
                Err(e) => return Err(RevResolveErr::Fatal(e)),
            }
        }
    }

    // 5. Fallback to `resolve_rev_with_index` (handles `@`, `FETCH_HEAD`, worktree refs,
    //    `@{date}`, `@{N}`, empty tree virtual OID, etc.).
    match resolve_rev_with_index(repo, None, base) {
        Ok(oid) => Ok(oid),
        Err(e) => {
            let msg = e.to_string();
            if (msg.contains("log for ") && (msg.contains(" only has ") || msg.contains(" is empty")))
                || msg.contains("no such branch: ")
                || msg.contains("no upstream configured for branch ")
                || msg.contains("HEAD does not point to a branch")
                || msg.contains("not stored as a remote-tracking branch")
            {
                Err(RevResolveErr::Fatal(e))
            } else {
                if emit_diag {
                    if let Some(dangling) = find_dangling_dwim_symref(repo, base) {
                        eprintln!("warning: ignoring dangling symref {}", dangling);
                    }
                }
                Err(RevResolveErr::NotFound(e))
            }
        }
    }
}

/// Resolves relative `./` / `../` path syntax in `<rev>:<path>` and `:<stage>:<path>`.
/// Returns `(normalized_repo_rel_path, was_relative)`.
fn resolve_colon_relative_path(
    repo: &Repo,
    raw_path: &str,
    active_prefix: &str,
) -> Result<(String, bool), CliError> {
    let is_rel = raw_path == "."
        || raw_path == ".."
        || raw_path.starts_with("./")
        || raw_path.starts_with("../");
    if !is_rel {
        return Ok((raw_path.to_string(), false));
    }

    let Some(wt) = repo.paths().work_tree() else {
        return Err(CliError::fatal(
            "relative path syntax can't be used outside working tree",
        ));
    };
    if !is_path_inside(repo.cwd(), wt) {
        return Err(CliError::fatal(
            "relative path syntax can't be used outside working tree",
        ));
    }

    let joined = if active_prefix.is_empty() {
        PathBuf::from(raw_path)
    } else {
        PathBuf::from(active_prefix).join(raw_path)
    };
    let normalized = normalize_path_lexical(&joined);
    let rel_str = normalized.to_string_lossy();
    if rel_str == ".." || rel_str.starts_with("../") {
        return Err(CliError::fatal(format!(
            "'{}' is outside repository at '{}'",
            raw_path,
            wt.display()
        )));
    }
    let clean = if rel_str == "." {
        String::new()
    } else {
        rel_str.into_owned()
    };
    Ok((clean, true))
}

fn lookup_tree_path_opt(
    odb: &Odb,
    tree_oid: &ObjectId,
    path_str: &str,
) -> Result<Option<ObjectId>, CliError> {
    let clean = path_str.strip_prefix("./").unwrap_or(path_str);
    if clean.is_empty() || clean == "." {
        return Ok(Some(*tree_oid));
    }
    if clean.starts_with('/') {
        return Ok(None);
    }
    if *tree_oid == empty_tree_oid() {
        return Ok(None);
    }

    let components: Vec<&str> = clean.split('/').filter(|c| !c.is_empty()).collect();
    let mut cur_id = *tree_oid;
    for (idx, comp) in components.iter().enumerate() {
        if *comp == "." {
            continue;
        }
        if *comp == ".." {
            return Ok(None);
        }
        let Some(obj) = odb.read(&cur_id)? else {
            return Ok(None);
        };
        if obj.kind() != ObjectKind::Tree {
            return Ok(None);
        }
        let tree = Tree::parse(obj.data())?;
        let Some(entry) = tree.get(comp.as_bytes()) else {
            return Ok(None);
        };
        cur_id = *entry.id();
        let is_last = idx + 1 == components.len();
        if !is_last && !entry.mode().is_tree() {
            return Ok(None);
        }
    }
    Ok(Some(cur_id))
}

fn worktree_path_exists(repo: &Repo, rel_path: &str) -> bool {
    if rel_path.is_empty() {
        return false;
    }
    repo.paths()
        .work_tree()
        .is_some_and(|wt| wt.join(rel_path).symlink_metadata().is_ok())
}

fn diagnose_invalid_tree_path(
    repo: &Repo,
    rev_part: &str,
    tree_oid: &ObjectId,
    raw_path: &str,
    resolved_path: &str,
    was_relative: bool,
    active_prefix: &str,
) -> CliError {
    if worktree_path_exists(repo, resolved_path) {
        return CliError::fatal(format!(
            "path '{}' exists on disk, but not in '{}'",
            resolved_path, rev_part
        ));
    }
    if !was_relative && !active_prefix.is_empty() {
        let prefixed = format!("{}{}", active_prefix, raw_path);
        if lookup_tree_path_opt(repo.odb(), tree_oid, &prefixed)
            .ok()
            .flatten()
            .is_some()
        {
            return CliError::fatal(format!(
                "path '{}' exists, but not '{}'\nhint: Did you mean '{}:{}' aka '{}:./{}'?",
                prefixed, raw_path, rev_part, prefixed, rev_part, raw_path
            ));
        }
    }
    CliError::fatal(format!(
        "path '{}' does not exist in '{}'",
        resolved_path, rev_part
    ))
}

fn diagnose_invalid_index_path(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    req_stage: u8,
    raw_path: &str,
    resolved_path: &str,
    was_relative: bool,
    active_prefix: &str,
) -> CliError {
    if let Some(idx) = index {
        for s in 0u8..=3u8 {
            if s != req_stage && idx.find(resolved_path.as_bytes(), s).is_some() {
                return CliError::fatal(format!(
                    "path '{}' is in the index, but not at stage {}\nhint: Did you mean ':{}:{}'?",
                    resolved_path, req_stage, s, resolved_path
                ));
            }
        }
        if !was_relative && !active_prefix.is_empty() {
            let prefixed = format!("{}{}", active_prefix, raw_path);
            let found_stage = (0u8..=3u8).find(|&s| idx.find(prefixed.as_bytes(), s).is_some());
            if let Some(s) = found_stage {
                return CliError::fatal(format!(
                    "path '{}' is in the index, but not '{}'\nhint: Did you mean ':{}:{}' aka ':{}:./{}'?",
                    prefixed, raw_path, s, prefixed, s, raw_path
                ));
            }
        }
    }
    if worktree_path_exists(repo, resolved_path) {
        return CliError::fatal(format!(
            "path '{}' exists on disk, but not in the index",
            resolved_path
        ));
    }
    CliError::fatal(format!(
        "path '{}' does not exist (neither on disk nor in the index)",
        resolved_path
    ))
}

fn hint_from_first_suffix(suffix: &str, fallback: DisambiguateHint) -> DisambiguateHint {
    if suffix.is_empty() {
        return fallback;
    }
    if suffix.starts_with("^{commit}") {
        DisambiguateHint::Committish
    } else if suffix.starts_with("^{tree}") {
        DisambiguateHint::Treeish
    } else if suffix.starts_with("^{blob}") {
        DisambiguateHint::Blob
    } else if suffix.starts_with("^{tag}") {
        DisambiguateHint::Tag
    } else if suffix.starts_with("^{/") {
        DisambiguateHint::Committish
    } else if suffix.starts_with("^{}") || suffix.starts_with("^{object}") {
        fallback
    } else if suffix.starts_with('^') || suffix.starts_with('~') {
        DisambiguateHint::Committish
    } else {
        fallback
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_single_rev_chain_internal(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    expr: &str,
    active_prefix: &str,
    hint: DisambiguateHint,
    emit_diag: bool,
    diagnose_paths: bool,
    grafts_cache: &mut Option<HashMap<ObjectId, Vec<ObjectId>>>,
) -> Result<ObjectId, RevResolveErr> {
    if expr.is_empty() {
        return Err(RevResolveErr::NotFound(CliError::fatal(
            "ambiguous argument '': empty revision",
        )));
    }

    // Leading `:` forms: `:/<regex>`, `:<path>`, `:<stage>:<path>`.
    if let Some(after_colon) = expr.strip_prefix(':') {
        if let Some(needle) = after_colon.strip_prefix('/') {
            return search_all_refs_for_message_regex(repo, grafts_cache, needle).map_err(|e| {
                let msg = e.to_string();
                if msg.contains("invalid commit search pattern") || msg.contains("invalid regex") {
                    RevResolveErr::Fatal(e)
                } else {
                    RevResolveErr::NotFound(e)
                }
            });
        }
        let (req_stage, raw_path) = if after_colon.len() >= 2
            && matches!(after_colon.as_bytes()[0], b'0'..=b'3')
            && after_colon.as_bytes()[1] == b':'
        {
            (after_colon.as_bytes()[0] - b'0', &after_colon[2..])
        } else {
            (0u8, after_colon)
        };
        let (resolved_path, was_relative) =
            resolve_colon_relative_path(repo, raw_path, active_prefix)
                .map_err(RevResolveErr::Fatal)?;
        if let Some(idx) = index {
            if let Some(entry) = idx.find(resolved_path.as_bytes(), req_stage) {
                return Ok(*entry.id);
            }
        }
        if diagnose_paths {
            return Err(RevResolveErr::Fatal(diagnose_invalid_index_path(
                repo,
                index,
                req_stage,
                raw_path,
                &resolved_path,
                was_relative,
                active_prefix,
            )));
        }
        return Err(RevResolveErr::NotFound(CliError::fatal(format!(
            "ambiguous argument '{}': path '{}' not in index at stage {}",
            expr, resolved_path, req_stage
        ))));
    }

    // `<rev>:<path>` (top-level `:` outside `{...}`).
    if let Some(colon_pos) = find_top_level_colon(expr) {
        let rev_part = &expr[..colon_pos];
        let raw_path = &expr[colon_pos + 1..];
        let base_oid = match resolve_single_rev_chain_internal(
            repo,
            index,
            rev_part,
            active_prefix,
            DisambiguateHint::Treeish,
            emit_diag,
            diagnose_paths,
            grafts_cache,
        ) {
            Ok(oid) => oid,
            Err(RevResolveErr::Ambiguous) => return Err(RevResolveErr::Ambiguous),
            Err(RevResolveErr::Fatal(e)) => return Err(RevResolveErr::Fatal(e)),
            Err(RevResolveErr::NotFound(e)) => {
                if diagnose_paths {
                    return Err(RevResolveErr::Fatal(CliError::fatal(format!(
                        "invalid object name '{}'.",
                        rev_part
                    ))));
                }
                return Err(RevResolveErr::NotFound(e));
            }
        };
        let (resolved_path, was_relative) =
            resolve_colon_relative_path(repo, raw_path, active_prefix)
                .map_err(RevResolveErr::Fatal)?;
        let tree_oid = if base_oid == empty_tree_oid() {
            empty_tree_oid()
        } else {
            match peel(repo.odb(), &base_oid, ObjectKind::Tree)? {
                Some(t) => t,
                None => {
                    if diagnose_paths {
                        return Err(RevResolveErr::Fatal(CliError::fatal(format!(
                            "invalid object name '{}'.",
                            rev_part
                        ))));
                    }
                    return Err(RevResolveErr::NotFound(CliError::fatal(format!(
                        "{} does not point to a tree",
                        rev_part
                    ))));
                }
            }
        };
        if let Some(oid) = lookup_tree_path_opt(repo.odb(), &tree_oid, &resolved_path)
            .map_err(RevResolveErr::Fatal)?
        {
            return Ok(oid);
        }
        if diagnose_paths {
            return Err(RevResolveErr::Fatal(diagnose_invalid_tree_path(
                repo,
                rev_part,
                &tree_oid,
                raw_path,
                &resolved_path,
                was_relative,
                active_prefix,
            )));
        }
        return Err(RevResolveErr::NotFound(CliError::fatal(format!(
            "path '{}' does not exist in '{}'",
            resolved_path, rev_part
        ))));
    }

    // Expand `@{-N}`, `@{u}`/`@{upstream}`, `@{push}` shorthands first.
    if let Some((refname, tail)) =
        try_expand_at_shorthand(repo, expr).map_err(RevResolveErr::Fatal)?
    {
        let rewritten = format!("{}{}", refname, tail);
        return resolve_single_rev_chain_internal(
            repo,
            index,
            &rewritten,
            active_prefix,
            hint,
            emit_diag,
            diagnose_paths,
            grafts_cache,
        );
    }

    let (_base_str, rest_start) = split_base_and_suffixes(expr);
    let cursor = if rest_start < expr.len() && expr[rest_start..].starts_with("@{") {
        let close = find_matching_brace(expr, rest_start + 1).ok_or_else(|| {
            RevResolveErr::NotFound(CliError::fatal(format!(
                "ambiguous argument '{}': unknown revision or path not in the working tree.",
                expr
            )))
        })?;
        close + 1
    } else {
        rest_start
    };

    let base_and_at = &expr[..cursor];
    let suffix = &expr[cursor..];
    if suffix.is_empty() {
        return resolve_base_with_hint(repo, expr, hint, emit_diag);
    }

    // Virtual empty tree `4b825dc642cb6eb9a060e54bf8d69288fbee4904^{tree}` / `^{}`.
    if base_and_at.eq_ignore_ascii_case(EMPTY_TREE_HEX)
        && (suffix == "^{tree}" || suffix == "^{}")
    {
        return Ok(empty_tree_oid());
    }

    let base_hint = hint_from_first_suffix(suffix, hint);
    let mut current_id = resolve_base_with_hint(repo, base_and_at, base_hint, emit_diag)?;
    let odb = repo.odb();
    let sbytes = suffix.as_bytes();
    let mut pos = 0usize;

    while pos < sbytes.len() {
        match sbytes[pos] {
            b'^' => {
                pos += 1;
                if pos < sbytes.len() && sbytes[pos] == b'{' {
                    let close = find_matching_brace(suffix, pos).ok_or_else(|| {
                        RevResolveErr::NotFound(CliError::fatal(format!(
                            "ambiguous argument '{}': unknown revision or path not in the working tree.",
                            expr
                        )))
                    })?;
                    let spec = &suffix[pos + 1..close];
                    current_id = match spec {
                        "" => peel_to_non_tag(odb, &current_id)?,
                        "object" => {
                            if odb.exists(&current_id)? {
                                current_id
                            } else {
                                return Err(RevResolveErr::NotFound(CliError::fatal(format!(
                                    "object {} not found",
                                    current_id
                                ))));
                            }
                        }
                        "commit" => peel(odb, &current_id, ObjectKind::Commit)?.ok_or_else(|| {
                            RevResolveErr::NotFound(CliError::fatal(format!(
                                "{} cannot be peeled to commit",
                                expr
                            )))
                        })?,
                        "tree" => peel(odb, &current_id, ObjectKind::Tree)?.ok_or_else(|| {
                            RevResolveErr::NotFound(CliError::fatal(format!(
                                "{} cannot be peeled to tree",
                                expr
                            )))
                        })?,
                        "blob" => peel(odb, &current_id, ObjectKind::Blob)?.ok_or_else(|| {
                            RevResolveErr::NotFound(CliError::fatal(format!(
                                "{} cannot be peeled to blob",
                                expr
                            )))
                        })?,
                        "tag" => peel(odb, &current_id, ObjectKind::Tag)?.ok_or_else(|| {
                            RevResolveErr::NotFound(CliError::fatal(format!(
                                "{} cannot be peeled to tag",
                                expr
                            )))
                        })?,
                        _ if spec.starts_with('/') => {
                            let start_commit = peel(odb, &current_id, ObjectKind::Commit)?
                                .ok_or_else(|| {
                                    RevResolveErr::NotFound(CliError::fatal(format!(
                                        "{} cannot search non-commit",
                                        expr
                                    )))
                                })?;
                            search_commits_for_message_regex(
                                repo,
                                grafts_cache,
                                &[start_commit],
                                &spec[1..],
                                expr,
                            )
                            .map_err(|e| {
                                let msg = e.to_string();
                                if msg.contains("invalid commit search pattern")
                                    || msg.contains("invalid regex")
                                {
                                    RevResolveErr::Fatal(e)
                                } else {
                                    RevResolveErr::NotFound(e)
                                }
                            })?
                        }
                        _ => {
                            return Err(RevResolveErr::NotFound(CliError::fatal(format!(
                                "unknown peel specifier '^{{{}}}' in {}",
                                spec, expr
                            ))));
                        }
                    };
                    pos = close + 1;
                } else {
                    let num_start = pos;
                    while pos < sbytes.len() && sbytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    let n: usize = if pos == num_start {
                        1
                    } else {
                        suffix[num_start..pos].parse::<usize>().map_err(|_| {
                            RevResolveErr::NotFound(CliError::fatal(format!(
                                "ambiguous argument '{}'",
                                expr
                            )))
                        })?
                    };
                    let commit_id = peel(odb, &current_id, ObjectKind::Commit)?.ok_or_else(|| {
                        RevResolveErr::NotFound(CliError::fatal(format!("{} is not a commit", expr)))
                    })?;
                    if n == 0 {
                        current_id = commit_id;
                    } else {
                        let parents = commit_parents_with_grafts(repo, grafts_cache, &commit_id)
                            .map_err(RevResolveErr::Fatal)?;
                        current_id = *parents.get(n - 1).ok_or_else(|| {
                            RevResolveErr::NotFound(CliError::fatal(format!(
                                "{} has no parent #{}",
                                expr, n
                            )))
                        })?;
                    }
                }
            }
            b'~' => {
                pos += 1;
                let num_start = pos;
                while pos < sbytes.len() && sbytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                let n: usize = if pos == num_start {
                    1
                } else {
                    suffix[num_start..pos].parse::<usize>().map_err(|_| {
                        RevResolveErr::NotFound(CliError::fatal(format!(
                            "ambiguous argument '{}'",
                            expr
                        )))
                    })?
                };
                let mut cur = peel(odb, &current_id, ObjectKind::Commit)?.ok_or_else(|| {
                    RevResolveErr::NotFound(CliError::fatal(format!("{} is not a commit", expr)))
                })?;
                for _ in 0..n {
                    let parents = commit_parents_with_grafts(repo, grafts_cache, &cur)
                        .map_err(RevResolveErr::Fatal)?;
                    cur = *parents.first().ok_or_else(|| {
                        RevResolveErr::NotFound(CliError::fatal(format!(
                            "{} does not have {} ancestors",
                            expr, n
                        )))
                    })?;
                }
                current_id = cur;
            }
            _ => {
                return Err(RevResolveErr::NotFound(CliError::fatal(format!(
                    "ambiguous argument '{}': unknown revision or path not in the working tree.",
                    expr
                ))));
            }
        }
    }

    Ok(current_id)
}

#[allow(clippy::too_many_arguments)]
fn try_parse_parent_shorthand_internal(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    expr: &str,
    active_prefix: &str,
    emit_diag: bool,
    diagnose_paths: bool,
    grafts_cache: &mut Option<HashMap<ObjectId, Vec<ObjectId>>>,
) -> Result<Option<RevSpec>, RevResolveErr> {
    if expr.starts_with(':') || find_top_level_colon(expr).is_some() {
        return Ok(None);
    }
    let odb = repo.odb();

    if let Some(prefix) = expr.strip_suffix("^@") {
        if prefix.is_empty() {
            return Err(RevResolveErr::NotFound(CliError::fatal(format!(
                "ambiguous argument '{}'",
                expr
            ))));
        }
        let id = resolve_single_rev_chain_internal(
            repo,
            index,
            prefix,
            active_prefix,
            DisambiguateHint::Committish,
            emit_diag,
            diagnose_paths,
            grafts_cache,
        )?;
        let commit_id = peel(odb, &id, ObjectKind::Commit)?.ok_or_else(|| {
            RevResolveErr::NotFound(CliError::fatal(format!("{} is not a commit", expr)))
        })?;
        let parents = commit_parents_with_grafts(repo, grafts_cache, &commit_id)
            .map_err(RevResolveErr::Fatal)?;
        return Ok(Some(RevSpec {
            include: parents,
            exclude: Vec::new(),
            range: None,
            symmetric: false,
            from_stdin: false,
        }));
    }

    if let Some(prefix) = expr.strip_suffix("^!") {
        if prefix.is_empty() {
            return Err(RevResolveErr::NotFound(CliError::fatal(format!(
                "ambiguous argument '{}'",
                expr
            ))));
        }
        let id = resolve_single_rev_chain_internal(
            repo,
            index,
            prefix,
            active_prefix,
            DisambiguateHint::Committish,
            emit_diag,
            diagnose_paths,
            grafts_cache,
        )?;
        let commit_id = peel(odb, &id, ObjectKind::Commit)?.ok_or_else(|| {
            RevResolveErr::NotFound(CliError::fatal(format!("{} is not a commit", expr)))
        })?;
        let parents = commit_parents_with_grafts(repo, grafts_cache, &commit_id)
            .map_err(RevResolveErr::Fatal)?;
        return Ok(Some(RevSpec {
            include: vec![id],
            exclude: parents,
            range: None,
            symmetric: false,
            from_stdin: false,
        }));
    }

    if let Some(caret_pos) = find_top_level_trailing_caret_minus(expr) {
        let after = &expr[caret_pos + 2..];
        let n: usize = if after.is_empty() {
            1
        } else {
            after.parse::<usize>().map_err(|_| {
                RevResolveErr::NotFound(CliError::fatal(format!("ambiguous argument '{}'", expr)))
            })?
        };
        if n == 0 {
            return Err(RevResolveErr::NotFound(CliError::fatal(format!(
                "ambiguous argument '{}'",
                expr
            ))));
        }
        let prefix = &expr[..caret_pos];
        if prefix.is_empty() {
            return Err(RevResolveErr::NotFound(CliError::fatal(format!(
                "ambiguous argument '{}'",
                expr
            ))));
        }
        let id = resolve_single_rev_chain_internal(
            repo,
            index,
            prefix,
            active_prefix,
            DisambiguateHint::Committish,
            emit_diag,
            diagnose_paths,
            grafts_cache,
        )?;
        let commit_id = peel(odb, &id, ObjectKind::Commit)?.ok_or_else(|| {
            RevResolveErr::NotFound(CliError::fatal(format!("{} is not a commit", expr)))
        })?;
        let parents = commit_parents_with_grafts(repo, grafts_cache, &commit_id)
            .map_err(RevResolveErr::Fatal)?;
        let parent = *parents.get(n - 1).ok_or_else(|| {
            RevResolveErr::NotFound(CliError::fatal(format!(
                "{} has no parent #{}",
                prefix, n
            )))
        })?;
        return Ok(Some(RevSpec {
            include: vec![id],
            exclude: vec![parent],
            range: Some((parent, id)),
            symmetric: false,
            from_stdin: false,
        }));
    }

    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn parse_rev_spec_internal(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    expr: &str,
    active_prefix: &str,
    hint: DisambiguateHint,
    emit_diag: bool,
    diagnose_paths: bool,
) -> Result<RevSpec, RevResolveErr> {
    let expr_trimmed = expr.trim();
    if expr_trimmed.is_empty() {
        return Err(RevResolveErr::NotFound(CliError::fatal(
            "ambiguous argument '': empty revision",
        )));
    }
    let mut grafts_cache = None;

    // 1. Leading exclusion `^<rev>`
    if let Some(rest) = expr_trimmed.strip_prefix('^') {
        if rest.is_empty() {
            return Err(RevResolveErr::NotFound(CliError::fatal(format!(
                "ambiguous argument '{}'",
                expr
            ))));
        }
        let excl_hint = if hint == DisambiguateHint::None {
            DisambiguateHint::Committish
        } else {
            hint
        };
        let oid = resolve_single_rev_chain_internal(
            repo,
            index,
            rest,
            active_prefix,
            excl_hint,
            emit_diag,
            diagnose_paths,
            &mut grafts_cache,
        )?;
        return Ok(RevSpec {
            include: Vec::new(),
            exclude: vec![oid],
            range: None,
            symmetric: false,
            from_stdin: false,
        });
    }

    // 2. Range `lhs..rhs` or `lhs...rhs` (both ends take `Committish` hint, `t1512.12-13`).
    if let Some((lhs, rhs, sym)) = split_range_expr(expr_trimmed) {
        let lhs_expr = if lhs.is_empty() { "HEAD" } else { lhs };
        let rhs_expr = if rhs.is_empty() { "HEAD" } else { rhs };
        let lhs_id = resolve_single_rev_chain_internal(
            repo,
            index,
            lhs_expr,
            active_prefix,
            DisambiguateHint::Committish,
            emit_diag,
            diagnose_paths,
            &mut grafts_cache,
        )?;
        let rhs_id = resolve_single_rev_chain_internal(
            repo,
            index,
            rhs_expr,
            active_prefix,
            DisambiguateHint::Committish,
            emit_diag,
            diagnose_paths,
            &mut grafts_cache,
        )?;
        return if sym {
            Ok(RevSpec {
                include: vec![lhs_id, rhs_id],
                exclude: Vec::new(),
                range: Some((lhs_id, rhs_id)),
                symmetric: true,
                from_stdin: false,
            })
        } else {
            Ok(RevSpec {
                include: vec![rhs_id],
                exclude: vec![lhs_id],
                range: Some((lhs_id, rhs_id)),
                symmetric: false,
                from_stdin: false,
            })
        };
    }

    // 3. Parent shorthands (`^@`, `^!`, `^-`, `^-<n>`)
    if let Some(spec) = try_parse_parent_shorthand_internal(
        repo,
        index,
        expr_trimmed,
        active_prefix,
        emit_diag,
        diagnose_paths,
        &mut grafts_cache,
    )? {
        return Ok(spec);
    }

    // 4. Single object expression
    let oid = resolve_single_rev_chain_internal(
        repo,
        index,
        expr_trimmed,
        active_prefix,
        hint,
        emit_diag,
        diagnose_paths,
        &mut grafts_cache,
    )?;
    Ok(RevSpec {
        include: vec![oid],
        exclude: Vec::new(),
        range: None,
        symmetric: false,
        from_stdin: false,
    })
}

/// Resolves a single revision expression with an explicit `DisambiguateHint` (emitting ambiguity
/// diagnostics to stderr).
pub(crate) fn resolve_rev_with_hint(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    expr: &str,
    hint: DisambiguateHint,
) -> Result<ObjectId, CliError> {
    let mut grafts_cache = None;
    resolve_single_rev_chain_internal(
        repo,
        index,
        expr,
        repo.prefix(),
        hint,
        true,
        false,
        &mut grafts_cache,
    )
    .map_err(|e| e.into_cli_error(expr))
}

/// Resolves a single revision expression with an explicit `DisambiguateHint` without emitting
/// stderr diagnostics (used for speculative revision-vs-path checks such as `git reset`).
pub(crate) fn resolve_rev_with_hint_quiet(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    expr: &str,
    hint: DisambiguateHint,
) -> Result<ObjectId, CliError> {
    let mut grafts_cache = None;
    resolve_single_rev_chain_internal(
        repo,
        index,
        expr,
        repo.prefix(),
        hint,
        false,
        false,
        &mut grafts_cache,
    )
    .map_err(|e| e.into_cli_error(expr))
}

/// Resolves a single revision expression (supporting `@{push}`, `@{u}`, `@{-N}`, `@{<date>}`,
/// `.git/info/grafts`, `^{/...}` regex/negation, describe names, and full disambiguation).
pub(crate) fn resolve_rev_extended(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    expr: &str,
) -> Result<ObjectId, CliError> {
    resolve_rev_with_hint(repo, index, expr, DisambiguateHint::None)
}

/// Parses a single revision or range expression with an explicit `DisambiguateHint`.
pub(crate) fn parse_rev_spec_with_hint(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    expr: &str,
    hint: DisambiguateHint,
) -> Result<RevSpec, CliError> {
    parse_rev_spec_internal(repo, index, expr, repo.prefix(), hint, true, false)
        .map_err(|e| e.into_cli_error(expr))
}

/// Parses a single revision or range expression with extended `@{-N}` / `@{push}` / `@{u}` /
/// `<ref>@{<date>}` / grafts / `^{/...}` regex / disambiguation support.
pub(crate) fn parse_rev_spec_extended(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    expr: &str,
) -> Result<RevSpec, CliError> {
    parse_rev_spec_with_hint(repo, index, expr, DisambiguateHint::None)
}

pub(crate) fn split_range_expr(expr: &str) -> Option<(&str, &str, bool)> {
    // Bare `..` is a parent-directory path, never a `HEAD..HEAD` range (`t1506.18`).
    if expr == ".." {
        return None;
    }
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
pub(crate) fn resolve_full_refname(repo: &Repo, name: &str) -> Result<Option<String>, CliError> {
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
pub(crate) fn abbreviate_refname(repo: &Repo, full_ref: &str, strict: bool) -> String {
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

// ===========================================================================
// Quoting & path utilities
// ===========================================================================

/// Shell single-quote helper matching Git's `sq_quote_buf`.
pub(crate) fn sq_quote(s: &str) -> String {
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
pub(crate) fn relative_path_between(base: &Path, target: &Path) -> PathBuf {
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

pub(crate) fn normalize_path_lexical(path: &Path) -> PathBuf {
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

pub(crate) fn is_worktree_specific_git_path(rel: &str) -> bool {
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
// `rev-parse` command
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

pub(crate) fn cmd_rev_parse(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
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

    // Pre-scan for `--` (which still separates revisions from paths even after `--end-of-options`).
    let has_dashdash = {
        let mut found = false;
        let mut k = 0usize;
        let mut eoo = false;
        while k < args.len() {
            let a = args[k].as_str();
            if a == "--" {
                found = true;
                break;
            }
            if !eoo {
                match a {
                    "--end-of-options" => eoo = true,
                    "--default" | "--prefix" | "--git-path" | "--resolve-git-dir" => {
                        k += 1;
                    }
                    _ => {}
                }
            }
            k += 1;
        }
        found
    };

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
    let mut pending_hidden: Option<HiddenRefFilter> = None;
    let mut end_of_options = false;
    let mut seen_dashdash = false;
    let mut seen_filename = false;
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

        // `--` separates revisions from paths even after `--end-of-options` (`t1506.30`).
        if arg == "--" {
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
                    if show_flags && !revs_only {
                        out_lines.push("--end-of-options".to_string());
                        saw_any_output = true;
                    }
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
                    let formatted = format_git_dir_output(opts, repo, &cwd, path_format_absolute);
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
                    let hidden = pending_hidden.take();
                    let list = collect_all_refs(repo.refs(), &excludes, hidden.as_ref(), false)?;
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
                    if pending_hidden.is_some() {
                        return Err(CliError::new(
                            128,
                            "error: --exclude-hidden cannot be used together with --branches",
                        ));
                    }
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
                    if pending_hidden.is_some() {
                        return Err(CliError::new(
                            128,
                            "error: --exclude-hidden cannot be used together with --branches",
                        ));
                    }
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
                    if pending_hidden.is_some() {
                        return Err(CliError::new(
                            128,
                            "error: --exclude-hidden cannot be used together with --tags",
                        ));
                    }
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
                    if pending_hidden.is_some() {
                        return Err(CliError::new(
                            128,
                            "error: --exclude-hidden cannot be used together with --tags",
                        ));
                    }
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
                    if pending_hidden.is_some() {
                        return Err(CliError::new(
                            128,
                            "error: --exclude-hidden cannot be used together with --remotes",
                        ));
                    }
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
                    if pending_hidden.is_some() {
                        return Err(CliError::new(
                            128,
                            "error: --exclude-hidden cannot be used together with --remotes",
                        ));
                    }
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
                    let hidden = pending_hidden.take();
                    let list = collect_refs_for_glob(repo.refs(), pat, &excludes, hidden.as_ref())?;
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
                    if pending_hidden.is_some() {
                        return Err(CliError::fatal("--exclude-hidden= passed more than once"));
                    }
                    let sec = &s["--exclude-hidden=".len()..];
                    let repo = get_repo(&mut repo_cache)?;
                    pending_hidden = Some(hidden_ref_excludes(repo.config(), sec)?);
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

            // Filename-mode lock (`t1506.17`): once a positional filename has been accepted,
            // every subsequent positional arg (before `--`) is verified as a filename rather
            // than parsed as a revision.
            if seen_filename {
                if !revs_only {
                    let rel = if active_prefix.is_empty() {
                        arg.to_string()
                    } else {
                        format!("{}{}", active_prefix, arg)
                    };
                    if show_non_flags {
                        non_revs.push(rel);
                        saw_any_output = true;
                    }
                    if !is_valid_worktree_filename(repo, active_prefix, arg) {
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
                        return Err(CliError::fatal(format!(
                            "{}: no such path in the working tree.\n\
                             Use 'git <command> -- <path>...' to specify paths that do not exist locally.",
                            arg
                        )));
                    }
                }
                i += 1;
                continue;
            }

            let idx_view = load_index_view_if_needed(repo, arg);
            let idx_ref = idx_view.as_ref().map(|v| v as &dyn IndexView);
            match emit_rev_parse_arg_internal(
                repo,
                idx_ref,
                arg,
                active_prefix,
                negated,
                short,
                symbolic,
                symbolic_full_name,
                abbrev_ref,
                !quiet,
                true,
            ) {
                Ok(lines) => {
                    out_lines.extend(lines);
                    saw_any_rev = true;
                    saw_any_output = true;
                    i += 1;
                    continue;
                }
                Err(err) => {
                    // Any positional argument before an explicit `--` MUST be a revision (`t1506.20-21,29`).
                    if has_dashdash {
                        if revs_only && matches!(err, RevResolveErr::NotFound(_)) {
                            i += 1;
                            continue;
                        }
                        return match err {
                            RevResolveErr::Fatal(e) => Err(e),
                            RevResolveErr::Ambiguous | RevResolveErr::NotFound(_) => {
                                Err(CliError::fatal(format!("bad revision '{}'", arg)))
                            }
                        };
                    }

                    match err {
                        RevResolveErr::Fatal(e) => {
                            return Err(e);
                        }
                        RevResolveErr::Ambiguous => {
                            if revs_only {
                                i += 1;
                                continue;
                            }
                            return Err(err.into_cli_error(arg));
                        }
                        RevResolveErr::NotFound(_) => {
                            if !revs_only && is_valid_worktree_filename(repo, active_prefix, arg) {
                                seen_filename = true;
                                if show_non_flags {
                                    let rel = if active_prefix.is_empty() {
                                        arg.to_string()
                                    } else {
                                        format!("{}{}", active_prefix, arg)
                                    };
                                    non_revs.push(rel);
                                    saw_any_output = true;
                                }
                                i += 1;
                                continue;
                            }
                            if revs_only {
                                i += 1;
                                continue;
                            }
                            // Upstream `rev-parse` echoes an unrecognised non-revision argument
                            // before reporting the ambiguity, and callers (e.g. t5404) rely on
                            // command substitution seeing that spelling even on failure.
                            if show_non_flags {
                                out_lines.push(arg.to_string());
                                saw_any_output = true;
                            }
                            {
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
                            }
                            return Err(CliError::fatal(format!(
                                "ambiguous argument '{}': unknown revision or path not in the working tree.\n\
                                 Use '--' to separate paths from revisions, like this:\n\
                                 'git <command> [<revision>...] -- [<file>...]'",
                                arg
                            )));
                        }
                    }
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

        let active_prefix = arg_prefix.as_deref().unwrap_or_else(|| repo.prefix());
        let idx_view = load_index_view_if_needed(repo, &target);
        let idx_ref = idx_view.as_ref().map(|v| v as &dyn IndexView);

        if target.starts_with('^') || split_range_expr(&target).is_some() {
            if quiet {
                return Ok(1);
            }
            return Err(CliError::fatal("Needed a single revision"));
        }

        let mut grafts_cache = None;
        let resolved = match resolve_single_rev_chain_internal(
            repo,
            idx_ref,
            &target,
            active_prefix,
            DisambiguateHint::None,
            !quiet,
            false,
            &mut grafts_cache,
        ) {
            Ok(oid) => Ok(oid),
            Err(RevResolveErr::NotFound(e)) => match parse_bare_full_oid(&target) {
                Some(oid) => Ok(oid),
                None => Err(RevResolveErr::NotFound(e)),
            },
            Err(other) => Err(other),
        };

        match resolved {
            Ok(oid) => {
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
            Err(e) => {
                if quiet {
                    return Ok(1);
                }
                if let RevResolveErr::Fatal(fe) = e {
                    let msg = fe.to_string();
                    if msg.contains("no such branch: ")
                        || msg.contains("no upstream configured for branch ")
                        || msg.contains("HEAD does not point to a branch")
                        || msg.contains("not stored as a remote-tracking branch")
                        || msg.contains("no push destination configured for branch ")
                        || msg.contains("has no upstream branch")
                        || (msg.contains("log for ")
                            && (msg.contains(" only has ") || msg.contains(" is empty")))
                        || msg.contains("outside repository")
                        || msg.contains("relative path syntax")
                        || msg.contains("invalid object type")
                    {
                        return Err(fe);
                    }
                }
                return Err(CliError::fatal("Needed a single revision"));
            }
        }
    }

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
fn format_emit_entry(
    repo: &Repo,
    oid: &ObjectId,
    is_neg: bool,
    sym_name: Option<&str>,
    short: Option<Option<usize>>,
    symbolic: bool,
    symbolic_full_name: bool,
    abbrev_ref: Option<bool>,
) -> Result<Option<String>, RevResolveErr> {
    let pfx = if is_neg { "^" } else { "" };
    if symbolic_full_name {
        if let Some(name) = sym_name {
            if let Some(rf) = resolve_full_refname(repo, name).map_err(RevResolveErr::Fatal)? {
                return Ok(Some(format!("{}{}", pfx, rf)));
            }
        }
        return Ok(None);
    }
    if let Some(strict) = abbrev_ref {
        if let Some(name) = sym_name {
            if let Some(rf) = resolve_full_refname(repo, name).map_err(RevResolveErr::Fatal)? {
                return Ok(Some(format!(
                    "{}{}",
                    pfx,
                    abbreviate_refname(repo, &rf, strict)
                )));
            }
            if name == "HEAD" || name == "@" {
                return Ok(Some(format!("{}HEAD", pfx)));
            }
            return Ok(Some(format!("{}{}", pfx, name)));
        }
        return Ok(Some(format!(
            "{}{}",
            pfx,
            format_oid_with_short(repo, oid, short)
        )));
    }
    if symbolic {
        if let Some(name) = sym_name {
            return Ok(Some(format!("{}{}", pfx, name)));
        }
        return Ok(Some(format!(
            "{}{}",
            pfx,
            format_oid_with_short(repo, oid, short)
        )));
    }
    Ok(Some(format!(
        "{}{}",
        pfx,
        format_oid_with_short(repo, oid, short)
    )))
}

fn is_valid_worktree_filename(repo: &Repo, active_prefix: &str, arg: &str) -> bool {
    if has_unescaped_glob_wildcard(arg) {
        return true;
    }
    if let Some(wt) = repo.paths().work_tree() {
        let rel = if active_prefix.is_empty() {
            PathBuf::from(arg)
        } else {
            PathBuf::from(active_prefix).join(arg)
        };
        if wt.join(&rel).symlink_metadata().is_ok() {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_rev_parse_arg(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    arg: &str,
    negated: bool,
    short: Option<Option<usize>>,
    symbolic: bool,
    symbolic_full_name: bool,
    abbrev_ref: Option<bool>,
) -> Result<Vec<String>, CliError> {
    emit_rev_parse_arg_internal(
        repo,
        index,
        arg,
        repo.prefix(),
        negated,
        short,
        symbolic,
        symbolic_full_name,
        abbrev_ref,
        true,
        false,
    )
    .map_err(|e| e.into_cli_error(arg))
}

#[allow(clippy::too_many_arguments)]
fn emit_rev_parse_arg_internal(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    arg: &str,
    active_prefix: &str,
    negated: bool,
    short: Option<Option<usize>>,
    symbolic: bool,
    symbolic_full_name: bool,
    abbrev_ref: Option<bool>,
    emit_diag: bool,
    diagnose_paths: bool,
) -> Result<Vec<String>, RevResolveErr> {
    let spec = match parse_rev_spec_internal(
        repo,
        index,
        arg,
        active_prefix,
        DisambiguateHint::None,
        emit_diag,
        diagnose_paths,
    ) {
        Ok(s) => s,
        Err(RevResolveErr::NotFound(err)) => {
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
            return Err(RevResolveErr::NotFound(err));
        }
        Err(other) => return Err(other),
    };
    let mut lines = Vec::new();
    let trimmed = arg.trim();

    // 1. Symmetric range `lhs...rhs`: emit rhs, lhs, and ^<merge-base>...
    if spec.symmetric {
        if let Some((lhs, rhs)) = spec.range {
            let (lhs_name, rhs_name) = match split_range_expr(trimmed) {
                Some((l, r, _)) => (
                    if l.is_empty() { "HEAD" } else { l },
                    if r.is_empty() { "HEAD" } else { r },
                ),
                None => ("HEAD", "HEAD"),
            };
            let bases = merge_base_all(repo.odb(), &lhs, &rhs)?;
            if let Some(s) = format_emit_entry(
                repo,
                &rhs,
                negated,
                Some(rhs_name),
                short,
                symbolic,
                symbolic_full_name,
                abbrev_ref,
            )? {
                lines.push(s);
            }
            if let Some(s) = format_emit_entry(
                repo,
                &lhs,
                negated,
                Some(lhs_name),
                short,
                symbolic,
                symbolic_full_name,
                abbrev_ref,
            )? {
                lines.push(s);
            }
            for b in bases {
                if let Some(s) = format_emit_entry(
                    repo,
                    &b,
                    !negated,
                    None,
                    short,
                    symbolic,
                    symbolic_full_name,
                    abbrev_ref,
                )? {
                    lines.push(s);
                }
            }
            return Ok(lines);
        }
    }

    // 2. Non-symmetric range `lhs..rhs`: emit rhs then ^lhs
    if let Some((lhs_str, rhs_str, false)) = split_range_expr(trimmed) {
        if let Some((lhs, rhs)) = spec.range {
            let lhs_name = if lhs_str.is_empty() { "HEAD" } else { lhs_str };
            let rhs_name = if rhs_str.is_empty() { "HEAD" } else { rhs_str };
            if let Some(s) = format_emit_entry(
                repo,
                &rhs,
                negated,
                Some(rhs_name),
                short,
                symbolic,
                symbolic_full_name,
                abbrev_ref,
            )? {
                lines.push(s);
            }
            if let Some(s) = format_emit_entry(
                repo,
                &lhs,
                !negated,
                Some(lhs_name),
                short,
                symbolic,
                symbolic_full_name,
                abbrev_ref,
            )? {
                lines.push(s);
            }
            return Ok(lines);
        }
    }

    // 3. Parent shorthands `<base>^@`, `<base>^!`, `<base>^-`, `<base>^-<n>`
    if !trimmed.starts_with('^') && !trimmed.starts_with(':') && find_top_level_colon(trimmed).is_none()
    {
        if let Some(base) = trimmed.strip_suffix("^@") {
            for (idx, parent_oid) in spec.include.iter().enumerate() {
                let sym = format!("{}^{}", base, idx + 1);
                if let Some(s) = format_emit_entry(
                    repo,
                    parent_oid,
                    negated,
                    Some(&sym),
                    short,
                    symbolic,
                    symbolic_full_name,
                    abbrev_ref,
                )? {
                    lines.push(s);
                }
            }
            return Ok(lines);
        }
        if let Some(base) = trimmed.strip_suffix("^!") {
            if let Some(base_oid) = spec.include.first() {
                if let Some(s) = format_emit_entry(
                    repo,
                    base_oid,
                    negated,
                    Some(base),
                    short,
                    symbolic,
                    symbolic_full_name,
                    abbrev_ref,
                )? {
                    lines.push(s);
                }
            }
            for (idx, parent_oid) in spec.exclude.iter().enumerate() {
                let sym = format!("{}^{}", base, idx + 1);
                if let Some(s) = format_emit_entry(
                    repo,
                    parent_oid,
                    !negated,
                    Some(&sym),
                    short,
                    symbolic,
                    symbolic_full_name,
                    abbrev_ref,
                )? {
                    lines.push(s);
                }
            }
            return Ok(lines);
        }
        if let Some(caret_pos) = find_top_level_trailing_caret_minus(trimmed) {
            let base = &trimmed[..caret_pos];
            let after = &trimmed[caret_pos + 2..];
            let n: usize = if after.is_empty() {
                1
            } else {
                after.parse::<usize>().unwrap_or(1)
            };
            if let Some(base_oid) = spec.include.first() {
                if let Some(s) = format_emit_entry(
                    repo,
                    base_oid,
                    negated,
                    Some(base),
                    short,
                    symbolic,
                    symbolic_full_name,
                    abbrev_ref,
                )? {
                    lines.push(s);
                }
            }
            if let Some(parent_oid) = spec.exclude.first() {
                let sym = format!("{}^{}", base, n);
                if let Some(s) = format_emit_entry(
                    repo,
                    parent_oid,
                    !negated,
                    Some(&sym),
                    short,
                    symbolic,
                    symbolic_full_name,
                    abbrev_ref,
                )? {
                    lines.push(s);
                }
            }
            return Ok(lines);
        }
    }

    // 4. Single-object revision (`arg` or `^arg`)
    if spec.include.len() + spec.exclude.len() == 1 {
        let (raw_name, is_neg) = if let Some(rest) = trimmed.strip_prefix('^') {
            (rest, !negated)
        } else {
            (trimmed, negated)
        };
        let oid = spec
            .include
            .first()
            .or_else(|| spec.exclude.first())
            .expect("single element");
        if let Some(s) = format_emit_entry(
            repo,
            oid,
            is_neg,
            Some(raw_name),
            short,
            symbolic,
            symbolic_full_name,
            abbrev_ref,
        )? {
            lines.push(s);
        }
        return Ok(lines);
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

pub(crate) fn format_git_dir_output(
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

pub(crate) fn resolve_git_dir_arg(cwd: &Path, target: &Path) -> Result<PathBuf, CliError> {
    let full = if target.is_absolute() {
        target.to_path_buf()
    } else {
        cwd.join(target)
    };
    let meta = fs::metadata(&full)
        .map_err(|_| CliError::fatal(format!("not a gitdir '{}'", target.display())))?;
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

// ===========================================================================
// `git rev-parse --parseopt` (Git 2.39.5 parity)
// ===========================================================================

const USAGE_OPTS_WIDTH: usize = 24;
const USAGE_GAP: usize = 2;

#[derive(Clone, Debug)]
struct ParseOptSpec {
    short: Option<char>,
    long: Option<String>,
    has_arg: bool,
    opt_arg: bool,
    hidden: bool,
    negatable: bool,
    arg_hint: Option<String>,
    help: String,
}

#[derive(Clone, Debug)]
enum ParseOptItem {
    Group(String),
    Option(usize),
}

struct ParsedSpecDoc {
    usage_lines: Vec<String>,
    blurb_lines: Vec<String>,
    specs: Vec<ParseOptSpec>,
    items: Vec<ParseOptItem>,
}

fn parse_parseopt_spec(stdin_text: &str) -> Result<ParsedSpecDoc, CliError> {
    let mut usage_lines = Vec::new();
    let mut blurb_lines = Vec::new();
    let mut specs = Vec::new();
    let mut items = Vec::new();

    let mut in_blurb = false;
    let mut in_opts = false;

    for raw_line in stdin_text.lines() {
        if !in_opts {
            if raw_line == "--" {
                in_opts = true;
            } else if !in_blurb {
                if raw_line.is_empty() {
                    in_blurb = true;
                } else {
                    usage_lines.push(raw_line.to_string());
                }
            } else {
                blurb_lines.push(raw_line.to_string());
            }
            continue;
        }

        if raw_line.is_empty() {
            continue;
        }

        let ws_pos = raw_line.find([' ', '\t']);
        match ws_pos {
            None => {
                // Line with no whitespace is an option group header (e.g. `Extras`).
                items.push(ParseOptItem::Group(raw_line.to_string()));
                continue;
            }
            Some(0) => {
                // Line starting with whitespace is an option group header.
                let hdr = raw_line.trim_start_matches([' ', '\t']);
                if !hdr.is_empty() {
                    items.push(ParseOptItem::Group(hdr.to_string()));
                }
                continue;
            }
            Some(pos) => {
                let spec_part = &raw_line[..pos];
                let help_part = raw_line[pos..].trim_start_matches([' ', '\t']);

                let flag_pos = spec_part.find(['=', '?', '*', '!']);
                if flag_pos == Some(0) {
                    return Err(CliError::fatal("missing opt-spec before option flags"));
                }
                let (names_part, flags_and_hint) = match flag_pos {
                    Some(p) => (&spec_part[..p], &spec_part[p..]),
                    None => (spec_part, ""),
                };

                let mut has_arg = false;
                let mut opt_arg = false;
                let mut hidden = false;
                let mut negatable = true;
                let fbytes = flags_and_hint.as_bytes();
                let mut fi = 0usize;
                while fi < fbytes.len() {
                    match fbytes[fi] {
                        b'=' => {
                            has_arg = true;
                            fi += 1;
                        }
                        b'?' => {
                            opt_arg = true;
                            fi += 1;
                        }
                        b'*' => {
                            hidden = true;
                            fi += 1;
                        }
                        b'!' => {
                            negatable = false;
                            fi += 1;
                        }
                        _ => break,
                    }
                }
                let arg_hint = if fi < flags_and_hint.len() {
                    Some(flags_and_hint[fi..].to_string())
                } else {
                    None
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
                if short.is_none() && long.is_none() {
                    return Err(CliError::fatal("missing opt-spec before option flags"));
                }

                let idx = specs.len();
                specs.push(ParseOptSpec {
                    short,
                    long,
                    has_arg,
                    opt_arg,
                    hidden,
                    negatable,
                    arg_hint,
                    help: help_part.to_string(),
                });
                items.push(ParseOptItem::Option(idx));
            }
        }
    }

    Ok(ParsedSpecDoc {
        usage_lines,
        blurb_lines,
        specs,
        items,
    })
}

fn format_parseopt_usage(doc: &ParsedSpecDoc, show_all: bool) -> String {
    let mut msg = String::new();
    for (idx, line) in doc.usage_lines.iter().enumerate() {
        if idx == 0 {
            msg.push_str("usage: ");
        } else {
            msg.push_str("   or: ");
        }
        msg.push_str(line);
        msg.push('\n');
    }

    if !doc.blurb_lines.is_empty() {
        msg.push('\n');
        for line in &doc.blurb_lines {
            if line.is_empty() {
                msg.push('\n');
            } else {
                msg.push_str("    ");
                msg.push_str(line);
                msg.push('\n');
            }
        }
    }

    msg.push('\n');

    let visible: Vec<&ParseOptItem> = doc
        .items
        .iter()
        .filter(|item| match item {
            ParseOptItem::Group(_) => true,
            ParseOptItem::Option(idx) => show_all || !doc.specs[*idx].hidden,
        })
        .collect();

    if !visible.is_empty() {
        for (v_idx, item) in visible.iter().enumerate() {
            match item {
                ParseOptItem::Group(hdr) => {
                    if v_idx > 0 {
                        msg.push('\n');
                    }
                    if !hdr.is_empty() {
                        msg.push_str(hdr);
                        msg.push('\n');
                    }
                }
                ParseOptItem::Option(idx) => {
                    let sp = &doc.specs[*idx];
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
                    if sp.has_arg {
                        if let Some(ref h) = sp.arg_hint {
                            if h.contains(['(', ')', '<', '>', '[', ']', '|']) {
                                left.push(' ');
                                left.push_str(h);
                            } else {
                                left.push_str(" <");
                                left.push_str(h);
                                left.push('>');
                            }
                        } else {
                            left.push_str(" ...");
                        }
                    } else if sp.opt_arg {
                        let eq = if sp.long.is_some() { "=" } else { "" };
                        if let Some(ref h) = sp.arg_hint {
                            if h.contains(['(', ')', '<', '>', '[', ']', '|']) {
                                left.push_str(&format!("[{}{}]", eq, h));
                            } else {
                                left.push_str(&format!("[{}<{}>]", eq, h));
                            }
                        } else {
                            left.push_str(&format!("[{}...]", eq));
                        }
                    }

                    if sp.help.is_empty() {
                        msg.push_str(&left);
                        msg.push('\n');
                    } else if left.len() <= USAGE_OPTS_WIDTH {
                        let pad = (USAGE_OPTS_WIDTH + USAGE_GAP) - left.len();
                        msg.push_str(&left);
                        for _ in 0..pad {
                            msg.push(' ');
                        }
                        msg.push_str(&sp.help);
                        msg.push('\n');
                    } else {
                        msg.push_str(&left);
                        msg.push('\n');
                        for _ in 0..(USAGE_OPTS_WIDTH + USAGE_GAP) {
                            msg.push(' ');
                        }
                        msg.push_str(&sp.help);
                        msg.push('\n');
                    }
                }
            }
        }
        msg.push('\n');
    }

    msg
}

fn emit_parseopt_token(
    sp: &ParseOptSpec,
    is_no: bool,
    val: Option<&str>,
    stuck_long: bool,
    out: &mut Vec<String>,
) {
    if is_no {
        if let Some(ref l) = sp.long {
            out.push(format!("--no-{}", l));
        }
        return;
    }
    if stuck_long {
        if let Some(ref l) = sp.long {
            if let Some(v) = val {
                out.push(format!("--{}={}", l, sq_quote(v)));
            } else {
                out.push(format!("--{}", l));
            }
        } else if let Some(c) = sp.short {
            if let Some(v) = val {
                out.push(format!("-{}{}", c, sq_quote(v)));
            } else {
                out.push(format!("-{}", c));
            }
        }
    } else {
        let flag = if let Some(c) = sp.short {
            format!("-{}", c)
        } else {
            format!("--{}", sp.long.as_deref().unwrap_or(""))
        };
        out.push(flag);
        if let Some(v) = val {
            out.push(sq_quote(v));
        }
    }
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

    let doc = parse_parseopt_spec(&stdin_buf)?;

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
        if a == "-h" {
            let usage = format_parseopt_usage(&doc, false);
            print!("cat <<\\EOF\n{}EOF\n", usage);
            return Ok(129);
        }
        if a == "--help-all" {
            let usage = format_parseopt_usage(&doc, true);
            print!("cat <<\\EOF\n{}EOF\n", usage);
            return Ok(129);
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
            let matched = doc.specs.iter().find(|sp| {
                sp.long.as_deref() == Some(name)
                    || (is_no && sp.negatable && sp.long.as_deref() == Some(lookup_name))
            });
            let Some(sp) = matched else {
                eprint!(
                    "error: unknown option `{}'\n{}",
                    name,
                    format_parseopt_usage(&doc, false)
                );
                return Ok(129);
            };
            let effective_no = is_no && sp.long.as_deref() != Some(name);
            if sp.has_arg && !effective_no {
                let val = if let Some(v) = attached_val {
                    v.to_string()
                } else {
                    i += 1;
                    match user_args.get(i) {
                        Some(v) => v.clone(),
                        None => {
                            eprint!(
                                "error: option `{}' requires a value\n{}",
                                name,
                                format_parseopt_usage(&doc, false)
                            );
                            return Ok(129);
                        }
                    }
                };
                emit_parseopt_token(sp, false, Some(&val), stuck_long, &mut parsed_opts);
            } else if sp.opt_arg && !effective_no {
                emit_parseopt_token(sp, false, attached_val, stuck_long, &mut parsed_opts);
            } else {
                emit_parseopt_token(sp, effective_no, None, stuck_long, &mut parsed_opts);
            }
            i += 1;
            continue;
        }
        if a.starts_with('-') && a.len() > 1 {
            let chars: Vec<char> = a[1..].chars().collect();
            let mut ci = 0usize;
            while ci < chars.len() {
                let ch = chars[ci];
                if ch == 'h' {
                    let usage = format_parseopt_usage(&doc, false);
                    print!("cat <<\\EOF\n{}EOF\n", usage);
                    return Ok(129);
                }
                let Some(sp) = doc.specs.iter().find(|sp| sp.short == Some(ch)) else {
                    eprint!(
                        "error: unknown switch `{}'\n{}",
                        ch,
                        format_parseopt_usage(&doc, false)
                    );
                    return Ok(129);
                };
                if sp.has_arg {
                    let rest: String = chars[ci + 1..].iter().collect();
                    let val = if !rest.is_empty() {
                        rest
                    } else {
                        i += 1;
                        match user_args.get(i) {
                            Some(v) => v.clone(),
                            None => {
                                eprint!(
                                    "error: switch `{}' requires a value\n{}",
                                    ch,
                                    format_parseopt_usage(&doc, false)
                                );
                                return Ok(129);
                            }
                        }
                    };
                    emit_parseopt_token(sp, false, Some(&val), stuck_long, &mut parsed_opts);
                    break;
                } else if sp.opt_arg {
                    let rest: String = chars[ci + 1..].iter().collect();
                    if !rest.is_empty() {
                        emit_parseopt_token(sp, false, Some(&rest), stuck_long, &mut parsed_opts);
                        break;
                    } else {
                        emit_parseopt_token(sp, false, None, stuck_long, &mut parsed_opts);
                    }
                } else {
                    emit_parseopt_token(sp, false, None, stuck_long, &mut parsed_opts);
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
        out.push_str(o);
    }
    out.push_str(" --");
    for p in &parsed_pos {
        out.push(' ');
        out.push_str(&sq_quote(p));
    }
    println!("{}", out);
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{FileMode, Signature, Timestamp, Tree, TreeEntry};
    use rgit_odb_pack::Odb;
    use rgit_refs_config::RefName;
    use std::sync::atomic::{AtomicU64, Ordering};

    static REV_PARSE_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        root: PathBuf,
        repo: Repo,
        c1: ObjectId,
        c2: ObjectId,
        c3: ObjectId,
        side: ObjectId,
        merge: ObjectId,
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn write_commit(odb: &Odb, parents: Vec<ObjectId>, msg: &str, ts: i64) -> ObjectId {
        let mut tree = Tree::new();
        let blob = odb.write(ObjectKind::Blob, msg.as_bytes()).unwrap();
        tree.insert(TreeEntry::new(FileMode::Regular, b"f.txt".to_vec(), blob));
        let tree_oid = odb.write(ObjectKind::Tree, &tree.serialize()).unwrap();
        let sig = Signature::new("Test", "test@example.com", Timestamp::new(ts, 0));
        let commit = Commit::new(tree_oid, parents, sig.clone(), sig, Vec::new(), msg.to_string());
        odb.write(ObjectKind::Commit, &commit.serialize()).unwrap()
    }

    fn make_test_repo(tag: &str) -> TestRepo {
        let n = REV_PARSE_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = env::temp_dir().join(format!(
            "rgit-cli-rev-parse-test-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&root);
        let gd = root.join(".git");
        fs::create_dir_all(gd.join("objects/pack")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::create_dir_all(gd.join("info")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n",
        )
        .unwrap();

        let opts = GlobalOpts {
            git_dir: Some(gd),
            work_tree: Some(root.clone()),
            ..GlobalOpts::default()
        };
        let repo = Repo::open(&opts).unwrap();
        let odb = repo.odb();
        let refs = repo.refs();

        let c1 = write_commit(odb, vec![], "initial commit\n", 1700000100);
        let c2 = write_commit(odb, vec![c1], "!bang message\n", 1700000200);
        let c3 = write_commit(odb, vec![c2], "third commit\n", 1700000300);
        let side = write_commit(odb, vec![c1], "side branch commit\n", 1700000250);
        let merge = write_commit(odb, vec![c3, side], "merge side\n", 1700000400);

        refs.update(&RefName::new("refs/heads/main").unwrap(), &merge, None, None)
            .unwrap();
        refs.update(&RefName::new("refs/heads/side").unwrap(), &side, None, None)
            .unwrap();

        TestRepo {
            root,
            repo,
            c1,
            c2,
            c3,
            side,
            merge,
        }
    }

    #[test]
    fn parseopt_spec_formatting_hidden_and_validation() {
        let bad = "prog\n--\n=,   missing opt-spec\n";
        let err = parse_parseopt_spec(bad).err().expect("leading flag must fail");
        assert!(err.message.contains("missing opt-spec before option flags"));

        let spec = "\
some-command [options] <args>...
some-command --other

Blurb line 1
Blurb line 2
--
h,help-all-test  regular option
s,secret*        hidden option
pair=key=value   key value pair
Extras
l,long-option-name=hint  wraps onto next line
";
        let doc = parse_parseopt_spec(spec).unwrap();
        let brief = format_parseopt_usage(&doc, false);
        assert!(brief.contains("usage: some-command [options] <args>...\n   or: some-command --other\n"));
        assert!(brief.contains("    Blurb line 1\n    Blurb line 2\n"));
        assert!(!brief.contains("--secret"), "hidden option must be omitted on -h");
        assert!(brief.contains("    --pair <key=value>    key value pair\n"));
        assert!(brief.contains("\nExtras\n"));
        assert!(brief.contains("    -l, --long-option-name <hint>\n                          wraps onto next line\n"));

        let full = format_parseopt_usage(&doc, true);
        assert!(full.contains("-s, --secret"), "hidden option must appear on --help-all");

        let mut out = Vec::new();
        emit_parseopt_token(&doc.specs[2], false, Some("a'b"), false, &mut out);
        assert_eq!(out, vec!["--pair", "'a'\\''b'"]);

        let mut stuck = Vec::new();
        emit_parseopt_token(&doc.specs[2], false, Some("a'b"), true, &mut stuck);
        assert_eq!(stuck, vec!["--pair='a'\\''b'"]);
    }

    #[test]
    fn caret_slash_regex_negation_and_invalid_syntax() {
        let tr = make_test_repo("caret_slash");
        assert!(parse_caret_slash_pattern("!").is_err());
        assert!(parse_caret_slash_pattern("!-").is_err());
        assert!(parse_caret_slash_pattern("!Exp").is_err());

        // `^{/.}` matches HEAD (any char)
        assert_eq!(
            resolve_rev_extended(&tr.repo, None, "HEAD^{/.}").unwrap(),
            tr.merge
        );
        // `^{/!-.}` matches no commit (every commit has at least one char)
        assert!(resolve_rev_extended(&tr.repo, None, "HEAD^{/!-.}").is_err());
        // `^{/!!bang}` matches literal `!bang`
        assert_eq!(
            resolve_rev_extended(&tr.repo, None, "HEAD^{/!!bang}").unwrap(),
            tr.c2
        );
        // `^{/!-merge}` skips merge commit and finds c3 (next newest by committer timestamp)
        assert_eq!(
            resolve_rev_extended(&tr.repo, None, "HEAD^{/!-merge}").unwrap(),
            tr.c3
        );
    }

    #[test]
    fn symbolic_parent_shorthands_and_grafts() {
        let tr = make_test_repo("sym_grafts");

        // Symbolic expansion of `^@`, `^!`, `^-`
        let sym_at = emit_rev_parse_arg(
            &tr.repo,
            None,
            "main^@",
            false,
            None,
            true,
            false,
            None,
        )
        .unwrap();
        assert_eq!(sym_at, vec!["main^1", "main^2"]);

        let sym_bang = emit_rev_parse_arg(
            &tr.repo,
            None,
            "main^!",
            false,
            None,
            true,
            false,
            None,
        )
        .unwrap();
        assert_eq!(sym_bang, vec!["main", "^main^1", "^main^2"]);

        let sym_minus = emit_rev_parse_arg(
            &tr.repo,
            None,
            "main^-2",
            false,
            None,
            true,
            false,
            None,
        )
        .unwrap();
        assert_eq!(sym_minus, vec!["main", "^main^2"]);

        // Write `.git/info/grafts` overriding `merge` parents to `[c1]` only.
        fs::write(
            tr.repo.paths().common_dir().join("info/grafts"),
            format!("{} {}\n", tr.merge.to_hex(), tr.c1.to_hex()),
        )
        .unwrap();

        assert_eq!(
            resolve_rev_extended(&tr.repo, None, "main^1").unwrap(),
            tr.c1
        );
        assert_eq!(
            resolve_rev_extended(&tr.repo, None, "main~1").unwrap(),
            tr.c1
        );
        assert!(resolve_rev_extended(&tr.repo, None, "main^2").is_err());

        let spec_at = parse_rev_spec_extended(&tr.repo, None, "main^@").unwrap();
        assert_eq!(spec_at.include, vec![tr.c1]);
        let spec_bang = parse_rev_spec_extended(&tr.repo, None, "main^!").unwrap();
        assert_eq!(spec_bang.include, vec![tr.merge]);
        assert_eq!(spec_bang.exclude, vec![tr.c1]);
        let spec_minus = parse_rev_spec_extended(&tr.repo, None, "main^-").unwrap();
        assert_eq!(spec_minus.include, vec![tr.merge]);
        assert_eq!(spec_minus.exclude, vec![tr.c1]);
    }

    #[test]
    fn upstream_shorthand_errors_and_colon_boundary() {
        let tr = make_test_repo("upstream_errors");
        let cfg_path = tr.repo.paths().common_dir().join("config");
        let mut cfg_txt = fs::read_to_string(&cfg_path).unwrap_or_default();
        cfg_txt.push_str(
            "\n[branch \"main\"]\n\tremote = origin\n\tmerge = refs/heads/side\n\
             [remote \"origin\"]\n\turl = .\n\tfetch = +refs/heads/main:refs/remotes/origin/main\n",
        );
        fs::write(&cfg_path, cfg_txt).unwrap();
        let reopened = Repo::open(&GlobalOpts {
            git_dir: Some(tr.repo.paths().git_dir().to_path_buf()),
            work_tree: tr.repo.paths().work_tree().map(Path::to_path_buf),
            ..GlobalOpts::default()
        })
        .unwrap();

        // `refs/heads/main@{u}` must NOT strip `refs/heads/`.
        let err = try_expand_at_shorthand(&reopened, "refs/heads/main@{u}").unwrap_err();
        assert!(
            err.to_string()
                .contains("no such branch: 'refs/heads/main'"),
            "unexpected err: {}",
            err
        );

        // `HEAD:@{upstream}` must NOT parse `@{upstream}` past top-level `:`.
        assert!(try_expand_at_shorthand(&reopened, "HEAD:@{upstream}")
            .unwrap()
            .is_none());

        // Unfetched upstream branch returns exact Git error wording.
        let err = resolve_upstream_refname(&reopened, "main").unwrap_err();
        assert!(
            err.to_string()
                .contains("upstream branch 'refs/heads/side' not stored as a remote-tracking branch"),
            "unexpected err: {}",
            err
        );
    }

    #[test]
    fn empty_base_reflog_targets_attached_branch_and_oldest_boundary() {
        let tr = make_test_repo("reflog_target");
        let who = rgit_object::Signature::new(
            "Test",
            "t@example.com",
            rgit_object::Timestamp::new(1_700_000_000, 0),
        );
        // Append 1 entry to `refs/heads/main` with non-null old OID (`tr.c1 -> tr.merge`),
        // and 1 distinct entry to `HEAD` (`tr.c2 -> tr.merge`).
        tr.repo
            .refs()
            .append_reflog("refs/heads/main", &tr.c1, &tr.merge, &who, "branch update")
            .unwrap();
        tr.repo
            .refs()
            .append_reflog("HEAD", &tr.c2, &tr.merge, &who, "head update")
            .unwrap();

        // Empty-base `@{1}` on attached branch reads `refs/heads/main` (entries.len()==1 -> old=c1).
        assert_eq!(resolve_rev_extended(&tr.repo, None, "@{1}").unwrap(), tr.c1);
        // Explicit `HEAD@{1}` reads `HEAD` reflog (entries.len()==1 -> old=c2).
        assert_eq!(
            resolve_rev_extended(&tr.repo, None, "HEAD@{1}").unwrap(),
            tr.c2
        );
        // Out-of-bounds `@{2}` fails.
        assert!(resolve_rev_extended(&tr.repo, None, "@{2}").is_err());
    }

    #[test]
    fn describe_name_wildcard_and_bare_dotdot_helpers() {
        assert_eq!(
            parse_describe_name("v1.0.0-0-g000000000"),
            Some("000000000")
        );
        assert_eq!(parse_describe_name("v1-2-12-gabcdef0"), Some("abcdef0"));
        assert_eq!(parse_describe_name("v1.0.0-x-gabcdef0"), None);
        assert_eq!(parse_describe_name("-0-gabcdef0"), None);
        assert_eq!(parse_describe_name("v1-0-gabc"), None);

        assert!(has_unescaped_glob_wildcard("*.c"));
        assert!(has_unescaped_glob_wildcard("foo?bar"));
        assert!(has_unescaped_glob_wildcard("a[0-9]"));
        assert!(!has_unescaped_glob_wildcard(r"foo\bar"));
        assert!(!has_unescaped_glob_wildcard(r"foo\*bar"));
        assert!(has_unescaped_glob_wildcard(r"foo\\*bar"));

        assert_eq!(split_range_expr(".."), None);
        assert_eq!(split_range_expr("HEAD.."), Some(("HEAD", "", false)));
        assert_eq!(split_range_expr("..HEAD"), Some(("", "HEAD", false)));
        assert_eq!(split_range_expr("A...B"), Some(("A", "B", true)));
    }

    #[test]
    fn colon_path_diagnosis_and_relative_outside_repo() {
        let tr = make_test_repo("colon_diag");
        let wt = tr.repo.paths().work_tree().unwrap();
        fs::write(wt.join("disk-only.txt"), "disk\n").unwrap();

        let err = parse_rev_spec_internal(
            &tr.repo,
            None,
            "foobar:a.txt",
            "",
            DisambiguateHint::None,
            false,
            true,
        )
        .unwrap_err()
        .into_cli_error("foobar:a.txt");
        assert!(
            err.to_string().contains("invalid object name 'foobar'"),
            "got: {}",
            err
        );

        let err = parse_rev_spec_internal(
            &tr.repo,
            None,
            "HEAD:disk-only.txt",
            "",
            DisambiguateHint::None,
            false,
            true,
        )
        .unwrap_err()
        .into_cli_error("HEAD:disk-only.txt");
        assert!(
            err.to_string()
                .contains("path 'disk-only.txt' exists on disk, but not in 'HEAD'"),
            "got: {}",
            err
        );

        let err = parse_rev_spec_internal(
            &tr.repo,
            None,
            ":disk-only.txt",
            "",
            DisambiguateHint::None,
            false,
            true,
        )
        .unwrap_err()
        .into_cli_error(":disk-only.txt");
        assert!(
            err.to_string()
                .contains("path 'disk-only.txt' exists on disk, but not in the index"),
            "got: {}",
            err
        );

        let err = parse_rev_spec_internal(
            &tr.repo,
            None,
            ":missing.txt",
            "",
            DisambiguateHint::None,
            false,
            true,
        )
        .unwrap_err()
        .into_cli_error(":missing.txt");
        assert!(
            err.to_string()
                .contains("does not exist (neither on disk nor in the index)"),
            "got: {}",
            err
        );

        // `tr.repo` has cwd outside worktree -> relative path syntax rejected.
        let err = parse_rev_spec_internal(
            &tr.repo,
            None,
            "HEAD:./a.txt",
            "",
            DisambiguateHint::None,
            false,
            true,
        )
        .unwrap_err()
        .into_cli_error("HEAD:./a.txt");
        assert!(
            err.to_string()
                .contains("relative path syntax can't be used outside working tree"),
            "got: {}",
            err
        );

        // Inside worktree -> escaping above repo root reports `outside repository`.
        let inside_repo = Repo::open_at(
            &GlobalOpts {
                git_dir: Some(tr.repo.paths().git_dir().to_path_buf()),
                work_tree: Some(wt.to_path_buf()),
                ..GlobalOpts::default()
            },
            wt,
        )
        .unwrap();
        let err = parse_rev_spec_internal(
            &inside_repo,
            None,
            "HEAD:../escape.txt",
            "",
            DisambiguateHint::None,
            false,
            true,
        )
        .unwrap_err()
        .into_cli_error("HEAD:../escape.txt");
        assert!(err.to_string().contains("outside repository"), "got: {}", err);
    }
}

