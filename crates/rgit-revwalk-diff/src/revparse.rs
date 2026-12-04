//! Revision expression parsing (`rev-parse` semantics, matching `gitrevisions(7)`).
//!
//! Supports:
//! - Peeling (`peel`, `peel_to_non_tag`) across annotated tag chains (with cycle/depth guard)
//!   and commit -> root tree.
//! - Ref DWIM precedence (`HEAD`, `@`, `<ref>`, `refs/<ref>`, `refs/tags/<ref>`,
//!   `refs/heads/<ref>`, `refs/remotes/<ref>`, `refs/remotes/<ref>/HEAD`).
//! - Abbreviated hex OIDs (4..=40 hex chars via `Odb::resolve_prefix`, rejecting ambiguous ones).
//! - Suffix operators: `^`, `^0`, `^<n>`, `~`, `~<n>`, `^@`, `^!`, `^-`, `^-<n>`,
//!   `@{<n>}`, `@{-<n>}`, `@{upstream}`/`@{u}`, `^{}`, `^{commit}`, `^{tree}`, `^{blob}`,
//!   `^{tag}`, `^{object}`, `^{/<text>}`, `:/<text>`.
//! - Ranges & exclusions: `^A`, `A..B`, `A...B`, plus batch `--not` / `--stdin` helpers.
//! - Tree & index path selectors: `<rev>:<path>`, `:<path>`, `:<stage>:<path>` via `IndexView`.

use crate::error::{Error, Result};
use crate::indexview::IndexView;
use crate::walk::{Order, RevWalk};
use rgit_object::{Commit, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, RefStore};
use std::collections::HashSet;

/// Maximum depth when peeling chained annotated tags.
const MAX_TAG_PEEL_DEPTH: usize = 64;

/// Minimum length of an abbreviated hex object id (matches Git's `MINIMUM_ABBREV = 4`).
const MIN_ABBREV_LEN: usize = 4;

/// A parsed revision expression.
///
/// Supports ref names, abbreviated ids, `^`, `~n`, `^@`, `^!`, `@{n}` reflog selectors,
/// `ref^{}`, `ref^{commit}`, `ref^{tree}`, `ref^{blob}`, `ref^{tag}`, `A..B`, `A...B`,
/// `:path`, `:n:path` index selectors and `--not`/`^` exclusions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RevSpec {
    /// Positive tips, in the order given.
    pub include: Vec<ObjectId>,
    /// Excluded tips (`^A`, `--not A`, left side of `A..B`).
    pub exclude: Vec<ObjectId>,
    /// When the expression was a range, the two endpoints for diagnostics.
    pub range: Option<(ObjectId, ObjectId)>,
    /// True when the expression used the symmetric `A...B` form.
    pub symmetric: bool,
    /// True when the expression came from stdin (`rev-list --stdin`).
    pub from_stdin: bool,
}

impl RevSpec {
    /// An empty specification.
    pub fn new() -> Self {
        RevSpec::default()
    }

    /// True when nothing was requested.
    pub fn is_empty(&self) -> bool {
        self.include.is_empty() && self.exclude.is_empty()
    }
}

/// Peels an object to the requested kind (`^{commit}`, `^{tree}`, `^{blob}`, `^{tag}`).
///
/// - Follows annotated tag chains with a cycle and depth guard.
/// - Peels `Commit` -> root `Tree` when `ObjectKind::Tree` is requested.
/// - Returns `Ok(None)` if the object exists (or resolves through tags) to an incompatible kind
///   (e.g. peeling a blob to a commit).
/// - Returns `Err(Error::BadRevision(...))` if an object in the chain is missing or a tag cycle
///   is encountered.
pub fn peel(odb: &Odb, id: &ObjectId, kind: ObjectKind) -> Result<Option<ObjectId>> {
    let mut cur = *id;
    let mut seen: HashSet<ObjectId> = HashSet::new();

    for _ in 0..=MAX_TAG_PEEL_DEPTH {
        if !seen.insert(cur) {
            return Err(Error::BadRevision(format!("tag cycle at {}", cur)));
        }

        let obj = odb
            .read(&cur)?
            .ok_or_else(|| Error::BadRevision(format!("object {} not found", cur)))?;

        if obj.kind() == kind {
            return Ok(Some(cur));
        }

        match obj.kind() {
            ObjectKind::Tag => {
                let tag = Tag::parse(obj.data())?;
                cur = *tag.object();
            }
            ObjectKind::Commit if kind == ObjectKind::Tree => {
                let commit = Commit::parse(obj.data())?;
                return Ok(Some(*commit.tree()));
            }
            _ => return Ok(None),
        }
    }

    Err(Error::BadRevision(format!(
        "tag peel depth exceeded at {}",
        id
    )))
}

/// Recursively peels annotated tags until a non-tag object is reached (`^{}` semantics).
pub fn peel_to_non_tag(odb: &Odb, id: &ObjectId) -> Result<ObjectId> {
    let mut cur = *id;
    let mut seen: HashSet<ObjectId> = HashSet::new();

    for _ in 0..=MAX_TAG_PEEL_DEPTH {
        if !seen.insert(cur) {
            return Err(Error::BadRevision(format!("tag cycle at {}", cur)));
        }

        let obj = odb
            .read(&cur)?
            .ok_or_else(|| Error::BadRevision(format!("object {} not found", cur)))?;

        if obj.kind() != ObjectKind::Tag {
            return Ok(cur);
        }

        let tag = Tag::parse(obj.data())?;
        cur = *tag.object();
    }

    Err(Error::BadRevision(format!(
        "tag peel depth exceeded at {}",
        id
    )))
}

/// Resolves one revision expression against refs and the object database.
///
/// `head_name` is the symbolic `HEAD` target used for `@`; pass `None` to treat `@` as an error.
pub fn parse_revision(
    odb: &Odb,
    refs: &RefStore,
    expr: &str,
    head_name: Option<&str>,
) -> Result<RevSpec> {
    parse_revision_with_index(odb, refs, None, expr, head_name)
}

/// Resolves one revision expression with optional read-only index access (required for
/// `:<path>` and `:<stage>:<path>` selectors).
pub fn parse_revision_with_index(
    odb: &Odb,
    refs: &RefStore,
    index: Option<&dyn IndexView>,
    expr: &str,
    head_name: Option<&str>,
) -> Result<RevSpec> {
    let expr = expr.trim();
    if expr.is_empty() {
        return Err(Error::BadRevision("empty revision expression".into()));
    }

    // 1. Leading exclusion `^<rev>` (note: must not be confused with `^` inside a range).
    if let Some(rest) = expr.strip_prefix('^') {
        if rest.is_empty() {
            return Err(Error::BadRevision(expr.to_string()));
        }
        let id = resolve_single_object(odb, refs, index, rest, head_name)?;
        return Ok(RevSpec {
            include: Vec::new(),
            exclude: vec![id],
            range: None,
            symmetric: false,
            from_stdin: false,
        });
    }

    // 2. Check for top-level range operators `...` or `..` (outside `@{...}`, `^{...}`, and
    //    `:<path>` / `:/<text>`).
    if let Some((lhs_str, rhs_str, symmetric)) = split_top_level_range(expr) {
        let lhs_expr = if lhs_str.is_empty() { "HEAD" } else { lhs_str };
        let rhs_expr = if rhs_str.is_empty() { "HEAD" } else { rhs_str };
        let lhs_id = resolve_single_object(odb, refs, index, lhs_expr, head_name)?;
        let rhs_id = resolve_single_object(odb, refs, index, rhs_expr, head_name)?;
        if symmetric {
            return Ok(RevSpec {
                include: vec![lhs_id, rhs_id],
                exclude: Vec::new(),
                range: Some((lhs_id, rhs_id)),
                symmetric: true,
                from_stdin: false,
            });
        } else {
            return Ok(RevSpec {
                include: vec![rhs_id],
                exclude: vec![lhs_id],
                range: Some((lhs_id, rhs_id)),
                symmetric: false,
                from_stdin: false,
            });
        }
    }

    // 3. Multi-commit shorthand suffixes (`<rev>^@`, `<rev>^!`, `<rev>^-`, `<rev>^-<n>`),
    //    checked only if not a path selector (`<rev>:<path>` or `:<path>`).
    if !expr.starts_with(':') {
        if let Some(spec) = try_parse_parent_shorthand(odb, refs, index, expr, head_name)? {
            return Ok(spec);
        }
    }

    // 4. Single object expression.
    let id = resolve_single_object(odb, refs, index, expr, head_name)?;
    Ok(RevSpec {
        include: vec![id],
        exclude: Vec::new(),
        range: None,
        symmetric: false,
        from_stdin: false,
    })
}

/// Parses a sequence of revision arguments (as passed to `rev-list` / `log`), supporting
/// `--not` polarity toggles as well as `^A`, `A..B`, `A...B`, `^@`, `^!`, `^-`.
pub fn parse_revisions_batch(
    odb: &Odb,
    refs: &RefStore,
    index: Option<&dyn IndexView>,
    args: &[&str],
    head_name: Option<&str>,
) -> Result<RevSpec> {
    let mut combined = RevSpec::new();
    let mut negated = false;

    for &arg in args {
        if arg == "--not" {
            negated = !negated;
            continue;
        }
        let spec = parse_revision_with_index(odb, refs, index, arg, head_name)?;
        if negated {
            combined.exclude.extend(spec.include);
            combined.include.extend(spec.exclude);
        } else {
            combined.include.extend(spec.include);
            combined.exclude.extend(spec.exclude);
        }
        if spec.symmetric {
            combined.symmetric = true;
        }
        if spec.range.is_some() {
            combined.range = spec.range;
        }
    }

    Ok(combined)
}

/// Parses newline-delimited revision specifications as supplied to `rev-list --stdin`,
/// supporting `--not` lines and marking `RevSpec::from_stdin = true`.
pub fn parse_revisions_stdin(
    odb: &Odb,
    refs: &RefStore,
    index: Option<&dyn IndexView>,
    stdin_text: &str,
    head_name: Option<&str>,
) -> Result<RevSpec> {
    let tokens: Vec<&str> = stdin_text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let mut spec = parse_revisions_batch(odb, refs, index, &tokens, head_name)?;
    spec.from_stdin = true;
    Ok(spec)
}

/// Resolves a single revision expression to one `ObjectId`.
pub fn resolve_single_object(
    odb: &Odb,
    refs: &RefStore,
    index: Option<&dyn IndexView>,
    expr: &str,
    head_name: Option<&str>,
) -> Result<ObjectId> {
    if expr.is_empty() {
        return Err(Error::BadRevision("empty revision".into()));
    }

    // 1. Leading `:` forms: `:/<text>`, `:<stage>:<path>`, `:<path>`.
    if let Some(after_colon) = expr.strip_prefix(':') {
        if let Some(needle) = after_colon.strip_prefix('/') {
            return search_all_refs_for_message(odb, refs, needle);
        }
        return resolve_index_selector(index, after_colon, expr);
    }

    // 2. Check for `<rev>:<path>` (a `:` that is NOT inside `@{...}` or `^{...}`).
    if let Some(colon_pos) = find_top_level_colon(expr) {
        let rev_part = &expr[..colon_pos];
        let path_part = &expr[colon_pos + 1..];
        let base_id = resolve_rev_chain(odb, refs, rev_part, head_name)?;
        return resolve_tree_path(odb, &base_id, path_part, expr);
    }

    // 3. Normal `<base><suffixes>` revision chain.
    resolve_rev_chain(odb, refs, expr, head_name)
}

/// Handles `<rev>^@`, `<rev>^!`, `<rev>^-`, and `<rev>^-<n>`.
fn try_parse_parent_shorthand(
    odb: &Odb,
    refs: &RefStore,
    index: Option<&dyn IndexView>,
    expr: &str,
    head_name: Option<&str>,
) -> Result<Option<RevSpec>> {
    // Only consider top-level trailing `^@`, `^!`, `^-`, `^-<digits>` when there is no `:`
    // path selector before it.
    if find_top_level_colon(expr).is_some() {
        return Ok(None);
    }

    if let Some(prefix) = expr.strip_suffix("^@") {
        if prefix.is_empty() {
            return Err(Error::BadRevision(expr.to_string()));
        }
        let id = resolve_single_object(odb, refs, index, prefix, head_name)?;
        let commit = read_peeled_commit(odb, &id, expr)?;
        return Ok(Some(RevSpec {
            include: commit.parents().to_vec(),
            exclude: Vec::new(),
            range: None,
            symmetric: false,
            from_stdin: false,
        }));
    }

    if let Some(prefix) = expr.strip_suffix("^!") {
        if prefix.is_empty() {
            return Err(Error::BadRevision(expr.to_string()));
        }
        let id = resolve_single_object(odb, refs, index, prefix, head_name)?;
        let commit_id = peel(odb, &id, ObjectKind::Commit)?
            .ok_or_else(|| Error::BadRevision(format!("{} is not a commit", expr)))?;
        let commit = read_peeled_commit(odb, &commit_id, expr)?;
        return Ok(Some(RevSpec {
            include: vec![id],
            exclude: commit.parents().to_vec(),
            range: None,
            symmetric: false,
            from_stdin: false,
        }));
    }

    // Check `<rev>^-` or `<rev>^-<n>` (excluding the nth parent, default n=1), ensuring the
    // `^-` is at top-level (not inside `{...}` like `main^{/foo^-bar}`).
    if let Some(caret_pos) = find_top_level_trailing_caret_minus(expr) {
        let after = &expr[caret_pos + 2..];
        let n: usize = if after.is_empty() {
            1
        } else {
            after
                .parse::<usize>()
                .map_err(|_| Error::BadRevision(expr.to_string()))?
        };
        if n == 0 {
            return Err(Error::BadRevision(expr.to_string()));
        }
        let prefix = &expr[..caret_pos];
        if prefix.is_empty() {
            return Err(Error::BadRevision(expr.to_string()));
        }
        let id = resolve_single_object(odb, refs, index, prefix, head_name)?;
        let commit_id = peel(odb, &id, ObjectKind::Commit)?
            .ok_or_else(|| Error::BadRevision(format!("{} is not a commit", expr)))?;
        let commit = read_peeled_commit(odb, &commit_id, expr)?;
        let parent = *commit
            .parents()
            .get(n - 1)
            .ok_or_else(|| Error::BadRevision(format!("{} has no parent #{}", prefix, n)))?;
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

/// Finds a trailing top-level `^-` or `^-<digits>` suffix outside `{...}`.
fn find_top_level_trailing_caret_minus(expr: &str) -> Option<usize> {
    let bytes = expr.as_bytes();
    let mut brace_depth = 0usize;
    let mut last_top_caret_minus = None;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => brace_depth += 1,
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            b'^' if brace_depth == 0 && bytes.get(i + 1) == Some(&b'-') => {
                last_top_caret_minus = Some(i);
            }
            _ => {}
        }
        i += 1;
    }
    let pos = last_top_caret_minus?;
    let after = &expr[pos + 2..];
    if after.is_empty() || after.bytes().all(|b| b.is_ascii_digit()) {
        Some(pos)
    } else {
        None
    }
}

/// Splits a top-level `A...B` or `A..B` range, ignoring dots inside `{...}` or after `:`.
fn split_top_level_range(expr: &str) -> Option<(&str, &str, bool)> {
    let bytes = expr.as_bytes();
    let mut brace_depth = 0usize;
    let mut i = 0;

    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                brace_depth += 1;
                i += 1;
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                i += 1;
            }
            b':' if brace_depth == 0 => {
                // Once a top-level `:` begins a path or `:/msg`, `..` is part of the path/msg.
                return None;
            }
            b'.' if brace_depth == 0 && i + 1 < bytes.len() && bytes[i + 1] == b'.' => {
                if i + 2 < bytes.len() && bytes[i + 2] == b'.' {
                    return Some((&expr[..i], &expr[i + 3..], true));
                } else {
                    return Some((&expr[..i], &expr[i + 2..], false));
                }
            }
            _ => i += 1,
        }
    }
    None
}

/// Finds the first top-level `:` outside `{...}`.
fn find_top_level_colon(expr: &str) -> Option<usize> {
    let bytes = expr.as_bytes();
    let mut brace_depth = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'{' => brace_depth += 1,
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            b':' if brace_depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

/// Resolves `:<path>` or `:<stage>:<path>` through `IndexView`.
fn resolve_index_selector(
    index: Option<&dyn IndexView>,
    after_colon: &str,
    full_expr: &str,
) -> Result<ObjectId> {
    let idx = index.ok_or_else(|| {
        Error::BadRevision(format!(
            "cannot resolve index selector '{}' without an index",
            full_expr
        ))
    })?;

    let (stage, raw_path) = if let Some(b0) = after_colon.as_bytes().first().copied() {
        if (b'0'..=b'3').contains(&b0) && after_colon.as_bytes().get(1) == Some(&b':') {
            (b0 - b'0', &after_colon[2..])
        } else {
            (0u8, after_colon)
        }
    } else {
        return Err(Error::BadRevision(full_expr.to_string()));
    };

    let clean_path = raw_path.strip_prefix("./").unwrap_or(raw_path);
    if let Some(entry) = idx.find(clean_path.as_bytes(), stage) {
        return Ok(*entry.id);
    }

    Err(Error::BadRevision(format!(
        "path '{}' not in index at stage {}",
        clean_path, stage
    )))
}

/// Resolves `<rev>:<path>` by peeling `<rev>` to a tree and walking path components.
fn resolve_tree_path(
    odb: &Odb,
    base_id: &ObjectId,
    path_str: &str,
    full_expr: &str,
) -> Result<ObjectId> {
    let tree_id = peel(odb, base_id, ObjectKind::Tree)?
        .ok_or_else(|| Error::BadRevision(format!("{} does not point to a tree", full_expr)))?;

    let clean = path_str.strip_prefix("./").unwrap_or(path_str);
    if clean.is_empty() || clean == "." {
        return Ok(tree_id);
    }

    // Reject path traversal (`..`) or absolute leading `/` as invalid tree paths.
    if clean.starts_with('/') {
        return Err(Error::BadRevision(format!(
            "invalid leading '/' in path '{}' of {}",
            path_str, full_expr
        )));
    }

    let mut cur_id = tree_id;
    let components: Vec<&str> = clean.split('/').filter(|c| !c.is_empty()).collect();

    for (idx, comp) in components.iter().enumerate() {
        if *comp == "." {
            continue;
        }
        if *comp == ".." {
            return Err(Error::BadRevision(format!(
                "invalid '..' in path '{}' of {}",
                path_str, full_expr
            )));
        }
        let obj = odb
            .read(&cur_id)?
            .ok_or_else(|| Error::BadRevision(format!("missing object {}", cur_id)))?;
        if obj.kind() != ObjectKind::Tree {
            return Err(Error::BadRevision(format!(
                "path '{}' not found in {}",
                path_str, full_expr
            )));
        }
        let tree = Tree::parse(obj.data())?;
        let entry = tree.get(comp.as_bytes()).ok_or_else(|| {
            Error::BadRevision(format!("path '{}' not found in {}", path_str, full_expr))
        })?;
        cur_id = *entry.id();

        let is_last = idx + 1 == components.len();
        if !is_last && !entry.mode().is_tree() {
            return Err(Error::BadRevision(format!(
                "'{}' is not a tree in {}",
                comp, full_expr
            )));
        }
    }

    Ok(cur_id)
}

/// Resolves a base revision + left-to-right suffix operator chain (`^`, `~`, `@{...}`, `^{...}`).
fn resolve_rev_chain(
    odb: &Odb,
    refs: &RefStore,
    expr: &str,
    head_name: Option<&str>,
) -> Result<ObjectId> {
    // Handle standalone `@{-<n>}` or `@{<spec>}` (empty base implies HEAD).
    let (base_str, rest_start) = split_base_and_suffixes(expr);

    // Special case: `<base>@{<n>}` / `@{<n>}` / `@{-<n>}` / `<base>@{upstream}` MUST be handled
    // with the ref name intact before resolving `<base>` to an OID!
    let mut cursor = rest_start;
    let mut current_id: ObjectId;

    if cursor < expr.len() && expr[cursor..].starts_with("@{") {
        let close = find_matching_brace(expr, cursor + 1)
            .ok_or_else(|| Error::BadRevision(expr.to_string()))?;
        let inner = &expr[cursor + 2..close];
        current_id = resolve_at_brace(odb, refs, base_str, inner, head_name, expr)?;
        cursor = close + 1;
    } else {
        if base_str.is_empty() {
            return Err(Error::BadRevision(expr.to_string()));
        }
        current_id = resolve_base(odb, refs, base_str, head_name)?;
    }

    // Parse remaining suffixes left-to-right.
    let bytes = expr.as_bytes();
    while cursor < bytes.len() {
        match bytes[cursor] {
            b'^' => {
                cursor += 1;
                if cursor < bytes.len() && bytes[cursor] == b'{' {
                    let close = find_matching_brace(expr, cursor)
                        .ok_or_else(|| Error::BadRevision(expr.to_string()))?;
                    let spec = &expr[cursor + 1..close];
                    current_id = apply_peel_brace(odb, &current_id, spec, expr)?;
                    cursor = close + 1;
                } else {
                    // Optional decimal parent index (defaults to 1). `^0` peels to commit.
                    let num_start = cursor;
                    while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                        cursor += 1;
                    }
                    let n: usize = if cursor == num_start {
                        1
                    } else {
                        expr[num_start..cursor]
                            .parse::<usize>()
                            .map_err(|_| Error::BadRevision(expr.to_string()))?
                    };
                    current_id = apply_caret(odb, &current_id, n, expr)?;
                }
            }
            b'~' => {
                cursor += 1;
                let num_start = cursor;
                while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                    cursor += 1;
                }
                let n: usize = if cursor == num_start {
                    1
                } else {
                    expr[num_start..cursor]
                        .parse::<usize>()
                        .map_err(|_| Error::BadRevision(expr.to_string()))?
                };
                current_id = apply_tilde(odb, &current_id, n, expr)?;
            }
            b'@' if expr[cursor..].starts_with("@{") => {
                // Chained `@{...}` after an already-resolved OID is not valid in Git.
                return Err(Error::BadRevision(expr.to_string()));
            }
            _ => {
                return Err(Error::BadRevision(expr.to_string()));
            }
        }
    }

    Ok(current_id)
}

/// Splits `expr` into `(base, suffix_start_byte)`.
///
/// Care is taken so that `@` alone is base `"@"`, while `@{0}` has base `""` and suffix `@{0}`,
/// and `main@{1}~2` has base `"main"` and suffix `@{1}~2`.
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

/// Finds the matching `}` for a `{` at `open_pos`.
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

/// Resolves `<base>@{<inner>}`:
/// - `@{-<n>}`: Nth prior branch checked out from HEAD's reflog (`checkout: moving from X to Y`).
/// - `<base>@{<n>}`: Nth prior value of `<base>` (default `HEAD`) in its reflog.
/// - `<base>@{upstream}` / `<base>@{u}`: configured upstream tracking branch.
fn resolve_at_brace(
    odb: &Odb,
    refs: &RefStore,
    base: &str,
    inner: &str,
    head_name: Option<&str>,
    full_expr: &str,
) -> Result<ObjectId> {
    // 1. `@{-<n>}` (previous branch checkout) — only valid when `base` is empty.
    if base.is_empty() {
        if let Some(neg) = inner.strip_prefix('-') {
            if !neg.is_empty() && neg.bytes().all(|b| b.is_ascii_digit()) {
                let n: usize = neg
                    .parse::<usize>()
                    .map_err(|_| Error::BadRevision(full_expr.to_string()))?;
                if n == 0 {
                    return Err(Error::BadRevision(full_expr.to_string()));
                }
                return resolve_nth_prior_branch(odb, refs, n, full_expr);
            }
        }
    }

    // 2. `<base>@{upstream}` / `<base>@{u}`.
    if inner == "upstream" || inner == "u" {
        return resolve_upstream(refs, base, head_name, full_expr);
    }

    // 3. `<base>@{<n>}` numeric reflog index.
    if !inner.is_empty() && inner.bytes().all(|b| b.is_ascii_digit()) {
        let n: usize = inner
            .parse::<usize>()
            .map_err(|_| Error::BadRevision(full_expr.to_string()))?;

        let target_ref = if base.is_empty() || base == "@" || base == "HEAD" {
            if base == "@" && head_name.is_none() {
                return Err(Error::BadRevision("detached or missing HEAD for '@'".into()));
            }
            "HEAD".to_string()
        } else {
            resolve_ref_name_dwim(refs, base)?
                .ok_or_else(|| Error::BadRevision(full_expr.to_string()))?
        };

        let entries = refs.reflog(&target_ref)?;
        if entries.is_empty() {
            // If `@{0}` is requested and no reflog exists yet, Git falls back to the current
            // ref value itself.
            if n == 0 {
                if let Some(id) = refs.resolve(&target_ref)? {
                    return Ok(id);
                }
            }
            return Err(Error::BadRevision(format!(
                "log for '{}' has only 0 entries",
                target_ref
            )));
        }

        // Reflog file is oldest-first; `@{0}` is the newest entry (`entries.last()`),
        // `@{n}` is `entries[len - 1 - n]`.
        if n >= entries.len() {
            return Err(Error::BadRevision(format!(
                "log for '{}' only has {} entries",
                target_ref,
                entries.len()
            )));
        }
        return Ok(*entries[entries.len() - 1 - n].new_id());
    }

    Err(Error::BadRevision(full_expr.to_string()))
}

/// Resolves `@{-<n>}` by scanning `HEAD`'s reflog newest-to-oldest for
/// `"checkout: moving from <from> to <to>"` messages.
fn resolve_nth_prior_branch(
    odb: &Odb,
    refs: &RefStore,
    n: usize,
    full_expr: &str,
) -> Result<ObjectId> {
    let entries = refs.reflog("HEAD")?;
    let mut found = 0usize;
    for entry in entries.iter().rev() {
        if let Some(rest) = entry.message().strip_prefix("checkout: moving from ") {
            if let Some(to_pos) = rest.rfind(" to ") {
                let from_target = &rest[..to_pos];
                found += 1;
                if found == n {
                    // `from_target` may be a branch name or a detached commit OID.
                    if let Some(id) = refs.resolve(&format!("refs/heads/{}", from_target))? {
                        return Ok(id);
                    }
                    if let Ok(id) = ObjectId::from_hex(from_target) {
                        if odb.exists(&id)? {
                            return Ok(id);
                        }
                    }
                    if !entry.old().is_null() {
                        return Ok(*entry.old());
                    }
                }
            }
        }
    }
    Err(Error::BadRevision(format!(
        "cannot resolve '{}' from HEAD reflog",
        full_expr
    )))
}

/// Resolves `<base>@{upstream}` / `<base>@{u}` via `branch.<name>.remote` and `branch.<name>.merge`.
fn resolve_upstream(
    refs: &RefStore,
    base: &str,
    head_name: Option<&str>,
    full_expr: &str,
) -> Result<ObjectId> {
    let branch_short = if base.is_empty() || base == "@" || base == "HEAD" {
        if base == "@" && head_name.is_none() {
            return Err(Error::BadRevision("detached or missing HEAD for '@'".into()));
        }
        let head_ref = if let Some(h) = head_name {
            Some(h.to_string())
        } else {
            refs.resolve_symbolic("HEAD")?
                .map(|r| r.as_str().to_string())
        };
        let Some(href) = head_ref else {
            return Err(Error::BadRevision(format!(
                "HEAD does not point to a branch for '{}'",
                full_expr
            )));
        };
        href.strip_prefix("refs/heads/")
            .ok_or_else(|| Error::BadRevision(format!("no upstream for '{}'", full_expr)))?
            .to_string()
    } else if let Some(short) = base.strip_prefix("refs/heads/") {
        short.to_string()
    } else {
        base.to_string()
    };

    let cfg = Config::load(refs.git_dir())?;
    let remote = cfg
        .get(&format!("branch.{}.remote", branch_short))
        .ok_or_else(|| {
            Error::BadRevision(format!("no upstream configured for branch '{}'", branch_short))
        })?;
    let merge = cfg
        .get(&format!("branch.{}.merge", branch_short))
        .ok_or_else(|| {
            Error::BadRevision(format!("no upstream configured for branch '{}'", branch_short))
        })?;

    let upstream_ref = if remote == "." {
        merge.to_string()
    } else if let Some(short_merge) = merge.strip_prefix("refs/heads/") {
        format!("refs/remotes/{}/{}", remote, short_merge)
    } else {
        format!("refs/remotes/{}/{}", remote, merge)
    };

    refs.resolve(&upstream_ref)?.ok_or_else(|| {
        Error::BadRevision(format!(
            "upstream ref '{}' does not exist for '{}'",
            upstream_ref, full_expr
        ))
    })
}

/// Resolves a bare base token (no suffix operators) according to `gitrevisions(7)` DWIM order:
/// 1. `@` -> resolve `head_name` (error if `None`, or resolve `HEAD` if `head_name` is `Some`).
/// 2. Ref DWIM lookup: `<r>`, `refs/<r>`, `refs/tags/<r>`, `refs/heads/<r>`,
///    `refs/remotes/<r>`, `refs/remotes/<r>/HEAD`.
/// 3. Hex OID (4..=40 hex chars) via `odb.resolve_prefix`, rejecting ambiguous prefixes.
fn resolve_base(
    odb: &Odb,
    refs: &RefStore,
    base: &str,
    head_name: Option<&str>,
) -> Result<ObjectId> {
    if base == "@" {
        let Some(hname) = head_name else {
            return Err(Error::BadRevision("'@' requires a HEAD reference".into()));
        };
        // Try resolving the supplied head_name directly first, falling back to `HEAD`.
        if let Some(id) = refs.resolve(hname)? {
            return Ok(id);
        }
        if let Some(id) = refs.resolve("HEAD")? {
            return Ok(id);
        }
        return Err(Error::BadRevision(format!(
            "HEAD '{}' could not be resolved",
            hname
        )));
    }

    // Full 40-char hex OID fast path: in Git, if a 40-char hex object exists in ODB AND no
    // ref matches, it resolves directly. Actually in Git (`get_oid_basic`), a 40-char hex
    // string is tried as an OID first (with ref check if not found, or ref DWIM first).
    // Note: in `gitrevisions(7)`, ref DWIM is checked, and if a 40-char hex string is a valid
    // object id it resolves even without a ref. Checking ref DWIM first handles branches named
    // with hex prefixes (e.g. `deadbeef`), while full 40-char hex matches ODB if no ref exists.
    if let Some(id) = resolve_ref_dwim(refs, base)? {
        return Ok(id);
    }

    // Try hex object id / prefix (4..=40 hex chars).
    if base.len() >= MIN_ABBREV_LEN
        && base.len() <= 40
        && base.bytes().all(|b| b.is_ascii_hexdigit())
    {
        let matches = odb.resolve_prefix(base)?;
        match matches.len() {
            1 => return Ok(matches[0]),
            0 => {}
            n => {
                return Err(Error::BadRevision(format!(
                    "short object ID '{}' is ambiguous ({} matches)",
                    base, n
                )));
            }
        }
    }

    Err(Error::BadRevision(base.to_string()))
}

/// Ref DWIM lookup order matching `gitrevisions(7)`:
/// 1. `<ref>` (e.g. `HEAD`, `FETCH_HEAD`, `refs/heads/main`)
/// 2. `refs/<ref>`
/// 3. `refs/tags/<ref>`
/// 4. `refs/heads/<ref>`
/// 5. `refs/remotes/<ref>`
/// 6. `refs/remotes/<ref>/HEAD`
fn resolve_ref_dwim(refs: &RefStore, name: &str) -> Result<Option<ObjectId>> {
    let candidates = [
        name.to_string(),
        format!("refs/{}", name),
        format!("refs/tags/{}", name),
        format!("refs/heads/{}", name),
        format!("refs/remotes/{}", name),
        format!("refs/remotes/{}/HEAD", name),
    ];
    for cand in &candidates {
        if let Some(id) = refs.resolve(cand)? {
            return Ok(Some(id));
        }
    }
    Ok(None)
}

/// Returns the full ref name matched by DWIM (needed for reflog lookups like `main@{1}`).
fn resolve_ref_name_dwim(refs: &RefStore, name: &str) -> Result<Option<String>> {
    let candidates = [
        name.to_string(),
        format!("refs/{}", name),
        format!("refs/tags/{}", name),
        format!("refs/heads/{}", name),
        format!("refs/remotes/{}", name),
        format!("refs/remotes/{}/HEAD", name),
    ];
    for cand in &candidates {
        if refs.read(cand)?.is_some() {
            return Ok(Some(cand.clone()));
        }
    }
    Ok(None)
}

/// Applies `^n` (`^0` peels to commit; `^1`..`^k` selects the k-th parent of the peeled commit).
fn apply_caret(odb: &Odb, id: &ObjectId, n: usize, full_expr: &str) -> Result<ObjectId> {
    let commit_id = peel(odb, id, ObjectKind::Commit)?
        .ok_or_else(|| Error::BadRevision(format!("{} is not a commit", full_expr)))?;
    if n == 0 {
        return Ok(commit_id);
    }
    let commit = read_peeled_commit(odb, &commit_id, full_expr)?;
    commit
        .parents()
        .get(n - 1)
        .copied()
        .ok_or_else(|| Error::BadRevision(format!("{} has no parent #{}", full_expr, n)))
}

/// Applies `~n` (walks first-parent chain `n` steps from the peeled commit; `~0` peels to commit).
fn apply_tilde(odb: &Odb, id: &ObjectId, n: usize, full_expr: &str) -> Result<ObjectId> {
    let mut cur = peel(odb, id, ObjectKind::Commit)?
        .ok_or_else(|| Error::BadRevision(format!("{} is not a commit", full_expr)))?;
    for _ in 0..n {
        let commit = read_peeled_commit(odb, &cur, full_expr)?;
        cur = *commit.parents().first().ok_or_else(|| {
            Error::BadRevision(format!("{} does not have {} ancestors", full_expr, n))
        })?;
    }
    Ok(cur)
}

/// Applies `^{...}`:
/// - `^{}` -> peel tags to first non-tag object.
/// - `^{commit}`, `^{tree}`, `^{blob}`, `^{tag}` -> peel to specific kind (error on mismatch).
/// - `^{object}` -> verify object exists in ODB, return id unchanged.
/// - `^{/<text>}` -> search commit history reachable from `id` for commit message matching `<text>`.
fn apply_peel_brace(odb: &Odb, id: &ObjectId, spec: &str, full_expr: &str) -> Result<ObjectId> {
    match spec {
        "" => peel_to_non_tag(odb, id),
        "object" => {
            if odb.exists(id)? {
                Ok(*id)
            } else {
                Err(Error::BadRevision(format!("object {} not found", id)))
            }
        }
        "commit" => peel(odb, id, ObjectKind::Commit)?
            .ok_or_else(|| Error::BadRevision(format!("{} cannot be peeled to commit", full_expr))),
        "tree" => peel(odb, id, ObjectKind::Tree)?
            .ok_or_else(|| Error::BadRevision(format!("{} cannot be peeled to tree", full_expr))),
        "blob" => peel(odb, id, ObjectKind::Blob)?
            .ok_or_else(|| Error::BadRevision(format!("{} cannot be peeled to blob", full_expr))),
        "tag" => peel(odb, id, ObjectKind::Tag)?
            .ok_or_else(|| Error::BadRevision(format!("{} cannot be peeled to tag", full_expr))),
        _ if spec.starts_with('/') => {
            let needle = &spec[1..];
            let start_commit = peel(odb, id, ObjectKind::Commit)?.ok_or_else(|| {
                Error::BadRevision(format!("{} cannot search non-commit", full_expr))
            })?;
            search_commits_for_message(odb, &[start_commit], needle, full_expr)
        }
        _ => Err(Error::BadRevision(format!(
            "unknown peel specifier '^{{{}}}' in {}",
            spec, full_expr
        ))),
    }
}

/// `:/<text>`: searches commits reachable from all refs (including `HEAD`), newest commit-date
/// first, returning the youngest commit whose message matches `<text>`.
fn search_all_refs_for_message(odb: &Odb, refs: &RefStore, needle: &str) -> Result<ObjectId> {
    let mut tips: Vec<ObjectId> = Vec::new();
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

    search_commits_for_message(odb, &tips, needle, &format!(":/{}", needle))
}

/// Walks commits reachable from `tips` in commit-date order and returns the first commit whose
/// message matches `needle`. Supports `:-<text>` (negative match) and `:!<text>` prefixes as in
/// `gitrevisions(7)`, plus literal substring matching.
fn search_commits_for_message(
    odb: &Odb,
    tips: &[ObjectId],
    needle: &str,
    full_expr: &str,
) -> Result<ObjectId> {
    if tips.is_empty() {
        return Err(Error::BadRevision(format!(
            "no commits found matching '{}'",
            full_expr
        )));
    }

    // Handle `gitrevisions(7)` `!/` / `!-` modifier prefixes on `:/` and `^{/`:
    // - `!-text` -> match commit whose message does NOT contain `text`
    // - `!!text` -> literal `!text`
    // - empty needle -> matches youngest commit
    let (negate, pattern) = if let Some(rest) = needle.strip_prefix("!-") {
        (true, rest)
    } else if needle.starts_with("!!") {
        (false, &needle[1..])
    } else {
        (false, needle)
    };

    let mut walk = RevWalk::new(odb);
    walk.set_order(Order::CommitDate);
    for &tip in tips {
        walk.push(tip);
    }

    while let Some(cid) = walk.next()? {
        let obj = odb
            .read(&cid)?
            .ok_or_else(|| Error::BadRevision(format!("missing commit {}", cid)))?;
        let commit = Commit::parse(obj.data())?;
        let matched = if pattern.is_empty() {
            true
        } else {
            commit.message().contains(pattern)
        };
        if matched ^ negate {
            return Ok(cid);
        }
    }

    Err(Error::BadRevision(format!(
        "no commit message matching '{}' found",
        full_expr
    )))
}

fn read_peeled_commit(odb: &Odb, id: &ObjectId, full_expr: &str) -> Result<Commit> {
    let cid = peel(odb, id, ObjectKind::Commit)?
        .ok_or_else(|| Error::BadRevision(format!("{} is not a commit", full_expr)))?;
    let obj = odb
        .read(&cid)?
        .ok_or_else(|| Error::BadRevision(format!("missing commit {}", cid)))?;
    Ok(Commit::parse(obj.data())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexview::IndexEntryView;
    use rgit_object::{FileMode, Signature, Timestamp, TreeEntry};
    use rgit_refs_config::{RefName, RepoPaths};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TestRepo {
        dir: PathBuf,
        odb: Odb,
        refs: RefStore,
    }

    impl TestRepo {
        fn new() -> Self {
            let n = COUNTER.fetch_add(1, AtomicOrdering::SeqCst);
            let dir = std::env::temp_dir().join(format!(
                "rgit_revparse_test_{}_{}",
                std::process::id(),
                n
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let git_dir = dir.join(".git");
            std::fs::create_dir_all(git_dir.join("objects")).unwrap();
            std::fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
            std::fs::create_dir_all(git_dir.join("refs/tags")).unwrap();
            std::fs::create_dir_all(git_dir.join("refs/remotes/origin")).unwrap();
            std::fs::write(git_dir.join("HEAD"), "ref: refs/heads/main\n").unwrap();

            let repo_paths =
                RepoPaths::from_parts(git_dir.clone(), git_dir.clone(), Some(dir.clone()), false);
            let odb = Odb::open_repo(&repo_paths).unwrap();
            let refs = RefStore::open(&repo_paths).unwrap();
            TestRepo { dir, odb, refs }
        }

        fn write_blob(&self, data: &[u8]) -> ObjectId {
            self.odb.write(ObjectKind::Blob, data).unwrap()
        }

        fn write_tree(&self, entries: Vec<TreeEntry>) -> ObjectId {
            let mut tree = Tree::new();
            for e in entries {
                tree.insert(e);
            }
            self.odb.write(ObjectKind::Tree, &tree.serialize()).unwrap()
        }

        fn write_commit(
            &self,
            tree: ObjectId,
            parents: Vec<ObjectId>,
            ts: i64,
            msg: &str,
        ) -> ObjectId {
            let sig = Signature::new("Test", "t@example.com", Timestamp::new(ts, 0));
            let c = Commit::new(tree, parents, sig.clone(), sig, Vec::new(), msg);
            self.odb.write(ObjectKind::Commit, &c.serialize()).unwrap()
        }

        fn write_tag(&self, target: ObjectId, kind: ObjectKind, name: &str) -> ObjectId {
            let sig = Signature::new("Tagger", "tag@example.com", Timestamp::new(900, 0));
            let t = Tag::new(target, kind, name, Some(sig), format!("tag {}\n", name));
            self.odb.write(ObjectKind::Tag, &t.serialize()).unwrap()
        }

        fn set_ref(&self, name: &str, id: ObjectId, log: Option<&str>) {
            let rn = RefName::from_raw(name);
            self.refs.update(&rn, &id, None, log).unwrap();
        }
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    struct MockIndex {
        entries: Vec<(Vec<u8>, u8, u32, ObjectId)>,
    }

    impl IndexView for MockIndex {
        fn len(&self) -> usize {
            self.entries.len()
        }

        fn entry(&self, n: usize) -> Option<IndexEntryView<'_>> {
            let (p, stage, mode, id) = self.entries.get(n)?;
            Some(IndexEntryView {
                path: p.as_slice(),
                stage: *stage,
                mode: *mode,
                id,
                size: 0,
                assume_unchanged: false,
                skip_worktree: false,
            })
        }

        fn find(&self, path: &[u8], stage: u8) -> Option<IndexEntryView<'_>> {
            self.entries
                .iter()
                .find(|(p, s, _, _)| p.as_slice() == path && *s == stage)
                .map(|(p, stage, mode, id)| IndexEntryView {
                    path: p.as_slice(),
                    stage: *stage,
                    mode: *mode,
                    id,
                    size: 0,
                    assume_unchanged: false,
                    skip_worktree: false,
                })
        }

        fn has_conflicts(&self) -> bool {
            self.entries.iter().any(|(_, s, _, _)| *s != 0)
        }
    }

    #[test]
    fn empty_spec() {
        let s = RevSpec::new();
        assert!(s.is_empty());
        assert!(!s.symmetric);
        assert!(s.range.is_none());
    }

    #[test]
    fn peel_tag_chains_commit_to_tree_and_mismatches() {
        let r = TestRepo::new();
        let blob = r.write_blob(b"hello\n");
        let tree = r.write_tree(vec![TreeEntry::new(
            FileMode::Regular,
            b"hi.txt".to_vec(),
            blob,
        )]);
        let commit = r.write_commit(tree, vec![], 100, "init\n");
        let tag1 = r.write_tag(commit, ObjectKind::Commit, "v1");
        let tag2 = r.write_tag(tag1, ObjectKind::Tag, "v1-nested");

        assert_eq!(peel(&r.odb, &tag2, ObjectKind::Tag).unwrap(), Some(tag2));
        assert_eq!(
            peel(&r.odb, &tag2, ObjectKind::Commit).unwrap(),
            Some(commit)
        );
        assert_eq!(peel(&r.odb, &tag2, ObjectKind::Tree).unwrap(), Some(tree));
        assert_eq!(peel(&r.odb, &tag2, ObjectKind::Blob).unwrap(), None);
        assert_eq!(peel_to_non_tag(&r.odb, &tag2).unwrap(), commit);

        // Commit -> Tree succeeds, Commit -> Blob returns None.
        assert_eq!(peel(&r.odb, &commit, ObjectKind::Tree).unwrap(), Some(tree));
        assert_eq!(peel(&r.odb, &commit, ObjectKind::Blob).unwrap(), None);
        assert_eq!(peel(&r.odb, &blob, ObjectKind::Commit).unwrap(), None);
    }

    #[test]
    fn ref_dwim_precedence_and_at_head() {
        let r = TestRepo::new();
        let empty = r.write_tree(vec![]);
        let c_head = r.write_commit(empty, vec![], 100, "head\n");
        let c_tag = r.write_commit(empty, vec![], 200, "tag\n");
        let c_branch = r.write_commit(empty, vec![], 300, "branch\n");
        let c_remote = r.write_commit(empty, vec![], 400, "remote\n");

        r.set_ref("refs/heads/main", c_head, None);
        // Same short name `dup` in tags, heads, and remotes: refs/tags/dup MUST win over heads.
        r.set_ref("refs/tags/dup", c_tag, None);
        r.set_ref("refs/heads/dup", c_branch, None);
        r.set_ref("refs/remotes/dup", c_remote, None);
        // Remote HEAD DWIM: `origin` -> `refs/remotes/origin/HEAD`.
        r.set_ref("refs/remotes/origin/main", c_remote, None);
        r.refs
            .set_symbolic(
                &RefName::from_raw("refs/remotes/origin/HEAD"),
                "refs/remotes/origin/main",
                None,
            )
            .unwrap();

        assert_eq!(
            parse_revision(&r.odb, &r.refs, "HEAD", Some("refs/heads/main"))
                .unwrap()
                .include,
            vec![c_head]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "@", Some("refs/heads/main"))
                .unwrap()
                .include,
            vec![c_head]
        );
        // `@` with head_name = None MUST error.
        assert!(parse_revision(&r.odb, &r.refs, "@", None).is_err());

        // DWIM precedence: tags > heads > remotes.
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "dup", Some("refs/heads/main"))
                .unwrap()
                .include,
            vec![c_tag]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "heads/dup", Some("refs/heads/main"))
                .unwrap()
                .include,
            vec![c_branch]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "origin", Some("refs/heads/main"))
                .unwrap()
                .include,
            vec![c_remote]
        );
    }

    #[test]
    fn abbreviated_and_ambiguous_hex_oids() {
        let r = TestRepo::new();
        let b1 = r.write_blob(b"alpha\n");
        let hex = b1.to_hex();

        assert_eq!(
            parse_revision(&r.odb, &r.refs, &hex[..7], Some("HEAD"))
                .unwrap()
                .include,
            vec![b1]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, &hex, Some("HEAD"))
                .unwrap()
                .include,
            vec![b1]
        );
        // Shorter than 4 hex chars rejected.
        assert!(parse_revision(&r.odb, &r.refs, &hex[..3], Some("HEAD")).is_err());

        // Find two distinct blobs sharing a 4-char hex prefix to verify ambiguity rejection.
        let mut seen: std::collections::HashMap<String, ObjectId> =
            std::collections::HashMap::new();
        let mut ambiguous_prefix = None;
        for i in 0u32..5000 {
            let id = r.write_blob(format!("collision-probe-{}", i).as_bytes());
            let p4 = id.abbreviated(4);
            if let Some(prev) = seen.insert(p4.clone(), id) {
                if prev != id {
                    ambiguous_prefix = Some(p4);
                    break;
                }
            }
        }
        let p4 = ambiguous_prefix.expect("birthday paradox guarantees 4-hex collision in <=5000");
        let err = parse_revision(&r.odb, &r.refs, &p4, Some("HEAD")).unwrap_err();
        assert!(
            err.to_string().contains("ambiguous"),
            "expected ambiguous error, got: {}",
            err
        );
    }

    #[test]
    fn ancestry_parent_shorthands_ranges_and_peel_suffixes() {
        let r = TestRepo::new();
        let b1 = r.write_blob(b"v1\n");
        let sub = r.write_tree(vec![TreeEntry::new(
            FileMode::Regular,
            b"leaf.txt".to_vec(),
            b1,
        )]);
        let root_tree = r.write_tree(vec![TreeEntry::new(
            FileMode::Tree,
            b"dir".to_vec(),
            sub,
        )]);

        let c1 = r.write_commit(root_tree, vec![], 100, "first commit\n");
        let c2 = r.write_commit(root_tree, vec![c1], 200, "second commit\n");
        let c3 = r.write_commit(root_tree, vec![c1], 250, "side branch fix\n");
        let m = r.write_commit(root_tree, vec![c2, c3], 300, "merge side\n");
        let tag = r.write_tag(m, ObjectKind::Commit, "v2");

        r.set_ref("refs/heads/main", m, None);
        r.set_ref("refs/heads/side", c3, None);
        r.set_ref("refs/tags/v2", tag, None);

        // `^`, `^0`, `^2`, `~`, `~2`
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "v2^0", Some("HEAD"))
                .unwrap()
                .include,
            vec![m]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "v2^", Some("HEAD"))
                .unwrap()
                .include,
            vec![c2]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "v2^2", Some("HEAD"))
                .unwrap()
                .include,
            vec![c3]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "main~2", Some("HEAD"))
                .unwrap()
                .include,
            vec![c1]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "main^2~1", Some("HEAD"))
                .unwrap()
                .include,
            vec![c1]
        );

        // `^{}`, `^{commit}`, `^{tree}`, `^{tag}`, `^{object}`, mismatched `^{blob}`
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "v2^{}", Some("HEAD"))
                .unwrap()
                .include,
            vec![m]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "v2^{commit}", Some("HEAD"))
                .unwrap()
                .include,
            vec![m]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "v2^{tree}", Some("HEAD"))
                .unwrap()
                .include,
            vec![root_tree]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "v2^{tag}", Some("HEAD"))
                .unwrap()
                .include,
            vec![tag]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "v2^{object}", Some("HEAD"))
                .unwrap()
                .include,
            vec![tag]
        );
        assert!(parse_revision(&r.odb, &r.refs, "v2^{blob}", Some("HEAD")).is_err());

        // `^@`, `^!`, `^-`, `^-2`
        let parents = parse_revision(&r.odb, &r.refs, "main^@", Some("HEAD")).unwrap();
        assert_eq!(parents.include, vec![c2, c3]);
        assert!(parents.exclude.is_empty());

        let single = parse_revision(&r.odb, &r.refs, "main^!", Some("HEAD")).unwrap();
        assert_eq!(single.include, vec![m]);
        assert_eq!(single.exclude, vec![c2, c3]);

        let minus = parse_revision(&r.odb, &r.refs, "main^-", Some("HEAD")).unwrap();
        assert_eq!(minus.include, vec![m]);
        assert_eq!(minus.exclude, vec![c2]);

        let minus2 = parse_revision(&r.odb, &r.refs, "main^-2", Some("HEAD")).unwrap();
        assert_eq!(minus2.include, vec![m]);
        assert_eq!(minus2.exclude, vec![c3]);

        // Annotated tag with `^!` and `^-`: positive entry preserves the tag OID,
        // negative entries are the peeled commit's parent(s) (matching upstream `git rev-parse`).
        let tag_bang = parse_revision(&r.odb, &r.refs, "v2^!", Some("HEAD")).unwrap();
        assert_eq!(tag_bang.include, vec![tag]);
        assert_eq!(tag_bang.exclude, vec![c2, c3]);

        let tag_minus = parse_revision(&r.odb, &r.refs, "v2^-", Some("HEAD")).unwrap();
        assert_eq!(tag_minus.include, vec![tag]);
        assert_eq!(tag_minus.exclude, vec![c2]);

        let tag_minus2 = parse_revision(&r.odb, &r.refs, "v2^-2", Some("HEAD")).unwrap();
        assert_eq!(tag_minus2.include, vec![tag]);
        assert_eq!(tag_minus2.exclude, vec![c3]);

        // `^A`, `A..B`, `..B`, `A..`, `A...B`
        let excl = parse_revision(&r.odb, &r.refs, "^side", Some("HEAD")).unwrap();
        assert!(excl.include.is_empty());
        assert_eq!(excl.exclude, vec![c3]);

        let range = parse_revision(&r.odb, &r.refs, "side..main", Some("HEAD")).unwrap();
        assert_eq!(range.include, vec![m]);
        assert_eq!(range.exclude, vec![c3]);
        assert_eq!(range.range, Some((c3, m)));
        assert!(!range.symmetric);

        let range_def = parse_revision(&r.odb, &r.refs, "side..", Some("HEAD")).unwrap();
        assert_eq!(range_def.include, vec![m]);
        assert_eq!(range_def.exclude, vec![c3]);

        let sym = parse_revision(&r.odb, &r.refs, "side...main", Some("HEAD")).unwrap();
        assert_eq!(sym.include, vec![c3, m]);
        assert!(sym.exclude.is_empty());
        assert_eq!(sym.range, Some((c3, m)));
        assert!(sym.symmetric);

        // `<rev>:<path>`
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "main:dir/leaf.txt", Some("HEAD"))
                .unwrap()
                .include,
            vec![b1]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "main:dir", Some("HEAD"))
                .unwrap()
                .include,
            vec![sub]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "main:dir/leaf.txt^{blob}", Some("HEAD"))
                .unwrap_err()
                .to_string()
                .contains("not found"),
            true
        );

        // `^{/<text>}` and `:/<text>`
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "main^{/side branch}", Some("HEAD"))
                .unwrap()
                .include,
            vec![c3]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, ":/first commit", Some("HEAD"))
                .unwrap()
                .include,
            vec![c1]
        );
    }

    #[test]
    fn reflog_and_prior_branch_selectors() {
        let r = TestRepo::new();
        let empty = r.write_tree(vec![]);
        let c1 = r.write_commit(empty, vec![], 100, "c1\n");
        let c2 = r.write_commit(empty, vec![c1], 200, "c2\n");
        let c3 = r.write_commit(empty, vec![c2], 300, "c3\n");

        r.set_ref("refs/heads/main", c1, Some("commit (initial): c1"));
        r.set_ref("refs/heads/main", c2, Some("commit: c2"));
        r.set_ref("refs/heads/main", c3, Some("commit: c3"));
        r.set_ref("refs/heads/feat", c2, Some("branch: Created"));

        // Write HEAD reflog entries including a checkout transition.
        let sig = Signature::new("Test", "t@example.com", Timestamp::new(350, 0));
        r.refs
            .append_reflog("HEAD", &ObjectId::null(), &c1, &sig, "commit (initial): c1")
            .unwrap();
        r.refs
            .append_reflog("HEAD", &c1, &c2, &sig, "checkout: moving from feat to main")
            .unwrap();
        r.refs
            .append_reflog("HEAD", &c2, &c3, &sig, "commit: c3")
            .unwrap();

        assert_eq!(
            parse_revision(&r.odb, &r.refs, "main@{0}", Some("refs/heads/main"))
                .unwrap()
                .include,
            vec![c3]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "main@{1}", Some("refs/heads/main"))
                .unwrap()
                .include,
            vec![c2]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "main@{2}", Some("refs/heads/main"))
                .unwrap()
                .include,
            vec![c1]
        );
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "@{1}", Some("refs/heads/main"))
                .unwrap()
                .include,
            vec![c2]
        );
        // `@{-1}` resolves to previous branch `feat` (`c2`).
        assert_eq!(
            parse_revision(&r.odb, &r.refs, "@{-1}", Some("refs/heads/main"))
                .unwrap()
                .include,
            vec![c2]
        );
    }

    #[test]
    fn index_stage_and_path_selectors_with_mock_index() {
        let r = TestRepo::new();
        let b0 = r.write_blob(b"merged\n");
        let b1 = r.write_blob(b"base\n");
        let b2 = r.write_blob(b"ours\n");
        let b3 = r.write_blob(b"theirs\n");

        let idx = MockIndex {
            entries: vec![
                (b"clean.txt".to_vec(), 0, 0o100644, b0),
                (b"conflict.txt".to_vec(), 1, 0o100644, b1),
                (b"conflict.txt".to_vec(), 2, 0o100644, b2),
                (b"conflict.txt".to_vec(), 3, 0o100644, b3),
            ],
        };

        assert_eq!(
            parse_revision_with_index(&r.odb, &r.refs, Some(&idx), ":clean.txt", Some("HEAD"))
                .unwrap()
                .include,
            vec![b0]
        );
        assert_eq!(
            parse_revision_with_index(&r.odb, &r.refs, Some(&idx), ":0:clean.txt", Some("HEAD"))
                .unwrap()
                .include,
            vec![b0]
        );
        assert_eq!(
            parse_revision_with_index(&r.odb, &r.refs, Some(&idx), ":1:conflict.txt", Some("HEAD"))
                .unwrap()
                .include,
            vec![b1]
        );
        assert_eq!(
            parse_revision_with_index(&r.odb, &r.refs, Some(&idx), ":2:conflict.txt", Some("HEAD"))
                .unwrap()
                .include,
            vec![b2]
        );
        assert_eq!(
            parse_revision_with_index(&r.odb, &r.refs, Some(&idx), ":3:conflict.txt", Some("HEAD"))
                .unwrap()
                .include,
            vec![b3]
        );
        assert!(
            parse_revision_with_index(&r.odb, &r.refs, Some(&idx), ":missing.txt", Some("HEAD"))
                .is_err()
        );
    }

    #[test]
    fn batch_not_and_stdin_parsing() {
        let r = TestRepo::new();
        let empty = r.write_tree(vec![]);
        let c1 = r.write_commit(empty, vec![], 100, "c1\n");
        let c2 = r.write_commit(empty, vec![c1], 200, "c2\n");
        let c3 = r.write_commit(empty, vec![c2], 300, "c3\n");
        r.set_ref("refs/heads/a", c1, None);
        r.set_ref("refs/heads/b", c2, None);
        r.set_ref("refs/heads/c", c3, None);

        let batch =
            parse_revisions_batch(&r.odb, &r.refs, None, &["c", "--not", "b", "--not", "a"], Some("HEAD"))
                .unwrap();
        assert_eq!(batch.include, vec![c3, c1]);
        assert_eq!(batch.exclude, vec![c2]);
        assert!(!batch.from_stdin);

        let stdin = parse_revisions_stdin(&r.odb, &r.refs, None, "c\n--not\na\n", Some("HEAD"))
            .unwrap();
        assert_eq!(stdin.include, vec![c3]);
        assert_eq!(stdin.exclude, vec![c1]);
        assert!(stdin.from_stdin);
    }
}
