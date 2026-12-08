//! `rev-list` object traversal, composable `--filter=` engine, strict expected-type
//! validation (`t6102`), `--missing=` handling (`t6112`), and cached `O(log N)` packed
//! `--disk-usage` calculation (`t6115`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use rgit_object::{Commit, FileMode, ObjectId, ObjectKind, Tag, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{IgnoreStack, MatchResult, Pathspec};
use rgit_revwalk_diff::peel;

use crate::cli_util::{empty_tree_oid, CliError};
use crate::cmd::rev_list::WalkOpts;
use crate::cmd::rev_parse::resolve_rev_extended;
use crate::repo::Repo;

// ===========================================================================
// `MissingMode` and `ObjectFilter`
// ===========================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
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
    SparseOid(IgnoreStack),
    Combine(Vec<ObjectFilter>),
}

impl ObjectFilter {
    /// Parses a single `--filter=<spec>` string (including `combine:` with URL percent-decoding).
    pub(crate) fn parse(repo: &Repo, spec: &str) -> Result<Self, CliError> {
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
                .map_err(|_| CliError::fatal("expected 'tree:<depth>'"))?;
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
                        "'{}' for 'object:type=<type>' is not a valid object type",
                        kind_str
                    )));
                }
            };
            return Ok(ObjectFilter::ObjectType(kind));
        }
        if spec.starts_with("sparse:path=") {
            return Err(CliError::fatal(
                "sparse:path filters support has been dropped",
            ));
        }
        if let Some(oid_ish) = spec.strip_prefix("sparse:oid=") {
            let oid = resolve_rev_extended(repo, None, oid_ish).map_err(|_| {
                CliError::fatal(format!("unable to access sparse blob in '{}'", oid_ish))
            })?;
            let obj = repo
                .odb()
                .read(&oid)?
                .ok_or_else(|| CliError::fatal(format!("unable to parse sparse filter data in {}", oid)))?;
            if obj.kind() != ObjectKind::Blob {
                return Err(CliError::fatal(format!(
                    "unable to parse sparse filter data in {}",
                    oid
                )));
            }
            let text = String::from_utf8_lossy(obj.data());
            let mut stack = IgnoreStack::new();
            stack.add_rules(Path::new(""), &text);
            return Ok(ObjectFilter::SparseOid(stack));
        }
        if let Some(rest) = spec.strip_prefix("combine:") {
            if rest.is_empty() {
                return Err(CliError::fatal("expected something after combine:"));
            }
            let parts = split_combine_spec(rest);
            let mut sub = Vec::with_capacity(parts.len());
            for raw_part in parts {
                let decoded = decode_combine_sub_filter(raw_part)?;
                sub.push(ObjectFilter::parse(repo, &decoded)?);
            }
            return Ok(ObjectFilter::Combine(sub));
        }
        Err(CliError::fatal(format!("invalid filter-spec '{}'", spec)))
    }

    /// Appends a `--filter=<spec>` onto an existing filter slot, implicitly promoting
    /// repeated `--filter` flags into `ObjectFilter::Combine` with `GIT_TRACE` logging.
    pub(crate) fn add_to_slot(
        slot: &mut Option<ObjectFilter>,
        raw_specs: &mut Vec<String>,
        repo: &Repo,
        raw_spec: &str,
    ) -> Result<(), CliError> {
        let parsed = ObjectFilter::parse(repo, raw_spec)?;
        match slot.take() {
            None => {
                *slot = Some(parsed);
                raw_specs.push(raw_spec.to_string());
            }
            Some(existing) => {
                if raw_specs.len() == 1 {
                    let encoded_first = encode_combine_sub_filter(&raw_specs[0]);
                    git_trace(&format!("Add to combine filter-spec: {}", encoded_first));
                }
                let encoded_next = encode_combine_sub_filter(raw_spec);
                git_trace(&format!("Add to combine filter-spec: {}", encoded_next));
                raw_specs.push(raw_spec.to_string());
                match existing {
                    ObjectFilter::Combine(mut list) => {
                        list.push(parsed);
                        *slot = Some(ObjectFilter::Combine(list));
                    }
                    other => {
                        *slot = Some(ObjectFilter::Combine(vec![other, parsed]));
                    }
                }
            }
        }
        Ok(())
    }

    fn allows(&self, kind: ObjectKind, size: u64, tree_depth: usize, path: Option<&str>) -> bool {
        match self {
            ObjectFilter::BlobNone => kind != ObjectKind::Blob,
            ObjectFilter::BlobLimit(limit) => kind != ObjectKind::Blob || size < *limit,
            ObjectFilter::TreeDepth(max_d) => match kind {
                ObjectKind::Commit | ObjectKind::Tag => true,
                ObjectKind::Tree | ObjectKind::Blob => tree_depth < *max_d,
            },
            ObjectFilter::ObjectType(req) => kind == *req,
            ObjectFilter::SparseOid(stack) => match kind {
                ObjectKind::Blob => sparse_oid_allows(stack, path.unwrap_or("")),
                ObjectKind::Commit | ObjectKind::Tag | ObjectKind::Tree => true,
            },
            ObjectFilter::Combine(filters) => filters
                .iter()
                .all(|f| f.allows(kind, size, tree_depth, path)),
        }
    }

    /// True if no object inside a tree at `tree_depth` (neither the tree itself nor any
    /// descendant at `> tree_depth`) can ever be allowed by this filter.
    fn can_skip_tree(&self, tree_depth: usize) -> bool {
        match self {
            ObjectFilter::TreeDepth(max_d) => tree_depth >= *max_d,
            ObjectFilter::Combine(filters) => filters.iter().any(|f| f.can_skip_tree(tree_depth)),
            _ => false,
        }
    }

    /// True if re-visiting a tree at a shallower depth can change filtering decisions.
    fn is_depth_sensitive(&self) -> bool {
        match self {
            ObjectFilter::TreeDepth(_) => true,
            ObjectFilter::Combine(filters) => filters.iter().any(Self::is_depth_sensitive),
            _ => false,
        }
    }

    /// True if re-visiting a tree or blob at a different path can change filtering decisions.
    fn is_path_sensitive(&self) -> bool {
        match self {
            ObjectFilter::SparseOid(_) => true,
            ObjectFilter::Combine(filters) => filters.iter().any(Self::is_path_sensitive),
            _ => false,
        }
    }
}

/// Evaluates a sparse-checkout `IgnoreStack` for a blob at repo-relative `path`.
///
/// In sparse-checkout rules, a direct match on the file decides (`Ignored` => include,
/// `NotIgnored` => omit); otherwise, the deepest matching ancestor directory decides.
fn sparse_oid_allows(stack: &IgnoreStack, path: &str) -> bool {
    let bytes = path.trim_matches('/').as_bytes();
    if bytes.is_empty() {
        return false;
    }
    match stack.check(bytes, false) {
        MatchResult::Ignored => return true,
        MatchResult::NotIgnored => return false,
        MatchResult::Undecided => {}
    }
    let mut pos = bytes.len();
    while let Some(slash) = bytes[..pos].iter().rposition(|&b| b == b'/') {
        match stack.check(&bytes[..slash], true) {
            MatchResult::Ignored => return true,
            MatchResult::NotIgnored => return false,
            MatchResult::Undecided => pos = slash,
        }
    }
    false
}

/// Splits `combine:` body at `'+'` separators that are followed by at least one byte,
/// matching Git's `strbuf_split_str(..., '+', 0)` behavior where a trailing `'+'` stays
/// attached to the final sub-filter (so `combine:tree:2+` reports `expected 'tree:<depth>'`).
fn split_combine_spec(rest: &str) -> Vec<&str> {
    let bytes = rest.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'+' && i + 1 < bytes.len() {
            parts.push(&rest[start..i]);
            start = i + 1;
        }
    }
    parts.push(&rest[start..]);
    parts
}

fn is_unreserved_sub_filter_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/' | b':' | b'=')
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Percent-decodes a single `combine:` sub-filter once, rejecting unescaped reserved chars.
fn decode_combine_sub_filter(raw: &str) -> Result<String, CliError> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'%' {
            if i + 2 >= bytes.len() {
                return Err(CliError::fatal(format!(
                    "invalid % sequence in sub-filter-spec: '{}'",
                    raw
                )));
            }
            let hi = hex_val(bytes[i + 1]).ok_or_else(|| {
                CliError::fatal(format!("invalid % sequence in sub-filter-spec: '{}'", raw))
            })?;
            let lo = hex_val(bytes[i + 2]).ok_or_else(|| {
                CliError::fatal(format!("invalid % sequence in sub-filter-spec: '{}'", raw))
            })?;
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        // Allow trailing `+` to pass through to sub-filter parser (e.g. `combine:tree:2+`).
        if !is_unreserved_sub_filter_byte(b) && b != b'+' {
            return Err(CliError::fatal(format!(
                "must escape char in sub-filter-spec: '{}'",
                b as char
            )));
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8(out)
        .map_err(|_| CliError::fatal(format!("invalid UTF-8 in sub-filter-spec: '{}'", raw)))
}

/// Percent-encodes reserved bytes in a sub-filter-spec using lowercase hex (`%xx`).
fn encode_combine_sub_filter(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for &b in raw.as_bytes() {
        if is_unreserved_sub_filter_byte(b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02x}", b));
        }
    }
    out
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

/// Parses `--disk-usage` or `--disk-usage=<format>`, returning `Some(human)` when matched.
pub(crate) fn parse_disk_usage_arg(arg: &str) -> Result<Option<bool>, CliError> {
    if arg == "--disk-usage" {
        return Ok(Some(false));
    }
    if let Some(fmt) = arg.strip_prefix("--disk-usage=") {
        if fmt == "human" {
            return Ok(Some(true));
        }
        return Err(CliError::fatal(format!(
            "invalid value for '--disk-usage=<format>': '{}', the only allowed format is 'human'",
            fmt
        )));
    }
    Ok(None)
}

/// Writes a line to `GIT_TRACE` (stderr for `1`/`2`/`true`, append to file for `/path`).
fn git_trace(msg: &str) {
    let Ok(val) = std::env::var("GIT_TRACE") else {
        return;
    };
    let trimmed = val.trim();
    if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("false") {
        return;
    }
    if trimmed == "1" || trimmed == "2" || trimmed.eq_ignore_ascii_case("true") {
        eprintln!("{}", msg);
    } else if trimmed.starts_with('/') {
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(trimmed) {
            let _ = writeln!(f, "{}", msg);
        }
    }
}

// ===========================================================================
// Cached `O(log N)` Packed Disk-Usage Lookup (`t6115`)
// ===========================================================================

struct PackOffsetIndex {
    /// Sorted pack object offsets plus trailing sentinel `pack.file_len() - 20`.
    sorted_offsets: Vec<u64>,
}

/// Per-ODB cached pack offset tables (`O(N log N)` build once per pack, `O(log N)` span
/// lookup per packed object), with loose-object and alternate-ODB fallback.
pub(crate) struct DiskUsageCache {
    packs: Vec<PackOffsetIndex>,
    alternates: Vec<DiskUsageCache>,
}

impl DiskUsageCache {
    pub(crate) fn build(odb: &Odb) -> Self {
        let mut packs = Vec::with_capacity(odb.packs().len());
        for pack in odb.packs() {
            let idx = pack.index();
            let count = idx.object_count();
            let mut offsets = Vec::with_capacity(count as usize + 1);
            for n in 0..count {
                if let Ok(o) = idx.offset_at(n) {
                    offsets.push(o);
                }
            }
            offsets.push(pack.file_len().saturating_sub(20));
            offsets.sort_unstable();
            offsets.dedup();
            packs.push(PackOffsetIndex {
                sorted_offsets: offsets,
            });
        }
        let alternates = odb.alternates().iter().map(DiskUsageCache::build).collect();
        DiskUsageCache { packs, alternates }
    }

    /// Returns the on-disk byte size of `oid` (pack span if packed, compressed loose file size
    /// if loose, or alternate ODB size).
    pub(crate) fn disk_size(&self, odb: &Odb, oid: &ObjectId) -> Option<u64> {
        for (pack, pindex) in odb.packs().iter().zip(&self.packs) {
            if let Ok(Some(off)) = pack.index().offset_of(oid) {
                if let Ok(pos) = pindex.sorted_offsets.binary_search(&off) {
                    if let Some(&next_off) = pindex.sorted_offsets.get(pos + 1) {
                        return Some(next_off.saturating_sub(off));
                    }
                }
            }
        }
        let loose_path = odb.loose().path_for(oid);
        if let Ok(meta) = fs::metadata(&loose_path) {
            return Some(meta.len());
        }
        for (alt_odb, alt_cache) in odb.alternates().iter().zip(&self.alternates) {
            if let Some(sz) = alt_cache.disk_size(alt_odb, oid) {
                return Some(sz);
            }
        }
        None
    }
}

fn format_human_bytes(bytes: u64) -> String {
    if bytes == 1 {
        "1 byte".to_string()
    } else if bytes < 1024 {
        format!("{} bytes", bytes)
    } else if bytes < 1024 * 1024 {
        format!("{:.2} KiB", bytes as f64 / 1024.0)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}

// ===========================================================================
// Strict Expected Object-Type Validation (`t6102`)
// ===========================================================================

/// Validates annotated tag tips in `include` before commit walking: ensures every tag's
/// `object` actually has the `type` declared in its header (both lone and seen cases).
pub(crate) fn validate_tag_tips(odb: &Odb, include: &[ObjectId]) -> Result<(), CliError> {
    let mut visited_tags: HashSet<ObjectId> = HashSet::new();
    for &tip in include {
        validate_tag_chain(odb, &tip, &mut visited_tags)?;
    }
    Ok(())
}

fn validate_tag_chain(
    odb: &Odb,
    oid: &ObjectId,
    visited: &mut HashSet<ObjectId>,
) -> Result<(), CliError> {
    if !visited.insert(*oid) {
        return Ok(());
    }
    let Ok(Some((kind, _))) = odb.read_header(oid) else {
        return Ok(());
    };
    if kind != ObjectKind::Tag {
        return Ok(());
    }
    let Some(obj) = odb.read(oid)? else {
        return Ok(());
    };
    let tag = Tag::parse(obj.data())?;
    let target = *tag.object();
    let expected = tag.target_kind();
    if let Some((actual_kind, _)) = odb.read_header(&target)? {
        if actual_kind != expected {
            return Err(CliError::fatal(format!(
                "object {} is not a {}",
                target, expected
            )));
        }
        if actual_kind == ObjectKind::Tag {
            validate_tag_chain(odb, &target, visited)?;
        }
    }
    Ok(())
}

/// Converts a `RevWalk` non-commit parent error into Git's `"object <oid> is not a commit"`.
pub(crate) fn map_walk_error(err: rgit_revwalk_diff::Error) -> CliError {
    if let rgit_revwalk_diff::Error::BadRevision(ref msg) = err {
        if let Some(rest) = msg.strip_prefix("expected commit ") {
            if let Some((oid_str, _)) = rest.split_once(", got ") {
                return CliError::fatal(format!("object {} is not a commit", oid_str));
            }
        }
    }
    CliError::from(err)
}

// ===========================================================================
// Object Traversal State & Execution
// ===========================================================================

struct TraversalState<'a> {
    odb: &'a Odb,
    w: &'a WalkOpts,
    pathspec: Option<&'a Pathspec>,
    du_cache: Option<DiskUsageCache>,
    excluded_objs: HashSet<ObjectId>,
    user_given: HashSet<ObjectId>,
    /// Tracks the known `ObjectKind` of every object already parsed/seen as a tip, commit,
    /// tree, or tag target, for strict unexpected-object detection (`t6102`).
    parsed_types: HashMap<ObjectId, ObjectKind>,
    /// Objects that have been emitted (at most once).
    emitted_set: HashSet<ObjectId>,
    emitted: Vec<(ObjectId, Option<String>)>,
    /// Objects provisionally or permanently omitted (final omitted = `omitted_set - emitted_set`).
    omitted_set: HashSet<ObjectId>,
    omitted_order: Vec<ObjectId>,
    /// Missing objects recorded under `--missing=print`.
    missing_set: HashSet<ObjectId>,
    missing_order: Vec<ObjectId>,
    /// Minimum depth at which each tree OID has been visited (for `TreeDepth` re-traversal
    /// and deduplication).
    tree_min_depth: HashMap<ObjectId, usize>,
    /// Tree OIDs whose descendants have already been fully scanned for omitted objects
    /// (used with `--filter-print-omitted` to skip duplicate omit scans & trace `t6112.46`).
    omits_collected_trees: HashSet<ObjectId>,
    /// Non-depth/non-path-sensitive visited blobs (fast dedup when filter cannot flip).
    seen_blobs: HashSet<ObjectId>,
    total_du: u64,
}

impl<'a> TraversalState<'a> {
    fn record_du(&mut self, oid: &ObjectId) {
        if let Some(ref cache) = self.du_cache {
            if let Some(sz) = cache.disk_size(self.odb, oid) {
                self.total_du = self.total_du.saturating_add(sz);
            }
        }
    }

    fn is_user_given_exempt(&self, oid: &ObjectId) -> bool {
        !self.w.filter_provided_objects && self.user_given.contains(oid)
    }

    fn filter_allows_obj(
        &self,
        oid: &ObjectId,
        kind: ObjectKind,
        raw_size: u64,
        depth: usize,
        path: Option<&str>,
    ) -> bool {
        if self.is_user_given_exempt(oid) {
            return true;
        }
        match self.w.filter_spec.as_ref() {
            Some(f) => f.allows(kind, raw_size, depth, path),
            None => true,
        }
    }

    fn emit_object(&mut self, oid: ObjectId, path: Option<String>) {
        if self.emitted_set.insert(oid) {
            self.record_du(&oid);
            self.emitted.push((oid, path));
        }
    }

    fn record_omitted(&mut self, oid: ObjectId) {
        if !self.emitted_set.contains(&oid) && self.omitted_set.insert(oid) {
            self.omitted_order.push(oid);
        }
    }

    fn handle_missing(&mut self, oid: &ObjectId) -> Result<(), CliError> {
        handle_missing_obj(
            self.w.missing_mode,
            oid,
            &mut self.missing_set,
            &mut self.missing_order,
        )
    }

    fn is_depth_sensitive(&self) -> bool {
        self.w
            .filter_spec
            .as_ref()
            .is_some_and(ObjectFilter::is_depth_sensitive)
    }

    fn is_path_sensitive(&self) -> bool {
        self.w
            .filter_spec
            .as_ref()
            .is_some_and(ObjectFilter::is_path_sensitive)
    }

    fn can_skip_tree(&self, depth: usize) -> bool {
        self.w
            .filter_spec
            .as_ref()
            .is_some_and(|f| f.can_skip_tree(depth))
    }

    fn emit_non_commit_tip(&mut self, tip: &ObjectId) -> Result<(), CliError> {
        let obj = match self.odb.read(tip)? {
            Some(o) => o,
            None if *tip == empty_tree_oid() => {
                return self.collect_tree_objects(tip, "", 0);
            }
            None => return self.handle_missing(tip),
        };
        let kind = obj.kind();
        self.parsed_types.insert(*tip, kind);
        match kind {
            ObjectKind::Tag => {
                let tag = Tag::parse(obj.data())?;
                let target = *tag.object();
                let expected = tag.target_kind();
                if let Some(&prev) = self.parsed_types.get(&target) {
                    if prev != expected {
                        return Err(CliError::fatal(format!(
                            "object {} is not a {}",
                            target, expected
                        )));
                    }
                }
                if let Some((actual_kind, _)) = self.odb.read_header(&target)? {
                    if actual_kind != expected {
                        return Err(CliError::fatal(format!(
                            "object {} is not a {}",
                            target, expected
                        )));
                    }
                    self.parsed_types.insert(target, actual_kind);
                }
                if !self.excluded_objs.contains(tip) && !self.emitted_set.contains(tip) {
                    let raw_len = obj.data().len() as u64;
                    let tag_name = tag.name().to_string();
                    let path = if tag_name.is_empty() {
                        None
                    } else {
                        Some(tag_name)
                    };
                    if self.filter_allows_obj(tip, ObjectKind::Tag, raw_len, 0, path.as_deref()) {
                        self.emit_object(*tip, path);
                    } else {
                        self.record_omitted(*tip);
                    }
                }
                if expected != ObjectKind::Commit {
                    self.emit_non_commit_tip(&target)?;
                }
            }
            ObjectKind::Tree => {
                self.collect_tree_objects(tip, "", 0)?;
            }
            ObjectKind::Blob => {
                if !self.excluded_objs.contains(tip) && !self.emitted_set.contains(tip) {
                    let raw_len = obj.data().len() as u64;
                    if self.filter_allows_obj(tip, ObjectKind::Blob, raw_len, 0, None) {
                        self.emit_object(*tip, None);
                    } else {
                        self.record_omitted(*tip);
                    }
                }
            }
            ObjectKind::Commit => {}
        }
        Ok(())
    }

    fn emit_indexed_objects(&mut self) -> Result<(), CliError> {
        let items = self.w.indexed_include.clone();
        for (oid, path, is_tree) in items {
            if is_tree {
                if let Some(ps) = self.pathspec {
                    if !path.is_empty()
                        && !ps.matches_prefix(path.as_bytes())
                        && !ps.matches(path.as_bytes(), true)
                    {
                        continue;
                    }
                }
                self.collect_tree_objects(&oid, &path, 0)?;
            } else {
                if let Some(ps) = self.pathspec {
                    if !ps.matches(path.as_bytes(), false) {
                        continue;
                    }
                }
                if self.excluded_objs.contains(&oid) || self.emitted_set.contains(&oid) {
                    continue;
                }
                match self.odb.read_header(&oid)? {
                    Some((kind, blen)) => {
                        if self.filter_allows_obj(&oid, kind, blen, 0, Some(&path)) {
                            self.emit_object(oid, Some(path));
                        } else {
                            self.record_omitted(oid);
                        }
                    }
                    None => self.handle_missing(&oid)?,
                }
            }
        }
        Ok(())
    }

    fn collect_tree_objects(
        &mut self,
        tree_id: &ObjectId,
        prefix: &str,
        depth: usize,
    ) -> Result<(), CliError> {
        // Strict expected-type check BEFORE any seen/excluded early return (`t6102.7`, `t6102.13`).
        if let Some(&known) = self.parsed_types.get(tree_id) {
            if known != ObjectKind::Tree {
                return Err(CliError::fatal(format!(
                    "object {} is not a tree",
                    tree_id
                )));
            }
        }

        if self.excluded_objs.contains(tree_id) {
            return Ok(());
        }

        let depth_sensitive = self.is_depth_sensitive();
        let path_sensitive = self.is_path_sensitive();
        let can_skip = self.can_skip_tree(depth);

        // Check whether we already visited this tree at an equal or shallower depth.
        if let Some(&prev_depth) = self.tree_min_depth.get(tree_id) {
            if !path_sensitive && (!depth_sensitive || prev_depth <= depth) {
                // Already processed at <= current depth; nothing shallower can become visible.
                return Ok(());
            }
        }

        // Fast-skip before even reading the tree object when the filter guarantees nothing
        // inside this tree can be included and we do NOT need to collect omitted descendants
        // (`t6112.33`: `tree:0` and `combine:tree:1+tree:3` without `--filter-print-omitted`).
        if can_skip && !self.w.filter_print_omitted && !self.is_user_given_exempt(tree_id) {
            if let Some((actual_kind, _)) = self.odb.read_header(tree_id)? {
                if actual_kind != ObjectKind::Tree {
                    return Err(CliError::fatal(format!(
                        "object {} is not a tree",
                        tree_id
                    )));
                }
                self.parsed_types.insert(*tree_id, ObjectKind::Tree);
            } else if *tree_id != empty_tree_oid() {
                return self.handle_missing(tree_id);
            }
            self.tree_min_depth.insert(*tree_id, depth);
            self.record_omitted(*tree_id);
            trace_skip_tree(prefix);
            return Ok(());
        }

        // When collecting omits (`--filter-print-omitted`), if this tree is skipped by the
        // filter AND we already scanned all its omitted descendants on an earlier visit
        // (e.g. `filt/subdir` -> `subdir` in `t6112.46`), skip re-iterating and trace!
        if can_skip
            && self.w.filter_print_omitted
            && !self.is_user_given_exempt(tree_id)
            && self.omits_collected_trees.contains(tree_id)
        {
            self.tree_min_depth
                .entry(*tree_id)
                .and_modify(|d| *d = (*d).min(depth))
                .or_insert(depth);
            self.record_omitted(*tree_id);
            trace_skip_tree(prefix);
            return Ok(());
        }

        let (raw_len, tree_obj) = match self.odb.read(tree_id)? {
            Some(obj) => {
                let actual = obj.kind();
                self.parsed_types.insert(*tree_id, actual);
                if actual != ObjectKind::Tree {
                    return Err(CliError::fatal(format!(
                        "object {} is not a tree",
                        tree_id
                    )));
                }
                (obj.data().len() as u64, Some(obj))
            }
            None if *tree_id == empty_tree_oid() => {
                self.parsed_types.insert(*tree_id, ObjectKind::Tree);
                (0, None)
            }
            None => return self.handle_missing(tree_id),
        };

        self.tree_min_depth
            .entry(*tree_id)
            .and_modify(|d| *d = (*d).min(depth))
            .or_insert(depth);

        if self.filter_allows_obj(tree_id, ObjectKind::Tree, raw_len, depth, Some(prefix)) {
            self.emit_object(*tree_id, Some(prefix.to_string()));
        } else {
            self.record_omitted(*tree_id);
            if can_skip && self.w.filter_print_omitted {
                self.omits_collected_trees.insert(*tree_id);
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
                if let Some(ps) = self.pathspec {
                    if !ps.matches_prefix(child_path.as_bytes())
                        && !ps.matches(child_path.as_bytes(), true)
                    {
                        continue;
                    }
                }
                self.collect_tree_objects(ent.id(), &child_path, depth + 1)?;
            } else {
                if let Some(ps) = self.pathspec {
                    if !ps.matches(child_path.as_bytes(), false) {
                        continue;
                    }
                }
                let blob_id = *ent.id();
                // Strict expected-type check for previously parsed non-blobs (`t6102.4`) BEFORE
                // skipping already-emitted/excluded objects.
                if let Some(&known) = self.parsed_types.get(&blob_id) {
                    if known != ObjectKind::Blob {
                        return Err(CliError::fatal(format!(
                            "object {} is not a blob",
                            blob_id
                        )));
                    }
                }
                if self.excluded_objs.contains(&blob_id) || self.emitted_set.contains(&blob_id) {
                    continue;
                }
                if !depth_sensitive && !path_sensitive && !self.seen_blobs.insert(blob_id) {
                    continue;
                }
                // Verify existence / read size (note `t6102.3`: lone non-blob entry succeeds
                // when not previously parsed as another type, matching Git's lazy `lookup_blob`).
                let header = if self.w.verify_objects {
                    match self.odb.read(&blob_id)? {
                        Some(o) => Some((o.kind(), o.data().len() as u64)),
                        None => None,
                    }
                } else {
                    self.odb.read_header(&blob_id)?
                };
                match header {
                    Some((_actual_kind, blen)) => {
                        if self.filter_allows_obj(
                            &blob_id,
                            ObjectKind::Blob,
                            blen,
                            depth + 1,
                            Some(&child_path),
                        ) {
                            self.emit_object(blob_id, Some(child_path));
                        } else {
                            self.record_omitted(blob_id);
                        }
                    }
                    None => self.handle_missing(&blob_id)?,
                }
            }
        }
        Ok(())
    }
}

fn trace_skip_tree(prefix: &str) {
    if prefix.is_empty() {
        git_trace("Skipping contents of tree ...");
    } else {
        git_trace(&format!("Skipping contents of tree {}/...", prefix));
    }
}

fn handle_missing_obj(
    mode: MissingMode,
    oid: &ObjectId,
    missing_set: &mut HashSet<ObjectId>,
    missing_order: &mut Vec<ObjectId>,
) -> Result<(), CliError> {
    match mode {
        MissingMode::Error => Err(CliError::fatal(format!("missing object {}", oid))),
        MissingMode::AllowAny | MissingMode::AllowPromisor => Ok(()),
        MissingMode::Print => {
            if missing_set.insert(*oid) {
                missing_order.push(*oid);
            }
            Ok(())
        }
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

/// Executes the object traversal over `commits` and `w.include` without printing,
/// returning the populated [`TraversalState`].
fn traverse_objects<'a>(
    odb: &'a Odb,
    w: &'a WalkOpts,
    commits: &[ObjectId],
    boundaries: &[ObjectId],
    pathspec: Option<&'a Pathspec>,
) -> Result<TraversalState<'a>, CliError> {
    // Collect excluded objects from negative tips, boundary commits, excluded parent commits,
    // and `--not --indexed-objects`.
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
    if !w.exclude.is_empty() {
        let commit_set: HashSet<ObjectId> = commits.iter().copied().collect();
        for &cid in commits {
            if let Ok(Some(co)) = odb.read(&cid) {
                if co.kind() == ObjectKind::Commit {
                    if let Ok(c) = Commit::parse(co.data()) {
                        for &p in c.parents() {
                            if !commit_set.contains(&p) {
                                if let Ok(Some(po)) = odb.read(&p) {
                                    if po.kind() == ObjectKind::Commit {
                                        if let Ok(pc) = Commit::parse(po.data()) {
                                            exclude_trees.push(*pc.tree());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for t in exclude_trees {
        mark_tree_excluded(odb, &t, &mut excluded_objs);
    }

    // Build `user_given` set (CLI tips + peeled targets of CLI tag tips) for
    // `--filter-provided-objects` semantics (`t6112.3`, `t6112.15`..`t6112.22`, `t6112.49`).
    let mut user_given: HashSet<ObjectId> = HashSet::new();
    for &tip in &w.include {
        let mut cur = tip;
        while user_given.insert(cur) {
            if let Ok(Some(obj)) = odb.read(&cur) {
                if obj.kind() == ObjectKind::Tag {
                    if let Ok(tag) = Tag::parse(obj.data()) {
                        cur = *tag.object();
                        continue;
                    }
                }
            }
            break;
        }
    }

    let du_cache = w.disk_usage.map(|_| DiskUsageCache::build(odb));

    let mut state = TraversalState {
        odb,
        w,
        pathspec,
        du_cache,
        excluded_objs,
        user_given,
        parsed_types: HashMap::new(),
        emitted_set: HashSet::new(),
        emitted: Vec::new(),
        omitted_set: HashSet::new(),
        omitted_order: Vec::new(),
        missing_set: HashSet::new(),
        missing_order: Vec::new(),
        tree_min_depth: HashMap::new(),
        omits_collected_trees: HashSet::new(),
        seen_blobs: HashSet::new(),
        total_du: 0,
    };

    // Record types of all explicitly provided tips upfront in CLI order so that
    // `$blob $broken_commit`, `$tree $broken_tree`, `$commit $tag` detect mismatches
    // deterministically (`t6102`).
    for &tip in &w.include {
        if let Ok(Some((kind, _))) = odb.read_header(&tip) {
            state.parsed_types.insert(tip, kind);
        }
    }

    if w.in_commit_order {
        for &tip in &w.include {
            state.emit_non_commit_tip(&tip)?;
        }
        state.emit_indexed_objects()?;
        for &cid in commits {
            match odb.read(&cid)? {
                Some(obj) => {
                    state.parsed_types.insert(cid, obj.kind());
                    if !state.emitted_set.contains(&cid) {
                        let raw_len = obj.data().len() as u64;
                        if state.filter_allows_obj(&cid, ObjectKind::Commit, raw_len, 0, None) {
                            state.emit_object(cid, None);
                        } else {
                            state.record_omitted(cid);
                        }
                    }
                    if obj.kind() == ObjectKind::Commit {
                        let commit = Commit::parse(obj.data())?;
                        state.collect_tree_objects(commit.tree(), "", 0)?;
                    }
                }
                None => state.handle_missing(&cid)?,
            }
        }
    } else {
        // Default Git ordering: emit commits first, then non-commit tips, indexed objects,
        // and commit trees/blobs.
        let mut commit_trees: Vec<ObjectId> = Vec::with_capacity(commits.len());
        for &cid in commits {
            match odb.read(&cid)? {
                Some(obj) => {
                    state.parsed_types.insert(cid, obj.kind());
                    if !state.emitted_set.contains(&cid) {
                        let raw_len = obj.data().len() as u64;
                        if state.filter_allows_obj(&cid, ObjectKind::Commit, raw_len, 0, None) {
                            state.emit_object(cid, None);
                        } else {
                            state.record_omitted(cid);
                        }
                    }
                    if obj.kind() == ObjectKind::Commit {
                        let commit = Commit::parse(obj.data())?;
                        commit_trees.push(*commit.tree());
                    }
                }
                None => state.handle_missing(&cid)?,
            }
        }
        for &tip in &w.include {
            state.emit_non_commit_tip(&tip)?;
        }
        state.emit_indexed_objects()?;
        for tree_id in commit_trees {
            state.collect_tree_objects(&tree_id, "", 0)?;
        }
    }

    Ok(state)
}

/// Runs `rev-list --objects` / `--disk-usage` / `--verify-objects`.
pub(crate) fn run_rev_list_objects(
    repo: &Repo,
    w: &WalkOpts,
    commits: &[ObjectId],
    boundaries: &[ObjectId],
    pathspec: Option<&Pathspec>,
) -> Result<i32, CliError> {
    let odb = repo.odb();

    // If `--disk-usage` was requested WITHOUT `--objects`, sum ONLY the walked commits
    // (matching `git rev-list --disk-usage HEAD` in `t6115`).
    if !w.objects {
        if let Some(human) = w.disk_usage {
            let du_cache = DiskUsageCache::build(odb);
            let mut total: u64 = 0;
            let mut seen = HashSet::with_capacity(commits.len());
            for &cid in commits {
                if seen.insert(cid) {
                    if let Some(sz) = du_cache.disk_size(odb, &cid) {
                        total = total.saturating_add(sz);
                    }
                }
            }
            if human {
                println!("{}", format_human_bytes(total));
            } else {
                println!("{}", total);
            }
            return Ok(0);
        }
    }

    let state = traverse_objects(odb, w, commits, boundaries, pathspec)?;

    if w.verify_objects {
        return Ok(0);
    }
    if let Some(human) = w.disk_usage {
        if human {
            println!("{}", format_human_bytes(state.total_du));
        } else {
            println!("{}", state.total_du);
        }
        return Ok(0);
    }
    if w.count {
        println!("{}", state.emitted.len());
        return Ok(0);
    }

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    if !w.quiet {
        for (oid, path) in &state.emitted {
            if w.no_object_names {
                writeln!(out, "{}", oid)?;
            } else if let Some(p) = path {
                writeln!(out, "{} {}", oid, p)?;
            } else {
                writeln!(out, "{}", oid)?;
            }
        }
    }
    if w.filter_print_omitted {
        for oid in &state.omitted_order {
            if !state.emitted_set.contains(oid) {
                writeln!(out, "~{}", oid)?;
            }
        }
    }
    for oid in &state.missing_order {
        writeln!(out, "?{}", oid)?;
    }
    out.flush()?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Signature, Timestamp, TreeEntry};
    use rgit_odb_pack::{PackWriter, PackWriterOptions};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static REV_OBJECTS_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempOdb {
        dir: PathBuf,
        odb: Odb,
    }

    impl TempOdb {
        fn new() -> Self {
            let n = REV_OBJECTS_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rgit_rev_objects_{}_{}",
                std::process::id(),
                n
            ));
            let _ = fs::remove_dir_all(&dir);
            let obj_dir = dir.join("objects");
            fs::create_dir_all(&obj_dir).unwrap();
            let odb = Odb::open(&obj_dir).unwrap();
            TempOdb { dir, odb }
        }

        fn reopen(&mut self) {
            self.odb = Odb::open(self.dir.join("objects")).unwrap();
        }

        fn write_blob(&self, data: &[u8]) -> ObjectId {
            self.odb.write(ObjectKind::Blob, data).unwrap()
        }

        fn write_tree(&self, entries: &[(FileMode, &str, ObjectId)]) -> ObjectId {
            let mut tree = Tree::new();
            for &(mode, name, oid) in entries {
                tree.insert(TreeEntry::new(mode, name.as_bytes().to_vec(), oid));
            }
            self.odb.write(ObjectKind::Tree, &tree.serialize()).unwrap()
        }

        fn write_commit(&self, tree: ObjectId, parents: Vec<ObjectId>, msg: &str) -> ObjectId {
            let sig = Signature::new("Test", "test@example.com", Timestamp::new(1_700_000_000, 0));
            let commit = Commit::new(tree, parents, sig.clone(), sig, Vec::new(), msg.to_string());
            self.odb
                .write(ObjectKind::Commit, &commit.serialize())
                .unwrap()
        }

        fn write_tag(
            &self,
            target: ObjectId,
            target_kind: ObjectKind,
            name: &str,
            msg: &str,
        ) -> ObjectId {
            let sig = Signature::new("Test", "test@example.com", Timestamp::new(1_700_000_000, 0));
            let tag = Tag::new(
                target,
                target_kind,
                name.to_string(),
                Some(sig),
                msg.to_string(),
            );
            self.odb.write(ObjectKind::Tag, &tag.serialize()).unwrap()
        }
    }

    impl Drop for TempOdb {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn err_msg(err: CliError) -> String {
        err.message
    }

    #[test]
    fn combine_url_encode_decode_and_reserved_chars() {
        // Splitting preserves trailing `+` on the final part (e.g. `combine:tree:2+`).
        assert_eq!(
            split_combine_spec("tree:2+blob:limit=1k+blob:none"),
            vec!["tree:2", "blob:limit=1k", "blob:none"]
        );
        assert_eq!(split_combine_spec("tree:2+"), vec!["tree:2+"]);

        // Single-pass URL decoding (`%2b` -> `+`, `%25` -> `%`, `%252b` -> `%2b`, not `+`).
        assert_eq!(
            decode_combine_sub_filter("sparse:oid=main:pattern1%2brenamed%25").unwrap(),
            "sparse:oid=main:pattern1+renamed%"
        );
        assert_eq!(
            decode_combine_sub_filter("sparse:oid=main:a%252b").unwrap(),
            "sparse:oid=main:a%2b"
        );

        // Reserved characters must be escaped.
        for bad in [';', '^', '~', ' '] {
            let raw = format!("sparse:oid=main:p{}q", bad);
            let msg = err_msg(decode_combine_sub_filter(&raw).unwrap_err());
            assert_eq!(
                msg,
                format!("must escape char in sub-filter-spec: '{}'", bad)
            );
        }

        // Invalid percent sequences are rejected.
        for bad in ["blob:none%", "blob:none%2", "blob:none%zz"] {
            let msg = err_msg(decode_combine_sub_filter(bad).unwrap_err());
            assert!(
                msg.contains("invalid % sequence in sub-filter-spec"),
                "unexpected msg: {}",
                msg
            );
        }

        // URL encoding matches Git's `GIT_TRACE` `Add to combine filter-spec:` lines.
        assert_eq!(
            encode_combine_sub_filter("sparse:oid=main:p;at%ter+n"),
            "sparse:oid=main:p%3bat%25ter%2bn"
        );
        assert_eq!(
            encode_combine_sub_filter("sparse:oid=main:^~pattern"),
            "sparse:oid=main:%5e%7epattern"
        );

        // Size suffixes and `--disk-usage=<fmt>` validation.
        assert_eq!(parse_size_unit("1k").unwrap(), 1024);
        assert_eq!(parse_size_unit("2M").unwrap(), 2 * 1024 * 1024);
        assert_eq!(parse_size_unit("1g").unwrap(), 1024 * 1024 * 1024);
        assert_eq!(parse_disk_usage_arg("--disk-usage").unwrap(), Some(false));
        assert_eq!(
            parse_disk_usage_arg("--disk-usage=human").unwrap(),
            Some(true)
        );
        assert_eq!(parse_disk_usage_arg("--objects").unwrap(), None);
        let du_err = err_msg(parse_disk_usage_arg("--disk-usage=typo").unwrap_err());
        assert_eq!(
            du_err,
            "invalid value for '--disk-usage=<format>': 'typo', the only allowed format is 'human'"
        );
    }

    #[test]
    fn provisional_omits_r4_tree2_and_combine_omits() {
        // Reproduces `t6112.44` / `t6112.45` (`r4`):
        //   filt/foo        (depth 2, same blob as `foo` at depth 1)
        //   filt/subdir/bar (depth 2 tree, depth 3 blob; same tree as `subdir` at depth 1)
        //   foo             (depth 1)
        //   subdir/bar      (depth 1 tree, depth 2 blob)
        let tmp = TempOdb::new();
        let foo_blob = tmp.write_blob(b"foo\n");
        let bar_blob = tmp.write_blob(b"bar\n");
        let subdir_tree = tmp.write_tree(&[(FileMode::Regular, "bar", bar_blob)]);
        let filt_tree = tmp.write_tree(&[
            (FileMode::Regular, "foo", foo_blob),
            (FileMode::Tree, "subdir", subdir_tree),
        ]);
        let root_tree = tmp.write_tree(&[
            (FileMode::Tree, "filt", filt_tree),
            (FileMode::Regular, "foo", foo_blob),
            (FileMode::Tree, "subdir", subdir_tree),
        ]);
        let commit = tmp.write_commit(root_tree, vec![], "r4 commit\n");

        let mut w = WalkOpts::default();
        w.objects = true;
        w.filter_print_omitted = true;
        w.filter_spec = Some(ObjectFilter::TreeDepth(2));
        w.include = vec![commit];

        let state = traverse_objects(&tmp.odb, &w, &[commit], &[], None).unwrap();

        // Both `foo_blob` and `subdir_tree` were provisionally omitted under `filt/...`,
        // then emitted at their shallower paths (`foo` and `subdir`), and must NOT appear
        // in the final omitted list.
        let emitted_map: HashMap<ObjectId, Option<String>> =
            state.emitted.iter().cloned().collect();
        assert_eq!(emitted_map.get(&foo_blob), Some(&Some("foo".to_string())));
        assert_eq!(
            emitted_map.get(&subdir_tree),
            Some(&Some("subdir".to_string()))
        );
        assert!(!emitted_map.contains_key(&bar_blob));

        let final_omitted: Vec<ObjectId> = state
            .omitted_order
            .iter()
            .copied()
            .filter(|oid| !state.emitted_set.contains(oid))
            .collect();
        assert_eq!(final_omitted, vec![bar_blob]);

        // Reproduces `t6112.48` (`r5`): `combine:tree:2+blob:limit=3` with `--filter-print-omitted`.
        let short_root = tmp.write_blob(b"1\n");
        let long_root = tmp.write_blob(b"12345\n");
        let short_sub = tmp.write_blob(b"a\n");
        let long_sub = tmp.write_blob(b"abcde\n");
        let r5_sub = tmp.write_tree(&[
            (FileMode::Regular, "short-subdir", short_sub),
            (FileMode::Regular, "long-subdir", long_sub),
        ]);
        let r5_root = tmp.write_tree(&[
            (FileMode::Regular, "short-root", short_root),
            (FileMode::Regular, "long-root", long_root),
            (FileMode::Tree, "subdir", r5_sub),
        ]);
        let r5_commit = tmp.write_commit(r5_root, vec![], "r5 commit\n");

        let mut w5 = WalkOpts::default();
        w5.objects = true;
        w5.quiet = true;
        w5.filter_print_omitted = true;
        w5.filter_spec = Some(ObjectFilter::Combine(vec![
            ObjectFilter::TreeDepth(2),
            ObjectFilter::BlobLimit(3),
        ]));
        w5.include = vec![r5_commit];

        let state5 = traverse_objects(&tmp.odb, &w5, &[r5_commit], &[], None).unwrap();
        let omitted5: HashSet<ObjectId> = state5
            .omitted_order
            .iter()
            .copied()
            .filter(|oid| !state5.emitted_set.contains(oid))
            .collect();
        let expected5: HashSet<ObjectId> =
            [long_root, short_sub, long_sub].into_iter().collect();
        assert_eq!(omitted5, expected5);
    }

    #[test]
    fn disk_usage_cache_packed_and_loose_sizes() {
        let mut tmp = TempOdb::new();
        let b1 = tmp.write_blob(b"hello packed world\n");
        let b2 = tmp.write_blob(&vec![b'x'; 2048]);
        let t1 = tmp.write_tree(&[
            (FileMode::Regular, "a.txt", b1),
            (FileMode::Regular, "b.txt", b2),
        ]);
        let c1 = tmp.write_commit(t1, vec![], "packed commit\n");

        // 1. Loose objects: exact on-disk compressed loose file size.
        let loose_cache = DiskUsageCache::build(&tmp.odb);
        let mut expected_loose_sum = 0u64;
        for oid in [b1, b2, t1, c1] {
            let meta_len = fs::metadata(tmp.odb.loose().path_for(&oid)).unwrap().len();
            assert_eq!(loose_cache.disk_size(&tmp.odb, &oid), Some(meta_len));
            expected_loose_sum += meta_len;
        }

        // 2. Pack all 4 objects into a `.pack` + `.idx` v2 and remove loose copies.
        let pack_dir = tmp.dir.join("objects").join("pack");
        fs::create_dir_all(&pack_dir).unwrap();
        let mut pw = PackWriter::new(&pack_dir, PackWriterOptions::default());
        pw.add_from_odb(&tmp.odb, &[b1, b2, t1, c1]).unwrap();
        let res = pw.finish().unwrap();
        for oid in [b1, b2, t1, c1] {
            fs::remove_file(tmp.odb.loose().path_for(&oid)).unwrap();
        }

        // Add one loose commit + blob on top of the packed objects (mixed repo).
        let b3 = tmp.write_blob(b"fresh loose object\n");
        let t2 = tmp.write_tree(&[
            (FileMode::Regular, "a.txt", b1),
            (FileMode::Regular, "b.txt", b2),
            (FileMode::Regular, "c.txt", b3),
        ]);
        let c2 = tmp.write_commit(t2, vec![c1], "loose commit\n");
        tmp.reopen();

        let mixed_cache = DiskUsageCache::build(&tmp.odb);
        let pack_file_len = fs::metadata(&res.pack_path).unwrap().len();
        let packed_sum: u64 = [b1, b2, t1, c1]
            .iter()
            .map(|oid| mixed_cache.disk_size(&tmp.odb, oid).unwrap())
            .sum();
        // Sum of exact packed entry spans MUST equal pack payload bytes (excluding 12B header + 20B trailer).
        assert_eq!(packed_sum, pack_file_len - 12 - 20);
        // Packed sum is strictly smaller than raw uncompressed length of `b2` alone (2048B of 'x').
        assert!(packed_sum < 2048);
        assert!(expected_loose_sum > 0);

        let loose_extra: u64 = [b3, t2, c2]
            .iter()
            .map(|oid| {
                let meta_len = fs::metadata(tmp.odb.loose().path_for(oid)).unwrap().len();
                assert_eq!(mixed_cache.disk_size(&tmp.odb, oid), Some(meta_len));
                meta_len
            })
            .sum();

        // 3. Full `--objects --disk-usage` traversal equals packed_sum + loose_extra.
        let mut w = WalkOpts::default();
        w.objects = true;
        w.disk_usage = Some(false);
        w.include = vec![c2];
        let state = traverse_objects(&tmp.odb, &w, &[c2, c1], &[], None).unwrap();
        assert_eq!(state.total_du, packed_sum + loose_extra);
    }

    #[test]
    fn unexpected_object_types_rejected() {
        let tmp = TempOdb::new();
        let blob = tmp.write_blob(b"plain blob\n");
        let good_tree = tmp.write_tree(&[(FileMode::Regular, "f", blob)]);

        // 1. Tree containing a non-tree (blob) under FileMode::Tree fails with `is not a tree`.
        let broken_sub_tree = tmp.write_tree(&[(FileMode::Tree, "bad", blob)]);
        let mut w = WalkOpts::default();
        w.objects = true;
        w.include = vec![broken_sub_tree];
        let err = err_msg(
            traverse_objects(&tmp.odb, &w, &[], &[], None)
                .err()
                .expect("must reject blob referenced as tree"),
        );
        assert_eq!(err, format!("object {} is not a tree", blob));

        // 2. Tree containing a non-blob (tree) under FileMode::Regular:
        //    - Lone (`t6102.3`): succeeds (lazy `lookup_blob`).
        //    - Seen (`t6102.4`): fails with `object <tree> is not a blob`.
        let broken_blob_tree = tmp.write_tree(&[(FileMode::Regular, "bad", good_tree)]);
        let mut w_lone = WalkOpts::default();
        w_lone.objects = true;
        w_lone.include = vec![broken_blob_tree];
        assert!(traverse_objects(&tmp.odb, &w_lone, &[], &[], None).is_ok());

        let mut w_seen = WalkOpts::default();
        w_seen.objects = true;
        w_seen.include = vec![good_tree, broken_blob_tree];
        let err = err_msg(
            traverse_objects(&tmp.odb, &w_seen, &[], &[], None)
                .err()
                .expect("must reject seen tree referenced as blob"),
        );
        assert_eq!(err, format!("object {} is not a blob", good_tree));

        // 3. Commit whose root tree is a blob fails with `object <blob> is not a tree`.
        let broken_commit = tmp.write_commit(blob, vec![], "broken root tree\n");
        let mut w_commit = WalkOpts::default();
        w_commit.objects = true;
        w_commit.include = vec![broken_commit];
        let err = err_msg(
            traverse_objects(&tmp.odb, &w_commit, &[broken_commit], &[], None)
                .err()
                .expect("must reject commit with non-tree root"),
        );
        assert_eq!(err, format!("object {} is not a tree", blob));

        // 4. Tag claiming `type commit` pointing to a blob fails `validate_tag_tips`.
        let broken_tag = tmp.write_tag(blob, ObjectKind::Commit, "bad-tag", "bad\n");
        let err = err_msg(
            validate_tag_tips(&tmp.odb, &[broken_tag])
                .expect_err("must reject tag with mismatched target kind"),
        );
        assert_eq!(err, format!("object {} is not a commit", blob));

        // 5. `map_walk_error` translates non-commit parent errors cleanly.
        let mapped = err_msg(map_walk_error(rgit_revwalk_diff::Error::BadRevision(
            format!("expected commit {}, got blob", blob),
        )));
        assert_eq!(mapped, format!("object {} is not a commit", blob));
    }
}
