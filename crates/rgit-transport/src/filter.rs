//! Pure parsing and canonicalization of Git object filter specs (`--filter=<spec>`).
//!
//! This module is deliberately free of repository, filesystem, and process access. It can be
//! used by the wire protocol, the server's object walker, and the CLI without pulling in any
//! I/O. The public surface is intentionally small:
//!
//! - [`parse`] accepts any filter spec string and never fails.
//! - [`ObjectFilter::normalized`] returns the canonical wire/config spelling (sizes are decimal
//!   bytes, so `blob:limit=1k` becomes `blob:limit=1024`).
//! - [`ObjectFilter::omits_object`] answers the stateless predicate for a single object.
//! - [`ObjectFilter::omits_object_at_depth`] adds the traversal depth required by `tree:<n>`.
//!
//! Unknown or malformed specs are preserved verbatim and act as an unfiltered pass-through.
//! This is important for forward compatibility: a newer filter kind must not make an older
//! rgit reject the whole operation. Only the forms below are interpreted:
//!
//! - `blob:none`
//! - `blob:limit=<n>[k|kb|m|mb|g|gb]` (case-insensitive units, 1024-based)
//! - `tree:<depth>`
//! - `object:type=<blob|tree|commit|tag>`
//! - `combine:...` (explicitly opaque/pass-through here; composition belongs to the walker)

use rgit_object::ObjectKind;

/// A parsed `--filter=<spec>` value.
///
/// The original spelling is retained for pass-through specs, while recognized specs have a
/// canonical [`normalized`](Self::normalized) form. Equality compares both the raw text and the
/// interpretation so `blob:limit=1k` and `blob:limit=1024` remain distinguishable if inspected
/// via [`raw`](Self::raw), but produce identical filtering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectFilter {
    raw: String,
    kind: FilterKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum FilterKind {
    BlobNone,
    BlobLimit(u64),
    TreeDepth(u64),
    ObjectType(ObjectKind),
    PassThrough,
}

/// Parses a filter spec without failing; unknown specs become opaque pass-throughs.
pub fn parse(spec: &str) -> ObjectFilter {
    ObjectFilter {
        raw: spec.to_owned(),
        kind: parse_kind(spec),
    }
}

impl ObjectFilter {
    /// Parses a filter spec without failing; unknown specs become opaque pass-throughs.
    pub fn parse(spec: &str) -> Self {
        parse(spec)
    }

    /// The exact spec string supplied by the caller.
    pub fn raw(&self) -> &str {
        &self.raw
    }

    /// Canonical spelling for the wire, config, and trace output.
    pub fn normalized(&self) -> String {
        match &self.kind {
            FilterKind::BlobNone => "blob:none".to_owned(),
            FilterKind::BlobLimit(limit) => format!("blob:limit={limit}"),
            FilterKind::TreeDepth(depth) => format!("tree:{depth}"),
            FilterKind::ObjectType(kind) => format!("object:type={}", kind.as_str()),
            FilterKind::PassThrough => self.raw.clone(),
        }
    }

    /// True when this spec is preserved verbatim and filters nothing.
    pub fn is_pass_through(&self) -> bool {
        matches!(self.kind, FilterKind::PassThrough)
    }

    /// The configured `tree:<depth>` value, if this is a depth filter.
    pub fn tree_depth(&self) -> Option<u64> {
        match self.kind {
            FilterKind::TreeDepth(depth) => Some(depth),
            _ => None,
        }
    }

    /// The configured `blob:limit=<bytes>` value, if this is a blob-size filter.
    pub fn blob_limit(&self) -> Option<u64> {
        match self.kind {
            FilterKind::BlobLimit(limit) => Some(limit),
            _ => None,
        }
    }

    /// The requested object type for `object:type=<t>`, if any.
    pub fn object_type(&self) -> Option<ObjectKind> {
        match self.kind {
            FilterKind::ObjectType(kind) => Some(kind),
            _ => None,
        }
    }

    /// True when the object should be omitted from the transferred object set.
    ///
    /// `data` is the uncompressed object payload (the same bytes whose length appears in the
    /// object header), which is all `blob:none`, `blob:limit`, and `object:type` need.
    ///
    /// `tree:<depth>` is path/depth-dependent and therefore cannot be decided from an object
    /// alone; use [`omits_object_at_depth`](Self::omits_object_at_depth) while walking trees.
    /// Calling this method for a depth filter returns `false` rather than guessing a depth.
    pub fn omits_object(&self, kind: ObjectKind, data: &[u8]) -> bool {
        match &self.kind {
            FilterKind::BlobNone => kind == ObjectKind::Blob,
            FilterKind::BlobLimit(limit) => kind == ObjectKind::Blob && data.len() as u64 >= *limit,
            FilterKind::TreeDepth(_) => false,
            FilterKind::ObjectType(requested) => kind != *requested,
            FilterKind::PassThrough => false,
        }
    }

    /// Depth-aware form of [`omits_object`](Self::omits_object).
    ///
    /// Root trees live at depth `0`; their direct entries at depth `1`, and so on. Git's
    /// `tree:<n>` keeps trees/blobs with `depth < n` and omits them once `depth >= n`;
    /// commits and tags are never omitted by this filter. Non-depth filters ignore `depth`.
    pub fn omits_object_at_depth(&self, kind: ObjectKind, data: &[u8], depth: u64) -> bool {
        match &self.kind {
            FilterKind::TreeDepth(max_depth) => {
                matches!(kind, ObjectKind::Blob | ObjectKind::Tree) && depth >= *max_depth
            }
            _ => self.omits_object(kind, data),
        }
    }
}

fn parse_kind(spec: &str) -> FilterKind {
    if spec == "blob:none" {
        return FilterKind::BlobNone;
    }
    if let Some(value) = spec.strip_prefix("blob:limit=") {
        return match parse_size(value) {
            Some(limit) => FilterKind::BlobLimit(limit),
            None => FilterKind::PassThrough,
        };
    }
    if let Some(value) = spec.strip_prefix("tree:") {
        return match parse_depth(value) {
            Some(depth) => FilterKind::TreeDepth(depth),
            None => FilterKind::PassThrough,
        };
    }
    if let Some(value) = spec.strip_prefix("object:type=") {
        return match ObjectKind::from_name(value) {
            Ok(kind) => FilterKind::ObjectType(kind),
            Err(_) => FilterKind::PassThrough,
        };
    }
    // `combine:` and every unrecognized spec stay opaque. Composing filters requires the
    // walker's traversal state, not a single-object predicate.
    FilterKind::PassThrough
}

/// Parses a byte size with optional 1024-based unit (`k`, `kb`, `m`, `mb`, `g`, `gb`,
/// case-insensitive). Returns `None` for malformed or overflowing values.
fn parse_size(text: &str) -> Option<u64> {
    let bytes = text.as_bytes();
    let mut digits_end = 0;
    while digits_end < bytes.len() && bytes[digits_end].is_ascii_digit() {
        digits_end += 1;
    }
    if digits_end == 0 {
        return None;
    }

    let value = text[..digits_end].parse::<u64>().ok()?;
    let unit = text[digits_end..].to_ascii_lowercase();
    let factor = match unit.as_str() {
        "" => 1,
        "k" | "kb" => 1024,
        "m" | "mb" => 1024 * 1024,
        "g" | "gb" => 1024 * 1024 * 1024,
        _ => return None,
    };
    value.checked_mul(factor)
}

/// Parses the non-negative decimal depth of `tree:<n>`. Leading zeroes are accepted and
/// normalized by [`ObjectFilter::normalized`].
fn parse_depth(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_limit_units_normalize_to_decimal_bytes() {
        assert_eq!(parse("blob:limit=1k").normalized(), "blob:limit=1024");
        assert_eq!(parse("blob:limit=1kb").normalized(), "blob:limit=1024");
        assert_eq!(parse("blob:limit=1K").normalized(), "blob:limit=1024");
        assert_eq!(parse("blob:limit=1KB").normalized(), "blob:limit=1024");
        assert_eq!(parse("blob:limit=1m").normalized(), "blob:limit=1048576");
        assert_eq!(parse("blob:limit=1mb").normalized(), "blob:limit=1048576");
        assert_eq!(parse("blob:limit=1M").normalized(), "blob:limit=1048576");
        assert_eq!(parse("blob:limit=1g").normalized(), "blob:limit=1073741824");
        assert_eq!(
            parse("blob:limit=1gb").normalized(),
            "blob:limit=1073741824"
        );
        assert_eq!(parse("blob:limit=1G").normalized(), "blob:limit=1073741824");
        assert_eq!(parse("blob:limit=1024").normalized(), "blob:limit=1024");
        assert_eq!(parse("blob:limit=01k").normalized(), "blob:limit=1024");
        assert_eq!(parse("blob:limit=0").normalized(), "blob:limit=0");
        assert_eq!(parse("blob:limit=1k").raw(), "blob:limit=1k");
        assert_eq!(parse("blob:limit=1k").blob_limit(), Some(1024));
    }

    #[test]
    fn known_specs_round_trip() {
        for spec in [
            "blob:none",
            "blob:limit=0",
            "blob:limit=1024",
            "tree:0",
            "tree:1",
            "tree:42",
            "object:type=blob",
            "object:type=tree",
            "object:type=commit",
            "object:type=tag",
        ] {
            let filter = parse(spec);
            assert!(!filter.is_pass_through(), "should be recognized: {spec}");
            assert_eq!(filter.normalized(), spec, "round-trip {spec}");
            assert_eq!(ObjectFilter::parse(spec), filter);
        }
        assert_eq!(parse("tree:01").normalized(), "tree:1");
        assert_eq!(parse("tree:01").tree_depth(), Some(1));
    }

    #[test]
    fn unknown_and_malformed_specs_pass_through_without_filtering() {
        for spec in [
            "",
            "wibble",
            "sparse:oid=HEAD",
            "combine:blob:none+tree:0",
            "combine:",
            "blob:none:extra",
            "blob:limit=",
            "blob:limit=abc",
            "blob:limit=1kb2",
            "blob:limit=18446744073709551616",
            "blob:limit=999999999999999999999999k",
            "tree:",
            "tree:-1",
            "tree:1k",
            "tree:18446744073709551616",
            "object:type=Blob",
            "object:type=nope",
        ] {
            let filter = parse(spec);
            assert!(filter.is_pass_through(), "should pass through: {spec:?}");
            assert_eq!(filter.normalized(), spec, "verbatim: {spec:?}");
            assert_eq!(filter.raw(), spec);
            for kind in [
                ObjectKind::Blob,
                ObjectKind::Tree,
                ObjectKind::Commit,
                ObjectKind::Tag,
            ] {
                assert!(
                    !filter.omits_object(kind, b"payload"),
                    "pass-through must not omit {kind}: {spec:?}"
                );
                assert!(
                    !filter.omits_object_at_depth(kind, b"payload", 99),
                    "pass-through must not omit {kind} at depth: {spec:?}"
                );
            }
        }
    }

    #[test]
    fn blob_none_omits_blobs_only() {
        let filter = parse("blob:none");
        assert!(filter.omits_object(ObjectKind::Blob, b""));
        assert!(filter.omits_object(ObjectKind::Blob, b"some content"));
        assert!(!filter.omits_object(ObjectKind::Tree, b""));
        assert!(!filter.omits_object(ObjectKind::Commit, b""));
        assert!(!filter.omits_object(ObjectKind::Tag, b""));
    }

    #[test]
    fn blob_limit_boundary_is_inclusive() {
        let limit_1000 = parse("blob:limit=1000");
        assert!(!limit_1000.omits_object(ObjectKind::Blob, &[0u8; 999]));
        assert!(limit_1000.omits_object(ObjectKind::Blob, &[0u8; 1000]));
        assert!(limit_1000.omits_object(ObjectKind::Blob, &[0u8; 1001]));

        let limit_1001 = parse("blob:limit=1001");
        assert!(!limit_1001.omits_object(ObjectKind::Blob, &[0u8; 1000]));
        assert!(!limit_1001.omits_object(ObjectKind::Blob, &[0u8; 1001 - 1]));
        assert!(limit_1001.omits_object(ObjectKind::Blob, &[0u8; 1001]));

        // The limit only ever applies to blobs.
        assert!(!limit_1001.omits_object(ObjectKind::Tree, &[0u8; 4096]));
        assert!(!limit_1001.omits_object(ObjectKind::Commit, &[0u8; 4096]));
        assert!(!limit_1001.omits_object(ObjectKind::Tag, &[0u8; 4096]));

        let limit_0 = parse("blob:limit=0");
        assert!(limit_0.omits_object(ObjectKind::Blob, b""));
        assert!(limit_0.omits_object(ObjectKind::Blob, b"x"));
    }

    #[test]
    fn blob_limit_from_unit_is_applied_as_bytes() {
        let filter = parse("blob:limit=1k");
        assert_eq!(filter.blob_limit(), Some(1024));
        assert!(!filter.omits_object(ObjectKind::Blob, &[0u8; 1023]));
        assert!(filter.omits_object(ObjectKind::Blob, &[0u8; 1024]));
    }

    #[test]
    fn object_type_omits_everything_not_of_that_type() {
        let blob = parse("object:type=blob");
        assert!(!blob.omits_object(ObjectKind::Blob, b""));
        assert!(blob.omits_object(ObjectKind::Tree, b""));
        assert!(blob.omits_object(ObjectKind::Commit, b""));
        assert!(blob.omits_object(ObjectKind::Tag, b""));
        assert_eq!(blob.object_type(), Some(ObjectKind::Blob));

        let commit = parse("object:type=commit");
        assert!(!commit.omits_object(ObjectKind::Commit, b""));
        assert!(commit.omits_object(ObjectKind::Blob, b""));
        assert!(commit.omits_object(ObjectKind::Tree, b""));
        assert!(commit.omits_object(ObjectKind::Tag, b""));
        assert_eq!(commit.object_type(), Some(ObjectKind::Commit));
    }

    #[test]
    fn tree_depth_requires_traversal_depth() {
        let filter = parse("tree:2");
        assert_eq!(filter.tree_depth(), Some(2));
        // A depth filter cannot decide from the object alone; callers must pass a depth.
        assert!(!filter.omits_object(ObjectKind::Blob, b"x"));
        assert!(!filter.omits_object(ObjectKind::Tree, b"x"));

        // depth < n is kept, depth >= n is omitted (root tree is depth 0).
        assert!(!filter.omits_object_at_depth(ObjectKind::Tree, b"", 0));
        assert!(!filter.omits_object_at_depth(ObjectKind::Tree, b"", 1));
        assert!(filter.omits_object_at_depth(ObjectKind::Tree, b"", 2));
        assert!(filter.omits_object_at_depth(ObjectKind::Blob, b"x", 2));
        assert!(filter.omits_object_at_depth(ObjectKind::Blob, b"x", 99));

        // Commits and tags are never omitted by tree depth.
        assert!(!filter.omits_object_at_depth(ObjectKind::Commit, b"", 99));
        assert!(!filter.omits_object_at_depth(ObjectKind::Tag, b"", 99));

        let tree_zero = parse("tree:0");
        assert!(tree_zero.omits_object_at_depth(ObjectKind::Tree, b"", 0));
        assert!(tree_zero.omits_object_at_depth(ObjectKind::Blob, b"x", 0));
        assert!(!tree_zero.omits_object_at_depth(ObjectKind::Commit, b"", 0));
    }

    #[test]
    fn non_depth_filters_ignore_depth_argument() {
        assert!(parse("blob:none").omits_object_at_depth(ObjectKind::Blob, b"x", 7));
        assert!(!parse("blob:none").omits_object_at_depth(ObjectKind::Tree, b"", 7));
        assert!(parse("blob:limit=3").omits_object_at_depth(ObjectKind::Blob, b"abc", 0));
        assert!(parse("object:type=tree").omits_object_at_depth(ObjectKind::Blob, b"x", 0));
    }
}
