//! Subtree merge strategy (`-s subtree`, `-Xsubtree`, `-Xsubtree=<prefix>`).
//!
//! Implements upstream Git `match-trees.c` tree similarity scoring (`score_trees`),
//! automatic subtree prefix discovery (`shift_tree`), explicit prefix shifting
//! (`shift_tree_by`), and O(depth) tree splicing (`splice_tree`).
//!
//! Designed as a standalone, reusable deep module consumed by `cmd/merge_ort.rs`,
//! `cmd/merge.rs`, and `cmd/sequencer.rs` (`git rebase -s subtree` / `-Xsubtree=<dir>`).

use std::cmp::Ordering;

use rgit_object::{compare_tree_names, FileMode, ObjectId, ObjectKind, Tree, TreeEntry};
use rgit_odb_pack::Odb;

use crate::cli_util::CliError;
use crate::cmd::merge::empty_tree_oid;

/// Subtree shifting policy derived from `-s subtree` and `-Xsubtree[=<prefix>]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum SubtreeOption {
    /// No subtree shifting (standard merge).
    #[default]
    None,
    /// Auto-detect best matching subtree prefix via `score_trees` (`-s subtree` or `-Xsubtree`).
    Auto,
    /// Shift explicitly using the normalized (no trailing `/`) subdirectory prefix (`-Xsubtree=<dir>`).
    Explicit(String),
}

impl SubtreeOption {
    /// Derives the default subtree policy from a merge strategy name (`"subtree"` -> `Auto`).
    pub(crate) fn from_strategy_name(strategy: &str) -> Self {
        if strategy == "subtree" {
            SubtreeOption::Auto
        } else {
            SubtreeOption::None
        }
    }

    /// Parses `-Xsubtree` or `-Xsubtree=<prefix>` into this option (last-wins).
    ///
    /// Returns `Ok(true)` if `opt` was consumed as a subtree option, `Ok(false)` otherwise.
    pub(crate) fn apply_strategy_option(&mut self, opt: &str) -> bool {
        if opt == "subtree" {
            *self = SubtreeOption::Auto;
            return true;
        }
        if let Some(raw) = opt.strip_prefix("subtree=") {
            let trimmed = normalize_subtree_prefix(raw);
            if trimmed.is_empty() {
                *self = SubtreeOption::Auto;
            } else {
                *self = SubtreeOption::Explicit(trimmed.to_string());
            }
            return true;
        }
        false
    }

    /// Returns `true` when subtree shifting is active (`Auto` or `Explicit`).
    pub(crate) fn is_enabled(&self) -> bool {
        !matches!(self, SubtreeOption::None)
    }
}

/// Normalizes a `-Xsubtree=<prefix>` value by stripping trailing `/` separators.
pub(crate) fn normalize_subtree_prefix(raw: &str) -> &str {
    raw.trim_end_matches('/')
}

fn read_tree_obj(odb: &Odb, oid: &ObjectId) -> Result<Tree, CliError> {
    match odb.read(oid)? {
        Some(obj) => {
            if obj.kind() != ObjectKind::Tree {
                return Err(CliError::fatal(format!("object {} is not a tree", oid)));
            }
            Ok(Tree::parse(obj.data())?)
        }
        None if *oid == empty_tree_oid() => Ok(Tree::new()),
        None => Err(CliError::fatal(format!("missing tree object {}", oid))),
    }
}

fn score_missing(mode: FileMode) -> i64 {
    if mode == FileMode::Tree {
        -5
    } else {
        -10
    }
}

fn score_differs(mode1: FileMode, mode2: FileMode) -> i64 {
    let dir1 = mode1 == FileMode::Tree;
    let dir2 = mode2 == FileMode::Tree;
    if dir1 != dir2 {
        -100
    } else {
        -5
    }
}

fn score_matches(mode1: FileMode, mode2: FileMode) -> i64 {
    let dir1 = mode1 == FileMode::Tree;
    let dir2 = mode2 == FileMode::Tree;
    if dir1 != dir2 {
        -100
    } else if dir1 || mode1 != mode2 {
        5
    } else {
        10
    }
}

/// Computes upstream Git `match-trees.c::score_trees` single-level similarity score between
/// `tree1` and `tree2`. Higher scores indicate stronger structural and content similarity.
pub(crate) fn score_trees(
    odb: &Odb,
    tree1: &ObjectId,
    tree2: &ObjectId,
) -> Result<i64, CliError> {
    let t1 = read_tree_obj(odb, tree1)?;
    let t2 = read_tree_obj(odb, tree2)?;
    let e1 = t1.entries();
    let e2 = t2.entries();

    let mut i = 0usize;
    let mut j = 0usize;
    let mut score: i64 = 0;

    while i < e1.len() || j < e2.len() {
        let cmp = match (e1.get(i), e2.get(j)) {
            (Some(a), Some(b)) => compare_tree_names(
                a.name(),
                a.mode() == FileMode::Tree,
                b.name(),
                b.mode() == FileMode::Tree,
            ),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => break,
        };

        match cmp {
            Ordering::Less => {
                score += score_missing(e1[i].mode());
                i += 1;
            }
            Ordering::Greater => {
                score += score_missing(e2[j].mode());
                j += 1;
            }
            Ordering::Equal => {
                if e1[i].id() == e2[j].id() {
                    score += score_matches(e1[i].mode(), e2[j].mode());
                } else {
                    score += score_differs(e1[i].mode(), e2[j].mode());
                }
                i += 1;
                j += 1;
            }
        }
    }

    Ok(score)
}

/// Looks up the subtree OID at `prefix` (slash-separated) inside `root_tree`.
///
/// Returns `Ok(Some(oid))` if every path component exists and the final entry is a `Tree`,
/// or `Ok(None)` if any component is missing or is not a tree.
pub(crate) fn lookup_subtree(
    odb: &Odb,
    root_tree: &ObjectId,
    prefix: &str,
) -> Result<Option<ObjectId>, CliError> {
    let trimmed = normalize_subtree_prefix(prefix);
    if trimmed.is_empty() {
        return Ok(Some(*root_tree));
    }

    let mut cur = *root_tree;
    for comp in trimmed.split('/').filter(|c| !c.is_empty()) {
        let tree = read_tree_obj(odb, &cur)?;
        let Some(entry) = tree.entries().iter().find(|e| e.name() == comp.as_bytes()) else {
            return Ok(None);
        };
        if entry.mode() != FileMode::Tree {
            return Ok(None);
        }
        cur = *entry.id();
    }
    Ok(Some(cur))
}

/// Replaces the subtree at `prefix` inside `base_tree` with `sub_tree` in O(depth) ODB writes.
///
/// If `sub_tree` is the empty tree OID, removes the `prefix` entry and prunes any ancestor
/// trees that become empty so canonical Git tree invariants (`git fsck`) are preserved.
pub(crate) fn splice_tree(
    odb: &Odb,
    base_tree: &ObjectId,
    prefix: &str,
    sub_tree: &ObjectId,
) -> Result<ObjectId, CliError> {
    let comps: Vec<&[u8]> = normalize_subtree_prefix(prefix)
        .split('/')
        .filter(|c| !c.is_empty())
        .map(str::as_bytes)
        .collect();
    if comps.is_empty() {
        return Ok(*sub_tree);
    }

    let empty_oid = empty_tree_oid();
    splice_tree_rec(odb, base_tree, &comps, sub_tree, &empty_oid)
}

fn splice_tree_rec(
    odb: &Odb,
    cur_tree_oid: &ObjectId,
    comps: &[&[u8]],
    replacement: &ObjectId,
    empty_oid: &ObjectId,
) -> Result<ObjectId, CliError> {
    let tree = read_tree_obj(odb, cur_tree_oid)?;
    let target_name = comps[0];

    let new_child_oid = if comps.len() == 1 {
        *replacement
    } else {
        let existing_child = tree
            .entries()
            .iter()
            .find(|e| e.name() == target_name && e.mode() == FileMode::Tree)
            .map(|e| *e.id())
            .unwrap_or(*empty_oid);
        splice_tree_rec(odb, &existing_child, &comps[1..], replacement, empty_oid)?
    };

    let mut new_entries: Vec<TreeEntry> = tree
        .entries()
        .iter()
        .filter(|e| e.name() != target_name)
        .cloned()
        .collect();

    if new_child_oid != *empty_oid {
        new_entries.push(TreeEntry::new(
            FileMode::Tree,
            target_name.to_vec(),
            new_child_oid,
        ));
    }

    if new_entries.is_empty() {
        return Ok(*empty_oid);
    }

    new_entries.sort_by(|a, b| {
        compare_tree_names(
            a.name(),
            a.mode() == FileMode::Tree,
            b.name(),
            b.mode() == FileMode::Tree,
        )
    });

    let mut out_tree = Tree::new();
    for entry in new_entries {
        out_tree.insert(entry);
    }
    Ok(odb.write(ObjectKind::Tree, &out_tree.serialize())?)
}

/// Searches all subtrees of `tree1` (up to `depth_limit`; `0` = unlimited) for the subtree
/// achieving the strictly highest `score_trees(sub_of_tree1, tree2)` compared to root-to-root.
///
/// Returns `(best_score, best_prefix)` where `best_prefix == ""` means root-to-root won.
fn find_best_subtree_match(
    odb: &Odb,
    tree1: &ObjectId,
    tree2: &ObjectId,
    depth_limit: usize,
) -> Result<(i64, String), CliError> {
    let mut best_score = score_trees(odb, tree1, tree2)?;
    let mut best_prefix = String::new();

    fn walk(
        odb: &Odb,
        cur_tree: &ObjectId,
        target_tree: &ObjectId,
        prefix: &str,
        depth: usize,
        depth_limit: usize,
        best_score: &mut i64,
        best_prefix: &mut String,
    ) -> Result<(), CliError> {
        if depth_limit > 0 && depth >= depth_limit {
            return Ok(());
        }
        let tree = read_tree_obj(odb, cur_tree)?;
        for entry in tree.entries() {
            if entry.mode() != FileMode::Tree {
                continue;
            }
            let name = String::from_utf8_lossy(entry.name());
            let next_prefix = if prefix.is_empty() {
                name.into_owned()
            } else {
                format!("{}/{}", prefix, name)
            };
            let score = score_trees(odb, entry.id(), target_tree)?;
            if score > *best_score {
                *best_score = score;
                *best_prefix = next_prefix.clone();
            }
            walk(
                odb,
                entry.id(),
                target_tree,
                &next_prefix,
                depth + 1,
                depth_limit,
                best_score,
                best_prefix,
            )?;
        }
        Ok(())
    }

    walk(
        odb,
        tree1,
        tree2,
        "",
        0,
        depth_limit,
        &mut best_score,
        &mut best_prefix,
    )?;

    Ok((best_score, best_prefix))
}

/// Result of `shift_tree_detailed`: shifted tree OID plus optional prefix added to `hash2`.
struct AutoShiftOutcome {
    shifted: ObjectId,
    added_prefix: Option<String>,
}

fn shift_tree_detailed(
    odb: &Odb,
    hash1: &ObjectId,
    hash2: &ObjectId,
    depth_limit: usize,
) -> Result<AutoShiftOutcome, CliError> {
    let (add_score, add_prefix) = find_best_subtree_match(odb, hash1, hash2, depth_limit)?;
    let (del_score, del_prefix) = find_best_subtree_match(odb, hash2, hash1, depth_limit)?;

    if add_prefix.is_empty() && del_prefix.is_empty() {
        return Ok(AutoShiftOutcome {
            shifted: *hash2,
            added_prefix: None,
        });
    }

    if !del_prefix.is_empty() && del_score > add_score {
        let unwrapped = lookup_subtree(odb, hash2, &del_prefix)?.unwrap_or(*hash2);
        return Ok(AutoShiftOutcome {
            shifted: unwrapped,
            added_prefix: None,
        });
    }

    let spliced = splice_tree(odb, hash1, &add_prefix, hash2)?;
    Ok(AutoShiftOutcome {
        shifted: spliced,
        added_prefix: Some(add_prefix),
    })
}

/// Shifts `hash2` to match `hash1`'s directory structure automatically (`-s subtree` / `-Xsubtree`),
/// implementing upstream Git `match-trees.c::shift_tree`.
pub(crate) fn shift_tree(
    odb: &Odb,
    hash1: &ObjectId,
    hash2: &ObjectId,
    depth_limit: usize,
) -> Result<ObjectId, CliError> {
    Ok(shift_tree_detailed(odb, hash1, hash2, depth_limit)?.shifted)
}

/// Shifts `hash2` relative to `hash1` using an explicit `prefix` (`-Xsubtree=<prefix>`),
/// implementing upstream Git `match-trees.c::shift_tree_by`:
/// - `hash1` has `prefix` and `hash2` does not -> splice `hash2` into `hash1` at `prefix`.
/// - `hash2` has `prefix` and `hash1` does not -> unwrap `hash2` to `hash2:prefix`.
/// - Both have `prefix` or neither has `prefix` -> return `hash2` unchanged.
pub(crate) fn shift_tree_by(
    odb: &Odb,
    hash1: &ObjectId,
    hash2: &ObjectId,
    prefix: &str,
) -> Result<ObjectId, CliError> {
    let trimmed = normalize_subtree_prefix(prefix);
    if trimmed.is_empty() {
        return Ok(*hash2);
    }

    let sub1 = lookup_subtree(odb, hash1, trimmed)?;
    let sub2 = lookup_subtree(odb, hash2, trimmed)?;

    match (sub1, sub2) {
        (Some(_), None) => splice_tree(odb, hash1, trimmed, hash2),
        (None, Some(sub2_oid)) => Ok(sub2_oid),
        _ => Ok(*hash2),
    }
}

/// Shifts a single tree (`other_tree`) relative to `ours_tree` according to `opt`.
pub(crate) fn shift_tree_object(
    odb: &Odb,
    ours_tree: &ObjectId,
    other_tree: &ObjectId,
    opt: &SubtreeOption,
) -> Result<ObjectId, CliError> {
    match opt {
        SubtreeOption::None => Ok(*other_tree),
        SubtreeOption::Auto => shift_tree(odb, ours_tree, other_tree, 0),
        SubtreeOption::Explicit(prefix) => shift_tree_by(odb, ours_tree, other_tree, prefix),
    }
}

/// Shifts `(base_tree, theirs_tree)` relative to `ours_tree` for a 3-way merge or rebase pick.
///
/// Returns `(shifted_base_tree, shifted_theirs_tree)`. When `opt == SubtreeOption::None`,
/// returns `(base_tree.copied(), *theirs_tree)` without touching the ODB.
pub(crate) fn shift_trees_for_subtree(
    odb: &Odb,
    base_tree: Option<&ObjectId>,
    ours_tree: &ObjectId,
    theirs_tree: &ObjectId,
    opt: &SubtreeOption,
) -> Result<(Option<ObjectId>, ObjectId), CliError> {
    match opt {
        SubtreeOption::None => Ok((base_tree.copied(), *theirs_tree)),
        SubtreeOption::Auto => {
            let empty = empty_tree_oid();
            let theirs_out = shift_tree_detailed(odb, ours_tree, theirs_tree, 0)?;
            let shifted_base = match base_tree {
                Some(bt) => {
                    let shifted = shift_tree(odb, ours_tree, bt, 0)?;
                    if shifted == empty {
                        None
                    } else {
                        Some(shifted)
                    }
                }
                None => match theirs_out.added_prefix {
                    Some(ref pfx) => {
                        let pruned = splice_tree(odb, ours_tree, pfx, &empty)?;
                        if pruned == empty {
                            None
                        } else {
                            Some(pruned)
                        }
                    }
                    None => None,
                },
            };
            if theirs_out.shifted == empty && odb.read(&empty)?.is_none() {
                odb.write(ObjectKind::Tree, &[])?;
            }
            Ok((shifted_base, theirs_out.shifted))
        }
        SubtreeOption::Explicit(prefix) => {
            let empty = empty_tree_oid();
            let shifted_theirs = shift_tree_by(odb, ours_tree, theirs_tree, prefix)?;
            let shifted_base = match base_tree {
                Some(bt) => {
                    let shifted = shift_tree_by(odb, ours_tree, bt, prefix)?;
                    if shifted == empty {
                        None
                    } else {
                        Some(shifted)
                    }
                }
                None => {
                    if lookup_subtree(odb, ours_tree, prefix)?.is_some() {
                        let pruned = splice_tree(odb, ours_tree, prefix, &empty)?;
                        if pruned == empty {
                            None
                        } else {
                            Some(pruned)
                        }
                    } else {
                        None
                    }
                }
            };
            if shifted_theirs == empty && odb.read(&empty)?.is_none() {
                odb.write(ObjectKind::Tree, &[])?;
            }
            Ok((shifted_base, shifted_theirs))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    use super::*;
    use crate::cmd::merge::{flatten_tree_leaves, write_tree_from_leaves};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_odb() -> (PathBuf, Odb) {
        let id = TMP_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit-merge-subtree-test-{}-{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        let objects = dir.join("objects");
        fs::create_dir_all(&objects).unwrap();
        let odb = Odb::open(&objects).unwrap();
        (dir, odb)
    }

    fn mk_tree(odb: &Odb, files: &[(&str, &str)]) -> ObjectId {
        let mut leaves: BTreeMap<Vec<u8>, (FileMode, ObjectId)> = BTreeMap::new();
        for (path, content) in files {
            let oid = odb.write(ObjectKind::Blob, content.as_bytes()).unwrap();
            leaves.insert(path.as_bytes().to_vec(), (FileMode::Regular, oid));
        }
        write_tree_from_leaves(odb, &leaves).unwrap()
    }

    #[test]
    fn subtree_option_parsing_and_normalization() {
        assert_eq!(
            SubtreeOption::from_strategy_name("subtree"),
            SubtreeOption::Auto
        );
        assert_eq!(
            SubtreeOption::from_strategy_name("ort"),
            SubtreeOption::None
        );

        let mut opt = SubtreeOption::None;
        assert!(opt.apply_strategy_option("subtree"));
        assert_eq!(opt, SubtreeOption::Auto);

        assert!(opt.apply_strategy_option("subtree=git-gui2///"));
        assert_eq!(opt, SubtreeOption::Explicit("git-gui2".to_string()));

        assert!(opt.apply_strategy_option("subtree=a/b/"));
        assert_eq!(opt, SubtreeOption::Explicit("a/b".to_string()));

        assert!(opt.apply_strategy_option("subtree="));
        assert_eq!(opt, SubtreeOption::Auto);

        assert!(!opt.apply_strategy_option("subtree-invalid"));
        assert!(!opt.apply_strategy_option("ours"));
    }

    #[test]
    fn score_trees_and_auto_shift_detects_prefix_or_falls_back_to_root() {
        let (dir, odb) = temp_odb();

        // 1. No shift needed when both trees live at root (`t6409` #2).
        let t_ours = mk_tree(&odb, &[("hello", "mundo\n1\n")]);
        let t_theirs = mk_tree(&odb, &[("hello", "1\nworld\n")]);
        assert_eq!(shift_tree(&odb, &t_ours, &t_theirs, 0).unwrap(), t_theirs);

        // 2. Auto-detect `dir/` subtree (`t6409` #6).
        let super_ours = mk_tree(&odb, &[("hello", "hi\n"), ("dir/foo.t", "foo\n")]);
        let sub_base = mk_tree(&odb, &[("foo.t", "foo\n")]);
        let sub_theirs = mk_tree(&odb, &[("foo.t", "foo\n"), ("bar.t", "bar\n")]);

        let (shifted_base, shifted_theirs) = shift_trees_for_subtree(
            &odb,
            Some(&sub_base),
            &super_ours,
            &sub_theirs,
            &SubtreeOption::Auto,
        )
        .unwrap();

        let sb_leaves = flatten_tree_leaves(&odb, &shifted_base.unwrap()).unwrap();
        assert!(sb_leaves.contains_key(b"hello".as_slice()));
        assert!(sb_leaves.contains_key(b"dir/foo.t".as_slice()));
        assert!(!sb_leaves.contains_key(b"foo.t".as_slice()));

        let st_leaves = flatten_tree_leaves(&odb, &shifted_theirs).unwrap();
        assert!(st_leaves.contains_key(b"hello".as_slice()));
        assert!(st_leaves.contains_key(b"dir/foo.t".as_slice()));
        assert!(st_leaves.contains_key(b"dir/bar.t".as_slice()));
        assert!(!st_leaves.contains_key(b"bar.t".as_slice()));

        // 3. Auto-detect modified single file inside `git-gui/` (`t6409` #9).
        let git_ours = mk_tree(
            &odb,
            &[("git.c", "git\n"), ("git-gui/git-gui.sh", "git-gui\n")],
        );
        let gui_theirs = mk_tree(&odb, &[("git-gui.sh", "git-gui2\n")]);
        let shifted = shift_tree(&odb, &git_ours, &gui_theirs, 0).unwrap();
        let leaves = flatten_tree_leaves(&odb, &shifted).unwrap();
        let expected_o3 = odb.write(ObjectKind::Blob, b"git-gui2\n").unwrap();
        assert_eq!(leaves.get(b"git-gui/git-gui.sh".as_slice()).unwrap().1, expected_o3);
        assert!(leaves.contains_key(b"git.c".as_slice()));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_shift_tree_by_disambiguates_and_unwraps_and_prunes_empty() {
        let (dir, odb) = temp_odb();

        // Ambiguous two subtrees (`git-gui/` and `git-gui2/`, `t6409` #11 & #12).
        let ours = mk_tree(
            &odb,
            &[
                ("git.c", "git\n"),
                ("git-gui/git-gui.sh", "git-gui\n"),
                ("git-gui2/git-gui.sh", "git-gui\n"),
            ],
        );
        let theirs = mk_tree(&odb, &[("git-gui.sh", "git-gui2\n")]);
        let o1 = odb.write(ObjectKind::Blob, b"git-gui\n").unwrap();
        let o3 = odb.write(ObjectKind::Blob, b"git-gui2\n").unwrap();

        let shifted2 = shift_tree_by(&odb, &ours, &theirs, "git-gui2/").unwrap();
        let l2 = flatten_tree_leaves(&odb, &shifted2).unwrap();
        assert_eq!(l2.get(b"git-gui/git-gui.sh".as_slice()).unwrap().1, o1);
        assert_eq!(l2.get(b"git-gui2/git-gui.sh".as_slice()).unwrap().1, o3);

        // Reverse direction (unwrap `ours` at root, `theirs` has `git-gui2/`).
        let unwrapped = shift_tree_by(&odb, &theirs, &shifted2, "git-gui2").unwrap();
        let lu = flatten_tree_leaves(&odb, &unwrapped).unwrap();
        assert_eq!(lu.len(), 1);
        assert_eq!(lu.get(b"git-gui.sh".as_slice()).unwrap().1, o3);

        // Splicing empty tree prunes `git-gui2/` cleanly without writing empty tree entries.
        let empty = empty_tree_oid();
        let pruned = splice_tree(&odb, &ours, "git-gui2", &empty).unwrap();
        let lp = flatten_tree_leaves(&odb, &pruned).unwrap();
        assert!(lp.contains_key(b"git.c".as_slice()));
        assert!(lp.contains_key(b"git-gui/git-gui.sh".as_slice()));
        assert!(!lp.contains_key(b"git-gui2/git-gui.sh".as_slice()));
        assert!(lookup_subtree(&odb, &pruned, "git-gui2").unwrap().is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unmaterialized_empty_tree_splice_and_unrelated_subtree_only_merge() {
        let (dir, odb) = temp_odb();
        let empty = empty_tree_oid();
        assert!(odb.read(&empty).unwrap().is_none());

        // Passing unmaterialized `empty_tree_oid()` to score_trees / lookup_subtree / shift_tree
        // must succeed on a fresh ODB without crashing.
        let sub = mk_tree(&odb, &[("foo.txt", "v2\n")]);
        assert!(score_trees(&odb, &empty, &sub).unwrap() < 0);
        assert!(lookup_subtree(&odb, &empty, "a/b").unwrap().is_none());
        assert_eq!(shift_tree(&odb, &empty, &sub, 0).unwrap(), sub);

        // Multi-level non-existent prefix splice on a fresh ODB creates intermediate trees
        // without requiring empty tree to exist in ODB beforehand.
        let base = mk_tree(&odb, &[("root.txt", "root\n")]);
        let spliced = splice_tree(&odb, &base, "a/b/c", &sub).unwrap();
        let leaves = flatten_tree_leaves(&odb, &spliced).unwrap();
        assert!(leaves.contains_key(b"root.txt".as_slice()));
        assert!(leaves.contains_key(b"a/b/c/foo.txt".as_slice()));

        // `base_tree = None` with a subtree-only `ours_tree` (`sub/foo.txt`, no other root entries)
        // must return `shifted_base = None` instead of unmaterialized `Some(empty_tree_oid())`.
        let ours_only_sub = mk_tree(&odb, &[("sub/foo.txt", "v1\n")]);
        assert!(odb.read(&empty).unwrap().is_none());

        let (sb_auto, st_auto) = shift_trees_for_subtree(
            &odb,
            None,
            &ours_only_sub,
            &sub,
            &SubtreeOption::Auto,
        )
        .unwrap();
        assert_eq!(sb_auto, None);
        let st_auto_leaves = flatten_tree_leaves(&odb, &st_auto).unwrap();
        assert!(st_auto_leaves.contains_key(b"sub/foo.txt".as_slice()));

        let (sb_explicit, st_explicit) = shift_trees_for_subtree(
            &odb,
            None,
            &ours_only_sub,
            &sub,
            &SubtreeOption::Explicit("sub".to_string()),
        )
        .unwrap();
        assert_eq!(sb_explicit, None);
        assert_eq!(st_explicit, st_auto);

        let _ = fs::remove_dir_all(&dir);
    }
}
