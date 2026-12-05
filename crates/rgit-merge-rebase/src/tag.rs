//! `git tag` operations (lightweight and annotated).
//!
//! Hidden invariants:
//! - Tag names are validated against `git check-ref-format` under `refs/tags/<name>`.
//! - Annotated tags (`options.annotated || options.message.is_some()`) construct a canonical
//!   `rgit_object::Tag` object written to `Odb` before atomically updating `refs/tags/<name>`.
//! - Non-empty annotated tag messages are normalized to end with `\n` (matching Git 2.39.5).
//! - GPG signing (`options.sign`) is explicitly out of scope and refused with `Error::Refused`.
//! - `list_tags_with_odb` peels annotated tags (including nested tag-of-tag chains) to their
//!   ultimate non-tag target while populating `tagger` and `message` from the outermost tag object.

use crate::branch::glob_match;
use crate::error::{Error, Result};
use rgit_object::{ObjectId, ObjectKind, Signature, Tag, Timestamp};
use rgit_odb_pack::Odb;
use rgit_refs_config::{
    CheckRefFormatOptions, Config, RefName, RefStore, RefValue, RepoPaths,
};
use rgit_revwalk_diff::peel_to_non_tag;
use std::time::{SystemTime, UNIX_EPOCH};

/// One tag as reported by `tag --list`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TagInfo {
    /// Tag name.
    pub name: String,
    /// Fully-qualified ref name.
    pub refname: String,
    /// Object the tag ref points at (the tag object for annotated tags).
    pub id: ObjectId,
    /// Peeled target for annotated tags.
    pub peeled: Option<ObjectId>,
    /// Tagger, when annotated.
    pub tagger: Option<Signature>,
    /// Message, when annotated.
    pub message: Option<String>,
}

/// Tag creation options.
#[derive(Clone, Debug, Default)]
pub struct TagOptions {
    /// Create an annotated tag (`-a`).
    pub annotated: bool,
    /// Force replacement (`-f`).
    pub force: bool,
    /// Message for annotated tags (`-m`).
    pub message: Option<String>,
    /// Tagger identity override.
    pub tagger: Option<Signature>,
    /// Sign the tag (unsupported; must be reported as unsupported when requested).
    pub sign: bool,
}

/// Lists tags, optionally filtered by wildcard `pattern`, sorted lexicographically by refname.
///
/// Note: because no [`Odb`] is supplied, `peeled` is populated only when available from
/// `packed-refs`, and `tagger`/`message` are `None`. Use [`list_tags_with_odb`] to inspect
/// annotated tag metadata from the object database.
pub fn list_tags(refs: &RefStore, pattern: Option<&str>) -> Result<Vec<TagInfo>> {
    list_tags_impl(refs, None, pattern)
}

/// Lists tags with full object-database inspection, populating `peeled`, `tagger`, and `message`
/// for annotated tags (including nested tag-of-tag chains).
pub fn list_tags_with_odb(
    refs: &RefStore,
    odb: &Odb,
    pattern: Option<&str>,
) -> Result<Vec<TagInfo>> {
    list_tags_impl(refs, Some(odb), pattern)
}

fn list_tags_impl(
    refs: &RefStore,
    odb: Option<&Odb>,
    pattern: Option<&str>,
) -> Result<Vec<TagInfo>> {
    let entries = refs.list("refs/tags/")?;
    let mut out = Vec::with_capacity(entries.len());

    for entry in entries {
        let full = entry.name().as_str();
        let Some(short) = full.strip_prefix("refs/tags/") else {
            continue;
        };
        if let Some(pat) = pattern {
            if !glob_match(pat, short) {
                continue;
            }
        }

        let id = match entry.value() {
            RefValue::Direct(oid) => *oid,
            RefValue::Symbolic(_) => match refs.resolve(full)? {
                Some(oid) => oid,
                None => continue,
            },
        };

        let mut peeled = entry.peeled().copied();
        let mut tagger = None;
        let mut message = None;

        if let Some(odb) = odb {
            if let Some(obj) = odb.read(&id)? {
                if obj.kind() == ObjectKind::Tag {
                    let parsed = Tag::parse(obj.data())?;
                    tagger = parsed.tagger().cloned();
                    message = Some(parsed.message().to_string());
                    // Peel through any nested tag objects to the non-tag target.
                    peeled = Some(peel_to_non_tag(odb, &id)?);
                }
            }
        }

        out.push(TagInfo {
            name: short.to_string(),
            refname: full.to_string(),
            id,
            peeled,
            tagger,
            message,
        });
    }

    Ok(out)
}

/// Creates a lightweight or annotated tag.
///
/// Returns the object id that `refs/tags/<name>` points to (the newly written tag object for
/// annotated tags, or the tagged target object for lightweight tags).
pub fn create_tag(
    repo: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    name: &str,
    target: Option<ObjectId>,
    options: &TagOptions,
) -> Result<ObjectId> {
    if options.sign {
        return Err(Error::Refused(
            "GPG tag signing is not supported".to_string(),
        ));
    }

    let short = normalize_short_tag_name(name)?;
    let full_str = format!("refs/tags/{}", short);
    let full_ref = RefName::new(&full_str)?;

    let exists = refs.read(&full_str)?.is_some();
    if exists && !options.force {
        return Err(Error::Refused(format!("tag '{}' already exists", short)));
    }

    let target_oid = match target {
        Some(id) => id,
        None => refs.resolve("HEAD")?.ok_or_else(|| {
            Error::Refused("Failed to resolve 'HEAD' as a valid ref.".to_string())
        })?,
    };

    let (target_kind, _size) = odb.read_header(&target_oid)?.ok_or_else(|| {
        Error::Refused(format!(
            "Failed to resolve '{}' as a valid object.",
            target_oid.to_hex()
        ))
    })?;

    let is_annotated = options.annotated || options.message.is_some();
    let ref_oid = if is_annotated {
        let tagger = match &options.tagger {
            Some(sig) => sig.clone(),
            None => resolve_default_tagger(repo),
        };
        let raw_msg = options.message.as_deref().unwrap_or("");
        let normalized_msg = normalize_tag_message(raw_msg);
        let tag_obj = Tag::new(
            target_oid,
            target_kind,
            short.as_str(),
            Some(tagger),
            normalized_msg,
        );
        odb.write(ObjectKind::Tag, &tag_obj.serialize())?
    } else {
        target_oid
    };

    let expected = if options.force {
        None
    } else {
        Some(ObjectId::null())
    };
    refs.update(&full_ref, &ref_oid, expected.as_ref(), None)?;
    Ok(ref_oid)
}

/// Deletes a tag (`git tag -d <name>`).
pub fn delete_tag(_repo: &RepoPaths, refs: &RefStore, name: &str) -> Result<()> {
    let short = normalize_short_tag_name(name)?;
    let full_str = format!("refs/tags/{}", short);
    let full_ref = RefName::new(&full_str)?;

    let oid = refs
        .resolve(&full_str)?
        .ok_or_else(|| Error::Refused(format!("tag '{}' not found.", short)))?;
    refs.delete(&full_ref, Some(&oid))?;
    Ok(())
}

// ===========================================================================
// Internal helpers
// ===========================================================================

fn normalize_short_tag_name(name: &str) -> Result<String> {
    let short = name.strip_prefix("refs/tags/").unwrap_or(name);
    if short.is_empty() {
        return Err(Error::Refused(format!("'{}' is not a valid tag name", name)));
    }
    let full = format!("refs/tags/{}", short);
    RefName::check_format(
        &full,
        CheckRefFormatOptions {
            allow_onelevel: false,
            refspec_pattern: false,
            normalize: false,
        },
    )
    .map_err(|_| Error::Refused(format!("'{}' is not a valid tag name", name)))?;
    Ok(short.to_string())
}

fn normalize_tag_message(msg: &str) -> String {
    if msg.is_empty() || msg.ends_with('\n') {
        msg.to_string()
    } else {
        let mut s = String::with_capacity(msg.len() + 1);
        s.push_str(msg);
        s.push('\n');
        s
    }
}

fn resolve_default_tagger(repo: &RepoPaths) -> Signature {
    let cfg = Config::load(repo.git_dir()).ok();
    let name = std::env::var("GIT_COMMITTER_NAME")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| cfg.as_ref().and_then(|c| c.get("user.name")))
        .or_else(|| std::env::var("USER").ok())
        .unwrap_or_else(|| "unknown".to_string());
    let email = std::env::var("GIT_COMMITTER_EMAIL")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| cfg.as_ref().and_then(|c| c.get("user.email")))
        .or_else(|| std::env::var("EMAIL").ok())
        .unwrap_or_else(|| "unknown@localhost".to_string());
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    Signature::new(name, email, Timestamp::new(secs, 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Commit, FileMode, Tree, TreeEntry};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestRepo {
        root: PathBuf,
        repo: RepoPaths,
        odb: Odb,
        refs: RefStore,
    }

    impl Drop for TestRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    impl TestRepo {
        fn new(label: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "rgit-tag-test-{}-{}-{}",
                label,
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&root);
            let git_dir = root.join(".git");
            fs::create_dir_all(git_dir.join("objects/info")).unwrap();
            fs::create_dir_all(git_dir.join("objects/pack")).unwrap();
            fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
            fs::create_dir_all(git_dir.join("refs/tags")).unwrap();
            fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
            fs::write(
                git_dir.join("config"),
                b"[user]\n\tname = Tag Author\n\temail = tagger@example.com\n",
            )
            .unwrap();

            let repo = RepoPaths::from_git_dir(&git_dir, Some(root.clone())).unwrap();
            let odb = Odb::open_repo(&repo).unwrap();
            let refs = RefStore::open(&repo).unwrap();
            TestRepo {
                root,
                repo,
                odb,
                refs,
            }
        }

        fn make_commit(&self, content: &[u8], msg: &str) -> ObjectId {
            let blob = self.odb.write(ObjectKind::Blob, content).unwrap();
            let mut tree = Tree::new();
            tree.insert(TreeEntry::new(FileMode::Regular, b"f".to_vec(), blob));
            let tree_id = self.odb.write(ObjectKind::Tree, &tree.serialize()).unwrap();
            let sig = Signature::new("Tester", "t@example.com", Timestamp::new(1_700_000_000, 0));
            let commit = Commit::new(tree_id, vec![], sig.clone(), sig, Vec::new(), msg);
            let cid = self
                .odb
                .write(ObjectKind::Commit, &commit.serialize())
                .unwrap();
            let head = RefName::new("HEAD").unwrap();
            self.refs.update(&head, &cid, None, Some(msg)).unwrap();
            cid
        }
    }

    #[test]
    fn lightweight_annotated_nested_peeling_force_sign_refusal_and_delete() {
        let tr = TestRepo::new("lifecycle");

        // Unborn HEAD fails cleanly.
        let err = create_tag(&tr.repo, &tr.odb, &tr.refs, "v0", None, &TagOptions::default())
            .unwrap_err();
        assert!(matches!(err, Error::Refused(_)));

        let c1 = tr.make_commit(b"hello\n", "c1");
        let c2 = tr.make_commit(b"world\n", "c2");

        // Invalid tag name rejected.
        assert!(create_tag(&tr.repo, &tr.odb, &tr.refs, "bad..tag", None, &TagOptions::default())
            .is_err());

        // Sign request explicitly refused.
        let sign_err = create_tag(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            "v-signed",
            Some(c1),
            &TagOptions {
                sign: true,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(matches!(sign_err, Error::Refused(_)));
        assert!(tr.refs.resolve("refs/tags/v-signed").unwrap().is_none());

        // Lightweight tag at HEAD (c2).
        let lw_oid = create_tag(&tr.repo, &tr.odb, &tr.refs, "v1.0-lw", None, &TagOptions::default())
            .unwrap();
        assert_eq!(lw_oid, c2);
        assert_eq!(tr.refs.resolve("refs/tags/v1.0-lw").unwrap(), Some(c2));

        // Duplicate without force fails; with force replaces.
        assert!(create_tag(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            "v1.0-lw",
            Some(c1),
            &TagOptions::default()
        )
        .is_err());
        let lw_replaced = create_tag(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            "v1.0-lw",
            Some(c1),
            &TagOptions {
                force: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(lw_replaced, c1);

        // Annotated tag at c2 with explicit tagger and message without trailing newline.
        let tagger = Signature::new(
            "Release Bot",
            "bot@example.com",
            Timestamp::new(1_700_000_123, -480),
        );
        let ann_oid = create_tag(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            "v2.0",
            Some(c2),
            &TagOptions {
                annotated: true,
                message: Some("Release 2.0".to_string()),
                tagger: Some(tagger.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_ne!(ann_oid, c2);
        let stored = tr.odb.read(&ann_oid).unwrap().unwrap();
        assert_eq!(stored.kind(), ObjectKind::Tag);
        let parsed = Tag::parse(stored.data()).unwrap();
        assert_eq!(*parsed.object(), c2);
        assert_eq!(parsed.target_kind(), ObjectKind::Commit);
        assert_eq!(parsed.name(), "v2.0");
        assert_eq!(parsed.tagger(), Some(&tagger));
        assert_eq!(parsed.message(), "Release 2.0\n");

        // Nested annotated tag pointing to the v2.0 tag object.
        let nested_oid = create_tag(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            "v2.0-nested",
            Some(ann_oid),
            &TagOptions {
                message: Some("Nested tag\n".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // list_tags (sorted, glob-filtered).
        let v2_only = list_tags(&tr.refs, Some("v2.*")).unwrap();
        let names: Vec<&str> = v2_only.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, vec!["v2.0", "v2.0-nested"]);

        // list_tags_with_odb peels nested tags to c2 and populates tagger/message.
        let detailed = list_tags_with_odb(&tr.refs, &tr.odb, None).unwrap();
        assert_eq!(detailed.len(), 3);
        assert_eq!(detailed[0].name, "v1.0-lw");
        assert_eq!(detailed[0].peeled, None);
        assert_eq!(detailed[0].tagger, None);
        assert_eq!(detailed[0].message, None);

        assert_eq!(detailed[1].name, "v2.0");
        assert_eq!(detailed[1].id, ann_oid);
        assert_eq!(detailed[1].peeled, Some(c2));
        assert_eq!(detailed[1].tagger.as_ref(), Some(&tagger));
        assert_eq!(detailed[1].message.as_deref(), Some("Release 2.0\n"));

        assert_eq!(detailed[2].name, "v2.0-nested");
        assert_eq!(detailed[2].id, nested_oid);
        assert_eq!(detailed[2].peeled, Some(c2));
        assert_eq!(detailed[2].message.as_deref(), Some("Nested tag\n"));

        // delete_tag removes tag and fails cleanly when missing.
        delete_tag(&tr.repo, &tr.refs, "v2.0-nested").unwrap();
        assert!(tr.refs.resolve("refs/tags/v2.0-nested").unwrap().is_none());
        assert!(delete_tag(&tr.repo, &tr.refs, "v2.0-nested").is_err());
    }

    #[test]
    fn empty_message_blob_target_and_packed_tags_listing() {
        let tr = TestRepo::new("packed-and-blob");
        let c1 = tr.make_commit(b"hello\n", "c1");
        let blob_id = tr.odb.write(ObjectKind::Blob, b"raw blob data\n").unwrap();

        // Annotated tag with empty message pointing to a blob object.
        let tag_oid = create_tag(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            "blob-tag",
            Some(blob_id),
            &TagOptions {
                annotated: true,
                message: Some(String::new()),
                ..Default::default()
            },
        )
        .unwrap();
        let stored = tr.odb.read(&tag_oid).unwrap().unwrap();
        let parsed = Tag::parse(stored.data()).unwrap();
        assert_eq!(parsed.target_kind(), ObjectKind::Blob);
        assert_eq!(parsed.message(), "");
        assert!(stored.data().ends_with(b"\n\n"));

        // Create an annotated commit tag, pack refs with peeler, and verify both `list_tags` and
        // `list_tags_with_odb` return the peeled target.
        let ann_commit = create_tag(
            &tr.repo,
            &tr.odb,
            &tr.refs,
            "v-packed",
            Some(c1),
            &TagOptions {
                annotated: true,
                message: Some("packed release".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        tr.refs
            .pack_refs_with_peeler(
                &rgit_refs_config::PackRefsOptions {
                    all: true,
                    prune: true,
                    keep_unreachable: false,
                },
                |oid| peel_to_non_tag(&tr.odb, oid).ok().filter(|p| p != oid),
            )
            .unwrap();

        let without_odb = list_tags(&tr.refs, Some("v-*")).unwrap();
        assert_eq!(without_odb.len(), 1);
        assert_eq!(without_odb[0].id, ann_commit);
        assert_eq!(without_odb[0].peeled, Some(c1));

        let with_odb = list_tags_with_odb(&tr.refs, &tr.odb, Some("blob-*")).unwrap();
        assert_eq!(with_odb.len(), 1);
        assert_eq!(with_odb[0].id, tag_oid);
        assert_eq!(with_odb[0].peeled, Some(blob_id));
    }
}
