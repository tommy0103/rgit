//! Three-way `ort` merge engine (including virtual merge bases for criss-cross histories),
//! conflict representation, the sequencer state machine (`cherry-pick`, `revert`, `rebase`,
//! including interactive todo/autosquash/onto), plus `reset`, `branch`, `tag` and `stash`.
//!
//! Hidden invariants:
//! - Merge bases are computed with the recursive/ort strategy: multiple bases are merged into
//!   a virtual base, so criss-cross histories resolve like upstream.
//! - Directory/file conflicts, rename/rename and rename/delete conflicts must produce the same
//!   conflict stages (`1`/`2`/`3`), conflict markers (including `diff3` style) and messages as
//!   upstream, because tests assert on them byte-for-byte.
//! - The sequencer persists its todo list and `HEAD`/`ORIG_HEAD` bookkeeping under
//!   `.git/sequencer`, `.git/rebase-merge` or `.git/rebase-apply`, and `--abort`/`--quit`
//!   restore the pre-operation state exactly.

#![forbid(unsafe_code)]
#![allow(dead_code)]

pub mod branch;
pub mod conflict;
pub mod error;
pub mod merge;
pub mod rebase;
pub mod reset;
pub mod sequencer;
pub mod stash;
pub mod tag;

pub use branch::{
    copy_branch, create_branch, delete_branch, list_branches, list_branches_filtered,
    rename_branch, set_branch_upstream, BranchInfo, BranchListOptions, BranchListScope,
    BranchOptions,
};
pub use conflict::{
    merge_blobs, resolve_blob_merge_attrs, BlobMergeAttrs, BlobMergeOptions, BlobMergeResult,
    ConflictKind, ConflictPath, ConflictStyle, MergeDriver, MergeFavor,
};
pub use error::{Error, Result};
pub use merge::{
    abort_merge, apply_merge_to_worktree, clear_merge_state, find_merge_bases,
    is_merge_in_progress, merge_commits, merge_trees, write_merge_state, MergeOptions,
    MergeResult, MergeState, MergeStatus,
};
pub use rebase::{
    apply_autosquash, compute_commit_patch_id, compute_patch_id_from_diff,
    is_builtin_merge_strategy, rebase, rebase_abort, rebase_continue,
    rebase_continue_with_callbacks, rebase_edit_todo, rebase_quit, rebase_skip,
    rebase_skip_with_callbacks, rebase_stop_reason, rebase_with_callbacks, CustomMergeRequest,
    RebaseCallbacks, RebaseOptions, RebaseResult, RebaseStopReason,
};
pub use reset::{reset, reset_with_reflog_label, ResetKind, ResetOptions};
pub use sequencer::{
    cherry_pick, cherry_pick_abort, cherry_pick_continue, cherry_pick_continue_with_callbacks,
    cherry_pick_quit, cherry_pick_skip, cherry_pick_skip_with_callbacks, cherry_pick_with_callbacks,
    detect_state_dir, detect_state_kind, format_todo, format_todo_item, parse_todo,
    parse_todo_with_odb, parse_todo_with_options, revert, revert_abort, revert_continue,
    revert_continue_with_callbacks, revert_quit, revert_skip, revert_skip_with_callbacks,
    revert_with_callbacks, CherryPickCallbacks, CherryPickOptions, CherryPickResult, RevertCallbacks,
    RevertOptions, RevertResult, Sequencer, SequencerCallbacks, SequencerKind,
    SequencerResult, SequencerStatus, TodoCommand, TodoFlag, TodoItem, TodoParseOptions,
};
pub use stash::{
    stash_apply, stash_branch, stash_clear, stash_drop, stash_list, stash_pop, stash_push,
    stash_push_with_options, stash_store, StashEntry, StashPushOptions,
};
pub use tag::{create_tag, delete_tag, list_tags, list_tags_with_odb, TagInfo, TagOptions};

#[cfg(test)]
mod integration_tests {
    use super::*;
    use rgit_index_worktree::{
        add_paths, checkout_tree, status, AddOptions, CheckoutTreeOptions, Index, StatusOptions,
    };
    use rgit_object::{Commit, ObjectId, ObjectKind, Signature, Timestamp};
    use rgit_odb_pack::Odb;
    use rgit_refs_config::{Config, Head, IgnoreStack, RefName, RefStore, RepoPaths};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct WorkflowRepo {
        root: PathBuf,
        repo: RepoPaths,
        odb: Odb,
        refs: RefStore,
        index: Index,
        clock: i64,
    }

    impl WorkflowRepo {
        fn new(name: &str) -> Self {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "rgit_merge_rebase_it_{}_{}_{}",
                name,
                std::process::id(),
                n
            ));
            let _ = fs::remove_dir_all(&root);
            let git_dir = root.join(".git");
            fs::create_dir_all(git_dir.join("objects/pack")).unwrap();
            fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
            fs::create_dir_all(git_dir.join("refs/tags")).unwrap();
            fs::write(git_dir.join("HEAD"), b"ref: refs/heads/main\n").unwrap();
            fs::write(
                git_dir.join("config"),
                b"[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Integration\n\temail = it@example.com\n",
            )
            .unwrap();

            let repo = RepoPaths::from_git_dir(git_dir, Some(root.clone())).unwrap();
            let odb = Odb::open_repo(&repo).unwrap();
            let refs = RefStore::open(&repo).unwrap();
            let index = Index::new();
            WorkflowRepo {
                root,
                repo,
                odb,
                refs,
                index,
                clock: 1_700_000_000,
            }
        }

        fn next_sig(&mut self) -> Signature {
            self.clock += 10;
            Signature::new(
                "Integration".to_string(),
                "it@example.com".to_string(),
                Timestamp::new(self.clock, 0),
            )
        }

        fn write(&self, rel: &str, content: &str) {
            let p = self.root.join(rel);
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(p, content.as_bytes()).unwrap();
        }

        fn read(&self, rel: &str) -> String {
            fs::read_to_string(self.root.join(rel)).unwrap()
        }

        fn stage(&mut self, paths: &[&str]) {
            let cfg = Config::load(self.repo.git_dir()).unwrap_or_default();
            let ignore = IgnoreStack::load_repo_defaults(&self.repo, &cfg).unwrap();
            let bufs: Vec<PathBuf> = paths.iter().map(PathBuf::from).collect();
            add_paths(
                &self.repo,
                &self.odb,
                &mut self.index,
                &ignore,
                &bufs,
                &AddOptions::default(),
            )
            .unwrap();
        }

        fn commit(&mut self, msg: &str) -> ObjectId {
            let tree = self.index.write_tree(&self.odb).unwrap();
            let head = self.refs.read_head().unwrap();
            let parents = head.id().into_iter().collect();
            let sig = self.next_sig();
            let c = Commit::new(
                tree,
                parents,
                sig.clone(),
                sig,
                Vec::new(),
                format!("{}\n", msg),
            );
            let oid = self.odb.write(ObjectKind::Commit, &c.serialize()).unwrap();
            let head_ref = RefName::new("HEAD").unwrap();
            self.refs.update(&head_ref, &oid, None, Some(msg)).unwrap();
            oid
        }

        fn commit_merge(&mut self, second_parent: ObjectId, msg: &str) -> ObjectId {
            let tree = self.index.write_tree(&self.odb).unwrap();
            let head_id = self.refs.resolve("HEAD").unwrap().unwrap();
            let sig = self.next_sig();
            let c = Commit::new(
                tree,
                vec![head_id, second_parent],
                sig.clone(),
                sig,
                Vec::new(),
                format!("{}\n", msg),
            );
            let oid = self.odb.write(ObjectKind::Commit, &c.serialize()).unwrap();
            let head_ref = RefName::new("HEAD").unwrap();
            self.refs.update(&head_ref, &oid, None, Some(msg)).unwrap();
            oid
        }

        fn switch_branch(&mut self, target_branch: &str) {
            let old_tree = self
                .refs
                .resolve("HEAD")
                .unwrap()
                .map(|id| *Commit::parse(self.odb.read(&id).unwrap().unwrap().data()).unwrap().tree());
            let target_ref = format!("refs/heads/{}", target_branch);
            let target_id = self.refs.resolve(&target_ref).unwrap().unwrap();
            let target_tree =
                *Commit::parse(self.odb.read(&target_id).unwrap().unwrap().data())
                    .unwrap()
                    .tree();
            checkout_tree(
                &self.repo,
                &self.odb,
                &mut self.index,
                old_tree.as_ref(),
                &target_tree,
                &CheckoutTreeOptions::default(),
            )
            .unwrap();
            let head_ref = RefName::new("HEAD").unwrap();
            self.refs
                .set_symbolic(&head_ref, &target_ref, Some("checkout"))
                .unwrap();
        }

        fn is_clean(&mut self) -> bool {
            let cfg = Config::load(self.repo.git_dir()).unwrap_or_default();
            let ignore = IgnoreStack::load_repo_defaults(&self.repo, &cfg).unwrap();
            status(
                &self.repo,
                &self.odb,
                &self.refs,
                &mut self.index,
                &ignore,
                &StatusOptions {
                    untracked: Some(1),
                    ..StatusOptions::default()
                },
            )
            .unwrap()
            .is_clean()
        }
    }

    impl Drop for WorkflowRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn end_to_end_merge_conflict_cherry_pick_revert_tag_branch_and_stash() {
        let mut r = WorkflowRepo::new("full_lifecycle");
        r.write("shared.txt", "line1\nshared\nline3\n");
        r.write("notes.txt", "base notes\n");
        r.stage(&["shared.txt", "notes.txt"]);
        let c0 = r.commit("Initial commit");

        // Annotated tag at v1.0.
        let tag_sig = r.next_sig();
        create_tag(
            &r.repo,
            &r.odb,
            &r.refs,
            "v1.0",
            Some(c0),
            &TagOptions {
                annotated: true,
                message: Some("Release 1.0".to_string()),
                tagger: Some(tag_sig),
                ..TagOptions::default()
            },
        )
        .unwrap();
        let tags = list_tags_with_odb(&r.refs, &r.odb, Some("v*")).unwrap();
        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0].name, "v1.0");
        assert_eq!(tags[0].peeled, Some(c0));

        // Create `feature` and `hotfix` branches from c0.
        create_branch(
            &r.repo,
            &r.refs,
            "feature",
            Some(c0),
            &BranchOptions::default(),
        )
        .unwrap();
        create_branch(
            &r.repo,
            &r.refs,
            "hotfix",
            Some(c0),
            &BranchOptions::default(),
        )
        .unwrap();

        // Commit on `hotfix`.
        r.switch_branch("hotfix");
        r.write("hotfix.txt", "urgent fix\n");
        r.stage(&["hotfix.txt"]);
        let c_hotfix = r.commit("Apply urgent hotfix");

        // Commit on `feature` (will conflict with `main` on `shared.txt`).
        r.switch_branch("feature");
        r.write("shared.txt", "line1\nfeature-change\nline3\n");
        r.write("feat.txt", "new feature\n");
        r.stage(&["shared.txt", "feat.txt"]);
        let c_feat = r.commit("Implement feature");

        // Switch back to `main` and make a conflicting edit on `shared.txt`.
        r.switch_branch("main");
        r.write("shared.txt", "line1\nmain-change\nline3\n");
        r.stage(&["shared.txt"]);
        let c_main = r.commit("Update shared on main");

        // Start dirty WIP on `main` (tracked + untracked) and stash it with `-u`.
        r.write("notes.txt", "wip notes\n");
        r.write("scratch.tmp", "untracked scratch\n");
        stash_push(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            Some("wip before merge"),
            true,
            None,
        )
        .unwrap()
        .unwrap();
        assert!(r.is_clean());

        // Merge `feature` into `main` -> conflict on `shared.txt`, clean add of `feat.txt`.
        let mut merge_res = merge_commits(
            &r.odb,
            &c_main,
            &c_feat,
            &MergeOptions {
                ours_label: "HEAD".to_string(),
                theirs_label: "feature".to_string(),
                ..MergeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(merge_res.status, MergeStatus::Conflicts);
        apply_merge_to_worktree(&r.repo, &r.odb, &mut merge_res).unwrap();
        r.index = merge_res.index.clone();
        let state = MergeState::from_merge_result(
            Some(c_main),
            c_feat,
            "Merge branch 'feature'",
            false,
            &merge_res,
        );
        write_merge_state(&r.repo, &state).unwrap();
        assert!(is_merge_in_progress(&r.repo));
        assert!(r.read("shared.txt").contains("<<<<<<< HEAD"));
        assert!(r.read("shared.txt").contains(">>>>>>> feature"));
        assert_eq!(r.read("feat.txt"), "new feature\n");

        // Resolve conflict, stage, commit merge, and clear merge state.
        r.write("shared.txt", "line1\nmain+feature\nline3\n");
        r.stage(&["shared.txt"]);
        let _c_merge = r.commit_merge(c_feat, "Merge branch 'feature'");
        clear_merge_state(&r.repo).unwrap();
        assert!(!is_merge_in_progress(&r.repo));
        assert!(r.is_clean());

        // Cherry-pick `hotfix` onto `main`.
        let cp = cherry_pick(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &[c_hotfix],
            &CherryPickOptions::default(),
        )
        .unwrap();
        assert_eq!(cp.status, SequencerStatus::Completed);
        assert_eq!(r.read("hotfix.txt"), "urgent fix\n");
        let picked_oid = r.refs.resolve("HEAD").unwrap().unwrap();

        // Revert the cherry-picked commit cleanly.
        let rv = revert(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &[picked_oid],
            &RevertOptions::default(),
        )
        .unwrap();
        assert_eq!(rv.status, SequencerStatus::Completed);
        assert!(!r.root.join("hotfix.txt").exists());
        assert!(r.is_clean());

        // Pop stashed WIP (`notes.txt` + untracked `scratch.tmp`) cleanly onto post-merge/revert HEAD!
        stash_pop(&r.repo, &r.odb, &r.refs, &mut r.index, None, false).unwrap();
        assert_eq!(r.read("notes.txt"), "wip notes\n");
        assert_eq!(r.read("scratch.tmp"), "untracked scratch\n");
        assert!(stash_list(&r.repo, &r.refs).unwrap().is_empty());

        // Branch deletion: merged `feature` deletes cleanly; unmerged `hotfix` refuses without force.
        delete_branch(&r.repo, &r.refs, "feature", false).unwrap();
        assert!(delete_branch(&r.repo, &r.refs, "hotfix", false).is_err());
        delete_branch(&r.repo, &r.refs, "hotfix", true).unwrap();
        delete_tag(&r.repo, &r.refs, "v1.0").unwrap();
        assert!(list_tags(&r.refs, None).unwrap().is_empty());
    }

    #[test]
    fn end_to_end_rebase_autosquash_reset_and_stash_branch() {
        let mut r = WorkflowRepo::new("rebase_stash_reset");
        r.write("base.txt", "v0\n");
        r.stage(&["base.txt"]);
        let c0 = r.commit("base");

        // Create `topic` branch with two commits + a `fixup!` commit.
        create_branch(
            &r.repo,
            &r.refs,
            "topic",
            Some(c0),
            &BranchOptions::default(),
        )
        .unwrap();
        r.switch_branch("topic");
        r.write("topic.txt", "draft\n");
        r.stage(&["topic.txt"]);
        let c_t1 = r.commit("Add topic feature");
        r.write("extra.txt", "extra\n");
        r.stage(&["extra.txt"]);
        let _c_t2 = r.commit("Add extra file");
        r.write("topic.txt", "finalized\n");
        r.stage(&["topic.txt"]);
        let c_fixup = r.commit("fixup! Add topic feature");

        // Stash a WIP edit while sitting on pre-rebase `c_fixup`.
        r.write("topic.txt", "wip-staged\n");
        r.stage(&["topic.txt"]);
        r.write("extra.txt", "wip-unstaged\n");
        stash_push(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            Some("topic wip"),
            false,
            None,
        )
        .unwrap()
        .unwrap();

        // Advance `main` with a non-conflicting commit.
        r.switch_branch("main");
        r.write("main.txt", "upstream work\n");
        r.stage(&["main.txt"]);
        let c_main = r.commit("Upstream commit on main");

        // Switch back to `topic` and run interactive autosquash rebase onto `main`.
        r.switch_branch("topic");
        let rb = rebase(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &RebaseOptions {
                upstream: Some(c_main),
                onto: None,
                interactive: true,
                autosquash: true,
                ..RebaseOptions::default()
            },
        )
        .unwrap();
        assert!(!rb.stopped);
        let rebased_head = r.refs.resolve("HEAD").unwrap().unwrap();
        assert_ne!(rebased_head, c_fixup);
        assert_ne!(rebased_head, c_t1);
        assert_eq!(r.read("main.txt"), "upstream work\n");
        assert_eq!(r.read("topic.txt"), "finalized\n");
        assert_eq!(r.read("extra.txt"), "extra\n");

        // Verify autosquash collapsed 3 commits into 2 commits on top of `c_main`.
        let head_c = Commit::parse(r.odb.read(&rebased_head).unwrap().unwrap().data()).unwrap();
        let parent_oid = head_c.parents()[0];
        let parent_c = Commit::parse(r.odb.read(&parent_oid).unwrap().unwrap().data()).unwrap();
        assert_eq!(parent_c.subject(), "Add topic feature");
        assert_eq!(parent_c.parents(), &[c_main]);

        // Test `reset` Soft -> Hard round-trip back to `rebased_head` via `ORIG_HEAD`.
        reset(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &ResetOptions {
                kind: ResetKind::Soft,
                target: Some(parent_oid),
                pathspec: None,
                record_orig_head: true,
            },
        )
        .unwrap();
        assert_eq!(r.refs.resolve("HEAD").unwrap(), Some(parent_oid));
        let orig = r.refs.resolve("ORIG_HEAD").unwrap().unwrap();
        assert_eq!(orig, rebased_head);
        reset(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            &ResetOptions {
                kind: ResetKind::Hard,
                target: Some(orig),
                pathspec: None,
                record_orig_head: true,
            },
        )
        .unwrap();
        assert_eq!(r.refs.resolve("HEAD").unwrap(), Some(rebased_head));

        // Copy & rename branch checks.
        copy_branch(&r.repo, &r.refs, "topic", "topic-backup", false).unwrap();
        rename_branch(&r.repo, &r.refs, "topic-backup", "topic-archived", false).unwrap();
        assert_eq!(
            r.refs.resolve("refs/heads/topic-archived").unwrap(),
            Some(rebased_head)
        );

        // Now materialize the pre-rebase stash onto its own branch via `stash_branch`.
        let stash_base = stash_branch(
            &r.repo,
            &r.odb,
            &r.refs,
            &mut r.index,
            "topic-wip",
            None,
        )
        .unwrap();
        assert_eq!(stash_base, c_fixup);
        assert_eq!(
            r.refs.read_head().unwrap(),
            Head::Attached {
                refname: "refs/heads/topic-wip".to_string(),
                id: c_fixup,
            }
        );
        assert_eq!(r.read("topic.txt"), "wip-staged\n");
        assert_eq!(r.read("extra.txt"), "wip-unstaged\n");
        assert!(stash_list(&r.repo, &r.refs).unwrap().is_empty());
    }
}
