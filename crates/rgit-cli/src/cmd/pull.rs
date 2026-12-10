//! `git pull` orchestration: remote fetch followed by merge or rebase.
//!
//! ## Ownership boundaries
//! - This module owns the `pull` command surface: [`cmd_pull`], the
//!   [`PullInvocation`] option/value object, and [`PullRebaseMode`].
//! - [`crate::cmd::fetch`] owns fetch planning, refspec resolution, `FETCH_HEAD`
//!   writing, and the transfer call itself; `pull` only chooses the remote /
//!   refspec arguments and asks [`crate::cmd::fetch::run_single_fetch`] to run.
//!   `--filter` is parsed here and forwarded verbatim through
//!   [`rgit_transport::FetchOptions::filter`].
//! - [`crate::cmd::merge`] owns `merge_after_fetch` and the `pull`-specific
//!   [`crate::cmd::merge::PullMergeOpts`] transport (ff policy, shortlog,
//!   signoff, cleanup, autostash, reflog action).
//! - [`crate::cmd::rebase`] owns `rebase_after_fetch` and
//!   [`crate::cmd::rebase::PullRebaseOpts`] (rebase-merges, interactive,
//!   autostash, fork-point range base, force).
//! - Stash, commit-message cleanup/trailer, and reset primitives stay in
//!   [`crate::cmd::stash`], [`crate::cmd::commit`], and
//!   [`crate::cmd::reset`]; `pull` reuses them through the merge/rebase hooks
//!   instead of duplicating commit or worktree logic here. In particular the
//!   merge path validates and resolves `--cleanup` with the single
//!   `cmd::commit` cleanup grammar (`default` maps to `strip` for merges) and
//!   routes `--signoff` through `cmd::trailer::append_signoff_bytes`.
//! - `--autostash` / `--no-autostash` stay tri-state ([`PullInvocation::autostash`]):
//!   unset defers to `merge.autostash` (merge path) or `rebase.autostash` (rebase
//!   path), while an explicit flag always overrides the configuration.
//! - [`crate::cmd::transport`] keeps the shared transfer foundation and only
//!   delegates the `"pull"` command name to [`cmd_pull`].
//!
//! ## Pull-only safety layers
//! - [`PullRemotePlan`] resolves the remote/refspec pair and emits Git's early
//!   diagnostics (detached HEAD, missing tracking config, explicit non-default
//!   remote without a branch, `--all --dry-run`) before any transfer.
//! - [`PullHeadGuard`] snapshots `HEAD` (oid, refname, unborn) before fetch and
//!   reconciles what the fetch did to the current branch: it safely materializes
//!   a branch created in a void repository and fast-forwards an existing branch
//!   whose head the fetch advanced (warning + `Cannot fast-forward your working
//!   tree` on collision), without duplicating checkout/index primitives.
//! - [`PullRebasePlan`] resolves the pre-fetch upstream tracking ref, captures its
//!   pre-fetch tip, and asks the shared `rebase::fork_point_from_reflog` helper for
//!   the rebase replay lower bound. It never walks reflogs itself; when the remote
//!   is a raw path/URL, the refspec is a wildcard, or no tracking ref exists, the
//!   plan degrades to "no fork point" and lets rebase fall back to the fetched tip.
//!   After fetch, a rebase invocation whose `HEAD` is an ancestor of the fetched
//!   commit delegates to `merge_after_fetch` with `--ff-only` instead of replaying
//!   commits, which also yields Git's `pull[ <args>]: Fast-forward` reflog and the
//!   merge path's autostash messages.
//! - The guard reuses [`checkout_tree`] in safe mode and only adds preflight
//!   protection for staged collisions and octopus merge heads; worktree
//!   materialization and index writing remain owned by `rgit-index-worktree`.

use crate::cli_util::{peel_to_tree, CliError};
use crate::cmd::fetch::run_single_fetch;
use crate::cmd::index::flatten_tree;
use crate::cmd::merge::{merge_after_fetch, PullMergeOpts};
use crate::cmd::rebase::{
    fork_point_from_reflog, rebase_after_fetch, resolve_pull_rebase_autostash,
    resolve_refname_for_fork_point, validate_cli_rebase_clean_worktree, PullRebaseOpts,
};
use crate::cmd::transport::current_branch_short;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{checkout_tree, CheckoutTreeOptions, Index, IndexWriteOptions};
use rgit_object::ObjectId;
use rgit_refs_config::{Head, RefName};
use rgit_transport::{parse_refspec, FetchOptions, Remote};

/// How `pull` reconciles the fetched commit with the current branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PullRebaseMode {
    /// Merge the fetched commit (`--no-rebase` / `pull.rebase=false`).
    False,
    /// Rebase local commits on top of the fetched commit (`--rebase`).
    True,
    /// Rebase and preserve merge topology (`--rebase=merges`).
    Merges,
    /// Interactive rebase (`--rebase=interactive`).
    Interactive,
}

fn parse_rebase_mode(val: &str) -> Result<PullRebaseMode, CliError> {
    match val.trim().to_ascii_lowercase().as_str() {
        "false" | "no" | "off" | "0" => Ok(PullRebaseMode::False),
        "true" | "yes" | "on" | "1" => Ok(PullRebaseMode::True),
        "merges" | "m" | "preserve" | "p" => Ok(PullRebaseMode::Merges),
        "interactive" | "i" => Ok(PullRebaseMode::Interactive),
        other => Err(CliError::fatal(format!(
            "Invalid value for pull.rebase: {}",
            other
        ))),
    }
}

fn no_tracking_error() -> CliError {
    CliError::new(
        1,
        "There is no tracking information for the current branch.\nPlease specify which branch you want to merge with.",
    )
}

fn not_on_branch_error() -> CliError {
    CliError::fatal(
        "You are not currently on a branch.\nPlease specify which branch you want to merge with.",
    )
}

/// Resolved remote/refspec pair plus the early Git diagnostics that depend on
/// the current branch's tracking configuration.
///
/// This layer deliberately stops at *choosing* the fetch source: the actual
/// fetch planning, refspec expansion, `FETCH_HEAD` writing, and transfer stay in
/// [`crate::cmd::fetch`].
#[derive(Clone, Debug)]
struct PullRemotePlan {
    /// Named remote or legacy path/URL passed to [`run_single_fetch`].
    remote_name: String,
    /// Explicit merge refspecs from the command line (empty for configured upstream).
    refspecs: Vec<String>,
    /// `pull --all` fetches every remote and then merges the configured upstream.
    all: bool,
}

impl PullRemotePlan {
    fn resolve(
        repo: &Repo,
        inv: &PullInvocation,
        cur_branch: Option<&str>,
    ) -> Result<Self, CliError> {
        if inv.all {
            // `--all --dry-run` short-circuits before merge, so Git does not
            // require tracking information for the current branch.
            if inv.dry_run {
                let remote_name = cur_branch
                    .and_then(|br| repo.config().get(&format!("branch.{}.remote", br)))
                    .unwrap_or_default();
                return Ok(PullRemotePlan {
                    remote_name,
                    refspecs: Vec::new(),
                    all: true,
                });
            }
            let Some(br) = cur_branch else {
                return Err(not_on_branch_error());
            };
            let branch_remote = repo.config().get(&format!("branch.{}.remote", br));
            let branch_merge = repo.config().get(&format!("branch.{}.merge", br));
            let (Some(remote), Some(_)) = (branch_remote, branch_merge) else {
                return Err(no_tracking_error());
            };
            return Ok(PullRemotePlan {
                remote_name: remote,
                refspecs: Vec::new(),
                all: true,
            });
        }

        if let Some(first) = inv.positionals.first() {
            let refspecs = inv.positionals[1..].to_vec();
            // A bare named remote with no branch and no tracking relationship to
            // the current branch is ambiguous; Git refuses before merging.
            if refspecs.is_empty() && Remote::from_config(repo.config(), first)?.is_some() {
                let branch_remote = cur_branch
                    .and_then(|br| repo.config().get(&format!("branch.{}.remote", br)));
                let branch_merge = cur_branch
                    .and_then(|br| repo.config().get(&format!("branch.{}.merge", br)));
                if branch_remote.as_deref() != Some(first.as_str()) || branch_merge.is_none() {
                    return Err(CliError::fatal(format!(
                        "You asked to pull from the remote '{}', but did not specify\na branch. Because this is not the default configured remote\nfor your current branch, you must specify a branch on the command line.",
                        first
                    )));
                }
            }
            return Ok(PullRemotePlan {
                remote_name: first.clone(),
                refspecs,
                all: false,
            });
        }

        let Some(br) = cur_branch else {
            return Err(not_on_branch_error());
        };
        let branch_remote = repo.config().get(&format!("branch.{}.remote", br));
        let branch_merge = repo.config().get(&format!("branch.{}.merge", br));
        let (Some(remote), Some(_)) = (branch_remote, branch_merge) else {
            return Err(no_tracking_error());
        };
        Ok(PullRemotePlan {
            remote_name: remote,
            refspecs: Vec::new(),
            all: false,
        })
    }
}

/// Pre-fetch plan for the rebase replay range.
///
/// `pull --rebase` records the upstream tracking ref *before* fetching so that a
/// rewritten upstream (force-pushed tracking branch) can still use the old
/// upstream tip as the replay lower bound. Only [`Self::range_base`] escapes the
/// module; the selected ref and pre-fetch tip are consumed while resolving the
/// fork point.
#[derive(Clone, Debug, Default)]
struct PullRebasePlan {
    /// Lower bound for `range_base..HEAD` replay, `None` when no tracking ref or
    /// fork point is available (rebase then falls back to the fetched tip).
    range_base: Option<ObjectId>,
}

impl PullRebasePlan {
    /// Resolves the pre-fetch upstream ref and its fork point against `head`.
    ///
    /// Fork-point candidate collection is delegated to
    /// [`fork_point_from_reflog`]; this layer only decides which upstream ref
    /// Git would have used for the current invocation.
    fn resolve(
        repo: &Repo,
        remote_plan: &PullRemotePlan,
        cur_branch: Option<&str>,
        head: &ObjectId,
    ) -> Result<Self, CliError> {
        let Some(upstream_ref) =
            select_pull_rebase_upstream_ref(repo, remote_plan, cur_branch)?
        else {
            return Ok(Self::default());
        };
        let Some(prefetch_tip) = repo.refs().resolve(&upstream_ref)? else {
            return Ok(Self::default());
        };
        let range_base =
            fork_point_from_reflog(repo, prefetch_tip, Some(&upstream_ref), head)?;
        Ok(Self { range_base })
    }
}

/// Selects the full upstream ref Git uses for `merge-base --fork-point` before a
/// `pull --rebase` fetch.
///
/// Resolution order mirrors Git's `get_remote_branch()`:
/// - explicit named-remote refspec: prefer `refs/remotes/<remote>/<source-short>`,
///   falling back to the resolved source ref;
/// - explicit remote `.`: the resolved local source ref;
/// - no explicit refspec / `--all`: `branch.<current>.remote` + `.merge`, mapping
///   `.` to the merge ref and named remotes to `refs/remotes/<remote>/<short>`;
/// - raw path/URL remotes, wildcard/negative refspecs, and unknown remotes have
///   no tracking ref, so no fork point is derived.
fn select_pull_rebase_upstream_ref(
    repo: &Repo,
    remote_plan: &PullRemotePlan,
    cur_branch: Option<&str>,
) -> Result<Option<String>, CliError> {
    if remote_plan.refspecs.is_empty() {
        return configured_rebase_upstream_ref(repo, cur_branch);
    }
    if remote_plan.refspecs.len() > 1 {
        return Ok(None);
    }
    explicit_rebase_upstream_ref(
        repo,
        &remote_plan.remote_name,
        &remote_plan.refspecs[0],
    )
}

/// Maps the current branch's configured upstream to its tracking ref.
fn configured_rebase_upstream_ref(
    repo: &Repo,
    cur_branch: Option<&str>,
) -> Result<Option<String>, CliError> {
    let Some(branch) = cur_branch else {
        return Ok(None);
    };
    let remote = repo
        .config()
        .get(&format!("branch.{}.remote", branch));
    let merge_ref = repo
        .config()
        .get(&format!("branch.{}.merge", branch));
    let (Some(remote), Some(merge_ref)) = (remote, merge_ref) else {
        return Ok(None);
    };
    if remote == "." {
        return Ok(Some(
            resolve_refname_for_fork_point(repo, &merge_ref).unwrap_or(merge_ref),
        ));
    }
    if Remote::from_config(repo.config(), &remote)?.is_none() {
        return Ok(None);
    }
    let short = merge_ref
        .strip_prefix("refs/heads/")
        .unwrap_or(&merge_ref);
    Ok(Some(format!("refs/remotes/{}/{}", remote, short)))
}

/// Maps one explicit pull refspec to the upstream ref used for fork-point lookup.
fn explicit_rebase_upstream_ref(
    repo: &Repo,
    remote: &str,
    spec: &str,
) -> Result<Option<String>, CliError> {
    let parsed = parse_refspec(spec)
        .map_err(|err| CliError::fatal(format!("invalid refspec '{}': {}", spec, err)))?;
    if parsed.wildcard || parsed.negative || parsed.src.is_empty() {
        return Ok(None);
    }
    if remote == "." {
        return Ok(resolve_refname_for_fork_point(repo, &parsed.src));
    }
    if Remote::from_config(repo.config(), remote)?.is_none() {
        return Ok(None);
    }
    let short = parsed
        .src
        .strip_prefix("refs/heads/")
        .unwrap_or(&parsed.src);
    let tracking = format!("refs/remotes/{}/{}", remote, short);
    if repo.refs().resolve(&tracking)?.is_some() {
        return Ok(Some(tracking));
    }
    Ok(resolve_refname_for_fork_point(repo, &parsed.src))
}

/// Pre-fetch snapshot of the current branch, used to reconcile fetch-side
/// branch updates with the index/worktree afterwards.
#[derive(Clone, Debug)]
struct PullHeadGuard {
    head_oid: Option<ObjectId>,
    head_refname: Option<String>,
    unborn: bool,
}

impl PullHeadGuard {
    fn capture(repo: &Repo) -> Result<Self, CliError> {
        let head = repo.refs().read_head()?;
        Ok(match head {
            Head::Unborn { refname } => PullHeadGuard {
                head_oid: None,
                head_refname: Some(refname),
                unborn: true,
            },
            Head::Attached { refname, id } => PullHeadGuard {
                head_oid: Some(id),
                head_refname: Some(refname),
                unborn: false,
            },
            Head::Detached { id } => PullHeadGuard {
                head_oid: Some(id),
                head_refname: None,
                unborn: false,
            },
        })
    }

    /// Reconciles `HEAD` after fetch.
    ///
    /// Returns `Some(exit_code)` when the fetch itself already advanced the
    /// current branch (or created it in a void repository) and the working tree
    /// has been materialized here. Returns `None` when normal merge/rebase
    /// composition must continue.
    fn reconcile_after_fetch(
        &self,
        repo: &Repo,
        merge_entries: &[(ObjectId, String)],
        reflog_action: &str,
    ) -> Result<Option<i32>, CliError> {
        let post = PullHeadGuard::capture(repo)?;

        if self.unborn {
            // Git refuses octopus pulls into a void repository before touching
            // the worktree, even when the fetch itself succeeded.
            if merge_entries.len() > 1 {
                return Err(CliError::fatal(
                    "Cannot merge multiple branches into empty head.",
                ));
            }
            if let Some(target) = post.head_oid {
                // `pull . main:main` lets the fetch create the branch; there is
                // no pre-fetch tree to protect against, only staged collisions.
                void_materialize(repo, &target, self.head_refname.as_deref(), None)?;
                return Ok(Some(0));
            }
            let Some((target, _)) = merge_entries.first() else {
                return Ok(None);
            };
            void_materialize(
                repo,
                target,
                self.head_refname.as_deref(),
                Some(reflog_action),
            )?;
            return Ok(Some(0));
        }

        let (Some(old), Some(new)) = (self.head_oid, post.head_oid) else {
            return Ok(None);
        };
        if old == new || self.head_refname != post.head_refname {
            return Ok(None);
        }

        // The fetch moved the branch HEAD out from under us. Git warns, then
        // fast-forwards the index/worktree from the old commit to the new one.
        eprintln!("warning: fetch updated the current branch head.");
        eprintln!("fast-forwarding your working tree from");
        eprintln!("commit {}.", old.to_hex());
        let mut index = repo.index()?;
        let opts = CheckoutTreeOptions::safe();
        match checkout_tree(repo.paths(), repo.odb(), &mut index, Some(&old), &new, &opts) {
            Ok(_) => {
                index.write(repo.index_path(), &IndexWriteOptions::default())?;
                Ok(Some(0))
            }
            Err(err) => Err(CliError::fatal(format!(
                "Cannot fast-forward your working tree.\nAfter making sure that you saved anything precious from\n$ git diff {}\noutput, run\n$ git reset --hard\nto recover.\n{}",
                old.to_hex(),
                err
            ))),
        }
    }
}

/// Rejects staged paths that the would-be checkout target would overwrite.
///
/// Pure staged additions are preserved by [`checkout_tree`]'s safe/unborn path;
/// only entries whose blob or mode differs from the target tree are collisions.
fn staged_void_collisions(
    repo: &Repo,
    index: &Index,
    target: &ObjectId,
) -> Result<Vec<String>, CliError> {
    let target_tree = peel_to_tree(repo.odb(), target)?;
    let target_map = flatten_tree(repo.odb(), &target_tree)?;
    let mut collisions = Vec::new();
    for entry in index.entries() {
        if entry.stage() != 0 {
            continue;
        }
        if let Some((mode, oid)) = target_map.get(entry.path()) {
            if *mode != entry.mode() || *oid != *entry.id() {
                collisions.push(String::from_utf8_lossy(entry.path()).into_owned());
            }
        }
    }
    Ok(collisions)
}

fn staged_collision_error(paths: &[String]) -> CliError {
    let mut message =
        String::from("error: Your local changes to the following files would be overwritten by merge:\n");
    for path in paths {
        message.push_str(&format!("\t{}\n", path));
    }
    message.push_str("Please commit your changes or stash them before you merge.\nAborting");
    CliError::fatal(message)
}

/// Safely materializes `target` into an unborn worktree while preserving staged
/// additions and refusing staged collisions/untracked overwrites.
///
/// When `reflog_action` is `Some`, the still-unborn branch is created after the
/// safe checkout succeeds; when it is `None` the fetch already created it.
fn void_materialize(
    repo: &Repo,
    target: &ObjectId,
    head_refname: Option<&str>,
    reflog_action: Option<&str>,
) -> Result<(), CliError> {
    let index = repo.index()?;
    let collisions = staged_void_collisions(repo, &index, target)?;
    if !collisions.is_empty() {
        return Err(staged_collision_error(&collisions));
    }

    let mut next_index = index;
    let opts = CheckoutTreeOptions::safe();
    checkout_tree(
        repo.paths(),
        repo.odb(),
        &mut next_index,
        None,
        target,
        &opts,
    )
    .map_err(|err| CliError::fatal(err.to_string()))?;

    if let (Some(action), Some(refname)) = (reflog_action, head_refname) {
        let refname = RefName::new(refname)?;
        repo.refs().update_no_deref(
            &refname,
            target,
            None,
            Some(&format!("{}: Fast-forward", action)),
        )?;
    }
    next_index.write(repo.index_path(), &IndexWriteOptions::default())?;
    Ok(())
}

fn no_merge_candidate_error(refspecs: &[String]) -> CliError {
    if refspecs.iter().any(|spec| spec.contains('*')) {
        CliError::new(
            1,
            "There are no candidates for merging among the refs that you just fetched.\nGenerally this means that you provided a wildcard refspec which had no\nmatches on the remote end.",
        )
    } else {
        CliError::new(
            1,
            "Your configuration specifies to merge with a ref from the remote, but no such ref was fetched.",
        )
    }
}

/// Parsed `pull` command line.
///
/// The parser is deliberately the single place that knows the `pull` option
/// grammar. Downstream fetch/merge/rebase hooks receive typed values, so they
/// never have to re-inspect raw `argv` or guess between "unset" and "explicitly
/// false" (notably for `--autostash` / `--no-autostash` and `--signoff` /
/// `--no-signoff`).
#[derive(Clone, Debug)]
struct PullInvocation {
    /// `Some(true)` for `--ff`, `Some(false)` for `--no-ff`.
    ff: Option<bool>,
    /// `--ff-only`.
    ff_only: bool,
    /// Explicit `--rebase[=...]`; `None` falls back to branch/pull config.
    rebase: Option<PullRebaseMode>,
    squash: bool,
    no_commit: bool,
    allow_unrelated_histories: bool,
    strategy: Option<String>,
    strategy_opts: Vec<String>,
    message: Option<String>,
    /// Tri-state autostash: unset follows config, `Some(false)` overrides it.
    autostash: Option<bool>,
    tags: bool,
    no_tags: bool,
    prune: bool,
    force: bool,
    append: bool,
    all: bool,
    quiet: bool,
    verbose: bool,
    set_upstream: bool,
    dry_run: bool,
    /// Partial-clone object filter forwarded verbatim to the fetch options.
    filter: Option<String>,
    /// `--log` (`Some(20)`), `--log=<n>`, or `--no-log` (`Some(0)`).
    log_count: Option<usize>,
    /// Tri-state signoff: unset keeps the existing merge default.
    signoff: Option<bool>,
    /// Validated `--cleanup[=<mode>]` value forwarded to the merge message cleanup.
    cleanup: Option<String>,
    /// Tri-state `--verify-signatures` / `--no-verify-signatures`.
    verify_signatures: Option<bool>,
    /// Tri-state `--verify` / `--no-verify` (hook bypass request).
    verify: Option<bool>,
    positionals: Vec<String>,
    /// Reflog action Git records for this invocation (`pull <original args>`).
    reflog_action: String,
}

impl PullInvocation {
    /// Parses `pull` arguments, preserving the historical surface while adding
    /// the documented merge/fetch option plumbing.
    fn parse(args: &[String]) -> Result<Self, CliError> {
        let reflog_action = if args.is_empty() {
            "pull".to_string()
        } else {
            format!("pull {}", args.join(" "))
        };

        let mut inv = PullInvocation {
            ff: None,
            ff_only: false,
            rebase: None,
            squash: false,
            no_commit: false,
            allow_unrelated_histories: false,
            strategy: None,
            strategy_opts: Vec::new(),
            message: None,
            autostash: None,
            tags: false,
            no_tags: false,
            prune: false,
            force: false,
            append: false,
            all: false,
            quiet: false,
            verbose: false,
            set_upstream: false,
            dry_run: false,
            filter: None,
            log_count: None,
            signoff: None,
            cleanup: None,
            verify_signatures: None,
            verify: None,
            positionals: Vec::new(),
            reflog_action,
        };

        let mut end_opts = false;
        let mut i = 0;
        while i < args.len() {
            let arg = args[i].as_str();
            if !end_opts {
                match arg {
                    "--" => {
                        end_opts = true;
                        i += 1;
                        continue;
                    }
                    "--ff" => {
                        inv.ff = Some(true);
                        inv.ff_only = false;
                        i += 1;
                        continue;
                    }
                    "--no-ff" => {
                        inv.ff = Some(false);
                        inv.ff_only = false;
                        i += 1;
                        continue;
                    }
                    "--ff-only" => {
                        inv.ff_only = true;
                        inv.ff = None;
                        i += 1;
                        continue;
                    }
                    "-r" | "--rebase" => {
                        inv.rebase = Some(PullRebaseMode::True);
                        i += 1;
                        continue;
                    }
                    "--no-rebase" => {
                        inv.rebase = Some(PullRebaseMode::False);
                        i += 1;
                        continue;
                    }
                    "--squash" => {
                        inv.squash = true;
                        i += 1;
                        continue;
                    }
                    "--no-squash" => {
                        inv.squash = false;
                        i += 1;
                        continue;
                    }
                    "--no-commit" => {
                        inv.no_commit = true;
                        i += 1;
                        continue;
                    }
                    "--commit" => {
                        inv.no_commit = false;
                        i += 1;
                        continue;
                    }
                    "--allow-unrelated-histories" => {
                        inv.allow_unrelated_histories = true;
                        i += 1;
                        continue;
                    }
                    "--autostash" => {
                        inv.autostash = Some(true);
                        i += 1;
                        continue;
                    }
                    "--no-autostash" => {
                        inv.autostash = Some(false);
                        i += 1;
                        continue;
                    }
                    "-t" | "--tags" => {
                        inv.tags = true;
                        inv.no_tags = false;
                        i += 1;
                        continue;
                    }
                    "--no-tags" => {
                        inv.no_tags = true;
                        inv.tags = false;
                        i += 1;
                        continue;
                    }
                    "-p" | "--prune" => {
                        inv.prune = true;
                        i += 1;
                        continue;
                    }
                    "-f" | "--force" => {
                        inv.force = true;
                        i += 1;
                        continue;
                    }
                    "-a" | "--append" => {
                        inv.append = true;
                        i += 1;
                        continue;
                    }
                    "--all" => {
                        inv.all = true;
                        i += 1;
                        continue;
                    }
                    "-q" | "--quiet" => {
                        inv.quiet = true;
                        inv.verbose = false;
                        i += 1;
                        continue;
                    }
                    "-v" | "--verbose" => {
                        inv.verbose = true;
                        inv.quiet = false;
                        i += 1;
                        continue;
                    }
                    "--set-upstream" => {
                        inv.set_upstream = true;
                        i += 1;
                        continue;
                    }
                    "--dry-run" => {
                        inv.dry_run = true;
                        i += 1;
                        continue;
                    }
                    "--filter" => {
                        i += 1;
                        let v = args.get(i).ok_or_else(|| {
                            CliError::usage("option '--filter' requires a value")
                        })?;
                        inv.filter = Some(v.clone());
                        i += 1;
                        continue;
                    }
                    "--log" => {
                        inv.log_count = Some(20);
                        i += 1;
                        continue;
                    }
                    "--no-log" => {
                        inv.log_count = Some(0);
                        i += 1;
                        continue;
                    }
                    "--signoff" => {
                        inv.signoff = Some(true);
                        i += 1;
                        continue;
                    }
                    "--no-signoff" => {
                        inv.signoff = Some(false);
                        i += 1;
                        continue;
                    }
                    "--verify-signatures" => {
                        inv.verify_signatures = Some(true);
                        i += 1;
                        continue;
                    }
                    "--no-verify-signatures" => {
                        inv.verify_signatures = Some(false);
                        i += 1;
                        continue;
                    }
                    "--verify" => {
                        inv.verify = Some(true);
                        i += 1;
                        continue;
                    }
                    "--no-verify" => {
                        inv.verify = Some(false);
                        i += 1;
                        continue;
                    }
                    "--edit" | "-e" | "--no-edit" | "--stat" | "-n" | "--no-stat"
                    | "--progress" | "--no-progress" | "--update-shallow"
                    | "--recurse-submodules" | "--no-recurse-submodules" | "-4"
                    | "--ipv4" | "-6" | "--ipv6" => {
                        i += 1;
                        continue;
                    }
                    "-s" | "--strategy" => {
                        i += 1;
                        let v = args.get(i).ok_or_else(|| {
                            CliError::usage("option '--strategy' requires a value")
                        })?;
                        inv.strategy = Some(v.clone());
                        i += 1;
                        continue;
                    }
                    "-X" | "--strategy-option" => {
                        i += 1;
                        let v = args.get(i).ok_or_else(|| {
                            CliError::usage("option '--strategy-option' requires a value")
                        })?;
                        inv.strategy_opts.push(v.clone());
                        i += 1;
                        continue;
                    }
                    "-m" | "--message" => {
                        i += 1;
                        let v = args.get(i).ok_or_else(|| {
                            CliError::usage("option '--message' requires a value")
                        })?;
                        inv.message = Some(v.clone());
                        i += 1;
                        continue;
                    }
                    "--cleanup" => {
                        i += 1;
                        let v = args.get(i).ok_or_else(|| {
                            CliError::usage("option '--cleanup' requires a value")
                        })?;
                        validate_cleanup_mode(v)?;
                        inv.cleanup = Some(v.clone());
                        i += 1;
                        continue;
                    }
                    "--upload-pack" | "-j" | "--jobs" | "-o" | "--server-option" => {
                        i += 2;
                        continue;
                    }
                    other if other.starts_with("--rebase=") => {
                        inv.rebase =
                            Some(parse_rebase_mode(&other["--rebase=".len()..])?);
                        i += 1;
                        continue;
                    }
                    other if other.starts_with("-s") && other.len() > 2 => {
                        inv.strategy = Some(other[2..].to_string());
                        i += 1;
                        continue;
                    }
                    other if other.starts_with("--strategy=") => {
                        inv.strategy = Some(other["--strategy=".len()..].to_string());
                        i += 1;
                        continue;
                    }
                    other if other.starts_with("-X") && other.len() > 2 => {
                        inv.strategy_opts.push(other[2..].to_string());
                        i += 1;
                        continue;
                    }
                    other if other.starts_with("--strategy-option=") => {
                        inv.strategy_opts
                            .push(other["--strategy-option=".len()..].to_string());
                        i += 1;
                        continue;
                    }
                    other if other.starts_with("--message=") => {
                        inv.message = Some(other["--message=".len()..].to_string());
                        i += 1;
                        continue;
                    }
                    other if other.starts_with("--log=") => {
                        let raw = &other["--log=".len()..];
                        let n = raw.parse::<usize>().map_err(|_| {
                            CliError::usage(format!("invalid --log value '{}'", raw))
                        })?;
                        inv.log_count = Some(n);
                        i += 1;
                        continue;
                    }
                    other if other.starts_with("--cleanup=") => {
                        let raw = &other["--cleanup=".len()..];
                        validate_cleanup_mode(raw)?;
                        inv.cleanup = Some(raw.to_string());
                        i += 1;
                        continue;
                    }
                    other if other.starts_with("--filter=") => {
                        inv.filter = Some(other["--filter=".len()..].to_string());
                        i += 1;
                        continue;
                    }
                    other
                        if other.starts_with("--upload-pack=")
                            || other.starts_with("--jobs=")
                            || other.starts_with("-j")
                            || other.starts_with("--server-option=")
                            || other.starts_with("--recurse-submodules=") =>
                    {
                        i += 1;
                        continue;
                    }
                    other if other.starts_with('-') => {
                        return Err(CliError::usage(format!(
                            "unknown option '{}' for pull",
                            other
                        )));
                    }
                    _ => {}
                }
            }
            inv.positionals.push(arg.to_string());
            i += 1;
        }

        Ok(inv)
    }
}

/// Validates `--cleanup=<mode>` at parse time (before touching the repository)
/// using the canonical commit cleanup resolver.
fn validate_cleanup_mode(raw: &str) -> Result<(), CliError> {
    crate::cmd::commit::resolve_cleanup_mode(
        &rgit_refs_config::Config::new(),
        Some(raw),
    )?;
    Ok(())
}

/// Entry point for `git pull`.
pub(crate) fn cmd_pull(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut repo = Repo::open(opts)?;

    if repo.paths().is_bare() {
        return Err(CliError::fatal("this operation must be run in a work tree"));
    }

    let inv = PullInvocation::parse(args)?;

    // Resolve rebase mode from CLI > `branch.<cur>.rebase` > `pull.rebase` > False.
    let cur_branch = current_branch_short(repo.refs());
    let cfg_rebase_val = cur_branch
        .as_ref()
        .and_then(|br| repo.config().get(&format!("branch.{}.rebase", br)))
        .or_else(|| repo.config().get("pull.rebase"));
    let rebase_mode = match inv.rebase {
        Some(m) => m,
        None => match cfg_rebase_val {
            Some(ref v) => parse_rebase_mode(v)?,
            None => PullRebaseMode::False,
        },
    };

    if rebase_mode != PullRebaseMode::False {
        if inv.squash {
            return Err(CliError::fatal(
                "Cannot rebase onto multiple branches / --squash is incompatible with --rebase",
            ));
        }
        if inv.verify_signatures == Some(true) {
            eprintln!("warning: ignoring --verify-signatures for rebase");
        }
    }

    // Preflight the index before the MERGE_HEAD guard so unresolved conflicts
    // report Git's "Pulling is not possible" message first (t5520 #17).
    let preflight_index = repo.index()?;
    if preflight_index.has_conflicts() {
        return Err(CliError::fatal(
            "Pulling is not possible because you have unmerged files.\nFix them up in the work tree, and then use 'git add/rm <file>'\nas appropriate to mark resolution and make a commit.",
        ));
    }
    if repo.paths().git_dir().join("MERGE_HEAD").exists() {
        return Err(CliError::fatal(
            "You have not concluded your merge (MERGE_HEAD exists).",
        ));
    }

    let head_guard = PullHeadGuard::capture(&repo)?;
    // A rebase cannot start from an unborn branch that already has staged
    // content; Git refuses before fetching so the index stays untouched.
    if head_guard.unborn
        && rebase_mode != PullRebaseMode::False
        && !preflight_index.entries().is_empty()
    {
        return Err(CliError::fatal(
            "Updating an unborn branch with changes added to the index.",
        ));
    }

    // `pull --rebase` can only replay onto one fetched branch; Git refuses the
    // invocation before fetching when more than one explicit source is supplied.
    if rebase_mode != PullRebaseMode::False && inv.positionals.len() > 2 {
        return Err(CliError::fatal("Cannot rebase onto multiple branches."));
    }

    // Resolve FF policy from CLI > `pull.ff`.
    let pull_ff_cfg = repo.config().get("pull.ff");
    let (ff_only, no_ff) = if inv.ff_only {
        (true, false)
    } else if let Some(ff) = inv.ff {
        (false, !ff)
    } else if let Some(ref val) = pull_ff_cfg {
        match val.trim().to_ascii_lowercase().as_str() {
            "only" => (true, false),
            "false" | "no" | "0" => (false, true),
            _ => (false, false),
        }
    } else {
        (false, false)
    };
    let reconcile_specified = inv.rebase.is_some()
        || cfg_rebase_val.is_some()
        || inv.ff_only
        || inv.ff.is_some()
        || pull_ff_cfg.is_some();

    // Resolve remote/refspec plus early tracking diagnostics before any transfer.
    let plan = PullRemotePlan::resolve(&repo, &inv, cur_branch.as_deref())?;

    // Resolve the effective rebase autostash once. It decides whether a dirty
    // worktree may survive until fetch and is forwarded to both the direct
    // fast-forward merge and the rebase composition.
    let rebase_autostash = if rebase_mode != PullRebaseMode::False {
        Some(resolve_pull_rebase_autostash(repo.config(), inv.autostash))
    } else {
        None
    };
    if rebase_autostash == Some(false) && head_guard.head_oid.is_some() {
        let mut index = repo.index()?;
        validate_cli_rebase_clean_worktree(&repo, &mut index)?;
    }

    // Capture the pre-fetch fork point before the transfer advances the upstream
    // tracking ref (`t5520` rewritten-upstream cases).
    let rebase_plan = match (rebase_mode != PullRebaseMode::False, head_guard.head_oid) {
        (true, Some(head_oid)) => {
            PullRebasePlan::resolve(&repo, &plan, cur_branch.as_deref(), &head_oid)?
        }
        _ => PullRebasePlan::default(),
    };

    // Step 1: Perform fetch.
    let fopts = FetchOptions {
        refspecs: Vec::new(),
        tags: inv.tags,
        prune: inv.prune,
        force: inv.force,
        dry_run: inv.dry_run,
        no_write_fetch_head: false,
        merge_heads: Vec::new(),
        protocol: crate::cmd::transport::protocol_from_config(repo.config()),
        filter: inv.filter.clone(),
    };

    if plan.all {
        let remotes = Remote::list_all(repo.config())?;
        let mut first = true;
        for rem in remotes {
            run_single_fetch(
                &repo,
                &rem.name,
                &[],
                &fopts,
                inv.no_tags,
                &[],
                false,
                inv.append || !first,
                false,
                inv.quiet,
                inv.verbose,
                false,
                None,
            )?;
            first = false;
        }
    } else {
        run_single_fetch(
            &repo,
            &plan.remote_name,
            &plan.refspecs,
            &fopts,
            inv.no_tags,
            &[],
            false,
            inv.append,
            inv.set_upstream,
            inv.quiet,
            inv.verbose,
            false,
            None,
        )?;
    }

    // A dry-run fetch must never merge or materialize a worktree.
    if inv.dry_run {
        return Ok(0);
    }

    // Refresh ODB so newly fetched packfiles are immediately readable.
    repo.odb_mut().refresh()?;

    // Step 2: Determine merge target from FETCH_HEAD.
    let merge_entries =
        crate::cmd::fetch::parse_fetch_head_for_merge(repo.paths().git_dir())?;

    // A fetch that moves the current branch (explicit `src:dst` refspec, including
    // `main:main` into a void repository) has already advanced HEAD. Reconcile the
    // index/worktree safely before normal merge composition.
    if let Some(code) =
        head_guard.reconcile_after_fetch(&repo, &merge_entries, &inv.reflog_action)?
    {
        return Ok(code);
    }

    let Some((fetch_head_oid, fetch_desc)) = merge_entries.first().cloned() else {
        return Err(no_merge_candidate_error(&plan.refspecs));
    };

    // Git 2.39.5 requires an explicit reconcile mode (`--rebase`/`--no-rebase`/`--ff`/
    // `--no-ff`/`--ff-only`/`pull.rebase`/`branch.<cur>.rebase`/`pull.ff`) whenever `HEAD`
    // and `FETCH_HEAD` have diverged (`t6402` #9). Fast-forward and already-up-to-date pulls
    // continue cleanly without requiring a reconcile option.
    if !reconcile_specified {
        if let Some(head_oid) = repo.refs().read_head()?.id() {
            let head_commit =
                rgit_revwalk_diff::peel_to_non_tag(repo.odb(), &head_oid).unwrap_or(head_oid);
            let fetch_commit = rgit_revwalk_diff::peel_to_non_tag(repo.odb(), &fetch_head_oid)
                .unwrap_or(fetch_head_oid);
            let head_is_anc =
                rgit_revwalk_diff::is_ancestor(repo.odb(), &head_commit, &fetch_commit)
                    .unwrap_or(false);
            let fetch_is_anc =
                rgit_revwalk_diff::is_ancestor(repo.odb(), &fetch_commit, &head_commit)
                    .unwrap_or(false);
            if !head_is_anc && !fetch_is_anc {
                return Err(CliError::fatal(
                    "Need to specify how to reconcile divergent branches.",
                ));
            }
        }
    }

    // `pull --rebase` (all backends) still fast-forwards instead of replaying
    // commits when the fetched tip descends from HEAD. Delegate to the merge
    // composition so the reflog and autostash output match Git exactly.
    if let Some(autostash) = rebase_autostash {
        if let Some(head_oid) = head_guard.head_oid {
            let head_commit =
                rgit_revwalk_diff::peel_to_non_tag(repo.odb(), &head_oid).unwrap_or(head_oid);
            let fetch_commit =
                rgit_revwalk_diff::peel_to_non_tag(repo.odb(), &fetch_head_oid)
                    .unwrap_or(fetch_head_oid);
            let head_is_ancestor =
                rgit_revwalk_diff::is_ancestor(repo.odb(), &head_commit, &fetch_commit)
                    .unwrap_or(false);
            if head_is_ancestor {
                let label = if fetch_desc.is_empty() {
                    fetch_head_oid.to_hex()
                } else {
                    fetch_desc.clone()
                };
                let mopts = PullMergeOpts {
                    ff_only: true,
                    autostash: Some(autostash),
                    quiet: inv.quiet,
                    verbose: inv.verbose,
                    reflog_action: Some(inv.reflog_action.clone()),
                    ..PullMergeOpts::default()
                };
                return merge_after_fetch(&mut repo, &fetch_head_oid, &label, &mopts);
            }
        }
    }

    // Step 3: Compose with `rebase_after_fetch` or `merge_after_fetch`.
    match rebase_mode {
        PullRebaseMode::False => {
            let label = if fetch_desc.is_empty() {
                fetch_head_oid.to_hex()
            } else {
                fetch_desc
            };
            let mopts = PullMergeOpts {
                ff_only,
                no_ff,
                squash: inv.squash,
                no_commit: inv.no_commit,
                allow_unrelated_histories: inv.allow_unrelated_histories,
                strategy: inv.strategy,
                strategy_opts: inv.strategy_opts,
                message: inv.message,
                autostash: inv.autostash,
                quiet: inv.quiet,
                verbose: inv.verbose,
                log_count: inv.log_count,
                signoff: inv.signoff.unwrap_or(false),
                cleanup: inv.cleanup,
                verify: inv.verify,
                reflog_action: Some(inv.reflog_action),
            };
            merge_after_fetch(&mut repo, &fetch_head_oid, &label, &mopts)
        }
        PullRebaseMode::True | PullRebaseMode::Merges | PullRebaseMode::Interactive => {
            let ropts = PullRebaseOpts {
                rebase_merges: rebase_mode == PullRebaseMode::Merges,
                interactive: rebase_mode == PullRebaseMode::Interactive,
                autostash: rebase_autostash,
                onto: None,
                quiet: inv.quiet,
                verbose: inv.verbose,
                strategy: inv.strategy,
                strategy_options: inv.strategy_opts,
                range_base: rebase_plan.range_base,
                force: inv.force,
            };
            rebase_after_fetch(&mut repo, &fetch_head_oid, &ropts)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn parser_last_wins_quiet_and_verbose() {
        let qv = PullInvocation::parse(&s(&["-q", "-v"])).unwrap();
        assert!(!qv.quiet);
        assert!(qv.verbose);

        let vq = PullInvocation::parse(&s(&["--verbose", "--quiet"])).unwrap();
        assert!(vq.quiet);
        assert!(!vq.verbose);
    }

    #[test]
    fn parser_rejects_invalid_cleanup_mode() {
        assert!(PullInvocation::parse(&s(&["--cleanup=invalid"])).is_err());
        assert!(PullInvocation::parse(&s(&["--cleanup", "bogus"])).is_err());
        let ok = PullInvocation::parse(&s(&["--cleanup=whitespace"])).unwrap();
        assert_eq!(ok.cleanup.as_deref(), Some("whitespace"));
        // Uppercase and the caller-independent `default` value are validated with the
        // same grammar the merge path later uses, so they cannot fail after fetch.
        let upper = PullInvocation::parse(&s(&["--cleanup=WHITESPACE"])).unwrap();
        assert_eq!(upper.cleanup.as_deref(), Some("WHITESPACE"));
        let default = PullInvocation::parse(&s(&["--cleanup=DEFAULT"])).unwrap();
        assert_eq!(default.cleanup.as_deref(), Some("DEFAULT"));
    }

    #[test]
    fn parser_log_values_and_defaults() {
        let log = PullInvocation::parse(&s(&["--log"])).unwrap();
        assert_eq!(log.log_count, Some(20));

        let log1 = PullInvocation::parse(&s(&["--log=1"])).unwrap();
        assert_eq!(log1.log_count, Some(1));

        let log0 = PullInvocation::parse(&s(&["--log=0"])).unwrap();
        assert_eq!(log0.log_count, Some(0));

        let no_log = PullInvocation::parse(&s(&["--no-log"])).unwrap();
        assert_eq!(no_log.log_count, Some(0));

        assert!(PullInvocation::parse(&s(&["--log=nope"])).is_err());
    }

    #[test]
    fn parser_tristate_autostash_signoff_and_force() {
        let default = PullInvocation::parse(&s(&[])).unwrap();
        assert_eq!(default.autostash, None);
        assert_eq!(default.signoff, None);
        assert!(!default.force);

        let yes = PullInvocation::parse(&s(&["--autostash", "--signoff", "--force"])).unwrap();
        assert_eq!(yes.autostash, Some(true));
        assert_eq!(yes.signoff, Some(true));
        assert!(yes.force);

        let no = PullInvocation::parse(&s(&["--no-autostash", "--no-signoff", "-f"])).unwrap();
        assert_eq!(no.autostash, Some(false));
        assert_eq!(no.signoff, Some(false));
        assert!(no.force);
    }

    #[test]
    fn parser_reflog_action_preserves_original_pull_arguments() {
        let bare = PullInvocation::parse(&s(&[])).unwrap();
        assert_eq!(bare.reflog_action, "pull");

        let explicit =
            PullInvocation::parse(&s(&["--no-rebase", ".", "second"])).unwrap();
        assert_eq!(explicit.reflog_action, "pull --no-rebase . second");

        let rebase = PullInvocation::parse(&s(&["--rebase", ".", "ff"])).unwrap();
        assert_eq!(rebase.reflog_action, "pull --rebase . ff");
    }

    // ---------------------------------------------------------------------
    // Pull safety-layer integration tests (temp repositories, no process spawn)
    // ---------------------------------------------------------------------

    use rgit_index_worktree::{EntryFlags, IndexEntry, StatData};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_test_repo(tag: &str) -> (TempDir, GlobalOpts, PathBuf) {
        let n = TEST_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-pull-test-{}-{}-{}",
            std::process::id(),
            tag,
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
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n[user]\n\tname = Test User\n\temail = test@example.com\n",
        )
        .unwrap();
        let opts = GlobalOpts {
            git_dir: Some(gd),
            work_tree: Some(root.clone()),
            ..GlobalOpts::default()
        };
        (TempDir(root.clone()), opts, root)
    }

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    fn commit_file(opts: &GlobalOpts, root: &Path, path: &str, content: &str, msg: &str) -> ObjectId {
        let full = root.join(path);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&full, content).unwrap();
        assert_eq!(
            crate::cmd::worktree::run(opts, "add", &v(&[path])).unwrap(),
            0
        );
        assert_eq!(
            crate::cmd::worktree::run(opts, "commit", &v(&["-m", msg])).unwrap(),
            0
        );
        Repo::open(opts)
            .unwrap()
            .refs()
            .resolve("HEAD")
            .unwrap()
            .unwrap()
    }

    fn reset_to_unborn(root: &Path) {
        for path in [
            ".git/refs/heads/main",
            ".git/index",
            ".git/FETCH_HEAD",
        ] {
            let _ = fs::remove_file(root.join(path));
        }
        for path in ["file", "newfile"] {
            let _ = fs::remove_file(root.join(path));
        }
    }

    #[test]
    fn void_checkout_preserves_new_staged_files() {
        let (_tmp, opts, root) = make_test_repo("void-staged-new");
        let target = commit_file(&opts, &root, "file", "target\n", "target");
        reset_to_unborn(&root);

        fs::write(root.join("newfile"), "staged new\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["newfile"])).unwrap(),
            0
        );

        let repo = Repo::open(&opts).unwrap();
        void_materialize(&repo, &target, Some("refs/heads/main"), Some("pull")).unwrap();

        assert_eq!(fs::read_to_string(root.join("file")).unwrap(), "target\n");
        assert_eq!(
            fs::read_to_string(root.join("newfile")).unwrap(),
            "staged new\n"
        );
        let repo = Repo::open(&opts).unwrap();
        let index = repo.index().unwrap();
        assert!(index.get(b"newfile", 0).is_some());
        assert!(index.get(b"file", 0).is_some());
        assert_eq!(repo.refs().resolve("HEAD").unwrap(), Some(target));
    }

    #[test]
    fn void_checkout_rejects_staged_collision_and_untracked_overwrite() {
        let (_tmp, opts, root) = make_test_repo("void-collision");
        let target = commit_file(&opts, &root, "file", "target\n", "target");

        // Staged collision: the index blob differs from the fetched tree.
        reset_to_unborn(&root);
        fs::write(root.join("file"), "alternate\n").unwrap();
        assert_eq!(
            crate::cmd::worktree::run(&opts, "add", &v(&["file"])).unwrap(),
            0
        );
        let repo = Repo::open(&opts).unwrap();
        let err =
            void_materialize(&repo, &target, Some("refs/heads/main"), Some("pull")).unwrap_err();
        assert!(err.message.contains("overwritten by merge"), "{}", err.message);
        assert_eq!(fs::read_to_string(root.join("file")).unwrap(), "alternate\n");
        assert_eq!(repo.refs().read_head().unwrap().id(), None);
        let index = repo.index().unwrap();
        assert_eq!(index.get(b"file", 0).unwrap().id(), &{
            repo.odb()
                .write(rgit_object::ObjectKind::Blob, b"alternate\n")
                .unwrap()
        });

        // Untracked overwrite: safe checkout refuses and leaves the file alone.
        reset_to_unborn(&root);
        fs::write(root.join("file"), "untracked\n").unwrap();
        let repo = Repo::open(&opts).unwrap();
        let err =
            void_materialize(&repo, &target, Some("refs/heads/main"), Some("pull")).unwrap_err();
        assert!(
            err.message.contains("untracked working tree file"),
            "{}",
            err.message
        );
        assert_eq!(fs::read_to_string(root.join("file")).unwrap(), "untracked\n");
        assert_eq!(repo.refs().read_head().unwrap().id(), None);
    }

    #[test]
    fn fetch_updated_branch_fast_forwards_worktree() {
        let (_tmp, opts, root) = make_test_repo("fetch-updated-clean");
        let old = commit_file(&opts, &root, "file", "one\n", "one");
        let repo = Repo::open(&opts).unwrap();
        let guard = PullHeadGuard::capture(&repo).unwrap();

        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["-b", "side"])).unwrap(),
            0
        );
        let new = commit_file(&opts, &root, "file", "two\n", "two");
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["main"])).unwrap(),
            0
        );

        // Simulate transport's ref update while index/worktree still hold `old`.
        let repo = Repo::open(&opts).unwrap();
        let refname = RefName::new("refs/heads/main").unwrap();
        repo.refs().update_no_deref(&refname, &new, None, None).unwrap();
        let code = guard
            .reconcile_after_fetch(&repo, &[(new, String::new())], "pull . side:main")
            .unwrap();
        assert_eq!(code, Some(0));
        assert_eq!(fs::read_to_string(root.join("file")).unwrap(), "two\n");
        let index = Repo::open(&opts).unwrap().index().unwrap();
        assert_ne!(index.get(b"file", 0).unwrap().id(), &old);
        assert_eq!(
            Repo::open(&opts).unwrap().refs().resolve("HEAD").unwrap(),
            Some(new)
        );
    }

    #[test]
    fn fetch_updated_branch_refuses_dirty_worktree() {
        let (_tmp, opts, root) = make_test_repo("fetch-updated-dirty");
        let _old = commit_file(&opts, &root, "file", "one\n", "one");
        let repo = Repo::open(&opts).unwrap();
        let guard = PullHeadGuard::capture(&repo).unwrap();

        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["-b", "side"])).unwrap(),
            0
        );
        let new = commit_file(&opts, &root, "file", "two\n", "two");
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["main"])).unwrap(),
            0
        );
        fs::write(root.join("file"), "conflict\n").unwrap();

        let repo = Repo::open(&opts).unwrap();
        let refname = RefName::new("refs/heads/main").unwrap();
        repo.refs().update_no_deref(&refname, &new, None, None).unwrap();
        let err = guard
            .reconcile_after_fetch(&repo, &[(new, String::new())], "pull . side:main")
            .unwrap_err();
        assert!(
            err.message.contains("Cannot fast-forward your working tree"),
            "{}",
            err.message
        );
        assert_eq!(fs::read_to_string(root.join("file")).unwrap(), "conflict\n");
        // Git leaves the fetch-updated ref in place even when materialization fails.
        assert_eq!(
            Repo::open(&opts).unwrap().refs().resolve("HEAD").unwrap(),
            Some(new)
        );
    }

    #[test]
    fn unmerged_preflight_precedes_merge_head_guard() {
        let (_tmp, opts, root) = make_test_repo("preflight-order");
        let repo = Repo::open(&opts).unwrap();
        let ours = repo
            .odb()
            .write(rgit_object::ObjectKind::Blob, b"ours\n")
            .unwrap();
        let theirs = repo
            .odb()
            .write(rgit_object::ObjectKind::Blob, b"theirs\n")
            .unwrap();
        let mut index = Index::new();
        for (stage, oid) in [(1u8, ours), (2, ours), (3, theirs)] {
            index.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                oid,
                stage,
                b"file",
                EntryFlags::new(),
            ));
        }
        index
            .write(repo.index_path(), &IndexWriteOptions::default())
            .unwrap();
        fs::write(
            root.join(".git/MERGE_HEAD"),
            format!("{}\n", ours.to_hex()),
        )
        .unwrap();

        let err = cmd_pull(&opts, &[]).unwrap_err();
        assert!(
            err.message
                .contains("Pulling is not possible because you have unmerged files."),
            "{}",
            err.message
        );

        // Resolving the index leaves MERGE_HEAD as the next guard.
        let mut resolved = Index::new();
        resolved.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            ours,
            0,
            b"file",
            EntryFlags::new(),
        ));
        resolved
            .write(repo.index_path(), &IndexWriteOptions::default())
            .unwrap();
        let err = cmd_pull(&opts, &[]).unwrap_err();
        assert!(
            err.message.contains("You have not concluded your merge"),
            "{}",
            err.message
        );
    }

    #[test]
    fn all_dry_run_leaves_no_fetch_head_ref_index_or_worktree() {
        let (_src_tmp, src_opts, src_root) = make_test_repo("dry-run-src");
        let _target_commit =
            commit_file(&src_opts, &src_root, "file", "source\n", "source");

        let (_dst_tmp, dst_opts, dst_root) = make_test_repo("dry-run-dst");
        let mut config = fs::read_to_string(dst_root.join(".git/config")).unwrap();
        config.push_str(&format!(
            "[remote \"origin\"]\n\turl = {}\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n",
            src_root.display()
        ));
        fs::write(dst_root.join(".git/config"), config).unwrap();

        let code = cmd_pull(&dst_opts, &v(&["--all", "--dry-run"])).unwrap();
        assert_eq!(code, 0);
        assert!(!dst_root.join(".git/FETCH_HEAD").exists());
        assert!(!dst_root.join(".git/refs/remotes/origin/main").exists());
        assert!(!dst_root.join(".git/index").exists());
        assert!(!dst_root.join("file").exists());
    }

    // ---------------------------------------------------------------------
    // PullRebasePlan: pre-fetch upstream-ref selection and fork-point range base
    // ---------------------------------------------------------------------

    fn append_config(root: &Path, extra: &str) {
        let path = root.join(".git/config");
        let mut cfg = fs::read_to_string(&path).unwrap();
        cfg.push_str(extra);
        fs::write(path, cfg).unwrap();
    }

    fn set_ref_with_reflog(
        repo: &Repo,
        name: &str,
        new: &ObjectId,
        expected: Option<&ObjectId>,
        message: &str,
    ) {
        let refname = RefName::new(name).unwrap();
        repo.refs()
            .update_no_deref(&refname, new, expected, Some(message))
            .unwrap();
    }

    fn named_me_remote(root: &Path) {
        append_config(
            root,
            "[remote \"me\"]\n\turl = .\n\tfetch = +refs/heads/*:refs/remotes/me/*\n",
        );
    }

    /// Builds a repo with original tip `c1`, a rewritten upstream tip on a side
    /// branch, and a main tip `c2` that descends only from `c1`.
    fn rewritten_upstream_fixture(tag: &str) -> (TempDir, GlobalOpts, PathBuf, ObjectId, ObjectId, ObjectId) {
        let (tmp, opts, root) = make_test_repo(tag);
        let c1 = commit_file(&opts, &root, "file", "one\n", "one");
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["-b", "side"])).unwrap(),
            0
        );
        let rewritten = commit_file(&opts, &root, "file2", "side\n", "rewritten");
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["main"])).unwrap(),
            0
        );
        let c2 = commit_file(&opts, &root, "file3", "main\n", "main-two");
        (tmp, opts, root, c1, rewritten, c2)
    }

    #[test]
    fn pull_rebase_plan_uses_named_remote_tracking_ref_and_reflog_fork_point() {
        let (_tmp, opts, root, c1, rewritten, c2) =
            rewritten_upstream_fixture("pull-rebase-plan-named");
        named_me_remote(&root);
        let repo = Repo::open(&opts).unwrap();
        set_ref_with_reflog(
            &repo,
            "refs/remotes/me/copy",
            &c1,
            None,
            "fetch: copy",
        );
        set_ref_with_reflog(
            &repo,
            "refs/remotes/me/copy",
            &rewritten,
            Some(&c1),
            "fetch: copy rewrite",
        );

        let plan = PullRemotePlan {
            remote_name: "me".to_string(),
            refspecs: v(&["copy"]),
            all: false,
        };
        assert_eq!(
            select_pull_rebase_upstream_ref(&repo, &plan, Some("main")).unwrap(),
            Some("refs/remotes/me/copy".to_string())
        );
        let rebase_plan = PullRebasePlan::resolve(&repo, &plan, Some("main"), &c2).unwrap();
        assert_eq!(
            rebase_plan.range_base,
            Some(c1),
            "fork point must use the pre-rewrite upstream tip from the tracking reflog"
        );
    }

    #[test]
    fn pull_rebase_plan_uses_dot_remote_local_ref() {
        let (_tmp, opts, _root, c1, rewritten, c2) =
            rewritten_upstream_fixture("pull-rebase-plan-dot");
        let repo = Repo::open(&opts).unwrap();
        set_ref_with_reflog(&repo, "refs/heads/copy", &c1, None, "branch: copy");
        set_ref_with_reflog(
            &repo,
            "refs/heads/copy",
            &rewritten,
            Some(&c1),
            "branch: copy rewrite",
        );

        let plan = PullRemotePlan {
            remote_name: ".".to_string(),
            refspecs: v(&["copy"]),
            all: false,
        };
        assert_eq!(
            select_pull_rebase_upstream_ref(&repo, &plan, Some("main")).unwrap(),
            Some("refs/heads/copy".to_string())
        );
        let rebase_plan = PullRebasePlan::resolve(&repo, &plan, Some("main"), &c2).unwrap();
        assert_eq!(rebase_plan.range_base, Some(c1));
    }

    #[test]
    fn pull_rebase_plan_uses_configured_branch_upstream() {
        let (_tmp, opts, root, c1, rewritten, _c2) =
            rewritten_upstream_fixture("pull-rebase-plan-configured");
        named_me_remote(&root);
        append_config(
            &root,
            "[branch \"main\"]\n\tremote = me\n\tmerge = refs/heads/copy\n",
        );
        let repo = Repo::open(&opts).unwrap();
        set_ref_with_reflog(
            &repo,
            "refs/remotes/me/copy",
            &c1,
            None,
            "fetch: copy",
        );
        set_ref_with_reflog(
            &repo,
            "refs/remotes/me/copy",
            &rewritten,
            Some(&c1),
            "fetch: copy rewrite",
        );

        let plan = PullRemotePlan {
            remote_name: "me".to_string(),
            refspecs: Vec::new(),
            all: false,
        };
        assert_eq!(
            select_pull_rebase_upstream_ref(&repo, &plan, Some("main")).unwrap(),
            Some("refs/remotes/me/copy".to_string())
        );
    }

    #[test]
    fn pull_rebase_plan_skips_path_remotes_and_wildcards() {
        let (_tmp, opts, root, c1, _rewritten, c2) =
            rewritten_upstream_fixture("pull-rebase-plan-skip");
        named_me_remote(&root);
        let repo = Repo::open(&opts).unwrap();
        set_ref_with_reflog(
            &repo,
            "refs/remotes/me/copy",
            &c1,
            None,
            "fetch: copy",
        );

        // Raw path/URL remotes have no tracking ref.
        let path_plan = PullRemotePlan {
            remote_name: root.to_string_lossy().into_owned(),
            refspecs: v(&["copy"]),
            all: false,
        };
        assert_eq!(
            select_pull_rebase_upstream_ref(&repo, &path_plan, Some("main")).unwrap(),
            None
        );
        assert_eq!(
            PullRebasePlan::resolve(&repo, &path_plan, Some("main"), &c2)
                .unwrap()
                .range_base,
            None
        );

        // Wildcard refspecs never name a single fork-point ref.
        let wildcard_plan = PullRemotePlan {
            remote_name: "me".to_string(),
            refspecs: v(&["+refs/heads/*:refs/remotes/me/*"]),
            all: false,
        };
        assert_eq!(
            select_pull_rebase_upstream_ref(&repo, &wildcard_plan, Some("main")).unwrap(),
            None
        );
    }

    #[test]
    fn pull_rebase_plan_falls_back_to_resolved_source_ref() {
        let (_tmp, opts, root, c1, _rewritten, _c2) =
            rewritten_upstream_fixture("pull-rebase-plan-fallback");
        named_me_remote(&root);
        let repo = Repo::open(&opts).unwrap();
        // No `refs/remotes/me/copy`; the explicit source resolves locally.
        set_ref_with_reflog(&repo, "refs/heads/copy", &c1, None, "branch: copy");
        let plan = PullRemotePlan {
            remote_name: "me".to_string(),
            refspecs: v(&["copy"]),
            all: false,
        };
        assert_eq!(
            select_pull_rebase_upstream_ref(&repo, &plan, Some("main")).unwrap(),
            Some("refs/heads/copy".to_string())
        );
    }

    #[test]
    fn pull_rebase_direct_fast_forward_uses_pull_reflog_action() {
        let (_tmp, opts, root) = make_test_repo("pull-rebase-direct-ff");
        let base = commit_file(&opts, &root, "file", "one\n", "one");
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["-b", "ff"])).unwrap(),
            0
        );
        let target = commit_file(&opts, &root, "file", "two\n", "two");
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["main"])).unwrap(),
            0
        );

        // `Repo::open` uses an explicit git-dir, so the process cwd is not the
        // test repo; pass the worktree as an absolute path/URL remote.
        let remote = root.to_string_lossy().into_owned();
        let args = ["--rebase", remote.as_str(), "ff"];
        assert_eq!(cmd_pull(&opts, &v(&args)).unwrap(), 0);
        let repo = Repo::open(&opts).unwrap();
        assert_eq!(repo.refs().resolve("HEAD").unwrap(), Some(target));
        assert_ne!(base, target);
        let log = fs::read_to_string(root.join(".git/logs/HEAD")).unwrap();
        let last = log.lines().last().unwrap();
        let expected = format!("pull --rebase {} ff: Fast-forward", remote);
        assert!(
            last.ends_with(&expected),
            "unexpected reflog: {last}"
        );
    }

    #[test]
    fn pull_rebase_direct_fast_forward_applies_autostash() {
        let (_tmp, opts, root) = make_test_repo("pull-rebase-direct-ff-autostash");
        commit_file(&opts, &root, "keep", "clean\n", "one");
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["-b", "ff"])).unwrap(),
            0
        );
        let target = commit_file(&opts, &root, "file", "target\n", "two");
        assert_eq!(
            crate::cmd::worktree::run(&opts, "checkout", &v(&["main"])).unwrap(),
            0
        );
        fs::write(root.join("keep"), "dirty\n").unwrap();

        let remote = root.to_string_lossy().into_owned();
        let args = ["--rebase", "--autostash", remote.as_str(), "ff"];
        assert_eq!(cmd_pull(&opts, &v(&args)).unwrap(), 0);
        let repo = Repo::open(&opts).unwrap();
        assert_eq!(repo.refs().resolve("HEAD").unwrap(), Some(target));
        assert_eq!(fs::read_to_string(root.join("keep")).unwrap(), "dirty\n");
        let log = fs::read_to_string(root.join(".git/logs/HEAD")).unwrap();
        let last = log.lines().last().unwrap();
        let expected = format!("pull --rebase --autostash {} ff: Fast-forward", remote);
        assert!(
            last.ends_with(&expected),
            "unexpected reflog: {last}"
        );
    }
}
