//! `git pull` orchestration: remote fetch followed by merge or rebase.
//!
//! ## Ownership boundaries
//! - This module owns the `pull` command surface: [`cmd_pull`], the
//!   [`PullInvocation`] option/value object, and [`PullRebaseMode`].
//! - [`crate::cmd::fetch`] owns fetch planning, refspec resolution, `FETCH_HEAD`
//!   writing, and the transfer call itself; `pull` only chooses the remote /
//!   refspec arguments and asks [`crate::cmd::fetch::run_single_fetch`] to run.
//! - [`crate::cmd::merge`] owns `merge_after_fetch` and the `pull`-specific
//!   [`crate::cmd::merge::PullMergeOpts`] transport (ff policy, shortlog,
//!   signoff, cleanup, autostash, reflog action).
//! - [`crate::cmd::rebase`] owns `rebase_after_fetch` and
//!   [`crate::cmd::rebase::PullRebaseOpts`] (rebase-merges, interactive,
//!   autostash, fork-point range base, force).
//! - Stash, commit-message cleanup/trailer, and reset primitives stay in
//!   [`crate::cmd::stash`], [`crate::cmd::commit`], and
//!   [`crate::cmd::reset`]; `pull` reuses them through the merge/rebase hooks
//!   instead of duplicating commit or worktree logic here.
//! - [`crate::cmd::transport`] keeps the shared transfer foundation and only
//!   delegates the `"pull"` command name to [`cmd_pull`].

use crate::cli_util::CliError;
use crate::cmd::fetch::run_single_fetch;
use crate::cmd::merge::{merge_after_fetch, PullMergeOpts};
use crate::cmd::rebase::{rebase_after_fetch, PullRebaseOpts};
use crate::cmd::transport::current_branch_short;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{checkout_tree, CheckoutTreeOptions, Index, IndexWriteOptions};
use rgit_refs_config::{Head, RefName};
use rgit_transport::{FetchOptions, Remote};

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

    // Refuse pull if an unfinished merge or cherry-pick is active.
    if repo.paths().git_dir().join("MERGE_HEAD").exists() {
        return Err(CliError::fatal(
            "You have not concluded your merge (MERGE_HEAD exists).",
        ));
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

    // Determine remote & fetch refspecs.
    let (remote_name, refspecs): (String, Vec<String>) = if let Some(first) = inv.positionals.first() {
        (first.clone(), inv.positionals[1..].to_vec())
    } else {
        let Some(ref br) = cur_branch else {
            return Err(CliError::fatal(
                "You are not currently on a branch.\nPlease specify which branch you want to merge with.",
            ));
        };
        let branch_remote = repo.config().get(&format!("branch.{}.remote", br));
        let branch_merge = repo.config().get(&format!("branch.{}.merge", br));
        if branch_remote.is_none() || branch_merge.is_none() {
            return Err(CliError::new(
                1,
                format!(
                    "There is no tracking information for the current branch.\nPlease specify which branch you want to merge with."
                ),
            ));
        }
        (branch_remote.unwrap(), Vec::new())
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
    };

    if inv.all {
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
            )?;
            first = false;
        }
    } else {
        run_single_fetch(
            &repo,
            &remote_name,
            &refspecs,
            &fopts,
            inv.no_tags,
            &[],
            false,
            inv.append,
            inv.set_upstream,
            inv.quiet,
            inv.verbose,
            false,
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
    let Some((fetch_head_oid, fetch_desc)) = merge_entries.first().cloned() else {
        return Err(CliError::new(
            1,
            "Your configuration specifies to merge with a ref from the remote, but no such ref was fetched.",
        ));
    };

    // Special case: Unborn HEAD (pulling into an empty repository) fast-forwards directly.
    if let Head::Unborn { refname } = repo.refs().read_head()? {
        let r = RefName::new(&refname)?;
        repo.refs().update_no_deref(
            &r,
            &fetch_head_oid,
            None,
            Some(&format!("{}: Fast-forward", inv.reflog_action)),
        )?;
        let mut index = Index::new();
        checkout_tree(
            repo.paths(),
            repo.odb(),
            &mut index,
            None,
            &fetch_head_oid,
            &CheckoutTreeOptions::forced(),
        )?;
        index.write(repo.index_path(), &IndexWriteOptions::default())?;
        return Ok(0);
    }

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
                reflog_action: Some(inv.reflog_action),
            };
            merge_after_fetch(&mut repo, &fetch_head_oid, &label, &mopts)
        }
        PullRebaseMode::True | PullRebaseMode::Merges | PullRebaseMode::Interactive => {
            let ropts = PullRebaseOpts {
                rebase_merges: rebase_mode == PullRebaseMode::Merges,
                interactive: rebase_mode == PullRebaseMode::Interactive,
                autostash: inv.autostash.unwrap_or(false),
                onto: None,
                quiet: inv.quiet,
                verbose: inv.verbose,
                strategy: inv.strategy,
                strategy_options: inv.strategy_opts,
                range_base: None,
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
}
