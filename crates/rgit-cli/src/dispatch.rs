//! Subcommand registry and dispatch.

use crate::global::GlobalOpts;

/// Every subcommand the CLI recognises.
///
/// A name in this list is a *known* command: unknown names must produce upstream's
/// `git: '<name>' is not a git command.` error, while known commands dispatch to their
/// implementation.
pub const COMMANDS: &[&str] = &[
    "add",
    "annotate",
    "apply",
    "archive",
    "bisect",
    "blame",
    "branch",
    "cat-file",
    "check-attr",
    "check-ignore",
    "check-ref-format",
    "checkout",
    "checkout-index",
    "cherry",
    "cherry-pick",
    "clean",
    "clone",
    "commit",
    "commit-tree",
    "config",
    "count-objects",
    "describe",
    "diff",
    "diff-files",
    "diff-index",
    "diff-tree",
    "fetch",
    "fetch-pack",
    "for-each-ref",
    "fsck",
    "gc",
    "grep",
    "hash-object",
    "help",
    "index-pack",
    "init",
    "ls-files",
    "ls-remote",
    "ls-tree",
    "merge",
    "merge-base",
    "merge-file",
    "merge-tree",
    "mv",
    "name-rev",
    "pack-objects",
    "pack-refs",
    "patch-id",
    "prune",
    "prune-packed",
    "pull",
    "push",
    "read-tree",
    "rebase",
    "receive-pack",
    "reflog",
    "remote",
    "repack",
    "reset",
    "restore",
    "rev-list",
    "rev-parse",
    "revert",
    "rm",
    "send-pack",
    "show",
    "show-branch",
    "show-index",
    "show-ref",
    "stash",
    "status",
    "switch",
    "symbolic-ref",
    "tag",
    "unpack-objects",
    "update-index",
    "update-ref",
    "update-server-info",
    "upload-archive",
    "upload-pack",
    "var",
    "verify-pack",
    "version",
    "worktree",
    "write-tree",
];

/// True when `name` is a recognised subcommand.
pub fn is_known(name: &str) -> bool {
    COMMANDS.contains(&name)
}

/// Runs a subcommand, returning the process exit code.
pub fn run(_opts: &GlobalOpts, command: &str, _args: &[String]) -> i32 {
    if !is_known(command) {
        eprintln!("git: '{}' is not a git command. See 'git --help'.", command);
        return 1;
    }
    eprintln!("fatal: '{}' is not implemented yet", command);
    129
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_is_sorted_and_unique() {
        let mut sorted = COMMANDS.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, COMMANDS.to_vec());
        let mut dedup = COMMANDS.to_vec();
        dedup.dedup();
        assert_eq!(dedup.len(), COMMANDS.len());
    }

    #[test]
    fn unknown_commands_report_error() {
        assert!(is_known("status"));
        assert!(!is_known("definitely-not-a-command"));
        let code = run(&GlobalOpts::default(), "definitely-not-a-command", &[]);
        assert_eq!(code, 1);
    }
}
