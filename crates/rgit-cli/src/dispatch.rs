//! Subcommand registry, `[alias]` expansion with loop detection (pure `!git ...` aliases are
//! resolved in-process without spawning; every other `!` alias executes through the single
//! shell-process boundary), and routing to every `cmd::<module>::run`.

use crate::cli_util::CliError;
use crate::cmd;
use crate::env_helper;
use crate::global::{self, GlobalOpts};
use crate::repo::Repo;
use rgit_refs_config::Config;
use rgit_transport::{ProgramEnv, ProgramIo};
use std::path::PathBuf;

/// Maximum alias expansion depth before aborting.
const MAX_ALIAS_DEPTH: usize = 64;

/// Every built-in subcommand recognised by the CLI (strictly sorted & deduplicated).
///
/// Built-in commands take precedence over `[alias]` definitions; unknown names consult
/// `alias.<name>` before reporting upstream's `git: '<name>' is not a git command.` error.
pub const COMMANDS: &[&str] = &[
    "add",
    "am",
    "annotate",
    "apply",
    "archive",
    "bisect",
    "blame",
    "branch",
    "bundle",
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
    "fast-export",
    "fast-import",
    "fetch",
    "fetch-pack",
    "for-each-ref",
    "for-each-repo",
    "format-patch",
    "fsck",
    "gc",
    "grep",
    "hash-object",
    "help",
    "index-pack",
    "init",
    "init-db",
    "log",
    "ls-files",
    "ls-remote",
    "ls-tree",
    "merge",
    "merge-base",
    "merge-file",
    "merge-recursive",
    "merge-recursive-ours",
    "merge-recursive-theirs",
    "merge-tree",
    "mktag",
    "mktree",
    "mv",
    "name-rev",
    "notes",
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
    "replace",
    "rerere",
    "reset",
    "restore",
    "rev-list",
    "rev-parse",
    "revert",
    "rm",
    "send-pack",
    "shell",
    "shortlog",
    "show",
    "show-branch",
    "show-index",
    "show-ref",
    "sparse-checkout",
    "stash",
    "status",
    "stripspace",
    "switch",
    "symbolic-ref",
    "tag",
    "unpack-file",
    "unpack-objects",
    "update-index",
    "update-ref",
    "update-server-info",
    "upload-archive",
    "upload-pack",
    "var",
    "verify-pack",
    "version",
    "whatchanged",
    "worktree",
    "write-tree",
];

/// True when `name` is a recognised built-in subcommand.
pub fn is_known(name: &str) -> bool {
    COMMANDS.binary_search(&name).is_ok()
}

/// Result of resolving an alias chain against a [`Config`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AliasResolution {
    /// Expanded into a built-in (or `env--helper`) command with optional global option overlay.
    Command {
        overlay: Option<GlobalOpts>,
        command: String,
        args: Vec<String>,
    },
    /// Handled a trivial in-process shell builtin (e.g. `!true`, `!false`).
    BuiltinExit { code: i32, stdout: Option<String> },
    /// A general shell alias: execute `command` with `args` bound to `"$@"`.
    Shell { command: String, args: Vec<String> },
    /// No alias matched; command remains unknown.
    NotFound(String),
}

/// Expands `command` + `args` through `alias.<name>` entries in `config`, detecting cycles and
/// resolving in-process pure `!git ...` aliases without spawning any subprocess. General shell
/// aliases stop expansion and are returned as [`AliasResolution::Shell`] for the caller to run.
pub fn expand_alias(
    config: &Config,
    command: &str,
    args: &[String],
) -> Result<AliasResolution, CliError> {
    let mut cur_cmd = command.to_string();
    let mut cur_args: Vec<String> = args.to_vec();
    let mut overlay_acc: Option<GlobalOpts> = None;
    let mut seen: Vec<String> = Vec::new();

    loop {
        if is_known(&cur_cmd) || cur_cmd == "env--helper" {
            return Ok(AliasResolution::Command {
                overlay: overlay_acc,
                command: cur_cmd,
                args: cur_args,
            });
        }

        let key = format!("alias.{}", cur_cmd);
        let raw_alias = match config.get_raw(&key) {
            Some(Some(val)) => val,
            Some(None) => return Err(format_missing_alias_value_error(config, &cur_cmd)),
            None => return Ok(AliasResolution::NotFound(cur_cmd)),
        };

        let lower = cur_cmd.to_ascii_lowercase();
        if let Some(loop_idx) = seen
            .iter()
            .position(|prev| prev.to_ascii_lowercase() == lower)
        {
            return Err(format_alias_loop_error(&seen[loop_idx..]));
        }
        if seen.len() >= MAX_ALIAS_DEPTH {
            return Err(CliError::fatal(format!(
                "alias expansion depth exceeded for '{}'",
                command
            )));
        }
        seen.push(cur_cmd.clone());

        let trimmed = raw_alias.trim();
        if let Some(shell_cmd) = trimmed.strip_prefix('!') {
            match expand_bang_alias(shell_cmd, &cur_args)? {
                BangAction::GitInvocation {
                    overlay,
                    command: next_cmd,
                    args: next_args,
                } => {
                    overlay_acc = Some(match overlay_acc {
                        Some(prev) => prev.merge_overlay(&overlay),
                        None => overlay,
                    });
                    cur_cmd = next_cmd;
                    cur_args = next_args;
                    continue;
                }
                BangAction::BuiltinExit { code, stdout } => {
                    return Ok(AliasResolution::BuiltinExit { code, stdout });
                }
                BangAction::Shell { command, args } => {
                    return Ok(AliasResolution::Shell { command, args });
                }
            }
        }

        let tokens = split_cmdline(trimmed).map_err(|msg| {
            CliError::fatal(format!("bad alias.{} string: {}", cur_cmd, msg))
        })?;
        if tokens.is_empty() {
            return Err(CliError::fatal(format!(
                "bad alias.{} string: empty",
                cur_cmd
            )));
        }
        cur_cmd = tokens[0].clone();
        let mut combined = Vec::with_capacity(tokens.len() - 1 + cur_args.len());
        combined.extend(tokens.into_iter().skip(1));
        combined.extend(cur_args);
        cur_args = combined;
    }
}

enum BangAction {
    GitInvocation {
        overlay: GlobalOpts,
        command: String,
        args: Vec<String>,
    },
    BuiltinExit {
        code: i32,
        stdout: Option<String>,
    },
    Shell {
        command: String,
        args: Vec<String>,
    },
}

fn expand_bang_alias(shell_cmd: &str, user_args: &[String]) -> Result<BangAction, CliError> {
    let body = shell_cmd.trim();
    if body.is_empty() {
        return Ok(BangAction::BuiltinExit {
            code: 0,
            stdout: None,
        });
    }
    match body {
        "true" | ":" => {
            return Ok(BangAction::BuiltinExit {
                code: 0,
                stdout: None,
            })
        }
        "false" => {
            return Ok(BangAction::BuiltinExit {
                code: 1,
                stdout: None,
            })
        }
        _ => {}
    }

    // Support common shell-function wrapper: `f() { git ... "$@"; }; f`. Only a wrapper whose
    // entire body is a plain `git ...` invocation is safe to resolve in-process; anything else
    // (pipelines, redirections, multiple commands) must run through the shell.
    if let Some(inner) = strip_simple_shell_fn_wrapper(body) {
        if is_pure_git_invocation(inner, true) {
            return parse_inprocess_bang_command(inner, user_args, true);
        }
        return Ok(BangAction::Shell {
            command: body.to_string(),
            args: user_args.to_vec(),
        });
    }

    if is_pure_git_invocation(body, false) {
        return parse_inprocess_bang_command(body, user_args, false);
    }

    Ok(BangAction::Shell {
        command: body.to_string(),
        args: user_args.to_vec(),
    })
}

/// True when `body` is a single `git ...` command with no shell operators.
///
/// `from_fn_wrapper` allows `"$@"` / `$1`..`$9` positional substitution; outside a wrapper those
/// would be bound by the shell as well as appended by Git, so such bodies always execute.
fn is_pure_git_invocation(body: &str, from_fn_wrapper: bool) -> bool {
    let trimmed = body.trim();
    let first = trimmed.split_whitespace().next().unwrap_or("");
    let starts_with_git = matches!(first, "git" | "$GIT" | "${GIT}");
    if !starts_with_git {
        return false;
    }
    if trimmed
        .bytes()
        .any(|b| matches!(b, b';' | b'&' | b'|' | b'<' | b'>' | b'`' | b'\n' | b'\r'))
        || trimmed.contains("$(")
    {
        return false;
    }
    if !from_fn_wrapper {
        if trimmed.contains("$@") || trimmed.contains("${") {
            return false;
        }
        for n in 1..=9 {
            if trimmed.contains(&format!("${}", n)) {
                return false;
            }
        }
    }
    true
}

fn strip_simple_shell_fn_wrapper(body: &str) -> Option<&str> {
    // Matches `<name>() { <body>; }; <name>` or `<name>() { <body> }; <name>`
    let open_paren = body.find("()")?;
    let fn_name = body[..open_paren].trim();
    if fn_name.is_empty() || !fn_name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    let after_paren = body[open_paren + 2..].trim_start();
    let after_brace = after_paren.strip_prefix('{')?;
    let close_brace = after_brace.rfind('}')?;
    let tail = after_brace[close_brace + 1..].trim();
    let tail = tail.strip_prefix(';')?.trim();
    if tail != fn_name {
        return None;
    }
    let inner = after_brace[..close_brace].trim().trim_end_matches(';').trim();
    Some(inner)
}

fn parse_inprocess_bang_command(
    body: &str,
    user_args: &[String],
    from_fn_wrapper: bool,
) -> Result<BangAction, CliError> {
    let raw_tokens = split_cmdline(body)
        .map_err(|msg| CliError::fatal(format!("bad shell alias: {}", msg)))?;
    if raw_tokens.is_empty() {
        return Ok(BangAction::BuiltinExit {
            code: 0,
            stdout: None,
        });
    }

    // Substitute `$@` / `$1`..`$9` if inside a function wrapper; otherwise append user_args.
    let mut tokens: Vec<String> = Vec::new();
    let mut consumed_user_args = false;
    for tok in raw_tokens {
        if from_fn_wrapper && tok == "$@" {
            tokens.extend(user_args.iter().cloned());
            consumed_user_args = true;
        } else if from_fn_wrapper && tok.starts_with('$') && tok.len() == 2 {
            if let Some(d) = tok.as_bytes()[1].checked_sub(b'1') {
                if let Some(arg) = user_args.get(d as usize) {
                    tokens.push(arg.clone());
                }
                consumed_user_args = true;
                continue;
            }
            tokens.push(tok);
        } else {
            tokens.push(tok);
        }
    }
    if !from_fn_wrapper && !consumed_user_args {
        tokens.extend(user_args.iter().cloned());
    }

    let first = tokens[0].as_str();
    match first {
        "git" | "$GIT" | "${GIT}" => {
            let (overlay, maybe_cmd, rest) = global::parse(&tokens[1..])
                .map_err(|e| CliError::new(e.code, e.message))?;
            let Some(cmd_name) = maybe_cmd else {
                return Err(CliError::usage(global::USAGE));
            };
            Ok(BangAction::GitInvocation {
                overlay,
                command: cmd_name,
                args: rest,
            })
        }
        "true" | ":" => Ok(BangAction::BuiltinExit {
            code: 0,
            stdout: None,
        }),
        "false" => Ok(BangAction::BuiltinExit {
            code: 1,
            stdout: None,
        }),
        "echo" => {
            let line = format!("{}\n", tokens[1..].join(" "));
            Ok(BangAction::BuiltinExit {
                code: 0,
                stdout: Some(line),
            })
        }
        _ => Ok(BangAction::Shell {
            command: body.to_string(),
            args: user_args.to_vec(),
        }),
    }
}

fn format_alias_loop_error(cycle: &[String]) -> CliError {
    let mut msg = format!(
        "alias loop detected: expansion of '{}' does not terminate:",
        cycle[0]
    );
    if cycle.len() == 1 {
        msg.push_str(&format!("\n  {} <==", cycle[0]));
        msg.push_str(&format!("\n  {} ==>", cycle[0]));
    } else {
        for (idx, name) in cycle.iter().enumerate() {
            if idx == 0 {
                msg.push_str(&format!("\n  {} <==", name));
            } else if idx + 1 == cycle.len() {
                msg.push_str(&format!("\n  {} ==>", name));
            } else {
                msg.push_str(&format!("\n  {}", name));
            }
        }
    }
    CliError::fatal(msg)
}

/// Splits a Git alias command line following upstream `alias.c` `split_cmdline` rules
/// (`'...'`, `"..."` with `\\`/`\"`/`\n`/`\t`/`\b`, and unquoted backslash escapes).
pub fn split_cmdline(input: &str) -> Result<Vec<String>, &'static str> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            if in_token {
                out.push(std::mem::take(&mut cur));
                in_token = false;
            }
            i += 1;
            continue;
        }
        in_token = true;
        match b {
            b'\'' => {
                i += 1;
                let mut closed = false;
                while i < bytes.len() {
                    if bytes[i] == b'\'' {
                        i += 1;
                        closed = true;
                        break;
                    }
                    cur.push(bytes[i] as char);
                    i += 1;
                }
                if !closed {
                    return Err("unclosed quote");
                }
            }
            b'"' => {
                i += 1;
                let mut closed = false;
                while i < bytes.len() {
                    if bytes[i] == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    }
                    if bytes[i] == b'\\' {
                        i += 1;
                        if i >= bytes.len() {
                            return Err("cmdline ends with \\");
                        }
                        match bytes[i] {
                            b'n' => cur.push('\n'),
                            b't' => cur.push('\t'),
                            b'b' => cur.push('\x08'),
                            other => cur.push(other as char),
                        }
                        i += 1;
                    } else {
                        cur.push(bytes[i] as char);
                        i += 1;
                    }
                }
                if !closed {
                    return Err("unclosed quote");
                }
            }
            b'\\' => {
                i += 1;
                if i >= bytes.len() {
                    return Err("cmdline ends with \\");
                }
                cur.push(bytes[i] as char);
                i += 1;
            }
            _ => {
                // Preserve valid multi-byte UTF-8 sequences cleanly.
                let ch = input[i..].chars().next().unwrap();
                cur.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    if in_token {
        out.push(cur);
    }
    Ok(out)
}

/// Routes a built-in command name to its `cmd::<module>::run` handler.
///
/// Returns `None` only if `command` is not a recognised built-in.
pub fn route_builtin(
    opts: &GlobalOpts,
    command: &str,
    args: &[String],
) -> Option<Result<i32, CliError>> {
    match command {
        // Setup, config, ignore/attributes & metadata plumbing
        "init" | "init-db" | "config" | "var" | "version" | "help" | "for-each-repo"
        | "check-ignore"
        | "check-attr" | "stripspace" => Some(cmd::setup::run(opts, command, args)),

        // Reference plumbing
        "check-ref-format" | "symbolic-ref" | "update-ref" | "show-ref" | "for-each-ref"
        | "pack-refs" | "reflog" => Some(cmd::refs::run(opts, command, args)),

        // Object inspection & replacement plumbing
        "cat-file" | "replace" => Some(cmd::cat_file::run(opts, command, args)),

        // Object database plumbing
        "hash-object" | "mktree" | "mktag" | "write-tree" | "commit-tree" | "ls-tree"
        | "unpack-file" | "count-objects" | "fast-export" | "fast-import" | "notes" => {
            Some(cmd::odb::run(opts, command, args))
        }

        // Packfile plumbing
        "pack-objects" | "index-pack" | "unpack-objects" | "verify-pack" | "show-index"
        | "fsck" | "update-server-info" => Some(cmd::pack::run(opts, command, args)),

        // Database maintenance & repacking
        "repack" | "prune" | "prune-packed" | "gc" => {
            Some(cmd::prune_repack::run(opts, command, args))
        }

        // Index plumbing
        "update-index" | "read-tree" | "ls-files" | "checkout-index" => {
            Some(cmd::index::run(opts, command, args))
        }

        // Worktree porcelain
        "add" | "rm" | "mv" | "clean" | "status" | "checkout" | "switch" | "restore"
        | "sparse-checkout" | "worktree" | "commit" => Some(cmd::worktree::run(opts, command, args)),

        // Diff family
        "diff" | "diff-tree" | "diff-index" | "diff-files" => {
            Some(cmd::diff::run(opts, command, args))
        }

        // Apply, blame, grep, bisect
        "apply" => Some(cmd::apply::run(opts, args)),
        "blame" | "annotate" | "grep" | "bisect" => {
            Some(cmd::apply_blame_grep::run(opts, command, args))
        }

        // Revision walk, log, show & history
        "rev-parse" | "rev-list" | "merge-base" | "log" | "whatchanged" | "shortlog" | "show"
        | "name-rev" | "describe" | "show-branch" | "cherry" | "patch-id" | "format-patch" => {
            Some(cmd::rev::run(opts, command, args))
        }

        // Merge, reset, branch, tag, stash, rerere
        "merge"
        | "merge-file"
        | "merge-tree"
        | "merge-recursive"
        | "merge-recursive-ours"
        | "merge-recursive-theirs"
        | "reset"
        | "branch"
        | "tag"
        | "stash"
        | "rerere" => Some(cmd::merge::run(opts, command, args)),

        // Sequencer
        "cherry-pick" | "revert" | "rebase" | "am" => {
            Some(cmd::sequencer::run(opts, command, args))
        }

        // Transport, remotes, wire servers, archive, pull, shell
        "ls-remote" | "remote" | "clone" | "fetch" | "fetch-pack" | "send-pack" | "push"
        | "pull" | "upload-pack" | "receive-pack" | "upload-archive" | "archive" | "shell" => {
            Some(cmd::transport::run(opts, command, args))
        }

        // Bundle v2 creation/consumption (shares the transport-adjacent pack plumbing)
        "bundle" => Some(cmd::bundle::run(opts, args)),

        _ => None,
    }
}

/// Pretty-quotes a single argument for `GIT_TRACE` `run_command` output matching
/// upstream Git's `sq_quote_buf_pretty`: empty strings become `''`, plain safe
/// arguments remain unquoted, and arguments containing whitespace or shell
/// metacharacters are single-quoted with embedded `'` escaped as `'\''`.
fn sq_quote_pretty(arg: &str) -> String {
    if arg.is_empty() {
        return "''".to_string();
    }
    const OK_PUNCT: &[u8] = b"+,-./:=@^_";
    let needs_quote = !arg
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || OK_PUNCT.contains(&b));
    if !needs_quote {
        return arg.to_string();
    }
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('\'');
    for ch in arg.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Formats a `trace: run_command: ...` line for `GIT_TRACE=1` using upstream Git's
/// pretty single-quoting rules.
pub fn format_run_command_trace(program: &str, args: &[String]) -> String {
    let mut out = String::from("trace: run_command: ");
    out.push_str(&sq_quote_pretty(program));
    for arg in args {
        out.push(' ');
        out.push_str(&sq_quote_pretty(arg));
    }
    out.push('\n');
    out
}

/// Runs a subcommand (or expands a configured `[alias]`), returning the process exit code.
pub fn run(opts: &GlobalOpts, command: &str, args: &[String]) -> i32 {
    // Built-in commands always win over aliases.
    if let Some(res) = route_builtin(opts, command, args) {
        return finish_result(res);
    }

    // Consult `[alias]` from layered configuration (works both inside and outside a repo).
    let config = match Repo::open_with_config_only(opts) {
        Ok(cfg) => cfg,
        Err(err) => {
            err.print();
            return err.code;
        }
    };

    match expand_alias(&config, command, args) {
        Ok(AliasResolution::Command {
            overlay,
            command: target_cmd,
            args: target_args,
        }) => {
            let effective_opts = match overlay {
                Some(ov) => opts.merge_overlay(&ov),
                None => opts.clone(),
            };
            if target_cmd == "env--helper" {
                return env_helper::run(&target_args);
            }
            if let Some(res) = route_builtin(&effective_opts, &target_cmd, &target_args) {
                finish_result(res)
            } else {
                let trace_line =
                    format_run_command_trace(&format!("git-{}", target_cmd), &target_args);
                crate::repo::write_git_trace("GIT_TRACE", &trace_line);
                eprintln!(
                    "git: '{}' is not a git command. See 'git --help'.",
                    target_cmd
                );
                1
            }
        }
        Ok(AliasResolution::BuiltinExit { code, stdout }) => {
            if let Some(text) = stdout {
                print!("{}", text);
            }
            code
        }
        Ok(AliasResolution::Shell { command, args }) => {
            let (cwd, env) = shell_alias_context(opts);
            match cmd::exec::run_shell_line(
                &command,
                &args,
                cwd.as_deref(),
                &env,
                ProgramIo::INHERIT,
            ) {
                Ok(code) => code,
                Err(err) => {
                    err.print();
                    err.code
                }
            }
        }
        Ok(AliasResolution::NotFound(unknown)) => {
            let trace_line = format_run_command_trace(&format!("git-{}", unknown), args);
            crate::repo::write_git_trace("GIT_TRACE", &trace_line);
            eprintln!("git: '{}' is not a git command. See 'git --help'.", unknown);
            1
        }
        Err(err) => {
            err.print();
            err.code
        }
    }
}

fn format_missing_alias_value_error(config: &Config, alias_name: &str) -> CliError {
    let key_lower = format!("alias.{}", alias_name.to_ascii_lowercase());
    let origin_file = config
        .entries_with_origin()
        .into_iter()
        .rev()
        .find(|e| e.key == key_lower && e.value.is_none())
        .and_then(|e| e.file);

    let detail = match origin_file {
        Some(path) => {
            let line_no = std::fs::read_to_string(&path)
                .ok()
                .and_then(|text| find_bare_alias_line_in_config_text(&text, alias_name))
                .unwrap_or(1);
            let display_path = display_config_path_for_error(&path);
            format!("fatal: bad config line {} in file {}", line_no, display_path)
        }
        None => format!(
            "fatal: bad config variable 'alias.{}' in command line",
            alias_name
        ),
    };

    CliError::fatal(format!(
        "error: missing value for 'alias.{}'\n{}",
        alias_name, detail
    ))
}

fn find_bare_alias_line_in_config_text(text: &str, alias_name: &str) -> Option<usize> {
    let target = alias_name.to_ascii_lowercase();
    let mut in_alias_section = false;
    let mut last_match = None;

    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let mut s = raw_line.trim();
        if s.is_empty() || s.starts_with('#') || s.starts_with(';') {
            continue;
        }
        if s.starts_with('[') {
            if let Some(close) = s.find(']') {
                let header = s[1..close].trim();
                in_alias_section = header.eq_ignore_ascii_case("alias");
                s = s[close + 1..].trim();
                if s.is_empty() || s.starts_with('#') || s.starts_with(';') {
                    continue;
                }
            } else {
                continue;
            }
        }
        if !in_alias_section {
            continue;
        }
        let before_comment = s.split(['#', ';']).next().unwrap_or("").trim();
        if before_comment.contains('=') {
            continue;
        }
        if before_comment.eq_ignore_ascii_case(&target) {
            last_match = Some(line_no);
        }
    }
    last_match
}

fn display_config_path_for_error(path: &std::path::Path) -> String {
    if let Ok(cwd) = std::env::current_dir() {
        if let Ok(rel) = path.strip_prefix(&cwd) {
            return rel.display().to_string();
        }
        if let (Ok(cwd_c), Ok(path_c)) = (std::fs::canonicalize(&cwd), std::fs::canonicalize(path))
        {
            if let Ok(rel) = path_c.strip_prefix(&cwd_c) {
                return rel.display().to_string();
            }
        }
    }
    path.display().to_string()
}

fn finish_result(res: Result<i32, CliError>) -> i32 {
    match res {
        Ok(code) => code,
        Err(err) => {
            err.print();
            err.code
        }
    }
}

/// Working directory and environment for a general `!alias` shell command.
///
/// Git runs shell aliases from the repository top (or the git directory for a bare repo) and
/// exports only `GIT_PREFIX`; outside a repository it runs from the invocation directory with
/// an empty `GIT_PREFIX`. Caller-provided `GIT_DIR`/`GIT_WORK_TREE`/`GIT_INDEX_FILE` values are
/// inherited untouched and never synthesized.
fn shell_alias_context(opts: &GlobalOpts) -> (Option<PathBuf>, ProgramEnv) {
    let mut start = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for dir in &opts.chdirs {
        if dir.as_os_str().is_empty() {
            continue;
        }
        start = if dir.is_absolute() {
            dir.clone()
        } else {
            start.join(dir)
        };
    }

    // `Repo::open_at` applies `-C` itself, so strip the already-applied chdirs.
    let mut no_chdir = opts.clone();
    no_chdir.chdirs.clear();
    match Repo::open_at(&no_chdir, &start) {
        Ok(repo) => {
            let cwd = repo
                .work_tree()
                .map(|p| p.to_path_buf())
                .unwrap_or_else(|_| repo.paths().git_dir().to_path_buf());
            (Some(cwd), cmd::exec::extension_env(&repo, &[]))
        }
        Err(_) => {
            let mut env = ProgramEnv::default();
            env.with("GIT_PREFIX", "");
            (Some(start), env)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn registry_is_sorted_unique_and_every_command_routes() {
        let mut sorted = COMMANDS.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, COMMANDS.to_vec());
        let mut dedup = COMMANDS.to_vec();
        dedup.dedup();
        assert_eq!(dedup.len(), COMMANDS.len());

        // Verify all required newly added commands are registered.
        for req in [
            "log",
            "whatchanged",
            "mktree",
            "mktag",
            "for-each-repo",
            "merge-recursive",
            "merge-recursive-ours",
            "merge-recursive-theirs",
            "unpack-file",
            "format-patch",
            "am",
            "rerere",
            "fast-export",
            "fast-import",
            "notes",
            "stripspace",
            "shell",
        ] {
            assert!(is_known(req), "missing command '{}'", req);
        }

        // Verify EVERY entry in COMMANDS has a concrete route in route_builtin.
        let opts = GlobalOpts::default();
        for &cmd_name in COMMANDS {
            assert!(
                route_builtin(&opts, cmd_name, &[]).is_some(),
                "command '{}' is in COMMANDS but missing from route_builtin",
                cmd_name
            );
        }
    }

    #[test]
    fn unknown_commands_report_error() {
        assert!(is_known("status"));
        assert!(!is_known("definitely-not-a-command"));
        let code = run(&GlobalOpts::default(), "definitely-not-a-command", &[]);
        assert_eq!(code, 1);
    }

    #[test]
    fn alias_expansion_chaining_and_quoting() {
        let mut cfg = Config::parse(
            "[alias]\n\
             \tst = status --short\n\
             \tco = checkout\n\
             \tcob = co -b\n\
             \tcm = commit -m 'hello world'\n\
             \tstatus = log\n",
        )
        .unwrap();
        cfg.add_command_override("alias.cm2", Some("commit -m \"hello world\""));

        // Simple alias + user args
        let res = expand_alias(&cfg, "st", &v(&["-b"])).unwrap();
        assert_eq!(
            res,
            AliasResolution::Command {
                overlay: None,
                command: "status".into(),
                args: v(&["--short", "-b"]),
            }
        );

        // Chained alias (`cob` -> `co -b` -> `checkout -b`)
        let res2 = expand_alias(&cfg, "cob", &v(&["feat"])).unwrap();
        assert_eq!(
            res2,
            AliasResolution::Command {
                overlay: None,
                command: "checkout".into(),
                args: v(&["-b", "feat"]),
            }
        );

        // Quoted argument preserved as single arg (both single-quoted and double-quoted)
        let res3 = expand_alias(&cfg, "cm", &[]).unwrap();
        assert_eq!(
            res3,
            AliasResolution::Command {
                overlay: None,
                command: "commit".into(),
                args: v(&["-m", "hello world"]),
            }
        );
        let res3b = expand_alias(&cfg, "cm2", &[]).unwrap();
        assert_eq!(res3b, res3);

        // Built-in takes precedence over alias
        let res4 = expand_alias(&cfg, "status", &[]).unwrap();
        assert_eq!(
            res4,
            AliasResolution::Command {
                overlay: None,
                command: "status".into(),
                args: Vec::new(),
            }
        );
    }

    #[test]
    fn alias_loop_detection() {
        let cfg = Config::parse(
            "[alias]\n\
             \tselfloop = selfloop\n\
             \ta = b\n\
             \tb = c\n\
             \tc = a\n",
        )
        .unwrap();

        let err1 = expand_alias(&cfg, "selfloop", &[]).unwrap_err();
        assert_eq!(err1.code, 128);
        assert!(err1.message.contains("alias loop detected"));

        let err2 = expand_alias(&cfg, "a", &[]).unwrap_err();
        assert_eq!(err2.code, 128);
        assert!(err2.message.contains("alias loop detected"));
        assert!(err2.message.contains("a <=="));
        assert!(err2.message.contains("c ==>"));
    }

    #[test]
    fn bang_git_in_process_aliases() {
        let mut cfg = Config::parse(
            "[alias]\n\
             \tlg = !git -c core.pager=cat log --oneline\n\
             \tfn = \"!f() { git rev-parse \\\"$@\\\"; }; f\"\n\
             \tok = !true\n\
             \tsh = !echo hi | cat\n\
             \tbad = !git\n\
             \tbroken = 'unterminated\n",
        )
        .unwrap();
        cfg.add_command_override("alias.broken2", Some("\"unterminated"));

        let res = expand_alias(&cfg, "lg", &v(&["-n", "5"])).unwrap();
        match res {
            AliasResolution::Command {
                overlay,
                command,
                args,
            } => {
                assert_eq!(command, "log");
                assert_eq!(args, v(&["--oneline", "-n", "5"]));
                let ov = overlay.expect("overlay");
                assert_eq!(
                    ov.config_overrides,
                    vec![("core.pager".to_string(), Some("cat".to_string()))]
                );
            }
            other => panic!("unexpected {:?}", other),
        }

        let res_fn = expand_alias(&cfg, "fn", &v(&["HEAD"])).unwrap();
        assert_eq!(
            res_fn,
            AliasResolution::Command {
                overlay: Some(GlobalOpts::default()),
                command: "rev-parse".into(),
                args: v(&["HEAD"]),
            }
        );

        assert_eq!(
            expand_alias(&cfg, "ok", &[]).unwrap(),
            AliasResolution::BuiltinExit {
                code: 0,
                stdout: None,
            }
        );

        assert_eq!(
            expand_alias(&cfg, "sh", &v(&["extra"])).unwrap(),
            AliasResolution::Shell {
                command: "echo hi | cat".into(),
                args: v(&["extra"]),
            }
        );

        assert_eq!(expand_alias(&cfg, "broken", &[]).unwrap_err().code, 128);
        assert_eq!(expand_alias(&cfg, "broken2", &[]).unwrap_err().code, 128);
    }

    #[test]
    fn split_cmdline_handles_quotes_and_escapes() {
        assert_eq!(
            split_cmdline("commit -m 'a b' \"c\\nd\" e\\ f").unwrap(),
            v(&["commit", "-m", "a b", "c\nd", "e f"])
        );
        assert!(split_cmdline("commit -m 'unclosed").is_err());
        assert!(split_cmdline("commit \\").is_err());
    }

    #[test]
    fn format_run_command_trace_quotes_args_like_upstream() {
        // Exact `t0014.4` invocation: `git frotz a "" b " " c`
        assert_eq!(
            format_run_command_trace("git-frotz", &v(&["a", "", "b", " ", "c"])),
            "trace: run_command: git-frotz a '' b ' ' c\n"
        );
        // Embedded single quotes, whitespace, shell metacharacters, and safe plain args.
        assert_eq!(
            format_run_command_trace(
                "git-custom",
                &v(&[
                    "plain/path-1.2_ok",
                    "hello world",
                    "it's",
                    "'",
                    "$HOME",
                    "+,-./:=@^_",
                ])
            ),
            "trace: run_command: git-custom plain/path-1.2_ok 'hello world' 'it'\\''s' ''\\''' '$HOME' +,-./:=@^_\n"
        );
    }

    #[test]
    fn bare_alias_key_reports_missing_value_with_file_and_line() {
        let mut tmp = std::env::temp_dir();
        tmp.push(format!(
            "rgit-dispatch-bare-alias-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let cfg_path = tmp.join("config");
        std::fs::write(&cfg_path, "[alias]\n\tbr\n").unwrap();

        let cfg = Config::from_file(&cfg_path).unwrap();
        let err = expand_alias(&cfg, "br", &[]).unwrap_err();
        assert_eq!(err.code, 128);
        assert!(
            err.message.contains("missing value for 'alias.br'"),
            "unexpected error: {}",
            err.message
        );
        assert!(
            err.message.contains("fatal: bad config line 2 in file "),
            "unexpected error: {}",
            err.message
        );
        assert!(
            err.message.contains("config"),
            "unexpected error: {}",
            err.message
        );

        // Command-line bare alias (`-c alias.br`) also exits 128 with missing value message.
        let mut cli_cfg = Config::new();
        cli_cfg.add_command_override("alias.br", None);
        let cli_err = expand_alias(&cli_cfg, "br", &[]).unwrap_err();
        assert_eq!(cli_err.code, 128);
        assert!(cli_err.message.contains("missing value for 'alias.br'"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
