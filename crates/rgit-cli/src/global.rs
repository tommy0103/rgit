//! Global (`git` level) option parsing.
//!
//! Global flags are consumed until the first non-option argument, which names the subcommand.
//! Everything after the subcommand belongs to that subcommand.

use rgit_refs_config::PathspecOptions;
use std::path::PathBuf;

/// Parsed global options.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlobalOpts {
    /// `-C <dir>` occurrences, applied in order (each relative to the previous one).
    pub chdirs: Vec<PathBuf>,
    /// `-c key[=value]` and `--config-env=key=ENVVAR` overrides, in order.
    pub config_overrides: Vec<(String, Option<String>)>,
    /// `--git-dir=<dir>` / `--git-dir <dir>`.
    pub git_dir: Option<PathBuf>,
    /// `--work-tree=<dir>` / `--work-tree <dir>`.
    pub work_tree: Option<PathBuf>,
    /// `--bare`.
    pub bare: bool,
    /// `-p` / `--paginate`.
    pub paginate: bool,
    /// `-P` / `--no-pager`.
    pub no_pager: bool,
    /// `--no-optional-locks`.
    pub no_optional_locks: bool,
    /// `--literal-pathspecs`.
    pub literal_pathspecs: bool,
    /// `--glob-pathspecs`.
    pub glob_pathspecs: bool,
    /// `--noglob-pathspecs`.
    pub noglob_pathspecs: bool,
    /// `--icase-pathspecs`.
    pub icase_pathspecs: bool,
    /// `--no-replace-objects`.
    pub no_replace_objects: bool,
    /// `--namespace=<name>`.
    pub namespace: Option<String>,
    /// `--super-prefix=<path>`.
    pub super_prefix: Option<String>,
    /// Bare `--exec-path` (print the exec path and exit).
    pub print_exec_path: bool,
    /// `--exec-path=<dir>` (override the exec path; prints and exits if no subcommand).
    pub exec_path: Option<String>,
    /// `--html-path`.
    pub show_html_path: bool,
    /// `--man-path`.
    pub show_man_path: bool,
    /// `--info-path`.
    pub show_info_path: bool,
    /// `-v` / `--version`.
    pub show_version: bool,
    /// `-h` / `--help`.
    pub show_help: bool,
}

impl GlobalOpts {
    /// Merges CLI `--no-optional-locks` with `GIT_OPTIONAL_LOCKS` (default `true`).
    pub fn effective_no_optional_locks(&self) -> bool {
        if self.no_optional_locks {
            return true;
        }
        matches!(env_bool("GIT_OPTIONAL_LOCKS"), Some(false))
    }

    /// Merges CLI `--no-replace-objects` with `GIT_NO_REPLACE_OBJECTS`.
    ///
    /// Upstream Git disables replace refs whenever `GIT_NO_REPLACE_OBJECTS` is set in the
    /// environment (even to `"0"` or `""`).
    pub fn effective_no_replace_objects(&self) -> bool {
        self.no_replace_objects || std::env::var_os("GIT_NO_REPLACE_OBJECTS").is_some()
    }

    /// Merges CLI `--namespace` with `GIT_NAMESPACE`.
    pub fn effective_namespace(&self) -> Option<String> {
        self.namespace
            .clone()
            .or_else(|| std::env::var("GIT_NAMESPACE").ok().filter(|v| !v.is_empty()))
    }

    /// Merges CLI `--super-prefix` with `GIT_SUPER_PREFIX`.
    pub fn effective_super_prefix(&self) -> Option<String> {
        self.super_prefix
            .clone()
            .or_else(|| std::env::var("GIT_SUPER_PREFIX").ok().filter(|v| !v.is_empty()))
    }

    /// Builds [`PathspecOptions`] combining CLI flags with `GIT_*_PATHSPECS` env vars.
    pub fn effective_pathspec_options(&self, prefix: Option<String>) -> PathspecOptions {
        PathspecOptions {
            literal: self.literal_pathspecs
                || matches!(env_bool("GIT_LITERAL_PATHSPECS"), Some(true)),
            glob: self.glob_pathspecs || matches!(env_bool("GIT_GLOB_PATHSPECS"), Some(true)),
            noglob: self.noglob_pathspecs || matches!(env_bool("GIT_NOGLOB_PATHSPECS"), Some(true)),
            icase: self.icase_pathspecs || matches!(env_bool("GIT_ICASE_PATHSPECS"), Some(true)),
            prefix,
        }
    }

    /// Merges a secondary `GlobalOpts` (e.g. from an in-process `!git ...` alias) on top of
    /// `self`, preserving chdir and config override ordering.
    pub fn merge_overlay(&self, overlay: &GlobalOpts) -> GlobalOpts {
        let mut merged = self.clone();
        merged.chdirs.extend(overlay.chdirs.iter().cloned());
        merged
            .config_overrides
            .extend(overlay.config_overrides.iter().cloned());
        if overlay.git_dir.is_some() {
            merged.git_dir = overlay.git_dir.clone();
        }
        if overlay.work_tree.is_some() {
            merged.work_tree = overlay.work_tree.clone();
        }
        if overlay.bare {
            merged.bare = true;
        }
        if overlay.paginate {
            merged.paginate = true;
            merged.no_pager = false;
        }
        if overlay.no_pager {
            merged.no_pager = true;
            merged.paginate = false;
        }
        if overlay.no_optional_locks {
            merged.no_optional_locks = true;
        }
        if overlay.literal_pathspecs {
            merged.literal_pathspecs = true;
        }
        if overlay.glob_pathspecs {
            merged.glob_pathspecs = true;
        }
        if overlay.noglob_pathspecs {
            merged.noglob_pathspecs = true;
        }
        if overlay.icase_pathspecs {
            merged.icase_pathspecs = true;
        }
        if overlay.no_replace_objects {
            merged.no_replace_objects = true;
        }
        if overlay.namespace.is_some() {
            merged.namespace = overlay.namespace.clone();
        }
        if overlay.super_prefix.is_some() {
            merged.super_prefix = overlay.super_prefix.clone();
        }
        if overlay.exec_path.is_some() {
            merged.exec_path = overlay.exec_path.clone();
        }
        merged
    }
}

/// Parses a Git boolean environment variable (`true`/`yes`/`on`/`1` vs `false`/`no`/`off`/`0`/empty).
pub fn env_bool(name: &str) -> Option<bool> {
    let val = std::env::var(name).ok()?;
    parse_bool_str(&val)
}

/// Parses a Git boolean string value.
pub fn parse_bool_str(val: &str) -> Option<bool> {
    match val.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Some(true),
        "false" | "no" | "off" | "0" | "" => Some(false),
        other => other.parse::<i64>().ok().map(|n| n != 0),
    }
}

/// Why global option parsing failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    /// Message to print (without a trailing newline).
    pub message: String,
    /// Process exit code (`129` for usage/option errors, `128` for fatal env errors).
    pub code: i32,
}

impl ParseError {
    fn usage(message: impl Into<String>) -> Self {
        ParseError {
            message: message.into(),
            code: 129,
        }
    }

    fn fatal(message: impl Into<String>) -> Self {
        ParseError {
            message: message.into(),
            code: 128,
        }
    }
}

/// Splits `args` (excluding `argv[0]`) into global options and the subcommand invocation.
///
/// Returns `Ok((opts, command, rest))` where `command` is the first non-option argument.
pub fn parse(args: &[String]) -> Result<(GlobalOpts, Option<String>, Vec<String>), ParseError> {
    parse_with_env(args, |key| std::env::var(key).ok())
}

/// Pure testable variant of [`parse`] that resolves `--config-env` using `env_lookup`.
pub fn parse_with_env<F>(
    args: &[String],
    mut env_lookup: F,
) -> Result<(GlobalOpts, Option<String>, Vec<String>), ParseError>
where
    F: FnMut(&str) -> Option<String>,
{
    let mut opts = GlobalOpts::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-C" => {
                let dir = args
                    .get(i + 1)
                    .ok_or_else(|| ParseError::usage("no directory given for -C"))?;
                opts.chdirs.push(PathBuf::from(dir));
                i += 2;
            }
            "-c" => {
                let kv = args
                    .get(i + 1)
                    .ok_or_else(|| ParseError::usage("-c expects a configuration string"))?;
                push_config_override(&mut opts, kv)?;
                i += 2;
            }
            "--config-env" => {
                let spec = args
                    .get(i + 1)
                    .ok_or_else(|| ParseError::usage("no config key given for --config-env"))?;
                push_config_env(&mut opts, spec, &mut env_lookup)?;
                i += 2;
            }
            "--git-dir" => {
                let dir = args
                    .get(i + 1)
                    .ok_or_else(|| ParseError::usage("no directory given for --git-dir"))?;
                opts.git_dir = Some(PathBuf::from(dir));
                i += 2;
            }
            "--work-tree" => {
                let dir = args
                    .get(i + 1)
                    .ok_or_else(|| ParseError::usage("no directory given for --work-tree"))?;
                opts.work_tree = Some(PathBuf::from(dir));
                i += 2;
            }
            "--namespace" => {
                let ns = args
                    .get(i + 1)
                    .ok_or_else(|| ParseError::usage("no namespace given for --namespace"))?;
                opts.namespace = Some(ns.clone());
                i += 2;
            }
            "--super-prefix" => {
                let sp = args
                    .get(i + 1)
                    .ok_or_else(|| ParseError::usage("no prefix given for --super-prefix"))?;
                opts.super_prefix = Some(sp.clone());
                i += 2;
            }
            "--bare" => {
                opts.bare = true;
                i += 1;
            }
            "--no-pager" | "-P" => {
                opts.no_pager = true;
                opts.paginate = false;
                i += 1;
            }
            "--paginate" | "-p" => {
                opts.paginate = true;
                opts.no_pager = false;
                i += 1;
            }
            "--no-optional-locks" => {
                opts.no_optional_locks = true;
                i += 1;
            }
            "--literal-pathspecs" => {
                opts.literal_pathspecs = true;
                i += 1;
            }
            "--glob-pathspecs" => {
                opts.glob_pathspecs = true;
                i += 1;
            }
            "--noglob-pathspecs" => {
                opts.noglob_pathspecs = true;
                i += 1;
            }
            "--icase-pathspecs" => {
                opts.icase_pathspecs = true;
                i += 1;
            }
            "--no-replace-objects" => {
                opts.no_replace_objects = true;
                i += 1;
            }
            "--exec-path" => {
                opts.print_exec_path = true;
                i += 1;
            }
            "--html-path" => {
                opts.show_html_path = true;
                i += 1;
            }
            "--man-path" => {
                opts.show_man_path = true;
                i += 1;
            }
            "--info-path" => {
                opts.show_info_path = true;
                i += 1;
            }
            "--version" | "-v" => {
                opts.show_version = true;
                i += 1;
            }
            "--help" | "-h" => {
                opts.show_help = true;
                i += 1;
            }
            "--" => {
                i += 1;
                break;
            }
            other if other.starts_with("--git-dir=") => {
                opts.git_dir = Some(PathBuf::from(&other["--git-dir=".len()..]));
                i += 1;
            }
            other if other.starts_with("--work-tree=") => {
                opts.work_tree = Some(PathBuf::from(&other["--work-tree=".len()..]));
                i += 1;
            }
            other if other.starts_with("--exec-path=") => {
                opts.exec_path = Some(other["--exec-path=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--namespace=") => {
                opts.namespace = Some(other["--namespace=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--super-prefix=") => {
                opts.super_prefix = Some(other["--super-prefix=".len()..].to_string());
                i += 1;
            }
            other if other.starts_with("--config-env=") => {
                let spec = &other["--config-env=".len()..];
                push_config_env(&mut opts, spec, &mut env_lookup)?;
                i += 1;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(ParseError::usage(format!("unknown option: {}", other)));
            }
            _ => break,
        }
    }
    let command = args.get(i).cloned();
    let rest = if command.is_some() {
        args[i + 1..].to_vec()
    } else {
        Vec::new()
    };
    Ok((opts, command, rest))
}

fn push_config_override(opts: &mut GlobalOpts, kv: &str) -> Result<(), ParseError> {
    match kv.split_once('=') {
        Some((k, v)) => {
            if k.is_empty() {
                return Err(ParseError::fatal("empty config key in -c"));
            }
            opts.config_overrides
                .push((k.to_string(), Some(v.to_string())));
        }
        None => {
            if kv.is_empty() {
                return Err(ParseError::fatal("empty config key in -c"));
            }
            opts.config_overrides.push((kv.to_string(), None));
        }
    }
    Ok(())
}

fn push_config_env<F>(opts: &mut GlobalOpts, spec: &str, env_lookup: &mut F) -> Result<(), ParseError>
where
    F: FnMut(&str) -> Option<String>,
{
    let Some((key, env_name)) = spec.split_once('=') else {
        return Err(ParseError::fatal(format!(
            "invalid config format: {}",
            spec
        )));
    };
    if key.is_empty() {
        return Err(ParseError::fatal(format!(
            "missing config key in --config-env={}",
            spec
        )));
    }
    if env_name.is_empty() {
        return Err(ParseError::fatal(format!(
            "missing environment variable name for configuration '{}'",
            key
        )));
    }
    match env_lookup(env_name) {
        Some(val) => {
            opts.config_overrides.push((key.to_string(), Some(val)));
            Ok(())
        }
        None => Err(ParseError::fatal(format!(
            "missing environment variable '{}' for configuration '{}'",
            env_name, key
        ))),
    }
}

/// The usage banner printed for a bare `git` invocation.
pub const USAGE: &str = "usage: git [-v | --version] [-C <path>] [-c <name>=<value>]\n           [--exec-path[=<path>]] [--html-path] [--man-path] [--info-path]\n           [-p | --paginate | -P | --no-pager] [--no-replace-objects] [--bare]\n           [--git-dir=<path>] [--work-tree=<path>] [--namespace=<name>]\n           [--super-prefix=<path>] [--config-env=<name>=<envvar>]\n           <command> [<args>]";

#[cfg(test)]
mod tests {
    use super::*;

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_command_and_rest() {
        let (opts, cmd, rest) = parse(&v(&["status", "--porcelain"])).expect("parse");
        assert_eq!(cmd.as_deref(), Some("status"));
        assert_eq!(rest, v(&["--porcelain"]));
        assert_eq!(opts, GlobalOpts::default());
    }

    #[test]
    fn parses_all_global_flags() {
        let (opts, cmd, rest) = parse_with_env(
            &v(&[
                "-C",
                "sub",
                "-C",
                "sub2",
                "-c",
                "core.bare=false",
                "-c",
                "core.flag",
                "--config-env=user.name=TEST_USER",
                "--config-env",
                "user.email=TEST_EMAIL",
                "--git-dir=/tmp/g",
                "--work-tree=/tmp/w",
                "--bare",
                "-p",
                "-P",
                "--no-optional-locks",
                "--literal-pathspecs",
                "--glob-pathspecs",
                "--noglob-pathspecs",
                "--icase-pathspecs",
                "--no-replace-objects",
                "--namespace=ns1",
                "--super-prefix=sp/",
                "commit",
                "-m",
                "x",
            ]),
            |k| match k {
                "TEST_USER" => Some("Alice".to_string()),
                "TEST_EMAIL" => Some("alice@example.com".to_string()),
                _ => None,
            },
        )
        .expect("parse");
        assert_eq!(opts.chdirs, vec![PathBuf::from("sub"), PathBuf::from("sub2")]);
        assert_eq!(
            opts.config_overrides,
            vec![
                ("core.bare".to_string(), Some("false".to_string())),
                ("core.flag".to_string(), None),
                ("user.name".to_string(), Some("Alice".to_string())),
                ("user.email".to_string(), Some("alice@example.com".to_string())),
            ]
        );
        assert_eq!(opts.git_dir, Some(PathBuf::from("/tmp/g")));
        assert_eq!(opts.work_tree, Some(PathBuf::from("/tmp/w")));
        assert!(opts.bare);
        assert!(opts.no_pager);
        assert!(!opts.paginate);
        assert!(opts.no_optional_locks);
        assert!(opts.literal_pathspecs);
        assert!(opts.glob_pathspecs);
        assert!(opts.noglob_pathspecs);
        assert!(opts.icase_pathspecs);
        assert!(opts.no_replace_objects);
        assert_eq!(opts.namespace.as_deref(), Some("ns1"));
        assert_eq!(opts.super_prefix.as_deref(), Some("sp/"));
        assert_eq!(cmd.as_deref(), Some("commit"));
        assert_eq!(rest, v(&["-m", "x"]));
    }

    #[test]
    fn paginate_and_no_pager_last_wins() {
        let (o1, _, _) = parse(&v(&["-P", "--paginate", "log"])).expect("parse");
        assert!(o1.paginate && !o1.no_pager);

        let (o2, _, _) = parse(&v(&["-p", "--no-pager", "log"])).expect("parse");
        assert!(o2.no_pager && !o2.paginate);
    }

    #[test]
    fn info_doc_paths_and_exec_path_variants() {
        let (opts, cmd, _) = parse(&v(&["--exec-path"])).expect("parse");
        assert!(opts.print_exec_path);
        assert!(opts.exec_path.is_none());
        assert!(cmd.is_none());

        let (opts2, _, _) = parse(&v(&["--exec-path=/opt/git"])).expect("parse");
        assert_eq!(opts2.exec_path.as_deref(), Some("/opt/git"));
        assert!(!opts2.print_exec_path);

        let (opts3, _, _) = parse(&v(&["--exec-path=/opt/git", "--exec-path"])).expect("parse");
        assert_eq!(opts3.exec_path.as_deref(), Some("/opt/git"));
        assert!(opts3.print_exec_path);

        assert!(parse(&v(&["--html-path"])).expect("html").0.show_html_path);
        assert!(parse(&v(&["--man-path"])).expect("man").0.show_man_path);
        assert!(parse(&v(&["--info-path"])).expect("info").0.show_info_path);
    }

    #[test]
    fn separated_values_for_dirs_namespace_and_super_prefix() {
        let (opts, cmd, _) = parse(&v(&[
            "--git-dir",
            "/tmp/g",
            "--work-tree",
            "/tmp/w",
            "--namespace",
            "foo",
            "--super-prefix",
            "bar/",
            "log",
        ]))
        .expect("parse");
        assert_eq!(opts.git_dir, Some(PathBuf::from("/tmp/g")));
        assert_eq!(opts.work_tree, Some(PathBuf::from("/tmp/w")));
        assert_eq!(opts.namespace.as_deref(), Some("foo"));
        assert_eq!(opts.super_prefix.as_deref(), Some("bar/"));
        assert_eq!(cmd.as_deref(), Some("log"));
    }

    #[test]
    fn version_and_help() {
        assert!(parse(&v(&["--version"])).expect("parse").0.show_version);
        assert!(parse(&v(&["-v"])).expect("parse").0.show_version);
        assert!(parse(&v(&["--help"])).expect("parse").0.show_help);
        assert!(parse(&v(&["-h"])).expect("parse").0.show_help);
    }

    #[test]
    fn config_env_missing_var_and_malformed_fail_with_128() {
        let err = parse_with_env(&v(&["--config-env=a.b=MISSING", "status"]), |_| None)
            .expect_err("missing env");
        assert_eq!(err.code, 128);
        assert!(err.message.contains("MISSING"));

        let err2 = parse_with_env(&v(&["--config-env=noequals", "status"]), |_| None)
            .expect_err("bad format");
        assert_eq!(err2.code, 128);
    }

    #[test]
    fn errors() {
        assert_eq!(parse(&v(&["-C"])).unwrap_err().code, 129);
        assert_eq!(parse(&v(&["-c"])).unwrap_err().code, 129);
        assert_eq!(parse(&v(&["--git-dir"])).unwrap_err().code, 129);
        assert_eq!(parse(&v(&["--work-tree"])).unwrap_err().code, 129);
        assert_eq!(parse(&v(&["--namespace"])).unwrap_err().code, 129);
        assert_eq!(parse(&v(&["--super-prefix"])).unwrap_err().code, 129);
        assert_eq!(parse(&v(&["--config-env"])).unwrap_err().code, 129);
        assert_eq!(parse(&v(&["--bogus"])).unwrap_err().code, 129);
    }

    #[test]
    fn no_arguments_yields_no_command() {
        let (opts, cmd, rest) = parse(&[]).expect("parse");
        assert!(cmd.is_none());
        assert!(rest.is_empty());
        assert_eq!(opts, GlobalOpts::default());
    }
}
