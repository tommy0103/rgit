//! Global (`git` level) option parsing.
//!
//! Global flags are consumed until the first non-option argument, which names the subcommand.
//! Everything after the subcommand belongs to that subcommand.

use std::path::PathBuf;

/// Parsed global options.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlobalOpts {
    /// `-C <dir>` occurrences, applied in order (each relative to the previous one).
    pub chdirs: Vec<PathBuf>,
    /// `-c key[=value]` overrides, in order.
    pub config_overrides: Vec<(String, Option<String>)>,
    /// `--git-dir=<dir>` / `GIT_DIR`.
    pub git_dir: Option<PathBuf>,
    /// `--work-tree=<dir>` / `GIT_WORK_TREE`.
    pub work_tree: Option<PathBuf>,
    /// `--bare`.
    pub bare: bool,
    /// `--no-pager` / `--paginate` handling.
    pub no_pager: bool,
    /// `--no-optional-locks`.
    pub no_optional_locks: bool,
    /// `--literal-pathspecs`.
    pub literal_pathspecs: bool,
    /// `--no-replace-objects`.
    pub no_replace_objects: bool,
    /// Bare `--exec-path` (print the exec path and exit).
    pub print_exec_path: bool,
    /// `--exec-path=<dir>` (override the exec path and exit).
    pub exec_path: Option<String>,
    /// `-v` / `--version`.
    pub show_version: bool,
    /// `-h` / `--help`.
    pub show_help: bool,
}

/// Why global option parsing failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    /// Message to print (without a trailing newline).
    pub message: String,
}

impl ParseError {
    fn new(message: impl Into<String>) -> Self {
        ParseError {
            message: message.into(),
        }
    }
}

/// Splits `args` (excluding `argv[0]`) into global options and the subcommand invocation.
///
/// Returns `Ok((opts, command, rest))` where `command` is the first non-option argument.
pub fn parse(args: &[String]) -> Result<(GlobalOpts, Option<String>, Vec<String>), ParseError> {
    let mut opts = GlobalOpts::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-C" => {
                let dir = args
                    .get(i + 1)
                    .ok_or_else(|| ParseError::new("option `C` requires a value"))?;
                opts.chdirs.push(PathBuf::from(dir));
                i += 2;
            }
            "-c" => {
                let kv = args
                    .get(i + 1)
                    .ok_or_else(|| ParseError::new("option `c` requires a value"))?;
                match kv.split_once('=') {
                    Some((k, v)) => opts.config_overrides.push((k.to_string(), Some(v.to_string()))),
                    None => opts.config_overrides.push((kv.clone(), None)),
                }
                i += 2;
            }
            "--git-dir" => {
                let dir = args
                    .get(i + 1)
                    .ok_or_else(|| ParseError::new("option `git-dir` requires a value"))?;
                opts.git_dir = Some(PathBuf::from(dir));
                i += 2;
            }
            "--work-tree" => {
                let dir = args
                    .get(i + 1)
                    .ok_or_else(|| ParseError::new("option `work-tree` requires a value"))?;
                opts.work_tree = Some(PathBuf::from(dir));
                i += 2;
            }
            "--bare" => {
                opts.bare = true;
                i += 1;
            }
            "--no-pager" => {
                opts.no_pager = true;
                i += 1;
            }
            "--paginate" | "-p" => {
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
            "--no-replace-objects" => {
                opts.no_replace_objects = true;
                i += 1;
            }
            "--exec-path" => {
                opts.print_exec_path = true;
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
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(ParseError::new(format!("unknown option `{}`", &other[1..])));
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
        let (opts, cmd, rest) = parse(&v(&[
            "-C",
            "sub",
            "-c",
            "core.bare=false",
            "-c",
            "core.flag",
            "--git-dir=/tmp/g",
            "--work-tree=/tmp/w",
            "--bare",
            "--no-pager",
            "--no-optional-locks",
            "commit",
            "-m",
            "x",
        ]))
        .expect("parse");
        assert_eq!(opts.chdirs, vec![PathBuf::from("sub")]);
        assert_eq!(
            opts.config_overrides,
            vec![
                ("core.bare".to_string(), Some("false".to_string())),
                ("core.flag".to_string(), None)
            ]
        );
        assert_eq!(opts.git_dir, Some(PathBuf::from("/tmp/g")));
        assert_eq!(opts.work_tree, Some(PathBuf::from("/tmp/w")));
        assert!(opts.bare && opts.no_pager && opts.no_optional_locks);
        assert_eq!(cmd.as_deref(), Some("commit"));
        assert_eq!(rest, v(&["-m", "x"]));
    }

    #[test]
    fn exec_path_variants() {
        let (opts, cmd, _) = parse(&v(&["--exec-path"])).expect("parse");
        assert!(opts.print_exec_path);
        assert!(opts.exec_path.is_none());
        assert!(cmd.is_none());

        let (opts2, _, _) = parse(&v(&["--exec-path=/opt/git"])).expect("parse");
        assert_eq!(opts2.exec_path.as_deref(), Some("/opt/git"));
        assert!(!opts2.print_exec_path);
    }

    #[test]
    fn separated_values_for_dirs() {
        let (opts, cmd, _) = parse(&v(&["--git-dir", "/tmp/g", "--work-tree", "/tmp/w", "log"]))
            .expect("parse");
        assert_eq!(opts.git_dir, Some(PathBuf::from("/tmp/g")));
        assert_eq!(opts.work_tree, Some(PathBuf::from("/tmp/w")));
        assert_eq!(cmd.as_deref(), Some("log"));
    }

    #[test]
    fn version_and_help() {
        assert!(parse(&v(&["--version"])).expect("parse").0.show_version);
        assert!(parse(&v(&["-v"])).expect("parse").0.show_version);
        assert!(parse(&v(&["--help"])).expect("parse").0.show_help);
    }

    #[test]
    fn errors() {
        assert!(parse(&v(&["-C"])).is_err());
        assert!(parse(&v(&["-c"])).is_err());
        assert!(parse(&v(&["--git-dir"])).is_err());
        assert!(parse(&v(&["--bogus"])).is_err());
    }

    #[test]
    fn no_arguments_yields_no_command() {
        let (opts, cmd, rest) = parse(&[]).expect("parse");
        assert!(cmd.is_none());
        assert!(rest.is_empty());
        assert_eq!(opts, GlobalOpts::default());
    }
}
