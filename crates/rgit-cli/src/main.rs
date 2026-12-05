//! `rgit` — a zero-dependency, pure-Rust Git engine and drop-in CLI.
//!
//! The binary is installed into isolated test staging as `git`, `git-upload-pack`,
//! `git-receive-pack`, `git-upload-archive` and `git-shell`, so dashed invocations are
//! dispatched from `argv[0]`.
//!
//! Baseline contracts enforced by the upstream test library:
//! - a bare invocation prints usage and exits `1`;
//! - `--exec-path` / `--exec-path=<dir>` print the exec directory and exit `0`;
//! - `env--helper` is preserved for `test_bool_env`;
//! - global flags `-C`, `-c`, `--git-dir=`, `--work-tree=`, `--bare`, `--no-pager` and
//!   `--no-optional-locks` work before any subcommand.

#![forbid(unsafe_code)]
#![allow(dead_code)]

mod cli_util;
mod cmd;
mod dispatch;
mod env_helper;
mod global;
mod repo;

use std::env;
use std::path::{Path, PathBuf};
use std::process;

fn resolve_exec_dir(opts: &global::GlobalOpts) -> Result<PathBuf, String> {
    if let Some(dir) = &opts.exec_path {
        return Ok(PathBuf::from(dir));
    }
    if let Some(env_dir) = env::var_os("GIT_EXEC_PATH").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(env_dir));
    }
    let exe = env::current_exe().map_err(|e| format!("unable to resolve current executable: {}", e))?;
    Ok(exe.parent().unwrap_or_else(|| Path::new(".")).to_path_buf())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let argv0_name = args
        .first()
        .and_then(|s| Path::new(s).file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("git")
        .to_string();

    // Busybox-style dispatch when invoked via git-{upload-pack,receive-pack,upload-archive,shell}
    // symlinks (and any other git-<subcommand> symlink).
    if let Some(dashed) = argv0_name.strip_prefix("git-") {
        let rest: Vec<String> = args.iter().skip(1).cloned().collect();
        match dashed {
            "upload-pack" | "receive-pack" | "upload-archive" | "shell" => {
                process::exit(cmd::transport::run_dashed(dashed, &rest));
            }
            other => {
                let opts = global::GlobalOpts::default();
                process::exit(dispatch::run(&opts, other, &rest));
            }
        }
    }

    let rest: Vec<String> = args.iter().skip(1).cloned().collect();
    let (opts, command, command_args) = match global::parse(&rest) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("fatal: {}", err.message);
            process::exit(err.code);
        }
    };

    // `--exec-path` (bare) or `--exec-path=<dir>` without a subcommand prints the exec path and exits 0.
    if opts.print_exec_path || (opts.exec_path.is_some() && command.is_none()) {
        match resolve_exec_dir(&opts) {
            Ok(dir) => {
                println!("{}", dir.display());
                process::exit(0);
            }
            Err(e) => {
                eprintln!("fatal: {}", e);
                process::exit(128);
            }
        }
    }

    if opts.show_html_path || opts.show_man_path || opts.show_info_path {
        let base = resolve_exec_dir(&opts)
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| PathBuf::from("/usr/local"));
        if opts.show_html_path {
            println!("{}", base.join("share/doc/git-doc").display());
        } else if opts.show_man_path {
            println!("{}", base.join("share/man").display());
        } else if opts.show_info_path {
            println!("{}", base.join("share/info").display());
        }
        process::exit(0);
    }

    if opts.show_version {
        let _ = rgit_hash_zlib::crate_ready();
        println!("git version 2.39.5 (rgit 0.1.0)");
        process::exit(0);
    }

    if opts.show_help {
        if let Some(cmd_name) = command {
            let mut help_args = vec![cmd_name];
            help_args.extend(command_args);
            process::exit(dispatch::run(&opts, "help", &help_args));
        }
        println!("{}", global::USAGE);
        process::exit(0);
    }

    // Upstream contract: `git` with no arguments prints usage and exits with code 1.
    let Some(command) = command else {
        println!("{}", global::USAGE);
        process::exit(1);
    };

    if command == "env--helper" {
        process::exit(env_helper::run(&command_args));
    }

    process::exit(dispatch::run(&opts, &command, &command_args));
}
