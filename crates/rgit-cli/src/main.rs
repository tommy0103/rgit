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

mod dispatch;
mod env_helper;
mod global;
mod repo;

use std::env;
use std::path::Path;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();
    let argv0_name = args
        .first()
        .and_then(|s| Path::new(s).file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("git")
        .to_string();

    // Busybox-style dispatch when invoked via git-upload-pack / git-receive-pack symlinks.
    if let Some(dashed) = argv0_name.strip_prefix("git-") {
        let service = dashed.to_string();
        eprintln!("fatal: '{}' is not implemented yet", service);
        process::exit(129);
    }

    let rest: Vec<String> = args.iter().skip(1).cloned().collect();
    let (opts, command, command_args) = match global::parse(&rest) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("fatal: {}", err.message);
            process::exit(129);
        }
    };

    // `--exec-path[=<dir>]` wins over everything else.
    if let Some(dir) = &opts.exec_path {
        println!("{}", dir);
        process::exit(0);
    }
    if opts.print_exec_path {
        match env::current_exe() {
            Ok(exe) => {
                let dir = exe.parent().unwrap_or_else(|| Path::new("."));
                println!("{}", dir.display());
                process::exit(0);
            }
            Err(e) => {
                eprintln!("fatal: unable to resolve current executable: {}", e);
                process::exit(128);
            }
        }
    }

    if opts.show_version {
        let _ = rgit_hash_zlib::crate_ready();
        println!("git version 2.39.5 (rgit 0.1.0)");
        process::exit(0);
    }

    if opts.show_help {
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
