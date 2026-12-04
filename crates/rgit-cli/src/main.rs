#![forbid(unsafe_code)]

use std::env;
use std::path::Path;
use std::process;

/// Implements `git env--helper --type=bool|ulong [--default=<val>] [--exit-code] <VAR>`
/// required by upstream Git's `t/test-lib-functions.sh` (`test_bool_env`).
fn run_env_helper(args: &[String]) -> i32 {
    let mut kind = "bool";
    let mut default_val: Option<&str> = None;
    let mut exit_code_only = false;
    let mut var_name: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if let Some(t) = a.strip_prefix("--type=") {
            kind = t;
        } else if a == "--type" && i + 1 < args.len() {
            i += 1;
            kind = args[i].as_str();
        } else if let Some(d) = a.strip_prefix("--default=") {
            default_val = Some(d);
        } else if a == "--default" && i + 1 < args.len() {
            i += 1;
            default_val = Some(args[i].as_str());
        } else if a == "--exit-code" {
            exit_code_only = true;
        } else if !a.starts_with('-') {
            var_name = Some(a);
        }
        i += 1;
    }

    let Some(name) = var_name else {
        eprintln!("fatal: env--helper requires an environment variable name");
        return 129;
    };

    let raw_env = env::var(name).ok();
    let effective = match raw_env.as_deref() {
        Some(v) => v,
        None => match default_val {
            Some(d) => d,
            None => return 128,
        },
    };

    match kind {
        "bool" => {
            let parsed = match effective.trim().to_ascii_lowercase().as_str() {
                "true" | "yes" | "on" | "1" => Some(true),
                "false" | "no" | "off" | "0" | "" => Some(false),
                other => other.parse::<i64>().ok().map(|n| n != 0),
            };
            match parsed {
                Some(b) => {
                    if !exit_code_only {
                        println!("{}", if b { "true" } else { "false" });
                    }
                    if b { 0 } else { 1 }
                }
                None => {
                    eprintln!("fatal: bad boolean environment value '{}' for '{}'", effective, name);
                    128
                }
            }
        }
        "ulong" => match effective.trim().parse::<u64>() {
            Ok(v) => {
                if !exit_code_only {
                    println!("{}", v);
                }
                0
            }
            Err(_) => {
                eprintln!("fatal: bad numeric environment value '{}' for '{}'", effective, name);
                128
            }
        },
        _ => {
            eprintln!("fatal: unsupported env--helper --type={}", kind);
            129
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let argv0_name = args
        .first()
        .and_then(|s| Path::new(s).file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("git");

    // Busybox-style dispatch when invoked via git-upload-pack / git-receive-pack symlinks.
    if let Some(dashed) = argv0_name.strip_prefix("git-") {
        eprintln!("fatal: '{}' is not implemented yet", dashed);
        process::exit(129);
    }

    // Upstream Git test-lib.sh contract: `git` with no arguments prints usage and exits with code 1.
    if args.len() == 1 {
        println!("usage: git [-v | --version] [-C <path>] [-c <name>=<value>] [--exec-path[=<path>]] <command> [<args>]");
        process::exit(1);
    }

    match args[1].as_str() {
        "-v" | "--version" | "version" => {
            let _ = rgit_hash_zlib::crate_ready();
            println!("git version 2.39.5 (rgit 0.1.0)");
            process::exit(0);
        }
        "--exec-path" => {
            let exe = env::current_exe().expect("failed to resolve current executable path");
            let dir = exe.parent().expect("executable must have parent directory");
            println!("{}", dir.display());
            process::exit(0);
        }
        arg if arg.starts_with("--exec-path=") => {
            println!("{}", &arg["--exec-path=".len()..]);
            process::exit(0);
        }
        "env--helper" => {
            process::exit(run_env_helper(&args[2..]));
        }
        cmd => {
            eprintln!("git: '{}' is not a git command.", cmd);
            process::exit(1);
        }
    }
}
