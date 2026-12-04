//! `git env--helper`, required by the upstream test library's `test_bool_env` helper.

use std::env;

/// Implements `git env--helper --type=bool|ulong [--default=<val>] [--exit-code] <VAR>`.
///
/// Returns the process exit code: `0`/`1` for a resolved boolean, `128` for an unusable
/// value or a missing variable without a default, `129` for a malformed command line.
pub fn run(args: &[String]) -> i32 {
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
                    if b {
                        0
                    } else {
                        1
                    }
                }
                None => {
                    eprintln!(
                        "fatal: bad boolean environment value '{}' for '{}'",
                        effective, name
                    );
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
                eprintln!(
                    "fatal: bad numeric environment value '{}' for '{}'",
                    effective, name
                );
                128
            }
        },
        _ => {
            eprintln!("fatal: unsupported env--helper --type={}", kind);
            129
        }
    }
}
