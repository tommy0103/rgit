//! Wire-server and archive subcommands: `upload-pack`, `receive-pack`,
//! `upload-archive`, `archive`, and `shell`, plus the archive packet helpers.
//!
//! This module is the server/archive half of the transfer family. The shared
//! repository-discovery, config and remote plumbing lives in [`super::transport`]
//! and is imported here; nothing in this file is re-exported for other commands.

use crate::cli_util::{peel_to_tree, resolve_rev, CliError};
use crate::cmd::pathspec::{
    load_repo_attributes_for_pathspec, CliPathspec, CliPathspecFlags,
};
use crate::cmd::transport::{
    config_bool, env_protocol_version, open_server_repo, protocol_from_config,
};
use crate::dispatch::split_cmdline;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_object::{FileMode, ObjectId, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{RefStore, RepoPaths};
use rgit_transport::{
    build_invocation_from_env, parse_url, receive_pack, rewrite_url_with_config, upload_archive,
    upload_pack, Packet, PktLineReader, PktLineWriter, ProtocolVersion, ReceivePackOptions,
    Remote, SidebandReader, SshChild, UploadArchiveOptions, UploadPackOptions, Url,
};
use std::fs;
use std::io::{self, BufRead, BufReader, Cursor, Write};
use std::path::{Path, PathBuf};

// ============================================================================
// Wire Server Commands: upload-pack, receive-pack, upload-archive, archive, shell
// ============================================================================

pub(crate) fn cmd_upload_pack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    Repo::apply_chdirs(opts)?;

    let mut stateless_rpc = false;
    let mut advertise_refs = false;
    let mut strict = false;
    let mut _timeout: Option<u64> = None;
    let mut dir: Option<String> = None;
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
                "--stateless-rpc" => {
                    stateless_rpc = true;
                    i += 1;
                    continue;
                }
                "--advertise-refs" | "--http-backend-info-refs" => {
                    advertise_refs = true;
                    i += 1;
                    continue;
                }
                "--strict" => {
                    strict = true;
                    i += 1;
                    continue;
                }
                "--timeout" => {
                    i += 1;
                    let val = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--timeout' requires a value"))?;
                    _timeout = Some(
                        val.parse::<u64>()
                            .map_err(|_| CliError::usage(format!("invalid timeout '{}'", val)))?,
                    );
                    i += 1;
                    continue;
                }
                other if other.starts_with("--timeout=") => {
                    let val = &other["--timeout=".len()..];
                    _timeout = Some(
                        val.parse::<u64>()
                            .map_err(|_| CliError::usage(format!("invalid timeout '{}'", val)))?,
                    );
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for upload-pack",
                        other
                    )));
                }
                _ => {}
            }
        }
        if dir.is_some() {
            return Err(CliError::usage("usage: git upload-pack [<options>] <dir>"));
        }
        dir = Some(arg.to_string());
        i += 1;
    }

    let dir = dir.ok_or_else(|| CliError::usage("usage: git upload-pack [<options>] <dir>"))?;
    let (paths, odb, refs, config) = open_server_repo(opts, Path::new(&dir), strict)?;

    let env_proto = env_protocol_version();
    let cfg_proto = protocol_from_config(&config);
    let protocol_v2 =
        env_proto == Some(ProtocolVersion::V2) && cfg_proto != Some(ProtocolVersion::V1);

    let allow_reachable = config_bool(&config, "uploadpack.allowreachablesha1inwant", false)
        || config_bool(&config, "uploadpack.allowanysha1inwant", false);

    let up_opts = UploadPackOptions {
        protocol_v2,
        allow_reachable_sha1_in_want: allow_reachable,
        allow_filter: false,
        sideband: true,
        advertise_capabilities: true,
        stateless_rpc,
        advertise_refs,
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    upload_pack(&paths, &odb, &refs, &mut reader, &mut writer, &up_opts)?;
    writer.flush()?;
    Ok(0)
}

pub(crate) fn cmd_receive_pack(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    Repo::apply_chdirs(opts)?;

    let mut stateless_rpc = false;
    let mut advertise_refs = false;
    let mut _quiet = false;
    let mut dir: Option<String> = None;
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
                "--stateless-rpc" => {
                    stateless_rpc = true;
                    i += 1;
                    continue;
                }
                "--advertise-refs" | "--http-backend-info-refs" => {
                    advertise_refs = true;
                    i += 1;
                    continue;
                }
                "-q" | "--quiet" => {
                    _quiet = true;
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for receive-pack",
                        other
                    )));
                }
                _ => {}
            }
        }
        if dir.is_some() {
            return Err(CliError::usage("usage: git receive-pack [<options>] <dir>"));
        }
        dir = Some(arg.to_string());
        i += 1;
    }

    let dir = dir.ok_or_else(|| CliError::usage("usage: git receive-pack [<options>] <dir>"))?;
    let (paths, odb, refs, config) = open_server_repo(opts, Path::new(&dir), false)?;

    let deny_deletes = config_bool(&config, "receive.denydeletes", false);
    let deny_non_ff = config_bool(&config, "receive.denynonfastforwards", false);
    let allow_update_current = match config.get("receive.denycurrentbranch") {
        Some(v) => matches!(v.to_ascii_lowercase().as_str(), "ignore" | "false" | "warn"),
        None => false,
    };

    let rp_opts = ReceivePackOptions {
        allow_delete: !deny_deletes,
        allow_non_fast_forward: !deny_non_ff,
        allow_update_current,
        protocol_v2: false,
        stateless_rpc,
        advertise_refs,
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    receive_pack(&paths, &odb, &refs, &mut reader, &mut writer, &rp_opts)?;
    writer.flush()?;
    Ok(0)
}

pub(crate) fn cmd_upload_archive(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    Repo::apply_chdirs(opts)?;

    let mut dir: Option<String> = None;
    let mut end_opts = false;
    for arg in args {
        if !end_opts && arg == "--" {
            end_opts = true;
            continue;
        }
        if !end_opts && arg.starts_with('-') {
            return Err(CliError::usage(format!(
                "unknown option '{}' for upload-archive",
                arg
            )));
        }
        if dir.is_some() {
            return Err(CliError::usage("usage: git upload-archive <repo>"));
        }
        dir = Some(arg.clone());
    }

    let dir = dir.ok_or_else(|| CliError::usage("usage: git upload-archive <repo>"))?;
    let (paths, odb, refs, _config) = open_server_repo(opts, Path::new(&dir), false)?;

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    upload_archive(
        &paths,
        &odb,
        &refs,
        &mut reader,
        &mut writer,
        &UploadArchiveOptions::default(),
    )?;
    writer.flush()?;
    Ok(0)
}

pub(crate) fn cmd_shell(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    if args.is_empty() {
        return Err(CliError::fatal("Interactive git shell is not enabled."));
    }
    if args.len() != 2 || args[0] != "-c" {
        return Err(CliError::fatal(
            "Run with no arguments or with -c cmd",
        ));
    }
    let raw_cmd = args[1].trim();
    let tokens = split_cmdline(raw_cmd)
        .map_err(|e| CliError::fatal(format!("bad git-shell command: {}", e)))?;
    if tokens.is_empty() {
        return Err(CliError::fatal("unrecognized command ''"));
    }

    let (service, rest): (&str, &[String]) = match tokens[0].as_str() {
        "git-upload-pack" => ("upload-pack", &tokens[1..]),
        "git-receive-pack" => ("receive-pack", &tokens[1..]),
        "git-upload-archive" => ("upload-archive", &tokens[1..]),
        "git" if tokens.len() >= 2 => match tokens[1].as_str() {
            "upload-pack" => ("upload-pack", &tokens[2..]),
            "receive-pack" => ("receive-pack", &tokens[2..]),
            "upload-archive" => ("upload-archive", &tokens[2..]),
            _ => {
                return Err(CliError::fatal(format!(
                    "unrecognized command '{}'",
                    raw_cmd
                )));
            }
        },
        _ => {
            return Err(CliError::fatal(format!(
                "unrecognized command '{}'",
                raw_cmd
            )));
        }
    };

    match service {
        "upload-pack" => cmd_upload_pack(opts, rest),
        "receive-pack" => cmd_receive_pack(opts, rest),
        "upload-archive" => cmd_upload_archive(opts, rest),
        _ => unreachable!(),
    }
}

pub(crate) fn cmd_archive(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut format: Option<String> = None;
    let mut prefix = String::new();
    let mut output_path: Option<PathBuf> = None;
    let mut remote: Option<String> = None;
    let mut exec_path: Option<String> = None;
    let mut list_formats = false;
    let mut verbose = false;
    let mut positional: Vec<String> = Vec::new();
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
                "-l" | "--list" => {
                    list_formats = true;
                    i += 1;
                    continue;
                }
                "-v" | "--verbose" => {
                    verbose = true;
                    i += 1;
                    continue;
                }
                "--worktree-attributes" => {
                    i += 1;
                    continue;
                }
                "--format" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--format' requires a value"))?;
                    format = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--prefix" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--prefix' requires a value"))?;
                    prefix = v.clone();
                    i += 1;
                    continue;
                }
                "-o" | "--output" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--output' requires a value"))?;
                    output_path = Some(PathBuf::from(v));
                    i += 1;
                    continue;
                }
                "--remote" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--remote' requires a value"))?;
                    remote = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--exec" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| CliError::usage("option '--exec' requires a value"))?;
                    exec_path = Some(v.clone());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--format=") => {
                    format = Some(other["--format=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--prefix=") => {
                    prefix = other["--prefix=".len()..].to_string();
                    i += 1;
                    continue;
                }
                other if other.starts_with("--output=") => {
                    output_path = Some(PathBuf::from(&other["--output=".len()..]));
                    i += 1;
                    continue;
                }
                other if other.starts_with("-o") && other.len() > 2 => {
                    output_path = Some(PathBuf::from(&other[2..]));
                    i += 1;
                    continue;
                }
                other if other.starts_with("--remote=") => {
                    remote = Some(other["--remote=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other if other.starts_with("--exec=") => {
                    exec_path = Some(other["--exec=".len()..].to_string());
                    i += 1;
                    continue;
                }
                other
                    if other.len() == 2
                        && other.starts_with('-')
                        && other.as_bytes()[1].is_ascii_digit() =>
                {
                    // Compression level `-0`..`-9`
                    i += 1;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "unknown option '{}' for archive",
                        other
                    )));
                }
                _ => {}
            }
        }
        positional.push(arg.to_string());
        i += 1;
    }

    if list_formats {
        println!("tar");
        println!("tar.gz");
        println!("tgz");
        return Ok(0);
    }

    let treeish = positional
        .first()
        .cloned()
        .ok_or_else(|| CliError::usage("usage: git archive [<options>] <tree-ish> [<path>...]"))?;
    let paths: Vec<String> = positional[1..].to_vec();

    // Infer format from output filename when `--format` is omitted.
    let effective_format = match format {
        Some(f) => f,
        None => {
            if let Some(ref out) = output_path {
                let s = out.to_string_lossy();
                if s.ends_with(".tar.gz") {
                    "tar.gz".to_string()
                } else if s.ends_with(".tgz") {
                    "tgz".to_string()
                } else {
                    "tar".to_string()
                }
            } else {
                "tar".to_string()
            }
        }
    };

    if effective_format != "tar" && effective_format != "tar.gz" && effective_format != "tgz" {
        return Err(CliError::fatal(format!(
            "Unknown archive format '{}'",
            effective_format
        )));
    }

    let archive_bytes = if let Some(remote_spec) = remote {
        Repo::apply_chdirs(opts)?;
        let config = Repo::open_with_config_only(opts)?;
        let effective_url = if let Some(rem) = Remote::from_config(&config, &remote_spec)? {
            rem.effective_fetch_url(&config).unwrap_or(remote_spec)
        } else {
            rewrite_url_with_config(&remote_spec, &config, false)
        };
        let parsed_url = parse_url(&effective_url)?;
        fetch_remote_archive(
            opts,
            &parsed_url,
            &effective_format,
            &prefix,
            &treeish,
            &paths,
            exec_path.as_deref(),
        )?
    } else {
        let repo = Repo::open(opts)?;
        // Resolve <tree-ish> locally so full rev-parse syntax (`HEAD~1`, `HEAD:sub`, tags, abbrevs) works.
        let resolved_oid = resolve_rev(&repo, &treeish)?;
        let root_tree_id = peel_to_tree(repo.odb(), &resolved_oid)?;
        let repo_prefix = repo.prefix().trim_matches('/');
        let (base_tree_id, archive_treeish, strip_prefix) = if repo_prefix.is_empty() {
            (root_tree_id, resolved_oid.to_hex(), String::new())
        } else {
            let sub_tid = lookup_archive_subtree(repo.odb(), &root_tree_id, repo_prefix)?;
            (sub_tid, sub_tid.to_hex(), format!("{}/", repo_prefix))
        };

        let rel_paths: Vec<String> = if paths.is_empty() {
            Vec::new()
        } else {
            let cli_ps = CliPathspec::parse(
                opts,
                repo.prefix(),
                &paths,
                CliPathspecFlags::prefer_cwd(),
            )?;
            let attr_stack = if cli_ps.has_attrs() {
                Some(load_repo_attributes_for_pathspec(
                    &repo,
                    None,
                    Some(&root_tree_id),
                )?)
            } else {
                None
            };
            let mut matched = Vec::new();
            collect_matching_archive_paths(
                repo.odb(),
                &base_tree_id,
                &strip_prefix,
                "",
                &cli_ps,
                attr_stack.as_ref(),
                &mut matched,
            )?;
            if matched.is_empty() {
                if !cli_ps.is_all_negative() {
                    return Err(CliError::fatal(format!(
                        "pathspec '{}' did not match any files",
                        paths[0]
                    )));
                }
                // Pass a filter that never matches any tree entry so `upload_archive`
                // produces an empty archive instead of archiving the whole tree.
                vec![".".to_string()]
            } else {
                matched
            }
        };
        run_local_upload_archive(
            repo.paths(),
            repo.odb(),
            repo.refs(),
            &effective_format,
            &prefix,
            &archive_treeish,
            &rel_paths,
        )?
    };

    if let Some(ref out_file) = output_path {
        fs::write(out_file, &archive_bytes)?;
    } else {
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        lock.write_all(&archive_bytes)?;
        lock.flush()?;
    }

    if verbose {
        eprintln!("archive generated ({} bytes)", archive_bytes.len());
    }

    Ok(0)
}

fn lookup_archive_subtree(
    odb: &Odb,
    root_tree_id: &ObjectId,
    rel_dir: &str,
) -> Result<ObjectId, CliError> {
    let mut cur = *root_tree_id;
    for comp in rel_dir.split('/').filter(|c| !c.is_empty()) {
        let obj = odb
            .read(&cur)?
            .ok_or_else(|| CliError::fatal(format!("missing tree {}", cur.to_hex())))?;
        let tree = Tree::parse(obj.data())?;
        let Some(entry) = tree.entries().iter().find(|e| e.name() == comp.as_bytes()) else {
            return Err(CliError::fatal("current working directory is untracked"));
        };
        if entry.mode() != FileMode::Tree {
            return Err(CliError::fatal("current working directory is untracked"));
        }
        cur = *entry.id();
    }
    Ok(cur)
}

fn collect_matching_archive_paths(
    odb: &Odb,
    tree_id: &ObjectId,
    strip_prefix: &str,
    rel_dir: &str,
    cli_ps: &CliPathspec,
    attrs: Option<&rgit_refs_config::AttributeStack>,
    out: &mut Vec<String>,
) -> Result<(), CliError> {
    let obj = odb
        .read(tree_id)?
        .ok_or_else(|| CliError::fatal(format!("missing tree {}", tree_id.to_hex())))?;
    let tree = Tree::parse(obj.data())?;
    for entry in tree.entries() {
        let name = String::from_utf8_lossy(entry.name());
        let archive_rel = if rel_dir.is_empty() {
            name.into_owned()
        } else {
            format!("{}/{}", rel_dir, name)
        };
        let repo_rel = if strip_prefix.is_empty() {
            archive_rel.clone()
        } else {
            format!("{}{}", strip_prefix, archive_rel)
        };
        if entry.mode() == FileMode::Tree {
            if cli_ps.matches_prefix(repo_rel.as_bytes()) || cli_ps.matches(repo_rel.as_bytes(), true)
            {
                collect_matching_archive_paths(
                    odb,
                    entry.id(),
                    strip_prefix,
                    &archive_rel,
                    cli_ps,
                    attrs,
                    out,
                )?;
            }
        } else {
            let is_dir = entry.mode() == FileMode::Gitlink;
            if cli_ps.matches_with_attrs(repo_rel.as_bytes(), is_dir, attrs) {
                out.push(archive_rel);
            }
        }
    }
    Ok(())
}

fn build_upload_archive_request(
    format: &str,
    prefix: &str,
    treeish: &str,
    paths: &[String],
) -> Result<Vec<u8>, CliError> {
    let mut req = Vec::new();
    let mut w = PktLineWriter::new(&mut req);
    w.write_text(&format!("argument --format={}", format))?;
    if !prefix.is_empty() {
        w.write_text(&format!("argument --prefix={}", prefix))?;
    }
    w.write_text(&format!("argument {}", treeish))?;
    for p in paths {
        w.write_text(&format!("argument {}", p))?;
    }
    w.write_flush()?;
    w.flush()?;
    Ok(req)
}

fn decode_upload_archive_response<R: BufRead>(input: &mut R) -> Result<Vec<u8>, CliError> {
    let mut reader = PktLineReader::new(input);
    match reader.read_packet()? {
        Packet::Data(raw) => {
            let text = std::str::from_utf8(raw.strip_suffix(b"\n").unwrap_or(&raw))
                .unwrap_or("");
            if text == "ACK" {
                match reader.read_packet()? {
                    Packet::Flush => {}
                    _ => {
                        return Err(CliError::fatal(
                            "expected flush after upload-archive ACK",
                        ));
                    }
                }
            } else if let Some(msg) = text.strip_prefix("NACK ") {
                return Err(CliError::fatal(format!(
                    "remote error from upload-archive: {}",
                    msg
                )));
            } else {
                return Err(CliError::fatal(format!(
                    "unexpected upload-archive response: {}",
                    text
                )));
            }
        }
        _ => {
            return Err(CliError::fatal(
                "unexpected packet from upload-archive server",
            ));
        }
    }

    let mut out = Vec::new();
    let mut stderr = io::stderr();
    let mut sb = SidebandReader::new(reader);
    sb.demux_to(&mut out, &mut stderr)?;
    Ok(out)
}

fn run_local_upload_archive(
    paths: &RepoPaths,
    odb: &Odb,
    refs: &RefStore,
    format: &str,
    prefix: &str,
    treeish: &str,
    path_filters: &[String],
) -> Result<Vec<u8>, CliError> {
    let req = build_upload_archive_request(format, prefix, treeish, path_filters)?;
    let mut req_cur = Cursor::new(req);
    let mut resp = Vec::new();
    upload_archive(
        paths,
        odb,
        refs,
        &mut req_cur,
        &mut resp,
        &UploadArchiveOptions {
            default_format: Some(format.to_string()),
        },
    )?;
    let mut resp_cur = Cursor::new(resp);
    decode_upload_archive_response(&mut resp_cur)
}

fn fetch_remote_archive(
    opts: &GlobalOpts,
    url: &Url,
    format: &str,
    prefix: &str,
    treeish: &str,
    paths: &[String],
    exec_path: Option<&str>,
) -> Result<Vec<u8>, CliError> {
    match url {
        Url::Local { path } | Url::File { path } => {
            let (rpaths, odb, refs, _cfg) = open_server_repo(opts, Path::new(path), false)?;
            run_local_upload_archive(&rpaths, &odb, &refs, format, prefix, treeish, paths)
        }
        Url::Ssh { .. } | Url::Scp { .. } => {
            let service = exec_path.unwrap_or("git-upload-archive");
            let inv = build_invocation_from_env(url, service, None)?;
            let mut child = SshChild::spawn(&inv, None)?;
            let req = build_upload_archive_request(format, prefix, treeish, paths)?;
            if let Some(mut stdin) = child.take_writer() {
                stdin.write_all(&req)?;
                stdin.flush()?;
            }
            let mut reader = child
                .take_reader()
                .ok_or_else(|| CliError::fatal("failed to capture upload-archive stdout"))?;
            let data = decode_upload_archive_response(&mut reader)?;
            drop(reader);
            child.finish()?;
            Ok(data)
        }
        Url::Http { .. } => Err(CliError::fatal(
            "Operation not supported by protocol (archive --remote over HTTP)",
        )),
    }
}

