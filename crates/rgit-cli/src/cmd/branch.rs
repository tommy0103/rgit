//! `git branch` and `git tag` subcommands plus upstream tracking-info
//! resolution and ref formatting (`--format`, `-v`, `-vv`, `--sort`).

use crate::cli_util::{abbrev_oid, peel_to_commit, resolve_rev, CliError, IdentResolver};
use crate::cmd::commit::merge_cleanup_mode;
use crate::cmd::merge::{
    cleanup_message, comment_char_from_config, compare_version_refname, compute_ahead_behind,
    glob_match_pattern, read_file_or_stdin,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::WorktreeOps;
use rgit_merge_rebase::{
    copy_branch, create_branch, create_tag, delete_branch, delete_tag, list_branches_filtered,
    list_tags_with_odb, rename_branch, set_branch_upstream, BranchInfo, BranchListOptions,
    BranchListScope, BranchOptions, TagInfo, TagOptions,
};
use rgit_object::{Commit, ObjectId, ObjectKind, Tag};
use rgit_refs_config::{Config, Head, RefName, RefValue};
use rgit_revwalk_diff::{is_ancestor, peel, peel_to_non_tag};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) fn resolve_branch_upstream_fullref(config: &Config, branch_short: &str) -> Option<String> {
    crate::cmd::checkout::resolve_branch_upstream_tracking_ref(config, branch_short)
        .map(|(full, _)| full)
}

/// Interprets a CLI argument expected to name a local branch (`@{-N}`, `@{u}`,
/// `@{-N}@{u}`, etc.), returning the local short branch name without a leading
/// `refs/heads/` ONLY when it came from shorthand expansion (so literal
/// `refs/heads/foo` stays literal when creating `refs/heads/refs/heads/foo`).
fn resolve_local_branch_arg(
    repo: &Repo,
    raw: &str,
    strip_literal_refs_heads: bool,
) -> Result<String, CliError> {
    if let Some((full_ref, tail)) = crate::cmd::rev_parse::try_expand_at_shorthand(repo, raw)? {
        if tail.is_empty() {
            if let Some(short) = full_ref.strip_prefix("refs/heads/") {
                return Ok(short.to_string());
            }
            return Err(CliError::fatal(format!(
                "'{}' is not a valid branch name",
                raw
            )));
        }
    }
    if strip_literal_refs_heads {
        Ok(raw.strip_prefix("refs/heads/").unwrap_or(raw).to_string())
    } else {
        Ok(raw.to_string())
    }
}


// ===========================================================================
// Shared ref sorting & formatting helpers for `branch` and `tag`
// ===========================================================================

#[derive(Clone, Debug)]
struct FormattedRefItem {
    full_ref: String,
    short_name: String,
    display_name: String,
    oid: ObjectId,
    peeled_oid: Option<ObjectId>,
    symref_target: Option<String>,
    is_head: bool,
    is_detached_head: bool,
    worktree_path: Option<String>,
    upstream_full: Option<String>,
    upstream_short: Option<String>,
    upstream_remote: Option<String>,
    upstream_merge: Option<String>,
    upstream_track: Option<(usize, usize)>,
    upstream_gone: bool,
    obj_kind: ObjectKind,
    subject: String,
    body: String,
    contents: String,
    author_name: String,
    author_email: String,
    author_time: i64,
    committer_name: String,
    committer_email: String,
    committer_time: i64,
    tagger_name: String,
    tagger_email: String,
    tagger_time: i64,
    creator_time: i64,
}

fn populate_ref_item(
    repo: &Repo,
    full_ref: String,
    short_name: String,
    display_name: String,
    oid: ObjectId,
    is_head: bool,
    is_detached_head: bool,
    symref_target: Option<String>,
    worktree_path: Option<String>,
    upstream_info: Option<(String, String, String, String)>,
) -> Result<FormattedRefItem, CliError> {
    let odb = repo.odb();
    let mut peeled_oid = None;
    let mut obj_kind = ObjectKind::Commit;
    let mut subject = String::new();
    let mut body = String::new();
    let mut contents = String::new();
    let mut author_name = String::new();
    let mut author_email = String::new();
    let mut author_time = 0i64;
    let mut committer_name = String::new();
    let mut committer_email = String::new();
    let mut committer_time = 0i64;
    let mut tagger_name = String::new();
    let mut tagger_email = String::new();
    let mut tagger_time = 0i64;
    let mut creator_time = 0i64;

    if let Some(obj) = odb.read(&oid)? {
        obj_kind = obj.kind();
        match obj.kind() {
            ObjectKind::Commit => {
                if let Ok(c) = Commit::parse(obj.data()) {
                    subject = c.subject().to_string();
                    contents = c.message().to_string();
                    body = extract_body(c.message());
                    author_name = c.author().name().to_string();
                    author_email = format!("<{}>", c.author().email());
                    author_time = c.author().when().seconds();
                    committer_name = c.committer().name().to_string();
                    committer_email = format!("<{}>", c.committer().email());
                    committer_time = c.committer().when().seconds();
                    creator_time = committer_time;
                }
            }
            ObjectKind::Tag => {
                if let Ok(t) = Tag::parse(obj.data()) {
                    contents = t.message().to_string();
                    subject = t.message().lines().next().unwrap_or("").to_string();
                    body = extract_body(t.message());
                    if let Some(tagger) = t.tagger() {
                        tagger_name = tagger.name().to_string();
                        tagger_email = format!("<{}>", tagger.email());
                        tagger_time = tagger.when().seconds();
                        creator_time = tagger_time;
                    }
                    if let Ok(p) = peel_to_non_tag(odb, &oid) {
                        peeled_oid = Some(p);
                        if creator_time == 0 {
                            if let Ok(Some(po)) = odb.read(&p) {
                                if po.kind() == ObjectKind::Commit {
                                    if let Ok(c) = Commit::parse(po.data()) {
                                        creator_time = c.committer().when().seconds();
                                        committer_time = c.committer().when().seconds();
                                        author_time = c.author().when().seconds();
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let (upstream_full, upstream_short, upstream_remote, upstream_merge, upstream_track, upstream_gone) =
        if let Some((uf, us, ur, um)) = upstream_info {
            match repo.refs().resolve(&uf)? {
                Some(up_oid) => {
                    let track = compute_ahead_behind(odb, &oid, &up_oid).ok();
                    (Some(uf), Some(us), Some(ur), Some(um), track, false)
                }
                None => (Some(uf), Some(us), Some(ur), Some(um), None, true),
            }
        } else {
            (None, None, None, None, None, false)
        };

    Ok(FormattedRefItem {
        full_ref,
        short_name,
        display_name,
        oid,
        peeled_oid,
        symref_target,
        is_head,
        is_detached_head,
        worktree_path,
        upstream_full,
        upstream_short,
        upstream_remote,
        upstream_merge,
        upstream_track,
        upstream_gone,
        obj_kind,
        subject,
        body,
        contents,
        author_name,
        author_email,
        author_time,
        committer_name,
        committer_email,
        committer_time,
        tagger_name,
        tagger_email,
        tagger_time,
        creator_time,
    })
}

fn extract_body(msg: &str) -> String {
    let mut lines = msg.lines();
    let _ = lines.next();
    let rest: Vec<&str> = lines.collect();
    let start = rest.iter().position(|l| !l.trim().is_empty()).unwrap_or(rest.len());
    if start >= rest.len() {
        String::new()
    } else {
        let mut s = rest[start..].join("\n");
        s.push('\n');
        s
    }
}

fn sort_ref_items(items: &mut [FormattedRefItem], sort_keys: &[String]) {
    if sort_keys.is_empty() {
        return;
    }
    // Upstream applies multiple `--sort` keys with the LAST key as primary (stable sort in order).
    for raw_key in sort_keys {
        let (desc, key) = match raw_key.strip_prefix('-') {
            Some(k) => (true, k),
            None => (false, raw_key.as_str()),
        };
        items.sort_by(|a, b| {
            let ord = match key {
                "refname" | "refname:short" => a.full_ref.cmp(&b.full_ref),
                "version:refname" | "v:refname" => {
                    compare_version_refname(&a.short_name, &b.short_name)
                }
                "objectname" => a.oid.cmp(&b.oid),
                "objecttype" => a.obj_kind.as_str().cmp(b.obj_kind.as_str()),
                "authordate" => a.author_time.cmp(&b.author_time),
                "committerdate" => a.committer_time.cmp(&b.committer_time),
                "taggerdate" => a.tagger_time.cmp(&b.tagger_time),
                "creatordate" => a.creator_time.cmp(&b.creator_time),
                "authorname" => a.author_name.cmp(&b.author_name),
                "committername" => a.committer_name.cmp(&b.committer_name),
                "taggername" => a.tagger_name.cmp(&b.tagger_name),
                "subject" => a.subject.cmp(&b.subject),
                "HEAD" => a.is_head.cmp(&b.is_head),
                "upstream" | "upstream:short" => a.upstream_short.cmp(&b.upstream_short),
                _ => a.full_ref.cmp(&b.full_ref),
            };
            if desc {
                ord.reverse()
            } else {
                ord
            }
        });
    }
}

fn format_ref_with_template(
    repo: &Repo,
    item: &FormattedRefItem,
    template: &str,
    abbrev_len: Option<usize>,
) -> String {
    let mut out = String::new();
    let bytes = template.as_bytes();
    let mut i = 0;

    // Simple recursive stack for `%(if)...%(then)...%(else)...%(end)` conditionals.
    let mut cond_stack: Vec<(bool, bool)> = Vec::new(); // (condition_met, in_else)
    let is_emitting = |stack: &[(bool, bool)]| -> bool {
        stack.iter().all(|&(met, in_else)| if in_else { !met } else { met })
    };

    while i < bytes.len() {
        if bytes[i] == b'%' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'%' {
                if is_emitting(&cond_stack) {
                    out.push('%');
                }
                i += 2;
                continue;
            }
            if bytes[i + 1] == b'(' {
                if let Some(close) = template[i + 2..].find(')') {
                    let atom = &template[i + 2..i + 2 + close];
                    i = i + 2 + close + 1;

                    if atom == "end" {
                        cond_stack.pop();
                        continue;
                    }
                    if atom == "else" {
                        if let Some(top) = cond_stack.last_mut() {
                            top.1 = true;
                        }
                        continue;
                    }
                    if atom == "then" {
                        continue;
                    }
                    if atom == "if" || atom.starts_with("if:") {
                        // Look ahead for the condition expression up to %(then).
                        if let Some(then_rel) = template[i..].find("%(then)") {
                            let cond_expr = &template[i..i + then_rel];
                            let evaluated = format_ref_with_template(repo, item, cond_expr, abbrev_len);
                            let met = if let Some(eq) = atom.strip_prefix("if:equals=") {
                                evaluated == eq
                            } else if let Some(neq) = atom.strip_prefix("if:notequals=") {
                                evaluated != neq
                            } else {
                                !evaluated.trim().is_empty()
                            };
                            cond_stack.push((met, false));
                            i = i + then_rel + "%(then)".len();
                            continue;
                        }
                    }

                    if is_emitting(&cond_stack) {
                        out.push_str(&eval_ref_atom(repo, item, atom, abbrev_len));
                    }
                    continue;
                }
            } else if i + 2 < bytes.len() && bytes[i + 1] == b'0' {
                // Hex escape like `%00`, `%09`, `%0a`
                if let Ok(val) = u8::from_str_radix(&template[i + 1..i + 3], 16) {
                    if is_emitting(&cond_stack) {
                        out.push(val as char);
                    }
                    i += 3;
                    continue;
                }
            }
        }
        let ch = template[i..].chars().next().unwrap();
        if is_emitting(&cond_stack) {
            out.push(ch);
        }
        i += ch.len_utf8();
    }
    out
}

fn eval_ref_atom(
    repo: &Repo,
    item: &FormattedRefItem,
    atom: &str,
    abbrev_len: Option<usize>,
) -> String {
    if atom.starts_with("color:") || atom.starts_with("align:") {
        return String::new();
    }
    match atom {
        "refname" => item.full_ref.clone(),
        "refname:short" => item.short_name.clone(),
        s if s.starts_with("refname:lstrip=") || s.starts_with("refname:strip=") => {
            let n = s.split('=').nth(1).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            strip_ref_components(&item.full_ref, n, true)
        }
        s if s.starts_with("refname:rstrip=") => {
            let n = s.split('=').nth(1).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            strip_ref_components(&item.full_ref, n, false)
        }
        "objectname" => item.oid.to_hex(),
        "objectname:short" => abbrev_oid(repo.odb(), repo.config(), &item.oid, abbrev_len),
        s if s.starts_with("objectname:short=") => {
            let n = s["objectname:short=".len()..].parse::<usize>().ok();
            abbrev_oid(repo.odb(), repo.config(), &item.oid, n)
        }
        "*objectname" => item.peeled_oid.map(|id| id.to_hex()).unwrap_or_default(),
        "*objectname:short" => item
            .peeled_oid
            .map(|id| abbrev_oid(repo.odb(), repo.config(), &id, abbrev_len))
            .unwrap_or_default(),
        "objecttype" => item.obj_kind.as_str().to_string(),
        "HEAD" => {
            if item.is_head {
                "*".to_string()
            } else {
                " ".to_string()
            }
        }
        "worktreepath" => item.worktree_path.clone().unwrap_or_default(),
        "symref" => item.symref_target.clone().unwrap_or_default(),
        "symref:short" => item
            .symref_target
            .as_deref()
            .map(|s| {
                s.strip_prefix("refs/heads/")
                    .or_else(|| s.strip_prefix("refs/remotes/"))
                    .or_else(|| s.strip_prefix("refs/tags/"))
                    .unwrap_or(s)
                    .to_string()
            })
            .unwrap_or_default(),
        "upstream" => item.upstream_full.clone().unwrap_or_default(),
        "upstream:short" => item.upstream_short.clone().unwrap_or_default(),
        "upstream:remotename" => item.upstream_remote.clone().unwrap_or_default(),
        "upstream:remoteref" => item.upstream_merge.clone().unwrap_or_default(),
        "upstream:track" => format_upstream_track(item, true),
        "upstream:track,nobracket" => format_upstream_track(item, false),
        "upstream:trackshort" => match item.upstream_track {
            Some((0, 0)) => "=".to_string(),
            Some((a, 0)) if a > 0 => ">".to_string(),
            Some((0, b)) if b > 0 => "<".to_string(),
            Some((a, b)) if a > 0 && b > 0 => "<>".to_string(),
            _ => String::new(),
        },
        "subject" | "contents:subject" => item.subject.clone(),
        "body" | "contents:body" => item.body.clone(),
        "contents" => item.contents.clone(),
        s if s.starts_with("contents:lines=") => {
            let n = s["contents:lines=".len()..].parse::<usize>().unwrap_or(1);
            item.contents.lines().take(n).collect::<Vec<_>>().join("\n")
        }
        "authorname" => item.author_name.clone(),
        "authoremail" => item.author_email.clone(),
        "authordate" | "authordate:unix" => item.author_time.to_string(),
        "committername" => item.committer_name.clone(),
        "committeremail" => item.committer_email.clone(),
        "committerdate" | "committerdate:unix" => item.committer_time.to_string(),
        "taggername" => item.tagger_name.clone(),
        "taggeremail" => item.tagger_email.clone(),
        "taggerdate" | "taggerdate:unix" => item.tagger_time.to_string(),
        "creatordate" | "creatordate:unix" => item.creator_time.to_string(),
        _ => String::new(),
    }
}

fn strip_ref_components(full: &str, n: usize, left: bool) -> String {
    let parts: Vec<&str> = full.split('/').collect();
    if left {
        if n >= parts.len() {
            String::new()
        } else {
            parts[n..].join("/")
        }
    } else if n >= parts.len() {
        String::new()
    } else {
        parts[..parts.len() - n].join("/")
    }
}

fn format_upstream_track(item: &FormattedRefItem, bracketed: bool) -> String {
    let inner = if item.upstream_gone {
        "gone".to_string()
    } else {
        match item.upstream_track {
            Some((0, 0)) | None => return String::new(),
            Some((a, 0)) => format!("ahead {}", a),
            Some((0, b)) => format!("behind {}", b),
            Some((a, b)) => format!("ahead {}, behind {}", a, b),
        }
    };
    if bracketed {
        format!("[{}]", inner)
    } else {
        inner
    }
}

// ===========================================================================
// 6. `git branch`
// ===========================================================================

pub(crate) fn cmd_branch(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;

    let mut list_mode = false;
    let mut show_current = false;
    let mut scope = BranchListScope::Local;
    let mut verbose: u8 = 0;
    let mut delete = false;
    let mut force = false;
    let mut rename = false;
    let mut copy = false;
    let mut edit_description = false;
    let mut track: Option<bool> = None;
    let mut set_upstream_to: Option<String> = None;
    let mut unset_upstream = false;
    let mut contains: Vec<String> = Vec::new();
    let mut no_contains: Vec<String> = Vec::new();
    let mut merged: Vec<String> = Vec::new();
    let mut no_merged: Vec<String> = Vec::new();
    let mut points_at: Option<String> = None;
    let mut sort_keys: Vec<String> = Vec::new();
    let mut format: Option<String> = None;
    let mut create_reflog = false;
    let mut ignore_case = false;
    let mut abbrev: Option<usize> = None;
    let mut quiet = false;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if after_dd {
            positional.push(arg.to_string());
            i += 1;
            continue;
        }
        match arg {
            "--" => after_dd = true,
            "-a" | "--all" => scope = BranchListScope::All,
            "-r" | "--remotes" => scope = BranchListScope::Remotes,
            "-l" | "--list" => list_mode = true,
            "--show-current" => show_current = true,
            "-v" | "--verbose" => verbose = verbose.saturating_add(1),
            "-vv" => verbose = verbose.saturating_add(2),
            "-d" | "--delete" => delete = true,
            "-D" => {
                delete = true;
                force = true;
            }
            "-m" | "--move" => rename = true,
            "-M" => {
                rename = true;
                force = true;
            }
            "-c" | "--copy" => copy = true,
            "-C" => {
                copy = true;
                force = true;
            }
            "--edit-description" => edit_description = true,
            "-f" | "--force" => force = true,
            "-t" | "--track" => track = Some(true),
            "--no-track" => track = Some(false),
            "--unset-upstream" => unset_upstream = true,
            "--create-reflog" => create_reflog = true,
            "--no-create-reflog" => create_reflog = false,
            "-i" | "--ignore-case" => ignore_case = true,
            "--no-ignore-case" => ignore_case = false,
            "-q" | "--quiet" => quiet = true,
            "--no-abbrev" => abbrev = Some(40),
            "--abbrev" => abbrev = Some(7),
            "--color" | "--no-color" | "--column" | "--no-column" => {}
            "-u" | "--set-upstream-to" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--set-upstream-to' requires a value"))?;
                set_upstream_to = Some(v.clone());
            }
            "--contains" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    contains.push(v.clone());
                    i += 1;
                } else {
                    contains.push("HEAD".to_string());
                }
                list_mode = true;
            }
            "--no-contains" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    no_contains.push(v.clone());
                    i += 1;
                } else {
                    no_contains.push("HEAD".to_string());
                }
                list_mode = true;
            }
            "--merged" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    merged.push(v.clone());
                    i += 1;
                } else {
                    merged.push("HEAD".to_string());
                }
                list_mode = true;
            }
            "--no-merged" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    no_merged.push(v.clone());
                    i += 1;
                } else {
                    no_merged.push("HEAD".to_string());
                }
                list_mode = true;
            }
            "--points-at" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    points_at = Some(v.clone());
                    i += 1;
                } else {
                    points_at = Some("HEAD".to_string());
                }
                list_mode = true;
            }
            "--sort" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--sort' requires a value"))?;
                sort_keys.push(v.clone());
            }
            "--format" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--format' requires a value"))?;
                format = Some(v.clone());
            }
            s if s.starts_with("--set-upstream-to=") => {
                set_upstream_to = Some(s["--set-upstream-to=".len()..].to_string());
            }
            s if s.starts_with("-u") && s.len() > 2 => {
                set_upstream_to = Some(s[2..].to_string());
            }
            s if s.starts_with("--track=") => {
                track = Some(true);
            }
            s if s.starts_with("--contains=") => {
                contains.push(s["--contains=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--no-contains=") => {
                no_contains.push(s["--no-contains=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--merged=") => {
                merged.push(s["--merged=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--no-merged=") => {
                no_merged.push(s["--no-merged=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--points-at=") => {
                points_at = Some(s["--points-at=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--sort=") => {
                sort_keys.push(s["--sort=".len()..].to_string());
            }
            s if s.starts_with("--format=") => {
                format = Some(s["--format=".len()..].to_string());
            }
            s if s.starts_with("--abbrev=") => {
                let n = s["--abbrev=".len()..]
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --abbrev value '{}'", s)))?;
                abbrev = Some(n);
            }
            s if s.starts_with("--color=") || s.starts_with("--column=") => {}
            s if s.starts_with('-') && !s.starts_with("--") && s.len() > 2 => {
                // Combined short flags like `-av`, `-dr`, `-Df`, `-rv`, `-vv`.
                for ch in s[1..].chars() {
                    match ch {
                        'a' => scope = BranchListScope::All,
                        'r' => scope = BranchListScope::Remotes,
                        'l' => list_mode = true,
                        'v' => verbose = verbose.saturating_add(1),
                        'd' => delete = true,
                        'D' => {
                            delete = true;
                            force = true;
                        }
                        'm' => rename = true,
                        'M' => {
                            rename = true;
                            force = true;
                        }
                        'c' => copy = true,
                        'C' => {
                            copy = true;
                            force = true;
                        }
                        'f' => force = true,
                        't' => track = Some(true),
                        'i' => ignore_case = true,
                        'q' => quiet = true,
                        _ => {
                            return Err(CliError::usage(format!("unknown switch `{}`", ch)));
                        }
                    }
                }
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => positional.push(arg.to_string()),
        }
        i += 1;
    }

    let has_modify_op = delete
        || rename
        || copy
        || edit_description
        || set_upstream_to.is_some()
        || unset_upstream
        || show_current;
    if list_mode && has_modify_op {
        return Err(CliError::usage(
            "branch listing options cannot be combined with modification options",
        ));
    }

    // 1. `--show-current`
    if show_current {
        match repo.refs().read_head()? {
            Head::Attached { refname, .. } | Head::Unborn { refname } => {
                if let Some(short) = refname.strip_prefix("refs/heads/") {
                    println!("{}", short);
                }
            }
            Head::Detached { .. } => {}
        }
        return Ok(0);
    }

    // 2. Delete (`-d` / `-D`)
    if delete {
        if positional.is_empty() {
            return Err(CliError::fatal("branch name required"));
        }
        let mut had_err = false;
        for raw_name in &positional {
            let expanded = match crate::cmd::rev_parse::try_expand_at_shorthand(&repo, raw_name) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("error: {}", e);
                    had_err = true;
                    continue;
                }
            };
            if scope == BranchListScope::Remotes {
                let (full_str, display_name) = match expanded {
                    Some((full_ref, tail)) if tail.is_empty() => {
                        if let Some(disp) = full_ref.strip_prefix("refs/remotes/") {
                            (full_ref.clone(), disp.to_string())
                        } else {
                            let disp = full_ref
                                .strip_prefix("refs/heads/")
                                .unwrap_or(&full_ref);
                            eprintln!("error: remote-tracking branch '{}' not found.", disp);
                            had_err = true;
                            continue;
                        }
                    }
                    _ => {
                        let full = if raw_name.starts_with("refs/remotes/") {
                            raw_name.clone()
                        } else {
                            format!("refs/remotes/{}", raw_name)
                        };
                        (full, raw_name.clone())
                    }
                };
                match repo.refs().resolve(&full_str)? {
                    Some(oid) => {
                        let short = abbrev_oid(repo.odb(), repo.config(), &oid, abbrev);
                        let rn = RefName::new(&full_str)?;
                        repo.refs().delete(&rn, Some(&oid))?;
                        if !quiet {
                            println!(
                                "Deleted remote-tracking branch {} (was {}).",
                                display_name, short
                            );
                        }
                    }
                    None => {
                        eprintln!("error: remote-tracking branch '{}' not found.", display_name);
                        had_err = true;
                    }
                }
            } else {
                let target_name = match expanded {
                    Some((full_ref, tail)) if tail.is_empty() => {
                        if let Some(short) = full_ref.strip_prefix("refs/heads/") {
                            short.to_string()
                        } else {
                            let disp = full_ref
                                .strip_prefix("refs/remotes/")
                                .unwrap_or(&full_ref);
                            eprintln!("error: branch '{}' not found.", disp);
                            had_err = true;
                            continue;
                        }
                    }
                    _ => raw_name.clone(),
                };
                if let Err(msg) = delete_local_branch_cli(&repo, &target_name, force, quiet, abbrev)
                {
                    eprintln!("error: {}", msg);
                    had_err = true;
                }
            }
        }
        return Ok(if had_err { 1 } else { 0 });
    }

    // 2b. Edit description (`--edit-description`)
    if edit_description {
        if positional.len() > 1 {
            return Err(CliError::fatal(
                "cannot edit description of more than one branch",
            ));
        }
        let target = if let Some(arg) = positional.first() {
            resolve_local_branch_arg(&repo, arg, true)?
        } else {
            match repo.refs().read_head()? {
                Head::Attached { refname, .. } | Head::Unborn { refname } => refname
                    .strip_prefix("refs/heads/")
                    .map(str::to_string)
                    .ok_or_else(|| CliError::fail("cannot edit description of detached HEAD"))?,
                Head::Detached { .. } => {
                    return Err(CliError::fail("cannot edit description of detached HEAD"));
                }
            }
        };
        let full = format!("refs/heads/{}", target);
        if repo.refs().resolve(&full)?.is_none() {
            if is_unborn_head_branch(&repo, &target) {
                return Err(CliError::fail(format!(
                    "No commit on branch '{}' yet.",
                    target
                )));
            }
            return Err(CliError::fail(format!("No branch named '{}'.", target)));
        }
        let editor = crate::cmd::exec::resolve_editor(repo.config())?;
        let desc_key = format!("branch.{}.description", target);
        let existing = repo.config().get(&desc_key).unwrap_or_default();
        let comment_char = comment_char_from_config(repo.config());
        let mut prefill = existing;
        if !prefill.ends_with('\n') {
            prefill.push('\n');
        }
        prefill.push_str(&format!(
            "{} Please edit the description for the branch\n{}   {}\n{} Lines starting with '{}' will be stripped.\n",
            comment_char, comment_char, target, comment_char, comment_char
        ));
        let desc_path = repo.paths().git_dir().join("EDIT_DESCRIPTION");
        let edited = crate::cmd::exec::edit_content_file(
            &editor,
            &desc_path,
            prefill.as_bytes(),
            Some(&repo),
            None,
        )?;
        let cleaned = crate::cmd::setup::stripspace_bytes(
            &edited,
            true,
            false,
            comment_char as u8,
        );
        let cleaned = String::from_utf8_lossy(&cleaned);
        let local_cfg = repo.paths().common_dir().join("config");
        if cleaned.trim().is_empty() {
            Config::unset_in_file(&local_cfg, &desc_key, true)?;
        } else {
            Config::set_in_file(&local_cfg, &desc_key, &cleaned, true)?;
        }
        return Ok(0);
    }

    // 3. Rename (`-m` / `-M`)
    if rename {
        let (old_raw, new_raw) = match positional.len() {
            1 => {
                let cur = current_local_branch_name(&repo)?;
                (cur, positional[0].clone())
            }
            2 => (positional[0].clone(), positional[1].clone()),
            _ => return Err(CliError::fatal("too many arguments for a rename operation")),
        };
        let old_name = resolve_local_branch_arg(&repo, &old_raw, true)
            .unwrap_or_else(|_| old_raw.clone());
        let new_name = resolve_local_branch_arg(&repo, &new_raw, false)?;
        let old_short = old_name.as_str();
        if !RefName::is_valid_branch_name(old_short) {
            rename_misnamed_branch_cli(&repo, &old_name, &new_name, force)?;
        } else {
            let old_full = format!("refs/heads/{}", old_short);
            if repo.refs().resolve(&old_full)?.is_none()
                && !is_unborn_head_branch(&repo, old_short)
            {
                return Err(CliError::fatal(format!(
                    "No branch named '{}'.",
                    old_short
                )));
            }
            if force && old_short == new_name {
                return Ok(0);
            }
            let lib_new = if new_name.starts_with("refs/heads/") {
                format!("refs/heads/{}", new_name)
            } else {
                new_name
            };
            rename_branch(repo.paths(), repo.refs(), old_short, &lib_new, force)?;
        }
        return Ok(0);
    }

    // 4. Copy (`-c` / `-C`)
    if copy {
        let (old_raw, new_raw) = match positional.len() {
            1 => {
                let cur = current_local_branch_name(&repo)?;
                (cur, positional[0].clone())
            }
            2 => (positional[0].clone(), positional[1].clone()),
            _ => return Err(CliError::fatal("too many arguments for a copy operation")),
        };
        let old_short = resolve_local_branch_arg(&repo, &old_raw, true)?;
        let new_name = resolve_local_branch_arg(&repo, &new_raw, false)?;
        let old_full = format!("refs/heads/{}", old_short);
        if repo.refs().resolve(&old_full)?.is_none() {
            if is_unborn_head_branch(&repo, &old_short) {
                return Err(CliError::fatal(format!(
                    "No commit on branch '{}' yet.",
                    old_short
                )));
            }
            return Err(CliError::fatal(format!(
                "No branch named '{}'.",
                old_short
            )));
        }
        if force && old_short == new_name {
            return Ok(0);
        }
        let lib_new = if new_name.starts_with("refs/heads/") {
            format!("refs/heads/{}", new_name)
        } else {
            new_name
        };
        copy_branch(repo.paths(), repo.refs(), &old_short, &lib_new, force)?;
        return Ok(0);
    }

    // 5. Upstream management (`-u` / `--unset-upstream`)
    if let Some(ref upstream) = set_upstream_to {
        let target_short = match positional.len() {
            0 => current_local_branch_name(&repo)?,
            1 => resolve_local_branch_arg(&repo, &positional[0], true)?,
            _ => return Err(CliError::fatal("too many arguments to set new upstream")),
        };
        let target_full = format!("refs/heads/{}", target_short);
        if repo.refs().resolve(&target_full)?.is_none() {
            if is_unborn_head_branch(&repo, &target_short) {
                return Err(CliError::fatal(format!(
                    "No commit on branch '{}' yet.",
                    target_short
                )));
            }
            return Err(CliError::fatal(format!(
                "branch '{}' does not exist",
                target_short
            )));
        }
        let eff_upstream = match crate::cmd::rev_parse::try_expand_at_shorthand(&repo, upstream)? {
            Some((full_ref, tail)) if tail.is_empty() => full_ref,
            _ => upstream.clone(),
        };
        set_branch_upstream(repo.paths(), repo.refs(), &target_short, Some(&eff_upstream))?;
        if !quiet {
            let disp = eff_upstream
                .strip_prefix("refs/remotes/")
                .or_else(|| eff_upstream.strip_prefix("refs/heads/"))
                .unwrap_or(&eff_upstream);
            println!("branch '{}' set up to track '{}'.", target_short, disp);
        }
        return Ok(0);
    }
    if unset_upstream {
        let target_short = match positional.len() {
            0 => current_local_branch_name(&repo)?,
            1 => resolve_local_branch_arg(&repo, &positional[0], true)?,
            _ => return Err(CliError::fatal("too many arguments to unset upstream")),
        };
        let target_full = format!("refs/heads/{}", target_short);
        if repo.refs().resolve(&target_full)?.is_none() {
            if is_unborn_head_branch(&repo, &target_short) {
                return Err(CliError::fatal(format!(
                    "No commit on branch '{}' yet.",
                    target_short
                )));
            }
            return Err(CliError::fatal(format!(
                "branch '{}' does not exist",
                target_short
            )));
        }
        set_branch_upstream(repo.paths(), repo.refs(), &target_short, None)?;
        return Ok(0);
    }

    // 6. Decide List vs Create:
    // List if explicit `--list`, or no positional args, or `-a`/`-r`/`-v`/`--format`/`--sort`/`--merged`/`--contains`/`--points-at`.
    let is_list = list_mode
        || positional.is_empty()
        || format.is_some()
        || !sort_keys.is_empty()
        || verbose > 0
        || scope != BranchListScope::Local;

    if !is_list {
        // Create branch: `git branch [<options>] <branchname> [<start-point>]`
        if positional.len() > 2 {
            return Err(CliError::usage(
                "usage: git branch [<options>] <branchname> [<start-point>]",
            ));
        }
        let branch_name_owned = resolve_local_branch_arg(&repo, &positional[0], false)?;
        let branch_name = branch_name_owned.as_str();
        let start_spec = positional.get(1).map(String::as_str);
        let expanded_start_ref = match start_spec {
            Some(spec) => match crate::cmd::rev_parse::try_expand_at_shorthand(&repo, spec)? {
                Some((full_ref, tail)) if tail.is_empty() => Some(full_ref),
                _ => None,
            },
            None => None,
        };
        let target_oid = match start_spec {
            Some(spec) => {
                let oid = crate::cmd::rev_parse::resolve_rev_extended(&repo, None, spec)?;
                Some(peel_to_commit(repo.odb(), &oid)?)
            }
            None => None,
        };

        let effective_track_spec = expanded_start_ref.as_deref().or(start_spec);
        let auto_track = track.unwrap_or_else(|| {
            if let Some(spec) = effective_track_spec {
                // Default `branch.autoSetupMerge = true`: track remote-tracking branches.
                let cfg_val = repo
                    .config()
                    .get("branch.autosetupmerge")
                    .unwrap_or_else(|| "true".to_string());
                match cfg_val.to_ascii_lowercase().as_str() {
                    "false" | "never" | "0" => false,
                    "always" => true,
                    _ => {
                        let remote_ref = if spec.starts_with("refs/remotes/") {
                            spec.to_string()
                        } else {
                            format!("refs/remotes/{}", spec)
                        };
                        repo.refs().read(&remote_ref).ok().flatten().is_some()
                    }
                }
            } else {
                false
            }
        });

        let upstream = if auto_track {
            effective_track_spec.map(str::to_string)
        } else {
            None
        };

        let full_ref_str = format!("refs/heads/{}", branch_name);
        if let Some(conflict) =
            crate::cmd::refs_packed::find_df_conflict_ref(&repo, &full_ref_str)?
        {
            return Err(CliError::fatal(format!(
                "cannot lock ref '{}': '{}' exists; cannot create '{}'",
                full_ref_str, conflict, full_ref_str
            )));
        }

        let existed_before = repo.refs().read(&full_ref_str)?.is_some();
        let had_reflog_before = repo.refs().reflog_exists(&full_ref_str);
        let prev_reflog_len = if had_reflog_before {
            repo.refs().reflog(&full_ref_str).map(|v| v.len()).unwrap_or(0)
        } else {
            0
        };
        let logs_root = repo.paths().common_dir().join("logs");
        let log_path = logs_root.join(&full_ref_str);
        if log_path.is_dir() {
            remove_empty_dir_tree(&log_path);
        }

        let should_log = crate::cli_util::should_log_ref(&repo, &full_ref_str, create_reflog);
        let bopts = BranchOptions {
            force,
            track: auto_track,
            upstream: upstream.clone(),
            switch: false,
            copy_reflog: create_reflog,
        };
        let lib_branch_name = if branch_name.starts_with("refs/heads/") {
            format!("refs/heads/{}", branch_name)
        } else {
            branch_name.to_string()
        };
        create_branch(repo.paths(), repo.refs(), &lib_branch_name, target_oid, &bopts)?;

        if !should_log {
            if !had_reflog_before {
                let _ = fs::remove_file(&log_path);
                crate::cmd::refs_packed::prune_empty_parents_until(&log_path, &logs_root);
            }
        } else {
            let expected_msg = if existed_before {
                format!("branch: Reset to {}", start_spec.unwrap_or("HEAD"))
            } else {
                format!("branch: Created from {}", start_spec.unwrap_or("HEAD"))
            };
            let mut entries = repo.refs().reflog(&full_ref_str).unwrap_or_default();
            let resolved_who = IdentResolver::new(repo.config()).resolve_committer(None).ok();
            if entries.len() > prev_reflog_len {
                if let Some(last) = entries.last_mut() {
                    let who = resolved_who.unwrap_or_else(|| last.who().clone());
                    if last.message() != expected_msg || last.who() != &who {
                        let updated = rgit_refs_config::ReflogEntry::new(
                            *last.old(),
                            *last.new_id(),
                            who,
                            expected_msg,
                        );
                        *last = updated;
                        crate::cmd::reflog::write_reflog_file_atomic(
                            repo.config(),
                            &logs_root,
                            &log_path,
                            &entries,
                        )?;
                    }
                }
            } else if let Some(oid) = repo.refs().resolve(&full_ref_str)? {
                let who = match resolved_who {
                    Some(w) => w,
                    None => IdentResolver::new(repo.config()).resolve_committer(None)?,
                };
                let _ = repo.refs().append_reflog(
                    &full_ref_str,
                    &ObjectId::null(),
                    &oid,
                    &who,
                    &expected_msg,
                );
            }
        }
        if let Some(ref up) = upstream {
            if !quiet {
                println!("branch '{}' set up to track '{}'.", branch_name, up);
            }
        }
        return Ok(0);
    }

    // 7. List branches!
    let resolve_filter_commits = |specs: &[String]| -> Result<Vec<ObjectId>, CliError> {
        let mut out = Vec::with_capacity(specs.len());
        for s in specs {
            let oid = resolve_rev(&repo, s)?;
            out.push(peel_to_commit(repo.odb(), &oid)?);
        }
        Ok(out)
    };

    let merged_oids = resolve_filter_commits(&merged)?;
    let no_merged_oids = resolve_filter_commits(&no_merged)?;
    let contains_oids = resolve_filter_commits(&contains)?;
    let no_contains_oids = resolve_filter_commits(&no_contains)?;
    let points_at_oid = match points_at.as_deref() {
        None => None,
        Some(s) => Some(resolve_rev(&repo, s)?),
    };

    let passes_commit_filters = |id: &ObjectId| -> Result<bool, CliError> {
        if !merged_oids.is_empty() {
            let mut ok = false;
            for m in &merged_oids {
                if is_ancestor(repo.odb(), id, m)? {
                    ok = true;
                    break;
                }
            }
            if !ok {
                return Ok(false);
            }
        }
        for nm in &no_merged_oids {
            if is_ancestor(repo.odb(), id, nm)? {
                return Ok(false);
            }
        }
        if !contains_oids.is_empty() {
            let mut ok = false;
            for c in &contains_oids {
                if is_ancestor(repo.odb(), c, id)? {
                    ok = true;
                    break;
                }
            }
            if !ok {
                return Ok(false);
            }
        }
        for nc in &no_contains_oids {
            if is_ancestor(repo.odb(), nc, id)? {
                return Ok(false);
            }
        }
        if let Some(ref pa) = points_at_oid {
            if id != pa {
                return Ok(false);
            }
        }
        Ok(true)
    };

    // Map branches checked out in linked worktrees (`+` prefix).
    let mut wt_by_ref: HashMap<String, String> = HashMap::new();
    if let Ok(wt_list) = WorktreeOps::new(repo.paths()).list() {
        for wt in wt_list.worktrees {
            if let Some(br) = wt.branch {
                wt_by_ref.insert(br, wt.path.display().to_string());
            }
        }
    }

    let filter_opts = BranchListOptions {
        scope,
        patterns: Vec::new(),
        merged: None,
        no_merged: None,
        contains: None,
        no_contains: None,
        points_at: None,
    };
    let all_branches: Vec<BranchInfo> = list_branches_filtered(repo.refs(), Some(repo.odb()), &filter_opts)?;
    let mut branches = Vec::with_capacity(all_branches.len());
    for br in all_branches {
        if passes_commit_filters(&br.id)? {
            branches.push(br);
        }
    }

    let mut items: Vec<FormattedRefItem> = Vec::new();

    // Include detached HEAD entry when listing local or all branches and no pattern excludes it.
    if scope != BranchListScope::Remotes {
        if let Head::Detached { id } = repo.refs().read_head()? {
            let include_detached = positional.is_empty() && passes_commit_filters(&id)?;
            if include_detached {
                let short_id = abbrev_oid(repo.odb(), repo.config(), &id, abbrev);
                let label = format!("(HEAD detached at {})", short_id);
                let item = populate_ref_item(
                    &repo,
                    "HEAD".to_string(),
                    label.clone(),
                    label,
                    id,
                    true,
                    true,
                    None,
                    repo.paths().work_tree().map(|p| p.display().to_string()),
                    None,
                )?;
                items.push(item);
            }
        }
    }

    for br in branches {
        if !positional.is_empty()
            && !positional
                .iter()
                .any(|pat| glob_match_pattern(pat, &br.name, ignore_case))
        {
            continue;
        }
        let is_remote = br.refname.starts_with("refs/remotes/");
        let display_name = if scope == BranchListScope::All && is_remote {
            format!("remotes/{}", br.name)
        } else {
            br.name.clone()
        };
        let symref_target = match repo.refs().read(&br.refname)? {
            Some(RefValue::Symbolic(t)) => Some(t.as_str().to_string()),
            _ => None,
        };
        let upstream_info = if !is_remote {
            branch_upstream_tuple(repo.config(), &br.name)
        } else {
            None
        };
        let wt_path = wt_by_ref.get(&br.refname).cloned();
        let item = populate_ref_item(
            &repo,
            br.refname,
            br.name,
            display_name,
            br.id,
            br.is_head,
            false,
            symref_target,
            wt_path,
            upstream_info,
        )?;
        items.push(item);
    }

    if sort_keys.is_empty() {
        if let Some(cfg_sort) = repo.config().get("branch.sort") {
            if !cfg_sort.trim().is_empty() {
                sort_keys.push(cfg_sort);
            }
        }
    }
    if !sort_keys.is_empty() {
        // Keep detached HEAD first unless explicit sort reorders it, matching Git.
        let detached_first = items.first().is_some_and(|it| it.is_detached_head);
        if detached_first && items.len() > 1 {
            sort_ref_items(&mut items[1..], &sort_keys);
        } else {
            sort_ref_items(&mut items, &sort_keys);
        }
    }

    let current_wt = repo.paths().work_tree().map(|p| p.display().to_string());
    let max_name_len = items.iter().map(|it| it.display_name.len()).max().unwrap_or(0);

    for item in &items {
        if let Some(ref fmt) = format {
            println!("{}", format_ref_with_template(&repo, item, fmt, abbrev));
            continue;
        }
        let prefix = if item.is_head {
            "* "
        } else if item.worktree_path.is_some() && item.worktree_path != current_wt {
            "+ "
        } else {
            "  "
        };

        if let Some(ref sym) = item.symref_target {
            let sym_short = sym.strip_prefix("refs/remotes/").unwrap_or(sym);
            println!("{}{} -> {}", prefix, item.display_name, sym_short);
            continue;
        }

        if verbose == 0 {
            println!("{}{}", prefix, item.display_name);
        } else {
            let short_oid = abbrev_oid(repo.odb(), repo.config(), &item.oid, abbrev);
            let pad = max_name_len.saturating_sub(item.display_name.len());
            let track_str = if verbose >= 2 {
                if let Some(ref us) = item.upstream_short {
                    let t = format_upstream_track(item, false);
                    if t.is_empty() {
                        format!("[{}] ", us)
                    } else {
                        format!("[{}: {}] ", us, t)
                    }
                } else {
                    String::new()
                }
            } else {
                let t = format_upstream_track(item, true);
                if t.is_empty() {
                    String::new()
                } else {
                    format!("{} ", t)
                }
            };
            println!(
                "{}{}{} {} {}{}",
                prefix,
                item.display_name,
                " ".repeat(pad),
                short_oid,
                track_str,
                item.subject
            );
        }
    }

    Ok(0)
}

fn is_unborn_head_branch(repo: &Repo, short_branch: &str) -> bool {
    let full = format!("refs/heads/{}", short_branch);
    matches!(
        repo.refs().read_head(),
        Ok(Head::Unborn { ref refname }) if refname == &full
    )
}

fn current_local_branch_name(repo: &Repo) -> Result<String, CliError> {
    match repo.refs().read_head()? {
        Head::Attached { refname, .. } | Head::Unborn { refname } => refname
            .strip_prefix("refs/heads/")
            .map(str::to_string)
            .ok_or_else(|| CliError::fatal("HEAD is not pointing to a local branch")),
        Head::Detached { .. } => Err(CliError::fatal("HEAD is detached")),
    }
}

/// Checks whether `full_ref` is currently checked out in the current non-bare worktree or any
/// linked worktree, returning a human-readable refusal message when blocked.
fn check_branch_not_checked_out(
    repo: &Repo,
    short: &str,
    full_ref: &str,
    verb: &str,
) -> Result<(), String> {
    let is_bare_without_wt = repo.paths().is_bare() && repo.paths().work_tree().is_none();
    if !is_bare_without_wt {
        if let Ok(Head::Attached { refname, .. } | Head::Unborn { refname }) =
            repo.refs().read_head()
        {
            if refname == full_ref {
                return Err(format!(
                    "Cannot {} branch '{}' checked out at current worktree",
                    verb, short
                ));
            }
        }
    }
    if let Ok(wt_list) = WorktreeOps::new(repo.paths()).list() {
        for wt in wt_list.worktrees {
            if wt.branch.as_deref() == Some(full_ref) {
                return Err(format!(
                    "Cannot {} branch '{}' checked out at '{}'",
                    verb,
                    short,
                    wt.path.display()
                ));
            }
        }
    }
    Ok(())
}

/// Enforces Git's `branch -d` merged-ancestry check for misnamed branches (`HEAD`, `-dash`, etc.)
/// that bypass `rgit_merge_rebase::delete_branch`.
fn check_special_branch_merged(repo: &Repo, short: &str, branch_oid: &ObjectId) -> Result<(), String> {
    let upstream_oid = resolve_branch_upstream_fullref(repo.config(), short)
        .and_then(|refname| repo.refs().resolve(&refname).ok().flatten());
    let check_tip = if let Some(up) = upstream_oid {
        Some(up)
    } else {
        repo.refs().resolve("HEAD").ok().flatten()
    };
    let Some(tip_oid) = check_tip else {
        return Err(format!(
            "The branch '{}' is not fully merged.\nIf you are sure you want to delete it, run 'git branch -D {}'.",
            short, short
        ));
    };
    let merged = is_ancestor(repo.odb(), branch_oid, &tip_oid).map_err(|e| e.to_string())?;
    if !merged {
        return Err(format!(
            "The branch '{}' is not fully merged.\nIf you are sure you want to delete it, run 'git branch -D {}'.",
            short, short
        ));
    }
    Ok(())
}

/// Recursively removes empty subdirectories under `dir` and then removes `dir` itself if empty.
fn remove_empty_dir_tree(dir: &Path) {
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                remove_empty_dir_tree(&p);
            }
        }
    }
    let _ = fs::remove_dir(dir);
}

/// Deletes a local branch for `git branch -d/-D`, reusing `refs_tx` and `refs_packed` for
/// symrefs (including broken/dangling symrefs), `refs/heads/HEAD`, `refs/heads/-dash`, and
/// broken refnames while delegating standard valid branches to `rgit_merge_rebase::delete_branch`.
fn delete_local_branch_cli(
    repo: &Repo,
    name: &str,
    force: bool,
    quiet: bool,
    abbrev: Option<usize>,
) -> Result<(), String> {
    use crate::cmd::refs_tx::{
        inspect_ref_no_deref, refname_is_safe, BatchOp, PreparedTx, RefInspection, ReflogCreateMode,
    };

    let short = name.strip_prefix("refs/heads/").unwrap_or(name);
    let full_str = format!("refs/heads/{}", short);
    if !refname_is_safe(&full_str) {
        return Err(format!("branch '{}' not found.", name));
    }

    let insp = inspect_ref_no_deref(repo, &full_str).map_err(|e| e.message)?;

    // 1. Symbolic refs under `refs/heads/` (including broken-named and dangling symrefs):
    //    delete without dereferencing and report `(was <symref-target>)`.
    if let RefInspection::Symbolic(sym_target) = insp {
        check_branch_not_checked_out(repo, short, &full_str, "delete")?;
        let op = BatchOp::Delete {
            refname: full_str.clone(),
            old_oid: None,
            no_deref: true,
        };
        PreparedTx::prepare(repo, &[op])
            .and_then(|tx| tx.commit(ReflogCreateMode::Default, None))
            .map_err(|e| e.message)?;
        let local_cfg = repo.paths().common_dir().join("config");
        let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", short));
        if !quiet {
            println!("Deleted branch {} (was {}).", name, sym_target);
        }
        return Ok(());
    }

    // 2. Non-standard branch names rejected by `RefName::is_valid_branch_name`
    //    (`HEAD`, `-dash`, and broken refnames like `broken...ref`).
    if !RefName::is_valid_branch_name(short) {
        match insp {
            RefInspection::Missing => {
                return Err(format!("branch '{}' not found.", name));
            }
            RefInspection::Direct(oid) | RefInspection::Packed(oid) => {
                check_branch_not_checked_out(repo, short, &full_str, "delete")?;
                let is_valid_ref = crate::cmd::refs::validate_ref_format_cli(&full_str, false, false);
                if is_valid_ref {
                    if !force {
                        check_special_branch_merged(repo, short, &oid)?;
                    }
                    let op = BatchOp::Delete {
                        refname: full_str.clone(),
                        old_oid: Some(oid),
                        no_deref: true,
                    };
                    PreparedTx::prepare(repo, &[op])
                        .and_then(|tx| tx.commit(ReflogCreateMode::Default, None))
                        .map_err(|e| e.message)?;
                    let local_cfg = repo.paths().common_dir().join("config");
                    let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", short));
                    if !quiet {
                        let ab = abbrev_oid(repo.odb(), repo.config(), &oid, abbrev);
                        println!("Deleted branch {} (was {}).", name, ab);
                    }
                } else {
                    let op = BatchOp::Delete {
                        refname: full_str.clone(),
                        old_oid: None,
                        no_deref: true,
                    };
                    PreparedTx::prepare(repo, &[op])
                        .and_then(|tx| tx.commit(ReflogCreateMode::Default, None))
                        .map_err(|e| e.message)?;
                    let local_cfg = repo.paths().common_dir().join("config");
                    let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", short));
                    if !quiet {
                        println!("Deleted branch {} (was broken).", name);
                    }
                }
                return Ok(());
            }
            RefInspection::Broken => {
                check_branch_not_checked_out(repo, short, &full_str, "delete")?;
                let loose_path = repo.paths().common_dir().join(&full_str);
                let _ = fs::remove_file(&loose_path);
                let stop = repo.paths().common_dir().join("refs/heads");
                crate::cmd::refs_packed::prune_empty_parents_until(&loose_path, &stop);
                let _ = repo.refs().delete_reflog(&full_str);
                let local_cfg = repo.paths().common_dir().join("config");
                let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", short));
                if !quiet {
                    println!("Deleted branch {} (was broken).", name);
                }
                return Ok(());
            }
            RefInspection::Symbolic(_) => unreachable!(),
        }
    }

    // 3. Standard valid local branch -> delegate to `rgit_merge_rebase::delete_branch`.
    let old_oid = repo.refs().resolve(&full_str).ok().flatten();
    delete_branch(repo.paths(), repo.refs(), name, force).map_err(|e| e.to_string())?;
    if !quiet {
        let short_oid = old_oid
            .map(|id| abbrev_oid(repo.odb(), repo.config(), &id, abbrev))
            .unwrap_or_default();
        println!("Deleted branch {} (was {}).", name, short_oid);
    }
    Ok(())
}

/// Renames a misnamed branch (e.g. `HEAD` or `-dash`, where `refs/heads/<old>` is a valid
/// refname format but rejected by `RefName::is_valid_branch_name`) to a valid new branch name,
/// reusing `refs_tx::PreparedTx` and `refs_packed`.
fn rename_misnamed_branch_cli(
    repo: &Repo,
    old_name: &str,
    new_name: &str,
    force: bool,
) -> Result<(), CliError> {
    use crate::cmd::refs_tx::{
        inspect_ref_no_deref, refname_is_safe, BatchOp, PreparedTx, RefInspection, ReflogCreateMode,
    };

    let old_short = old_name.strip_prefix("refs/heads/").unwrap_or(old_name);
    let old_full = format!("refs/heads/{}", old_short);
    if !refname_is_safe(&old_full)
        || !crate::cmd::refs::validate_ref_format_cli(&old_full, false, false)
    {
        return Err(CliError::fatal(format!(
            "'{}' is not a valid branch name",
            old_name
        )));
    }

    let new_short = new_name.strip_prefix("refs/heads/").unwrap_or(new_name);
    if !RefName::is_valid_branch_name(new_short) {
        return Err(CliError::fatal(format!(
            "'{}' is not a valid branch name",
            new_name
        )));
    }
    let new_full = format!("refs/heads/{}", new_short);

    let dest_exists = !matches!(
        inspect_ref_no_deref(repo, &new_full)?,
        RefInspection::Missing
    );
    if dest_exists {
        if !force {
            return Err(CliError::fatal(format!(
                "a branch named '{}' already exists",
                new_short
            )));
        }
        check_branch_not_checked_out(repo, new_short, &new_full, "force update")
            .map_err(CliError::fatal)?;
    }

    let old_oid = match inspect_ref_no_deref(repo, &old_full)? {
        RefInspection::Direct(oid) | RefInspection::Packed(oid) => Some(oid),
        RefInspection::Symbolic(_) => repo.refs().resolve(&old_full)?,
        RefInspection::Missing | RefInspection::Broken => None,
    };

    let local_cfg = repo.paths().common_dir().join("config");
    let Some(oid) = old_oid else {
        if matches!(
            repo.refs().read_head(),
            Ok(Head::Unborn { ref refname }) if refname == &old_full
        ) {
            if dest_exists {
                let del = BatchOp::Delete {
                    refname: new_full.clone(),
                    old_oid: None,
                    no_deref: true,
                };
                PreparedTx::prepare(repo, &[del])?.commit(ReflogCreateMode::NoCreate, None)?;
            }
            let head_ref = RefName::new("HEAD")?;
            repo.refs().set_symbolic(&head_ref, &new_full, None)?;
            if dest_exists {
                let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", new_short));
            }
            let _ = Config::rename_section_in_file(
                &local_cfg,
                &format!("branch.{}", old_short),
                &format!("branch.{}", new_short),
            );
            eprintln!("warning: Renamed a misnamed branch '{}' away", old_short);
            return Ok(());
        }
        return Err(CliError::fatal(format!("refname '{}' not found", old_full)));
    };

    let old_log_path = repo.paths().common_dir().join("logs").join(&old_full);
    let old_reflog_bytes = fs::read(&old_log_path).ok();

    if dest_exists {
        let _ = repo.refs().delete_reflog(&new_full);
    }

    let df_conflict = crate::cmd::refs_packed::refs_have_df_conflict(&old_full, &new_full);
    if df_conflict {
        if dest_exists {
            let del_dest = BatchOp::Delete {
                refname: new_full.clone(),
                old_oid: None,
                no_deref: true,
            };
            PreparedTx::prepare(repo, &[del_dest])?.commit(ReflogCreateMode::NoCreate, None)?;
        }
        let del_old = BatchOp::Delete {
            refname: old_full.clone(),
            old_oid: Some(oid),
            no_deref: true,
        };
        PreparedTx::prepare(repo, &[del_old])?.commit(ReflogCreateMode::NoCreate, None)?;
        let add_new = BatchOp::Update {
            refname: new_full.clone(),
            new_oid: oid,
            old_oid: Some(ObjectId::null()),
            no_deref: true,
        };
        PreparedTx::prepare(repo, &[add_new])?.commit(ReflogCreateMode::NoCreate, None)?;
    } else {
        let ops = vec![
            BatchOp::Update {
                refname: new_full.clone(),
                new_oid: oid,
                old_oid: if dest_exists {
                    None
                } else {
                    Some(ObjectId::null())
                },
                no_deref: true,
            },
            BatchOp::Delete {
                refname: old_full.clone(),
                old_oid: Some(oid),
                no_deref: true,
            },
        ];
        PreparedTx::prepare(repo, &ops)?.commit(ReflogCreateMode::NoCreate, None)?;
    }

    if let Some(bytes) = old_reflog_bytes {
        let new_log_path = repo.paths().common_dir().join("logs").join(&new_full);
        crate::cmd::setup::write_file_atomic_locked(&new_log_path, &bytes)?;
    }

    let rename_msg = format!("Branch: renamed {} to {}", old_full, new_full);
    if let Ok(who) = IdentResolver::new(repo.config()).resolve_committer(None) {
        let _ = repo
            .refs()
            .append_reflog(&new_full, &oid, &oid, &who, &rename_msg);

        // Update HEAD in current and linked worktrees if pointing at `old_full`.
        let mut head_dirs: Vec<PathBuf> = vec![repo.paths().git_dir().to_path_buf()];
        let worktrees_dir = repo.paths().common_dir().join("worktrees");
        if let Ok(rd) = fs::read_dir(&worktrees_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() && !head_dirs.contains(&p) {
                    head_dirs.push(p);
                }
            }
        }
        if repo.paths().common_dir() != repo.paths().git_dir() {
            head_dirs.push(repo.paths().common_dir().to_path_buf());
        }
        for gd in head_dirs {
            let head_path = gd.join("HEAD");
            if let Ok(text) = fs::read_to_string(&head_path) {
                let target = text.trim().strip_prefix("ref:").map(str::trim);
                if target == Some(old_full.as_str()) {
                    let _ = crate::cmd::setup::write_file_atomic_locked(
                        &head_path,
                        format!("ref: {}\n", new_full).as_bytes(),
                    );
                    let wt_paths = rgit_refs_config::RepoPaths::from_parts(
                        gd.clone(),
                        repo.paths().common_dir().to_path_buf(),
                        None,
                        false,
                    );
                    if let Ok(wt_refs) = rgit_refs_config::RefStore::open(&wt_paths) {
                        let _ = wt_refs.append_reflog("HEAD", &oid, &oid, &who, &rename_msg);
                    }
                }
            }
        }
    }

    if dest_exists {
        let _ = Config::remove_section_in_file(&local_cfg, &format!("branch.{}", new_short));
    }
    let _ = Config::rename_section_in_file(
        &local_cfg,
        &format!("branch.{}", old_short),
        &format!("branch.{}", new_short),
    );

    eprintln!("warning: Renamed a misnamed branch '{}' away", old_short);
    Ok(())
}

fn branch_upstream_tuple(
    config: &Config,
    branch_short: &str,
) -> Option<(String, String, String, String)> {
    let remote = config.get(&format!("branch.{}.remote", branch_short))?;
    let merge = config.get(&format!("branch.{}.merge", branch_short))?;
    let (full, short) =
        crate::cmd::checkout::resolve_branch_upstream_tracking_ref(config, branch_short)?;
    Some((full, short, remote, merge))
}

// ===========================================================================
// 7. `git tag`
// ===========================================================================

pub(crate) fn cmd_tag(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;

    let mut annotated = false;
    let mut force = false;
    let mut delete = false;
    let mut list_mode = false;
    let mut messages: Vec<String> = Vec::new();
    let mut num_lines: Option<usize> = None;
    let mut contains: Option<String> = None;
    let mut no_contains: Option<String> = None;
    let mut merged: Option<String> = None;
    let mut no_merged: Option<String> = None;
    let mut points_at: Option<String> = None;
    let mut sort_keys: Vec<String> = Vec::new();
    let mut format: Option<String> = None;
    let mut cleanup: Option<String> = None;
    let mut create_reflog = false;
    let mut ignore_case = false;
    let mut omit_empty = false;
    let mut edit = false;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        let arg = args[i].as_str();
        if after_dd {
            positional.push(arg.to_string());
            i += 1;
            continue;
        }
        match arg {
            "--" => after_dd = true,
            "-a" | "--annotate" => annotated = true,
            "-f" | "--force" => force = true,
            "-d" | "--delete" => delete = true,
            "-l" | "--list" => list_mode = true,
            "-s" | "--sign" | "-v" | "--verify" => {
                return Err(CliError::fatal(
                    "GPG tag signing and verification are not supported",
                ));
            }
            "-u" | "--local-user" => {
                return Err(CliError::fatal(
                    "GPG tag signing is not supported",
                ));
            }
            "-m" | "--message" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-m' requires a value"))?;
                messages.push(v.clone());
            }
            "-F" | "--file" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '-F' requires a value"))?;
                messages.push(read_file_or_stdin(v)?);
            }
            "-n" => {
                let next_num = args
                    .get(i + 1)
                    .and_then(|s| s.parse::<usize>().ok());
                if let Some(n) = next_num {
                    num_lines = Some(n);
                    i += 1;
                } else {
                    num_lines = Some(1);
                }
                list_mode = true;
            }
            "--contains" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    contains = Some(v.clone());
                    i += 1;
                } else {
                    contains = Some("HEAD".to_string());
                }
                list_mode = true;
            }
            "--no-contains" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    no_contains = Some(v.clone());
                    i += 1;
                } else {
                    no_contains = Some("HEAD".to_string());
                }
                list_mode = true;
            }
            "--merged" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    merged = Some(v.clone());
                    i += 1;
                } else {
                    merged = Some("HEAD".to_string());
                }
                list_mode = true;
            }
            "--no-merged" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    no_merged = Some(v.clone());
                    i += 1;
                } else {
                    no_merged = Some("HEAD".to_string());
                }
                list_mode = true;
            }
            "--points-at" => {
                let next = args.get(i + 1).filter(|s| !s.starts_with('-'));
                if let Some(v) = next {
                    points_at = Some(v.clone());
                    i += 1;
                } else {
                    points_at = Some("HEAD".to_string());
                }
                list_mode = true;
            }
            "--sort" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--sort' requires a value"))?;
                sort_keys.push(v.clone());
                list_mode = true;
            }
            "--format" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--format' requires a value"))?;
                format = Some(v.clone());
                list_mode = true;
            }
            "--cleanup" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| CliError::usage("option '--cleanup' requires a value"))?;
                cleanup = Some(v.clone());
            }
            "--create-reflog" => create_reflog = true,
            "-i" | "--ignore-case" => ignore_case = true,
            "--no-ignore-case" => ignore_case = false,
            "--omit-empty" => omit_empty = true,
            "--no-edit" => edit = false,
            "-e" | "--edit" => edit = true,
            "--color" | "--no-color" | "--column" | "--no-column" => {}
            s if s.starts_with("--local-user=") || s.starts_with("-u") => {
                return Err(CliError::fatal("GPG tag signing is not supported"));
            }
            s if s.starts_with("--message=") => messages.push(s["--message=".len()..].to_string()),
            s if s.starts_with("-m") && s.len() > 2 => messages.push(s[2..].to_string()),
            s if s.starts_with("--file=") => {
                messages.push(read_file_or_stdin(&s["--file=".len()..])?);
            }
            s if s.starts_with("-F") && s.len() > 2 => {
                messages.push(read_file_or_stdin(&s[2..])?);
            }
            s if s.starts_with("-n") && s.len() > 2 => {
                let n = s[2..]
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid -n value '{}'", s)))?;
                num_lines = Some(n);
                list_mode = true;
            }
            s if s.starts_with("--contains=") => {
                contains = Some(s["--contains=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--no-contains=") => {
                no_contains = Some(s["--no-contains=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--merged=") => {
                merged = Some(s["--merged=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--no-merged=") => {
                no_merged = Some(s["--no-merged=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--points-at=") => {
                points_at = Some(s["--points-at=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--sort=") => {
                sort_keys.push(s["--sort=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--format=") => {
                format = Some(s["--format=".len()..].to_string());
                list_mode = true;
            }
            s if s.starts_with("--cleanup=") => {
                cleanup = Some(s["--cleanup=".len()..].to_string());
            }
            s if s.starts_with("--color=") || s.starts_with("--column=") => {}
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(CliError::usage(format!("unknown option `{}`", s)));
            }
            _ => positional.push(arg.to_string()),
        }
        i += 1;
    }

    // 1. Delete (`-d`)
    if delete {
        if positional.is_empty() {
            return Err(CliError::fatal("tag name required"));
        }
        let mut had_err = false;
        for name in &positional {
            let full = format!("refs/tags/{}", name.strip_prefix("refs/tags/").unwrap_or(name));
            let old_oid = repo.refs().resolve(&full).ok().flatten();
            match delete_tag(repo.paths(), repo.refs(), name) {
                Ok(()) => {
                    let short = old_oid
                        .map(|id| abbrev_oid(repo.odb(), repo.config(), &id, None))
                        .unwrap_or_default();
                    println!("Deleted tag '{}' (was {})", name, short);
                }
                Err(e) => {
                    eprintln!("error: {}", e);
                    had_err = true;
                }
            }
        }
        return Ok(if had_err { 1 } else { 0 });
    }

    // 2. List (`-l` or no positional args)
    if list_mode || positional.is_empty() {
        let resolve_commit = |spec: Option<&str>| -> Result<Option<ObjectId>, CliError> {
            match spec {
                None => Ok(None),
                Some(s) => {
                    let oid = resolve_rev(&repo, s)?;
                    Ok(Some(peel_to_commit(repo.odb(), &oid)?))
                }
            }
        };
        let contains_oid = resolve_commit(contains.as_deref())?;
        let no_contains_oid = resolve_commit(no_contains.as_deref())?;
        let merged_oid = resolve_commit(merged.as_deref())?;
        let no_merged_oid = resolve_commit(no_merged.as_deref())?;
        let points_at_oid = match points_at.as_deref() {
            None => None,
            Some(s) => Some(resolve_rev(&repo, s)?),
        };

        let tags: Vec<TagInfo> = list_tags_with_odb(repo.refs(), repo.odb(), None)?;
        let mut items: Vec<FormattedRefItem> = Vec::new();

        for tag in tags {
            if !positional.is_empty()
                && !positional
                    .iter()
                    .any(|pat| glob_match_pattern(pat, &tag.name, ignore_case))
            {
                continue;
            }
            let target_oid = tag.peeled.unwrap_or(tag.id);
            if let Some(ref pa) = points_at_oid {
                let matches = &tag.id == pa || &target_oid == pa;
                if !matches {
                    continue;
                }
            }
            let commit_target = peel(repo.odb(), &target_oid, ObjectKind::Commit)?;
            if let Some(ref c) = contains_oid {
                if !commit_target.is_some_and(|ct| is_ancestor(repo.odb(), c, &ct).unwrap_or(false)) {
                    continue;
                }
            }
            if let Some(ref nc) = no_contains_oid {
                if commit_target.is_some_and(|ct| is_ancestor(repo.odb(), nc, &ct).unwrap_or(false)) {
                    continue;
                }
            }
            if let Some(ref m) = merged_oid {
                if !commit_target.is_some_and(|ct| is_ancestor(repo.odb(), &ct, m).unwrap_or(false)) {
                    continue;
                }
            }
            if let Some(ref nm) = no_merged_oid {
                if commit_target.is_some_and(|ct| is_ancestor(repo.odb(), &ct, nm).unwrap_or(false)) {
                    continue;
                }
            }

            let item = populate_ref_item(
                &repo,
                tag.refname,
                tag.name.clone(),
                tag.name,
                tag.id,
                false,
                false,
                None,
                None,
                None,
            )?;
            items.push(item);
        }

        if sort_keys.is_empty() {
            if let Some(cfg_sort) = repo.config().get("tag.sort") {
                if !cfg_sort.trim().is_empty() {
                    sort_keys.push(cfg_sort);
                }
            }
        }
        sort_ref_items(&mut items, &sort_keys);

        for item in &items {
            if let Some(ref fmt) = format {
                let line = format_ref_with_template(&repo, item, fmt, None);
                if omit_empty && line.is_empty() {
                    continue;
                }
                println!("{}", line);
            } else if let Some(n) = num_lines {
                if n == 0 {
                    println!("{}", item.short_name);
                } else {
                    let msg_lines: Vec<&str> = item.contents.lines().take(n).collect();
                    let first = msg_lines.first().copied().unwrap_or("");
                    if item.short_name.len() < 15 {
                        println!("{:<15} {}", item.short_name, first);
                    } else {
                        println!("{} {}", item.short_name, first);
                    }
                    for extra in msg_lines.iter().skip(1) {
                        println!("    {}", extra);
                    }
                }
            } else {
                println!("{}", item.short_name);
            }
        }
        return Ok(0);
    }

    // 3. Create tag (`git tag [-a | -f] [-m <msg> | -F <file>] <tagname> [<object>]`)
    if positional.len() > 2 {
        return Err(CliError::usage(
            "usage: git tag [-a | -f] [-m <msg> | -F <file>] <tagname> [<object>]",
        ));
    }
    let tag_name = &positional[0];
    let target_oid = match positional.get(1) {
        Some(spec) => Some(resolve_rev(&repo, spec)?),
        None => None,
    };

    let full_ref = format!("refs/tags/{}", tag_name.strip_prefix("refs/tags/").unwrap_or(tag_name));
    let prev_oid = repo.refs().resolve(&full_ref)?;

    let is_annotated = annotated || !messages.is_empty();
    let mut final_msg = if is_annotated {
        let raw = messages.join("\n\n");
        let mode = merge_cleanup_mode(repo.config(), cleanup.as_deref())?;
        Some(cleanup_message(&raw, mode, comment_char_from_config(repo.config())))
    } else {
        None
    };

    // Annotated tags accept `-e`/`--edit` (and, matching Git, an annotated tag with no
    // `-m`/`-F` always opens the editor). Lightweight `tag -e` never edits a message.
    if is_annotated && (edit || messages.is_empty()) {
        let editor = crate::cmd::exec::resolve_editor(repo.config())?;
        let comment_char = comment_char_from_config(repo.config());
        let prefill = if messages.is_empty() {
            let mut buf = String::from("\n");
            buf.push_str(&format!(
                "{} Write a message for tag:\n{}   {}\n{} Lines starting with '{}' will be ignored.\n",
                comment_char, comment_char, tag_name, comment_char, comment_char
            ));
            buf
        } else {
            final_msg.clone().unwrap_or_default()
        };
        let edit_path = repo.paths().git_dir().join("TAG_EDITMSG");
        let edited = crate::cmd::exec::edit_content_file(
            &editor,
            &edit_path,
            prefill.as_bytes(),
            Some(&repo),
            None,
        )?;
        let edited = String::from_utf8_lossy(&edited);
        let mode = merge_cleanup_mode(repo.config(), cleanup.as_deref())?;
        let cleaned = cleanup_message(&edited, mode, comment_char);
        if messages.is_empty() && cleaned.trim().is_empty() {
            return Err(CliError::fatal("no tag message?"));
        }
        final_msg = Some(cleaned);
    }

    let tagger = if is_annotated {
        Some(IdentResolver::new(repo.config()).resolve_tagger(None)?)
    } else {
        None
    };

    let new_oid = create_tag(
        repo.paths(),
        repo.odb(),
        repo.refs(),
        tag_name,
        target_oid,
        &TagOptions {
            annotated: is_annotated,
            force,
            message: final_msg,
            tagger,
            sign: false,
        },
    )?;

    if create_reflog {
        let who = IdentResolver::new(repo.config()).resolve_committer(None)?;
        let old = prev_oid.unwrap_or_else(ObjectId::null);
        let _ = repo.refs().append_reflog(&full_ref, &old, &new_oid, &who, &format!("tag: tagging {}", tag_name));
    }

    if let Some(old) = prev_oid {
        if force {
            let short = abbrev_oid(repo.odb(), repo.config(), &old, None);
            println!("Updated tag '{}' (was {})", tag_name, short);
        }
    }

    Ok(0)
}

