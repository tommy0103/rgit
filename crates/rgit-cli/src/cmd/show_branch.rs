//! `show-branch` subcommand: branch commit-matrix display, `--color`, `--list`, `--remotes`,
//! `--all`, `showbranch.default`, `--merge-base`, `--independent`, and `--reflog`.

use std::collections::{HashMap, HashSet};
use std::io::{self, BufWriter, IsTerminal, Write};
use std::time::{SystemTime, UNIX_EPOCH};

use rgit_object::{Commit, ObjectId};
use rgit_refs_config::Head;
use rgit_revwalk_diff::{
    format_relative_date, independent, merge_base_all, merge_base_octopus, Order, RevWalk,
};

use crate::cli_util::{abbrev_oid, peel_to_commit, CliError};
use crate::cmd::rev_list::{glob_match, resolve_ref_entry};
use crate::cmd::rev_parse::{resolve_full_refname, resolve_rev_extended};
use crate::cmd::worktree::commit_subject;
use crate::global::GlobalOpts;
use crate::repo::Repo;

/// 12-color column cycle matching upstream Git `builtin/show-branch.c:column_colors_ansi`.
const COLUMN_COLORS: [&str; 12] = [
    "\x1b[31m",   // RED
    "\x1b[32m",   // GREEN
    "\x1b[33m",   // YELLOW
    "\x1b[34m",   // BLUE
    "\x1b[35m",   // MAGENTA
    "\x1b[36m",   // CYAN
    "\x1b[1;31m", // BOLD;RED
    "\x1b[1;32m", // BOLD;GREEN
    "\x1b[1;33m", // BOLD;YELLOW
    "\x1b[1;34m", // BOLD;BLUE
    "\x1b[1;35m", // BOLD;MAGENTA
    "\x1b[1;36m", // BOLD;CYAN
];

const COLOR_RESET: &str = "\x1b[m";

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColorChoice {
    Auto,
    Always,
    Never,
}

struct BranchTip {
    name: String,
    oid: ObjectId,
    header_msg: String,
    is_current: bool,
}

fn current_head_refname(repo: &Repo) -> Option<String> {
    match repo.refs().read_head().ok()? {
        Head::Attached { refname, .. } | Head::Unborn { refname } => Some(refname),
        Head::Detached { .. } => None,
    }
}

fn current_unix_seconds() -> i64 {
    if let Ok(val) = std::env::var("GIT_TEST_DATE_NOW") {
        if let Ok(ts) = val.trim().parse::<i64>() {
            return ts;
        }
    }
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn parse_reflog_spec(val: &str) -> Result<(usize, usize), CliError> {
    if val.is_empty() {
        return Ok((4, 0));
    }
    let (cnt_str, base_str) = match val.split_once(',') {
        Some((c, b)) => (c, Some(b)),
        None => (val, None),
    };
    let count = if cnt_str.is_empty() {
        4
    } else {
        cnt_str
            .parse::<usize>()
            .map_err(|_| CliError::usage(format!("invalid --reflog value '{}'", val)))?
    };
    let base = match base_str {
        Some(b) if !b.is_empty() => b.parse::<usize>().unwrap_or(0),
        _ => 0,
    };
    Ok((count, base))
}

fn resolve_use_color(choice: ColorChoice, repo: &Repo) -> bool {
    match choice {
        ColorChoice::Always => true,
        ColorChoice::Never => false,
        ColorChoice::Auto => {
            let cfg_val = repo
                .config()
                .get("color.showbranch")
                .or_else(|| repo.config().get("color.ui"));
            match cfg_val.as_deref() {
                Some("always") => true,
                Some("never") | Some("false") => false,
                _ => io::stdout().is_terminal(),
            }
        }
    }
}

fn write_colored_glyph<W: Write>(
    out: &mut W,
    ch: char,
    col: usize,
    use_color: bool,
) -> io::Result<()> {
    if use_color {
        write!(
            out,
            "{}{}{}",
            COLUMN_COLORS[col % COLUMN_COLORS.len()],
            ch,
            COLOR_RESET
        )
    } else {
        write!(out, "{}", ch)
    }
}

fn format_rel_name(base: &str, gen: usize) -> String {
    match gen {
        0 => base.to_string(),
        1 => format!("{}^", base),
        g => format!("{}~{}", base, g),
    }
}

pub(crate) fn cmd_show_branch(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let stderr = io::stderr();
    let mut err_out = BufWriter::new(stderr.lock());
    let code = run_show_branch_to(opts, args, &mut out, &mut err_out, None)?;
    out.flush()?;
    err_out.flush()?;
    Ok(code)
}

fn run_show_branch_to<W: Write, E: Write>(
    opts: &GlobalOpts,
    args: &[String],
    out: &mut W,
    err_out: &mut E,
    now_override: Option<i64>,
) -> Result<i32, CliError> {
    let repo = Repo::open(opts)?;
    let odb = repo.odb();
    let refs = repo.refs();

    let mut show_all = false;
    let mut show_remotes = false;
    let mut include_current = false;
    let mut topo_order = false;
    let mut more: isize = 0;
    let mut list_only = false;
    let mut do_merge_base = false;
    let mut do_independent = false;
    let mut no_name = false;
    let mut sha1_name = false;
    let mut topics = false;
    let mut sparse = false;
    let mut reflog_opt: Option<(usize, usize)> = None;
    let mut color_choice = ColorChoice::Auto;
    let mut rev_args: Vec<String> = Vec::new();

    let mut i = 0;
    let mut end_opts = false;
    while i < args.len() {
        let a = &args[i];
        if !end_opts && a == "--" {
            end_opts = true;
            i += 1;
            continue;
        }
        if !end_opts && a.starts_with('-') && a.len() > 1 {
            match a.as_str() {
                "-a" | "--all" => show_all = true,
                "-r" | "--remotes" => show_remotes = true,
                "--current" => include_current = true,
                "--topo-order" => topo_order = true,
                "--date-order" => topo_order = false,
                "--list" => {
                    list_only = true;
                    more = -1;
                }
                "--more" => more = 1,
                "--merge-base" => do_merge_base = true,
                "--independent" => do_independent = true,
                "--no-name" => no_name = true,
                "--sha1-name" => sha1_name = true,
                "--topics" => topics = true,
                "--sparse" => sparse = true,
                "--no-color" | "--color=never" => color_choice = ColorChoice::Never,
                "--color" | "--color=always" => color_choice = ColorChoice::Always,
                "--color=auto" => color_choice = ColorChoice::Auto,
                "-g" | "--reflog" => reflog_opt = Some((4, 0)),
                s if s.starts_with("--color=") => {
                    let v = &s["--color=".len()..];
                    color_choice = match v {
                        "always" | "true" => ColorChoice::Always,
                        "never" | "false" => ColorChoice::Never,
                        "auto" => ColorChoice::Auto,
                        _ => {
                            return Err(CliError::usage(format!(
                                "invalid --color value '{}'",
                                v
                            )));
                        }
                    };
                }
                s if s.starts_with("--reflog=") => {
                    reflog_opt = Some(parse_reflog_spec(&s["--reflog=".len()..])?);
                }
                s if s.starts_with("-g=") => {
                    reflog_opt = Some(parse_reflog_spec(&s["-g=".len()..])?);
                }
                s if s.starts_with("-g") && s.len() > 2 => {
                    reflog_opt = Some(parse_reflog_spec(&s[2..])?);
                }
                s if s.starts_with("--more=") => {
                    let v = &s["--more=".len()..];
                    more = v
                        .parse::<isize>()
                        .map_err(|_| CliError::usage(format!("invalid --more '{}'", v)))?;
                    if more < 0 {
                        list_only = true;
                    }
                }
                other => {
                    return Err(CliError::usage(format!(
                        "error: unknown option `{}`",
                        other
                    )));
                }
            }
            i += 1;
            continue;
        }
        rev_args.push(a.clone());
        i += 1;
    }

    // Validate mutually exclusive flag combinations (`t3202.15`–`t3202.18`).
    if reflog_opt.is_some() {
        if show_all {
            return Err(CliError::usage(
                "options '--reflog' and '--all' cannot be used together",
            ));
        }
        if show_remotes {
            return Err(CliError::usage(
                "options '--reflog' and '--remotes' cannot be used together",
            ));
        }
        if do_merge_base {
            return Err(CliError::usage(
                "options '--reflog' and '--merge-base' cannot be used together",
            ));
        }
        if do_independent {
            return Err(CliError::usage(
                "options '--reflog' and '--independent' cannot be used together",
            ));
        }
        if include_current {
            return Err(CliError::usage(
                "options '--reflog' and '--current' cannot be used together",
            ));
        }
    }
    if list_only && do_merge_base {
        return Err(CliError::usage(
            "options '--list' and '--merge-base' cannot be used together",
        ));
    }
    if list_only && do_independent {
        return Err(CliError::usage(
            "options '--list' and '--independent' cannot be used together",
        ));
    }
    if do_merge_base && do_independent {
        return Err(CliError::usage(
            "options '--merge-base' and '--independent' cannot be used together",
        ));
    }

    let head_full_ref = current_head_refname(&repo);
    let head_branch = head_full_ref
        .as_deref()
        .and_then(|r| r.strip_prefix("refs/heads/"))
        .map(str::to_string);
    let head_oid = resolve_rev_extended(&repo, None, "HEAD")
        .ok()
        .and_then(|o| peel_to_commit(odb, &o).ok());

    let mut tips: Vec<BranchTip> = Vec::new();

    if let Some((count, base)) = reflog_opt {
        if rev_args.len() > 1 {
            return Err(CliError::fatal(format!(
                "only one reference expected, {} given.",
                rev_args.len()
            )));
        }
        let full_ref = if let Some(arg) = rev_args.first() {
            resolve_full_refname(&repo, arg)?.unwrap_or_else(|| arg.clone())
        } else {
            head_full_ref
                .clone()
                .unwrap_or_else(|| "HEAD".to_string())
        };
        let entries = refs.reflog(&full_ref)?;
        let now = now_override.unwrap_or_else(current_unix_seconds);
        let len = entries.len();
        for k in base..(base + count) {
            let (raw_oid, ts, msg) = if k == 0 {
                if len == 0 {
                    break;
                }
                let e = &entries[len - 1];
                (*e.new_id(), e.who().when().seconds(), e.message())
            } else {
                if k > len {
                    break;
                }
                let e = &entries[len - k];
                if e.old().is_null() {
                    break;
                }
                (*e.old(), e.who().when().seconds(), e.message())
            };
            let Ok(cid) = peel_to_commit(odb, &raw_oid) else {
                continue;
            };
            let label = format!("{}@{{{}}}", full_ref, k);
            let rel_time = format_relative_date(ts, now);
            let header_msg = format!("({}) {}", rel_time, msg);
            tips.push(BranchTip {
                name: label,
                oid: cid,
                header_msg,
                is_current: false,
            });
        }
    } else {
        // Apply multi-valued `showbranch.default` when no explicit revs and not `-a`/`-r`.
        if rev_args.is_empty() && !show_all && !show_remotes {
            let defaults = repo.config().get_all("showbranch.default");
            if !defaults.is_empty() {
                rev_args = defaults;
            }
        }

        let mut raw_branches: Vec<(String, ObjectId)> = Vec::new();
        if rev_args.is_empty() {
            if show_all || !show_remotes {
                for entry in refs.list("refs/heads/")? {
                    if let Some(oid) = resolve_ref_entry(refs, &entry)? {
                        if let Ok(cid) = peel_to_commit(odb, &oid) {
                            let short = entry
                                .name()
                                .as_str()
                                .strip_prefix("refs/heads/")
                                .unwrap_or(entry.name().as_str())
                                .to_string();
                            raw_branches.push((short, cid));
                        }
                    }
                }
            }
            if show_all || show_remotes {
                for entry in refs.list("refs/remotes/")? {
                    if let Some(oid) = resolve_ref_entry(refs, &entry)? {
                        if let Ok(cid) = peel_to_commit(odb, &oid) {
                            let short = entry
                                .name()
                                .as_str()
                                .strip_prefix("refs/remotes/")
                                .unwrap_or(entry.name().as_str())
                                .to_string();
                            raw_branches.push((short, cid));
                        }
                    }
                }
            }
        } else {
            for r in &rev_args {
                if r.contains('*') || r.contains('?') || r.contains('[') {
                    let mut matched = false;
                    for entry in refs.list("refs/")? {
                        let full = entry.name().as_str();
                        let short = full
                            .strip_prefix("refs/heads/")
                            .or_else(|| full.strip_prefix("refs/remotes/"))
                            .or_else(|| full.strip_prefix("refs/tags/"))
                            .unwrap_or(full);
                        if glob_match(r, short, false) || glob_match(r, full, false) {
                            if let Some(oid) = resolve_ref_entry(refs, &entry)? {
                                if let Ok(cid) = peel_to_commit(odb, &oid) {
                                    raw_branches.push((short.to_string(), cid));
                                    matched = true;
                                }
                            }
                        }
                    }
                    if !matched {
                        return Err(CliError::fatal(format!("bad sha1 reference {}", r)));
                    }
                } else {
                    let oid = resolve_rev_extended(&repo, None, r)?;
                    let cid = peel_to_commit(odb, &oid)?;
                    raw_branches.push((r.clone(), cid));
                }
            }
        }

        if include_current {
            if let Some(ref hb) = head_branch {
                if !raw_branches.iter().any(|(n, _)| n == hb) {
                    if let Some(cid) = head_oid {
                        raw_branches.push((hb.clone(), cid));
                    }
                }
            }
        }

        for (name, oid) in raw_branches {
            let is_cur = head_branch.as_deref() == Some(name.as_str())
                || (head_branch.is_none() && head_oid == Some(oid));
            let header_msg = commit_subject(odb, &oid);
            tips.push(BranchTip {
                name,
                oid,
                header_msg,
                is_current: is_cur,
            });
        }
    }

    if tips.is_empty() {
        writeln!(err_out, "No revs to be shown.")?;
        return Ok(0);
    }

    if do_independent {
        let oids: Vec<ObjectId> = tips.iter().map(|t| t.oid).collect();
        for id in independent(odb, &oids)? {
            writeln!(out, "{}", id)?;
        }
        return Ok(0);
    }

    if do_merge_base {
        let oids: Vec<ObjectId> = tips.iter().map(|t| t.oid).collect();
        let bases = if oids.len() == 1 {
            vec![oids[0]]
        } else if oids.len() == 2 {
            merge_base_all(odb, &oids[0], &oids[1])?
        } else {
            merge_base_octopus(odb, &oids)?.into_iter().collect()
        };
        for b in &bases {
            writeln!(out, "{}", b)?;
        }
        return Ok(if bases.is_empty() { 1 } else { 0 });
    }

    let n = tips.len();
    let use_color = !list_only && resolve_use_color(color_choice, &repo);

    // `--list` prints flat `  [name] subject` / `* [name] subject` without color or matrix.
    if list_only {
        for tip in &tips {
            let mark = if tip.is_current { '*' } else { ' ' };
            writeln!(out, "{} [{}] {}", mark, tip.name, tip.header_msg)?;
        }
        return Ok(0);
    }

    let mut head_col: Option<usize> = None;
    for (idx, tip) in tips.iter().enumerate() {
        if tip.is_current && head_col.is_none() {
            head_col = Some(idx);
        }
        if n > 1 {
            for _ in 0..idx {
                write!(out, " ")?;
            }
            let mark = if tip.is_current { '*' } else { '!' };
            write_colored_glyph(out, mark, idx, use_color)?;
            write!(out, " ")?;
        }
        writeln!(out, "[{}] {}", tip.name, tip.header_msg)?;
    }

    if n > 1 {
        for _ in 0..n {
            write!(out, "-")?;
        }
        writeln!(out)?;
    }

    // Walk commits from all tips and compute per-tip reachability.
    let mut walk = RevWalk::new(odb);
    for tip in &tips {
        walk.push(tip.oid);
    }
    walk.set_order(if topo_order {
        Order::Topo
    } else {
        Order::CommitDate
    });
    let commits = walk.collect_all()?;

    let mut reach: Vec<HashSet<ObjectId>> = Vec::with_capacity(n);
    for tip in &tips {
        let mut seen = HashSet::new();
        let mut stack = vec![tip.oid];
        seen.insert(tip.oid);
        while let Some(cur) = stack.pop() {
            if let Some(obj) = odb.read(&cur)? {
                if let Ok(c) = Commit::parse(obj.data()) {
                    for &p in c.parents() {
                        if seen.insert(p) {
                            stack.push(p);
                        }
                    }
                }
            }
        }
        reach.push(seen);
    }

    // Build relative commit names: pre-seed all tips, then propagate in commit-walk order
    // (newest commit first, matching Git `show-branch` so `[branch10^]` names `initial`).
    let mut rel_meta: HashMap<ObjectId, (String, usize)> = HashMap::new();
    for tip in &tips {
        rel_meta.entry(tip.oid).or_insert_with(|| (tip.name.clone(), 0));
    }
    for &cid in &commits {
        let Some((base, gen)) = rel_meta.get(&cid).cloned() else {
            continue;
        };
        if let Some(obj) = odb.read(&cid)? {
            if let Ok(c) = Commit::parse(obj.data()) {
                for (pidx, &p) in c.parents().iter().enumerate() {
                    if !rel_meta.contains_key(&p) {
                        if pidx == 0 {
                            rel_meta.insert(p, (base.clone(), gen + 1));
                        } else {
                            let new_base =
                                format!("{}^{}", format_rel_name(&base, gen), pidx + 1);
                            rel_meta.insert(p, (new_base, 0));
                        }
                    }
                }
            }
        }
    }

    let mut remaining_after_common: isize = more + 1;
    let mut hit_common = false;

    for cid in &commits {
        let mut is_common = true;
        for rset in &reach {
            if !rset.contains(cid) {
                is_common = false;
                break;
            }
        }
        if topics && n > 1 && reach[0].contains(cid) && !is_common {
            continue;
        }
        let is_merge = odb
            .read(cid)?
            .and_then(|o| Commit::parse(o.data()).ok())
            .map(|c| c.parents().len() > 1)
            .unwrap_or(false);

        if is_common && !hit_common {
            hit_common = true;
        }

        if hit_common {
            if remaining_after_common <= 0 {
                break;
            }
            if is_common && (!is_merge || sparse) {
                remaining_after_common -= 1;
            }
        }

        if n > 1 {
            for (col, rset) in reach.iter().enumerate() {
                if rset.contains(cid) {
                    let ch = if is_merge {
                        '-'
                    } else if head_col == Some(col) {
                        '*'
                    } else {
                        '+'
                    };
                    write_colored_glyph(out, ch, col, use_color)?;
                } else {
                    write!(out, " ")?;
                }
            }
            write!(out, " ")?;
        }

        if !no_name {
            let label = if sha1_name {
                abbrev_oid(odb, repo.config(), cid, None)
            } else {
                rel_meta
                    .get(cid)
                    .map(|(b, g)| format_rel_name(b, *g))
                    .unwrap_or_else(|| abbrev_oid(odb, repo.config(), cid, None))
            };
            write!(out, "[{}] ", label)?;
        }
        writeln!(out, "{}", commit_subject(odb, cid))?;

        if hit_common && remaining_after_common <= 0 {
            break;
        }
    }

    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{hash_object, ObjectKind, Signature, Timestamp, Tree};
    use rgit_refs_config::{Config, RefName};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn make_temp_dir(label: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit-show-branch-{}-{}-{}",
            label,
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn write_commit(
        repo: &Repo,
        parents: &[ObjectId],
        msg: &str,
        ts_secs: i64,
    ) -> ObjectId {
        let empty_tree = Tree::new().serialize();
        let tree_oid = repo.odb().write(ObjectKind::Tree, &empty_tree).unwrap();
        let sig = Signature::new("Test", "test@example.com", Timestamp::new(ts_secs, 0));
        let c = Commit::new(
            tree_oid,
            parents.to_vec(),
            sig.clone(),
            sig,
            Vec::new(),
            format!("{}\n", msg),
        );
        let raw = c.serialize();
        let oid = hash_object(ObjectKind::Commit, &raw);
        let written = repo.odb().write(ObjectKind::Commit, &raw).unwrap();
        assert_eq!(oid, written);
        oid
    }

    /// Builds a repo with an `initial` commit and `count` branches `branch1`..`branch{count}`,
    /// checking out `branch{count}` with reflog entries mirroring `t3202`.
    fn setup_multi_branch_repo(label: &str, count: usize) -> (PathBuf, GlobalOpts, ObjectId, Vec<ObjectId>) {
        let root = make_temp_dir(label);
        let gd = root.join(".git");
        fs::create_dir_all(gd.join("objects/pack")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::create_dir_all(gd.join("refs/tags")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n",
        )
        .unwrap();
        let mut opts = GlobalOpts::default();
        opts.git_dir = Some(gd);
        opts.work_tree = Some(root.clone());

        let repo = Repo::open(&opts).unwrap();
        let base_ts: i64 = 1_112_911_993;
        let initial = write_commit(&repo, &[], "initial", base_ts);
        let sig = Signature::new("Test", "test@example.com", Timestamp::new(base_ts, 0));
        let main_ref = RefName::new("refs/heads/main").unwrap();
        repo.refs()
            .update(&main_ref, &initial, None, None)
            .unwrap();

        let mut tip_oids = Vec::new();
        for idx in 1..=count {
            let ts = base_ts + (idx as i64) * 60;
            let cid = write_commit(&repo, &[initial], &format!("branch{}", idx), ts);
            let bname = format!("refs/heads/branch{}", idx);
            let rname = RefName::new(&bname).unwrap();
            let bsig = Signature::new("Test", "test@example.com", Timestamp::new(ts, 0));
            repo.refs().update(&rname, &cid, None, None).unwrap();
            repo.refs()
                .append_reflog(
                    &bname,
                    &ObjectId::null(),
                    &initial,
                    &sig,
                    "branch: Created from initial",
                )
                .unwrap();
            repo.refs()
                .append_reflog(
                    &bname,
                    &initial,
                    &cid,
                    &bsig,
                    &format!("commit: branch{}", idx),
                )
                .unwrap();
            tip_oids.push(cid);
        }

        let head_ref = RefName::new("HEAD").unwrap();
        repo.refs()
            .set_symbolic(&head_ref, &format!("refs/heads/branch{}", count), None)
            .unwrap();

        (root, opts, initial, tip_oids)
    }

    fn capture_show_branch(
        opts: &GlobalOpts,
        args: &[&str],
        now_override: Option<i64>,
    ) -> Result<(i32, String, String), CliError> {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_show_branch_to(opts, &v(args), &mut out, &mut err, now_override)?;
        Ok((
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        ))
    }

    #[test]
    fn show_branch_more_than_eight_branches_and_default_config() {
        let (root, opts, _initial, _tips) = setup_multi_branch_repo("ten", 10);
        let branch_args: Vec<String> = (1..=10).map(|i| format!("branch{}", i)).collect();
        let branch_refs: Vec<&str> = branch_args.iter().map(String::as_str).collect();

        let (code, stdout, stderr) = capture_show_branch(&opts, &branch_refs, None).unwrap();
        assert_eq!(code, 0);
        assert!(stderr.is_empty());

        let expected = "\
! [branch1] branch1
 ! [branch2] branch2
  ! [branch3] branch3
   ! [branch4] branch4
    ! [branch5] branch5
     ! [branch6] branch6
      ! [branch7] branch7
       ! [branch8] branch8
        ! [branch9] branch9
         * [branch10] branch10
----------
         * [branch10] branch10
        +  [branch9] branch9
       +   [branch8] branch8
      +    [branch7] branch7
     +     [branch6] branch6
    +      [branch5] branch5
   +       [branch4] branch4
  +        [branch3] branch3
 +         [branch2] branch2
+          [branch1] branch1
+++++++++* [branch10^] initial
";
        assert_eq!(stdout, expected);

        // Configure multi-valued `showbranch.default` and verify identical output with no args.
        let cfg_path = root.join(".git/config");
        for b in &branch_args {
            Config::add_in_file(&cfg_path, "showbranch.default", b).unwrap();
        }
        let (code_def, stdout_def, stderr_def) = capture_show_branch(&opts, &[], None).unwrap();
        assert_eq!(code_def, 0);
        assert!(stderr_def.is_empty());
        assert_eq!(stdout_def, expected);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn show_branch_color_list_remotes_and_merge_base() {
        let (root, opts, initial, tips) = setup_multi_branch_repo("color-list", 10);
        let branch_args: Vec<String> = (1..=10).map(|i| format!("branch{}", i)).collect();

        // `--color=always` wraps each column glyph with the 12-color ANSI palette and `\x1b[m`.
        let mut color_args = vec!["--color=always"];
        color_args.extend(branch_args.iter().map(String::as_str));
        let (code, colored, _) = capture_show_branch(&opts, &color_args, None).unwrap();
        assert_eq!(code, 0);
        assert!(colored.starts_with("\x1b[31m!\x1b[m [branch1] branch1\n"));
        assert!(colored.contains("         \x1b[1;34m*\x1b[m [branch10] branch10\n"));
        assert!(colored.contains("\x1b[31m+\x1b[m\x1b[32m+\x1b[m\x1b[33m+\x1b[m\x1b[34m+\x1b[m\x1b[35m+\x1b[m\x1b[36m+\x1b[m\x1b[1;31m+\x1b[m\x1b[1;32m+\x1b[m\x1b[1;33m+\x1b[m\x1b[1;34m*\x1b[m [branch10^] initial\n"));

        // `--list` and `--color=always --list` produce identical flat, colorless output.
        let mut list_args = vec!["--list"];
        list_args.extend(branch_args.iter().map(String::as_str));
        let (code_l, list_out, _) = capture_show_branch(&opts, &list_args, None).unwrap();
        assert_eq!(code_l, 0);
        assert!(list_out.starts_with("  [branch1] branch1\n"));
        assert!(list_out.ends_with("* [branch10] branch10\n"));
        assert!(!list_out.contains("\x1b["));

        let mut color_list_args = vec!["--color=always", "--list"];
        color_list_args.extend(branch_args.iter().map(String::as_str));
        let (code_cl, color_list_out, _) =
            capture_show_branch(&opts, &color_list_args, None).unwrap();
        assert_eq!(code_cl, 0);
        assert_eq!(color_list_out, list_out);

        // `-r` with no remotes prints `No revs to be shown.` to stderr and empty stdout.
        let (code_r, out_r, err_r) = capture_show_branch(&opts, &["-r"], None).unwrap();
        assert_eq!(code_r, 0);
        assert!(out_r.is_empty());
        assert_eq!(err_r, "No revs to be shown.\n");

        // `--merge-base` with 1, 2, and N arguments.
        let (c1, out1, _) =
            capture_show_branch(&opts, &["--merge-base", "branch1"], None).unwrap();
        assert_eq!(c1, 0);
        assert_eq!(out1.trim(), tips[0].to_hex());

        let (c2, out2, _) =
            capture_show_branch(&opts, &["--merge-base", "branch1", "branch2"], None).unwrap();
        assert_eq!(c2, 0);
        assert_eq!(out2.trim(), initial.to_hex());

        let mut mb_all = vec!["--merge-base"];
        mb_all.extend(branch_args.iter().map(String::as_str));
        let (cn, outn, _) = capture_show_branch(&opts, &mb_all, None).unwrap();
        assert_eq!(cn, 0);
        assert_eq!(outn.trim(), initial.to_hex());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn show_branch_reflog_and_mutually_exclusive_flags() {
        let (root, opts, _initial, _tips) = setup_multi_branch_repo("reflog-excl", 10);

        // Deterministic reference timestamp matching `t3202`'s `GIT_TEST_DATE_NOW=1251660000`.
        let (code, stdout, stderr) =
            capture_show_branch(&opts, &["--reflog=2"], Some(1_251_660_000)).unwrap();
        assert_eq!(code, 0);
        assert!(stderr.is_empty());
        let expected_reflog = "\
! [refs/heads/branch10@{0}] (4 years, 5 months ago) commit: branch10
 ! [refs/heads/branch10@{1}] (4 years, 5 months ago) commit: branch10
--
+  [refs/heads/branch10@{0}] branch10
++ [refs/heads/branch10@{1}] initial
";
        assert_eq!(stdout, expected_reflog);

        // Mutually exclusive option combinations must fail with exit code 129.
        for combo in [
            &["--all", "--reflog"][..],
            &["--merge-base", "--reflog"][..],
            &["--list", "--merge-base"][..],
            &["--reflog", "--current"][..],
            &["--remotes", "--reflog"][..],
            &["--list", "--independent"][..],
            &["--merge-base", "--independent"][..],
        ] {
            let err = capture_show_branch(&opts, combo, None).unwrap_err();
            assert_eq!(err.code, 129, "combo {:?} should fail with 129", combo);
            assert!(
                err.message.contains("cannot be used together"),
                "combo {:?} unexpected message: {}",
                combo,
                err.message
            );
        }

        let _ = fs::remove_dir_all(&root);
    }
}
