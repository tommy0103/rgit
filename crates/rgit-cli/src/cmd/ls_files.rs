//! `git ls-files` subcommand implementation (extracted from `cmd/index.rs`).

use crate::cli_util::{
    abbrev_oid, is_foreign_nested_git_repo, load_repo_ignore_defaults, peel_to_tree,
    resolve_rev_with_index, CliError,
};
use crate::cmd::index::{
    check_worktree_entry, core_filemode, core_symlinks, core_trustctime, flatten_tree,
    format_output_path, is_missing_err, join_wt, load_index_at, os_bytes,
    parse_reuc_extension, WorktreeCheck,
};
use crate::cmd::pathspec::{
    load_repo_attributes_for_pathspec, CliPathspec, CliPathspecFlags,
};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{EntryFlags, Index, IndexEntry, StatData};
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, AttributeValue, IgnoreStack, MatchResult, Pathspec};
use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

const LS_FILES_USAGE: &str = "usage: git ls-files [<options>] [<file>...]";

#[derive(Clone, Debug, Default)]
struct LsFilesOpts {
    show_cached: bool,
    show_deleted: bool,
    show_modified: bool,
    show_others: bool,
    show_ignored: bool,
    show_stage: bool,
    show_unmerged: bool,
    show_killed: bool,
    show_resolve_undo: bool,
    directory: bool,
    no_empty_directory: bool,
    error_unmatch: bool,
    full_name: bool,
    nul_terminated: bool,
    deduplicate: bool,
    debug: bool,
    eol: bool,
    sparse: bool,
    recurse_submodules: bool,
    tag_mode: Option<TagMode>,
    abbrev: Option<usize>,
    with_tree: Option<String>,
    format: Option<String>,
    excludes: Vec<String>,
    exclude_from: Vec<PathBuf>,
    exclude_per_directory: Vec<String>,
    exclude_standard: bool,
    pathspecs: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TagMode {
    T,
    V,
    F,
}

pub(crate) fn cmd_ls_files(opts: &GlobalOpts, args: &[String]) -> Result<i32, CliError> {
    let mut ls = LsFilesOpts::default();
    let mut end_of_opts = false;
    let mut i = 0;

    while i < args.len() {
        let arg = &args[i];
        if !end_of_opts && arg == "--" {
            end_of_opts = true;
            i += 1;
            continue;
        }
        if !end_of_opts && arg.starts_with('-') && arg.len() > 1 {
            match arg.as_str() {
                "-h" | "--help" => return Err(CliError::usage(LS_FILES_USAGE)),
                "-c" | "--cached" => ls.show_cached = true,
                "-d" | "--deleted" => ls.show_deleted = true,
                "-m" | "--modified" => ls.show_modified = true,
                "-o" | "--others" => ls.show_others = true,
                "-i" | "--ignored" => ls.show_ignored = true,
                "-s" | "--stage" => ls.show_stage = true,
                "-u" | "--unmerged" => {
                    ls.show_unmerged = true;
                    ls.show_stage = true;
                }
                "-k" | "--killed" => ls.show_killed = true,
                "--resolve-undo" => ls.show_resolve_undo = true,
                "--directory" => ls.directory = true,
                "--no-empty-directory" => ls.no_empty_directory = true,
                "--error-unmatch" => ls.error_unmatch = true,
                "--full-name" => ls.full_name = true,
                "--no-full-name" => ls.full_name = false,
                "-z" => ls.nul_terminated = true,
                "--deduplicate" => ls.deduplicate = true,
                "--debug" => ls.debug = true,
                "--eol" => ls.eol = true,
                "--sparse" => ls.sparse = true,
                "--exclude-standard" => ls.exclude_standard = true,
                "-t" => ls.tag_mode = Some(TagMode::T),
                "-v" => ls.tag_mode = Some(TagMode::V),
                "-f" => ls.tag_mode = Some(TagMode::F),
                "--abbrev" => ls.abbrev = Some(7),
                "--no-abbrev" => ls.abbrev = Some(40),
                "-x" | "--exclude" => {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| CliError::usage("option '--exclude' requires a value"))?;
                    i += 1;
                    ls.excludes.push(val.clone());
                }
                "-X" | "--exclude-from" => {
                    let val = args.get(i + 1).ok_or_else(|| {
                        CliError::usage("option '--exclude-from' requires a value")
                    })?;
                    i += 1;
                    ls.exclude_from.push(PathBuf::from(val));
                }
                "--exclude-per-directory" => {
                    let val = args.get(i + 1).ok_or_else(|| {
                        CliError::usage("option '--exclude-per-directory' requires a value")
                    })?;
                    i += 1;
                    ls.exclude_per_directory.push(val.clone());
                }
                "--with-tree" => {
                    let val = args.get(i + 1).ok_or_else(|| {
                        CliError::usage("option '--with-tree' requires a value")
                    })?;
                    i += 1;
                    ls.with_tree = Some(val.clone());
                }
                "--format" => {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| CliError::usage("option '--format' requires a value"))?;
                    i += 1;
                    ls.format = Some(val.clone());
                }
                "--recurse-submodules" => ls.recurse_submodules = true,
                "--no-recurse-submodules" => ls.recurse_submodules = false,
                s if s.starts_with("--exclude=") => {
                    ls.excludes.push(s["--exclude=".len()..].to_string());
                }
                s if s.starts_with("-x") && s.len() > 2 => {
                    ls.excludes.push(s[2..].to_string());
                }
                s if s.starts_with("--exclude-from=") => {
                    ls.exclude_from
                        .push(PathBuf::from(&s["--exclude-from=".len()..]));
                }
                s if s.starts_with("-X") && s.len() > 2 => {
                    ls.exclude_from.push(PathBuf::from(&s[2..]));
                }
                s if s.starts_with("--exclude-per-directory=") => {
                    ls.exclude_per_directory
                        .push(s["--exclude-per-directory=".len()..].to_string());
                }
                s if s.starts_with("--with-tree=") => {
                    ls.with_tree = Some(s["--with-tree=".len()..].to_string());
                }
                s if s.starts_with("--format=") => {
                    ls.format = Some(s["--format=".len()..].to_string());
                }
                s if s.starts_with("--abbrev=") => {
                    let val = &s["--abbrev=".len()..];
                    let n: usize = val.parse().map_err(|_| {
                        CliError::usage(format!("invalid --abbrev value '{}'", val))
                    })?;
                    ls.abbrev = Some(n);
                }
                s if !s.starts_with("--") && s.len() > 2 => {
                    // Combined short flags like `-co`, `-oi`, `-su`, `-cz`, `-td`, `-mo`, etc.
                    let chars: Vec<char> = s[1..].chars().collect();
                    let mut k = 0;
                    while k < chars.len() {
                        match chars[k] {
                            'c' => ls.show_cached = true,
                            'd' => ls.show_deleted = true,
                            'm' => ls.show_modified = true,
                            'o' => ls.show_others = true,
                            'i' => ls.show_ignored = true,
                            's' => ls.show_stage = true,
                            'u' => {
                                ls.show_unmerged = true;
                                ls.show_stage = true;
                            }
                            'k' => ls.show_killed = true,
                            'z' => ls.nul_terminated = true,
                            't' => ls.tag_mode = Some(TagMode::T),
                            'v' => ls.tag_mode = Some(TagMode::V),
                            'f' => ls.tag_mode = Some(TagMode::F),
                            'x' => {
                                let rest: String = chars[k + 1..].iter().collect();
                                if !rest.is_empty() {
                                    ls.excludes.push(rest);
                                } else {
                                    let val = args.get(i + 1).ok_or_else(|| {
                                        CliError::usage("option '-x' requires a value")
                                    })?;
                                    i += 1;
                                    ls.excludes.push(val.clone());
                                }
                                break;
                            }
                            'X' => {
                                let rest: String = chars[k + 1..].iter().collect();
                                if !rest.is_empty() {
                                    ls.exclude_from.push(PathBuf::from(rest));
                                } else {
                                    let val = args.get(i + 1).ok_or_else(|| {
                                        CliError::usage("option '-X' requires a value")
                                    })?;
                                    i += 1;
                                    ls.exclude_from.push(PathBuf::from(val));
                                }
                                break;
                            }
                            other => {
                                return Err(CliError::usage(format!(
                                    "error: unknown switch `{}`\n{}",
                                    other, LS_FILES_USAGE
                                )));
                            }
                        }
                        k += 1;
                    }
                }
                other => {
                    return Err(CliError::usage(format!(
                        "error: unknown option `{}`\n{}",
                        other.trim_start_matches('-'),
                        LS_FILES_USAGE
                    )));
                }
            }
            i += 1;
            continue;
        }
        ls.pathspecs.push(arg.clone());
        i += 1;
    }

    // Validate option incompatibilities BEFORE touching the index (`t3013`, `t3001`, `t3060`).
    if ls.with_tree.is_some() {
        if ls.show_unmerged || ls.show_stage {
            return Err(CliError::fatal(
                "ls-files --with-tree is incompatible with -s or -u",
            ));
        }
        if ls.recurse_submodules {
            return Err(CliError::fatal(
                "ls-files --with-tree is incompatible with --recurse-submodules",
            ));
        }
    }

    if ls.format.is_some() {
        if ls.show_stage
            || ls.show_others
            || ls.show_killed
            || ls.tag_mode.is_some()
            || ls.show_resolve_undo
            || ls.deduplicate
            || ls.eol
        {
            return Err(CliError::usage(
                "cannot use --format with -s, -o, -k, -t, -v, -f, --resolve-undo, --deduplicate, or --eol",
            ));
        }
    }

    if ls.show_ignored
        && ls.excludes.is_empty()
        && ls.exclude_from.is_empty()
        && ls.exclude_per_directory.is_empty()
        && !ls.exclude_standard
    {
        return Err(CliError::usage(
            "ls-files --ignored needs some exclude pattern",
        ));
    }

    if ls.show_unmerged {
        // `--unmerged` implies `--cached` in upstream Git when filtering unmerged entries.
        ls.show_cached = true;
    }

    if !ls.show_cached
        && !ls.show_deleted
        && !ls.show_modified
        && !ls.show_others
        && !ls.show_killed
        && !ls.show_unmerged
        && !ls.show_resolve_undo
    {
        ls.show_cached = true;
    }

    let repo = Repo::open(opts)?;
    let (mut index, _existed) = load_index_at(repo.index_path(), repo.config())?;

    // Handle `--with-tree=<tree-ish>`: overlay stage-0 entries from `<tree-ish>` for any path
    // that does not already have a stage-0 entry in the index (preserving unmerged stages 1..3
    // during conflicts, matching Git's `overlay_tree_on_index` in `t3060`).
    let mut with_tree_oid: Option<ObjectId> = None;
    if let Some(ref tree_spec) = ls.with_tree {
        let oid = resolve_rev_with_index(&repo, Some(&index), tree_spec)?;
        let tid = peel_to_tree(repo.odb(), &oid)?;
        with_tree_oid = Some(tid);
        let flat = flatten_tree(repo.odb(), &tid)?;
        let existing_stage0: HashSet<Vec<u8>> = index
            .entries()
            .iter()
            .filter(|e| e.stage() == 0)
            .map(|e| e.path().to_vec())
            .collect();
        for (path, (mode, boid)) in flat {
            if !existing_stage0.contains(&path) {
                index.insert(IndexEntry::new(
                    StatData::default(),
                    mode,
                    boid,
                    0,
                    path,
                    EntryFlags::new(),
                ));
            }
        }
    }

    // Build pathspecs using unified `CliPathspec` (`PATHSPEC_PREFER_CWD`, `:(attr:...)`,
    // literal+glob bracket parity, and per-item magic precedence).
    let ps_opts = opts.effective_pathspec_options(None);
    let preprocessed_specs: Vec<String> = ls
        .pathspecs
        .iter()
        .map(|raw| {
            if ps_opts.literal {
                Ok(raw.clone())
            } else {
                preprocess_ls_pathspec(&repo, raw)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let cli_ps: Option<CliPathspec> = if preprocessed_specs.is_empty() {
        // When invoked inside a subdirectory with no explicit pathspecs, upstream `git ls-files`
        // scopes output to files under `repo.prefix()`!
        if !repo.prefix().is_empty() {
            Some(CliPathspec::parse(
                opts,
                repo.prefix(),
                &[".".to_string()],
                CliPathspecFlags::prefer_cwd(),
            )?)
        } else {
            None
        }
    } else {
        Some(CliPathspec::parse(
            opts,
            repo.prefix(),
            &preprocessed_specs,
            CliPathspecFlags::prefer_cwd(),
        )?)
    };

    let mut per_arg_specs: Vec<(String, CliPathspec, bool)> = Vec::new();
    if ls.error_unmatch {
        for (raw, pre) in ls.pathspecs.iter().zip(preprocessed_specs.iter()) {
            let sp = CliPathspec::parse(
                opts,
                repo.prefix(),
                std::slice::from_ref(pre),
                CliPathspecFlags::prefer_cwd(),
            )?;
            per_arg_specs.push((raw.clone(), sp, false));
        }
    }

    // Build layered ignore stacks following Git's `dir.c` precedence (`EXC_CMDL` > `EXC_DIRS` > `EXC_FILE`):
    // - `cmdl_ignore`: `--exclude` / `-x` (highest precedence, overrides per-dir `.gitignore`)
    // - `file_ignore`: `--exclude-standard` (`core.excludesfile` + `.git/info/exclude`) and `--exclude-from` / `-X`
    //   (lowest precedence; per-dir `--exclude-per-directory` / `.gitignore` rules are pushed on top during walk).
    let mut cmdl_ignore = IgnoreStack::new();
    if !ls.excludes.is_empty() {
        let joined = ls.excludes.join("\n") + "\n";
        cmdl_ignore.add_rules(Path::new(""), &joined);
    }

    let mut base_ignore = if ls.exclude_standard {
        load_repo_ignore_defaults(&repo)?
    } else {
        IgnoreStack::new()
    };
    let mut per_dir_files: Vec<String> = Vec::new();
    if ls.exclude_standard {
        per_dir_files.push(".gitignore".to_string());
    }
    for epd in &ls.exclude_per_directory {
        if !per_dir_files.contains(epd) {
            per_dir_files.push(epd.clone());
        }
    }
    for ef in &ls.exclude_from {
        let resolved = if ef.is_absolute() {
            ef.clone()
        } else {
            repo.cwd().join(ef)
        };
        if !resolved.exists() {
            return Err(CliError::fatal(format!(
                "cannot use {} as an exclude file",
                ef.display()
            )));
        }
        base_ignore.add_file(Path::new(""), &resolved)?;
    }

    // Load AttributeStack if `--eol`, `--format` with `%(eolattr)`, or `:(attr:...)` pathspecs are used.
    let need_attrs = ls.eol
        || ls
            .format
            .as_deref()
            .map_or(false, |f| f.contains("%(eolattr)"))
        || cli_ps.as_ref().map_or(false, |p| p.has_attrs());
    let attr_stack = if need_attrs {
        Some(load_repo_attributes_for_pathspec(
            &repo,
            Some(&index),
            with_tree_oid.as_ref(),
        )?)
    } else {
        None
    };

    let wt_opt = repo.paths().work_tree().map(Path::to_path_buf);
    let filemode = core_filemode(repo.config());
    let trustctime = core_trustctime(repo.config());
    let symlinks = core_symlinks(repo.config());
    let index_mtime = index
        .mtime_secs()
        .map(|s| (s, index.mtime_nsecs().unwrap_or(0)));

    let mut out = BufWriter::new(io::stdout().lock());
    // Per `git-ls-files(1)` (`t3012`): `--deduplicate` only suppresses duplicate filenames when
    // none of `-t`/`-v`/`-f`, `-u`/`--unmerged`, or `-s`/`--stage` is active.
    let effective_dedup =
        ls.deduplicate && !ls.show_stage && !ls.show_unmerged && ls.tag_mode.is_none();
    let mut dedup_seen: HashSet<Vec<u8>> = HashSet::new();
    let attr_ref = attr_stack.as_ref();

    let mut mark_matched = |rel: &[u8], is_dir: bool| {
        for (_, sp, matched) in &mut per_arg_specs {
            if !*matched && sp.matches_with_attrs(rel, is_dir, attr_ref) {
                *matched = true;
            }
        }
    };

    // -----------------------------------------------------------------------
    // 1. `--resolve-undo` entries
    // -----------------------------------------------------------------------
    if ls.show_resolve_undo {
        let reuc = parse_reuc_extension(&index);
        for r in reuc {
            if !matches_cli_ps(&cli_ps, &r.path, false, attr_ref) {
                continue;
            }
            mark_matched(&r.path, false);
            for stage_idx in 0..3 {
                if r.modes[stage_idx] != 0 {
                    if let Some(oid) = r.oids[stage_idx] {
                        let oid_s = format_ls_oid(&repo, &oid, ls.abbrev);
                        let disp =
                            format_output_path(&repo, &r.path, ls.full_name, ls.nul_terminated);
                        write!(out, "{:06o} {} {}\t", r.modes[stage_idx], oid_s, stage_idx + 1)?;
                        out.write_all(&disp)?;
                        out.write_all(if ls.nul_terminated { b"\0" } else { b"\n" })?;
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Index-based modes: `-c`, `-d`, `-m`, `-u`
    // -----------------------------------------------------------------------
    if ls.show_cached || ls.show_deleted || ls.show_modified || ls.show_unmerged {
        let wt_ref = wt_opt.as_deref();
        for entry in index.entries() {
            let rel = entry.path();
            if !matches_cli_ps(&cli_ps, rel, false, attr_ref) {
                continue;
            }
            if ls.show_unmerged && entry.stage() == 0 {
                continue;
            }

            let mut emit_tags: Vec<char> = Vec::new();

            if ls.show_cached {
                // When `-i` is combined with `-c`, only show ignored cached files.
                let include_cached = if ls.show_ignored {
                    if let Some(wt) = wt_ref {
                        is_path_ignored_with_per_dir(
                            wt,
                            rel,
                            false,
                            &cmdl_ignore,
                            &base_ignore,
                            &per_dir_files,
                        )
                    } else {
                        check_ignore_with_parents(&cmdl_ignore, &base_ignore, rel, false)
                            == MatchResult::Ignored
                    }
                } else {
                    true
                };
                if include_cached {
                    let tag = if entry.stage() != 0 {
                        'M'
                    } else if entry.flags().skip_worktree() {
                        'S'
                    } else {
                        'H'
                    };
                    emit_tags.push(tag);
                }
            }

            if ls.show_deleted || ls.show_modified {
                if !entry.flags().skip_worktree() && !entry.flags().assume_unchanged() {
                    if entry.stage() != 0 {
                        // In Git's `ls-files.c`, unmerged entries are always emitted as modified
                        // (`C` tag) when `-m` is requested (`t3012`).
                        if ls.show_modified {
                            emit_tags.push('C');
                        }
                    } else if let Some(wt) = wt_ref {
                        let chk = check_worktree_entry(
                            entry,
                            wt,
                            index_mtime,
                            filemode,
                            trustctime,
                            symlinks,
                            false,
                        )?;
                        match chk {
                            WorktreeCheck::Missing => {
                                if ls.show_deleted {
                                    emit_tags.push('R');
                                }
                                if ls.show_modified {
                                    emit_tags.push('C');
                                }
                            }
                            WorktreeCheck::Modified => {
                                if ls.show_modified {
                                    emit_tags.push('C');
                                }
                            }
                            WorktreeCheck::UpToDate | WorktreeCheck::StatRefreshed(_) => {}
                        }
                    }
                }
            }

            if emit_tags.is_empty() {
                continue;
            }

            mark_matched(rel, false);

            for tag in emit_tags {
                if effective_dedup && !dedup_seen.insert(rel.to_vec()) {
                    continue;
                }
                emit_index_entry(
                    &mut out,
                    &repo,
                    wt_ref,
                    entry,
                    tag,
                    &ls,
                    attr_stack.as_ref(),
                )?;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. `-k` / `--killed` (filesystem paths obstructing checkout-index)
    // -----------------------------------------------------------------------
    if ls.show_killed {
        let wt = repo.work_tree()?;
        let killed = collect_killed_paths(wt, repo.paths().git_dir(), &index, &cli_ps, attr_ref)?;
        for rel in killed {
            mark_matched(&rel, false);
            if effective_dedup && !dedup_seen.insert(rel.clone()) {
                continue;
            }
            if ls.tag_mode.is_some() {
                out.write_all(b"K ")?;
            }
            if ls.eol {
                let weol = compute_worktree_eol(wt, &rel);
                let attr = format_eol_attr(attr_stack.as_ref(), &rel);
                write!(out, "i/      w/{:<6} attr/{:<20}\t", weol, attr)?;
            }
            let disp = format_output_path(&repo, &rel, ls.full_name, ls.nul_terminated);
            out.write_all(&disp)?;
            out.write_all(if ls.nul_terminated { b"\0" } else { b"\n" })?;
        }
    }

    // -----------------------------------------------------------------------
    // 4. `-o` / `--others` (untracked files, optionally filtered by `-i`)
    // -----------------------------------------------------------------------
    if ls.show_others {
        let wt = repo.work_tree()?;
        let mut stack = base_ignore.clone();
        let mut others: Vec<(Vec<u8>, bool)> = Vec::new();
        let tracked_files: HashSet<&[u8]> = index.entries().iter().map(|e| e.path()).collect();
        let tracked_dirs = collect_tracked_dirs(&index);
        let gitlink_dirs: HashSet<&[u8]> = index
            .entries()
            .iter()
            .filter(|e| e.is_gitlink())
            .map(|e| e.path())
            .collect();

        collect_other_paths(
            &repo,
            &index,
            wt,
            wt,
            b"",
            &tracked_files,
            &tracked_dirs,
            &gitlink_dirs,
            &cmdl_ignore,
            &mut stack,
            &per_dir_files,
            &cli_ps,
            attr_ref,
            &ls,
            false,
            &mut others,
        )?;
        // Sort lexicographically by full byte path so e.g. `path2-junk` precedes `path2/` and `path2/file2`.
        others.sort_by(|a, b| a.0.cmp(&b.0));

        for (rel, is_dir) in others {
            let mut match_rel = rel.clone();
            if is_dir && match_rel.last() == Some(&b'/') {
                match_rel.pop();
            }
            mark_matched(&match_rel, is_dir);
            if effective_dedup && !dedup_seen.insert(rel.clone()) {
                continue;
            }
            if ls.tag_mode.is_some() {
                out.write_all(b"? ")?;
            }
            if ls.eol {
                let weol = if is_dir {
                    "".to_string()
                } else {
                    compute_worktree_eol(wt, &match_rel)
                };
                let attr = format_eol_attr(attr_stack.as_ref(), &match_rel);
                write!(out, "i/      w/{:<6} attr/{:<20}\t", weol, attr)?;
            }
            let disp = format_output_path(&repo, &rel, ls.full_name, ls.nul_terminated);
            out.write_all(&disp)?;
            out.write_all(if ls.nul_terminated { b"\0" } else { b"\n" })?;
        }
    }

    out.flush()?;

    if ls.error_unmatch {
        let mut any_unmatched = false;
        for (raw, _, matched) in &per_arg_specs {
            if !*matched {
                eprintln!(
                    "error: pathspec '{}' did not match any file(s) known to git",
                    raw
                );
                any_unmatched = true;
            }
        }
        if any_unmatched {
            eprintln!("Did you forget to 'git add'?");
            return Ok(1);
        }
    }

    Ok(0)
}

pub(crate) fn matches_opt_ps(ps: &Option<Pathspec>, rel: &[u8], is_dir: bool) -> bool {
    match ps {
        None => true,
        Some(p) => p.matches(rel, is_dir),
    }
}

fn matches_cli_ps(
    ps: &Option<CliPathspec>,
    rel: &[u8],
    is_dir: bool,
    attrs: Option<&AttributeStack>,
) -> bool {
    match ps {
        None => true,
        Some(p) => p.matches_with_attrs(rel, is_dir, attrs),
    }
}

fn format_ls_oid(repo: &Repo, oid: &ObjectId, abbrev: Option<usize>) -> String {
    match abbrev {
        None => oid.to_hex(),
        Some(n) => abbrev_oid(repo.odb(), repo.config(), oid, Some(n)),
    }
}

fn emit_index_entry<W: Write>(
    out: &mut W,
    repo: &Repo,
    wt: Option<&Path>,
    entry: &IndexEntry,
    tag: char,
    ls: &LsFilesOpts,
    attr_stack: Option<&AttributeStack>,
) -> Result<(), CliError> {
    let rel = entry.path();
    if let Some(ref fmt) = ls.format {
        let formatted = format_ls_files_custom(repo, wt, entry, fmt, ls, attr_stack)?;
        out.write_all(&formatted)?;
        out.write_all(if ls.nul_terminated { b"\0" } else { b"\n" })?;
    } else {
        if let Some(tm) = ls.tag_mode {
            let ch = match tm {
                TagMode::T => tag,
                TagMode::V | TagMode::F => {
                    if entry.flags().assume_unchanged() {
                        tag.to_ascii_lowercase()
                    } else {
                        tag
                    }
                }
            };
            write!(out, "{} ", ch)?;
        }

        if ls.show_stage {
            let oid_s = format_ls_oid(repo, entry.id(), ls.abbrev);
            write!(out, "{:06o} {} {}\t", entry.mode(), oid_s, entry.stage())?;
        }

        if ls.eol {
            let ieol = compute_index_eol(repo.odb(), entry);
            let weol = wt
                .map(|w| compute_worktree_eol(w, rel))
                .unwrap_or_default();
            let attr = format_eol_attr(attr_stack, rel);
            write!(out, "i/{:<6} w/{:<6} attr/{:<20}\t", ieol, weol, attr)?;
        }

        let disp = format_output_path(repo, rel, ls.full_name, ls.nul_terminated);
        out.write_all(&disp)?;
        out.write_all(if ls.nul_terminated { b"\0" } else { b"\n" })?;
    }

    if ls.debug {
        let st = entry.stat();
        writeln!(out, "  ctime: {}:{}", st.ctime_secs(), st.ctime_nsecs())?;
        writeln!(out, "  mtime: {}:{}", st.mtime_secs(), st.mtime_nsecs())?;
        writeln!(out, "  dev: {}\tino: {}", st.dev(), st.ino())?;
        writeln!(out, "  uid: {}\tgid: {}", st.uid(), st.gid())?;
        let mut raw_flags: u16 = (entry.path().len().min(0x0fff)) as u16;
        raw_flags |= (u16::from(entry.stage()) & 0x03) << 12;
        if entry.flags().assume_unchanged() {
            raw_flags |= 0x8000;
        }
        if entry.flags().is_extended() {
            raw_flags |= 0x4000;
        }
        writeln!(out, "  size: {}\tflags: {:x}", st.size(), raw_flags)?;
    }

    Ok(())
}

fn format_ls_files_custom(
    repo: &Repo,
    wt: Option<&Path>,
    entry: &IndexEntry,
    fmt: &str,
    ls: &LsFilesOpts,
    attr_stack: Option<&AttributeStack>,
) -> Result<Vec<u8>, CliError> {
    let mut out = Vec::new();
    let bytes = fmt.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            out.push(bytes[i]);
            i += 1;
            continue;
        }
        if i + 1 >= bytes.len() {
            out.push(b'%');
            break;
        }
        match bytes[i + 1] {
            b'%' => {
                out.push(b'%');
                i += 2;
            }
            b'x' if i + 3 < bytes.len() => {
                let hex = &fmt[i + 2..i + 4];
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 4;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b'(' => {
                let Some(close_rel) = fmt[i + 2..].find(')') else {
                    return Err(CliError::fatal(format!(
                        "unclosed placeholder in --format: '{}'",
                        fmt
                    )));
                };
                let atom = &fmt[i + 2..i + 2 + close_rel];
                i = i + 2 + close_rel + 1;
                match atom {
                    "objectmode" => {
                        out.extend_from_slice(format!("{:06o}", entry.mode()).as_bytes());
                    }
                    "objecttype" => {
                        let ty = if entry.is_gitlink() {
                            "commit"
                        } else if entry.mode() == 0o040000 {
                            "tree"
                        } else {
                            "blob"
                        };
                        out.extend_from_slice(ty.as_bytes());
                    }
                    "objectname" => {
                        let s = format_ls_oid(repo, entry.id(), ls.abbrev);
                        out.extend_from_slice(s.as_bytes());
                    }
                    "objectsize" | "objectsize:padded" => {
                        let padded = atom == "objectsize:padded";
                        let s = if entry.is_gitlink() {
                            if padded {
                                format!("{:>7}", "-")
                            } else {
                                "-".to_string()
                            }
                        } else {
                            let (_, sz) = repo
                                .odb()
                                .read_header(entry.id())?
                                .ok_or_else(|| {
                                    CliError::fatal(format!("object {} not found", entry.id()))
                                })?;
                            if padded {
                                format!("{:>7}", sz)
                            } else {
                                sz.to_string()
                            }
                        };
                        out.extend_from_slice(s.as_bytes());
                    }
                    "stage" => {
                        out.extend_from_slice(entry.stage().to_string().as_bytes());
                    }
                    "eolinfo:index" => {
                        out.extend_from_slice(compute_index_eol(repo.odb(), entry).as_bytes());
                    }
                    "eolinfo:worktree" => {
                        let w = wt
                            .map(|w| compute_worktree_eol(w, entry.path()))
                            .unwrap_or_default();
                        out.extend_from_slice(w.as_bytes());
                    }
                    "eolattr" => {
                        out.extend_from_slice(format_eol_attr(attr_stack, entry.path()).as_bytes());
                    }
                    "path" => {
                        let disp = format_output_path(
                            repo,
                            entry.path(),
                            ls.full_name,
                            ls.nul_terminated,
                        );
                        out.extend_from_slice(&disp);
                    }
                    other => {
                        return Err(CliError::fatal(format!(
                            "bad ls-files format: element '{}' does not exist",
                            other
                        )));
                    }
                }
            }
            _ => {
                out.push(b'%');
                i += 1;
            }
        }
    }
    Ok(out)
}

pub(crate) fn load_repo_attributes(repo: &Repo) -> Result<AttributeStack, CliError> {
    let mut stack = AttributeStack::new();
    let _ = stack.load_global(repo.config());
    let _ = stack.add_info_attributes(repo.paths());
    if let Some(wt) = repo.paths().work_tree() {
        let root_attr = wt.join(".gitattributes");
        if root_attr.is_file() {
            let _ = stack.add_file(Path::new(""), &root_attr);
        }
    }
    Ok(stack)
}

fn classify_eol_bytes(data: &[u8]) -> &'static str {
    if data.is_empty() {
        return "none";
    }
    // Binary heuristic matching Git: NUL byte in first 8000 bytes.
    let check_len = data.len().min(8000);
    if data[..check_len].contains(&0) {
        return "-text";
    }
    let mut crlf = false;
    let mut lf = false;
    let mut i = 0;
    while i < data.len() {
        if data[i] == b'\n' {
            if i > 0 && data[i - 1] == b'\r' {
                crlf = true;
            } else {
                lf = true;
            }
        }
        i += 1;
    }
    match (lf, crlf) {
        (true, true) => "mixed",
        (false, true) => "crlf",
        (true, false) => "lf",
        (false, false) => "none",
    }
}

fn compute_index_eol(odb: &Odb, entry: &IndexEntry) -> String {
    if entry.is_gitlink() || entry.is_symlink() {
        return String::new();
    }
    match odb.read(entry.id()) {
        Ok(Some(obj)) => classify_eol_bytes(obj.data()).to_string(),
        _ => String::new(),
    }
}

fn compute_worktree_eol(wt: &Path, rel: &[u8]) -> String {
    let fs_path = join_wt(wt, rel);
    let Ok(meta) = fs::symlink_metadata(&fs_path) else {
        return String::new();
    };
    if !meta.is_file() {
        return String::new();
    }
    match fs::read(&fs_path) {
        Ok(data) => classify_eol_bytes(&data).to_string(),
        Err(_) => String::new(),
    }
}

fn format_eol_attr(stack: Option<&AttributeStack>, rel: &[u8]) -> String {
    let Some(st) = stack else {
        return String::new();
    };
    let mut parts = Vec::new();
    match st.get(rel, "text") {
        AttributeValue::Set => parts.push("text".to_string()),
        AttributeValue::Unset => parts.push("-text".to_string()),
        AttributeValue::Value(v) => parts.push(format!("text={}", v)),
        AttributeValue::Unspecified => {}
    }
    match st.get(rel, "eol") {
        AttributeValue::Value(v) => parts.push(format!("eol={}", v)),
        AttributeValue::Set => parts.push("eol".to_string()),
        AttributeValue::Unset => parts.push("-eol".to_string()),
        AttributeValue::Unspecified => {}
    }
    parts.join(" ")
}

/// Converts absolute filesystem paths (including dangling symlinks inside the worktree on
/// macOS where `/var` symlinks to `/private/var`) into `:(top)<repo-rel>` pathspecs.
fn preprocess_ls_pathspec(repo: &Repo, raw: &str) -> Result<String, CliError> {
    if raw.starts_with(':') || !Path::new(raw).is_absolute() {
        return Ok(raw.to_string());
    }
    let wt = repo.work_tree()?;
    let p = Path::new(raw);
    if let Ok(rel) = repo.rel_path(p) {
        return Ok(format!(":(top){}", rel));
    }
    // Handle dangling symlinks by canonicalizing the parent directory and re-attaching the leaf name.
    if let (Some(parent), Some(fname)) = (p.parent(), p.file_name()) {
        if let (Ok(cp), Ok(cwt)) = (fs::canonicalize(parent), fs::canonicalize(wt)) {
            let full = cp.join(fname);
            if let Ok(stripped) = full.strip_prefix(&cwt) {
                let s = stripped
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                return Ok(format!(":(top){}", s));
            }
        }
    }
    Err(CliError::fatal(format!(
        "'{}' is outside repository at '{}'",
        raw,
        wt.display()
    )))
}

pub(crate) fn check_ignore_entry(
    cmdl: &IgnoreStack,
    dir_file: &IgnoreStack,
    rel: &[u8],
    is_dir: bool,
) -> MatchResult {
    match cmdl.check(rel, is_dir) {
        MatchResult::Undecided => dir_file.check(rel, is_dir),
        res => res,
    }
}

fn check_ignore_with_parents(
    cmdl: &IgnoreStack,
    dir_file: &IgnoreStack,
    rel: &[u8],
    is_dir: bool,
) -> MatchResult {
    for (idx, &b) in rel.iter().enumerate() {
        if b == b'/' {
            if check_ignore_entry(cmdl, dir_file, &rel[..idx], true) == MatchResult::Ignored {
                return MatchResult::Ignored;
            }
        }
    }
    check_ignore_entry(cmdl, dir_file, rel, is_dir)
}

fn is_path_ignored_with_per_dir(
    wt: &Path,
    rel: &[u8],
    is_dir: bool,
    cmdl: &IgnoreStack,
    base: &IgnoreStack,
    per_dir_files: &[String],
) -> bool {
    if per_dir_files.is_empty() {
        return check_ignore_with_parents(cmdl, base, rel, is_dir) == MatchResult::Ignored;
    }
    let mut stack = base.clone();
    for fname in per_dir_files {
        let root_f = wt.join(fname);
        if root_f.is_file() {
            let _ = stack.add_file(Path::new(""), &root_f);
        }
    }
    let rel_str = String::from_utf8_lossy(rel);
    let parts: Vec<&str> = rel_str.split('/').collect();
    if parts.len() > 1 {
        let mut cur = PathBuf::new();
        for part in &parts[..parts.len() - 1] {
            cur.push(part);
            let cur_str = cur.to_string_lossy();
            if check_ignore_entry(cmdl, &stack, cur_str.as_bytes(), true) == MatchResult::Ignored {
                return true;
            }
            for fname in per_dir_files {
                let f = wt.join(&cur).join(fname);
                if f.is_file() {
                    let _ = stack.add_file(&cur, &f);
                }
            }
        }
    }
    check_ignore_entry(cmdl, &stack, rel, is_dir) == MatchResult::Ignored
}

fn collect_tracked_dirs(index: &Index) -> HashSet<Vec<u8>> {
    let mut dirs = HashSet::new();
    for e in index.entries() {
        let p = e.path();
        for (idx, &b) in p.iter().enumerate() {
            if b == b'/' {
                dirs.insert(p[..idx].to_vec());
            }
        }
    }
    dirs
}

/// Collects `--killed` (`-k`) filesystem paths that obstruct index entries due to D/F conflicts
/// (`t3010`).
///
/// Specifically:
/// 1. If index has `a/b`, and on disk `a` is a regular file or symlink -> `a` is killed.
/// 2. If index has file `a`, and on disk `a` is a directory -> every file inside `a/` on disk
///    is killed.
fn collect_killed_paths(
    wt: &Path,
    our_git_dir: &Path,
    index: &Index,
    pathspec: &Option<CliPathspec>,
    attrs: Option<&AttributeStack>,
) -> Result<Vec<Vec<u8>>, CliError> {
    let mut killed: BTreeSet<Vec<u8>> = BTreeSet::new();
    let tracked_dirs = collect_tracked_dirs(index);

    // Case 1: ancestor of an index path is a non-directory file on disk.
    for dir in &tracked_dirs {
        let fs_path = join_wt(wt, dir);
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if !meta.is_dir() && matches_cli_ps(pathspec, dir, false, attrs) {
                killed.insert(dir.clone());
            }
        }
    }

    // Case 2: index has a non-gitlink entry at `p`, and on disk `p` is a directory.
    for entry in index.entries() {
        if entry.is_gitlink() {
            continue;
        }
        let rel = entry.path();
        let fs_path = join_wt(wt, rel);
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if meta.is_dir() {
                collect_all_files_under_dir(&fs_path, rel, our_git_dir, pathspec, attrs, &mut killed)?;
            }
        }
    }

    Ok(killed.into_iter().collect())
}

fn collect_all_files_under_dir(
    dir_fs: &Path,
    rel_dir: &[u8],
    our_git_dir: &Path,
    pathspec: &Option<CliPathspec>,
    attrs: Option<&AttributeStack>,
    out: &mut BTreeSet<Vec<u8>>,
) -> Result<(), CliError> {
    let rd = match fs::read_dir(dir_fs) {
        Ok(r) => r,
        Err(e) if is_missing_err(&e) => return Ok(()),
        Err(e) => return Err(CliError::from(e)),
    };
    let mut entries = Vec::new();
    for ent in rd {
        let ent = ent?;
        let name = os_bytes(&ent.file_name()).to_vec();
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        entries.push((name, ent.path(), ent.file_type()?));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, child_fs, ft) in entries {
        let mut child_rel = Vec::with_capacity(rel_dir.len() + 1 + name.len());
        child_rel.extend_from_slice(rel_dir);
        child_rel.push(b'/');
        child_rel.extend_from_slice(&name);

        if ft.is_dir() {
            if is_foreign_nested_git_repo(&child_fs, our_git_dir) {
                let mut with_slash = child_rel.clone();
                with_slash.push(b'/');
                if matches_cli_ps(pathspec, &child_rel, true, attrs) {
                    out.insert(with_slash);
                }
            } else {
                collect_all_files_under_dir(&child_fs, &child_rel, our_git_dir, pathspec, attrs, out)?;
            }
        } else if matches_cli_ps(pathspec, &child_rel, false, attrs) {
            out.insert(child_rel);
        }
    }
    Ok(())
}

fn cli_pathspec_could_match_under(ps: &Option<CliPathspec>, rel_dir: &[u8]) -> bool {
    let Some(p) = ps else {
        return true;
    };
    p.matches_prefix(rel_dir) || p.matches(rel_dir, true)
}

fn dir_has_any_non_empty_file(dir_fs: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir_fs) else {
        return false;
    };
    for ent in rd.flatten() {
        let fname = ent.file_name();
        let name = os_bytes(&fname);
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        if let Ok(ft) = ent.file_type() {
            if !ft.is_dir() {
                return true;
            }
            if dir_has_any_non_empty_file(&ent.path()) {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn collect_other_paths(
    repo: &Repo,
    index: &Index,
    wt: &Path,
    dir_fs: &Path,
    rel_dir: &[u8],
    tracked_files: &HashSet<&[u8]>,
    tracked_dirs: &HashSet<Vec<u8>>,
    gitlink_dirs: &HashSet<&[u8]>,
    cmdl_ignore: &IgnoreStack,
    ignore: &mut IgnoreStack,
    per_dir_files: &[String],
    pathspec: &Option<CliPathspec>,
    attrs: Option<&AttributeStack>,
    ls: &LsFilesOpts,
    parent_ignored: bool,
    out: &mut Vec<(Vec<u8>, bool)>,
) -> Result<(), CliError> {
    let rd = match fs::read_dir(dir_fs) {
        Ok(r) => r,
        Err(e) if is_missing_err(&e) => return Ok(()),
        Err(e) => return Err(CliError::from(e)),
    };

    let mut entries = Vec::new();
    for ent in rd {
        let ent = ent?;
        let name = os_bytes(&ent.file_name()).to_vec();
        if name == b".git" || name == b"." || name == b".." {
            continue;
        }
        entries.push((name, ent.path(), ent.file_type()?));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut pushed = 0usize;
    let base_rel = Path::new(std::str::from_utf8(rel_dir).unwrap_or(""));
    for fname in per_dir_files {
        let fpath = dir_fs.join(fname);
        if fpath.is_file() {
            if ignore.add_file(base_rel, &fpath).is_ok() {
                pushed += 1;
            }
        } else {
            // Support skip-worktree per-directory ignore files read from the index (`t3001`).
            let idx_rel = if rel_dir.is_empty() {
                fname.as_bytes().to_vec()
            } else {
                let mut v = Vec::with_capacity(rel_dir.len() + 1 + fname.len());
                v.extend_from_slice(rel_dir);
                v.push(b'/');
                v.extend_from_slice(fname.as_bytes());
                v
            };
            if let Some(entry) = index.get(&idx_rel, 0) {
                if entry.flags().skip_worktree() {
                    if let Ok(Some(obj)) = repo.odb().read(entry.id()) {
                        let text = String::from_utf8_lossy(obj.data());
                        ignore.add_rules(base_rel, &text);
                        pushed += 1;
                    }
                }
            }
        }
    }

    let walk_res = (|| -> Result<(), CliError> {
        for (name, child_fs, ft) in entries {
            let child_rel = if rel_dir.is_empty() {
                name
            } else {
                let mut v = Vec::with_capacity(rel_dir.len() + 1 + name.len());
                v.extend_from_slice(rel_dir);
                v.push(b'/');
                v.extend_from_slice(&name);
                v
            };

            if ft.is_dir() {
                if gitlink_dirs.contains(child_rel.as_slice()) {
                    continue;
                }
                if !cli_pathspec_could_match_under(pathspec, &child_rel) {
                    continue;
                }

                let has_tracked = tracked_dirs.contains(&child_rel);
                let is_ignored = parent_ignored
                    || check_ignore_entry(cmdl_ignore, ignore, &child_rel, true)
                        == MatchResult::Ignored;

                // Foreign nested git repository (untracked): Git treats it as an untracked dir with trailing `/`
                if !has_tracked && is_foreign_nested_git_repo(&child_fs, repo.paths().git_dir()) {
                    let want = if ls.show_ignored {
                        is_ignored
                    } else {
                        !is_ignored
                    };
                    if want && matches_cli_ps(pathspec, &child_rel, true, attrs) {
                        let mut with_slash = child_rel.clone();
                        with_slash.push(b'/');
                        out.push((with_slash, true));
                    }
                    continue;
                }

                if !has_tracked && is_ignored && !ls.show_ignored {
                    continue;
                }

                if ls.directory && !has_tracked {
                    let want_dir = if ls.show_ignored {
                        is_ignored
                    } else {
                        !is_ignored
                    };
                    if want_dir && matches_cli_ps(pathspec, &child_rel, true, attrs) {
                        if !ls.no_empty_directory || dir_has_any_non_empty_file(&child_fs) {
                            let mut with_slash = child_rel.clone();
                            with_slash.push(b'/');
                            out.push((with_slash, true));
                        }
                        continue;
                    }
                }

                // When `-o -i` and a directory itself is ignored (and has no tracked files),
                // `--directory` already handled above; without `--directory`, recurse to list
                // files inside it as ignored.
                collect_other_paths(
                    repo,
                    index,
                    wt,
                    &child_fs,
                    &child_rel,
                    tracked_files,
                    tracked_dirs,
                    gitlink_dirs,
                    cmdl_ignore,
                    ignore,
                    per_dir_files,
                    pathspec,
                    attrs,
                    ls,
                    is_ignored,
                    out,
                )?;
            } else {
                if tracked_files.contains(child_rel.as_slice()) {
                    continue;
                }
                if !matches_cli_ps(pathspec, &child_rel, false, attrs) {
                    continue;
                }
                let is_ignored = parent_ignored
                    || check_ignore_entry(cmdl_ignore, ignore, &child_rel, false)
                        == MatchResult::Ignored;
                let want = if ls.show_ignored {
                    is_ignored
                } else {
                    !is_ignored
                };
                if want {
                    out.push((child_rel, false));
                }
            }
        }
        Ok(())
    })();

    for _ in 0..pushed {
        ignore.pop_layer();
    }
    walk_res
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::ObjectKind;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn make_temp_repo(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rgit_cli_ls_files_test_{}_{}_{}",
            label,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&root);
        let gd = root.join(".git");
        fs::create_dir_all(gd.join("objects")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tfilemode = true\n",
        )
        .unwrap();
        root
    }

    fn opts_for(dir: &Path) -> GlobalOpts {
        GlobalOpts {
            git_dir: Some(dir.join(".git")),
            work_tree: Some(dir.to_path_buf()),
            ..GlobalOpts::default()
        }
    }

    #[test]
    fn ls_files_validation_and_with_tree_usage() {
        let root = make_temp_repo("validation");
        let opts = opts_for(&root);

        // --format incompatible with -s -> exit 129
        let err = cmd_ls_files(&opts, &["-s".into(), "--format=%(path)".into()]).unwrap_err();
        assert_eq!(err.code, 129);

        // --ignored without exclude -> exit 129
        let err = cmd_ls_files(&opts, &["-i".into()]).unwrap_err();
        assert_eq!(err.code, 129);

        // --format combined with --debug is allowed (t3013)
        assert_eq!(
            cmd_ls_files(&opts, &["--format=%(path)".into(), "--debug".into()]).unwrap(),
            0
        );

        // --with-tree incompatible with -u, -s, --recurse-submodules -> exit 128 (t3060)
        for bad in [
            vec!["--with-tree=HEAD".into(), "-u".into()],
            vec!["--with-tree=HEAD".into(), "-s".into()],
            vec!["--recurse-submodules".into(), "--with-tree=HEAD".into()],
        ] {
            let err = cmd_ls_files(&opts, &bad).unwrap_err();
            assert_eq!(err.code, 128);
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ls_files_ignore_precedence() {
        // EXC_CMDL (--exclude) overrides EXC_DIRS (.gitignore), which overrides EXC_FILE
        let mut cmdl = IgnoreStack::new();
        cmdl.add_rules(Path::new(""), "*.6\n");
        let mut dir_file = IgnoreStack::new();
        dir_file.add_rules(Path::new(""), "*.7\n!*.8\n");
        dir_file.add_rules(Path::new(""), "!*.6\n");
        dir_file.add_rules(Path::new("one"), "!*.7\n*.8\n");
        assert_eq!(
            check_ignore_entry(&cmdl, &dir_file, b"a.6", false),
            MatchResult::Ignored
        );
        assert_eq!(
            check_ignore_entry(&cmdl, &dir_file, b"one/a.7", false),
            MatchResult::NotIgnored
        );
        assert_eq!(
            check_ignore_entry(&cmdl, &dir_file, b"one/a.8", false),
            MatchResult::Ignored
        );
    }

    #[test]
    fn ls_files_with_tree_succeeds_with_conflicted_index() {
        let root = make_temp_repo("with_tree_conflict");
        let opts = opts_for(&root);
        let repo = Repo::open(&opts).unwrap();

        let oid1 = repo.odb().write(ObjectKind::Blob, b"base\n").unwrap();
        let oid2 = repo.odb().write(ObjectKind::Blob, b"ours\n").unwrap();
        let oid3 = repo.odb().write(ObjectKind::Blob, b"theirs\n").unwrap();

        let mut tree_idx = Index::new();
        tree_idx.insert(IndexEntry::new(
            StatData::default(),
            0o100644,
            oid2,
            0,
            b"file".to_vec(),
            EntryFlags::new(),
        ));
        let tree_oid = tree_idx.write_tree(repo.odb()).unwrap();

        let mut conflict_idx = Index::new();
        for (stage, oid) in [(1, oid1), (2, oid2), (3, oid3)] {
            conflict_idx.insert(IndexEntry::new(
                StatData::default(),
                0o100644,
                oid,
                stage,
                b"file".to_vec(),
                EntryFlags::new(),
            ));
        }
        conflict_idx
            .write(
                &root.join(".git/index"),
                &rgit_index_worktree::IndexWriteOptions::default(),
            )
            .unwrap();

        assert_eq!(
            cmd_ls_files(&opts, &[format!("--with-tree={}", tree_oid.to_hex())]).unwrap(),
            0
        );

        let _ = fs::remove_dir_all(&root);
    }
}
