//! Unified CLI pathspec parsing, magic precedence, attribute predicates, all-negative scope
//! handling, and rev-vs-pathspec DWIM classification.
//!
//! Semantics match upstream Git 2.39.5 (`pathspec.c`, `dir.c`, `setup.c`):
//! - Global pathspec flags (`--literal-pathspecs`, `--glob-pathspecs`, `--noglob-pathspecs`,
//!   `--icase-pathspecs` and their `GIT_*_PATHSPECS` environment variables):
//!   - `--literal-pathspecs` disables all pathspec magic parsing and treats every pattern
//!     verbatim.
//!   - `--noglob-pathspecs` defaults items to `:(literal)`, which per-item `:(glob)` overrides.
//!   - `--glob-pathspecs` defaults items to `:(glob)`, which per-item `:(literal)` overrides.
//!   - Combining `:(literal)` and `:(glob)` on the *same* item (or conflicting global flags)
//!     is rejected.
//! - Matching non-literal patterns (default wildmatch or `:(glob)`) checks literal exact /
//!   directory-prefix equality *before* wildmatch so bracket patterns like `f[o][o]` match
//!   both the literal filename `f[o][o]` and glob target `foo` (`t6130`).
//! - All-negative pathspecs (`:(exclude)` / `:!` / `:^` with no positive items) prepend an
//!   implicit positive item matching either the full repository (`AllNegativeScope::Full`,
//!   upstream `PATHSPEC_PREFER_FULL`) or the current subdirectory (`AllNegativeScope::Cwd`,
//!   upstream `PATHSPEC_PREFER_CWD`) (`t6132`).
//! - Full `:(attr:...)` magic parsing, escaping (`\,`), validation (empty spec, duplicate
//!   `attr:` in one item, invalid attribute name, `-attr=val` / `!attr=val`, trailing `\`,
//!   disallowed value characters, and command-level opt-out such as `git add`) (`t6135`).
//! - Rev-vs-pathspec DWIM classification (`check_filename`, `has_unescaped_glob_wildcard`,
//!   `is_dwim_pathspec`) matching upstream `setup.c:verify_filename` (`t6133`, `t1506`).

use crate::cli_util::{unquote_c_style, CliError};
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::Index;
use rgit_object::{FileMode, ObjectId, ObjectKind, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, AttributeValue, Pathspec, PathspecOptions};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

/// Implicit positive scope inserted when every user-supplied pathspec item is negative
/// (`:(exclude)` / `:!` / `:^`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AllNegativeScope {
    /// Upstream `PATHSPEC_PREFER_FULL`: subtract from the entire repository (`:/`).
    /// Used by `log`, `rev-list`, `diff`, `add`, `commit`, `reset`, `stash`, `status`.
    #[default]
    Full,
    /// Upstream `PATHSPEC_PREFER_CWD`: subtract from the current working directory (`.`).
    /// Used by `archive`, `clean`, `grep`, `ls-files`, `rm`.
    Cwd,
}

/// Command-specific constraints for CLI pathspec compilation.
#[derive(Clone, Copy, Debug, Default)]
pub struct CliPathspecFlags {
    /// Scope used when all pathspecs are negative (`:(exclude)` / `:!` / `:^`).
    pub all_negative: AllNegativeScope,
    /// Reject `:(attr:...)` magic (`git add`, per `t6135.18`).
    pub disallow_attr: bool,
    /// Reject `:(exclude)` / `:!` / `:^` magic.
    pub disallow_exclude: bool,
    /// Reject `:(icase)` magic.
    pub disallow_icase: bool,
}

impl CliPathspecFlags {
    /// Standard flags for `PATHSPEC_PREFER_FULL` commands.
    pub fn prefer_full() -> Self {
        Self {
            all_negative: AllNegativeScope::Full,
            ..Default::default()
        }
    }

    /// Standard flags for `PATHSPEC_PREFER_CWD` commands (`archive`, `clean`, `grep`, `ls-files`, `rm`).
    pub fn prefer_cwd() -> Self {
        Self {
            all_negative: AllNegativeScope::Cwd,
            ..Default::default()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum AttrExpected {
    Set,
    Unset,
    Unspecified,
    Value(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AttrRequirement {
    name: String,
    expected: AttrExpected,
}

#[derive(Clone, Debug)]
struct CliPathspecItem {
    /// Normalized repository-relative pattern (no leading or trailing `/`; empty matches all).
    pattern: Vec<u8>,
    /// True when the raw pattern ended with `/` (matches only directories, gitlinks, or files
    /// beneath the matched directory — never a regular file with the exact same name, `t4010.7`).
    dir_only: bool,
    literal: bool,
    glob: bool,
    icase: bool,
    exclude: bool,
    attrs: Vec<AttrRequirement>,
    /// Precompiled single-item wildmatch helper (used only when `!literal && !pattern.is_empty()`).
    wild_matcher: Option<Pathspec>,
}

/// A compiled CLI pathspec supporting full Git 2.39.5 magic, attribute predicates, literal+glob
/// bracket parity, and `PATHSPEC_PREFER_CWD` / `PATHSPEC_PREFER_FULL` all-negative semantics.
#[derive(Clone, Debug, Default)]
pub struct CliPathspec {
    items: Vec<CliPathspecItem>,
    had_positive: bool,
    has_attrs: bool,
}

impl CliPathspec {
    /// Parses `patterns` relative to `prefix` using global pathspec flags from `opts` and
    /// command-specific `flags`.
    pub fn parse(
        opts: &GlobalOpts,
        prefix: &str,
        patterns: &[String],
        flags: CliPathspecFlags,
    ) -> Result<Self, CliError> {
        let ps_opts = opts.effective_pathspec_options(None);
        if ps_opts.literal && (ps_opts.glob || ps_opts.noglob) {
            return Err(CliError::fatal(
                "literal pathspecs cannot be combined with glob/noglob",
            ));
        }
        if ps_opts.glob && ps_opts.noglob {
            return Err(CliError::fatal(
                "glob and noglob pathspecs are mutually exclusive",
            ));
        }

        let effective_prefix = normalize_prefix_str(prefix);
        let mut items = Vec::with_capacity(patterns.len() + 1);
        let mut had_positive = false;
        let mut has_attrs = false;

        for raw in patterns {
            let item = compile_cli_item(raw, &ps_opts, &effective_prefix, flags)?;
            if !item.exclude {
                had_positive = true;
            }
            if !item.attrs.is_empty() {
                has_attrs = true;
            }
            items.push(item);
        }

        // All-negative pathspecs prepend an implicit positive item matching either the full
        // repository (`AllNegativeScope::Full`) or the current directory (`AllNegativeScope::Cwd`).
        if !items.is_empty() && !had_positive {
            let implicit_pattern = match flags.all_negative {
                AllNegativeScope::Full => Vec::new(),
                AllNegativeScope::Cwd => effective_prefix.into_bytes(),
            };
            items.insert(
                0,
                CliPathspecItem {
                    pattern: implicit_pattern,
                    dir_only: false,
                    literal: true,
                    glob: false,
                    icase: false,
                    exclude: false,
                    attrs: Vec::new(),
                    wild_matcher: None,
                },
            );
        }

        Ok(Self {
            items,
            had_positive,
            has_attrs,
        })
    }

    /// Parses either positional CLI pathspec arguments OR `--pathspec-from-file=<file>`
    /// (with optional `--pathspec-file-nul`).
    pub fn from_file_or_args(
        opts: &GlobalOpts,
        prefix: &str,
        positional: &[String],
        from_file: Option<&Path>,
        file_nul: bool,
        flags: CliPathspecFlags,
    ) -> Result<Self, CliError> {
        if file_nul && from_file.is_none() {
            return Err(CliError::usage(
                "the option '--pathspec-file-nul' requires '--pathspec-from-file'",
            ));
        }
        if let Some(file_path) = from_file {
            if !positional.is_empty() {
                return Err(CliError::fatal(
                    "pathspec arguments cannot be used with --pathspec-from-file",
                ));
            }
            let raw = if file_path == Path::new("-") {
                let mut buf = Vec::new();
                io::stdin().read_to_end(&mut buf)?;
                buf
            } else {
                fs::read(file_path).map_err(|e| {
                    CliError::fatal(format!(
                        "could not open '{}' for reading: {}",
                        file_path.display(),
                        e
                    ))
                })?
            };
            return Self::from_bytes(opts, prefix, &raw, file_nul, flags);
        }
        Self::parse(opts, prefix, positional, flags)
    }

    /// Parses raw `--pathspec-from-file` bytes into a [`CliPathspec`].
    pub fn from_bytes(
        opts: &GlobalOpts,
        prefix: &str,
        raw: &[u8],
        file_nul: bool,
        flags: CliPathspecFlags,
    ) -> Result<Self, CliError> {
        let mut patterns: Vec<String> = Vec::new();
        if file_nul {
            for chunk in raw.split(|&b| b == 0) {
                if chunk.is_empty() {
                    continue;
                }
                patterns.push(String::from_utf8_lossy(chunk).into_owned());
            }
        } else {
            for line in raw.split(|&b| b == b'\n') {
                let line = line.strip_suffix(b"\r").unwrap_or(line);
                if line.is_empty() {
                    continue;
                }
                let text = String::from_utf8_lossy(line);
                if text.starts_with('"') {
                    let unquoted = unquote_c_style(&text)?;
                    patterns.push(String::from_utf8_lossy(&unquoted).into_owned());
                } else {
                    patterns.push(text.into_owned());
                }
            }
        }
        Self::parse(opts, prefix, &patterns, flags)
    }

    /// True when no pattern is present (matches everything).
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// True when any item uses `:(attr:...)` magic.
    pub fn has_attrs(&self) -> bool {
        self.has_attrs
    }

    /// True when any item had a trailing `/` (`dir_only`), requiring `is_dir` awareness.
    pub fn has_dir_only(&self) -> bool {
        self.items.iter().any(|it| it.dir_only)
    }

    /// True when the caller supplied at least one pattern and every pattern was negative.
    pub fn is_all_negative(&self) -> bool {
        !self.items.is_empty() && !self.had_positive
    }

    /// Tests a repository-relative path without attribute evaluation.
    pub fn matches(&self, rel_path: &[u8], is_dir: bool) -> bool {
        self.matches_with_attrs(rel_path, is_dir, None)
    }

    /// Tests a repository-relative path with optional `.gitattributes` evaluation.
    pub fn matches_with_attrs(
        &self,
        rel_path: &[u8],
        is_dir: bool,
        attrs: Option<&AttributeStack>,
    ) -> bool {
        if self.items.is_empty() {
            return true;
        }
        let path = trim_slashes(rel_path);

        let included = self
            .items
            .iter()
            .any(|it| !it.exclude && cli_item_matches(it, path, is_dir, attrs));
        if !included {
            return false;
        }

        for it in &self.items {
            if it.exclude && cli_item_matches(it, path, is_dir, attrs) {
                return false;
            }
        }
        true
    }

    /// True when `rel_dir` could be an ancestor directory of a matching path.
    pub fn matches_prefix(&self, rel_dir: &[u8]) -> bool {
        if self.items.is_empty() {
            return true;
        }
        let dir = trim_slashes(rel_dir);
        if dir.is_empty() {
            return true;
        }
        self.items
            .iter()
            .any(|it| !it.exclude && cli_item_could_match_under_dir(it, dir))
    }

    /// Lowers this compiled [`CliPathspec`] into an [`rgit_refs_config::Pathspec`] suitable for
    /// library crates (`RevWalk`, `DiffOptions`, `StatusOptions`, `clean_paths`, `remove_paths`,
    /// `reset`, `stash`).
    ///
    /// Preserves:
    /// - Resolved per-item `:(glob)` / `:(literal)` precedence against `--noglob-pathspecs` /
    ///   `--glob-pathspecs` (`t6130.19`, `t6130.21`),
    /// - Literal-exact + wildmatch matching for bracket/escape patterns (`t6130.5`, `t6130.6`),
    /// - Implicit positive item for `AllNegativeScope::Cwd` vs `AllNegativeScope::Full` (`t6132`).
    pub fn to_lib_pathspec(&self) -> Result<Pathspec, CliError> {
        if self.items.is_empty() {
            return Ok(Pathspec::default());
        }
        let mut emitted: Vec<String> = Vec::with_capacity(self.items.len() * 2);
        for it in &self.items {
            let pat_str = String::from_utf8_lossy(&it.pattern);
            emitted.push(format_lib_item(
                &pat_str,
                it.literal,
                it.glob,
                it.icase,
                it.exclude,
            ));
            // For non-literal items containing `[` or `\`, emit a companion literal item so
            // library callers (like `RevWalk::set_pathspec`) also match literal filenames such
            // as `f[o][o]` alongside wildmatch hits like `foo` (`t6130.5`, `t6130.6`).
            if !it.literal && (pat_str.contains('[') || pat_str.contains('\\')) {
                emitted.push(format_lib_item(
                    &pat_str,
                    true,
                    false,
                    it.icase,
                    it.exclude,
                ));
            }
        }
        Pathspec::parse(&emitted, &PathspecOptions::default(), Path::new(""))
            .map_err(CliError::from)
    }
}

/// Convenience builder for library [`Pathspec`] using `AllNegativeScope::Full`.
pub fn build_lib_pathspec(
    opts: &GlobalOpts,
    prefix: &str,
    positional: &[String],
    from_file: Option<&Path>,
    file_nul: bool,
) -> Result<Pathspec, CliError> {
    let cli = CliPathspec::from_file_or_args(
        opts,
        prefix,
        positional,
        from_file,
        file_nul,
        CliPathspecFlags::prefer_full(),
    )?;
    cli.to_lib_pathspec()
}

/// Convenience builder for library [`Pathspec`] from raw `--pathspec-from-file` bytes.
pub fn build_lib_pathspec_from_bytes(
    opts: &GlobalOpts,
    prefix: &str,
    raw: &[u8],
    file_nul: bool,
) -> Result<Pathspec, CliError> {
    let cli = CliPathspec::from_bytes(
        opts,
        prefix,
        raw,
        file_nul,
        CliPathspecFlags::prefer_full(),
    )?;
    cli.to_lib_pathspec()
}

// ---------------------------------------------------------------------------
// Rev-vs-pathspec DWIM classification (`t6133`, `t1506`)
// ---------------------------------------------------------------------------

/// Returns `true` if `arg` contains an unescaped glob wildcard (`*`, `?`, `[`).
///
/// Mirrors upstream Git's `!no_wildcard(arg)` (`dir.c`): backslash-escaped characters
/// (such as `foo\bar` or `foo\*bar`) do NOT trigger the wildcard rule (`t1506`), whereas
/// `*.t`, `foo?bar`, `a[0-9]`, and `foo\\*bar` do.
pub fn has_unescaped_glob_wildcard(arg: &str) -> bool {
    let bytes = arg.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                i += 2;
            }
            b'*' | b'?' | b'[' => return true,
            _ => i += 1,
        }
    }
    false
}

/// Upstream `setup.c:check_filename`: returns `true` when `arg` resolves to an existing path in
/// the working tree (honoring `:/` top-relative prefix and `repo.prefix()`).
pub fn check_filename(repo: &Repo, arg: &str) -> bool {
    let Some(wt) = repo.paths().work_tree() else {
        return false;
    };
    if let Some(after_top) = arg.strip_prefix(":/") {
        if after_top.is_empty() {
            return true;
        }
        return wt.join(after_top).symlink_metadata().is_ok();
    }
    let candidate = if repo.prefix().is_empty() {
        wt.join(arg)
    } else {
        wt.join(repo.prefix()).join(arg)
    };
    candidate.symlink_metadata().is_ok()
}

/// Returns `true` when an argument that failed revision resolution before `--` should DWIM
/// into a pathspec (matching upstream Git's `setup.c:verify_filename` / `revision.c`).
///
/// Rules:
/// - Arguments starting with `^` or `-` never DWIM into pathspecs.
/// - Existing worktree files (relative to `repo.prefix()`, or repo root for `:/...`) DWIM.
/// - Unescaped glob wildcards (`*.t`, `:/*.t`) DWIM unless `--literal-pathspecs` is active.
/// - Explicit pathspec magic (`:(...)`, `:!`, `:^`) DWIMs unless `--literal-pathspecs` is active.
pub fn is_dwim_pathspec(repo: &Repo, opts: &GlobalOpts, arg: &str) -> bool {
    if arg.is_empty() || arg.starts_with('^') || arg.starts_with('-') {
        return false;
    }
    if check_filename(repo, arg) {
        return true;
    }
    let ps_opts = opts.effective_pathspec_options(None);
    if !ps_opts.literal {
        if arg.starts_with(":(") || arg.starts_with(":!") || arg.starts_with(":^") {
            return true;
        }
        let pattern_part = arg.strip_prefix(":/").unwrap_or(arg);
        if has_unescaped_glob_wildcard(pattern_part) {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Attribute stack loading for `:(attr:...)` pathspec evaluation (`t6135`)
// ---------------------------------------------------------------------------

/// Loads the repository's [`AttributeStack`] following upstream Git precedence:
/// 1. Global attributes (`core.attributesFile` / XDG default) — lowest precedence,
/// 2. `.gitattributes` files from root down to subdirectories (from worktree if present, with
///    fallback to `tree_id` or `index` for root `.gitattributes` when absent from worktree),
/// 3. `<common_dir>/info/attributes` — highest precedence.
pub fn load_repo_attributes_for_pathspec(
    repo: &Repo,
    index: Option<&Index>,
    tree_id: Option<&ObjectId>,
) -> Result<AttributeStack, CliError> {
    let mut stack = AttributeStack::new();
    let _ = stack.load_global(repo.config());

    let mut loaded_root = false;
    if let Some(wt) = repo.paths().work_tree() {
        let root_attr = wt.join(".gitattributes");
        if root_attr.is_file() {
            let _ = stack.add_file(Path::new(""), &root_attr);
            loaded_root = true;
        }
        // Load nested `.gitattributes` files in shallow-to-deep lexical order so deeper
        // directories override shallower ones.
        let mut nested: Vec<(usize, PathBuf, PathBuf)> = Vec::new();
        collect_nested_gitattributes(wt, Path::new(""), 0, &mut nested);
        nested.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, rel_dir, full_path) in nested {
            let _ = stack.add_file(&rel_dir, &full_path);
        }
    }

    if !loaded_root {
        if let Some(tid) = tree_id {
            if let Ok(Some(blob_id)) = lookup_tree_blob(repo.odb(), tid, b".gitattributes") {
                if let Ok(Some(obj)) = repo.odb().read(&blob_id) {
                    if obj.kind() == ObjectKind::Blob {
                        let text = String::from_utf8_lossy(obj.data());
                        stack.add_rules(Path::new(""), &text);
                        loaded_root = true;
                    }
                }
            }
        }
    }

    if !loaded_root {
        if let Some(idx) = index {
            if let Some(entry) = idx.get(b".gitattributes", 0) {
                if let Ok(Some(obj)) = repo.odb().read(entry.id()) {
                    if obj.kind() == ObjectKind::Blob {
                        let text = String::from_utf8_lossy(obj.data());
                        stack.add_rules(Path::new(""), &text);
                    }
                }
            }
        }
    }

    let _ = stack.add_info_attributes(repo.paths());
    Ok(stack)
}

fn collect_nested_gitattributes(
    wt: &Path,
    rel_dir: &Path,
    depth: usize,
    out: &mut Vec<(usize, PathBuf, PathBuf)>,
) {
    if depth > 32 {
        return;
    }
    let dir_path = if rel_dir.as_os_str().is_empty() {
        wt.to_path_buf()
    } else {
        wt.join(rel_dir)
    };
    let Ok(rd) = fs::read_dir(&dir_path) else {
        return;
    };
    for ent in rd.flatten() {
        let name = ent.file_name();
        if name == ".git" {
            continue;
        }
        let Ok(ft) = ent.file_type() else {
            continue;
        };
        if ft.is_dir() {
            let child_rel = rel_dir.join(&name);
            let attr_file = ent.path().join(".gitattributes");
            if attr_file.is_file() {
                out.push((depth + 1, child_rel.clone(), attr_file));
            }
            collect_nested_gitattributes(wt, &child_rel, depth + 1, out);
        }
    }
}

fn lookup_tree_blob(odb: &Odb, tree_id: &ObjectId, path: &[u8]) -> Result<Option<ObjectId>, CliError> {
    let mut cur_tree = *tree_id;
    let parts: Vec<&[u8]> = path.split(|&b| b == b'/').filter(|p| !p.is_empty()).collect();
    if parts.is_empty() {
        return Ok(None);
    }
    for (idx, part) in parts.iter().enumerate() {
        let Some(obj) = odb.read(&cur_tree)? else {
            return Ok(None);
        };
        if obj.kind() != ObjectKind::Tree {
            return Ok(None);
        }
        let tree = Tree::parse(obj.data())?;
        let Some(entry) = tree.entries().iter().find(|e| e.name() == *part) else {
            return Ok(None);
        };
        if idx + 1 == parts.len() {
            return Ok(if entry.mode() == FileMode::Tree {
                None
            } else {
                Some(*entry.id())
            });
        }
        if entry.mode() != FileMode::Tree {
            return Ok(None);
        }
        cur_tree = *entry.id();
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Internal compiler & matcher
// ---------------------------------------------------------------------------

fn format_lib_item(pat: &str, literal: bool, glob: bool, icase: bool, exclude: bool) -> String {
    let mut magic: Vec<&'static str> = Vec::with_capacity(4);
    magic.push("top");
    if literal {
        magic.push("literal");
    } else if glob {
        magic.push("glob");
    }
    if icase {
        magic.push("icase");
    }
    if exclude {
        magic.push("exclude");
    }
    format!(":({}){}", magic.join(","), pat)
}

fn compile_cli_item(
    raw: &str,
    opts: &PathspecOptions,
    prefix: &str,
    flags: CliPathspecFlags,
) -> Result<CliPathspecItem, CliError> {
    let mut item_literal = false;
    let mut item_glob = false;
    let mut item_icase = false;
    let mut item_exclude = false;
    let mut item_top = false;
    let mut attrs: Vec<AttrRequirement> = Vec::new();
    let mut seen_attr = false;

    let rest: &str = if opts.literal {
        // `--literal-pathspecs` disables all pathspec magic parsing (`t6130.13`).
        raw
    } else if let Some(after_colon) = raw.strip_prefix(':') {
        if let Some(after_paren) = after_colon.strip_prefix('(') {
            parse_long_magic(
                raw,
                after_paren,
                &mut item_top,
                &mut item_literal,
                &mut item_glob,
                &mut item_icase,
                &mut item_exclude,
                &mut seen_attr,
                &mut attrs,
            )?
        } else {
            // Short magic forms: any sequence of `/`, `!`, `^`, optionally terminated by `:`.
            let bytes = after_colon.as_bytes();
            let mut idx = 0usize;
            while idx < bytes.len() {
                match bytes[idx] {
                    b'/' => {
                        item_top = true;
                        idx += 1;
                    }
                    b'!' | b'^' => {
                        item_exclude = true;
                        idx += 1;
                    }
                    b':' => {
                        idx += 1;
                        break;
                    }
                    _ => break,
                }
            }
            if idx == 0 {
                raw
            } else {
                &after_colon[idx..]
            }
        }
    } else {
        raw
    };

    if item_literal && item_glob {
        return Err(CliError::fatal(format!(
            "global/per-item 'literal' and 'glob' are incompatible in '{}'",
            raw
        )));
    }

    if flags.disallow_attr && seen_attr {
        return Err(CliError::fatal(format!(
            "'{}': pathspec magic not supported by this command: 'attr'",
            raw
        )));
    }
    if flags.disallow_exclude && item_exclude {
        return Err(CliError::fatal(format!(
            "'{}': pathspec magic not supported by this command: 'exclude'",
            raw
        )));
    }
    if flags.disallow_icase && (item_icase || opts.icase) {
        return Err(CliError::fatal(format!(
            "'{}': pathspec magic not supported by this command: 'icase'",
            raw
        )));
    }

    // Per-item `:(glob)` overrides `--noglob-pathspecs`; per-item `:(literal)` overrides
    // `--glob-pathspecs` (`t6130.19`, `t6130.21`).
    let literal = if opts.literal {
        true
    } else if item_glob {
        false
    } else if item_literal {
        true
    } else {
        opts.noglob
    };
    let glob = if opts.literal || item_literal {
        false
    } else if item_glob {
        true
    } else {
        opts.glob
    };
    let icase = item_icase || opts.icase;

    // Apply cwd prefix unless `:(top)` / `:/` was given.
    let combined = if item_top || prefix.is_empty() {
        rest.to_string()
    } else if rest.is_empty() {
        prefix.to_string()
    } else {
        format!("{}/{}", prefix, rest)
    };

    let normalized = normalize_repo_rel_pattern(&combined, raw)?;
    let dir_only = combined.ends_with('/') && !normalized.is_empty();
    let pattern = normalized.as_bytes().to_vec();

    // Precompile a single-item positive wildmatch helper when needed.
    let wild_matcher = if !literal && !pattern.is_empty() {
        let single_pat = format_lib_item(&normalized, false, glob, icase, false);
        let ps = Pathspec::parse(&[single_pat], &PathspecOptions::default(), Path::new(""))
            .map_err(CliError::from)?;
        Some(ps)
    } else {
        None
    };

    Ok(CliPathspecItem {
        pattern,
        dir_only,
        literal,
        glob,
        icase,
        exclude: item_exclude,
        attrs,
        wild_matcher,
    })
}

#[allow(clippy::too_many_arguments)]
fn parse_long_magic<'a>(
    raw: &str,
    after_paren: &'a str,
    top: &mut bool,
    literal: &mut bool,
    glob: &mut bool,
    icase: &mut bool,
    exclude: &mut bool,
    seen_attr: &mut bool,
    attrs: &mut Vec<AttrRequirement>,
) -> Result<&'a str, CliError> {
    let bytes = after_paren.as_bytes();
    let mut i = 0usize;

    loop {
        if i >= bytes.len() {
            return Err(CliError::fatal(format!(
                "unclosed pathspec magic in '{}'",
                raw
            )));
        }
        if bytes[i] == b')' {
            return Ok(&after_paren[i + 1..]);
        }

        if after_paren[i..].starts_with("attr:") {
            if *seen_attr {
                return Err(CliError::fatal(
                    "Only one 'attr:' specification is allowed.",
                ));
            }
            *seen_attr = true;
            i += "attr:".len();
            let body_start = i;
            // Scan until unescaped `,` or `)` (`\,` stays inside attr value; `\` right before `)`
            // still closes the magic header so trailing-backslash error fires cleanly).
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    if i + 1 < bytes.len() && bytes[i + 1] != b')' {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                if bytes[i] == b',' || bytes[i] == b')' {
                    break;
                }
                i += 1;
            }
            if i >= bytes.len() {
                return Err(CliError::fatal(format!(
                    "unclosed pathspec magic in '{}'",
                    raw
                )));
            }
            let body = &after_paren[body_start..i];
            parse_attr_match(body, attrs)?;
            if bytes[i] == b',' {
                i += 1;
                continue;
            }
            if bytes[i] == b')' {
                return Ok(&after_paren[i + 1..]);
            }
            return Err(CliError::fatal(format!(
                "unclosed pathspec magic in '{}'",
                raw
            )));
        }

        let tok_start = i;
        while i < bytes.len() && bytes[i] != b',' && bytes[i] != b')' {
            i += 1;
        }
        if i >= bytes.len() {
            return Err(CliError::fatal(format!(
                "unclosed pathspec magic in '{}'",
                raw
            )));
        }
        let tok = &after_paren[tok_start..i];
        match tok {
            "top" => *top = true,
            "literal" => *literal = true,
            "glob" => *glob = true,
            "icase" => *icase = true,
            "exclude" => *exclude = true,
            "" => {}
            other => {
                return Err(CliError::fatal(format!(
                    "Invalid pathspec magic '{}' in '{}'",
                    other, raw
                )));
            }
        }
        if bytes[i] == b',' {
            i += 1;
        } else if bytes[i] == b')' {
            return Ok(&after_paren[i + 1..]);
        }
    }
}

/// Parses and validates the body of `:(attr:<body>)` matching upstream `pathspec.c:parse_attr_match`.
fn parse_attr_match(body: &str, out: &mut Vec<AttrRequirement>) -> Result<(), CliError> {
    let before_len = out.len();
    for tok in body.split(' ') {
        if tok.is_empty() {
            continue;
        }
        if let Some(name) = tok.strip_prefix('!') {
            if !is_valid_attr_name(name) {
                return Err(CliError::fatal(format!(
                    "invalid attribute name '{}' in pathspec",
                    name
                )));
            }
            out.push(AttrRequirement {
                name: name.to_string(),
                expected: AttrExpected::Unspecified,
            });
        } else if let Some(name) = tok.strip_prefix('-') {
            if !is_valid_attr_name(name) {
                return Err(CliError::fatal(format!(
                    "invalid attribute name '{}' in pathspec",
                    name
                )));
            }
            out.push(AttrRequirement {
                name: name.to_string(),
                expected: AttrExpected::Unset,
            });
        } else if let Some((name, raw_val)) = tok.split_once('=') {
            if !is_valid_attr_name(name) {
                return Err(CliError::fatal(format!(
                    "invalid attribute name '{}' in pathspec",
                    name
                )));
            }
            let val = attr_value_unescape(raw_val)?;
            out.push(AttrRequirement {
                name: name.to_string(),
                expected: AttrExpected::Value(val),
            });
        } else {
            if !is_valid_attr_name(tok) {
                return Err(CliError::fatal(format!(
                    "invalid attribute name '{}' in pathspec",
                    tok
                )));
            }
            out.push(AttrRequirement {
                name: tok.to_string(),
                expected: AttrExpected::Set,
            });
        }
    }
    if out.len() == before_len {
        return Err(CliError::fatal(
            "Invalid pathspec magic 'attr:' (empty attribute specification)",
        ));
    }
    Ok(())
}

/// Upstream `attr.c:attr_name_valid`: ASCII alphanumeric, `-`, `_`, `.`, and not starting with `-`.
fn is_valid_attr_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes[0] == b'-' {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Upstream `pathspec.c:attr_value_unescape` + `invalid_value_char`.
fn attr_value_unescape(raw: &str) -> Result<String, CliError> {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let mut ch = bytes[i];
        if ch == b'\\' {
            if i + 1 >= bytes.len() {
                return Err(CliError::fatal(
                    "Escape character '\\' not allowed as last character in attr value",
                ));
            }
            i += 1;
            ch = bytes[i];
        }
        if !(ch.is_ascii_alphanumeric() || matches!(ch, b',' | b'-' | b'_')) {
            return Err(CliError::fatal(format!(
                "cannot use '{}' for value matching",
                ch as char
            )));
        }
        out.push(ch as char);
        i += 1;
    }
    Ok(out)
}

fn normalize_prefix_str(s: &str) -> String {
    let slash = s.replace('\\', "/");
    let trimmed = slash.trim_matches('/');
    if trimmed.is_empty() || trimmed == "." {
        String::new()
    } else {
        trimmed.to_string()
    }
}

fn normalize_repo_rel_pattern(pat: &str, original: &str) -> Result<String, CliError> {
    let mut parts: Vec<&str> = Vec::new();
    for comp in pat.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(CliError::fatal(format!(
                        "'{}' is outside repository",
                        original
                    )));
                }
            }
            other => parts.push(other),
        }
    }
    Ok(parts.join("/"))
}

fn trim_slashes(mut s: &[u8]) -> &[u8] {
    while s.first() == Some(&b'/') {
        s = &s[1..];
    }
    while s.last() == Some(&b'/') {
        s = &s[..s.len() - 1];
    }
    s
}

fn eq_bytes(a: &[u8], b: &[u8], icase: bool) -> bool {
    if a.len() != b.len() {
        return false;
    }
    if icase {
        a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_ascii_lowercase() == y.to_ascii_lowercase())
    } else {
        a == b
    }
}

fn starts_with_bytes(haystack: &[u8], needle: &[u8], icase: bool) -> bool {
    if haystack.len() < needle.len() {
        return false;
    }
    eq_bytes(&haystack[..needle.len()], needle, icase)
}

fn cli_item_matches(
    item: &CliPathspecItem,
    path: &[u8],
    is_dir: bool,
    attrs: Option<&AttributeStack>,
) -> bool {
    if !item.attrs.is_empty() {
        let Some(stack) = attrs else {
            return false;
        };
        for req in &item.attrs {
            let actual = stack.get(path, &req.name);
            let ok = match (&req.expected, actual) {
                (AttrExpected::Set, AttributeValue::Set) => true,
                (AttrExpected::Unset, AttributeValue::Unset) => true,
                (AttrExpected::Unspecified, AttributeValue::Unspecified) => true,
                (AttrExpected::Value(exp), AttributeValue::Value(got)) => exp == &got,
                _ => false,
            };
            if !ok {
                return false;
            }
        }
    }

    let pat = item.pattern.as_slice();
    if pat.is_empty() {
        return true;
    }

    // Literal exact / directory-prefix check FIRST even for non-literal items (`t6130.5`, `t6130.6`).
    if eq_bytes(path, pat, item.icase) {
        return !item.dir_only || is_dir;
    }
    if path.len() > pat.len()
        && starts_with_bytes(path, pat, item.icase)
        && path[pat.len()] == b'/'
    {
        return true;
    }
    if item.literal {
        return false;
    }

    match &item.wild_matcher {
        Some(wm) => {
            if !item.dir_only {
                wm.matches(path, is_dir)
            } else {
                if is_dir && wm.matches(path, true) {
                    return true;
                }
                // A trailing-slash wildcard (e.g. `path*/`) matches files strictly beneath a
                // matching ancestor directory, never a non-directory leaf with the exact match.
                let mut cur = path;
                while let Some(pos) = cur.iter().rposition(|&b| b == b'/') {
                    cur = &cur[..pos];
                    if wm.matches(cur, true) {
                        return true;
                    }
                }
                false
            }
        }
        None => false,
    }
}

fn cli_item_could_match_under_dir(item: &CliPathspecItem, dir: &[u8]) -> bool {
    let pat = item.pattern.as_slice();
    if pat.is_empty() {
        return true;
    }
    if eq_bytes(dir, pat, item.icase)
        || (dir.len() > pat.len()
            && starts_with_bytes(dir, pat, item.icase)
            && dir[pat.len()] == b'/')
        || (pat.len() > dir.len()
            && starts_with_bytes(pat, dir, item.icase)
            && pat[dir.len()] == b'/')
    {
        return true;
    }
    if item.literal {
        return false;
    }
    match &item.wild_matcher {
        Some(wm) => wm.matches_prefix(dir),
        None => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_and_noglob_per_item_override() {
        let mut noglob = GlobalOpts::default();
        noglob.noglob_pathspecs = true;

        // `**/bar` with --noglob-pathspecs does not match `xxx/bar`.
        let ps_lit = CliPathspec::parse(
            &noglob,
            "",
            &["**/bar".to_string()],
            CliPathspecFlags::prefer_full(),
        )
        .unwrap();
        assert!(!ps_lit.matches(b"xxx/bar", false));
        assert!(!ps_lit.to_lib_pathspec().unwrap().matches(b"xxx/bar", false));

        // `:(glob)**/bar` overrides `--noglob-pathspecs` (`t6130.19`).
        let ps_glob = CliPathspec::parse(
            &noglob,
            "",
            &[":(glob)**/bar".to_string()],
            CliPathspecFlags::prefer_full(),
        )
        .unwrap();
        assert!(ps_glob.matches(b"xxx/bar", false));
        assert!(ps_glob.matches(b"bar", false));
        let lib_glob = ps_glob.to_lib_pathspec().unwrap();
        assert!(lib_glob.matches(b"xxx/bar", false));
        assert!(lib_glob.matches(b"bar", false));

        // `:(literal)**/bar` overrides `--glob-pathspecs` (`t6130.21`).
        let mut glob_opts = GlobalOpts::default();
        glob_opts.glob_pathspecs = true;
        let ps_lit_ov = CliPathspec::parse(
            &glob_opts,
            "",
            &[":(literal)**/bar".to_string()],
            CliPathspecFlags::prefer_full(),
        )
        .unwrap();
        assert!(!ps_lit_ov.matches(b"xxx/bar", false));
        assert!(!ps_lit_ov.to_lib_pathspec().unwrap().matches(b"xxx/bar", false));
    }

    #[test]
    fn bracket_pathspec_matches_both_glob_and_literal() {
        let opts = GlobalOpts::default();
        for pat in ["f[o][o]", ":(glob)f[o][o]"] {
            let ps = CliPathspec::parse(
                &opts,
                "",
                &[pat.to_string()],
                CliPathspecFlags::prefer_full(),
            )
            .unwrap();
            assert!(ps.matches(b"foo", false));
            assert!(ps.matches(b"f[o][o]", false));
            let lib = ps.to_lib_pathspec().unwrap();
            assert!(lib.matches(b"foo", false));
            assert!(lib.matches(b"f[o][o]", false));
        }

        // Literal mode matches ONLY literal `f[o][o]`.
        let lit = CliPathspec::parse(
            &opts,
            "",
            &[":(literal)f[o][o]".to_string()],
            CliPathspecFlags::prefer_full(),
        )
        .unwrap();
        assert!(!lit.matches(b"foo", false));
        assert!(lit.matches(b"f[o][o]", false));
    }

    #[test]
    fn all_negative_cwd_vs_full_scope() {
        let opts = GlobalOpts::default();
        let cwd_ps = CliPathspec::parse(
            &opts,
            "sub/",
            &[":!sub/".to_string()],
            CliPathspecFlags::prefer_cwd(),
        )
        .unwrap();
        assert!(!cwd_ps.matches(b"file", false));
        assert!(cwd_ps.matches(b"sub/file", false));
        assert!(!cwd_ps.matches(b"sub/sub/file", false));
        assert!(!cwd_ps.matches(b"sub2/file", false));

        let cwd_lib = cwd_ps.to_lib_pathspec().unwrap();
        assert!(!cwd_lib.matches(b"file", false));
        assert!(cwd_lib.matches(b"sub/file", false));
        assert!(!cwd_lib.matches(b"sub/sub/file", false));
        assert!(!cwd_lib.matches(b"sub2/file", false));

        let full_ps = CliPathspec::parse(
            &opts,
            "sub/",
            &[":!sub/".to_string()],
            CliPathspecFlags::prefer_full(),
        )
        .unwrap();
        assert!(full_ps.matches(b"file", false));
        assert!(full_ps.matches(b"sub/file", false));
        assert!(!full_ps.matches(b"sub/sub/file", false));
        assert!(full_ps.matches(b"sub2/file", false));
    }

    #[test]
    fn attr_magic_validation_and_escaping() {
        let opts = GlobalOpts::default();
        let flags = CliPathspecFlags::prefer_cwd();

        // Empty attr fails.
        assert!(CliPathspec::parse(&opts, "", &[":(attr:)".into()], flags).is_err());

        // Multiple attr specifiers in one item fail with "Only one".
        let err = CliPathspec::parse(&opts, "", &[":(attr:labelB,attr:labelC)".into()], flags)
            .unwrap_err();
        assert!(err.message.contains("Only one"));

        // Invalid label name fails.
        assert!(CliPathspec::parse(&opts, "", &[":(attr:☺)".into()], flags).is_err());

        // Wrong magic `-label=foo` and `!label=foo` fail.
        assert!(CliPathspec::parse(&opts, "", &[":(attr:-label=foo)".into()], flags).is_err());
        assert!(CliPathspec::parse(&opts, "", &[":(attr:!label=foo)".into()], flags).is_err());

        // Trailing backslash fails with upstream message.
        let err_trail =
            CliPathspec::parse(&opts, "", &[r":(attr:label=foo\ labelA=bar)".into()], flags)
                .unwrap_err();
        assert!(err_trail
            .message
            .contains("not allowed as last character in attr value"));

        // Backslash as value fails with upstream message.
        let err_bs =
            CliPathspec::parse(&opts, "", &[r":(attr:label=f\\oo)".into()], flags).unwrap_err();
        assert!(err_bs.message.contains("for value matching"));

        // Disallowed command fails with "magic not supported".
        let no_attr = CliPathspecFlags {
            disallow_attr: true,
            ..Default::default()
        };
        let err_dis =
            CliPathspec::parse(&opts, "", &[":(attr:labelB)".into()], no_attr).unwrap_err();
        assert!(err_dis.message.contains("magic not supported"));

        // Escaped comma list matches AttributeStack cleanly.
        let mut stack = AttributeStack::new();
        stack.add_rules(Path::new(""), "* whitespace=indent,trail,space\n");
        let ps = CliPathspec::parse(
            &opts,
            "",
            &[r":(attr:whitespace=indent\,trail\,space)".into()],
            flags,
        )
        .unwrap();
        assert!(ps.has_attrs());
        assert!(ps.matches_with_attrs(b"fileA", false, Some(&stack)));
    }

    #[test]
    fn literal_pathspecs_disables_magic_and_rejects_conflicts() {
        let mut lit_opts = GlobalOpts::default();
        lit_opts.literal_pathspecs = true;

        // `--literal-pathspecs` disables `:(literal)` parsing (`t6130.13`).
        let ps = CliPathspec::parse(
            &lit_opts,
            "",
            &[":(literal)foo".to_string()],
            CliPathspecFlags::prefer_full(),
        )
        .unwrap();
        assert!(!ps.matches(b"foo", false));
        assert!(ps.matches(b":(literal)foo", false));
        let lib = ps.to_lib_pathspec().unwrap();
        assert!(!lib.matches(b"foo", false));
        assert!(lib.matches(b":(literal)foo", false));

        // Same-item `:(literal,glob)` is rejected.
        let default_opts = GlobalOpts::default();
        assert!(CliPathspec::parse(
            &default_opts,
            "",
            &[":(literal,glob)foo".to_string()],
            CliPathspecFlags::prefer_full(),
        )
        .is_err());

        // Conflicting global flags are rejected.
        let mut conflict = GlobalOpts::default();
        conflict.glob_pathspecs = true;
        conflict.noglob_pathspecs = true;
        assert!(CliPathspec::parse(
            &conflict,
            "",
            &["foo".to_string()],
            CliPathspecFlags::prefer_full(),
        )
        .is_err());
    }

    #[test]
    fn wildcard_detection_matches_git_no_wildcard() {
        assert!(has_unescaped_glob_wildcard("*.t"));
        assert!(has_unescaped_glob_wildcard("foo?bar"));
        assert!(has_unescaped_glob_wildcard("a[0-9]"));
        assert!(!has_unescaped_glob_wildcard(r"foo\bar"));
        assert!(!has_unescaped_glob_wildcard(r"foo\*bar"));
        assert!(has_unescaped_glob_wildcard(r"foo\\*bar"));
    }

    #[test]
    fn dwim_pathspec_classifies_files_wildcards_magic_and_exclusions() {
        let dir = std::env::temp_dir().join(format!(
            "rgit-pathspec-dwim-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sub = dir.join("subdir");
        fs::create_dir_all(&sub).unwrap();
        fs::write(dir.join("root.txt"), b"root\n").unwrap();
        fs::write(sub.join("nested.txt"), b"nested\n").unwrap();

        let opts = GlobalOpts::default();
        crate::cmd::setup::run(&opts, "init", &[dir.to_string_lossy().into_owned()]).unwrap();
        let repo = Repo::open_at(&opts, &sub).unwrap();

        // Existing files (relative to cwd and top-relative `:/...`) DWIM.
        assert!(check_filename(&repo, "nested.txt"));
        assert!(check_filename(&repo, ":/root.txt"));
        assert!(!check_filename(&repo, "missing.txt"));
        assert!(is_dwim_pathspec(&repo, &opts, "nested.txt"));
        assert!(is_dwim_pathspec(&repo, &opts, ":/root.txt"));

        // Wildcards and explicit pathspec magic DWIM (including `:/*.t` from subdir).
        assert!(is_dwim_pathspec(&repo, &opts, "*.t"));
        assert!(is_dwim_pathspec(&repo, &opts, ":/*.t"));
        assert!(is_dwim_pathspec(&repo, &opts, ":(glob)*.rs"));
        assert!(is_dwim_pathspec(&repo, &opts, ":!ignored"));
        assert!(is_dwim_pathspec(&repo, &opts, ":^ignored"));

        // Exclusions, flags, empty, and nonexistent non-wildcards do not DWIM.
        assert!(!is_dwim_pathspec(&repo, &opts, ""));
        assert!(!is_dwim_pathspec(&repo, &opts, "^HEAD"));
        assert!(!is_dwim_pathspec(&repo, &opts, "-n"));
        assert!(!is_dwim_pathspec(&repo, &opts, "nonexistent"));
        assert!(!is_dwim_pathspec(&repo, &opts, r"foo\*bar"));

        // `--literal-pathspecs` disables wildcard and magic DWIM, keeping existing files.
        let mut lit_opts = opts.clone();
        lit_opts.literal_pathspecs = true;
        assert!(!is_dwim_pathspec(&repo, &lit_opts, "*.t"));
        assert!(!is_dwim_pathspec(&repo, &lit_opts, ":(glob)*.rs"));
        assert!(is_dwim_pathspec(&repo, &lit_opts, "nested.txt"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn trailing_slash_dir_only_distinguishes_files_from_dirs_and_gitlinks() {
        let opts = GlobalOpts::default();
        let ps = CliPathspec::parse(
            &opts,
            "",
            &["file0/".to_string()],
            CliPathspecFlags::prefer_full(),
        )
        .unwrap();
        assert!(ps.has_dir_only());
        // Regular file `file0` must NOT match `file0/` (`t4010.7`).
        assert!(!ps.matches(b"file0", false));
        // Directory or gitlink (`160000`) `file0` DOES match `file0/` (`t4010.15`, `t4010.17`).
        assert!(ps.matches(b"file0", true));
        // Files strictly beneath `file0/` DO match `file0/` (`t4010.4`).
        assert!(ps.matches(b"file0/child", false));

        // Wildcard with trailing slash matches dirs and descendants, not regular files.
        let ps_w = CliPathspec::parse(
            &opts,
            "",
            &["path*/".to_string()],
            CliPathspecFlags::prefer_full(),
        )
        .unwrap();
        assert!(ps_w.has_dir_only());
        assert!(!ps_w.matches(b"path1", false));
        assert!(ps_w.matches(b"path1", true));
        assert!(ps_w.matches(b"path1/file1", false));
    }
}
