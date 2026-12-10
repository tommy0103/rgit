//! Persistent sequencer/rebase state store (`.git/sequencer/`, `.git/rebase-merge/`,
//! `.git/rebase-apply/`) and atomic root `.git/` pseudoref helpers (`ORIG_HEAD`,
//! `CHERRY_PICK_HEAD`, `REVERT_HEAD`, `MERGE_MSG`, `AUTO_MERGE`).
//!
//! Hidden invariants:
//! - Every state file write goes through `rgit_refs_config::LockFile` (`O_CREAT | O_EXCL` ->
//!   flush + fsync -> atomic rename), so crashed or concurrent runs never observe torn files.
//! - On-disk layouts match Git 2.39.5 byte-for-byte:
//!   - `.git/sequencer/opts` uses gitconfig `[options]` syntax parsed by `Config::parse`.
//!   - `.git/rebase-merge/author-script` uses POSIX single-quote escaping (`'` -> `'\''`).
//!   - `.git/rebase-merge/update-refs` uses Git 2.39.5 3-line records
//!     (`<refname>\n<old-oid>\n<new-oid>\n`).
//!   - `.git/rebase-merge/rewritten-list` uses `<old-oid> <new-oid>\n` lines.
//! - `clear_operation_pseudorefs` removes `CHERRY_PICK_HEAD`, `REVERT_HEAD`, `MERGE_MSG`,
//!   and `AUTO_MERGE` while preserving `ORIG_HEAD` (matching Git 2.39.5).

use crate::error::{Error, Result};
use crate::sequencer::todo::{format_todo, format_todo_item, parse_todo, TodoItem};
use rgit_object::{ObjectId, Signature, Timestamp};
use rgit_refs_config::{Config, LockFile};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Which on-disk sequencer/rebase state directory is active in `.git/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequencerKind {
    /// Multi-commit `cherry-pick` or `revert` under `.git/sequencer/`.
    Sequencer,
    /// Merge / interactive `rebase` under `.git/rebase-merge/`.
    RebaseMerge,
    /// Apply-backend `rebase` (`git rebase --apply` / `git am`) under `.git/rebase-apply/`.
    RebaseApply,
}

/// Detects the active sequencer/rebase state kind in `git_dir`, if any.
///
/// Precedence matches Git 2.39.5: `rebase-merge` > `rebase-apply` > `sequencer`.
pub fn detect_state_kind(git_dir: &Path) -> Option<SequencerKind> {
    if RebaseMergeState::exists(git_dir) {
        Some(SequencerKind::RebaseMerge)
    } else if RebaseApplyState::exists(git_dir) {
        Some(SequencerKind::RebaseApply)
    } else if SequencerState::exists(git_dir) {
        Some(SequencerKind::Sequencer)
    } else {
        None
    }
}

/// Returns the active state directory path in `git_dir`, if any.
pub fn detect_state_dir(git_dir: &Path) -> Option<PathBuf> {
    match detect_state_kind(git_dir)? {
        SequencerKind::RebaseMerge => Some(RebaseMergeState::dir(git_dir)),
        SequencerKind::RebaseApply => Some(RebaseApplyState::dir(git_dir)),
        SequencerKind::Sequencer => Some(SequencerState::dir(git_dir)),
    }
}

// ===========================================================================
// Low-level atomic file & OID helpers
// ===========================================================================

/// Writes `bytes` atomically to `path` via `LockFile` (`<path>.lock` -> fsync -> rename).
pub fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut lock = LockFile::acquire(path)?;
    lock.write_all(bytes)?;
    lock.commit()?;
    Ok(())
}

/// Writes a 40-hex OID followed by `\n` atomically to `path`.
pub fn write_oid_file(path: &Path, oid: &ObjectId) -> Result<()> {
    let mut buf = oid.to_hex();
    buf.push('\n');
    write_file_atomic(path, buf.as_bytes())
}

/// Reads a 40-hex OID file from `path`, returning `Ok(None)` if the file does not exist.
pub fn read_oid_file(path: &Path) -> Result<Option<ObjectId>> {
    let text = match read_optional_string(path)? {
        Some(t) => t,
        None => return Ok(None),
    };
    let trimmed = text.trim();
    let oid = ObjectId::from_hex(trimmed).map_err(|e| {
        Error::Refused(format!(
            "corrupt object id in '{}': {}",
            path.display(),
            e
        ))
    })?;
    Ok(Some(oid))
}

/// Reads `path` as UTF-8 text if it exists, returning `Ok(None)` on `NotFound`.
pub fn read_optional_string(path: &Path) -> Result<Option<String>> {
    match fs::read_to_string(path) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(Error::Io(e)),
    }
}

/// Removes `path` if it exists, ignoring `NotFound`. Returns `true` if a file was removed.
pub fn remove_file_if_exists(path: &Path) -> Result<bool> {
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(Error::Io(e)),
    }
}

/// Recursively removes directory `path` if it exists, ignoring `NotFound`. Returns `true` if removed.
pub fn remove_dir_if_exists(path: &Path) -> Result<bool> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(Error::Io(e)),
    }
}

// ===========================================================================
// Root `.git/` pseudoref & state-file helpers
// ===========================================================================

/// Atomically writes a root `.git/<name>` pseudoref (40-hex OID + `\n`).
pub fn write_pseudoref(git_dir: &Path, name: &str, oid: &ObjectId) -> Result<()> {
    write_oid_file(&git_dir.join(name), oid)
}

/// Reads a root `.git/<name>` pseudoref, returning `Ok(None)` if absent.
pub fn read_pseudoref(git_dir: &Path, name: &str) -> Result<Option<ObjectId>> {
    read_oid_file(&git_dir.join(name))
}

/// Removes `.git/<name>` if it exists.
pub fn remove_pseudoref(git_dir: &Path, name: &str) -> Result<bool> {
    remove_file_if_exists(&git_dir.join(name))
}

/// Atomically writes `.git/ORIG_HEAD`.
pub fn write_orig_head(git_dir: &Path, oid: &ObjectId) -> Result<()> {
    write_pseudoref(git_dir, "ORIG_HEAD", oid)
}

/// Reads `.git/ORIG_HEAD`.
pub fn read_orig_head(git_dir: &Path) -> Result<Option<ObjectId>> {
    read_pseudoref(git_dir, "ORIG_HEAD")
}

/// Removes `.git/ORIG_HEAD` if present.
pub fn remove_orig_head(git_dir: &Path) -> Result<bool> {
    remove_pseudoref(git_dir, "ORIG_HEAD")
}

/// Atomically writes `.git/CHERRY_PICK_HEAD`.
pub fn write_cherry_pick_head(git_dir: &Path, oid: &ObjectId) -> Result<()> {
    write_pseudoref(git_dir, "CHERRY_PICK_HEAD", oid)
}

/// Reads `.git/CHERRY_PICK_HEAD`.
pub fn read_cherry_pick_head(git_dir: &Path) -> Result<Option<ObjectId>> {
    read_pseudoref(git_dir, "CHERRY_PICK_HEAD")
}

/// Removes `.git/CHERRY_PICK_HEAD` if present.
pub fn remove_cherry_pick_head(git_dir: &Path) -> Result<bool> {
    remove_pseudoref(git_dir, "CHERRY_PICK_HEAD")
}

/// Atomically writes `.git/REVERT_HEAD`.
pub fn write_revert_head(git_dir: &Path, oid: &ObjectId) -> Result<()> {
    write_pseudoref(git_dir, "REVERT_HEAD", oid)
}

/// Reads `.git/REVERT_HEAD`.
pub fn read_revert_head(git_dir: &Path) -> Result<Option<ObjectId>> {
    read_pseudoref(git_dir, "REVERT_HEAD")
}

/// Removes `.git/REVERT_HEAD` if present.
pub fn remove_revert_head(git_dir: &Path) -> Result<bool> {
    remove_pseudoref(git_dir, "REVERT_HEAD")
}

/// Atomically writes `.git/AUTO_MERGE` (tree OID of the conflicted merge result).
pub fn write_auto_merge(git_dir: &Path, tree_oid: &ObjectId) -> Result<()> {
    write_pseudoref(git_dir, "AUTO_MERGE", tree_oid)
}

/// Reads `.git/AUTO_MERGE`.
pub fn read_auto_merge(git_dir: &Path) -> Result<Option<ObjectId>> {
    read_pseudoref(git_dir, "AUTO_MERGE")
}

/// Removes `.git/AUTO_MERGE` if present.
pub fn remove_auto_merge(git_dir: &Path) -> Result<bool> {
    remove_pseudoref(git_dir, "AUTO_MERGE")
}

/// Atomically writes `.git/MERGE_MSG`.
pub fn write_merge_msg(git_dir: &Path, message: &str) -> Result<()> {
    write_file_atomic(&git_dir.join("MERGE_MSG"), message.as_bytes())
}

/// Reads `.git/MERGE_MSG`, returning `Ok(None)` if absent.
pub fn read_merge_msg(git_dir: &Path) -> Result<Option<String>> {
    read_optional_string(&git_dir.join("MERGE_MSG"))
}

/// Removes `.git/MERGE_MSG` if present.
pub fn remove_merge_msg(git_dir: &Path) -> Result<bool> {
    remove_file_if_exists(&git_dir.join("MERGE_MSG"))
}

/// Formats a `MERGE_MSG` payload with an optional Git 2.39.5 `# Conflicts:\n#\t<path>\n` footer.
pub fn format_conflict_merge_msg<S: AsRef<str>>(message: &str, conflict_paths: &[S]) -> String {
    let mut out = message.to_string();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    if !conflict_paths.is_empty() {
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        out.push_str("# Conflicts:\n");
        let mut sorted: Vec<&str> = conflict_paths.iter().map(AsRef::as_ref).collect();
        sorted.sort();
        sorted.dedup();
        for path in sorted {
            out.push_str("#\t");
            out.push_str(path);
            out.push('\n');
        }
    }
    out
}

/// Strips comment lines (starting with `comment_char`) and surrounding blank lines from a commit
/// message (e.g. cleaning `MERGE_MSG` on `--continue`), preserving a single trailing `\n` when
/// non-empty.
///
/// Matches Git's `strbuf_stripspace`: runs of blank lines collapse to a single blank paragraph
/// separator, which is required for Git-exact squash-chain messages where the comment headers
/// contribute extra blank lines between segments.
pub fn strip_merge_msg_comments(message: &str, comment_char: char) -> String {
    let mut kept: Vec<&str> = Vec::new();
    for line in message.lines() {
        if line.starts_with(comment_char) {
            continue;
        }
        if line.trim().is_empty() {
            if kept.is_empty() || kept.last().is_some_and(|l| l.trim().is_empty()) {
                continue;
            }
            kept.push("");
        } else {
            kept.push(line);
        }
    }
    while kept.last().is_some_and(|l| l.trim().is_empty()) {
        kept.pop();
    }
    if kept.is_empty() {
        String::new()
    } else {
        let mut out = kept.join("\n");
        out.push('\n');
        out
    }
}

/// Removes transient sequencer/cherry-pick/revert pseudorefs (`CHERRY_PICK_HEAD`, `REVERT_HEAD`,
/// `MERGE_MSG`, `AUTO_MERGE`) while preserving `ORIG_HEAD`.
pub fn clear_operation_pseudorefs(git_dir: &Path) -> Result<()> {
    for name in ["CHERRY_PICK_HEAD", "REVERT_HEAD", "MERGE_MSG", "AUTO_MERGE"] {
        remove_file_if_exists(&git_dir.join(name))?;
    }
    Ok(())
}

// ===========================================================================
// `.git/sequencer/` persistent state & `SequencerOpts`
// ===========================================================================

/// Typed representation of `.git/sequencer/opts` (gitconfig `[options]` section).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SequencerOpts {
    /// `-n` / `--no-commit` (`options.no-commit`).
    pub no_commit: bool,
    /// `-s` / `--signoff` (`options.signoff`).
    pub signoff: bool,
    /// `-x` (`options.record-origin`).
    pub record_origin: bool,
    /// `-m <parent>` (`options.mainline`, 1-based).
    pub mainline: Option<usize>,
    /// `--allow-empty` (`options.allow-empty`).
    pub allow_empty: bool,
    /// `--allow-empty-message` (`options.allow-empty-message`).
    pub allow_empty_message: bool,
    /// `--keep-redundant-commits` (`options.keep-redundant-commits`).
    pub keep_redundant_commits: bool,
    /// `-e` / `--edit` (`options.edit`).
    pub edit: Option<bool>,
    /// `--ff` (`options.ff`).
    pub fast_forward: bool,
    /// `--strategy=<name>` (`options.strategy`).
    pub strategy: Option<String>,
    /// `-X <opt>` / `--strategy-option=<opt>` (`options.strategy-option`, multi-valued).
    pub strategy_options: Vec<String>,
}

impl SequencerOpts {
    /// Returns `true` when every option is at its default/unset value.
    pub fn is_empty(&self) -> bool {
        !self.no_commit
            && !self.signoff
            && !self.record_origin
            && self.mainline.is_none()
            && !self.allow_empty
            && !self.allow_empty_message
            && !self.keep_redundant_commits
            && self.edit.is_none()
            && !self.fast_forward
            && self.strategy.is_none()
            && self.strategy_options.is_empty()
    }

    /// Formats options in Git 2.39.5 `.git/sequencer/opts` `[options]` gitconfig syntax.
    pub fn format(&self) -> String {
        if self.is_empty() {
            return String::new();
        }
        let mut out = String::from("[options]\n");
        if self.no_commit {
            out.push_str("\tno-commit = true\n");
        }
        if let Some(edit) = self.edit {
            out.push_str(&format!("\tedit = {}\n", if edit { "true" } else { "false" }));
        }
        if self.allow_empty {
            out.push_str("\tallow-empty = true\n");
        }
        if self.allow_empty_message {
            out.push_str("\tallow-empty-message = true\n");
        }
        if self.keep_redundant_commits {
            out.push_str("\tkeep-redundant-commits = true\n");
        }
        if self.signoff {
            out.push_str("\tsignoff = true\n");
        }
        if self.record_origin {
            out.push_str("\trecord-origin = true\n");
        }
        if self.fast_forward {
            out.push_str("\tff = true\n");
        }
        if let Some(mainline) = self.mainline {
            out.push_str(&format!("\tmainline = {}\n", mainline));
        }
        if let Some(ref strategy) = self.strategy {
            out.push_str(&format!("\tstrategy = {}\n", format_gitconfig_value(strategy)));
        }
        for opt in &self.strategy_options {
            out.push_str(&format!(
                "\tstrategy-option = {}\n",
                format_gitconfig_value(opt)
            ));
        }
        out
    }

    /// Parses `.git/sequencer/opts` using `rgit_refs_config::Config::parse`.
    pub fn parse(text: &str) -> Result<Self> {
        if text.trim().is_empty() {
            return Ok(SequencerOpts::default());
        }
        let cfg = Config::parse(text)?;
        let mut opts = SequencerOpts::default();

        if let Some(res) = cfg.get_bool("options.no-commit") {
            opts.no_commit = res?;
        }
        if let Some(res) = cfg.get_bool("options.signoff") {
            opts.signoff = res?;
        }
        if let Some(res) = cfg.get_bool("options.record-origin") {
            opts.record_origin = res?;
        }
        if let Some(res) = cfg.get_bool("options.allow-empty") {
            opts.allow_empty = res?;
        }
        if let Some(res) = cfg.get_bool("options.allow-empty-message") {
            opts.allow_empty_message = res?;
        }
        if let Some(res) = cfg.get_bool("options.keep-redundant-commits") {
            opts.keep_redundant_commits = res?;
        }
        if let Some(res) = cfg.get_bool("options.edit") {
            opts.edit = Some(res?);
        }
        if let Some(res) = cfg.get_bool("options.ff") {
            opts.fast_forward = res?;
        }
        if let Some(res) = cfg.get_int("options.mainline") {
            let val = res?;
            if val <= 0 {
                return Err(Error::Refused(format!(
                    "invalid options.mainline value '{}' in sequencer/opts",
                    val
                )));
            }
            opts.mainline = Some(val as usize);
        }
        opts.strategy = cfg.get("options.strategy");
        opts.strategy_options = cfg.get_all("options.strategy-option");

        Ok(opts)
    }
}

/// Complete persistent state under `.git/sequencer/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequencerState {
    /// Original `HEAD` before the multi-commit operation started (`.git/sequencer/head`).
    pub head: ObjectId,
    /// `HEAD` after the last commit made by the sequencer (`.git/sequencer/abort-safety`).
    pub abort_safety: Option<ObjectId>,
    /// Remaining todo entries (`.git/sequencer/todo`).
    pub todo: Vec<TodoItem>,
    /// Persisted sequencer flags (`.git/sequencer/opts`).
    pub opts: SequencerOpts,
}

impl SequencerState {
    /// Path to `.git/sequencer`.
    pub fn dir(git_dir: &Path) -> PathBuf {
        git_dir.join("sequencer")
    }

    /// True if `.git/sequencer` exists as a directory.
    pub fn exists(git_dir: &Path) -> bool {
        Self::dir(git_dir).is_dir()
    }

    /// Reads the entire `.git/sequencer/` directory.
    pub fn read(git_dir: &Path) -> Result<Self> {
        let dir = Self::dir(git_dir);
        if !dir.is_dir() {
            return Err(Error::NoSession);
        }
        let head = read_oid_file(&dir.join("head"))?.ok_or_else(|| {
            Error::Refused(format!("missing '{}'", dir.join("head").display()))
        })?;
        let abort_safety = read_oid_file(&dir.join("abort-safety"))?;
        let todo = Self::read_todo(git_dir)?;
        let opts = Self::read_opts(git_dir)?;
        Ok(SequencerState {
            head,
            abort_safety,
            todo,
            opts,
        })
    }

    /// Atomically writes `.git/sequencer/{head, abort-safety, todo, opts}`.
    pub fn write(&self, git_dir: &Path) -> Result<()> {
        let dir = Self::dir(git_dir);
        fs::create_dir_all(&dir)?;
        write_oid_file(&dir.join("head"), &self.head)?;
        if let Some(safety) = self.abort_safety {
            write_oid_file(&dir.join("abort-safety"), &safety)?;
        } else {
            remove_file_if_exists(&dir.join("abort-safety"))?;
        }
        Self::write_todo(git_dir, &self.todo)?;
        Self::write_opts(git_dir, &self.opts)?;
        Ok(())
    }

    /// Reads `.git/sequencer/head`.
    pub fn read_head(git_dir: &Path) -> Result<Option<ObjectId>> {
        read_oid_file(&Self::dir(git_dir).join("head"))
    }

    /// Atomically writes `.git/sequencer/head`.
    pub fn write_head(git_dir: &Path, oid: &ObjectId) -> Result<()> {
        write_oid_file(&Self::dir(git_dir).join("head"), oid)
    }

    /// Reads `.git/sequencer/abort-safety`.
    pub fn read_abort_safety(git_dir: &Path) -> Result<Option<ObjectId>> {
        read_oid_file(&Self::dir(git_dir).join("abort-safety"))
    }

    /// Atomically writes `.git/sequencer/abort-safety`.
    pub fn write_abort_safety(git_dir: &Path, oid: &ObjectId) -> Result<()> {
        write_oid_file(&Self::dir(git_dir).join("abort-safety"), oid)
    }

    /// Reads and parses `.git/sequencer/todo`.
    pub fn read_todo(git_dir: &Path) -> Result<Vec<TodoItem>> {
        let text = match read_optional_string(&Self::dir(git_dir).join("todo"))? {
            Some(t) => t,
            None => return Ok(Vec::new()),
        };
        parse_todo(&text)
    }

    /// Atomically writes `.git/sequencer/todo`.
    pub fn write_todo(git_dir: &Path, todo: &[TodoItem]) -> Result<()> {
        let formatted = format_todo(todo);
        write_file_atomic(&Self::dir(git_dir).join("todo"), formatted.as_bytes())
    }

    /// Reads and parses `.git/sequencer/opts` (returns defaults if file is absent).
    pub fn read_opts(git_dir: &Path) -> Result<SequencerOpts> {
        let text = match read_optional_string(&Self::dir(git_dir).join("opts"))? {
            Some(t) => t,
            None => return Ok(SequencerOpts::default()),
        };
        SequencerOpts::parse(&text)
    }

    /// Atomically writes `.git/sequencer/opts` (or removes it when all options are default).
    pub fn write_opts(git_dir: &Path, opts: &SequencerOpts) -> Result<()> {
        let path = Self::dir(git_dir).join("opts");
        let text = opts.format();
        if text.is_empty() {
            remove_file_if_exists(&path)?;
            Ok(())
        } else {
            write_file_atomic(&path, text.as_bytes())
        }
    }

    /// Removes `.git/sequencer/` recursively.
    pub fn cleanup(git_dir: &Path) -> Result<bool> {
        remove_dir_if_exists(&Self::dir(git_dir))
    }
}

// ===========================================================================
// `.git/rebase-merge/` persistent state, `AuthorScript`, & `UpdateRefEntry`
// ===========================================================================

/// POSIX single-quoted shell variable assignments stored in `.git/rebase-merge/author-script`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthorScript {
    /// `GIT_AUTHOR_NAME`
    pub name: String,
    /// `GIT_AUTHOR_EMAIL`
    pub email: String,
    /// `GIT_AUTHOR_DATE` (typically `"@<unix-seconds> <+hhmm>"`)
    pub date: String,
}

impl AuthorScript {
    /// Builds an [`AuthorScript`] from an `rgit_object::Signature` using Git's `@<secs> <tz>` date format.
    pub fn from_signature(sig: &Signature) -> Self {
        AuthorScript {
            name: sig.name().to_string(),
            email: sig.email().to_string(),
            date: format!("@{}", sig.when().format()),
        }
    }

    /// Converts this [`AuthorScript`] back into an `rgit_object::Signature`.
    pub fn to_signature(&self) -> Result<Signature> {
        let date_str = self.date.trim();
        let raw_ts = date_str.strip_prefix('@').unwrap_or(date_str);
        let ts = Timestamp::parse(raw_ts).map_err(|e| {
            Error::Refused(format!(
                "invalid GIT_AUTHOR_DATE '{}': {}",
                self.date, e
            ))
        })?;
        Ok(Signature::new(self.name.clone(), self.email.clone(), ts))
    }

    /// Formats into exact Git 2.39.5 POSIX single-quoted shell syntax.
    pub fn format(&self) -> String {
        format!(
            "GIT_AUTHOR_NAME={}\nGIT_AUTHOR_EMAIL={}\nGIT_AUTHOR_DATE={}\n",
            posix_single_quote(&self.name),
            posix_single_quote(&self.email),
            posix_single_quote(&self.date),
        )
    }

    /// Parses `.git/rebase-merge/author-script`.
    pub fn parse(text: &str) -> Result<Self> {
        let mut name = None;
        let mut email = None;
        let mut date = None;

        for (idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line).trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (key, rhs) = line.split_once('=').ok_or_else(|| {
                Error::Refused(format!(
                    "malformed author-script line {}: '{}'",
                    idx + 1,
                    raw_line
                ))
            })?;
            let val = parse_posix_single_quoted(rhs).map_err(|msg| {
                Error::Refused(format!("malformed author-script line {}: {}", idx + 1, msg))
            })?;
            match key.trim() {
                "GIT_AUTHOR_NAME" => name = Some(val),
                "GIT_AUTHOR_EMAIL" => email = Some(val),
                "GIT_AUTHOR_DATE" => date = Some(val),
                other => {
                    return Err(Error::Refused(format!(
                        "unexpected key '{}' in author-script line {}",
                        other,
                        idx + 1
                    )));
                }
            }
        }

        Ok(AuthorScript {
            name: name.ok_or_else(|| {
                Error::Refused("missing GIT_AUTHOR_NAME in author-script".to_string())
            })?,
            email: email.ok_or_else(|| {
                Error::Refused("missing GIT_AUTHOR_EMAIL in author-script".to_string())
            })?,
            date: date.ok_or_else(|| {
                Error::Refused("missing GIT_AUTHOR_DATE in author-script".to_string())
            })?,
        })
    }
}

/// Quotes `value` in POSIX shell single-quote style, escaping every embedded `'` as `'\''`.
pub fn posix_single_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Unquotes a POSIX shell single-quoted expression (including `'\''` sequences).
pub fn parse_posix_single_quoted(input: &str) -> std::result::Result<String, String> {
    let mut out = String::new();
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            '\'' => {
                let mut closed = false;
                for c in chars.by_ref() {
                    if c == '\'' {
                        closed = true;
                        break;
                    }
                    out.push(c);
                }
                if !closed {
                    return Err("unterminated single quote".to_string());
                }
            }
            '\\' => match chars.next() {
                Some(escaped) => out.push(escaped),
                None => return Err("dangling backslash escape".to_string()),
            },
            '"' => {
                let mut closed = false;
                while let Some(c) = chars.next() {
                    if c == '"' {
                        closed = true;
                        break;
                    }
                    if c == '\\' {
                        match chars.next() {
                            Some(esc @ ('"' | '\\' | '$' | '`')) => out.push(esc),
                            Some(other) => {
                                out.push('\\');
                                out.push(other);
                            }
                            None => return Err("unterminated double quote".to_string()),
                        }
                    } else {
                        out.push(c);
                    }
                }
                if !closed {
                    return Err("unterminated double quote".to_string());
                }
            }
            other => out.push(other),
        }
    }

    Ok(out)
}

/// One `--update-refs` tracking entry persisted in `.git/rebase-merge/update-refs`.
///
/// Git 2.39.5 stores each entry as three consecutive newline-terminated lines:
/// `<ref_name>\n<old_oid>\n<new_oid>\n` (with `ObjectId::null()` for `new_oid` before the
/// corresponding `update-ref` todo instruction executes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpdateRefEntry {
    /// Full ref name (e.g. `refs/heads/feature`).
    pub ref_name: String,
    /// OID of the ref before the rebase started.
    pub old_oid: ObjectId,
    /// Target OID recorded when `update-ref` ran (or `ObjectId::null()` if not yet reached).
    pub new_oid: ObjectId,
}

/// Formats `entries` in Git 2.39.5 `.git/rebase-merge/update-refs` 3-line record format.
pub fn format_update_refs(entries: &[UpdateRefEntry]) -> String {
    let mut out = String::new();
    for entry in entries {
        out.push_str(&entry.ref_name);
        out.push('\n');
        out.push_str(&entry.old_oid.to_hex());
        out.push('\n');
        out.push_str(&entry.new_oid.to_hex());
        out.push('\n');
    }
    out
}

/// Parses `.git/rebase-merge/update-refs` 3-line records.
pub fn parse_update_refs(text: &str) -> Result<Vec<UpdateRefEntry>> {
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();
    if lines.is_empty() {
        return Ok(Vec::new());
    }
    if lines.len() % 3 != 0 {
        return Err(Error::Refused(format!(
            "corrupt update-refs file: expected multiple of 3 lines, found {}",
            lines.len()
        )));
    }
    let mut entries = Vec::with_capacity(lines.len() / 3);
    for (idx, chunk) in lines.chunks_exact(3).enumerate() {
        let ref_name = chunk[0].trim();
        if ref_name.is_empty() {
            return Err(Error::Refused(format!(
                "corrupt update-refs entry {}: empty ref name",
                idx + 1
            )));
        }
        let old_oid = ObjectId::from_hex(chunk[1].trim()).map_err(|e| {
            Error::Refused(format!(
                "corrupt update-refs entry {} old oid '{}': {}",
                idx + 1,
                chunk[1],
                e
            ))
        })?;
        let new_oid = ObjectId::from_hex(chunk[2].trim()).map_err(|e| {
            Error::Refused(format!(
                "corrupt update-refs entry {} new oid '{}': {}",
                idx + 1,
                chunk[2],
                e
            ))
        })?;
        entries.push(UpdateRefEntry {
            ref_name: ref_name.to_string(),
            old_oid,
            new_oid,
        });
    }
    Ok(entries)
}

/// Formats `.git/rebase-merge/rewritten-list` (`<old-oid> <new-oid>\n`).
pub fn format_rewritten_list(entries: &[(ObjectId, ObjectId)]) -> String {
    let mut out = String::new();
    for (old_oid, new_oid) in entries {
        out.push_str(&old_oid.to_hex());
        out.push(' ');
        out.push_str(&new_oid.to_hex());
        out.push('\n');
    }
    out
}

/// Parses `.git/rebase-merge/rewritten-list`.
pub fn parse_rewritten_list(text: &str) -> Result<Vec<(ObjectId, ObjectId)>> {
    let mut out = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let old_str = parts.next().ok_or_else(|| {
            Error::Refused(format!("corrupt rewritten-list line {}", idx + 1))
        })?;
        let new_str = parts.next().ok_or_else(|| {
            Error::Refused(format!(
                "corrupt rewritten-list line {}: missing new oid",
                idx + 1
            ))
        })?;
        if parts.next().is_some() {
            return Err(Error::Refused(format!(
                "corrupt rewritten-list line {}: unexpected extra tokens",
                idx + 1
            )));
        }
        let old_oid = ObjectId::from_hex(old_str).map_err(|e| {
            Error::Refused(format!(
                "corrupt rewritten-list line {} old oid '{}': {}",
                idx + 1,
                old_str,
                e
            ))
        })?;
        let new_oid = ObjectId::from_hex(new_str).map_err(|e| {
            Error::Refused(format!(
                "corrupt rewritten-list line {} new oid '{}': {}",
                idx + 1,
                new_str,
                e
            ))
        })?;
        out.push((old_oid, new_oid));
    }
    Ok(out)
}

/// Complete persistent state under `.git/rebase-merge/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RebaseMergeState {
    /// Original branch ref (e.g. `refs/heads/feat`) or `"detached HEAD"`.
    pub head_name: String,
    /// Original `HEAD` commit OID before the rebase started (`orig-head`).
    pub orig_head: ObjectId,
    /// Target commit OID being rebased onto (`onto`).
    pub onto: ObjectId,
    /// Remaining todo items (`git-rebase-todo`).
    pub todo: Vec<TodoItem>,
    /// Backup copy of the initial todo file (`git-rebase-todo.backup`).
    pub todo_backup: Option<String>,
    /// Already executed todo items (`done`).
    pub done: Vec<TodoItem>,
    /// Current 1-based step number (`msgnum`).
    pub msgnum: usize,
    /// Total number of steps (`end`).
    pub end: usize,
    /// Staged commit message for the current step (`message`).
    pub message: Option<String>,
    /// Accumulated message across `squash`/`fixup` chain (`message-squash`).
    pub message_squash: Option<String>,
    /// Staged author metadata (`author-script`).
    pub author_script: Option<AuthorScript>,
    /// Commit OID when stopped on conflict / `edit` (`stopped-sha`).
    pub stopped_sha: Option<ObjectId>,
    /// Old-to-new commit mapping (`rewritten-list`).
    pub rewritten_list: Vec<(ObjectId, ObjectId)>,
    /// Tracked refs for `--update-refs` (`update-refs`).
    pub update_refs: Vec<UpdateRefEntry>,
    /// True when `.git/rebase-merge/interactive` marker file is present.
    pub interactive: bool,
}

impl RebaseMergeState {
    /// Path to `.git/rebase-merge`.
    pub fn dir(git_dir: &Path) -> PathBuf {
        git_dir.join("rebase-merge")
    }

    /// True if `.git/rebase-merge` exists as a directory.
    pub fn exists(git_dir: &Path) -> bool {
        Self::dir(git_dir).is_dir()
    }

    /// Reads the entire `.git/rebase-merge/` state directory.
    pub fn read(git_dir: &Path) -> Result<Self> {
        let dir = Self::dir(git_dir);
        if !dir.is_dir() {
            return Err(Error::NoSession);
        }

        let head_name = Self::read_head_name(git_dir)?.ok_or_else(|| {
            Error::Refused(format!("missing '{}'", dir.join("head-name").display()))
        })?;
        let orig_head = Self::read_orig_head(git_dir)?.ok_or_else(|| {
            Error::Refused(format!("missing '{}'", dir.join("orig-head").display()))
        })?;
        let onto = Self::read_onto(git_dir)?.ok_or_else(|| {
            Error::Refused(format!("missing '{}'", dir.join("onto").display()))
        })?;

        let todo = Self::read_todo(git_dir)?;
        let todo_backup = Self::read_todo_backup(git_dir)?;
        let done = Self::read_done(git_dir)?;
        let msgnum = Self::read_msgnum(git_dir)?.unwrap_or(0);
        let end = Self::read_end(git_dir)?.unwrap_or(0);
        let message = Self::read_message(git_dir)?;
        let message_squash = Self::read_message_squash(git_dir)?;
        let author_script = Self::read_author_script(git_dir)?;
        let stopped_sha = Self::read_stopped_sha(git_dir)?;
        let rewritten_list = Self::read_rewritten_list(git_dir)?;
        let update_refs = Self::read_update_refs(git_dir)?;
        let interactive = dir.join("interactive").exists();

        Ok(RebaseMergeState {
            head_name,
            orig_head,
            onto,
            todo,
            todo_backup,
            done,
            msgnum,
            end,
            message,
            message_squash,
            author_script,
            stopped_sha,
            rewritten_list,
            update_refs,
            interactive,
        })
    }

    /// Atomically persists every file of `.git/rebase-merge/` via `LockFile`.
    pub fn write(&self, git_dir: &Path) -> Result<()> {
        let dir = Self::dir(git_dir);
        fs::create_dir_all(&dir)?;

        write_file_atomic(
            &dir.join("head-name"),
            format!("{}\n", self.head_name.trim_end_matches(['\r', '\n'])).as_bytes(),
        )?;
        write_oid_file(&dir.join("orig-head"), &self.orig_head)?;
        write_oid_file(&dir.join("onto"), &self.onto)?;
        Self::write_todo(git_dir, &self.todo)?;

        if let Some(ref backup) = self.todo_backup {
            Self::write_todo_backup(git_dir, backup)?;
        } else {
            remove_file_if_exists(&dir.join("git-rebase-todo.backup"))?;
        }

        Self::write_done(git_dir, &self.done)?;
        Self::write_msgnum(git_dir, self.msgnum)?;
        Self::write_end(git_dir, self.end)?;

        if let Some(ref msg) = self.message {
            Self::write_message(git_dir, msg)?;
        } else {
            Self::remove_message(git_dir)?;
        }

        if let Some(ref msg_sq) = self.message_squash {
            Self::write_message_squash(git_dir, msg_sq)?;
        } else {
            Self::remove_message_squash(git_dir)?;
        }

        if let Some(ref author) = self.author_script {
            Self::write_author_script(git_dir, author)?;
        } else {
            remove_file_if_exists(&dir.join("author-script"))?;
        }

        if let Some(stopped) = self.stopped_sha {
            Self::write_stopped_sha(git_dir, &stopped)?;
        } else {
            Self::remove_stopped_sha(git_dir)?;
        }

        if !self.rewritten_list.is_empty() {
            Self::write_rewritten_list(git_dir, &self.rewritten_list)?;
        } else {
            remove_file_if_exists(&dir.join("rewritten-list"))?;
        }

        if !self.update_refs.is_empty() {
            Self::write_update_refs(git_dir, &self.update_refs)?;
        } else {
            remove_file_if_exists(&dir.join("update-refs"))?;
        }

        if self.interactive {
            write_file_atomic(&dir.join("interactive"), b"")?;
        } else {
            remove_file_if_exists(&dir.join("interactive"))?;
        }

        Ok(())
    }

    /// Reads `.git/rebase-merge/head-name` (trimmed of trailing newline).
    pub fn read_head_name(git_dir: &Path) -> Result<Option<String>> {
        Ok(read_optional_string(&Self::dir(git_dir).join("head-name"))?
            .map(|s| s.trim_end_matches(['\r', '\n']).to_string()))
    }

    /// Reads `.git/rebase-merge/orig-head`.
    pub fn read_orig_head(git_dir: &Path) -> Result<Option<ObjectId>> {
        read_oid_file(&Self::dir(git_dir).join("orig-head"))
    }

    /// Reads `.git/rebase-merge/onto`.
    pub fn read_onto(git_dir: &Path) -> Result<Option<ObjectId>> {
        read_oid_file(&Self::dir(git_dir).join("onto"))
    }

    /// Reads `.git/rebase-merge/git-rebase-todo`.
    pub fn read_todo(git_dir: &Path) -> Result<Vec<TodoItem>> {
        let text = match read_optional_string(&Self::dir(git_dir).join("git-rebase-todo"))? {
            Some(t) => t,
            None => return Ok(Vec::new()),
        };
        parse_todo(&text)
    }

    /// Atomically writes `.git/rebase-merge/git-rebase-todo`.
    pub fn write_todo(git_dir: &Path, todo: &[TodoItem]) -> Result<()> {
        let formatted = format_todo(todo);
        write_file_atomic(
            &Self::dir(git_dir).join("git-rebase-todo"),
            formatted.as_bytes(),
        )
    }

    /// Reads `.git/rebase-merge/git-rebase-todo.backup`.
    pub fn read_todo_backup(git_dir: &Path) -> Result<Option<String>> {
        read_optional_string(&Self::dir(git_dir).join("git-rebase-todo.backup"))
    }

    /// Atomically writes `.git/rebase-merge/git-rebase-todo.backup`.
    pub fn write_todo_backup(git_dir: &Path, content: &str) -> Result<()> {
        write_file_atomic(
            &Self::dir(git_dir).join("git-rebase-todo.backup"),
            content.as_bytes(),
        )
    }

    /// Reads `.git/rebase-merge/done`.
    pub fn read_done(git_dir: &Path) -> Result<Vec<TodoItem>> {
        let text = match read_optional_string(&Self::dir(git_dir).join("done"))? {
            Some(t) => t,
            None => return Ok(Vec::new()),
        };
        parse_todo(&text)
    }

    /// Atomically writes `.git/rebase-merge/done`.
    pub fn write_done(git_dir: &Path, done: &[TodoItem]) -> Result<()> {
        let formatted = format_todo(done);
        write_file_atomic(&Self::dir(git_dir).join("done"), formatted.as_bytes())
    }

    /// Atomically appends one item to `.git/rebase-merge/done`.
    pub fn append_done(git_dir: &Path, item: &TodoItem) -> Result<()> {
        let path = Self::dir(git_dir).join("done");
        let mut content = read_optional_string(&path)?.unwrap_or_default();
        if !content.is_empty() && !content.ends_with('\n') {
            content.push('\n');
        }
        content.push_str(&format_todo_item(item));
        content.push('\n');
        write_file_atomic(&path, content.as_bytes())
    }

    /// Reads `.git/rebase-merge/msgnum`.
    pub fn read_msgnum(git_dir: &Path) -> Result<Option<usize>> {
        read_optional_usize(&Self::dir(git_dir).join("msgnum"))
    }

    /// Atomically writes `.git/rebase-merge/msgnum`.
    pub fn write_msgnum(git_dir: &Path, msgnum: usize) -> Result<()> {
        write_file_atomic(
            &Self::dir(git_dir).join("msgnum"),
            format!("{}\n", msgnum).as_bytes(),
        )
    }

    /// Reads `.git/rebase-merge/end`.
    pub fn read_end(git_dir: &Path) -> Result<Option<usize>> {
        read_optional_usize(&Self::dir(git_dir).join("end"))
    }

    /// Atomically writes `.git/rebase-merge/end`.
    pub fn write_end(git_dir: &Path, end: usize) -> Result<()> {
        write_file_atomic(
            &Self::dir(git_dir).join("end"),
            format!("{}\n", end).as_bytes(),
        )
    }

    /// Reads `.git/rebase-merge/message`.
    pub fn read_message(git_dir: &Path) -> Result<Option<String>> {
        read_optional_string(&Self::dir(git_dir).join("message"))
    }

    /// Atomically writes `.git/rebase-merge/message`.
    pub fn write_message(git_dir: &Path, message: &str) -> Result<()> {
        write_file_atomic(&Self::dir(git_dir).join("message"), message.as_bytes())
    }

    /// Removes `.git/rebase-merge/message`.
    pub fn remove_message(git_dir: &Path) -> Result<bool> {
        remove_file_if_exists(&Self::dir(git_dir).join("message"))
    }

    /// Reads `.git/rebase-merge/message-squash`.
    pub fn read_message_squash(git_dir: &Path) -> Result<Option<String>> {
        read_optional_string(&Self::dir(git_dir).join("message-squash"))
    }

    /// Atomically writes `.git/rebase-merge/message-squash`.
    pub fn write_message_squash(git_dir: &Path, message: &str) -> Result<()> {
        write_file_atomic(
            &Self::dir(git_dir).join("message-squash"),
            message.as_bytes(),
        )
    }

    /// Removes `.git/rebase-merge/message-squash`.
    pub fn remove_message_squash(git_dir: &Path) -> Result<bool> {
        remove_file_if_exists(&Self::dir(git_dir).join("message-squash"))
    }

    /// Reads `.git/rebase-merge/author-script`.
    pub fn read_author_script(git_dir: &Path) -> Result<Option<AuthorScript>> {
        let text = match read_optional_string(&Self::dir(git_dir).join("author-script"))? {
            Some(t) => t,
            None => return Ok(None),
        };
        AuthorScript::parse(&text).map(Some)
    }

    /// Atomically writes `.git/rebase-merge/author-script`.
    pub fn write_author_script(git_dir: &Path, script: &AuthorScript) -> Result<()> {
        write_file_atomic(
            &Self::dir(git_dir).join("author-script"),
            script.format().as_bytes(),
        )
    }

    /// Reads `.git/rebase-merge/stopped-sha`.
    pub fn read_stopped_sha(git_dir: &Path) -> Result<Option<ObjectId>> {
        read_oid_file(&Self::dir(git_dir).join("stopped-sha"))
    }

    /// Atomically writes `.git/rebase-merge/stopped-sha`.
    pub fn write_stopped_sha(git_dir: &Path, oid: &ObjectId) -> Result<()> {
        write_oid_file(&Self::dir(git_dir).join("stopped-sha"), oid)
    }

    /// Removes `.git/rebase-merge/stopped-sha`.
    pub fn remove_stopped_sha(git_dir: &Path) -> Result<bool> {
        remove_file_if_exists(&Self::dir(git_dir).join("stopped-sha"))
    }

    /// Reads `.git/rebase-merge/rewritten-list`.
    pub fn read_rewritten_list(git_dir: &Path) -> Result<Vec<(ObjectId, ObjectId)>> {
        let text = match read_optional_string(&Self::dir(git_dir).join("rewritten-list"))? {
            Some(t) => t,
            None => return Ok(Vec::new()),
        };
        parse_rewritten_list(&text)
    }

    /// Atomically writes `.git/rebase-merge/rewritten-list`.
    pub fn write_rewritten_list(git_dir: &Path, entries: &[(ObjectId, ObjectId)]) -> Result<()> {
        let text = format_rewritten_list(entries);
        write_file_atomic(&Self::dir(git_dir).join("rewritten-list"), text.as_bytes())
    }

    /// Atomically appends one `(old_oid, new_oid)` mapping to `.git/rebase-merge/rewritten-list`.
    pub fn append_rewritten(
        git_dir: &Path,
        old_oid: &ObjectId,
        new_oid: &ObjectId,
    ) -> Result<()> {
        let path = Self::dir(git_dir).join("rewritten-list");
        let mut content = read_optional_string(&path)?.unwrap_or_default();
        if !content.is_empty() && !content.ends_with('\n') {
            content.push('\n');
        }
        content.push_str(&old_oid.to_hex());
        content.push(' ');
        content.push_str(&new_oid.to_hex());
        content.push('\n');
        write_file_atomic(&path, content.as_bytes())
    }

    /// Reads `.git/rebase-merge/update-refs`.
    pub fn read_update_refs(git_dir: &Path) -> Result<Vec<UpdateRefEntry>> {
        let text = match read_optional_string(&Self::dir(git_dir).join("update-refs"))? {
            Some(t) => t,
            None => return Ok(Vec::new()),
        };
        parse_update_refs(&text)
    }

    /// Atomically writes `.git/rebase-merge/update-refs`.
    pub fn write_update_refs(git_dir: &Path, entries: &[UpdateRefEntry]) -> Result<()> {
        let text = format_update_refs(entries);
        write_file_atomic(&Self::dir(git_dir).join("update-refs"), text.as_bytes())
    }

    /// Removes `.git/rebase-merge/` recursively.
    pub fn cleanup(git_dir: &Path) -> Result<bool> {
        remove_dir_if_exists(&Self::dir(git_dir))
    }
}

// ===========================================================================
// `.git/rebase-apply/` detection, metadata read, and cleanup
// ===========================================================================

/// Metadata read from an active `.git/rebase-apply/` directory (`git rebase --apply` / `git am`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RebaseApplyState {
    /// Original branch ref (`head-name`), if present.
    pub head_name: Option<String>,
    /// Original `HEAD` commit OID (`orig-head`), if present.
    pub orig_head: Option<ObjectId>,
    /// Target commit OID (`onto`), if present.
    pub onto: Option<ObjectId>,
    /// Safety OID (`abort-safety`), if present.
    pub abort_safety: Option<ObjectId>,
    /// Current patch index (`next`), if present.
    pub next: Option<usize>,
    /// Total patch count (`last`), if present.
    pub last: Option<usize>,
    /// True when `.git/rebase-apply/rebasing` marker exists.
    pub is_rebasing: bool,
    /// True when `.git/rebase-apply/applying` marker exists (`git am`).
    pub is_applying: bool,
}

impl RebaseApplyState {
    /// Path to `.git/rebase-apply`.
    pub fn dir(git_dir: &Path) -> PathBuf {
        git_dir.join("rebase-apply")
    }

    /// True if `.git/rebase-apply` exists as a directory.
    pub fn exists(git_dir: &Path) -> bool {
        Self::dir(git_dir).is_dir()
    }

    /// Reads basic metadata from `.git/rebase-apply/`.
    pub fn read(git_dir: &Path) -> Result<Self> {
        let dir = Self::dir(git_dir);
        if !dir.is_dir() {
            return Err(Error::NoSession);
        }
        let head_name = read_optional_string(&dir.join("head-name"))?
            .map(|s| s.trim_end_matches(['\r', '\n']).to_string());
        let orig_head = read_oid_file(&dir.join("orig-head"))?;
        let onto = read_oid_file(&dir.join("onto"))?;
        let abort_safety = read_oid_file(&dir.join("abort-safety"))?;
        let next = read_optional_usize(&dir.join("next"))?;
        let last = read_optional_usize(&dir.join("last"))?;
        let is_rebasing = dir.join("rebasing").exists();
        let is_applying = dir.join("applying").exists();

        Ok(RebaseApplyState {
            head_name,
            orig_head,
            onto,
            abort_safety,
            next,
            last,
            is_rebasing,
            is_applying,
        })
    }

    /// Removes `.git/rebase-apply/` recursively.
    pub fn cleanup(git_dir: &Path) -> Result<bool> {
        remove_dir_if_exists(&Self::dir(git_dir))
    }
}

// ===========================================================================
// Internal helpers
// ===========================================================================

fn read_optional_usize(path: &Path) -> Result<Option<usize>> {
    let text = match read_optional_string(path)? {
        Some(t) => t,
        None => return Ok(None),
    };
    let trimmed = text.trim();
    let value = trimmed.parse::<usize>().map_err(|_| {
        Error::Refused(format!(
            "corrupt integer '{}' in '{}'",
            trimmed,
            path.display()
        ))
    })?;
    Ok(Some(value))
}

/// Formats a gitconfig scalar value, double-quoting when special characters or leading/trailing
/// whitespace are present so `Config::parse` and Git 2.39.5 round-trip it cleanly.
///
/// Matches Git's `config.c` (`quote_value`): escapes only `\\`, `\"`, `\n`, `\t`, and `\b`
/// (`\x08`); leaves `'\r'` literal inside double quotes because gitconfig has no `\r` escape.
fn format_gitconfig_value(val: &str) -> String {
    let needs_quote = val.is_empty()
        || val.starts_with([' ', '\t'])
        || val.ends_with([' ', '\t'])
        || val
            .chars()
            .any(|c| matches!(c, '"' | '\\' | '#' | ';' | '\n' | '\r' | '\t' | '\x08'));
    if !needs_quote {
        return val.to_string();
    }
    let mut out = String::with_capacity(val.len() + 2);
    out.push('"');
    for ch in val.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}
