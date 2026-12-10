//! Todo-list codec (`parse_todo`, `format_todo`, `TodoCommand`, `TodoItem`, `TodoFlag`)
//! compatible with Git 2.39.5 `sequencer.c`.
//!
//! Hidden invariants:
//! - Every command and short alias supported by Git 2.39.5 (`pick`/`p`, `reword`/`r`,
//!   `edit`/`e`, `squash`/`s`, `fixup`/`f` with optional `-c`/`-C`, `exec`/`x`, `break`/`b`,
//!   `label`/`l`, `reset`/`t`, `merge`/`m` with optional `-c`/`-C`, `update-ref`/`u`,
//!   `drop`/`d`, `revert`, `noop`) is parsed with exact flag and argument validation.
//! - `TodoItem::raw` preserves the original line verbatim (minus line endings) so
//!   `format_todo` round-trips interactive todo lists without losing short aliases,
//!   inline comments, or formatting. When `raw` is empty, `format_todo` synthesizes the
//!   canonical Git 2.39.5 spelling from `(command, commit, argument)`.
//! - Generated commit lines display `%h` spellings: callers that know the resolved
//!   [`ObjectId`] pass an abbreviated, unambiguous hex prefix to `with_commit_display` /
//!   `fixup_with_flag_display`, while `with_commit` keeps the full-40 form for callers that
//!   need it. Parsed lines keep their original abbreviation byte-for-byte through `raw`.
//! - Comment lines (starting with `comment_char`, default `#`, after optional leading
//!   horizontal whitespace) and blank lines are skipped by default in `parse_todo`, or
//!   preserved as `TodoCommand::Comment` entries when `TodoParseOptions::preserve_comments`
//!   is enabled.

use crate::error::{Error, Result};
use rgit_object::{ObjectId, ObjectKind};
use rgit_odb_pack::Odb;

/// Minimum hexadecimal prefix length accepted by Git for abbreviated object IDs.
const MIN_ABBREV_HEX_LEN: usize = 4;

/// Flag modifier accepted by `fixup` (`-c`/`-C`) and `merge` (`-c`/`-C`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TodoFlag {
    /// `-c`: reuse the referenced commit's message and open an editor to reword it.
    RewordMessage,
    /// `-C`: reuse the referenced commit's message without opening an editor.
    KeepMessage,
}

impl TodoFlag {
    /// CLI/todo spelling of the flag (`"-c"` or `"-C"`).
    pub fn as_str(self) -> &'static str {
        match self {
            TodoFlag::RewordMessage => "-c",
            TodoFlag::KeepMessage => "-C",
        }
    }

    /// Parses `"-c"` or `"-C"`.
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "-c" => Some(TodoFlag::RewordMessage),
            "-C" => Some(TodoFlag::KeepMessage),
            _ => None,
        }
    }
}

/// A todo-list command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TodoCommand {
    /// `pick` / `p`
    Pick,
    /// `reword` / `r`
    Reword,
    /// `edit` / `e`
    Edit,
    /// `squash` / `s`
    Squash,
    /// `fixup` / `f` (discard this commit's log message)
    Fixup,
    /// `fixup -C` / `fixup -c` (replace log message with this commit's message)
    FixupC,
    /// `exec` / `x`
    Exec,
    /// `break` / `b`
    Break,
    /// `label` / `l`
    Label,
    /// `reset` / `t`
    Reset,
    /// `merge` / `m`
    Merge,
    /// `update-ref` / `u`
    UpdateRef,
    /// `noop`
    Noop,
    /// `drop` / `d`
    Drop,
    /// `revert` (used by `.git/sequencer/todo` for multi-commit `git revert`)
    Revert,
    /// Comment or blank line preserved during comment-aware parsing.
    Comment,
}

impl TodoCommand {
    /// Canonical spelling used in todo files.
    pub fn as_str(self) -> &'static str {
        match self {
            TodoCommand::Pick => "pick",
            TodoCommand::Reword => "reword",
            TodoCommand::Edit => "edit",
            TodoCommand::Squash => "squash",
            TodoCommand::Fixup => "fixup",
            TodoCommand::FixupC => "fixup",
            TodoCommand::Exec => "exec",
            TodoCommand::Break => "break",
            TodoCommand::Label => "label",
            TodoCommand::Reset => "reset",
            TodoCommand::Merge => "merge",
            TodoCommand::UpdateRef => "update-ref",
            TodoCommand::Noop => "noop",
            TodoCommand::Drop => "drop",
            TodoCommand::Revert => "revert",
            TodoCommand::Comment => "#",
        }
    }

    /// Parses a canonical command name or single-letter Git 2.39.5 alias.
    ///
    /// Note that `fixup`/`f` initially parses as `TodoCommand::Fixup`; if followed by
    /// `-c` or `-C`, the todo parser promotes it to `TodoCommand::FixupC`.
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "pick" | "p" => Some(TodoCommand::Pick),
            "reword" | "r" => Some(TodoCommand::Reword),
            "edit" | "e" => Some(TodoCommand::Edit),
            "squash" | "s" => Some(TodoCommand::Squash),
            "fixup" | "f" => Some(TodoCommand::Fixup),
            "exec" | "x" => Some(TodoCommand::Exec),
            "break" | "b" => Some(TodoCommand::Break),
            "label" | "l" => Some(TodoCommand::Label),
            "reset" | "t" => Some(TodoCommand::Reset),
            "merge" | "m" => Some(TodoCommand::Merge),
            "update-ref" | "u" => Some(TodoCommand::UpdateRef),
            "noop" => Some(TodoCommand::Noop),
            "drop" | "d" => Some(TodoCommand::Drop),
            "revert" => Some(TodoCommand::Revert),
            _ => None,
        }
    }

    /// True if this command operates directly on a commit OID argument.
    pub fn takes_commit(self) -> bool {
        matches!(
            self,
            TodoCommand::Pick
                | TodoCommand::Reword
                | TodoCommand::Edit
                | TodoCommand::Squash
                | TodoCommand::Fixup
                | TodoCommand::FixupC
                | TodoCommand::Drop
                | TodoCommand::Revert
        )
    }

    /// True for executable todo instructions (false for `TodoCommand::Comment`).
    pub fn is_actionable(self) -> bool {
        !matches!(self, TodoCommand::Comment)
    }
}

/// One todo-list entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TodoItem {
    /// Command.
    pub command: TodoCommand,
    /// Commit the command applies to (absent for `exec`, `label`, `break`, `noop`,
    /// `reset`, `update-ref`, `comment`, flagless `merge`, or unresolved short hex prefixes).
    pub commit: Option<ObjectId>,
    /// Argument (`exec` command line, `label`/`reset` name, `merge` flags + heads,
    /// `fixup -c`/`-C` flag + subject, `update-ref` refname, or commit subject).
    pub argument: Option<String>,
    /// Original text of the line, for `rebase --edit-todo` round-tripping.
    pub raw: String,
}

impl TodoItem {
    /// Constructs a `pick <oid> [<subject>]` item with canonical `raw`.
    pub fn pick(commit: ObjectId, subject: impl Into<String>) -> Self {
        let subj = subject.into();
        let subj_opt = (!subj.is_empty()).then_some(subj);
        Self::with_commit(TodoCommand::Pick, commit, subj_opt.as_deref())
    }

    /// Constructs a `revert <oid> [<subject>]` item with canonical `raw`.
    pub fn revert(commit: ObjectId, subject: impl Into<String>) -> Self {
        let subj = subject.into();
        let subj_opt = (!subj.is_empty()).then_some(subj);
        Self::with_commit(TodoCommand::Revert, commit, subj_opt.as_deref())
    }

    /// Constructs a commit-taking todo item (`pick`, `reword`, `edit`, `squash`, `fixup`,
    /// `drop`, `revert`) with canonical `raw` using the full 40-hex commit id.
    pub fn with_commit(command: TodoCommand, commit: ObjectId, subject: Option<&str>) -> Self {
        Self::with_commit_display(command, commit, &commit.to_hex(), subject)
    }

    /// Like [`TodoItem::with_commit`], but displays `display` instead of the full hex id.
    ///
    /// Git 2.39.5 rebase todo generators spell commit ids with `%h` (abbreviated and
    /// unambiguous), so callers pass the abbreviated string here while keeping the full
    /// [`ObjectId`] resolved for execution.
    pub fn with_commit_display(
        command: TodoCommand,
        commit: ObjectId,
        display: &str,
        subject: Option<&str>,
    ) -> Self {
        let cleaned = subject.map(str::trim).filter(|s| !s.is_empty());
        let raw = match cleaned {
            Some(s) => format!("{} {} {}", command.as_str(), display, s),
            None => format!("{} {}", command.as_str(), display),
        };
        TodoItem {
            command,
            commit: Some(commit),
            argument: cleaned.map(str::to_string),
            raw,
        }
    }

    /// Constructs a `fixup -c` or `fixup -C` item with canonical `raw`.
    pub fn fixup_with_flag(flag: TodoFlag, commit: ObjectId, subject: Option<&str>) -> Self {
        Self::fixup_with_flag_display(flag, commit, &commit.to_hex(), subject)
    }

    /// Like [`TodoItem::fixup_with_flag`], displaying `display` instead of the full hex id.
    pub fn fixup_with_flag_display(
        flag: TodoFlag,
        commit: ObjectId,
        display: &str,
        subject: Option<&str>,
    ) -> Self {
        let cleaned = subject.map(str::trim).filter(|s| !s.is_empty());
        let (argument, raw) = match cleaned {
            Some(s) => (
                Some(format!("{} {}", flag.as_str(), s)),
                format!("fixup {} {} {}", flag.as_str(), display, s),
            ),
            None => (
                Some(flag.as_str().to_string()),
                format!("fixup {} {}", flag.as_str(), display),
            ),
        };
        TodoItem {
            command: TodoCommand::FixupC,
            commit: Some(commit),
            argument,
            raw,
        }
    }

    /// Constructs a `merge` item (`merge [-c|-C <commit>] <heads> [# <oneline>]`).
    pub fn merge(
        flag: Option<TodoFlag>,
        commit: Option<ObjectId>,
        heads: &str,
        oneline: Option<&str>,
    ) -> Self {
        Self::merge_display(flag, commit, commit.map(|oid| oid.to_hex()).as_deref(), heads, oneline)
    }

    /// Like [`TodoItem::merge`], but displays `display` instead of the full commit id.
    ///
    /// Git 2.39.5 spells generated `merge -C` commit ids with `%h` just like `pick` lines.
    pub fn merge_display(
        flag: Option<TodoFlag>,
        commit: Option<ObjectId>,
        display: Option<&str>,
        heads: &str,
        oneline: Option<&str>,
    ) -> Self {
        let heads = heads.trim();
        let oneline = oneline.map(str::trim).filter(|s| !s.is_empty());
        let tail = match oneline {
            Some(msg) => format!("{} # {}", heads, msg),
            None => heads.to_string(),
        };
        match (flag, commit) {
            (Some(f), Some(oid)) => TodoItem {
                command: TodoCommand::Merge,
                commit: Some(oid),
                argument: Some(format!("{} {}", f.as_str(), tail)),
                raw: format!(
                    "merge {} {} {}",
                    f.as_str(),
                    display.unwrap_or(&oid.to_hex()),
                    tail
                ),
            },
            _ => TodoItem {
                command: TodoCommand::Merge,
                commit: None,
                argument: Some(tail.clone()),
                raw: format!("merge {}", tail),
            },
        }
    }

    /// Constructs an `exec <command>` item.
    pub fn exec(cmd: impl Into<String>) -> Self {
        let cmd = cmd.into();
        let raw = format!("exec {}", cmd);
        TodoItem {
            command: TodoCommand::Exec,
            commit: None,
            argument: Some(cmd),
            raw,
        }
    }

    /// Constructs a `label <name>` item.
    pub fn label(name: impl Into<String>) -> Self {
        let name = name.into();
        let raw = format!("label {}", name);
        TodoItem {
            command: TodoCommand::Label,
            commit: None,
            argument: Some(name),
            raw,
        }
    }

    /// Constructs a `reset <label>` item.
    pub fn reset(label: impl Into<String>) -> Self {
        let label = label.into();
        let raw = format!("reset {}", label);
        TodoItem {
            command: TodoCommand::Reset,
            commit: None,
            argument: Some(label),
            raw,
        }
    }

    /// Constructs an `update-ref <ref>` item.
    pub fn update_ref(ref_name: impl Into<String>) -> Self {
        let ref_name = ref_name.into();
        let raw = format!("update-ref {}", ref_name);
        TodoItem {
            command: TodoCommand::UpdateRef,
            commit: None,
            argument: Some(ref_name),
            raw,
        }
    }

    /// Constructs a `break` item.
    pub fn break_cmd() -> Self {
        TodoItem {
            command: TodoCommand::Break,
            commit: None,
            argument: None,
            raw: "break".to_string(),
        }
    }

    /// Constructs a `noop` item.
    pub fn noop() -> Self {
        TodoItem {
            command: TodoCommand::Noop,
            commit: None,
            argument: None,
            raw: "noop".to_string(),
        }
    }

    /// Constructs a comment (or blank) line item.
    pub fn comment(line: impl Into<String>) -> Self {
        let line = line.into();
        TodoItem {
            command: TodoCommand::Comment,
            commit: None,
            argument: (!line.is_empty()).then_some(line.clone()),
            raw: line,
        }
    }

    /// Extracts the `-c` / `-C` [`TodoFlag`] for `FixupC` or `Merge` items, if present.
    pub fn flag(&self) -> Option<TodoFlag> {
        match self.command {
            TodoCommand::FixupC => {
                if let Some(arg) = self.argument.as_deref() {
                    if let Some((f, _)) = split_leading_flag(arg) {
                        return Some(f);
                    }
                }
                if let Some(f) = extract_flag_from_raw(&self.raw) {
                    return Some(f);
                }
                Some(TodoFlag::KeepMessage)
            }
            TodoCommand::Merge => {
                if let Some(arg) = self.argument.as_deref() {
                    if let Some((f, _)) = split_leading_flag(arg) {
                        return Some(f);
                    }
                }
                if let Some(f) = extract_flag_from_raw(&self.raw) {
                    return Some(f);
                }
                if self.commit.is_some() {
                    Some(TodoFlag::KeepMessage)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// True if this is a `fixup -c` or `merge -c` item (reword commit message).
    pub fn is_reword_flag(&self) -> bool {
        self.flag() == Some(TodoFlag::RewordMessage)
    }

    /// True if this is a `fixup -C` or `merge -C` item (keep commit message without editor).
    pub fn is_keep_message_flag(&self) -> bool {
        self.flag() == Some(TodoFlag::KeepMessage)
    }

    /// Returns the subject/oneline text for commit-taking commands (`pick`, `reword`, `edit`,
    /// `squash`, `fixup`, `fixup -c/-C`, `drop`, `revert`), stripping any leading `-c`/`-C`.
    pub fn subject(&self) -> Option<&str> {
        match self.command {
            TodoCommand::Pick
            | TodoCommand::Reword
            | TodoCommand::Edit
            | TodoCommand::Squash
            | TodoCommand::Fixup
            | TodoCommand::Drop
            | TodoCommand::Revert => self.argument.as_deref().filter(|s| !s.is_empty()),
            TodoCommand::FixupC => {
                let arg = self.argument.as_deref()?;
                let rest = match split_leading_flag(arg) {
                    Some((_, r)) => r,
                    None => arg,
                };
                let rest = rest.trim();
                (!rest.is_empty()).then_some(rest)
            }
            _ => None,
        }
    }

    /// For `TodoCommand::Merge`, returns `(heads, optional_oneline)` after stripping any
    /// leading `-c`/`-C` flag and splitting on `#`.
    pub fn merge_heads_and_oneline(&self) -> Option<(Vec<&str>, Option<&str>)> {
        self.merge_heads_and_oneline_with_comment_char('#')
    }

    /// Like [`TodoItem::merge_heads_and_oneline`], using a custom comment character.
    pub fn merge_heads_and_oneline_with_comment_char(
        &self,
        comment_char: char,
    ) -> Option<(Vec<&str>, Option<&str>)> {
        if self.command != TodoCommand::Merge {
            return None;
        }
        let arg = self.argument.as_deref()?;
        let body = match split_leading_flag(arg) {
            Some((_, rest)) => rest,
            None => arg,
        };
        let (heads_part, oneline) = split_merge_comment(body, comment_char);
        let heads: Vec<&str> = heads_part.split_whitespace().collect();
        if heads.is_empty() {
            return None;
        }
        Some((heads, oneline))
    }

    /// Returns the raw commit token from `raw` (useful when `commit` is `None` due to an
    /// abbreviated OID parsed without an `Odb`).
    pub fn commit_spec(&self) -> Option<&str> {
        if !self.command.takes_commit() && self.command != TodoCommand::Merge {
            return None;
        }
        let trimmed = trim_leading_hspace(&self.raw);
        let (_, rest) = split_first_token(trimmed)?;
        let (tok1, rest2) = split_first_token(rest)?;
        if TodoFlag::parse_token(tok1).is_some() {
            let (tok2, _) = split_first_token(rest2)?;
            Some(tok2)
        } else if self.command == TodoCommand::Merge {
            None
        } else {
            Some(tok1)
        }
    }

    /// Returns `true` if this item targets `oid`, matching either an already-resolved full
    /// [`ObjectId`] in `self.commit` or a case-insensitive abbreviated hex prefix in `self.raw`
    /// (such as `pick acc6e44 s1` written by Git 2.39.5 into `.git/sequencer/todo`).
    pub fn matches_commit(&self, oid: &ObjectId) -> bool {
        if let Some(c) = self.commit {
            return c == *oid;
        }
        let Some(spec) = self.commit_spec() else {
            return false;
        };
        if !is_valid_hex_prefix(spec) {
            return false;
        }
        oid.to_hex().starts_with(&spec.to_ascii_lowercase())
    }

    /// For `Label` or `Reset`, returns the label name, preserving Git's special
    /// `"[new root]"` sentinel for `reset [new root]` and stripping any trailing
    /// `# <oneline>` comment on normal labels.
    pub fn label_name(&self) -> Option<&str> {
        match self.command {
            TodoCommand::Label => self
                .argument
                .as_deref()
                .and_then(|s| s.split_whitespace().next()),
            TodoCommand::Reset => {
                let arg = self.argument.as_deref()?.trim();
                if arg.is_empty() {
                    None
                } else if arg == "[new root]" {
                    Some("[new root]")
                } else {
                    arg.split_whitespace().next()
                }
            }
            _ => None,
        }
    }

    /// For `Exec`, returns the shell command string.
    pub fn exec_command(&self) -> Option<&str> {
        (self.command == TodoCommand::Exec)
            .then(|| self.argument.as_deref())
            .flatten()
    }

    /// For `UpdateRef`, returns the target ref name.
    pub fn ref_name(&self) -> Option<&str> {
        (self.command == TodoCommand::UpdateRef)
            .then(|| self.argument.as_deref().map(str::trim))
            .flatten()
            .filter(|s| !s.is_empty())
    }
}

/// Options controlling [`parse_todo_with_options`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TodoParseOptions {
    /// Comment prefix character (`core.commentChar`, default `'#'`).
    pub comment_char: char,
    /// When `true`, comment and blank lines are preserved as [`TodoCommand::Comment`] items
    /// instead of being skipped.
    pub preserve_comments: bool,
}

impl Default for TodoParseOptions {
    fn default() -> Self {
        TodoParseOptions {
            comment_char: '#',
            preserve_comments: false,
        }
    }
}

/// Parses a Git sequencer / interactive-rebase todo list using default options (`#` comments,
/// skipping comments and blank lines).
pub fn parse_todo(input: &str) -> Result<Vec<TodoItem>> {
    parse_todo_with_options(input, &TodoParseOptions::default())
}

/// Parses a todo list with custom [`TodoParseOptions`].
pub fn parse_todo_with_options(input: &str, options: &TodoParseOptions) -> Result<Vec<TodoItem>> {
    parse_todo_internal(input, options, None)
}

/// Parses a todo list while resolving abbreviated commit OIDs (4..40 hex chars) against `odb`.
pub fn parse_todo_with_odb(
    input: &str,
    odb: &Odb,
    options: &TodoParseOptions,
) -> Result<Vec<TodoItem>> {
    let resolver = |spec: &str| resolve_commit_prefix(odb, spec);
    parse_todo_internal(input, options, Some(&resolver))
}

/// Formats todo items into a newline-terminated todo file string.
///
/// If an item's `raw` field is non-empty, `raw` (stripped of trailing `\r`/`\n`) is emitted
/// verbatim so original short aliases, flags, and comments round-trip intact. Otherwise a
/// canonical Git 2.39.5 line is synthesized from `(command, commit, argument)`.
pub fn format_todo(items: &[TodoItem]) -> String {
    let mut out = String::new();
    for item in items {
        let line = format_todo_item(item);
        out.push_str(&line);
        out.push('\n');
    }
    out
}

/// Formats a single [`TodoItem`] without trailing newline.
pub fn format_todo_item(item: &TodoItem) -> String {
    if !item.raw.is_empty() {
        return item.raw.trim_end_matches(['\r', '\n']).to_string();
    }

    match item.command {
        TodoCommand::Comment => match item.argument.as_deref() {
            Some(s) if !s.is_empty() => {
                if s.starts_with('#') {
                    s.to_string()
                } else {
                    format!("# {}", s)
                }
            }
            _ => String::new(),
        },
        TodoCommand::Break | TodoCommand::Noop => item.command.as_str().to_string(),
        TodoCommand::Exec | TodoCommand::Label | TodoCommand::Reset | TodoCommand::UpdateRef => {
            match item.argument.as_deref() {
                Some(arg) if !arg.is_empty() => format!("{} {}", item.command.as_str(), arg),
                _ => item.command.as_str().to_string(),
            }
        }
        TodoCommand::FixupC => {
            let flag = item.flag().unwrap_or(TodoFlag::KeepMessage);
            let subj = item.subject();
            let mut s = format!("fixup {}", flag.as_str());
            if let Some(oid) = item.commit {
                s.push(' ');
                s.push_str(&oid.to_hex());
            }
            if let Some(subj) = subj {
                s.push(' ');
                s.push_str(subj);
            }
            s
        }
        TodoCommand::Merge => {
            let mut s = String::from("merge");
            if let Some(oid) = item.commit {
                let flag = item.flag().unwrap_or(TodoFlag::KeepMessage);
                s.push(' ');
                s.push_str(flag.as_str());
                s.push(' ');
                s.push_str(&oid.to_hex());
                if let Some(arg) = item.argument.as_deref() {
                    let rest = match split_leading_flag(arg) {
                        Some((_, r)) => r.trim(),
                        None => arg.trim(),
                    };
                    if !rest.is_empty() {
                        s.push(' ');
                        s.push_str(rest);
                    }
                }
            } else if let Some(arg) = item.argument.as_deref().map(str::trim) {
                if !arg.is_empty() {
                    s.push(' ');
                    s.push_str(arg);
                }
            }
            s
        }
        TodoCommand::Pick
        | TodoCommand::Reword
        | TodoCommand::Edit
        | TodoCommand::Squash
        | TodoCommand::Fixup
        | TodoCommand::Drop
        | TodoCommand::Revert => {
            let mut s = item.command.as_str().to_string();
            if let Some(oid) = item.commit {
                s.push(' ');
                s.push_str(&oid.to_hex());
            }
            if let Some(arg) = item.argument.as_deref() {
                if !arg.is_empty() {
                    s.push(' ');
                    s.push_str(arg);
                }
            }
            s
        }
    }
}

// ===========================================================================
// Internal parser implementation
// ===========================================================================

type CommitResolver<'a> = &'a dyn Fn(&str) -> Result<ObjectId>;

fn parse_todo_internal(
    input: &str,
    options: &TodoParseOptions,
    resolver: Option<CommitResolver<'_>>,
) -> Result<Vec<TodoItem>> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let body = input.strip_suffix('\n').unwrap_or(input);
    let mut items = Vec::new();

    for (idx, raw_line) in body.split('\n').enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trimmed = trim_leading_hspace(line);

        // Blank line or comment line.
        if trimmed.is_empty() || trimmed.starts_with(options.comment_char) {
            if options.preserve_comments {
                items.push(TodoItem {
                    command: TodoCommand::Comment,
                    commit: None,
                    argument: (!line.is_empty()).then_some(line.to_string()),
                    raw: line.to_string(),
                });
            }
            continue;
        }

        let (cmd_tok, rest) = split_first_token(trimmed).ok_or_else(|| {
            Error::Refused(format!("invalid line {}: {}", line_no, line))
        })?;

        let base_cmd = TodoCommand::parse_token(cmd_tok).ok_or_else(|| {
            Error::Refused(format!(
                "invalid line {}: unknown command '{}'",
                line_no, cmd_tok
            ))
        })?;

        let item = match base_cmd {
            TodoCommand::Break | TodoCommand::Noop => {
                if !rest.trim().is_empty() {
                    return Err(Error::Refused(format!(
                        "invalid line {}: {} does not accept arguments: '{}'",
                        line_no,
                        base_cmd.as_str(),
                        rest.trim()
                    )));
                }
                TodoItem {
                    command: base_cmd,
                    commit: None,
                    argument: None,
                    raw: line.to_string(),
                }
            }
            TodoCommand::Exec => {
                if rest.trim().is_empty() {
                    return Err(Error::Refused(format!(
                        "invalid line {}: missing arguments for exec",
                        line_no
                    )));
                }
                TodoItem {
                    command: TodoCommand::Exec,
                    commit: None,
                    argument: Some(rest.to_string()),
                    raw: line.to_string(),
                }
            }
            TodoCommand::Label | TodoCommand::Reset | TodoCommand::UpdateRef => {
                let arg = rest.trim();
                if arg.is_empty() {
                    return Err(Error::Refused(format!(
                        "invalid line {}: missing arguments for {}",
                        line_no,
                        base_cmd.as_str()
                    )));
                }
                TodoItem {
                    command: base_cmd,
                    commit: None,
                    argument: Some(arg.to_string()),
                    raw: line.to_string(),
                }
            }
            TodoCommand::Fixup => parse_fixup_line(line_no, line, rest, resolver)?,
            TodoCommand::Merge => {
                parse_merge_line(line_no, line, rest, options.comment_char, resolver)?
            }
            TodoCommand::Pick
            | TodoCommand::Reword
            | TodoCommand::Edit
            | TodoCommand::Squash
            | TodoCommand::Drop
            | TodoCommand::Revert => parse_commit_line(line_no, line, base_cmd, rest, resolver)?,
            TodoCommand::FixupC | TodoCommand::Comment => unreachable!(),
        };

        items.push(item);
    }

    Ok(items)
}

fn parse_commit_line(
    line_no: usize,
    line: &str,
    command: TodoCommand,
    rest: &str,
    resolver: Option<CommitResolver<'_>>,
) -> Result<TodoItem> {
    let (oid_tok, after_oid) = split_first_token(rest).ok_or_else(|| {
        Error::Refused(format!(
            "invalid line {}: missing commit for {}",
            line_no,
            command.as_str()
        ))
    })?;
    let commit = parse_commit_token(line_no, oid_tok, resolver)?;
    let subject = after_oid.trim_end();
    let argument = (!subject.is_empty()).then_some(subject.to_string());
    Ok(TodoItem {
        command,
        commit,
        argument,
        raw: line.to_string(),
    })
}

fn parse_fixup_line(
    line_no: usize,
    line: &str,
    rest: &str,
    resolver: Option<CommitResolver<'_>>,
) -> Result<TodoItem> {
    let (first_tok, after_first) = split_first_token(rest).ok_or_else(|| {
        Error::Refused(format!("invalid line {}: missing commit for fixup", line_no))
    })?;

    if first_tok.starts_with('-') {
        let flag = TodoFlag::parse_token(first_tok).ok_or_else(|| {
            Error::Refused(format!(
                "invalid line {}: unknown fixup flag '{}'",
                line_no, first_tok
            ))
        })?;
        let (oid_tok, after_oid) = split_first_token(after_first).ok_or_else(|| {
            Error::Refused(format!(
                "invalid line {}: missing commit for fixup {}",
                line_no,
                flag.as_str()
            ))
        })?;
        let commit = parse_commit_token(line_no, oid_tok, resolver)?;
        let subject = after_oid.trim_end();
        let argument = if subject.is_empty() {
            Some(flag.as_str().to_string())
        } else {
            Some(format!("{} {}", flag.as_str(), subject))
        };
        Ok(TodoItem {
            command: TodoCommand::FixupC,
            commit,
            argument,
            raw: line.to_string(),
        })
    } else {
        let commit = parse_commit_token(line_no, first_tok, resolver)?;
        let subject = after_first.trim_end();
        let argument = (!subject.is_empty()).then_some(subject.to_string());
        Ok(TodoItem {
            command: TodoCommand::Fixup,
            commit,
            argument,
            raw: line.to_string(),
        })
    }
}

fn parse_merge_line(
    line_no: usize,
    line: &str,
    rest: &str,
    comment_char: char,
    resolver: Option<CommitResolver<'_>>,
) -> Result<TodoItem> {
    let (first_tok, after_first) = split_first_token(rest).ok_or_else(|| {
        Error::Refused(format!("invalid line {}: missing arguments for merge", line_no))
    })?;

    if first_tok.starts_with('-') {
        let flag = TodoFlag::parse_token(first_tok).ok_or_else(|| {
            Error::Refused(format!(
                "invalid line {}: unknown merge flag '{}'",
                line_no, first_tok
            ))
        })?;
        let (oid_tok, after_oid) = split_first_token(after_first).ok_or_else(|| {
            Error::Refused(format!(
                "invalid line {}: missing commit for merge {}",
                line_no,
                flag.as_str()
            ))
        })?;
        let commit = parse_commit_token(line_no, oid_tok, resolver)?;
        let tail = after_oid.trim();
        let (heads_part, _) = split_merge_comment(tail, comment_char);
        if heads_part.trim().is_empty() {
            return Err(Error::Refused(format!(
                "invalid line {}: nothing to merge",
                line_no
            )));
        }
        Ok(TodoItem {
            command: TodoCommand::Merge,
            commit,
            argument: Some(format!("{} {}", flag.as_str(), tail)),
            raw: line.to_string(),
        })
    } else {
        let tail = rest.trim();
        let (heads_part, _) = split_merge_comment(tail, comment_char);
        if heads_part.trim().is_empty() {
            return Err(Error::Refused(format!(
                "invalid line {}: nothing to merge",
                line_no
            )));
        }
        Ok(TodoItem {
            command: TodoCommand::Merge,
            commit: None,
            argument: Some(tail.to_string()),
            raw: line.to_string(),
        })
    }
}

fn parse_commit_token(
    line_no: usize,
    token: &str,
    resolver: Option<CommitResolver<'_>>,
) -> Result<Option<ObjectId>> {
    if !is_valid_hex_prefix(token) {
        return Err(Error::Refused(format!(
            "invalid line {}: could not parse commit '{}'",
            line_no, token
        )));
    }
    if token.len() == 40 {
        let oid = ObjectId::from_hex(token).map_err(|_| {
            Error::Refused(format!(
                "invalid line {}: could not parse commit '{}'",
                line_no, token
            ))
        })?;
        return Ok(Some(oid));
    }
    match resolver {
        Some(resolve) => resolve(token).map(Some).map_err(|e| {
            Error::Refused(format!(
                "invalid line {}: could not resolve commit '{}': {}",
                line_no, token, e
            ))
        }),
        None => Ok(None),
    }
}

fn resolve_commit_prefix(odb: &Odb, prefix: &str) -> Result<ObjectId> {
    let matches = odb.resolve_prefix(prefix)?;
    if matches.is_empty() {
        return Err(Error::Refused(format!("unknown commit '{}'", prefix)));
    }
    if matches.len() == 1 {
        return Ok(matches[0]);
    }
    // Disambiguate toward commits just like Git's `get_oid_committish`.
    let commits: Vec<ObjectId> = matches
        .into_iter()
        .filter(|id| {
            odb.read_header(id)
                .ok()
                .flatten()
                .map(|(kind, _)| kind == ObjectKind::Commit)
                .unwrap_or(false)
        })
        .collect();
    if commits.len() == 1 {
        Ok(commits[0])
    } else {
        Err(Error::Refused(format!(
            "ambiguous commit prefix '{}'",
            prefix
        )))
    }
}

fn is_valid_hex_prefix(s: &str) -> bool {
    (MIN_ABBREV_HEX_LEN..=40).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn trim_leading_hspace(s: &str) -> &str {
    s.trim_start_matches([' ', '\t'])
}

/// Splits the first whitespace-delimited token from `s`, returning `(token, remainder_after_hspace)`.
fn split_first_token(s: &str) -> Option<(&str, &str)> {
    let s = trim_leading_hspace(s);
    if s.is_empty() {
        return None;
    }
    match s.find(|c: char| c == ' ' || c == '\t') {
        Some(pos) => Some((&s[..pos], trim_leading_hspace(&s[pos..]))),
        None => Some((s, "")),
    }
}

fn split_leading_flag(s: &str) -> Option<(TodoFlag, &str)> {
    let (tok, rest) = split_first_token(s)?;
    let flag = TodoFlag::parse_token(tok)?;
    Some((flag, rest))
}

fn extract_flag_from_raw(raw: &str) -> Option<TodoFlag> {
    let (_, rest) = split_first_token(raw)?;
    let (tok, _) = split_first_token(rest)?;
    TodoFlag::parse_token(tok)
}

/// Splits a merge argument body (`<heads> [<comment_char> <oneline>]`) into
/// `(heads_part, optional_oneline)`.
///
/// Only treats `comment_char` as starting the optional `# <oneline>` comment when it appears
/// at index 0 of the trimmed body or immediately after horizontal whitespace (`' '` or `'\t'`),
/// so labels containing `#` (e.g. `merge issue#1 # merge msg`) stay intact.
fn split_merge_comment(body: &str, comment_char: char) -> (&str, Option<&str>) {
    let trimmed = body.trim();
    if let Some(stripped) = trimmed.strip_prefix(comment_char) {
        let oneline = stripped.trim();
        return ("", (!oneline.is_empty()).then_some(oneline));
    }
    let mut prev_is_hspace = false;
    for (idx, ch) in trimmed.char_indices() {
        if ch == comment_char && prev_is_hspace {
            let before = trimmed[..idx].trim();
            let after = trimmed[idx + comment_char.len_utf8()..].trim();
            let oneline = (!after.is_empty()).then_some(after);
            return (before, oneline);
        }
        prev_is_hspace = ch == ' ' || ch == '\t';
    }
    (trimmed, None)
}
