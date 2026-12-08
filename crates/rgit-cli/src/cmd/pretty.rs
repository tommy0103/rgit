//! Pretty-printing engine for `log`, `show`, `rev-list`, and `reflog`.
//!
//! Owns:
//! - Decoration maps (`DecorateMode`, `DecorationMap`) with ANSI color support
//! - Pretty alias resolution with built-in precedence, cycle detection, and validation
//! - Lenient raw-commit header parsing (`LenientCommit`, `LenientIdent`) matching upstream
//!   Git's `split_ident_line` tolerance for corrupt author emails, sentinel dates, and
//!   64-bit / `time_t` overflow dates (`t4212`)
//! - Full CLI placeholder formatting: `i18n.commitEncoding` / `i18n.logOutputEncoding`
//!   transcoding, `%<`/`%>`/`%><`/`%>>` padding, truncation (`trunc`/`ltrunc`/`mtrunc`),
//!   space stealing, UTF-8 display widths & zero-width control/ANSI handling, `%w(...)`
//!   line wrapping, `%(trailers:...)`, `%(decorate:...)`, `%(describe:...)`, `%C(auto)`,
//!   and `--date=human` (`%ah`/`%ch`) (`t4205`).

use std::collections::{HashMap, HashSet};
use std::time::{SystemTime, UNIX_EPOCH};

use rgit_object::{Commit, ObjectId, ObjectKind, Signature, Timestamp, Tree};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, Head};
use rgit_revwalk_diff::{
    format_commit_with_context, format_timestamp, peel, timestamp_to_civil, PrettyContext,
    PrettyOptions,
};

use crate::cli_util::{abbrev_oid, peel_to_commit, peel_to_tree, CliError};
use crate::cmd::rev::{describe_commit_oid, DescribeCliOpts};
use crate::cmd::rev_list::{ref_pattern_matches, resolve_ref_entry};
use crate::repo::Repo;

const WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

// ===========================================================================
// Decorations
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecorateMode {
    No,
    Short,
    Full,
    Auto,
}

#[derive(Clone, Debug)]
struct DecorationEntry {
    full_name: String,
    short_name: String,
    is_tag: bool,
    is_remote: bool,
    is_head: bool,
    head_target: Option<String>,
}

pub(crate) struct DecorationMap {
    by_oid: HashMap<ObjectId, Vec<DecorationEntry>>,
}

impl DecorationMap {
    pub(crate) fn build(
        repo: &Repo,
        include_pats: &[String],
        exclude_pats: &[String],
    ) -> Result<Self, CliError> {
        Self::build_with_options(repo, include_pats, exclude_pats, false)
    }

    pub(crate) fn build_with_options(
        repo: &Repo,
        include_pats: &[String],
        exclude_pats: &[String],
        clear_decorations: bool,
    ) -> Result<Self, CliError> {
        let mut by_oid: HashMap<ObjectId, Vec<DecorationEntry>> = HashMap::new();
        let refs = repo.refs();
        let odb = repo.odb();

        let head = refs.read_head()?;
        let mut head_target_ref: Option<String> = None;
        match &head {
            Head::Attached { refname, id } => {
                head_target_ref = Some(refname.clone());
                if let Ok(cid) = peel_to_commit(odb, id) {
                    let short = refname
                        .strip_prefix("refs/heads/")
                        .or_else(|| refname.strip_prefix("refs/"))
                        .unwrap_or(refname)
                        .to_string();
                    by_oid.entry(cid).or_default().push(DecorationEntry {
                        full_name: refname.clone(),
                        short_name: short,
                        is_tag: false,
                        is_remote: false,
                        is_head: true,
                        head_target: Some(refname.clone()),
                    });
                }
            }
            Head::Detached { id } => {
                if let Ok(cid) = peel_to_commit(odb, id) {
                    by_oid.entry(cid).or_default().push(DecorationEntry {
                        full_name: "HEAD".to_string(),
                        short_name: "HEAD".to_string(),
                        is_tag: false,
                        is_remote: false,
                        is_head: true,
                        head_target: None,
                    });
                }
            }
            Head::Unborn { .. } => {}
        }

        for entry in refs.list("refs/")? {
            let name = entry.name().as_str();
            if head_target_ref.as_deref() == Some(name) {
                continue;
            }
            if !include_pats.is_empty() {
                if !include_pats.iter().any(|p| ref_pattern_matches(p, name)) {
                    continue;
                }
            } else if !clear_decorations && name.starts_with("refs/notes/") {
                // Upstream Git excludes `refs/notes/*` from default decorations unless
                // `--clear-decorations` or an explicit `--decorate-refs` matches them.
                continue;
            }
            if exclude_pats.iter().any(|p| ref_pattern_matches(p, name)) {
                continue;
            }
            let Some(oid) = resolve_ref_entry(refs, &entry)? else {
                continue;
            };
            let peeled = peel(odb, &oid, ObjectKind::Commit)
                .ok()
                .flatten()
                .unwrap_or(oid);
            let (is_tag, is_remote, short_name) = if let Some(s) = name.strip_prefix("refs/tags/") {
                (true, false, s.to_string())
            } else if let Some(s) = name.strip_prefix("refs/heads/") {
                (false, false, s.to_string())
            } else if let Some(s) = name.strip_prefix("refs/remotes/") {
                (false, true, s.to_string())
            } else if name.starts_with("refs/notes/") {
                (false, false, name.to_string())
            } else if let Some(s) = name.strip_prefix("refs/") {
                (false, false, s.to_string())
            } else {
                (false, false, name.to_string())
            };
            by_oid.entry(peeled).or_default().push(DecorationEntry {
                full_name: name.to_string(),
                short_name,
                is_tag,
                is_remote,
                is_head: false,
                head_target: None,
            });
        }

        Ok(DecorationMap { by_oid })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn format_for(
        &self,
        oid: &ObjectId,
        mode: DecorateMode,
        wrap_parens: bool,
        prefix: &str,
        suffix: &str,
        separator: &str,
        pointer: &str,
        tag_prefix: &str,
    ) -> String {
        self.format_for_colored(
            oid,
            mode,
            wrap_parens,
            prefix,
            suffix,
            separator,
            pointer,
            tag_prefix,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn format_for_colored(
        &self,
        oid: &ObjectId,
        mode: DecorateMode,
        wrap_parens: bool,
        prefix: &str,
        suffix: &str,
        separator: &str,
        pointer: &str,
        tag_prefix: &str,
        colored: bool,
    ) -> String {
        if mode == DecorateMode::No {
            return String::new();
        }
        let Some(entries) = self.by_oid.get(oid) else {
            return String::new();
        };
        if entries.is_empty() {
            return String::new();
        }
        let full = mode == DecorateMode::Full;
        let mut parts = Vec::with_capacity(entries.len());
        for e in entries {
            if e.is_head {
                if let Some(ref target) = e.head_target {
                    let label = if full { target } else { &e.short_name };
                    if colored {
                        parts.push(format!(
                            "\x1b[1;36mHEAD{}\x1b[m\x1b[1;32m{}\x1b[m",
                            pointer, label
                        ));
                    } else {
                        parts.push(format!("HEAD{}{}", pointer, label));
                    }
                } else if colored {
                    parts.push("\x1b[1;36mHEAD\x1b[m".to_string());
                } else {
                    parts.push("HEAD".to_string());
                }
            } else if e.is_tag {
                let label = if full { &e.full_name } else { &e.short_name };
                if colored {
                    parts.push(format!("\x1b[1;33m{}{}\x1b[m", tag_prefix, label));
                } else {
                    parts.push(format!("{}{}", tag_prefix, label));
                }
            } else {
                let label = if full { &e.full_name } else { &e.short_name };
                if colored {
                    let col = if e.is_remote { "\x1b[1;31m" } else { "\x1b[1;32m" };
                    parts.push(format!("{}{}\x1b[m", col, label));
                } else {
                    parts.push(label.to_string());
                }
            }
        }
        let sep = if colored {
            format!("\x1b[33m{}\x1b[m", separator)
        } else {
            separator.to_string()
        };
        let joined = parts.join(&sep);
        if wrap_parens {
            if colored {
                let pfx = if prefix.is_empty() {
                    String::new()
                } else {
                    format!("\x1b[33m{}\x1b[m", prefix)
                };
                let sfx = if suffix.is_empty() {
                    String::new()
                } else {
                    format!("\x1b[33m{}\x1b[m", suffix)
                };
                format!("{}{}{}", pfx, joined, sfx)
            } else {
                format!("{}{}{}", prefix, joined, suffix)
            }
        } else {
            joined
        }
    }

    pub(crate) fn is_decorated(&self, oid: &ObjectId) -> bool {
        self.by_oid
            .get(oid)
            .map(|v| !v.is_empty())
            .unwrap_or(false)
    }
}

// ===========================================================================
// Encoding helpers (`i18n.commitEncoding` / `i18n.logOutputEncoding`)
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TextEncoding {
    Utf8,
    Iso8859_1,
}

impl TextEncoding {
    pub(crate) fn parse(name: &str) -> Self {
        let norm: String = name
            .chars()
            .filter(|c| !matches!(c, '-' | '_' | ' '))
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match norm.as_str() {
            "iso88591" | "latin1" | "l1" | "iso885915" | "latin9" => TextEncoding::Iso8859_1,
            _ => TextEncoding::Utf8,
        }
    }

    pub(crate) fn for_output(config: &Config) -> Self {
        if let Some(enc) = config.get("i18n.logoutputencoding") {
            if !enc.trim().is_empty() {
                return Self::parse(&enc);
            }
        }
        if let Some(enc) = config.get("i18n.commitencoding") {
            if !enc.trim().is_empty() {
                return Self::parse(&enc);
            }
        }
        TextEncoding::Utf8
    }

    pub(crate) fn decode_to_utf8(self, bytes: &[u8]) -> String {
        match self {
            TextEncoding::Utf8 => String::from_utf8_lossy(bytes).into_owned(),
            TextEncoding::Iso8859_1 => bytes.iter().map(|&b| char::from(b)).collect(),
        }
    }

    pub(crate) fn encode_from_utf8(self, text: &str) -> Vec<u8> {
        match self {
            TextEncoding::Utf8 => text.as_bytes().to_vec(),
            TextEncoding::Iso8859_1 => {
                let mut out = Vec::with_capacity(text.len());
                for ch in text.chars() {
                    let cp = ch as u32;
                    if cp <= 0xFF {
                        out.push(cp as u8);
                    } else {
                        out.push(b'?');
                    }
                }
                out
            }
        }
    }
}

// ===========================================================================
// Lenient commit header parser (`t4212` corrupt commit tolerance)
// ===========================================================================

#[derive(Clone, Debug)]
pub(crate) struct LenientIdent {
    pub(crate) name_bytes: Vec<u8>,
    pub(crate) email_bytes: Vec<u8>,
    /// Raw ASCII timestamp digits if found by `split_ident_line`, else `None`.
    pub(crate) raw_timestamp: Option<String>,
    /// Parsed `i64` seconds (`Some(0)` if timestamp overflowed `u64`/`i64`, `None` if unparsable).
    pub(crate) timestamp: Option<i64>,
    pub(crate) tz_minutes: i16,
    /// Original raw header value bytes (for `--pretty=raw`).
    pub(crate) raw_line: Vec<u8>,
}

impl LenientIdent {
    /// Parses a commit `author` / `committer` header following Git's `split_ident_line`:
    /// - Locates the first `<` and first `>` after `<` for email/name.
    /// - Scans backwards from the end of the line past `<tz>` and `<timestamp>` digits so
    ///   corrupt suffixes like `>-<> 1112911993 -0700` still recover name, email, and date.
    /// - Unparsable dates (`totally_bogus`) produce `raw_timestamp = None, timestamp = None`.
    /// - Overflowing timestamps (`> i64::MAX`, e.g. `2^64+1` or `2^64-2`) preserve
    ///   `raw_timestamp = Some(...)` while clamping formatted `timestamp = Some(0), tz = 0`.
    pub(crate) fn parse(line: &[u8]) -> Self {
        let raw_line = line.to_vec();
        let Some(lt) = line.iter().position(|&b| b == b'<') else {
            return LenientIdent {
                name_bytes: line.to_vec(),
                email_bytes: Vec::new(),
                raw_timestamp: None,
                timestamp: None,
                tz_minutes: 0,
                raw_line,
            };
        };
        let Some(gt_rel) = line[lt + 1..].iter().position(|&b| b == b'>') else {
            let mut name_end = lt;
            while name_end > 0 && matches!(line[name_end - 1], b' ' | b'\t') {
                name_end -= 1;
            }
            return LenientIdent {
                name_bytes: line[..name_end].to_vec(),
                email_bytes: Vec::new(),
                raw_timestamp: None,
                timestamp: None,
                tz_minutes: 0,
                raw_line,
            };
        };
        let gt = lt + 1 + gt_rel;

        let mut name_end = lt;
        while name_end > 0 && matches!(line[name_end - 1], b' ' | b'\t') {
            name_end -= 1;
        }
        let name_bytes = line[..name_end].to_vec();
        let email_bytes = line[lt + 1..gt].to_vec();

        // Scan backwards after `>` to find optional `<timestamp> <tz>` matching `split_ident_line`.
        let tail = &line[gt + 1..];
        let (raw_timestamp, timestamp, tz_minutes) = parse_ident_date_tail(tail);

        LenientIdent {
            name_bytes,
            email_bytes,
            raw_timestamp,
            timestamp,
            tz_minutes,
            raw_line,
        }
    }

    pub(crate) fn name(&self, enc: TextEncoding) -> String {
        enc.decode_to_utf8(&self.name_bytes)
    }

    pub(crate) fn email(&self, enc: TextEncoding) -> String {
        enc.decode_to_utf8(&self.email_bytes)
    }

    pub(crate) fn sentinel_timestamp(&self) -> Timestamp {
        match self.timestamp {
            Some(secs) => Timestamp::new(secs, self.tz_minutes),
            None => Timestamp::new(0, 0),
        }
    }

    pub(crate) fn valid_timestamp(&self) -> Option<Timestamp> {
        self.timestamp.map(|secs| Timestamp::new(secs, self.tz_minutes))
    }

    pub(crate) fn to_signature(&self, enc: TextEncoding) -> Signature {
        Signature::new(self.name(enc), self.email(enc), self.sentinel_timestamp())
    }
}

fn parse_ident_date_tail(tail: &[u8]) -> (Option<String>, Option<i64>, i16) {
    // Trim trailing horizontal whitespace.
    let mut end = tail.len();
    while end > 0 && matches!(tail[end - 1], b' ' | b'\t' | b'\r') {
        end -= 1;
    }
    if end == 0 {
        return (None, None, 0);
    }

    // Parse timezone token at the end (e.g. `+0000`, `-0700`).
    let mut tz_start = end;
    while tz_start > 0 && tail[tz_start - 1].is_ascii_digit() {
        tz_start -= 1;
    }
    if tz_start == end {
        return (None, None, 0);
    }
    if tz_start > 0 && matches!(tail[tz_start - 1], b'+' | b'-') {
        tz_start -= 1;
    } else {
        return (None, None, 0);
    }
    let tz_slice = &tail[tz_start..end];
    if tz_slice.len() < 3 {
        return (None, None, 0);
    }

    // Require whitespace before timezone.
    let mut date_end = tz_start;
    if date_end == 0 || !matches!(tail[date_end - 1], b' ' | b'\t') {
        return (None, None, 0);
    }
    while date_end > 0 && matches!(tail[date_end - 1], b' ' | b'\t') {
        date_end -= 1;
    }

    // Parse all-digit timestamp token before timezone.
    let mut date_start = date_end;
    while date_start > 0 && tail[date_start - 1].is_ascii_digit() {
        date_start -= 1;
    }
    if date_start == date_end {
        return (None, None, 0);
    }
    // Check optional leading '-' or ensure preceded by whitespace/start of tail/'>'.
    if date_start > 0 && !matches!(tail[date_start - 1], b' ' | b'\t') {
        return (None, None, 0);
    }

    let raw_ts = String::from_utf8_lossy(&tail[date_start..date_end]).into_owned();
    let tz_mins = parse_tz_bytes(tz_slice).unwrap_or(0);

    // Git's `parse_timestamp` / `show_date`: reject u64 overflow AND signed `time_t` (`i64`) overflow.
    match raw_ts.parse::<i64>() {
        Ok(secs) => (Some(raw_ts), Some(secs), tz_mins),
        Err(_) => (Some(raw_ts), Some(0), 0),
    }
}

fn parse_tz_bytes(s: &[u8]) -> Option<i16> {
    if s.len() < 5 {
        return None;
    }
    let sign: i16 = match s[0] {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let hh = std::str::from_utf8(&s[1..3]).ok()?.parse::<i16>().ok()?;
    let mm = std::str::from_utf8(&s[3..5]).ok()?.parse::<i16>().ok()?;
    Some(sign * (hh * 60 + mm))
}

#[derive(Clone, Debug)]
pub(crate) struct LenientCommit {
    pub(crate) tree: Option<ObjectId>,
    pub(crate) parents: Vec<ObjectId>,
    pub(crate) author: LenientIdent,
    pub(crate) committer: LenientIdent,
    pub(crate) extra_headers: Vec<(String, String)>,
    pub(crate) message_bytes: Vec<u8>,
}

impl LenientCommit {
    pub(crate) fn parse(payload: &[u8]) -> Self {
        let mut tree = None;
        let mut parents = Vec::new();
        let mut author = None;
        let mut committer = None;
        let mut extra_headers = Vec::new();

        let mut cursor = 0usize;
        while cursor < payload.len() {
            if payload[cursor] == b'\n' {
                cursor += 1;
                break;
            }
            let nl_rel = payload[cursor..]
                .iter()
                .position(|&b| b == b'\n')
                .unwrap_or(payload.len() - cursor);
            let line = &payload[cursor..cursor + nl_rel];
            cursor += nl_rel;
            if cursor < payload.len() && payload[cursor] == b'\n' {
                cursor += 1;
            }

            let (key_bytes, val_first) = match line.iter().position(|&b| b == b' ') {
                Some(sp) => (&line[..sp], &line[sp + 1..]),
                None => (line, &[][..]),
            };
            let mut val_bytes = val_first.to_vec();
            while cursor < payload.len() && payload[cursor] == b' ' {
                let cont_nl = payload[cursor..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .unwrap_or(payload.len() - cursor);
                val_bytes.push(b'\n');
                val_bytes.extend_from_slice(&payload[cursor + 1..cursor + cont_nl]);
                cursor += cont_nl;
                if cursor < payload.len() && payload[cursor] == b'\n' {
                    cursor += 1;
                }
            }

            match key_bytes {
                b"tree" => {
                    if let Ok(hex) = std::str::from_utf8(&val_bytes) {
                        if let Ok(oid) = ObjectId::from_hex(hex.trim()) {
                            tree = Some(oid);
                        }
                    }
                }
                b"parent" => {
                    if let Ok(hex) = std::str::from_utf8(&val_bytes) {
                        if let Ok(oid) = ObjectId::from_hex(hex.trim()) {
                            parents.push(oid);
                        }
                    }
                }
                b"author" => {
                    if author.is_none() {
                        author = Some(LenientIdent::parse(&val_bytes));
                    }
                }
                b"committer" => {
                    if committer.is_none() {
                        committer = Some(LenientIdent::parse(&val_bytes));
                    }
                }
                _ => {
                    extra_headers.push((
                        String::from_utf8_lossy(key_bytes).into_owned(),
                        String::from_utf8_lossy(&val_bytes).into_owned(),
                    ));
                }
            }
        }

        let empty_ident = LenientIdent {
            name_bytes: Vec::new(),
            email_bytes: Vec::new(),
            raw_timestamp: None,
            timestamp: None,
            tz_minutes: 0,
            raw_line: Vec::new(),
        };

        LenientCommit {
            tree,
            parents,
            author: author.unwrap_or_else(|| empty_ident.clone()),
            committer: committer.unwrap_or(empty_ident),
            extra_headers,
            message_bytes: payload[cursor..].to_vec(),
        }
    }

    pub(crate) fn encoding(&self) -> Option<&str> {
        self.extra_headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("encoding"))
            .map(|(_, v)| v.as_str())
    }

    pub(crate) fn commit_encoding(&self) -> TextEncoding {
        self.encoding()
            .map(TextEncoding::parse)
            .unwrap_or(TextEncoding::Utf8)
    }

    pub(crate) fn message_utf8(&self) -> String {
        self.commit_encoding().decode_to_utf8(&self.message_bytes)
    }

    pub(crate) fn committer_time(&self) -> i64 {
        self.committer.timestamp.unwrap_or(0)
    }

    pub(crate) fn to_compat_commit(&self) -> Commit {
        let enc = self.commit_encoding();
        Commit::new(
            self.tree.unwrap_or_else(ObjectId::null),
            self.parents.clone(),
            self.author.to_signature(enc),
            self.committer.to_signature(enc),
            self.extra_headers.clone(),
            self.message_utf8(),
        )
    }
}

/// Validates a raw commit object's `author` and `committer` headers strictly for `git fsck`.
/// Returns an upstream-compatible error description if invalid (matching `t4212.2`).
pub(crate) fn validate_commit_ident_headers_fsck(oid: &ObjectId, payload: &[u8]) -> Vec<String> {
    let mut errs = Vec::new();
    let mut cursor = 0usize;
    while cursor < payload.len() {
        if payload[cursor] == b'\n' {
            break;
        }
        let nl_rel = payload[cursor..]
            .iter()
            .position(|&b| b == b'\n')
            .unwrap_or(payload.len() - cursor);
        let line = &payload[cursor..cursor + nl_rel];
        cursor += nl_rel;
        if cursor < payload.len() && payload[cursor] == b'\n' {
            cursor += 1;
        }
        let Some(sp) = line.iter().position(|&b| b == b' ') else {
            continue;
        };
        let key = &line[..sp];
        let val = &line[sp + 1..];
        if key == b"author" || key == b"committer" {
            if let Some(msg) = check_strict_ident_line(val) {
                errs.push(format!("error in commit {}: {}", oid, msg));
            }
        }
    }
    errs
}

fn check_strict_ident_line(val: &[u8]) -> Option<&'static str> {
    let Some(lt) = val.iter().position(|&b| b == b'<') else {
        return Some("missingEmail: invalid author/committer line - missing email");
    };
    if val[..lt].contains(&b'>') {
        return Some("badName: invalid author/committer line - bad name");
    }
    let gt_rel = val[lt + 1..].iter().position(|&b| b == b'>');
    let Some(gt_rel) = gt_rel else {
        return Some("badEmail: invalid author/committer line - bad email");
    };
    let gt = lt + 1 + gt_rel;
    if val[lt + 1..gt].contains(&b'<') {
        return Some("badEmail: invalid author/committer line - bad email");
    }
    // Immediately after '>' must be a single ASCII space before timestamp.
    if val.get(gt + 1) != Some(&b' ') {
        return Some(
            "missingSpaceBeforeDate: invalid author/committer line - missing space before date",
        );
    }
    let after_sp = &val[gt + 2..];
    let Some(ts_sp) = after_sp.iter().position(|&b| b == b' ') else {
        return Some("badDate: invalid author/committer line - bad date");
    };
    let ts_bytes = &after_sp[..ts_sp];
    if ts_bytes.is_empty() || !ts_bytes.iter().all(|b| b.is_ascii_digit()) {
        return Some("badDate: invalid author/committer line - bad date");
    }
    if std::str::from_utf8(ts_bytes)
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .is_none()
    {
        return Some("badDateOverflow: invalid author/committer line - date causes integer overflow");
    }
    let tz = &after_sp[ts_sp + 1..];
    if tz.len() != 5 || !matches!(tz[0], b'+' | b'-') || !tz[1..].iter().all(|b| b.is_ascii_digit())
    {
        return Some("badTimezone: invalid author/committer line - bad time zone");
    }
    None
}

// ===========================================================================
// Pretty alias resolution & validation
// ===========================================================================

pub(crate) fn is_builtin_pretty_name(s: &str) -> bool {
    matches!(
        s,
        "oneline" | "short" | "medium" | "full" | "fuller" | "raw" | "email" | "reference"
    )
}

/// Resolves `pretty.<name>` aliases from config with built-in precedence, cycle detection,
/// and invalid format rejection matching upstream Git's `get_commit_format`.
pub(crate) fn resolve_pretty_alias_checked(config: &Config, name: &str) -> Result<String, CliError> {
    let mut cur = name.to_string();
    let mut visited: HashSet<String> = HashSet::new();

    loop {
        if is_builtin_pretty_name(&cur)
            || cur.starts_with("format:")
            || cur.starts_with("tformat:")
            || cur.is_empty()
        {
            return Ok(cur);
        }
        // Raw placeholder templates containing `%` (e.g. `--pretty="%H %d"`, `--pretty="%(trailers)"`)
        // are treated as user-defined `tformat:` specs directly.
        if cur.contains('%') {
            return Ok(cur);
        }

        if !visited.insert(cur.clone()) {
            return Err(CliError::fatal(format!(
                "circular alias for pretty format: '{}'",
                name
            )));
        }

        let key = format!("pretty.{}", cur);
        match config.get(&key) {
            Some(val) => cur = val,
            None => {
                return Err(CliError::fatal(format!(
                    "invalid --pretty format: {}",
                    name
                )));
            }
        }
    }
}

/// Non-failing wrapper used by callers that have already validated or only inspect resolved names.
pub(crate) fn resolve_pretty_alias(config: &Config, name: &str) -> String {
    resolve_pretty_alias_checked(config, name).unwrap_or_else(|_| name.to_string())
}

// ===========================================================================
// Tabs, notes, escaping & dates
// ===========================================================================

pub(crate) fn expand_tabs_in_text(text: &str, tabwidth: usize) -> String {
    if tabwidth == 0 || !text.contains('\t') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + 16);
    for (idx, line) in text.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let mut col = 0usize;
        for ch in line.chars() {
            if ch == '\t' {
                let spaces = tabwidth - (col % tabwidth);
                for _ in 0..spaces {
                    out.push(' ');
                }
                col += spaces;
            } else {
                out.push(ch);
                col += 1;
            }
        }
    }
    out
}

pub(crate) fn escape_percent(s: &str) -> String {
    if s.contains('%') {
        s.replace('%', "%%")
    } else {
        s.to_string()
    }
}

/// Returns true if a resolved pretty format string contains any decoration placeholder
/// (`%d`, `%D`, `%(decorate...)`, with optional `+`/`-`/` ` magic prefix).
pub(crate) fn contains_decoration_placeholder(spec: &str) -> bool {
    let bytes = spec.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'%' {
                i += 1;
                continue;
            }
            if i < bytes.len() && matches!(bytes[i], b'+' | b'-' | b' ') {
                i += 1;
            }
            if i < bytes.len()
                && (matches!(bytes[i], b'd' | b'D') || spec[i..].starts_with("(decorate"))
            {
                return true;
            }
        } else {
            i += 1;
        }
    }
    false
}

fn read_commit_note(repo: &Repo, oid: &ObjectId, notes_ref: Option<&str>) -> Option<String> {
    let refname = notes_ref
        .map(str::to_string)
        .or_else(|| repo.config().get("notes.displayref"))
        .or_else(|| repo.config().get("core.notesref"))
        .unwrap_or_else(|| "refs/notes/commits".to_string());
    let full_ref = if refname.starts_with("refs/") {
        refname
    } else {
        format!("refs/notes/{}", refname)
    };
    let notes_tip = repo.refs().resolve(&full_ref).ok().flatten()?;
    let tree_id = peel_to_tree(repo.odb(), &notes_tip).ok()?;
    let hex = oid.to_hex();
    for candidate in [
        hex.clone(),
        format!("{}/{}", &hex[..2], &hex[2..]),
        format!("{}/{}/{}", &hex[..2], &hex[2..4], &hex[4..]),
    ] {
        if let Ok(Some(blob_id)) = lookup_tree_path_oid(repo.odb(), &tree_id, &candidate) {
            if let Ok(Some(obj)) = repo.odb().read(&blob_id) {
                if obj.kind() == ObjectKind::Blob {
                    return Some(String::from_utf8_lossy(obj.data()).into_owned());
                }
            }
        }
    }
    None
}

pub(crate) fn lookup_tree_path_oid(
    odb: &Odb,
    root_tree: &ObjectId,
    path: &str,
) -> Result<Option<ObjectId>, CliError> {
    let mut cur = *root_tree;
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    for (idx, part) in parts.iter().enumerate() {
        let Some(obj) = odb.read(&cur)? else {
            return Ok(None);
        };
        if obj.kind() != ObjectKind::Tree {
            return Ok(None);
        }
        let tree = Tree::parse(obj.data())?;
        let Some(ent) = tree.entries().iter().find(|e| e.name() == part.as_bytes()) else {
            return Ok(None);
        };
        if idx + 1 == parts.len() {
            return Ok(Some(*ent.id()));
        }
        cur = *ent.id();
    }
    Ok(Some(cur))
}

fn current_unix_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Formats a timestamp for CLI pretty output, extending `rgit_revwalk_diff::format_timestamp`
/// with `human` (`--date=human` / `%ah` / `%ch`).
pub(crate) fn format_timestamp_cli(
    ts: &Timestamp,
    date_format: &str,
    now_seconds: Option<i64>,
) -> Result<String, CliError> {
    let base = date_format.strip_suffix("-local").unwrap_or(date_format);
    if base == "human" {
        let now = now_seconds.unwrap_or_else(current_unix_seconds);
        let now_dt = timestamp_to_civil(&Timestamp::new(now, 0));
        let dt = timestamp_to_civil(ts);
        let diff = now.saturating_sub(ts.seconds());
        let same_year = dt.year == now_dt.year;
        let near_past = (0..=180 * 86_400).contains(&diff);

        if (0..5 * 86_400).contains(&diff) {
            return Ok(format!(
                "{} {:02}:{:02}",
                WEEKDAYS[dt.weekday as usize], dt.hour, dt.minute
            ));
        }
        if same_year || near_past {
            return Ok(format!(
                "{} {} {} {:02}:{:02}",
                WEEKDAYS[dt.weekday as usize],
                MONTHS[(dt.month - 1) as usize],
                dt.day,
                dt.hour,
                dt.minute
            ));
        }
        return Ok(format!(
            "{} {} {}",
            MONTHS[(dt.month - 1) as usize],
            dt.day,
            dt.year
        ));
    }
    Ok(format_timestamp(ts, date_format, now_seconds)?)
}

// ===========================================================================
// Trailers (`%(trailers[:options])`)
// ===========================================================================

#[derive(Clone, Debug)]
enum TrailerItem {
    Trailer {
        key: String,
        value: String,
    },
    NonTrailer(String),
}

fn is_blank_line_str(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, b' ' | b'\t' | b'\r'))
}

fn unfold_value(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut lines = s.split('\n');
    if let Some(first) = lines.next() {
        out.push_str(first);
    }
    for cont in lines {
        out.push(' ');
        out.push_str(cont.trim_start_matches([' ', '\t']));
    }
    out
}

fn parse_trailer_block(msg: &str) -> Vec<TrailerItem> {
    let lines: Vec<&str> = msg.split('\n').map(|l| l.trim_end_matches('\r')).collect();
    // Skip trailing blank lines.
    let mut end = lines.len();
    while end > 0 && is_blank_line_str(lines[end - 1]) {
        end -= 1;
    }
    if end == 0 {
        return Vec::new();
    }

    // Locate the start of the last paragraph (first non-blank line after the last blank line).
    let mut start = end;
    while start > 0 && !is_blank_line_str(lines[start - 1]) {
        start -= 1;
    }
    // Single-paragraph commit message (subject only, no blank line before it) has no trailer block.
    if start == 0 {
        return Vec::new();
    }

    let block = &lines[start..end];
    let mut items: Vec<TrailerItem> = Vec::new();
    let mut trailer_count = 0usize;
    let mut non_trailer_count = 0usize;

    for &line in block {
        if (line.starts_with(' ') || line.starts_with('\t')) && !items.is_empty() {
            match items.last_mut().unwrap() {
                TrailerItem::Trailer { value, .. } => {
                    value.push('\n');
                    value.push_str(line);
                }
                TrailerItem::NonTrailer(raw) => {
                    raw.push('\n');
                    raw.push_str(line);
                }
            }
            continue;
        }

        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let valid_key = !key.is_empty()
                && key
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-');
            if valid_key {
                trailer_count += 1;
                items.push(TrailerItem::Trailer {
                    key: key.to_string(),
                    value: v.trim_start_matches([' ', '\t']).to_string(),
                });
                continue;
            }
        }
        non_trailer_count += 1;
        items.push(TrailerItem::NonTrailer(line.to_string()));
    }

    // Match Git's trailer block heuristic: must contain at least one trailer, and
    // trailers must be at least 25% of logical lines in the paragraph.
    if trailer_count == 0 || trailer_count * 3 < non_trailer_count {
        return Vec::new();
    }

    items
}

fn unescape_hex_escapes(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 3 < bytes.len() && bytes[i + 1] == b'x' {
            if let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 2]), hex_nibble(bytes[i + 3])) {
                let b = (hi << 4) | lo;
                out.push(char::from(b));
                i += 4;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn parse_bool_opt(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "yes" | "true" | "1" | "on" => Some(true),
        "no" | "false" | "0" | "off" => Some(false),
        _ => None,
    }
}

/// Evaluates `%(trailers)` or `%(trailers:...)`. Returns `None` if an option is invalid
/// (caller then emits the literal placeholder text).
fn format_trailers_placeholder(msg: &str, opts_str: Option<&str>) -> Option<String> {
    let mut only_explicit: Option<bool> = None;
    let mut unfold = false;
    let mut key_only = false;
    let mut value_only = false;
    let mut filter_keys: Vec<String> = Vec::new();
    let mut custom_sep: Option<String> = None;
    let mut kv_sep: Option<String> = None;

    if let Some(raw) = opts_str {
        if !raw.is_empty() {
            for part in raw.split(',') {
                if part == "only" {
                    only_explicit = Some(true);
                } else if let Some(v) = part.strip_prefix("only=") {
                    only_explicit = Some(parse_bool_opt(v)?);
                } else if part == "unfold" {
                    unfold = true;
                } else if let Some(v) = part.strip_prefix("unfold=") {
                    unfold = parse_bool_opt(v)?;
                } else if part == "keyonly" {
                    key_only = true;
                } else if let Some(v) = part.strip_prefix("keyonly=") {
                    key_only = parse_bool_opt(v)?;
                } else if part == "valueonly" {
                    value_only = true;
                } else if let Some(v) = part.strip_prefix("valueonly=") {
                    value_only = parse_bool_opt(v)?;
                } else if let Some(k) = part.strip_prefix("key=") {
                    let norm = k.trim_end_matches(':').to_ascii_lowercase();
                    filter_keys.push(norm);
                } else if let Some(s) = part.strip_prefix("separator=") {
                    custom_sep = Some(unescape_hex_escapes(s));
                } else if let Some(s) = part.strip_prefix("key_value_separator=") {
                    kv_sep = Some(unescape_hex_escapes(s));
                } else {
                    // Invalid option (including bare `key` without `=`).
                    return None;
                }
            }
        }
    }

    let effective_only = only_explicit.unwrap_or(!filter_keys.is_empty());
    let items = parse_trailer_block(msg);
    let mut rendered: Vec<String> = Vec::new();

    for item in items {
        match item {
            TrailerItem::NonTrailer(raw) => {
                if effective_only {
                    continue;
                }
                let text = if unfold { unfold_value(&raw) } else { raw };
                rendered.push(text);
            }
            TrailerItem::Trailer { key, value } => {
                if !filter_keys.is_empty()
                    && !filter_keys.iter().any(|fk| fk == &key.to_ascii_lowercase())
                {
                    continue;
                }
                let val = if unfold { unfold_value(&value) } else { value };
                if key_only && value_only {
                    rendered.push(String::new());
                } else if key_only {
                    rendered.push(key);
                } else if value_only {
                    rendered.push(val);
                } else {
                    let sep = kv_sep.as_deref().unwrap_or(": ");
                    rendered.push(format!("{}{}{}", key, sep, val));
                }
            }
        }
    }

    if rendered.is_empty() {
        return Some(String::new());
    }

    if let Some(sep) = custom_sep {
        Some(rendered.join(&sep))
    } else {
        Some(format!("{}\n", rendered.join("\n")))
    }
}

// ===========================================================================
// `%(describe[:options])`
// ===========================================================================

fn format_describe_placeholder(
    repo: &Repo,
    oid: &ObjectId,
    opts_str: Option<&str>,
) -> Option<String> {
    let mut dopts = DescribeCliOpts::default();
    if let Some(raw) = opts_str {
        if !raw.is_empty() {
            for part in raw.split(',') {
                if part == "tags" {
                    dopts.use_tags = true;
                } else if let Some(v) = part.strip_prefix("tags=") {
                    dopts.use_tags = parse_bool_opt(v)?;
                } else if let Some(m) = part.strip_prefix("match=") {
                    dopts.match_pats.push(m.to_string());
                } else if let Some(e) = part.strip_prefix("exclude=") {
                    dopts.exclude_pats.push(e.to_string());
                } else if let Some(a) = part.strip_prefix("abbrev=") {
                    dopts.abbrev = Some(a.parse::<usize>().ok()?);
                } else {
                    return None;
                }
            }
        }
    }

    let described = describe_commit_oid(repo, oid, &dopts).ok().flatten().unwrap_or_default();
    Some(described)
}

// ===========================================================================
// UTF-8 display widths, padding, truncation, space stealing & wrapping
// ===========================================================================

fn is_combining_mark(ch: char) -> bool {
    let c = ch as u32;
    matches!(
        c,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

fn is_wide_char(ch: char) -> bool {
    let c = ch as u32;
    matches!(
        c,
        0x1100..=0x115F
            | 0x2329..=0x232A
            | 0x2E80..=0x303E
            | 0x3040..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6F
            | 0xFF00..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x20000..=0x2FFFD
            | 0x30000..=0x3FFFD
    )
}

/// Display width of a single Unicode scalar value (control chars & combining marks = 0).
fn char_display_width(ch: char) -> usize {
    let c = ch as u32;
    if c < 0x20 || c == 0x7F || (0x80..=0x9F).contains(&c) || is_combining_mark(ch) {
        0
    } else if is_wide_char(ch) {
        2
    } else {
        1
    }
}

/// If `s` begins with an ANSI CSI sequence (`\x1b[...<0x40..=0x7e>`), returns its byte length.
fn ansi_escape_len(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.len() >= 2 && bytes[0] == 0x1b && bytes[1] == b'[' {
        let mut i = 2;
        while i < bytes.len() {
            if (0x40..=0x7E).contains(&bytes[i]) {
                return Some(i + 1);
            }
            i += 1;
        }
    }
    None
}

/// Tokenizes a string into display atoms (either an ANSI escape sequence of width 0 or a char).
fn display_atoms(s: &str) -> Vec<(&str, usize)> {
    let mut atoms = Vec::new();
    let mut i = 0;
    while i < s.len() {
        if let Some(esc_len) = ansi_escape_len(&s[i..]) {
            atoms.push((&s[i..i + esc_len], 0));
            i += esc_len;
        } else {
            let ch = s[i..].chars().next().unwrap();
            let clen = ch.len_utf8();
            atoms.push((&s[i..i + clen], char_display_width(ch)));
            i += clen;
        }
    }
    atoms
}

pub(crate) fn display_width(s: &str) -> usize {
    display_atoms(s).iter().map(|&(_, w)| w).sum()
}

fn current_line_width(buf: &str, first_line_offset: usize) -> usize {
    match buf.rfind('\n') {
        Some(pos) => display_width(&buf[pos + 1..]),
        None => first_line_offset + display_width(buf),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlushType {
    Left,
    Right,
    RightAndSteal,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TruncMode {
    None,
    Right,
    Left,
    Middle,
}

#[derive(Clone, Copy, Debug)]
struct PaddingSpec {
    flush: FlushType,
    absolute_col: bool,
    width: i32,
    trunc: TruncMode,
}

/// Parses `%<...`, `%>...`, `%><...`, `%>>...` starting at `tpl[start..]` where `tpl[start]` is
/// `'<'` or `'>'`. Returns `Some((spec, bytes_consumed_from_start))` on valid directive, or `None`
/// on invalid/overflowing directive (caller then emits literal `%...`).
fn parse_padding_spec(s: &str) -> Option<(PaddingSpec, usize)> {
    let bytes = s.as_bytes();
    let (flush, mut idx) = if s.starts_with("><") {
        (FlushType::Both, 2)
    } else if s.starts_with(">>") {
        (FlushType::RightAndSteal, 2)
    } else if s.starts_with('<') {
        (FlushType::Left, 1)
    } else if s.starts_with('>') {
        (FlushType::Right, 1)
    } else {
        return None;
    };

    let absolute_col = if bytes.get(idx) == Some(&b'|') {
        idx += 1;
        true
    } else {
        false
    };

    if bytes.get(idx) != Some(&b'(') {
        return None;
    }
    idx += 1;
    let close_rel = s[idx..].find(')')?;
    let inside = &s[idx..idx + close_rel];
    let total_consumed = idx + close_rel + 1;

    let (num_str, trunc) = match inside.split_once(',') {
        Some((n, t)) => {
            let tm = match t {
                "trunc" => TruncMode::Right,
                "ltrunc" => TruncMode::Left,
                "mtrunc" => TruncMode::Middle,
                _ => return None,
            };
            (n, tm)
        }
        None => (inside, TruncMode::None),
    };

    if num_str.is_empty() {
        return None;
    }
    // Reject overflowing widths (> i32::MAX or < i32::MIN).
    let width = num_str.parse::<i32>().ok()?;
    if !absolute_col && width < 0 {
        return None;
    }

    Some((
        PaddingSpec {
            flush,
            absolute_col,
            width,
            trunc,
        },
        total_consumed,
    ))
}

fn truncate_display(s: &str, max_width: usize, mode: TruncMode) -> String {
    let atoms = display_atoms(s);
    let total_w: usize = atoms.iter().map(|&(_, w)| w).sum();
    if total_w <= max_width {
        return s.to_string();
    }
    if max_width <= 2 {
        return "..".to_string();
    }

    match mode {
        TruncMode::None => s.to_string(),
        TruncMode::Right => {
            let keep = max_width - 2;
            let mut out = String::new();
            let mut acc = 0usize;
            for (tok, w) in &atoms {
                if acc + w > keep {
                    break;
                }
                out.push_str(tok);
                acc += w;
            }
            while acc < keep {
                out.push(' ');
                acc += 1;
            }
            out.push_str("..");
            out
        }
        TruncMode::Left => {
            let keep = max_width - 2;
            let mut tail_atoms: Vec<&str> = Vec::new();
            let mut acc = 0usize;
            for (tok, w) in atoms.iter().rev() {
                if acc + w > keep {
                    break;
                }
                tail_atoms.push(tok);
                acc += w;
            }
            tail_atoms.reverse();
            let mut out = String::from("..");
            while acc < keep {
                out.push(' ');
                acc += 1;
            }
            for tok in tail_atoms {
                out.push_str(tok);
            }
            out
        }
        TruncMode::Middle => {
            let keep = max_width - 2;
            let left_keep = keep / 2;
            let right_keep = keep - left_keep;

            let mut out = String::new();
            let mut l_acc = 0usize;
            for (tok, w) in &atoms {
                if l_acc + w > left_keep {
                    break;
                }
                out.push_str(tok);
                l_acc += w;
            }
            while l_acc < left_keep {
                out.push(' ');
                l_acc += 1;
            }
            out.push_str("..");

            let mut right_atoms: Vec<&str> = Vec::new();
            let mut r_acc = 0usize;
            for (tok, w) in atoms.iter().rev() {
                if r_acc + w > right_keep {
                    break;
                }
                right_atoms.push(tok);
                r_acc += w;
            }
            right_atoms.reverse();
            while r_acc < right_keep {
                out.push(' ');
                r_acc += 1;
            }
            for tok in right_atoms {
                out.push_str(tok);
            }
            out
        }
    }
}

/// Splits `s` into `(prefix, suffix)` where `prefix` has display width up to `prefix_w`
/// (taking complete atoms without splitting ANSI escapes or UTF-8 chars).
fn split_at_display_width(s: &str, prefix_w: usize) -> (String, String) {
    let atoms = display_atoms(s);
    let mut left = String::new();
    let mut right = String::new();
    let mut acc = 0usize;
    let mut in_right = false;
    for (tok, w) in atoms {
        if !in_right && acc + w <= prefix_w {
            left.push_str(tok);
            acc += w;
        } else {
            in_right = true;
            right.push_str(tok);
        }
    }
    (left, right)
}

fn terminal_columns() -> i32 {
    std::env::var("COLUMNS")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .filter(|&c| c > 0)
        .unwrap_or(80)
}

/// Applies padding, alignment, truncation, and optional space stealing for one formatted atom.
fn apply_padding(
    out: &mut String,
    spec: PaddingSpec,
    item: &str,
    item_magic: Option<u8>,
    first_line_offset: usize,
) {
    let target_padding: isize = if spec.absolute_col {
        let target_col = if spec.width <= 0 {
            terminal_columns().saturating_add(spec.width)
        } else {
            spec.width
        };
        let cur_col = current_line_width(out, first_line_offset) as isize;
        (target_col as isize) - cur_col
    } else {
        spec.width as isize
    };

    // Determine magic prefix byte (only emitted when item is non-empty, except '-' which trims).
    let magic_char: Option<char> = match item_magic {
        Some(b'+') if !item.is_empty() => Some('\n'),
        Some(b' ') if !item.is_empty() => Some(' '),
        _ => None,
    };

    if spec.flush == FlushType::RightAndSteal {
        // Count trailing ASCII spaces on the current line in `out`.
        let line_start = out.rfind('\n').map(|p| p + 1).unwrap_or(0);
        let avail_spaces = out[line_start..]
            .as_bytes()
            .iter()
            .rev()
            .take_while(|&&b| b == b' ')
            .count();

        let item_w = display_width(item);
        if (item_w as isize) > target_padding {
            let max_total_w = (target_padding + avail_spaces as isize).max(0) as usize;
            let effective_item = if spec.trunc != TruncMode::None
                && max_total_w > 0
                && item_w > max_total_w
            {
                truncate_display(item, max_total_w, spec.trunc)
            } else {
                item.to_string()
            };
            let eff_w = display_width(&effective_item);
            let excess = (eff_w as isize - target_padding).max(0) as usize;
            let stolen = excess.min(avail_spaces);

            // Remove `stolen` trailing spaces from `out`.
            out.truncate(out.len() - stolen);

            if let Some(mc) = magic_char {
                let keep_after = target_padding.max(0) as usize;
                let before_w = eff_w.saturating_sub(keep_after).min(stolen);
                let (before, after) = split_at_display_width(&effective_item, before_w);
                out.push_str(&before);
                out.push(mc);
                out.push_str(&after);
            } else {
                out.push_str(&effective_item);
            }
            return;
        }
        // Item fits within target_padding: fall through to right-align (with magic applied before pad).
    }

    // Standard flush (`Left`, `Right`, `Both`, or `RightAndSteal` when item fits).
    // Upstream Git (`pretty.c:format_and_pad_commit`) applies the magic modifier (`+`/`-`/` `)
    // to `out` BEFORE padding/aligning/truncating `item` itself into `target_padding`.
    if item_magic == Some(b'-') && item.is_empty() {
        while out.ends_with('\n') {
            out.pop();
        }
    }
    if let Some(mc) = magic_char {
        out.push(mc);
    }

    if target_padding <= 0 {
        out.push_str(item);
        return;
    }

    let pad_w = target_padding as usize;
    let cur_w = display_width(item);

    if cur_w > pad_w {
        if spec.trunc != TruncMode::None {
            out.push_str(&truncate_display(item, pad_w, spec.trunc));
        } else {
            out.push_str(item);
        }
        return;
    }

    let diff = pad_w - cur_w;
    match spec.flush {
        FlushType::Left => {
            out.push_str(item);
            for _ in 0..diff {
                out.push(' ');
            }
        }
        FlushType::Right | FlushType::RightAndSteal => {
            for _ in 0..diff {
                out.push(' ');
            }
            out.push_str(item);
        }
        FlushType::Both => {
            let left_pad = diff / 2;
            let right_pad = diff - left_pad;
            for _ in 0..left_pad {
                out.push(' ');
            }
            out.push_str(item);
            for _ in 0..right_pad {
                out.push(' ');
            }
        }
    }
}

/// Parses `%w([w[,i1[,i2]]])` starting right after `w`. Rejects overflowing `i32` arguments.
fn parse_wrap_spec(s: &str) -> Option<(usize, usize, usize, usize)> {
    if !s.starts_with('(') {
        return None;
    }
    let close = s[1..].find(')')?;
    let inside = &s[1..1 + close];
    let consumed = 1 + close + 1;

    if inside.is_empty() {
        return Some((0, 0, 0, consumed));
    }
    let parts: Vec<&str> = inside.split(',').collect();
    if parts.len() > 3 {
        return None;
    }
    let parse_nonneg_i32 = |p: &str| -> Option<usize> {
        if p.is_empty() {
            return Some(0);
        }
        let v = p.parse::<i32>().ok()?;
        if v < 0 {
            return None;
        }
        Some(v as usize)
    };
    let w = parse_nonneg_i32(parts[0])?;
    let i1 = if parts.len() >= 2 {
        parse_nonneg_i32(parts[1])?
    } else {
        0
    };
    let i2 = if parts.len() >= 3 {
        parse_nonneg_i32(parts[2])?
    } else {
        0
    };
    Some((w, i1, i2, consumed))
}

/// Wraps `text` matching Git's `strbuf_add_wrapped_text(buf, text, indent1, indent2, width)`.
fn wrap_text(text: &str, width: usize, indent1: usize, indent2: usize) -> String {
    if width == 0 && indent1 == 0 && indent2 == 0 {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + 16);
    let mut first_overall = true;

    for (line_idx, raw_line) in text.split('\n').enumerate() {
        if line_idx > 0 {
            out.push('\n');
        }
        if raw_line.is_empty() {
            first_overall = false;
            continue;
        }

        let mut remaining = raw_line;
        let mut first_subline = true;
        while !remaining.is_empty() {
            let indent = if first_overall && first_subline {
                indent1
            } else {
                indent2
            };
            if !first_subline {
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }

            // Strip leading spaces when wrapping (matching Git's `strbuf_add_wrapped_text`).
            let trimmed = remaining.trim_start_matches(' ');
            if trimmed.is_empty() {
                break;
            }
            if width == 0 {
                out.push_str(trimmed);
                break;
            }

            let max_content = width.saturating_sub(indent);
            let total_w = display_width(trimmed);
            if total_w <= max_content {
                out.push_str(trimmed);
                break;
            }

            // Find the last space break that fits within `max_content`, or else the first space.
            let mut last_fit_space: Option<usize> = None;
            let mut first_space: Option<usize> = None;
            let mut col = 0usize;
            let mut byte_pos = 0usize;
            while byte_pos < trimmed.len() {
                if let Some(esc_len) = ansi_escape_len(&trimmed[byte_pos..]) {
                    byte_pos += esc_len;
                    continue;
                }
                let ch = trimmed[byte_pos..].chars().next().unwrap();
                let cw = char_display_width(ch);
                if ch == ' ' {
                    if first_space.is_none() {
                        first_space = Some(byte_pos);
                    }
                    if col <= max_content {
                        last_fit_space = Some(byte_pos);
                    }
                }
                col += cw;
                byte_pos += ch.len_utf8();
            }

            if let Some(split_at) = last_fit_space.or(first_space) {
                out.push_str(&trimmed[..split_at]);
                remaining = trimmed[split_at..].trim_start_matches(' ');
            } else {
                out.push_str(trimmed);
                break;
            }
            first_subline = false;
            first_overall = false;
        }
        first_overall = false;
    }

    out
}

fn rewrap_tail(out: &mut String, start: usize, wrap: Option<(usize, usize, usize)>) {
    if let Some((w, i1, i2)) = wrap {
        if start <= out.len() {
            let tail = out[start..].to_string();
            out.truncate(start);
            out.push_str(&wrap_text(&tail, w, i1, i2));
        }
    }
}

// ===========================================================================
// Core custom template formatter
// ===========================================================================

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn split_message_utf8(message: &str) -> (String, String, String, String) {
    let raw_body = message.to_string();
    let bytes = message.as_bytes();
    let len = bytes.len();
    let mut pos = 0;

    let find_eol = |p: usize| -> usize {
        let mut k = p;
        while k < len && bytes[k] != b'\n' {
            k += 1;
        }
        k
    };
    let is_blank = |slice: &[u8]| slice.iter().all(|&b| matches!(b, b' ' | b'\t' | b'\r'));

    while pos < len {
        let eol = find_eol(pos);
        if is_blank(&bytes[pos..eol]) {
            pos = if eol < len { eol + 1 } else { eol };
        } else {
            break;
        }
    }
    if pos >= len {
        return (String::new(), String::new(), String::new(), raw_body);
    }

    let mut subject = String::new();
    let mut first_line_str = String::new();
    let mut first = true;
    while pos < len {
        let eol = find_eol(pos);
        let line = bytes[pos..eol].strip_suffix(b"\r").unwrap_or(&bytes[pos..eol]);
        if is_blank(line) {
            pos = if eol < len { eol + 1 } else { eol };
            break;
        }
        let s = String::from_utf8_lossy(line);
        if first {
            first_line_str.push_str(&s);
        } else {
            subject.push(' ');
        }
        subject.push_str(&s);
        first = false;
        pos = if eol < len { eol + 1 } else { eol };
    }
    let subject = subject.trim_end_matches([' ', '\t']).to_string();

    while pos < len {
        let eol = find_eol(pos);
        if is_blank(&bytes[pos..eol]) {
            pos = if eol < len { eol + 1 } else { eol };
        } else {
            break;
        }
    }
    let body = if pos >= len {
        String::new()
    } else {
        message[pos..].to_string()
    };
    (subject, first_line_str, body, raw_body)
}

fn sanitize_subject(subject: &str) -> String {
    let mut out = String::with_capacity(subject.len());
    let mut space = false;
    for &b in subject.as_bytes() {
        let is_ok = b.is_ascii_alphanumeric() || b == b'_' || b == b'.';
        if !is_ok {
            space = true;
            continue;
        }
        if space {
            if !out.is_empty() {
                out.push('-');
            }
            space = false;
        }
        if b == b'.' && out.ends_with('.') {
            continue;
        }
        out.push(b as char);
    }
    while out.ends_with('.') || out.ends_with('-') {
        out.pop();
    }
    out
}

fn format_ident_code(
    ident: &LenientIdent,
    enc: TextEncoding,
    code: u8,
    date_format: &str,
    now_seconds: Option<i64>,
) -> Result<Option<String>, CliError> {
    let val = match code {
        b'n' | b'N' => Some(ident.name(enc)),
        b'e' | b'E' => Some(ident.email(enc)),
        b'l' | b'L' => {
            let email = ident.email(enc);
            Some(email.split('@').next().unwrap_or(&email).to_string())
        }
        b'd' => match ident.valid_timestamp() {
            Some(ts) => Some(format_timestamp_cli(&ts, date_format, now_seconds)?),
            None => Some(String::new()),
        },
        b'D' => match ident.valid_timestamp() {
            Some(ts) => Some(format_timestamp_cli(&ts, "rfc", now_seconds)?),
            None => Some(String::new()),
        },
        b'r' => match ident.valid_timestamp() {
            Some(ts) => Some(format_timestamp_cli(&ts, "relative", now_seconds)?),
            None => Some(String::new()),
        },
        b't' => match &ident.raw_timestamp {
            Some(raw) => Some(raw.clone()),
            None => Some(String::new()),
        },
        b'i' => match ident.valid_timestamp() {
            Some(ts) => Some(format_timestamp_cli(&ts, "iso", now_seconds)?),
            None => Some(String::new()),
        },
        b'I' => match ident.valid_timestamp() {
            Some(ts) => Some(format_timestamp_cli(&ts, "iso-strict", now_seconds)?),
            None => Some(String::new()),
        },
        b's' => match ident.valid_timestamp() {
            Some(ts) => Some(format_timestamp_cli(&ts, "short", now_seconds)?),
            None => Some(String::new()),
        },
        b'h' => match ident.valid_timestamp() {
            Some(ts) => Some(format_timestamp_cli(&ts, "human", now_seconds)?),
            None => Some(String::new()),
        },
        _ => None,
    };
    Ok(val)
}

#[allow(clippy::too_many_arguments)]
fn expand_custom_template(
    repo: &Repo,
    lcommit: &LenientCommit,
    oid: &ObjectId,
    tpl: &str,
    pretty_opts: &PrettyOptions,
    abbrev_req: Option<usize>,
    decorations: Option<&DecorationMap>,
    decorate_mode: DecorateMode,
    source_name: Option<&str>,
    mark: Option<char>,
    rewritten_parents: Option<&[ObjectId]>,
    note_text: Option<&str>,
    color_enabled: bool,
    first_line_offset: usize,
) -> Result<String, CliError> {
    let commit_enc = lcommit.commit_encoding();
    let msg_utf8 = lcommit.message_utf8();
    let (subject, subject_first_line, body, raw_body) = split_message_utf8(&msg_utf8);
    let now_secs = Some(current_unix_seconds());
    let eff_parents = rewritten_parents.unwrap_or(&lcommit.parents);

    let bytes = tpl.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 64);
    let mut i = 0usize;

    let mut active_wrap: Option<(usize, usize, usize)> = None;
    let mut wrap_start = 0usize;
    let mut pending_pad: Option<PaddingSpec> = None;
    let mut auto_color = false;

    let apply_magic = |out: &mut String, val: &str, magic: Option<u8>| match magic {
        Some(b'+') => {
            if !val.is_empty() {
                out.push('\n');
                out.push_str(val);
            }
        }
        Some(b' ') => {
            if !val.is_empty() {
                out.push(' ');
                out.push_str(val);
            }
        }
        Some(b'-') => {
            if val.is_empty() {
                while out.ends_with('\n') {
                    out.pop();
                }
            } else {
                out.push_str(val);
            }
        }
        _ => out.push_str(val),
    };

    while i < len {
        if bytes[i] != b'%' {
            let ch = tpl[i..].chars().next().unwrap();
            let clen = ch.len_utf8();
            if let Some(pad) = pending_pad.take() {
                // Non-placeholder literal breaks pending padding without padding it?
                // In Git, padding applies ONLY to the immediately following placeholder!
                let _ = pad;
            }
            out.push(ch);
            i += clen;
            continue;
        }
        if i + 1 >= len {
            out.push('%');
            break;
        }

        // Magic modifier `%+`, `%-`, `% `
        let (magic, idx) = if matches!(bytes[i + 1], b'+' | b'-' | b' ') && i + 2 < len {
            (Some(bytes[i + 1]), i + 2)
        } else {
            (None, i + 1)
        };

        // Padding directives `%<...`, `%>...`, `%><...`, `%>>...` (no magic allowed)
        if magic.is_none() && matches!(bytes[idx], b'<' | b'>') {
            if let Some((spec, consumed)) = parse_padding_spec(&tpl[idx..]) {
                pending_pad = Some(spec);
                i = idx + consumed;
                continue;
            } else {
                out.push('%');
                i += 1;
                continue;
            }
        }

        // Wrapping directive `%w(...)` (magic modifier NOT allowed!)
        if bytes[idx] == b'w' {
            if magic.is_none() {
                if let Some((w, i1, i2, consumed)) = parse_wrap_spec(&tpl[idx + 1..]) {
                    rewrap_tail(&mut out, wrap_start, active_wrap);
                    active_wrap = if w == 0 && i1 == 0 && i2 == 0 {
                        None
                    } else {
                        Some((w, i1, i2))
                    };
                    wrap_start = out.len();
                    i = idx + 1 + consumed;
                    continue;
                }
            }
            // Invalid or magical `%+w(...)` / overflowing `%w(2147483649,...)` -> literal!
            out.push('%');
            i += 1;
            continue;
        }

        // `%C(...)` / `%Cred` / `%Cgreen` / `%Cblue` / `%Creset`
        if bytes[idx] == b'C' && magic.is_none() {
            let tail = &tpl[idx + 1..];
            if let Some(after_open) = tail.strip_prefix('(') {
                if let Some(close) = after_open.find(')') {
                    let spec = &after_open[..close];
                    if spec.trim() == "auto" {
                        auto_color = color_enabled;
                        i = idx + 1 + 1 + close + 1;
                        continue;
                    }
                    // Delegate standard color spec to rgit_revwalk_diff::pretty via synthetic commit
                    // or handle directly.
                    let ansi = parse_cli_color_spec(spec, color_enabled)?;
                    auto_color = false;
                    out.push_str(&ansi);
                    i = idx + 1 + 1 + close + 1;
                    continue;
                }
            } else if tail.starts_with("red") {
                auto_color = false;
                if color_enabled {
                    out.push_str("\x1b[31m");
                }
                i = idx + 1 + 3;
                continue;
            } else if tail.starts_with("green") {
                auto_color = false;
                if color_enabled {
                    out.push_str("\x1b[32m");
                }
                i = idx + 1 + 5;
                continue;
            } else if tail.starts_with("blue") {
                auto_color = false;
                if color_enabled {
                    out.push_str("\x1b[34m");
                }
                i = idx + 1 + 4;
                continue;
            } else if tail.starts_with("reset") {
                auto_color = false;
                if color_enabled {
                    out.push_str("\x1b[m");
                }
                i = idx + 1 + 5;
                continue;
            }
        }

        // Evaluate single placeholder item -> Option<(String, next_idx)>
        let mut evaluated: Option<(String, usize)> = None;
        let use_auto_color = auto_color;

        match bytes[idx] {
            b'%' if magic.is_none() => {
                evaluated = Some(("%".to_string(), idx + 1));
            }
            b'n' if magic.is_none() => {
                evaluated = Some(("\n".to_string(), idx + 1));
            }
            b'x' if magic.is_none() => {
                if idx + 2 < len {
                    if let (Some(hi), Some(lo)) =
                        (hex_nibble(bytes[idx + 1]), hex_nibble(bytes[idx + 2]))
                    {
                        let byte = (hi << 4) | lo;
                        evaluated = Some((char::from(byte).to_string(), idx + 3));
                    }
                }
            }
            b'H' => {
                let hex = oid.to_hex();
                let s = if use_auto_color {
                    format!("\x1b[33m{}\x1b[m", hex)
                } else {
                    hex
                };
                auto_color = false;
                evaluated = Some((s, idx + 1));
            }
            b'h' => {
                let hex = abbrev_oid(repo.odb(), repo.config(), oid, abbrev_req);
                let s = if use_auto_color {
                    format!("\x1b[33m{}\x1b[m", hex)
                } else {
                    hex
                };
                auto_color = false;
                evaluated = Some((s, idx + 1));
            }
            b'T' => {
                let s = lcommit
                    .tree
                    .map(|t| t.to_hex())
                    .unwrap_or_default();
                evaluated = Some((s, idx + 1));
            }
            b't' => {
                let s = lcommit
                    .tree
                    .map(|t| abbrev_oid(repo.odb(), repo.config(), &t, abbrev_req))
                    .unwrap_or_default();
                evaluated = Some((s, idx + 1));
            }
            b'P' => {
                let s = eff_parents
                    .iter()
                    .map(|p| p.to_hex())
                    .collect::<Vec<_>>()
                    .join(" ");
                evaluated = Some((s, idx + 1));
            }
            b'p' => {
                let s = eff_parents
                    .iter()
                    .map(|p| abbrev_oid(repo.odb(), repo.config(), p, abbrev_req))
                    .collect::<Vec<_>>()
                    .join(" ");
                evaluated = Some((s, idx + 1));
            }
            b'a' => {
                if idx + 1 < len {
                    if let Some(v) = format_ident_code(
                        &lcommit.author,
                        commit_enc,
                        bytes[idx + 1],
                        &pretty_opts.date_format,
                        now_secs,
                    )? {
                        evaluated = Some((v, idx + 2));
                    }
                }
            }
            b'c' => {
                if idx + 1 < len {
                    if let Some(v) = format_ident_code(
                        &lcommit.committer,
                        commit_enc,
                        bytes[idx + 1],
                        &pretty_opts.date_format,
                        now_secs,
                    )? {
                        evaluated = Some((v, idx + 2));
                    }
                }
            }
            b's' => {
                evaluated = Some((subject.clone(), idx + 1));
            }
            b'f' => {
                evaluated = Some((sanitize_subject(&subject_first_line), idx + 1));
            }
            b'b' => {
                evaluated = Some((body.clone(), idx + 1));
            }
            b'B' => {
                evaluated = Some((raw_body.clone(), idx + 1));
            }
            b'N' => {
                evaluated = Some((note_text.unwrap_or("").to_string(), idx + 1));
            }
            b'e' => {
                evaluated = Some((lcommit.encoding().unwrap_or("").to_string(), idx + 1));
            }
            b'd' => {
                let eff_mode = if decorate_mode == DecorateMode::No {
                    DecorateMode::Short
                } else {
                    decorate_mode
                };
                let dec = decorations
                    .map(|d| {
                        d.format_for_colored(
                            oid,
                            eff_mode,
                            true,
                            " (",
                            ")",
                            ", ",
                            " -> ",
                            "tag: ",
                            use_auto_color,
                        )
                    })
                    .unwrap_or_default();
                auto_color = false;
                evaluated = Some((dec, idx + 1));
            }
            b'D' => {
                let eff_mode = if decorate_mode == DecorateMode::No {
                    DecorateMode::Short
                } else {
                    decorate_mode
                };
                let dec = decorations
                    .map(|d| {
                        d.format_for_colored(
                            oid,
                            eff_mode,
                            false,
                            "",
                            "",
                            ", ",
                            " -> ",
                            "tag: ",
                            use_auto_color,
                        )
                    })
                    .unwrap_or_default();
                auto_color = false;
                evaluated = Some((dec, idx + 1));
            }
            b'S' => {
                evaluated = Some((source_name.unwrap_or("").to_string(), idx + 1));
            }
            b'm' => {
                let s = mark.map(|c| c.to_string()).unwrap_or_else(|| ">".to_string());
                let s = if use_auto_color {
                    format!("\x1b[33m{}\x1b[m", s)
                } else {
                    s
                };
                auto_color = false;
                evaluated = Some((s, idx + 1));
            }
            b'(' => {
                if let Some(close_rel) = tpl[idx + 1..].find(')') {
                    let atom = &tpl[idx + 1..idx + 1 + close_rel];
                    let end_idx = idx + 1 + close_rel + 1;
                    if atom == "decorate" || atom.starts_with("decorate:") {
                        let mut pfx = " (".to_string();
                        let mut sfx = ")".to_string();
                        let mut sep = ", ".to_string();
                        let mut ptr = " -> ".to_string();
                        let mut tag = "tag: ".to_string();
                        let mut ok = true;
                        if let Some(opts_str) = atom.strip_prefix("decorate:") {
                            if !opts_str.is_empty() {
                                for kv in opts_str.split(',') {
                                    if let Some((k, v)) = kv.split_once('=') {
                                        match k {
                                            "prefix" => pfx = v.to_string(),
                                            "suffix" => sfx = v.to_string(),
                                            "separator" => sep = v.to_string(),
                                            "pointer" => ptr = v.to_string(),
                                            "tag" => tag = v.to_string(),
                                            _ => {
                                                ok = false;
                                                break;
                                            }
                                        }
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if ok {
                            let eff_mode = if decorate_mode == DecorateMode::No {
                                DecorateMode::Short
                            } else {
                                decorate_mode
                            };
                            let val = decorations
                                .map(|d| {
                                    d.format_for_colored(
                                        oid,
                                        eff_mode,
                                        true,
                                        &pfx,
                                        &sfx,
                                        &sep,
                                        &ptr,
                                        &tag,
                                        use_auto_color,
                                    )
                                })
                                .unwrap_or_default();
                            auto_color = false;
                            evaluated = Some((val, end_idx));
                        }
                    } else if atom == "trailers" || atom.starts_with("trailers:") {
                        let opts_str = atom.strip_prefix("trailers:");
                        if let Some(val) = format_trailers_placeholder(&msg_utf8, opts_str) {
                            evaluated = Some((val, end_idx));
                        }
                    } else if atom == "describe" || atom.starts_with("describe:") {
                        let opts_str = atom.strip_prefix("describe:");
                        if let Some(val) = format_describe_placeholder(repo, oid, opts_str) {
                            evaluated = Some((val, end_idx));
                        }
                    }
                }
            }
            _ => {}
        }

        match evaluated {
            Some((val, next_i)) => {
                if let Some(pad) = pending_pad.take() {
                    apply_padding(&mut out, pad, &val, magic, first_line_offset);
                } else {
                    apply_magic(&mut out, &val, magic);
                }
                i = next_i;
            }
            None => {
                // Unknown or invalid placeholder: preserve literally starting at '%'.
                pending_pad = None;
                out.push('%');
                i += 1;
            }
        }
    }

    rewrap_tail(&mut out, wrap_start, active_wrap);
    Ok(out)
}

fn parse_cli_color_spec(spec: &str, color_enabled: bool) -> Result<String, CliError> {
    let mut force_always = false;
    let mut rest = spec.trim();
    while let Some(comma) = rest.find(',') {
        let prefix = rest[..comma].trim();
        match prefix {
            "always" => force_always = true,
            "auto" | "" => {}
            _ => break,
        }
        rest = rest[comma + 1..].trim();
    }
    if rest == "auto" {
        return Ok(String::new());
    }
    if !force_always && !color_enabled {
        return Ok(String::new());
    }
    // Delegate color rendering to rgit_revwalk_diff::format_commit_with_context via a tiny probe,
    // or map directly for zero overhead.
    let dummy_sig = Signature::new("", "", Timestamp::new(0, 0));
    let dummy_commit = Commit::new(
        ObjectId::null(),
        Vec::new(),
        dummy_sig.clone(),
        dummy_sig,
        Vec::new(),
        "",
    );
    let ctx = PrettyContext {
        note: None,
        color: Some(true),
        now_seconds: None,
    };
    let tpl = format!("format:%C({})", rest);
    Ok(format_commit_with_context(
        &dummy_commit,
        &tpl,
        &PrettyOptions::default(),
        Some(&ObjectId::null()),
        &ctx,
    )?)
}

// ===========================================================================
// Public CLI commit formatting entrypoints
// ===========================================================================

/// Options bundle for CLI commit formatting.
#[derive(Clone, Copy)]
pub(crate) struct CliFormatContext<'a> {
    pub(crate) pretty_opts: &'a PrettyOptions,
    pub(crate) abbrev_commit: bool,
    pub(crate) abbrev_req: Option<usize>,
    pub(crate) decorations: Option<&'a DecorationMap>,
    pub(crate) decorate_mode: DecorateMode,
    pub(crate) source_name: Option<&'a str>,
    pub(crate) show_source_in_header: bool,
    pub(crate) mark: Option<char>,
    pub(crate) expand_tabs: Option<usize>,
    pub(crate) show_parents: bool,
    pub(crate) rewritten_parents: Option<&'a [ObjectId]>,
    pub(crate) children_map: Option<&'a HashMap<ObjectId, Vec<ObjectId>>>,
    pub(crate) notes_opt: Option<Option<&'a str>>,
    pub(crate) color_enabled: bool,
    pub(crate) explicit_cli_date: bool,
    pub(crate) graph_prefix_width: usize,
}

/// Formats a raw commit payload (leniently parsed, encoding-aware) returning
/// `(encoded_output_bytes, is_tformat_line_terminated)`.
pub(crate) fn format_raw_commit_cli_bytes(
    repo: &Repo,
    raw_commit_payload: &[u8],
    oid: &ObjectId,
    format_spec: &str,
    fctx: &CliFormatContext<'_>,
) -> Result<(Vec<u8>, bool), CliError> {
    let lcommit = LenientCommit::parse(raw_commit_payload);
    format_lenient_commit_cli_bytes(repo, &lcommit, oid, format_spec, fctx)
}

/// Formats a parsed `LenientCommit` returning `(encoded_output_bytes, is_tformat_line_terminated)`.
pub(crate) fn format_lenient_commit_cli_bytes(
    repo: &Repo,
    lcommit: &LenientCommit,
    oid: &ObjectId,
    format_spec: &str,
    fctx: &CliFormatContext<'_>,
) -> Result<(Vec<u8>, bool), CliError> {
    let resolved_spec = resolve_pretty_alias_checked(repo.config(), format_spec)?;
    let out_enc = TextEncoding::for_output(repo.config());

    let note_text = match fctx.notes_opt {
        Some(None) => None,
        Some(Some(r)) => read_commit_note(repo, oid, Some(r)),
        None => read_commit_note(repo, oid, None),
    };
    let eff_parents = fctx.rewritten_parents.unwrap_or(&lcommit.parents);

    // Named built-in presets
    match resolved_spec.as_str() {
        "reference" => {
            // `--pretty=reference`: always abbreviated, never decorated, ignores `log.date`
            // unless `--date=` was explicitly passed on CLI, colored with yellow `%h` when color on.
            let short_oid = abbrev_oid(repo.odb(), repo.config(), oid, fctx.abbrev_req);
            let oid_disp = if fctx.color_enabled {
                format!("\x1b[33m{}\x1b[m", short_oid)
            } else {
                short_oid
            };
            let msg_utf8 = lcommit.message_utf8();
            let (subj, _, _, _) = split_message_utf8(&msg_utf8);
            let ref_date_fmt = if fctx.explicit_cli_date {
                fctx.pretty_opts.date_format.as_str()
            } else {
                "short"
            };
            let date = match lcommit.author.valid_timestamp() {
                Some(ts) => format_timestamp_cli(&ts, ref_date_fmt, Some(current_unix_seconds()))?,
                None => String::new(),
            };
            let rendered = format!("{} ({}, {})", oid_disp, subj, date);
            return Ok((out_enc.encode_from_utf8(&rendered), true));
        }
        "oneline" | "short" | "medium" | "full" | "fuller" | "raw" | "email" => {
            let compat = lcommit.to_compat_commit();
            let ctx = PrettyContext {
                note: note_text.clone(),
                color: Some(false),
                now_seconds: Some(current_unix_seconds()),
            };
            let mut popts = fctx.pretty_opts.clone();
            popts.abbrev = abbrev_oid(repo.odb(), repo.config(), oid, fctx.abbrev_req).len();
            // Handle `--date=human` for built-in formats by temporarily using `default` and
            // replacing Date lines if needed, OR format directly.
            let date_is_human =
                popts.date_format.strip_suffix("-local").unwrap_or(&popts.date_format) == "human";
            if date_is_human {
                popts.date_format = "default".to_string();
            }

            let mut rendered =
                format_commit_with_context(&compat, &resolved_spec, &popts, Some(oid), &ctx)?;

            if date_is_human {
                let ad_def = format_timestamp(&lcommit.author.sentinel_timestamp(), "default", None)?;
                let ad_hum = format_timestamp_cli(
                    &lcommit.author.sentinel_timestamp(),
                    "human",
                    ctx.now_seconds,
                )?;
                rendered = rendered.replace(&ad_def, &ad_hum);
                let cd_def =
                    format_timestamp(&lcommit.committer.sentinel_timestamp(), "default", None)?;
                let cd_hum = format_timestamp_cli(
                    &lcommit.committer.sentinel_timestamp(),
                    "human",
                    ctx.now_seconds,
                )?;
                rendered = rendered.replace(&cd_def, &cd_hum);
            }

            let display_oid = if fctx.abbrev_commit {
                abbrev_oid(repo.odb(), repo.config(), oid, fctx.abbrev_req)
            } else {
                oid.to_hex()
            };
            let full_hex = oid.to_hex();

            let mut header_extra = String::new();
            if fctx.show_parents {
                for p in eff_parents {
                    let pid = if fctx.abbrev_commit {
                        abbrev_oid(repo.odb(), repo.config(), p, fctx.abbrev_req)
                    } else {
                        p.to_hex()
                    };
                    header_extra.push(' ');
                    header_extra.push_str(&pid);
                }
            }
            if let Some(cmap) = fctx.children_map {
                if let Some(ch) = cmap.get(oid) {
                    for c in ch {
                        let cid = if fctx.abbrev_commit {
                            abbrev_oid(repo.odb(), repo.config(), c, fctx.abbrev_req)
                        } else {
                            c.to_hex()
                        };
                        header_extra.push(' ');
                        header_extra.push_str(&cid);
                    }
                }
            }
            if fctx.show_source_in_header {
                if let Some(src) = fctx.source_name {
                    header_extra.push('\t');
                    header_extra.push_str(src);
                }
            }
            let dec = fctx
                .decorations
                .map(|d| {
                    d.format_for_colored(
                        oid,
                        fctx.decorate_mode,
                        true,
                        " (",
                        ")",
                        ", ",
                        " -> ",
                        "tag: ",
                        fctx.color_enabled,
                    )
                })
                .unwrap_or_default();
            header_extra.push_str(&dec);

            let effective_tw = fctx.expand_tabs.unwrap_or_else(|| match resolved_spec.as_str() {
                "medium" | "full" | "fuller" => 8,
                _ => 0,
            });

            if resolved_spec == "oneline" {
                let mark_pfx = fctx.mark.map(|c| format!("{}", c)).unwrap_or_default();
                let oid_part = if fctx.color_enabled {
                    format!("\x1b[33m{}\x1b[m", display_oid)
                } else {
                    display_oid
                };
                if let Some(rest) = rendered.strip_prefix(&full_hex) {
                    rendered = format!("{}{}{}{}", mark_pfx, oid_part, header_extra, rest);
                }
            } else if resolved_spec == "email" {
                if effective_tw > 0 {
                    let mut out_lines = Vec::new();
                    let mut in_body = false;
                    for line in rendered.split('\n') {
                        if !in_body && line.is_empty() {
                            in_body = true;
                            out_lines.push(line.to_string());
                        } else if in_body {
                            out_lines.push(expand_tabs_in_text(line, effective_tw));
                        } else {
                            out_lines.push(line.to_string());
                        }
                    }
                    rendered = out_lines.join("\n");
                }
            } else {
                let mark_pfx = fctx.mark.map(|c| format!("{} ", c)).unwrap_or_default();
                let prefix = format!("commit {}", full_hex);
                let commit_hdr = if fctx.color_enabled {
                    format!("\x1b[33mcommit {}{}\x1b[m", mark_pfx, display_oid)
                } else {
                    format!("commit {}{}", mark_pfx, display_oid)
                };
                if let Some(rest) = rendered.strip_prefix(&prefix) {
                    rendered = format!("{}{}{}", commit_hdr, header_extra, rest);
                }
                if effective_tw > 0 {
                    let mut out_lines = Vec::new();
                    let mut in_body = false;
                    for line in rendered.split('\n') {
                        if !in_body && line.is_empty() {
                            in_body = true;
                            out_lines.push(line.to_string());
                        } else if in_body && line.starts_with("    ") {
                            let expanded = expand_tabs_in_text(&line[4..], effective_tw);
                            out_lines.push(format!("    {}", expanded));
                        } else {
                            out_lines.push(line.to_string());
                        }
                    }
                    rendered = out_lines.join("\n");
                }
                if let Some(ref nt) = note_text {
                    if !nt.is_empty() && fctx.notes_opt != Some(None) {
                        rendered.push_str("\n\nNotes:\n");
                        for line in nt.trim_end_matches('\n').lines() {
                            rendered.push_str("    ");
                            rendered.push_str(line);
                            rendered.push('\n');
                        }
                        while rendered.ends_with('\n') {
                            rendered.pop();
                        }
                    }
                }
            }
            return Ok((out_enc.encode_from_utf8(&rendered), false));
        }
        _ => {}
    }

    // Custom format: `format:<tpl>`, `tformat:<tpl>`, or raw `<tpl>` (defaults to tformat)
    let (is_tformat, tpl) = if let Some(rest) = resolved_spec.strip_prefix("format:") {
        (false, rest)
    } else if let Some(rest) = resolved_spec.strip_prefix("tformat:") {
        (true, rest)
    } else {
        (true, resolved_spec.as_str())
    };

    // Fast path for `%H`
    if tpl == "%H" {
        return Ok((oid.to_hex().into_bytes(), is_tformat));
    }

    let rendered = expand_custom_template(
        repo,
        lcommit,
        oid,
        tpl,
        fctx.pretty_opts,
        fctx.abbrev_req,
        fctx.decorations,
        fctx.decorate_mode,
        fctx.source_name,
        fctx.mark,
        fctx.rewritten_parents,
        note_text.as_deref(),
        fctx.color_enabled,
        fctx.graph_prefix_width,
    )?;

    Ok((out_enc.encode_from_utf8(&rendered), is_tformat))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn format_commit_cli(
    repo: &Repo,
    commit: &Commit,
    oid: &ObjectId,
    format_spec: &str,
    pretty_opts: &PrettyOptions,
    abbrev_commit: bool,
    abbrev_req: Option<usize>,
    decorations: Option<&DecorationMap>,
    decorate_mode: DecorateMode,
    source_name: Option<&str>,
    mark: Option<char>,
    expand_tabs: Option<usize>,
    show_parents: bool,
    children_map: Option<&HashMap<ObjectId, Vec<ObjectId>>>,
    notes_opt: Option<Option<&str>>,
) -> Result<(String, bool), CliError> {
    format_commit_cli_with_parents(
        repo,
        commit,
        oid,
        format_spec,
        pretty_opts,
        abbrev_commit,
        abbrev_req,
        decorations,
        decorate_mode,
        source_name,
        mark,
        expand_tabs,
        show_parents,
        None,
        children_map,
        notes_opt,
    )
}

/// Writes a formatted commit record (plus optional diff/stat buffer) to `out` using
/// upstream Git's exact separator vs terminator semantics (`-z`, `format:`, `tformat:`,
/// `oneline`, `reference`, and built-in multiline formats).
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_pretty_commit_record(
    out: &mut dyn std::io::Write,
    formatted_bytes: &[u8],
    resolved_name: &str,
    is_tformat: bool,
    nul_sep: bool,
    diff_buf: &[u8],
    first: &mut bool,
) -> std::io::Result<()> {
    write_pretty_commit_record_with_sep(
        out,
        formatted_bytes,
        resolved_name,
        is_tformat,
        nul_sep,
        diff_buf,
        false,
        first,
    )
}

/// Like [`write_pretty_commit_record`], optionally emitting `---\n` instead of `\n` before
/// `diff_buf` when both `--stat` and `-p` are active on a non-combined commit (`t4066`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_pretty_commit_record_with_sep(
    out: &mut dyn std::io::Write,
    formatted_bytes: &[u8],
    resolved_name: &str,
    is_tformat: bool,
    nul_sep: bool,
    diff_buf: &[u8],
    stat_sep: bool,
    first: &mut bool,
) -> std::io::Result<()> {
    let is_oneline = resolved_name == "oneline";
    let is_reference = resolved_name == "reference";
    let is_format_not_tformat = resolved_name.starts_with("format:");
    let is_empty_tformat = resolved_name.is_empty() || resolved_name == "tformat:";
    let is_terminated = is_tformat || is_oneline || is_reference;
    let line_term: &[u8] = if nul_sep { b"\0" } else { b"\n" };
    let diff_sep: &[u8] = if stat_sep { b"---\n" } else { b"\n" };

    if is_terminated {
        out.write_all(formatted_bytes)?;
        if !is_empty_tformat {
            out.write_all(line_term)?;
        }
        if !diff_buf.is_empty() {
            if !is_oneline && !is_reference && !is_empty_tformat {
                out.write_all(diff_sep)?;
            }
            out.write_all(diff_buf)?;
        }
    } else if is_format_not_tformat {
        if !*first {
            out.write_all(line_term)?;
        }
        out.write_all(formatted_bytes)?;
        if !diff_buf.is_empty() {
            out.write_all(diff_sep)?;
            out.write_all(diff_buf)?;
        }
    } else {
        // Multiline built-ins (`short`, `medium`, `full`, `fuller`, `email`, `raw`)
        if !*first {
            out.write_all(line_term)?;
        }
        out.write_all(formatted_bytes)?;
        out.write_all(b"\n")?;
        if !diff_buf.is_empty() {
            out.write_all(diff_sep)?;
            out.write_all(diff_buf)?;
        }
    }

    *first = false;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn format_commit_cli_with_parents(
    repo: &Repo,
    commit: &Commit,
    oid: &ObjectId,
    format_spec: &str,
    pretty_opts: &PrettyOptions,
    abbrev_commit: bool,
    abbrev_req: Option<usize>,
    decorations: Option<&DecorationMap>,
    decorate_mode: DecorateMode,
    source_name: Option<&str>,
    mark: Option<char>,
    expand_tabs: Option<usize>,
    show_parents: bool,
    rewritten_parents: Option<&[ObjectId]>,
    children_map: Option<&HashMap<ObjectId, Vec<ObjectId>>>,
    notes_opt: Option<Option<&str>>,
) -> Result<(String, bool), CliError> {
    let raw = commit.serialize();
    let fctx = CliFormatContext {
        pretty_opts,
        abbrev_commit,
        abbrev_req,
        decorations,
        decorate_mode,
        source_name,
        show_source_in_header: source_name.is_some(),
        mark,
        expand_tabs,
        show_parents,
        rewritten_parents,
        children_map,
        notes_opt,
        color_enabled: false,
        explicit_cli_date: false,
        graph_prefix_width: 0,
    };
    let (bytes, is_tf) = format_raw_commit_cli_bytes(repo, &raw, oid, format_spec, &fctx)?;
    Ok((String::from_utf8_lossy(&bytes).into_owned(), is_tf))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lenient_ident_parses_broken_email_and_overflow_dates() {
        let broken = LenientIdent::parse(b"A U Thor <author@example.com>-<> 1112911993 -0700");
        assert_eq!(broken.name(TextEncoding::Utf8), "A U Thor");
        assert_eq!(broken.email(TextEncoding::Utf8), "author@example.com");
        assert_eq!(broken.timestamp, Some(1_112_911_993));
        assert_eq!(broken.tz_minutes, -420);

        let bogus = LenientIdent::parse(b"A U Thor <author@example.com> totally_bogus -0700");
        assert_eq!(bogus.raw_timestamp, None);
        assert_eq!(bogus.timestamp, None);
        assert_eq!(bogus.sentinel_timestamp(), Timestamp::new(0, 0));

        let ovf_u64 =
            LenientIdent::parse(b"A U Thor <author@example.com> 18446744073709551617 -0700");
        assert_eq!(ovf_u64.raw_timestamp.as_deref(), Some("18446744073709551617"));
        assert_eq!(ovf_u64.timestamp, Some(0));
        assert_eq!(ovf_u64.tz_minutes, 0);

        let ovf_i64 =
            LenientIdent::parse(b"A U Thor <author@example.com> 18446744073709551614 -0700");
        assert_eq!(ovf_i64.raw_timestamp.as_deref(), Some("18446744073709551614"));
        assert_eq!(ovf_i64.timestamp, Some(0));
        assert_eq!(ovf_i64.tz_minutes, 0);
    }

    #[test]
    fn truncation_and_padding_respect_control_chars_and_stealing() {
        let mut out = String::from("\x10\x10");
        let spec = parse_padding_spec(">|(4)").unwrap().0;
        apply_padding(&mut out, spec, "0", None, 0);
        assert_eq!(out, "\x10\x10   0");

        let tr = truncate_display("\x10\x10\x10\x10xxxx", 3, TruncMode::Right);
        assert_eq!(tr, "\x10\x10\x10\x10x..");

        let mut steal_out = String::from("short     ");
        let steal_spec = parse_padding_spec(">>(10,ltrunc)").unwrap().0;
        apply_padding(&mut steal_out, steal_spec, "long long long", Some(b' '), 0);
        assert_eq!(steal_out, "short long  long long");
    }

    #[test]
    fn wrap_and_overflow_guards_match_upstream() {
        assert!(parse_padding_spec("<(2147483649)").is_none());
        assert!(parse_padding_spec("<(20").is_none());
        assert!(parse_wrap_spec("(2147483649,1,1)").is_none());
        assert!(parse_wrap_spec("(1,2147483649,1)").is_none());
        assert!(parse_wrap_spec("(1,1,2147483649)").is_none());

        let wrapped = wrap_text("\n (tag: describe-me)%+w(2)", 1, 0, 0);
        assert_eq!(wrapped, "\n(tag:\ndescribe-me)%+w(2)");
    }

    #[test]
    fn trailers_parser_handles_all_options_and_dashes() {
        let msg = "subj\n\nbody\n\ntrailer: wrong\n---\nmore body\n\ntrailer: right\n";
        assert_eq!(
            format_trailers_placeholder(msg, None).as_deref(),
            Some("trailer: right\n")
        );
        assert!(format_trailers_placeholder(msg, Some("key")).is_none());

        let tmsg = "subj\n\nSigned-off-by: A U Thor <a@b>\n[ v2 note ]\nSigned-off-by: A U Thor\n  <a@b>\n";
        assert_eq!(
            format_trailers_placeholder(tmsg, Some("only,unfold")).as_deref(),
            Some("Signed-off-by: A U Thor <a@b>\nSigned-off-by: A U Thor <a@b>\n")
        );
        assert_eq!(
            format_trailers_placeholder(tmsg, Some("key=Signed-off-by,keyonly,valueonly")).as_deref(),
            Some("\n\n")
        );
    }
}
