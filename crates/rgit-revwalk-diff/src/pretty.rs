//! Pretty-printing of commits and tags (`log --format=`, `show`, `for-each-ref`).

use crate::error::{Error, Result};
use rgit_object::{hash_object, Commit, ObjectId, ObjectKind, Signature, Tag, Timestamp};
use std::time::{SystemTime, UNIX_EPOCH};

/// Formatting options shared by `log`, `show` and `for-each-ref`.
#[derive(Clone, Debug)]
pub struct PrettyOptions {
    /// Number of hex characters for abbreviated ids (`--abbrev=<n>`).
    pub abbrev: usize,
    /// Date format name (`--date=`): `default`, `iso`, `iso-strict`, `rfc`, `short`, `raw`,
    /// `unix`, `relative`.
    pub date_format: String,
    /// Render dates in the commit's own timezone instead of the local one.
    pub use_commit_tz: bool,
    /// Apply mailmap to identities (requires a mailmap source supplied by the caller).
    pub mailmap: bool,
}

impl Default for PrettyOptions {
    fn default() -> Self {
        PrettyOptions {
            abbrev: 7,
            date_format: "default".to_string(),
            use_commit_tz: false,
            mailmap: false,
        }
    }
}

/// Optional extra context passed to [`format_commit_with_context`] for notes, ANSI color mode,
/// deterministic relative-date reference clock, and mailmap lookup.
#[derive(Clone, Debug, Default)]
pub struct PrettyContext {
    /// Optional commit note text (for `%N`).
    pub note: Option<String>,
    /// Whether ANSI color codes are emitted for `%C(...)` (excluding explicit `always,`).
    /// When `None`, `%C(...)` emits ANSI sequences directly (preserving full formatting in
    /// library calls unless the caller explicitly sets `Some(false)`).
    pub color: Option<bool>,
    /// Optional fixed reference epoch seconds for deterministic `%ar` / `%cr` / `--date=relative`.
    pub now_seconds: Option<i64>,
}

/// Civil calendar date/time components in the proleptic Gregorian calendar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CivilDateTime {
    /// Full Gregorian year (e.g. `2005`, `1970`).
    pub year: i64,
    /// Month in `1..=12`.
    pub month: u8,
    /// Day of month in `1..=31`.
    pub day: u8,
    /// Hour in `0..=23`.
    pub hour: u8,
    /// Minute in `0..=59`.
    pub minute: u8,
    /// Second in `0..=59`.
    pub second: u8,
    /// Day of week: `0 = Sun, 1 = Mon, ..., 6 = Sat`.
    pub weekday: u8,
}

const WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// Converts a Unix timestamp (seconds) plus timezone offset (minutes east of UTC) into
/// Gregorian calendar date/time components using Howard Hinnant's exact `civil_from_days`
/// algorithm (valid for negative and arbitrarily large positive years without overflow).
pub fn timestamp_to_civil(ts: &Timestamp) -> CivilDateTime {
    let local_secs = ts.seconds().saturating_add((ts.tz_minutes() as i64) * 60);
    let days = local_secs.div_euclid(86_400);
    let secs_of_day = local_secs.rem_euclid(86_400);

    let hour = (secs_of_day / 3600) as u8;
    let minute = ((secs_of_day % 3600) / 60) as u8;
    let second = (secs_of_day % 60) as u8;

    // 1970-01-01 was Thursday (weekday = 4).
    let weekday = (days + 4).rem_euclid(7) as u8;

    // Howard Hinnant's civil_from_days:
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = if m <= 2 { y + 1 } else { y };

    CivilDateTime {
        year,
        month: m as u8,
        day: d as u8,
        hour,
        minute,
        second,
        weekday,
    }
}

/// Formats a timezone offset as `+HHMM` / `-HHMM`.
fn format_tz_compact(tz_minutes: i16) -> String {
    let sign = if tz_minutes < 0 { '-' } else { '+' };
    let abs = tz_minutes.unsigned_abs();
    format!("{}{:02}{:02}", sign, abs / 60, abs % 60)
}

/// Formats a timezone offset as `+HH:MM` / `-HH:MM`.
fn format_tz_colon(tz_minutes: i16) -> String {
    let sign = if tz_minutes < 0 { '-' } else { '+' };
    let abs = tz_minutes.unsigned_abs();
    format!("{}{:02}:{:02}", sign, abs / 60, abs % 60)
}

/// Formats a relative timestamp against `now_seconds`, matching upstream Git's
/// `show_date_relative` in `date.c`.
pub fn format_relative_date(ts_seconds: i64, now_seconds: i64) -> String {
    if now_seconds < ts_seconds {
        return "in the future".to_string();
    }
    let diff = (now_seconds - ts_seconds) as u64;
    if diff < 90 {
        return pluralize(diff, "second", "seconds");
    }
    // Turn into minutes
    let diff = (diff + 30) / 60;
    if diff < 90 {
        return pluralize(diff, "minute", "minutes");
    }
    // Turn into hours
    let diff = (diff + 30) / 60;
    if diff < 36 {
        return pluralize(diff, "hour", "hours");
    }
    // We deal with number of days from here on
    let diff = (diff + 12) / 24;
    if diff < 14 {
        return pluralize(diff, "day", "days");
    }
    // Say weeks for the past 10 weeks or so
    if diff < 70 {
        return pluralize((diff + 3) / 7, "week", "weeks");
    }
    // Say months for the past 12 months or so
    if diff < 365 {
        return pluralize((diff + 15) / 30, "month", "months");
    }
    // Give years and months for 5 years or so
    if diff < 1825 {
        let totalmonths = (diff * 12 * 2 + 365) / (365 * 2);
        let years = totalmonths / 12;
        let months = totalmonths % 12;
        if months > 0 {
            let y_unit = if years == 1 { "year" } else { "years" };
            let m_unit = if months == 1 { "month" } else { "months" };
            return format!("{} {}, {} {} ago", years, y_unit, months, m_unit);
        } else {
            return pluralize(years, "year", "years");
        }
    }
    // Otherwise, just years (rounded)
    pluralize((diff + 183) / 365, "year", "years")
}

fn pluralize(n: u64, singular: &str, plural: &str) -> String {
    if n == 1 {
        format!("1 {} ago", singular)
    } else {
        format!("{} {} ago", n, plural)
    }
}

fn current_unix_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Formats `ts` according to Git's `--date=<format>` specification.
///
/// Supported format names:
/// - `default` (also `default-local`): `Thu Apr 7 15:13:13 2005 -0700`
/// - `iso` / `iso8601`: `2005-04-07 15:13:13 -0700`
/// - `iso-strict` / `iso8601-strict`: `2005-04-07T15:13:13-07:00`
/// - `rfc` / `rfc2822`: `Thu, 7 Apr 2005 15:13:13 -0700`
/// - `short`: `2005-04-07`
/// - `raw`: `1112911993 -0700`
/// - `unix`: `1112911993`
/// - `relative`: `3 days ago`
pub fn format_timestamp(ts: &Timestamp, date_format: &str, now_seconds: Option<i64>) -> Result<String> {
    let base_fmt = date_format.strip_suffix("-local").unwrap_or(date_format);
    match base_fmt {
        "" | "default" | "normal" => {
            let dt = timestamp_to_civil(ts);
            Ok(format!(
                "{} {} {} {:02}:{:02}:{:02} {:04} {}",
                WEEKDAYS[dt.weekday as usize],
                MONTHS[(dt.month - 1) as usize],
                dt.day,
                dt.hour,
                dt.minute,
                dt.second,
                dt.year,
                format_tz_compact(ts.tz_minutes())
            ))
        }
        "iso" | "iso8601" => {
            let dt = timestamp_to_civil(ts);
            Ok(format!(
                "{:04}-{:02}-{:02} {:02}:{:02}:{:02} {}",
                dt.year,
                dt.month,
                dt.day,
                dt.hour,
                dt.minute,
                dt.second,
                format_tz_compact(ts.tz_minutes())
            ))
        }
        "iso-strict" | "iso8601-strict" => {
            let dt = timestamp_to_civil(ts);
            Ok(format!(
                "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}{}",
                dt.year,
                dt.month,
                dt.day,
                dt.hour,
                dt.minute,
                dt.second,
                format_tz_colon(ts.tz_minutes())
            ))
        }
        "rfc" | "rfc2822" => {
            let dt = timestamp_to_civil(ts);
            Ok(format!(
                "{}, {} {} {:04} {:02}:{:02}:{:02} {}",
                WEEKDAYS[dt.weekday as usize],
                dt.day,
                MONTHS[(dt.month - 1) as usize],
                dt.year,
                dt.hour,
                dt.minute,
                dt.second,
                format_tz_compact(ts.tz_minutes())
            ))
        }
        "short" => {
            let dt = timestamp_to_civil(ts);
            Ok(format!("{:04}-{:02}-{:02}", dt.year, dt.month, dt.day))
        }
        "raw" => Ok(format!("{} {}", ts.seconds(), format_tz_compact(ts.tz_minutes()))),
        "unix" => Ok(ts.seconds().to_string()),
        "relative" => {
            let now = now_seconds.unwrap_or_else(current_unix_seconds);
            Ok(format_relative_date(ts.seconds(), now))
        }
        other => Err(Error::BadInput(format!("unknown date format: {}", other))),
    }
}

/// Abbreviates an `ObjectId` to `abbrev` hex characters (clamped to `4..=40`, or full 40 if `abbrev == 0`).
fn abbrev_oid(oid: &ObjectId, abbrev: usize) -> String {
    let full = oid.to_hex();
    if abbrev == 0 || abbrev >= 40 {
        full
    } else {
        let n = abbrev.max(4);
        full[..n].to_string()
    }
}

/// Splits a commit or tag message into `(subject, subject_first_line, subject_raw_paragraph, body, raw_body)`
/// matching upstream Git's `format_subject` / `format_sanitized_subject` / `format_commit_item` rules:
/// - Leading blank lines are skipped when locating the subject paragraph.
/// - `subject` (`%s`): the first paragraph (up to the first blank line) joined with single spaces
///   (stripping `\r` and trailing spaces/tabs).
/// - `subject_first_line` (for `%f`): only the first non-blank line of the subject paragraph
///   (Git's `format_sanitized_subject` stops at `\n`).
/// - `subject_raw_paragraph` (for named format `short`): the lines of the subject paragraph
///   preserving line breaks.
/// - `body` (`%b`): the raw slice starting at the first non-blank line after the subject paragraph
///   (empty if none), preserving exact trailing bytes without fabricating or trimming `\n`.
/// - `raw_body` (`%B`): the exact raw commit message slice without adding or stripping trailing newlines.
fn split_message(message: &str) -> (String, String, String, String, String) {
    let raw_body = message.to_string();

    let bytes = message.as_bytes();
    let len = bytes.len();
    let mut pos = 0;

    // Skip leading blank lines (lines containing only spaces/tabs/\r).
    while pos < len {
        let line_end = find_line_end(bytes, pos);
        let line = &bytes[pos..line_end];
        if is_blank_line(line) {
            pos = advance_past_eol(bytes, line_end);
        } else {
            break;
        }
    }

    if pos >= len {
        return (
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            raw_body,
        );
    }

    // Collect subject lines until first blank line or EOF.
    let mut subject = String::new();
    let mut subject_first_line = String::new();
    let mut subject_raw_paragraph = String::new();
    let mut first_line = true;
    while pos < len {
        let line_end = find_line_end(bytes, pos);
        let line = strip_trailing_cr(&bytes[pos..line_end]);
        if is_blank_line(line) {
            pos = advance_past_eol(bytes, line_end);
            break;
        }
        let s = String::from_utf8_lossy(line);
        if first_line {
            subject_first_line.push_str(&s);
        } else {
            subject.push(' ');
            subject_raw_paragraph.push('\n');
        }
        subject.push_str(&s);
        subject_raw_paragraph.push_str(&s);
        first_line = false;
        pos = advance_past_eol(bytes, line_end);
    }
    // Trim trailing spaces from subject (matches Git's format_subject).
    let subject = subject.trim_end_matches([' ', '\t']).to_string();

    // Skip blank lines between subject and body.
    while pos < len {
        let line_end = find_line_end(bytes, pos);
        let line = &bytes[pos..line_end];
        if is_blank_line(line) {
            pos = advance_past_eol(bytes, line_end);
        } else {
            break;
        }
    }

    let body = if pos >= len {
        String::new()
    } else {
        message[pos..].to_string()
    };

    (
        subject,
        subject_first_line,
        subject_raw_paragraph,
        body,
        raw_body,
    )
}

fn find_line_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() && bytes[i] != b'\n' {
        i += 1;
    }
    i
}

fn advance_past_eol(bytes: &[u8], line_end: usize) -> usize {
    if line_end < bytes.len() && bytes[line_end] == b'\n' {
        line_end + 1
    } else {
        line_end
    }
}

fn strip_trailing_cr(line: &[u8]) -> &[u8] {
    if let Some(stripped) = line.strip_suffix(b"\r") {
        stripped
    } else {
        line
    }
}

fn is_blank_line(line: &[u8]) -> bool {
    line.iter().all(|&b| matches!(b, b' ' | b'\t' | b'\r'))
}

fn trim_trailing_blank_lines(s: &str) -> &str {
    // Strip trailing newlines and lines containing only horizontal whitespace.
    let bytes = s.as_bytes();
    let mut end = bytes.len();
    loop {
        if end == 0 {
            return "";
        }
        // If ending with '\n', inspect the line before it.
        let check_end = if bytes[end - 1] == b'\n' {
            end - 1
        } else {
            end
        };
        let line_start = bytes[..check_end]
            .iter()
            .rposition(|&b| b == b'\n')
            .map(|p| p + 1)
            .unwrap_or(0);
        if is_blank_line(&bytes[line_start..check_end]) {
            end = line_start;
        } else {
            // Keep up to `end` (including the single '\n' of the last non-blank line if present).
            return &s[..end];
        }
    }
}

/// Sanitizes a commit subject for `%f` matching upstream Git's `format_sanitized_subject`:
/// - ASCII alphanumerics, `_`, and `.` are kept; sequences of `.` are collapsed to a single `.`.
/// - All other bytes/characters are treated as separators and collapsed into a single `-`.
/// - Leading separators are skipped; trailing `-` and `.` are trimmed.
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

/// Parses a `%C(...)` color specification into an ANSI SGR escape sequence.
///
/// Supports:
/// - `reset` -> `\x1b[m`
/// - `normal` -> `""`
/// - Named foreground/background colors (`black`, `red`, `green`, `yellow`, `blue`, `magenta`,
///   `cyan`, `white`, `default`, and `bright*` variants)
/// - 256-color indices (`0..=255`) and 24-bit `#rrggbb` hex colors
/// - Attributes (`bold`, `dim`, `ul`, `blink`, `reverse`, `italic`, `strike`, plus `no*` / `no-*`)
/// - Modifiers `auto` / `always` (prefix comma-separated, e.g. `always,red`, `auto,green`)
fn parse_color_spec(spec: &str, color_enabled: bool) -> Result<String> {
    let mut force_always = false;
    let mut is_auto = false;
    let mut rest = spec.trim();

    // Handle optional comma-separated prefixes like `auto,` or `always,`
    while let Some(comma) = rest.find(',') {
        let prefix = rest[..comma].trim();
        match prefix {
            "always" => force_always = true,
            "auto" => is_auto = true,
            "" => {}
            _ => break,
        }
        rest = rest[comma + 1..].trim();
    }

    if rest == "auto" {
        // Standalone `%C(auto)` is a no-op marker in Git unless paired with a color.
        return Ok(String::new());
    }

    if !force_always && !color_enabled {
        // Still validate syntax so invalid color specs return an error.
        let _ = build_ansi_sgr(rest)?;
        return Ok(String::new());
    }
    let _ = is_auto;

    build_ansi_sgr(rest)
}

fn build_ansi_sgr(spec: &str) -> Result<String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("normal") {
        return Ok(String::new());
    }
    if trimmed.eq_ignore_ascii_case("reset") {
        return Ok("\x1b[m".to_string());
    }

    let mut attrs: Vec<String> = Vec::new();
    let mut fg: Option<String> = None;
    let mut bg: Option<String> = None;

    for raw_tok in trimmed.split_whitespace() {
        let tok = raw_tok.to_ascii_lowercase();
        match tok.as_str() {
            "reset" => return Ok("\x1b[m".to_string()),
            "normal" => {}
            "bold" => attrs.push("1".to_string()),
            "dim" => attrs.push("2".to_string()),
            "italic" => attrs.push("3".to_string()),
            "ul" => attrs.push("4".to_string()),
            "blink" => attrs.push("5".to_string()),
            "reverse" => attrs.push("7".to_string()),
            "strike" => attrs.push("9".to_string()),
            "nobold" | "no-bold" => attrs.push("22".to_string()),
            "nodim" | "no-dim" => attrs.push("22".to_string()),
            "noitalic" | "no-italic" => attrs.push("23".to_string()),
            "noul" | "no-ul" => attrs.push("24".to_string()),
            "noblink" | "no-blink" => attrs.push("25".to_string()),
            "noreverse" | "no-reverse" => attrs.push("27".to_string()),
            "nostrike" | "no-strike" => attrs.push("29".to_string()),
            other => {
                let is_bg = fg.is_some();
                if is_bg && bg.is_some() {
                    return Err(Error::BadInput(format!(
                        "invalid color value: {}",
                        spec
                    )));
                }
                let code = parse_single_color(other, is_bg)
                    .ok_or_else(|| Error::BadInput(format!("invalid color value: {}", spec)))?;
                if is_bg {
                    bg = Some(code);
                } else {
                    fg = Some(code);
                }
            }
        }
    }

    let mut parts = Vec::new();
    parts.extend(attrs);
    if let Some(f) = fg {
        parts.push(f);
    }
    if let Some(b) = bg {
        parts.push(b);
    }

    if parts.is_empty() {
        Ok(String::new())
    } else {
        Ok(format!("\x1b[{}m", parts.join(";")))
    }
}

fn parse_single_color(tok: &str, is_bg: bool) -> Option<String> {
    let base: u8 = if is_bg { 40 } else { 30 };
    let bright_base: u8 = if is_bg { 100 } else { 90 };
    let named = match tok {
        "black" => Some(base),
        "red" => Some(base + 1),
        "green" => Some(base + 2),
        "yellow" => Some(base + 3),
        "blue" => Some(base + 4),
        "magenta" => Some(base + 5),
        "cyan" => Some(base + 6),
        "white" => Some(base + 7),
        "default" => Some(base + 9),
        "brightblack" => Some(bright_base),
        "brightred" => Some(bright_base + 1),
        "brightgreen" => Some(bright_base + 2),
        "brightyellow" => Some(bright_base + 3),
        "brightblue" => Some(bright_base + 4),
        "brightmagenta" => Some(bright_base + 5),
        "brightcyan" => Some(bright_base + 6),
        "brightwhite" => Some(bright_base + 7),
        _ => None,
    };
    if let Some(code) = named {
        return Some(code.to_string());
    }
    if let Some(hex) = tok.strip_prefix('#') {
        if hex.len() == 6 {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            let prefix = if is_bg { 48 } else { 38 };
            return Some(format!("{};2;{};{};{}", prefix, r, g, b));
        }
        return None;
    }
    if let Ok(num) = tok.parse::<i16>() {
        if (0..=255).contains(&num) {
            let prefix = if is_bg { 48 } else { 38 };
            return Some(format!("{};5;{}", prefix, num));
        }
    }
    None
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Indents every line of `text` by 4 spaces (matching Git's `short`/`medium`/`full`/`fuller`/`raw`).
/// Leading blank lines are skipped (matching Git's `pp_remainder`) and trailing blank lines are trimmed.
fn indent_message_lines(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut start = 0;
    while start < bytes.len() {
        let line_end = find_line_end(bytes, start);
        if is_blank_line(&bytes[start..line_end]) {
            start = advance_past_eol(bytes, line_end);
        } else {
            break;
        }
    }
    let trimmed = trim_trailing_blank_lines(&text[start..]).trim_end_matches('\n');
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(trimmed.len() + 32);
    for (i, line) in trimmed.split('\n').enumerate() {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if i > 0 {
            out.push('\n');
        }
        out.push_str("    ");
        if !is_blank_line(line.as_bytes()) {
            out.push_str(line);
        }
    }
    out
}

/// Formats a named built-in commit preset (`oneline`, `short`, `medium`, `full`, `fuller`, `raw`, `email`).
fn format_named_commit(
    commit: &Commit,
    oid: &ObjectId,
    preset: &str,
    options: &PrettyOptions,
    ctx: &PrettyContext,
) -> Result<String> {
    let (subject, _subject_first_line, subject_raw_paragraph, body, _raw_body) =
        split_message(commit.message());
    let mut out = String::new();

    match preset {
        "oneline" => {
            out.push_str(&oid.to_hex());
            out.push(' ');
            out.push_str(&subject);
            Ok(out)
        }
        "short" => {
            out.push_str("commit ");
            out.push_str(&oid.to_hex());
            out.push('\n');
            append_merge_header(&mut out, commit, options.abbrev);
            out.push_str("Author: ");
            append_name_email(&mut out, commit.author());
            let indented = indent_message_lines(&subject_raw_paragraph);
            if !indented.is_empty() {
                out.push_str("\n\n");
                out.push_str(&indented);
            }
            Ok(out)
        }
        "medium" => {
            out.push_str("commit ");
            out.push_str(&oid.to_hex());
            out.push('\n');
            append_merge_header(&mut out, commit, options.abbrev);
            out.push_str("Author: ");
            append_name_email(&mut out, commit.author());
            out.push('\n');
            out.push_str("Date:   ");
            out.push_str(&format_timestamp(
                commit.author().when(),
                &options.date_format,
                ctx.now_seconds,
            )?);
            let indented = indent_message_lines(commit.message().trim_end_matches('\n'));
            if !indented.is_empty() {
                out.push_str("\n\n");
                out.push_str(&indented);
            }
            Ok(out)
        }
        "full" => {
            out.push_str("commit ");
            out.push_str(&oid.to_hex());
            out.push('\n');
            append_merge_header(&mut out, commit, options.abbrev);
            out.push_str("Author: ");
            append_name_email(&mut out, commit.author());
            out.push('\n');
            out.push_str("Commit: ");
            append_name_email(&mut out, commit.committer());
            let indented = indent_message_lines(commit.message().trim_end_matches('\n'));
            if !indented.is_empty() {
                out.push_str("\n\n");
                out.push_str(&indented);
            }
            Ok(out)
        }
        "fuller" => {
            out.push_str("commit ");
            out.push_str(&oid.to_hex());
            out.push('\n');
            append_merge_header(&mut out, commit, options.abbrev);
            out.push_str("Author:     ");
            append_name_email(&mut out, commit.author());
            out.push('\n');
            out.push_str("AuthorDate: ");
            out.push_str(&format_timestamp(
                commit.author().when(),
                &options.date_format,
                ctx.now_seconds,
            )?);
            out.push('\n');
            out.push_str("Commit:     ");
            append_name_email(&mut out, commit.committer());
            out.push('\n');
            out.push_str("CommitDate: ");
            out.push_str(&format_timestamp(
                commit.committer().when(),
                &options.date_format,
                ctx.now_seconds,
            )?);
            let indented = indent_message_lines(commit.message().trim_end_matches('\n'));
            if !indented.is_empty() {
                out.push_str("\n\n");
                out.push_str(&indented);
            }
            Ok(out)
        }
        "raw" => {
            out.push_str("commit ");
            out.push_str(&oid.to_hex());
            out.push('\n');
            out.push_str("tree ");
            out.push_str(&commit.tree().to_hex());
            out.push('\n');
            for parent in commit.parents() {
                out.push_str("parent ");
                out.push_str(&parent.to_hex());
                out.push('\n');
            }
            out.push_str("author ");
            out.push_str(&commit.author().format());
            out.push('\n');
            out.push_str("committer ");
            out.push_str(&commit.committer().format());
            for (k, v) in commit.extra_headers() {
                out.push('\n');
                out.push_str(k);
                if !v.is_empty() {
                    out.push(' ');
                    for ch in v.chars() {
                        out.push(ch);
                        if ch == '\n' {
                            out.push(' ');
                        }
                    }
                }
            }
            let indented = indent_message_lines(commit.message().trim_end_matches('\n'));
            if !indented.is_empty() {
                out.push_str("\n\n");
                out.push_str(&indented);
            }
            Ok(out)
        }
        "email" => {
            out.push_str("From ");
            out.push_str(&oid.to_hex());
            out.push_str(" Mon Sep 17 00:00:00 2001\n");
            out.push_str("From: ");
            append_name_email(&mut out, commit.author());
            out.push('\n');
            out.push_str("Date: ");
            out.push_str(&format_timestamp(
                commit.author().when(),
                "rfc",
                ctx.now_seconds,
            )?);
            out.push('\n');
            out.push_str("Subject: [PATCH] ");
            out.push_str(&subject);
            out.push('\n');
            if !body.is_empty() {
                out.push('\n');
                out.push_str(body.trim_end_matches('\n'));
            }
            Ok(out)
        }
        other => Err(Error::BadInput(format!("unknown pretty format: {}", other))),
    }
}

fn append_merge_header(out: &mut String, commit: &Commit, abbrev: usize) {
    if commit.parents().len() >= 2 {
        out.push_str("Merge:");
        for p in commit.parents() {
            out.push(' ');
            out.push_str(&abbrev_oid(p, abbrev));
        }
        out.push('\n');
    }
}

fn append_name_email(out: &mut String, sig: &Signature) {
    out.push_str(sig.name());
    out.push_str(" <");
    out.push_str(sig.email());
    out.push('>');
}

/// Expands a `--format=` / `--pretty=` placeholder string for `commit`.
///
/// Supports both named built-in formats (`oneline`, `short`, `medium`, `full`, `fuller`, `raw`,
/// `email`), explicit `format:` / `tformat:` prefixes, and raw placeholder templates including:
/// `%H %h %T %t %P %p %an %ae %ad %aD %ar %at %ai %aI %as %cn %ce %cd %cD %cr %ct %ci %cI %cs
/// %s %f %b %B %N %e %n %% %xNN`, `%+`/`%-`/`% ` magic modifiers, and `%C(...)` / `%Cred` /
/// `%Cgreen` / `%Cblue` / `%Creset` color directives.
pub fn format_commit(
    commit: &Commit,
    format: &str,
    options: &PrettyOptions,
    resolved: Option<&ObjectId>,
) -> Result<String> {
    format_commit_with_context(commit, format, options, resolved, &PrettyContext::default())
}

/// Like [`format_commit`], with additional caller-supplied [`PrettyContext`] (commit notes,
/// explicit color toggle, and reference clock for relative dates).
pub fn format_commit_with_context(
    commit: &Commit,
    format: &str,
    options: &PrettyOptions,
    resolved: Option<&ObjectId>,
    ctx: &PrettyContext,
) -> Result<String> {
    let computed_oid;
    let oid: &ObjectId = match resolved {
        Some(id) => id,
        None => {
            computed_oid = hash_object(ObjectKind::Commit, &commit.serialize());
            &computed_oid
        }
    };

    // Handle named built-in formats or explicit `format:` / `tformat:` prefixes.
    let (template, trailing_nl) = if let Some(rest) = format.strip_prefix("format:") {
        (rest, false)
    } else if let Some(rest) = format.strip_prefix("tformat:") {
        (rest, true)
    } else if matches!(
        format,
        "oneline" | "short" | "medium" | "full" | "fuller" | "raw" | "email"
    ) {
        return format_named_commit(commit, oid, format, options, ctx);
    } else {
        (format, false)
    };

    let (subject, subject_first_line, _subject_raw, body, raw_body) =
        split_message(commit.message());
    let color_enabled = ctx.color.unwrap_or(true);
    let mut out = String::with_capacity(template.len() + 64);

    let bytes = template.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        if bytes[i] != b'%' {
            // Advance one UTF-8 character safely.
            let ch = template[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if i + 1 >= len {
            out.push('%');
            break;
        }

        // Check for %+, %-, %<space> magic modifiers.
        let mut magic: Option<u8> = None;
        let mut idx = i + 1;
        if matches!(bytes[idx], b'+' | b'-' | b' ') && idx + 1 < len {
            magic = Some(bytes[idx]);
            idx += 1;
        }

        let start_out_len = out.len();
        let expanded: Option<String>;
        let consumed: usize;

        match bytes[idx] {
            b'%' if magic.is_none() => {
                expanded = Some("%".to_string());
                consumed = idx + 1 - i;
            }
            b'n' if magic.is_none() => {
                expanded = Some("\n".to_string());
                consumed = idx + 1 - i;
            }
            b'x' if magic.is_none() => {
                if idx + 2 < len {
                    if let (Some(hi), Some(lo)) =
                        (hex_nibble(bytes[idx + 1]), hex_nibble(bytes[idx + 2]))
                    {
                        let byte = (hi << 4) | lo;
                        expanded = Some((byte as char).to_string());
                        consumed = idx + 3 - i;
                    } else {
                        expanded = None;
                        consumed = 1;
                    }
                } else {
                    expanded = None;
                    consumed = 1;
                }
            }
            b'H' => {
                expanded = Some(oid.to_hex());
                consumed = idx + 1 - i;
            }
            b'h' => {
                expanded = Some(abbrev_oid(oid, options.abbrev));
                consumed = idx + 1 - i;
            }
            b'T' => {
                expanded = Some(commit.tree().to_hex());
                consumed = idx + 1 - i;
            }
            b't' => {
                expanded = Some(abbrev_oid(commit.tree(), options.abbrev));
                consumed = idx + 1 - i;
            }
            b'P' => {
                let s = commit
                    .parents()
                    .iter()
                    .map(|p| p.to_hex())
                    .collect::<Vec<_>>()
                    .join(" ");
                expanded = Some(s);
                consumed = idx + 1 - i;
            }
            b'p' => {
                let s = commit
                    .parents()
                    .iter()
                    .map(|p| abbrev_oid(p, options.abbrev))
                    .collect::<Vec<_>>()
                    .join(" ");
                expanded = Some(s);
                consumed = idx + 1 - i;
            }
            b'a' => {
                if idx + 1 < len {
                    let (val, step) =
                        expand_ident_placeholder(commit.author(), bytes[idx + 1], options, ctx)?;
                    expanded = val;
                    consumed = if expanded.is_some() {
                        idx + 1 + step - i
                    } else {
                        1
                    };
                } else {
                    expanded = None;
                    consumed = 1;
                }
            }
            b'c' => {
                if idx + 1 < len {
                    let (val, step) =
                        expand_ident_placeholder(commit.committer(), bytes[idx + 1], options, ctx)?;
                    expanded = val;
                    consumed = if expanded.is_some() {
                        idx + 1 + step - i
                    } else {
                        1
                    };
                } else {
                    expanded = None;
                    consumed = 1;
                }
            }
            b's' => {
                expanded = Some(subject.clone());
                consumed = idx + 1 - i;
            }
            b'f' => {
                expanded = Some(sanitize_subject(&subject_first_line));
                consumed = idx + 1 - i;
            }
            b'b' => {
                expanded = Some(body.clone());
                consumed = idx + 1 - i;
            }
            b'B' => {
                expanded = Some(raw_body.clone());
                consumed = idx + 1 - i;
            }
            b'N' => {
                expanded = Some(ctx.note.clone().unwrap_or_default());
                consumed = idx + 1 - i;
            }
            b'e' => {
                expanded = Some(commit.encoding().unwrap_or("").to_string());
                consumed = idx + 1 - i;
            }
            b'C' => {
                let tail = &template[idx + 1..];
                if let Some(after_open) = tail.strip_prefix('(') {
                    if let Some(close) = after_open.find(')') {
                        let spec = &after_open[..close];
                        let ansi = parse_color_spec(spec, color_enabled)?;
                        expanded = Some(ansi);
                        consumed = (idx + 1) + 1 + close + 1 - i;
                    } else {
                        expanded = None;
                        consumed = 1;
                    }
                } else if tail.starts_with("red") {
                    expanded = Some(if color_enabled {
                        "\x1b[31m".to_string()
                    } else {
                        String::new()
                    });
                    consumed = idx + 1 + 3 - i;
                } else if tail.starts_with("green") {
                    expanded = Some(if color_enabled {
                        "\x1b[32m".to_string()
                    } else {
                        String::new()
                    });
                    consumed = idx + 1 + 5 - i;
                } else if tail.starts_with("blue") {
                    expanded = Some(if color_enabled {
                        "\x1b[34m".to_string()
                    } else {
                        String::new()
                    });
                    consumed = idx + 1 + 4 - i;
                } else if tail.starts_with("reset") {
                    expanded = Some(if color_enabled {
                        "\x1b[m".to_string()
                    } else {
                        String::new()
                    });
                    consumed = idx + 1 + 5 - i;
                } else {
                    expanded = None;
                    consumed = 1;
                }
            }
            _ => {
                expanded = None;
                consumed = 1;
            }
        }

        match expanded {
            Some(val) => {
                apply_magic_and_push(&mut out, start_out_len, magic, &val);
                i += consumed;
            }
            None => {
                // Unknown placeholder: preserve literally starting at '%'.
                out.push('%');
                i += 1;
            }
        }
    }

    if trailing_nl {
        out.push('\n');
    }

    Ok(out)
}

fn apply_magic_and_push(out: &mut String, _start_len: usize, magic: Option<u8>, val: &str) {
    match magic {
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
    }
}

fn expand_ident_placeholder(
    sig: &Signature,
    code: u8,
    options: &PrettyOptions,
    ctx: &PrettyContext,
) -> Result<(Option<String>, usize)> {
    let val = match code {
        b'n' | b'N' => Some(sig.name().to_string()),
        b'e' | b'E' => Some(sig.email().to_string()),
        b'l' | b'L' => {
            let local = sig.email().split('@').next().unwrap_or(sig.email());
            Some(local.to_string())
        }
        b'd' => Some(format_timestamp(
            sig.when(),
            &options.date_format,
            ctx.now_seconds,
        )?),
        b'D' => Some(format_timestamp(sig.when(), "rfc", ctx.now_seconds)?),
        b'r' => Some(format_timestamp(sig.when(), "relative", ctx.now_seconds)?),
        b't' => Some(sig.when().seconds().to_string()),
        b'i' => Some(format_timestamp(sig.when(), "iso", ctx.now_seconds)?),
        b'I' => Some(format_timestamp(sig.when(), "iso-strict", ctx.now_seconds)?),
        b's' => Some(format_timestamp(sig.when(), "short", ctx.now_seconds)?),
        _ => None,
    };
    Ok((val, 1))
}

/// Expands a `--format=` string for an annotated tag.
///
/// Supports both `for-each-ref`-style `%(...)` atoms (`%(objectname)`, `%(objectname:short)`,
/// `%(objecttype)`, `%(object)`, `%(type)`, `%(tag)`, `%(taggername)`, `%(taggeremail)`,
/// `%(taggerdate)`, `%(taggerdate:<fmt>)`, `%(contents)`, `%(contents:subject)`,
/// `%(contents:body)`, `%(subject)`, `%(body)`) and `format_commit`-style `%` placeholders
/// (`%H`, `%h`, `%T`, `%t`, `%an`/`%tn`, `%ae`/`%te`, `%ad`/`%td`, `%aD`/`%tD`, `%ar`/`%tr`,
/// `%at`/`%tt`, `%ai`/`%ti`, `%aI`/`%tI`, `%as`/`%ts`, `%s`, `%f`, `%b`, `%B`, `%n`, `%%`,
/// `%xNN`, `%C(...)`), as well as named formats (`default`/`medium`/`short`/`oneline`/`raw`).
pub fn format_tag(tag: &Tag, format: &str, options: &PrettyOptions) -> Result<String> {
    format_tag_with_context(tag, format, options, &PrettyContext::default())
}

/// Like [`format_tag`], with caller-supplied [`PrettyContext`].
pub fn format_tag_with_context(
    tag: &Tag,
    format: &str,
    options: &PrettyOptions,
    ctx: &PrettyContext,
) -> Result<String> {
    let tag_oid = hash_object(ObjectKind::Tag, &tag.serialize());
    let (subject, subject_first_line, _subject_raw, body, raw_body) =
        split_message(tag.message());
    let color_enabled = ctx.color.unwrap_or(true);

    // Handle named presets for tag display.
    match format {
        "oneline" => {
            return Ok(format!("{} {}", tag_oid.to_hex(), subject));
        }
        "default" | "medium" | "short" | "full" | "fuller" => {
            let mut out = format!("tag {}\n", tag.name());
            if let Some(tagger) = tag.tagger() {
                out.push_str("Tagger: ");
                append_name_email(&mut out, tagger);
                out.push('\n');
                if matches!(format, "default" | "medium" | "fuller") {
                    out.push_str("Date:   ");
                    out.push_str(&format_timestamp(
                        tagger.when(),
                        &options.date_format,
                        ctx.now_seconds,
                    )?);
                    out.push('\n');
                }
            }
            if !tag.message().is_empty() {
                out.push('\n');
                out.push_str(tag.message().trim_end_matches('\n'));
            }
            return Ok(out);
        }
        "raw" => {
            return Ok(String::from_utf8_lossy(&tag.serialize()).into_owned());
        }
        _ => {}
    }

    let (template, trailing_nl) = if let Some(rest) = format.strip_prefix("format:") {
        (rest, false)
    } else if let Some(rest) = format.strip_prefix("tformat:") {
        (rest, true)
    } else {
        (format, false)
    };

    let mut out = String::with_capacity(template.len() + 64);
    let bytes = template.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        if bytes[i] != b'%' {
            let ch = template[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if i + 1 >= len {
            out.push('%');
            break;
        }

        // `%(atom)` syntax (for-each-ref / git tag --format=...)
        if bytes[i + 1] == b'(' {
            if let Some(rel_close) = template[i + 2..].find(')') {
                let atom = &template[i + 2..i + 2 + rel_close];
                let expanded = expand_tag_atom(
                    tag,
                    &tag_oid,
                    atom,
                    &subject,
                    &body,
                    &raw_body,
                    options,
                    ctx,
                    color_enabled,
                )?;
                out.push_str(&expanded);
                i = i + 2 + rel_close + 1;
                continue;
            }
        }

        let mut magic: Option<u8> = None;
        let mut idx = i + 1;
        if matches!(bytes[idx], b'+' | b'-' | b' ') && idx + 1 < len {
            magic = Some(bytes[idx]);
            idx += 1;
        }

        let start_out_len = out.len();
        let expanded: Option<String>;
        let consumed: usize;

        match bytes[idx] {
            b'%' if magic.is_none() => {
                expanded = Some("%".to_string());
                consumed = idx + 1 - i;
            }
            b'n' if magic.is_none() => {
                expanded = Some("\n".to_string());
                consumed = idx + 1 - i;
            }
            b'x' if magic.is_none() => {
                if idx + 2 < len {
                    if let (Some(hi), Some(lo)) =
                        (hex_nibble(bytes[idx + 1]), hex_nibble(bytes[idx + 2]))
                    {
                        let byte = (hi << 4) | lo;
                        expanded = Some((byte as char).to_string());
                        consumed = idx + 3 - i;
                    } else {
                        expanded = None;
                        consumed = 1;
                    }
                } else {
                    expanded = None;
                    consumed = 1;
                }
            }
            b'H' => {
                expanded = Some(tag_oid.to_hex());
                consumed = idx + 1 - i;
            }
            b'h' => {
                expanded = Some(abbrev_oid(&tag_oid, options.abbrev));
                consumed = idx + 1 - i;
            }
            b'T' => {
                expanded = Some(tag.object().to_hex());
                consumed = idx + 1 - i;
            }
            b't' => {
                // Check if `%tn`, `%te`, `%td`, etc. (tagger ident shorthand) vs `%t` (short target oid).
                if idx + 1 < len
                    && matches!(
                        bytes[idx + 1],
                        b'n' | b'N' | b'e' | b'E' | b'd' | b'D' | b'r' | b't' | b'i' | b'I' | b's'
                    )
                {
                    if let Some(tagger) = tag.tagger() {
                        let (val, step) =
                            expand_ident_placeholder(tagger, bytes[idx + 1], options, ctx)?;
                        expanded = val;
                        consumed = idx + 1 + step - i;
                    } else {
                        expanded = Some(String::new());
                        consumed = idx + 2 - i;
                    }
                } else {
                    expanded = Some(abbrev_oid(tag.object(), options.abbrev));
                    consumed = idx + 1 - i;
                }
            }
            b'a' | b'c' => {
                if idx + 1 < len {
                    if let Some(tagger) = tag.tagger() {
                        let (val, step) =
                            expand_ident_placeholder(tagger, bytes[idx + 1], options, ctx)?;
                        expanded = val;
                        consumed = if expanded.is_some() {
                            idx + 1 + step - i
                        } else {
                            1
                        };
                    } else if matches!(
                        bytes[idx + 1],
                        b'n' | b'N' | b'e' | b'E' | b'l' | b'L' | b'd' | b'D' | b'r' | b't' | b'i' | b'I' | b's'
                    ) {
                        expanded = Some(String::new());
                        consumed = idx + 2 - i;
                    } else {
                        expanded = None;
                        consumed = 1;
                    }
                } else {
                    expanded = None;
                    consumed = 1;
                }
            }
            b's' => {
                expanded = Some(subject.clone());
                consumed = idx + 1 - i;
            }
            b'f' => {
                expanded = Some(sanitize_subject(&subject_first_line));
                consumed = idx + 1 - i;
            }
            b'b' => {
                expanded = Some(body.clone());
                consumed = idx + 1 - i;
            }
            b'B' => {
                expanded = Some(raw_body.clone());
                consumed = idx + 1 - i;
            }
            b'C' => {
                let tail = &template[idx + 1..];
                if let Some(after_open) = tail.strip_prefix('(') {
                    if let Some(close) = after_open.find(')') {
                        let spec = &after_open[..close];
                        let ansi = parse_color_spec(spec, color_enabled)?;
                        expanded = Some(ansi);
                        consumed = (idx + 1) + 1 + close + 1 - i;
                    } else {
                        expanded = None;
                        consumed = 1;
                    }
                } else {
                    expanded = None;
                    consumed = 1;
                }
            }
            _ => {
                expanded = None;
                consumed = 1;
            }
        }

        match expanded {
            Some(val) => {
                apply_magic_and_push(&mut out, start_out_len, magic, &val);
                i += consumed;
            }
            None => {
                out.push('%');
                i += 1;
            }
        }
    }

    if trailing_nl {
        out.push('\n');
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn expand_tag_atom(
    tag: &Tag,
    tag_oid: &ObjectId,
    atom: &str,
    subject: &str,
    body: &str,
    raw_body: &str,
    options: &PrettyOptions,
    ctx: &PrettyContext,
    color_enabled: bool,
) -> Result<String> {
    if let Some(spec) = atom.strip_prefix("color:") {
        return parse_color_spec(spec, color_enabled);
    }
    if let Some(date_fmt) = atom.strip_prefix("taggerdate:") {
        return match tag.tagger() {
            Some(sig) => format_timestamp(sig.when(), date_fmt, ctx.now_seconds),
            None => Ok(String::new()),
        };
    }
    if let Some(rest) = atom.strip_prefix("objectname:short=") {
        let n = rest
            .parse::<usize>()
            .map_err(|_| Error::BadInput(format!("invalid abbrev length in atom: {}", atom)))?;
        return Ok(abbrev_oid(tag_oid, n));
    }
    if let Some(rest) = atom.strip_prefix("object:short=") {
        let n = rest
            .parse::<usize>()
            .map_err(|_| Error::BadInput(format!("invalid abbrev length in atom: {}", atom)))?;
        return Ok(abbrev_oid(tag.object(), n));
    }

    match atom {
        "objectname" => Ok(tag_oid.to_hex()),
        "objectname:short" => Ok(abbrev_oid(tag_oid, options.abbrev)),
        "objecttype" => Ok("tag".to_string()),
        "object" => Ok(tag.object().to_hex()),
        "object:short" => Ok(abbrev_oid(tag.object(), options.abbrev)),
        "type" => Ok(tag.target_kind().as_str().to_string()),
        "tag" => Ok(tag.name().to_string()),
        "refname" => Ok(format!("refs/tags/{}", tag.name())),
        "refname:short" => Ok(tag.name().to_string()),
        "tagger" => Ok(tag.tagger().map(|s| s.format()).unwrap_or_default()),
        "taggername" => Ok(tag.tagger().map(|s| s.name().to_string()).unwrap_or_default()),
        "taggeremail" => Ok(tag
            .tagger()
            .map(|s| format!("<{}>", s.email()))
            .unwrap_or_default()),
        "taggeremail:trim" => Ok(tag
            .tagger()
            .map(|s| s.email().to_string())
            .unwrap_or_default()),
        "taggerdate" => match tag.tagger() {
            Some(sig) => format_timestamp(sig.when(), &options.date_format, ctx.now_seconds),
            None => Ok(String::new()),
        },
        "contents" => Ok(raw_body.to_string()),
        "contents:subject" | "subject" => Ok(subject.to_string()),
        "contents:body" | "body" => Ok(body.to_string()),
        other => Err(Error::BadInput(format!(
            "unknown tag format atom: %({})",
            other
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_commit() -> (Commit, ObjectId) {
        let tree = ObjectId::from_hex("2e81171448eb9f2ee3821e3d447aa6b2fe3ddba1").unwrap();
        let author = Signature::new(
            "A U Thor",
            "author@example.com",
            Timestamp::new(1_112_911_993, -420),
        );
        let committer = Signature::new(
            "C O Mitter",
            "committer@example.com",
            Timestamp::new(1_112_912_000, 330),
        );
        let commit = Commit::new(
            tree,
            vec![],
            author,
            committer,
            vec![("encoding".to_string(), "ISO-8859-1".to_string())],
            "First line of subject\n\nBody paragraph one.\nLine two of body.\n",
        );
        let oid = hash_object(ObjectKind::Commit, &commit.serialize());
        (commit, oid)
    }

    fn merge_commit() -> (Commit, ObjectId) {
        let tree = ObjectId::from_hex("acbebf5b7f3c28297aab816ca87f824084962028").unwrap();
        let p1 = ObjectId::from_hex("385631c5a71d1912f82f8243143a48b1cb7af97d").unwrap();
        let p2 = ObjectId::from_hex("6757eaa378bbbe02e891125e88d0aa2f1350ffba").unwrap();
        let sig = Signature::new(
            "A U Thor",
            "author@example.com",
            Timestamp::new(1_112_912_300, 0),
        );
        let commit = Commit::new(tree, vec![p1, p2], sig.clone(), sig, vec![], "Merge side\n");
        let oid = hash_object(ObjectKind::Commit, &commit.serialize());
        (commit, oid)
    }

    #[test]
    fn default_pretty_options() {
        let o = PrettyOptions::default();
        assert_eq!(o.abbrev, 7);
        assert_eq!(o.date_format, "default");
        assert!(!o.use_commit_tz);
    }

    #[test]
    fn date_formats_match_git_byte_for_byte() {
        let cases: &[(i64, i16, &str, &str, &str, &str, &str, &str, &str)] = &[
            (
                0,
                0,
                "Thu Jan 1 00:00:00 1970 +0000",
                "1970-01-01 00:00:00 +0000",
                "1970-01-01T00:00:00+00:00",
                "Thu, 1 Jan 1970 00:00:00 +0000",
                "1970-01-01",
                "0 +0000",
                "0",
            ),
            (
                1_112_911_993,
                -420,
                "Thu Apr 7 15:13:13 2005 -0700",
                "2005-04-07 15:13:13 -0700",
                "2005-04-07T15:13:13-07:00",
                "Thu, 7 Apr 2005 15:13:13 -0700",
                "2005-04-07",
                "1112911993 -0700",
                "1112911993",
            ),
            (
                1_112_912_000,
                330,
                "Fri Apr 8 03:43:20 2005 +0530",
                "2005-04-08 03:43:20 +0530",
                "2005-04-08T03:43:20+05:30",
                "Fri, 8 Apr 2005 03:43:20 +0530",
                "2005-04-08",
                "1112912000 +0530",
                "1112912000",
            ),
            // Leap day 2000
            (
                951_782_400,
                0,
                "Tue Feb 29 00:00:00 2000 +0000",
                "2000-02-29 00:00:00 +0000",
                "2000-02-29T00:00:00+00:00",
                "Tue, 29 Feb 2000 00:00:00 +0000",
                "2000-02-29",
                "951782400 +0000",
                "951782400",
            ),
            // Leap day 2024 shifted across midnight by -0500
            (
                1_709_164_800,
                -300,
                "Wed Feb 28 19:00:00 2024 -0500",
                "2024-02-28 19:00:00 -0500",
                "2024-02-28T19:00:00-05:00",
                "Wed, 28 Feb 2024 19:00:00 -0500",
                "2024-02-28",
                "1709164800 -0500",
                "1709164800",
            ),
            // Year 2050
            (
                2_524_608_000,
                540,
                "Sat Jan 1 09:00:00 2050 +0900",
                "2050-01-01 09:00:00 +0900",
                "2050-01-01T09:00:00+09:00",
                "Sat, 1 Jan 2050 09:00:00 +0900",
                "2050-01-01",
                "2524608000 +0900",
                "2524608000",
            ),
        ];

        for &(secs, tz, def, iso, strict, rfc, short, raw, unix) in cases {
            let ts = Timestamp::new(secs, tz);
            assert_eq!(format_timestamp(&ts, "default", None).unwrap(), def);
            assert_eq!(format_timestamp(&ts, "iso", None).unwrap(), iso);
            assert_eq!(format_timestamp(&ts, "iso-strict", None).unwrap(), strict);
            assert_eq!(format_timestamp(&ts, "rfc", None).unwrap(), rfc);
            assert_eq!(format_timestamp(&ts, "short", None).unwrap(), short);
            assert_eq!(format_timestamp(&ts, "raw", None).unwrap(), raw);
            assert_eq!(format_timestamp(&ts, "unix", None).unwrap(), unix);
        }

        // Relative date checks against deterministic clock
        let now = 2_000_000_000i64;
        assert_eq!(format_relative_date(now + 10, now), "in the future");
        assert_eq!(format_relative_date(now - 1, now), "1 second ago");
        assert_eq!(format_relative_date(now - 59, now), "59 seconds ago");
        assert_eq!(format_relative_date(now - 90, now), "2 minutes ago");
        assert_eq!(format_relative_date(now - 5400, now), "2 hours ago");
        assert_eq!(format_relative_date(now - 172_800, now), "2 days ago");
        assert_eq!(format_relative_date(now - 1_209_600, now), "2 weeks ago");
        assert_eq!(format_relative_date(now - 31_536_000, now), "1 year ago");
        assert_eq!(
            format_relative_date(now - 40_000_000, now),
            "1 year, 3 months ago"
        );
        assert_eq!(format_relative_date(now - 63_072_000, now), "2 years ago");
    }

    #[test]
    fn commit_placeholders_and_colors_and_hex_bytes() {
        let (commit, oid) = sample_commit();
        let opts = PrettyOptions::default();

        let fmt = concat!(
            "H=%H|h=%h|T=%T|t=%t|P=%P|p=%p|",
            "an=%an|ae=%ae|ad=%ad|aD=%aD|at=%at|ai=%ai|aI=%aI|as=%as|",
            "cn=%cn|ce=%ce|cd=%cd|cD=%cD|ct=%ct|ci=%ci|cI=%cI|cs=%cs|",
            "s=%s|f=%f|e=%e|pct=%%|x00=%x00|x41=%x41|nl=%n|",
            "c=%C(red)hi%C(reset)|cb=%C(bold blue)ok%C(reset)|hex=%C(#ff00aa)x%C(208)y%Creset"
        );
        let got = format_commit(&commit, fmt, &opts, Some(&oid)).unwrap();
        let expected = format!(
            concat!(
                "H={h_full}|h={h_short}|T=2e81171448eb9f2ee3821e3d447aa6b2fe3ddba1|t=2e81171|P=|p=|",
                "an=A U Thor|ae=author@example.com|ad=Thu Apr 7 15:13:13 2005 -0700|aD=Thu, 7 Apr 2005 15:13:13 -0700|at=1112911993|ai=2005-04-07 15:13:13 -0700|aI=2005-04-07T15:13:13-07:00|as=2005-04-07|",
                "cn=C O Mitter|ce=committer@example.com|cd=Fri Apr 8 03:43:20 2005 +0530|cD=Fri, 8 Apr 2005 03:43:20 +0530|ct=1112912000|ci=2005-04-08 03:43:20 +0530|cI=2005-04-08T03:43:20+05:30|cs=2005-04-08|",
                "s=First line of subject|f=First-line-of-subject|e=ISO-8859-1|pct=%|x00=\0|x41=A|nl=\n|",
                "c=\x1b[31mhi\x1b[m|cb=\x1b[1;34mok\x1b[m|hex=\x1b[38;2;255;0;170mx\x1b[38;5;208my\x1b[m"
            ),
            h_full = oid.to_hex(),
            h_short = &oid.to_hex()[..7],
        );
        assert_eq!(got, expected);

        // Verify %b and %B and %N
        let ctx = PrettyContext {
            note: Some("review: ok\n".to_string()),
            color: Some(false),
            now_seconds: Some(1_112_912_060),
        };
        let got_body = format_commit_with_context(
            &commit,
            "b=[%b] B=[%B] N=[%N] ar=[%ar] c=[%C(red)no%C(reset)] a=[%C(always,red)yes%C(always,reset)]",
            &opts,
            Some(&oid),
            &ctx,
        )
        .unwrap();
        assert_eq!(
            got_body,
            "b=[Body paragraph one.\nLine two of body.\n] B=[First line of subject\n\nBody paragraph one.\nLine two of body.\n] N=[review: ok\n] ar=[67 seconds ago] c=[no] a=[\x1b[31myes\x1b[m]"
        );

        // Verify %P / %p on merge commit
        let (mc, moid) = merge_commit();
        let mp = format_commit(&mc, "%P|%p", &opts, Some(&moid)).unwrap();
        assert_eq!(
            mp,
            "385631c5a71d1912f82f8243143a48b1cb7af97d 6757eaa378bbbe02e891125e88d0aa2f1350ffba|385631c 6757eaa"
        );
    }

    #[test]
    fn sanitize_subject_matches_git_edge_cases() {
        assert_eq!(sanitize_subject("Hello, world!"), "Hello-world");
        assert_eq!(sanitize_subject("  leading and trailing  "), "leading-and-trailing");
        assert_eq!(sanitize_subject("foo...bar..baz"), "foo.bar.baz");
        assert_eq!(sanitize_subject("a/b:c;d?e*f[g]h^i~j\\k"), "a-b-c-d-e-f-g-h-i-j-k");
        assert_eq!(sanitize_subject(".hidden.dot."), ".hidden.dot");
        assert_eq!(sanitize_subject("a---b___c"), "a-b___c");
        assert_eq!(sanitize_subject("..foo.."), ".foo");
        assert_eq!(sanitize_subject("---"), "");
        assert_eq!(
            sanitize_subject("  Foo---Bar..Baz/Qux! (v1.2.3)  "),
            "Foo-Bar.Baz-Qux-v1.2.3"
        );
    }

    #[test]
    fn named_commit_formats_match_git() {
        let (mc, moid) = merge_commit();
        let opts = PrettyOptions::default();
        let hex = moid.to_hex();

        assert_eq!(
            format_commit(&mc, "oneline", &opts, Some(&moid)).unwrap(),
            format!("{} Merge side", hex)
        );
        assert_eq!(
            format_commit(&mc, "short", &opts, Some(&moid)).unwrap(),
            format!(
                "commit {}\nMerge: 385631c 6757eaa\nAuthor: A U Thor <author@example.com>\n\n    Merge side",
                hex
            )
        );
        assert_eq!(
            format_commit(&mc, "medium", &opts, Some(&moid)).unwrap(),
            format!(
                "commit {}\nMerge: 385631c 6757eaa\nAuthor: A U Thor <author@example.com>\nDate:   Thu Apr 7 22:18:20 2005 +0000\n\n    Merge side",
                hex
            )
        );
        assert_eq!(
            format_commit(&mc, "full", &opts, Some(&moid)).unwrap(),
            format!(
                "commit {}\nMerge: 385631c 6757eaa\nAuthor: A U Thor <author@example.com>\nCommit: A U Thor <author@example.com>\n\n    Merge side",
                hex
            )
        );
        assert_eq!(
            format_commit(&mc, "fuller", &opts, Some(&moid)).unwrap(),
            format!(
                "commit {}\nMerge: 385631c 6757eaa\nAuthor:     A U Thor <author@example.com>\nAuthorDate: Thu Apr 7 22:18:20 2005 +0000\nCommit:     A U Thor <author@example.com>\nCommitDate: Thu Apr 7 22:18:20 2005 +0000\n\n    Merge side",
                hex
            )
        );
        assert_eq!(
            format_commit(&mc, "raw", &opts, Some(&moid)).unwrap(),
            format!(
                "commit {}\ntree acbebf5b7f3c28297aab816ca87f824084962028\nparent 385631c5a71d1912f82f8243143a48b1cb7af97d\nparent 6757eaa378bbbe02e891125e88d0aa2f1350ffba\nauthor A U Thor <author@example.com> 1112912300 +0000\ncommitter A U Thor <author@example.com> 1112912300 +0000\n\n    Merge side",
                hex
            )
        );
    }

    #[test]
    fn format_tag_atoms_placeholders_and_presets() {
        let target = ObjectId::from_hex("ba803cc23018b4042a3650e037137ccb03e825d6").unwrap();
        let tagger = Signature::new(
            "A U Thor",
            "author@example.com",
            Timestamp::new(1_112_912_400, -240),
        );
        let tag = Tag::new(
            target,
            ObjectKind::Commit,
            "v1.0",
            Some(tagger),
            "Release v1.0\n\nTag body line.\n",
        );
        let tag_oid = hash_object(ObjectKind::Tag, &tag.serialize());
        let opts = PrettyOptions::default();

        let atoms = format_tag(
            &tag,
            "%(refname)|%(objectname)|%(objectname:short)|%(objecttype)|%(object)|%(type)|%(tag)|%(taggername)|%(taggeremail)|%(taggerdate:iso)|%(contents:subject)|%(contents:body)",
            &opts,
        )
        .unwrap();
        assert_eq!(
            atoms,
            format!(
                "refs/tags/v1.0|{}|{}|tag|ba803cc23018b4042a3650e037137ccb03e825d6|commit|v1.0|A U Thor|<author@example.com>|2005-04-07 18:20:00 -0400|Release v1.0|Tag body line.\n",
                tag_oid.to_hex(),
                &tag_oid.to_hex()[..7]
            )
        );

        let percent = format_tag(&tag, "%H|%h|%T|%t|%tn|%te|%ti|%s|%f", &opts).unwrap();
        assert_eq!(
            percent,
            format!(
                "{}|{}|ba803cc23018b4042a3650e037137ccb03e825d6|ba803cc|A U Thor|author@example.com|2005-04-07 18:20:00 -0400|Release v1.0|Release-v1.0",
                tag_oid.to_hex(),
                &tag_oid.to_hex()[..7]
            )
        );

        let preset = format_tag(&tag, "medium", &opts).unwrap();
        assert_eq!(
            preset,
            "tag v1.0\nTagger: A U Thor <author@example.com>\nDate:   Thu Apr 7 18:20:00 2005 -0400\n\nRelease v1.0\n\nTag body line."
        );
    }

    #[test]
    fn raw_body_trailing_newlines_and_multiline_subject_match_git() {
        let tree = ObjectId::from_hex("2e81171448eb9f2ee3821e3d447aa6b2fe3ddba1").unwrap();
        let sig = Signature::new(
            "A U Thor",
            "author@example.com",
            Timestamp::new(1_112_911_993, -420),
        );
        let opts = PrettyOptions::default();

        // 1. Commit message without trailing newline: neither %b nor %B fabricates '\n'.
        let c1 = Commit::new(
            tree,
            vec![],
            sig.clone(),
            sig.clone(),
            vec![],
            "Subject line\n\nBody without trailing nl",
        );
        let oid1 = hash_object(ObjectKind::Commit, &c1.serialize());
        assert_eq!(
            format_commit(&c1, "%s|%f|%b|%B", &opts, Some(&oid1)).unwrap(),
            "Subject line|Subject-line|Body without trailing nl|Subject line\n\nBody without trailing nl"
        );

        // 2. Trailing blank lines are preserved verbatim in %B and %b.
        let c2 = Commit::new(
            tree,
            vec![],
            sig.clone(),
            sig.clone(),
            vec![],
            "Only subject\n\n\n",
        );
        let oid2 = hash_object(ObjectKind::Commit, &c2.serialize());
        assert_eq!(
            format_commit(&c2, "%s|%f|%b|%B", &opts, Some(&oid2)).unwrap(),
            "Only subject|Only-subject||Only subject\n\n\n"
        );

        let c3 = Commit::new(
            tree,
            vec![],
            sig.clone(),
            sig.clone(),
            vec![],
            "Subj\n\nBody\n\n\n",
        );
        let oid3 = hash_object(ObjectKind::Commit, &c3.serialize());
        assert_eq!(
            format_commit(&c3, "%s|%f|%b|%B", &opts, Some(&oid3)).unwrap(),
            "Subj|Subj|Body\n\n\n|Subj\n\nBody\n\n\n"
        );

        // 3. Multi-line subject: %s joins with space, %f sanitizes ONLY first line,
        //    named format `short` indents each subject line preserving line breaks.
        let c4 = Commit::new(
            tree,
            vec![],
            sig.clone(),
            sig.clone(),
            vec![],
            "First line\nSecond line\n\nBody here.\n",
        );
        let oid4 = hash_object(ObjectKind::Commit, &c4.serialize());
        assert_eq!(
            format_commit(&c4, "%s|%f|%b|%B", &opts, Some(&oid4)).unwrap(),
            "First line Second line|First-line|Body here.\n|First line\nSecond line\n\nBody here.\n"
        );
        assert_eq!(
            format_commit(&c4, "short", &opts, Some(&oid4)).unwrap(),
            format!(
                "commit {}\nAuthor: A U Thor <author@example.com>\n\n    First line\n    Second line",
                oid4.to_hex()
            )
        );
        assert_eq!(
            format_commit(&c4, "oneline", &opts, Some(&oid4)).unwrap(),
            format!("{} First line Second line", oid4.to_hex())
        );
    }

    #[test]
    fn empty_and_whitespace_only_commit_messages() {
        let tree = ObjectId::from_hex("2e81171448eb9f2ee3821e3d447aa6b2fe3ddba1").unwrap();
        let sig = Signature::new(
            "A U Thor",
            "author@example.com",
            Timestamp::new(1_112_911_993, -420),
        );
        let opts = PrettyOptions::default();

        // For empty/whitespace-only messages, %B preserves the raw message bytes verbatim,
        // while %s, %f, %b and named formats produce empty subject/body.
        for (msg, expected_raw) in [("", ""), ("   \n\t\n", "   \n\t\n")] {
            let c = Commit::new(tree, vec![], sig.clone(), sig.clone(), vec![], msg);
            let oid = hash_object(ObjectKind::Commit, &c.serialize());
            assert_eq!(
                format_commit(&c, "%s|%f|%b|%B", &opts, Some(&oid)).unwrap(),
                format!("|||{}", expected_raw)
            );
            assert_eq!(
                format_commit(&c, "oneline", &opts, Some(&oid)).unwrap(),
                format!("{} ", oid.to_hex())
            );
            assert_eq!(
                format_commit(&c, "short", &opts, Some(&oid)).unwrap(),
                format!("commit {}\nAuthor: A U Thor <author@example.com>", oid.to_hex())
            );
            assert_eq!(
                format_commit(&c, "medium", &opts, Some(&oid)).unwrap(),
                format!(
                    "commit {}\nAuthor: A U Thor <author@example.com>\nDate:   Thu Apr 7 15:13:13 2005 -0700",
                    oid.to_hex()
                )
            );
            assert_eq!(
                format_commit(&c, "raw", &opts, Some(&oid)).unwrap(),
                format!(
                    "commit {}\ntree 2e81171448eb9f2ee3821e3d447aa6b2fe3ddba1\nauthor A U Thor <author@example.com> 1112911993 -0700\ncommitter A U Thor <author@example.com> 1112911993 -0700",
                    oid.to_hex()
                )
            );
        }
    }
}
