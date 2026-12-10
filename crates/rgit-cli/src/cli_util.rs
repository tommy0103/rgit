//! Shared CLI utilities: structured errors with upstream exit codes, identity resolution,
//! Git date parsing, C-style path quoting (`core.quotePath`), pathspec construction, and
//! revision / treeish / abbreviation helpers.

use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_index_worktree::{
    checkout_tree, CheckoutTreeOptions, CheckoutTreeReport, Index, StatData,
};
use rgit_object::{
    hash_object, sanitize_ident_field, Commit, FileMode, ObjectId, ObjectKind, Signature, Timestamp,
    Tree,
};
use rgit_odb_pack::Odb;
use rgit_refs_config::{
    AttributeStack, AttributeValue, Config, Head, IgnoreStack, Pathspec, RefName, RefStore,
    ReflogEntry,
};
use rgit_revwalk_diff::pretty::format_timestamp;
use rgit_revwalk_diff::{peel, resolve_single_object, IndexView};
use rgit_transport::{collect_missing_blobs, discover_repo_promisor, lazy_fetch_objects};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// CliError & exit-code conventions
// ---------------------------------------------------------------------------

/// A CLI failure carrying the exact process exit code (`1`, `128`, or `129`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliError {
    /// Human-readable error message (empty for silent exit codes).
    pub message: String,
    /// Process exit code (`1` = normal failure, `128` = fatal, `129` = usage/option error).
    pub code: i32,
    /// Print the message verbatim, without Git's `fatal:`/`error:` prefix.
    pub bare: bool,
}

impl CliError {
    /// Constructs an error with an explicit exit code and message.
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        CliError {
            message: message.into(),
            code,
            bare: false,
        }
    }

    /// Exit code `1` — ordinary command failure (e.g. diff found differences, grep no match).
    pub fn fail(message: impl Into<String>) -> Self {
        CliError::new(1, message)
    }

    /// Exit code `128` — fatal runtime or repository error.
    pub fn fatal(message: impl Into<String>) -> Self {
        CliError::new(128, message)
    }

    /// Exit code `129` — invalid CLI flag or usage error.
    pub fn usage(message: impl Into<String>) -> Self {
        CliError::new(129, message)
    }

    /// Silent exit with `code` (prints nothing to stderr).
    pub fn silent(code: i32) -> Self {
        CliError::new(code, String::new())
    }

    /// Exit with `code`, printing `message` verbatim (no `fatal:`/`error:` prefix).
    ///
    /// Used for the few Git messages that are written with `fprintf(stderr, ...)` rather than
    /// `die()`/`error()`, such as `Aborting commit due to empty commit message.`.
    pub fn bare(code: i32, message: impl Into<String>) -> Self {
        CliError {
            message: message.into(),
            code,
            bare: true,
        }
    }

    /// Prints the error message to stderr using Git's standard prefix conventions.
    pub fn print(&self) {
        if self.message.is_empty() {
            return;
        }
        if self.bare {
            eprintln!("{}", self.message);
            return;
        }
        if self.message.starts_with("fatal:")
            || self.message.starts_with("error:")
            || self.message.starts_with("usage:")
            || self.message.starts_with("git:")
        {
            eprintln!("{}", self.message);
        } else if self.code == 128 {
            eprintln!("fatal: {}", self.message);
        } else {
            eprintln!("error: {}", self.message);
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CliError {}

impl From<io::Error> for CliError {
    fn from(err: io::Error) -> Self {
        CliError::fatal(err.to_string())
    }
}

impl From<String> for CliError {
    fn from(msg: String) -> Self {
        CliError::fatal(msg)
    }
}

impl From<rgit_object::Error> for CliError {
    fn from(err: rgit_object::Error) -> Self {
        CliError::fatal(err.to_string())
    }
}

impl From<rgit_refs_config::Error> for CliError {
    fn from(err: rgit_refs_config::Error) -> Self {
        CliError::fatal(err.to_string())
    }
}

impl From<rgit_odb_pack::Error> for CliError {
    fn from(err: rgit_odb_pack::Error) -> Self {
        CliError::fatal(err.to_string())
    }
}

impl From<rgit_revwalk_diff::Error> for CliError {
    fn from(err: rgit_revwalk_diff::Error) -> Self {
        CliError::fatal(err.to_string())
    }
}

impl From<rgit_index_worktree::Error> for CliError {
    fn from(err: rgit_index_worktree::Error) -> Self {
        CliError::fatal(err.to_string())
    }
}

impl From<rgit_merge_rebase::Error> for CliError {
    fn from(err: rgit_merge_rebase::Error) -> Self {
        CliError::fatal(err.to_string())
    }
}

impl From<rgit_transport::Error> for CliError {
    fn from(err: rgit_transport::Error) -> Self {
        CliError::fatal(err.to_string())
    }
}

// ---------------------------------------------------------------------------
// Identity resolution (`IdentResolver`)
// ---------------------------------------------------------------------------

/// Which identity role is being resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdentKind {
    Author,
    Committer,
    Tagger,
}

/// Resolves author, committer, and tagger [`Signature`]s from CLI overrides, environment
/// variables (`GIT_AUTHOR_*`, `GIT_COMMITTER_*`, `EMAIL`), and layered Git config
/// (`author.*`, `committer.*`, `user.*`).
pub struct IdentResolver<'a> {
    config: &'a Config,
    env: EnvSource,
    now_secs: i64,
    default_tz: i16,
}

enum EnvSource {
    Process,
    Map(BTreeMap<String, String>),
}

impl EnvSource {
    fn get(&self, key: &str) -> Option<String> {
        match self {
            EnvSource::Process => std::env::var(key).ok(),
            EnvSource::Map(m) => m.get(key).cloned(),
        }
    }
}

impl<'a> IdentResolver<'a> {
    /// Creates a resolver backed by the real process environment and wall clock.
    pub fn new(config: &'a Config) -> Self {
        let now_secs = current_unix_seconds();
        let tz = local_tz_offset_minutes(now_secs);
        IdentResolver {
            config,
            env: EnvSource::Process,
            now_secs,
            default_tz: tz,
        }
    }

    /// Creates a deterministic resolver backed by an explicit environment map, timestamp, and tz.
    pub fn with_env(
        config: &'a Config,
        env_map: BTreeMap<String, String>,
        now_secs: i64,
        default_tz: i16,
    ) -> Self {
        IdentResolver {
            config,
            env: EnvSource::Map(env_map),
            now_secs,
            default_tz,
        }
    }

    /// Resolves the author signature, honouring optional `--author` and `--date` overrides.
    pub fn resolve_author(
        &self,
        author_override: Option<&str>,
        date_override: Option<&str>,
    ) -> Result<Signature, CliError> {
        self.resolve(IdentKind::Author, author_override, date_override)
    }

    /// Resolves the committer signature, honouring an optional explicit date override.
    pub fn resolve_committer(&self, date_override: Option<&str>) -> Result<Signature, CliError> {
        self.resolve(IdentKind::Committer, None, date_override)
    }

    /// Resolves the tagger signature (uses committer identity rules, matching upstream Git).
    pub fn resolve_tagger(&self, date_override: Option<&str>) -> Result<Signature, CliError> {
        self.resolve(IdentKind::Tagger, None, date_override)
    }

    /// Formats `<Name> <<email>> <ts> <tz>` for `git var GIT_{AUTHOR,COMMITTER}_IDENT`.
    pub fn format_ident_var(&self, kind: IdentKind) -> Result<String, CliError> {
        Ok(self.resolve(kind, None, None)?.format())
    }

    fn resolve(
        &self,
        kind: IdentKind,
        explicit_override: Option<&str>,
        date_override: Option<&str>,
    ) -> Result<Signature, CliError> {
        let use_config_only = self
            .config
            .get_bool("user.useconfigonly")
            .and_then(|r| r.ok())
            .unwrap_or(false);

        let (name_env, email_env, date_env, role_section, role_label) = match kind {
            IdentKind::Author => (
                "GIT_AUTHOR_NAME",
                "GIT_AUTHOR_EMAIL",
                "GIT_AUTHOR_DATE",
                "author",
                "Author",
            ),
            IdentKind::Committer | IdentKind::Tagger => (
                "GIT_COMMITTER_NAME",
                "GIT_COMMITTER_EMAIL",
                "GIT_COMMITTER_DATE",
                "committer",
                "Committer",
            ),
        };

        let (raw_name, raw_email) = if let Some(ov) = explicit_override {
            parse_author_override(ov)?
        } else {
            let name = self
                .non_empty_env(name_env)
                .or_else(|| self.config.get(&format!("{}.name", role_section)))
                .or_else(|| self.config.get("user.name"))
                .or_else(|| {
                    if use_config_only {
                        None
                    } else {
                        self.non_empty_env("USER")
                            .or_else(|| self.non_empty_env("LOGNAME"))
                    }
                })
                .ok_or_else(|| {
                    CliError::fatal(format!(
                        "{} identity unknown\n\n*** Please tell me who you are.",
                        role_label
                    ))
                })?;

            let email = self
                .non_empty_env(email_env)
                .or_else(|| self.config.get(&format!("{}.email", role_section)))
                .or_else(|| self.config.get("user.email"))
                .or_else(|| {
                    if use_config_only {
                        None
                    } else {
                        self.non_empty_env("EMAIL")
                    }
                })
                .or_else(|| {
                    if use_config_only {
                        None
                    } else {
                        let user = self
                            .non_empty_env("USER")
                            .or_else(|| self.non_empty_env("LOGNAME"))?;
                        let host = self
                            .non_empty_env("HOSTNAME")
                            .or_else(read_system_hostname)
                            .unwrap_or_else(|| "localhost".to_string());
                        Some(format!("{}@{}", user, host))
                    }
                })
                .ok_or_else(|| {
                    CliError::fatal(format!(
                        "{} identity unknown\n\n*** Please tell me who you are.",
                        role_label
                    ))
                })?;

            (name, email)
        };

        let name = sanitize_ident_field(&raw_name);
        let email = sanitize_ident_field(&raw_email);
        if name.is_empty() {
            return Err(CliError::fatal(format!(
                "empty ident name (for <{}>) not allowed",
                email
            )));
        }
        if email.is_empty() {
            return Err(CliError::fatal(format!(
                "empty ident email (for {}) not allowed",
                name
            )));
        }

        let date_str = date_override
            .map(str::to_string)
            .or_else(|| self.non_empty_env(date_env));

        let when = match date_str.as_deref() {
            Some(s) => parse_git_date(s, self.now_secs, self.default_tz)?,
            None => Timestamp::new(self.now_secs, self.default_tz),
        };

        Ok(Signature::new(name, email, when))
    }

    fn non_empty_env(&self, key: &str) -> Option<String> {
        self.env.get(key).filter(|v| !v.is_empty())
    }
}

/// Parses an `--author="Name <email>"` override string.
pub fn parse_author_override(raw: &str) -> Result<(String, String), CliError> {
    let lt = raw
        .rfind('<')
        .ok_or_else(|| CliError::fatal(format!("malformed --author parameter '{}'", raw)))?;
    let gt = raw[lt + 1..]
        .find('>')
        .map(|i| lt + 1 + i)
        .ok_or_else(|| CliError::fatal(format!("malformed --author parameter '{}'", raw)))?;
    let name = raw[..lt].trim().to_string();
    let email = raw[lt + 1..gt].trim().to_string();
    Ok((name, email))
}

fn read_system_hostname() -> Option<String> {
    let raw = fs::read_to_string("/etc/hostname").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Returns current wall-clock Unix seconds.
pub fn current_unix_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Timezone resolution (pure safe Rust: TZ env + TZif /etc/localtime)
// ---------------------------------------------------------------------------

/// Determines the local UTC offset in minutes (east positive) at `unix_secs`.
///
/// Honours `TZ` (UTC/GMT, numeric offsets, POSIX TZ strings like `EST5` / `CET-1`, and IANA
/// zoneinfo names under `/usr/share/zoneinfo`), falling back to `/etc/localtime` and `+0000`.
pub fn local_tz_offset_minutes(unix_secs: i64) -> i16 {
    if let Ok(tz_env) = std::env::var("TZ") {
        let trimmed = tz_env.trim();
        if trimmed.is_empty() {
            return 0;
        }
        let spec = trimmed.strip_prefix(':').unwrap_or(trimmed);
        if let Some(off) = parse_tz_env_spec(spec, unix_secs) {
            return off;
        }
    }
    if let Ok(bytes) = fs::read("/etc/localtime") {
        if let Some(off) = parse_tzif_offset_minutes(&bytes, unix_secs) {
            return off;
        }
    }
    0
}

fn parse_tz_env_spec(spec: &str, unix_secs: i64) -> Option<i16> {
    let upper = spec.to_ascii_uppercase();
    if matches!(upper.as_str(), "UTC" | "GMT" | "UTC0" | "GMT0" | "Z" | "UCT") {
        return Some(0);
    }
    if let Some(off) = parse_numeric_tz(spec) {
        return Some(off);
    }
    // Check IANA zoneinfo file (absolute path or under /usr/share/zoneinfo).
    let zone_path = if spec.starts_with('/') {
        Path::new(spec).to_path_buf()
    } else {
        Path::new("/usr/share/zoneinfo").join(spec)
    };
    if let Ok(bytes) = fs::read(&zone_path) {
        if let Some(off) = parse_tzif_offset_minutes(&bytes, unix_secs) {
            return Some(off);
        }
    }
    // POSIX TZ syntax: `<STD>[+|-]<hh>[:<mm>[:<ss>]][<DST>...]`
    // Note: POSIX TZ sign is inverted relative to ISO 8601 (EST5 means UTC-05:00; CET-1 means UTC+01:00).
    parse_posix_tz_std_offset(spec)
}

fn parse_posix_tz_std_offset(spec: &str) -> Option<i16> {
    let bytes = spec.as_bytes();
    let mut i = 0;
    if bytes.get(i) == Some(&b'<') {
        i += 1;
        while i < bytes.len() && bytes[i] != b'>' {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        i += 1;
    } else {
        while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
    }
    if i == 0 || i >= bytes.len() {
        return None;
    }
    // POSIX offset: positive = west of UTC (negative ISO offset).
    let sign = match bytes[i] {
        b'+' => {
            i += 1;
            -1i16
        }
        b'-' => {
            i += 1;
            1i16
        }
        b'0'..=b'9' => -1i16,
        _ => return None,
    };
    let (hh, next) = read_u32_digits(bytes, i, 2)?;
    i = next;
    let mut mm = 0u32;
    if bytes.get(i) == Some(&b':') {
        let (m, next2) = read_u32_digits(bytes, i + 1, 2)?;
        mm = m;
        let _ = next2;
    }
    if hh > 24 || mm >= 60 {
        return None;
    }
    Some(sign * ((hh as i16) * 60 + (mm as i16)))
}

/// Minimal pure-safe TZif (v1/v2/v3) parser returning the UTC offset in minutes at `unix_secs`.
fn parse_tzif_offset_minutes(data: &[u8], unix_secs: i64) -> Option<i16> {
    if data.len() < 44 || &data[0..4] != b"TZif" {
        return None;
    }
    let version = data[4];
    let read_be32 = |off: usize| -> Option<u32> {
        let s = data.get(off..off + 4)?;
        Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    };
    let read_be64 = |off: usize| -> Option<i64> {
        let s = data.get(off..off + 8)?;
        Some(i64::from_be_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    };

    // Parse v1 header to locate v2/v3 header if present.
    let v1_isutcnt = read_be32(20)? as usize;
    let v1_isstdcnt = read_be32(24)? as usize;
    let v1_leapcnt = read_be32(28)? as usize;
    let v1_timecnt = read_be32(32)? as usize;
    let v1_typecnt = read_be32(36)? as usize;
    let v1_charcnt = read_be32(40)? as usize;

    let (hdr_off, use_64) = if version == b'2' || version == b'3' {
        let v1_body = v1_timecnt * 4
            + v1_timecnt
            + v1_typecnt * 6
            + v1_charcnt
            + v1_leapcnt * 8
            + v1_isstdcnt
            + v1_isutcnt;
        let v2_off = 44 + v1_body;
        if data.get(v2_off..v2_off + 4) == Some(b"TZif") {
            (v2_off, true)
        } else {
            (0, false)
        }
    } else {
        (0, false)
    };

    let timecnt = read_be32(hdr_off + 32)? as usize;
    let typecnt = read_be32(hdr_off + 36)? as usize;
    if typecnt == 0 {
        return None;
    }
    let body = hdr_off + 44;
    let time_size = if use_64 { 8 } else { 4 };
    let times_end = body + timecnt * time_size;
    let indices_end = times_end + timecnt;
    let ttinfo_end = indices_end + typecnt * 6;
    if ttinfo_end > data.len() {
        return None;
    }

    // Find the last transition <= unix_secs.
    let mut chosen_type: usize = 0;
    if timecnt > 0 {
        let mut lo = 0usize;
        let mut hi = timecnt;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let t = if use_64 {
                read_be64(body + mid * 8)?
            } else {
                read_be32(body + mid * 4)? as i32 as i64
            };
            if t <= unix_secs {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo > 0 {
            chosen_type = data[times_end + lo - 1] as usize;
        }
    }
    if chosen_type >= typecnt {
        chosen_type = 0;
    }
    let utoff_secs = read_be32(indices_end + chosen_type * 6)? as i32;
    Some((utoff_secs / 60) as i16)
}

// ---------------------------------------------------------------------------
// Git Date Parsing (`parse_git_date`)
// ---------------------------------------------------------------------------

/// Parses a Git date string using the current wall clock and local timezone as defaults.
pub fn parse_git_date_now(input: &str) -> Result<Timestamp, CliError> {
    let now = current_unix_seconds();
    let tz = local_tz_offset_minutes(now);
    parse_git_date(input, now, tz)
}

/// Parses a reflog `@{<date>}` approxidate using the current wall clock and local timezone.
///
/// Tries strict `parse_git_date` first, then falls back to Git's lenient approxidate scanner
/// (splitting on `.` / punctuation / whitespace and accepting any recognized date/time token,
/// e.g. `@{3.hot.dogs.on.2001-09-17}`, while rejecting zero-date-token strings like `@{usptream}`
/// or `@{utter.bogosity}`).
pub fn parse_reflog_approxidate_now(input: &str) -> Result<Timestamp, CliError> {
    let now = current_unix_seconds();
    let tz = local_tz_offset_minutes(now);
    parse_reflog_approxidate(input, now, tz)
}

/// Parses a reflog `@{<date>}` approxidate against an explicit `now` and `default_tz_minutes`.
pub fn parse_reflog_approxidate(
    input: &str,
    now: i64,
    default_tz_minutes: i16,
) -> Result<Timestamp, CliError> {
    if let Ok(ts) = parse_git_date(input, now, default_tz_minutes) {
        return Ok(ts);
    }
    if let Some(ts) = try_parse_lenient_reflog_approxidate(input, now, default_tz_minutes) {
        return Ok(ts);
    }
    Err(CliError::fatal(format!("invalid date format: '{}'", input)))
}

fn try_parse_lenient_reflog_approxidate(
    input: &str,
    now: i64,
    default_tz: i16,
) -> Option<Timestamp> {
    let s = input.trim();
    if s.is_empty() {
        return None;
    }
    let tokens: Vec<&str> = s
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '.' | ',' | ';'))
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() {
        return None;
    }

    let mut base_secs = now;
    let mut saw_date_or_time = false;
    let mut explicit_ymd = false;
    let mut year: Option<i64> = None;
    let mut month: Option<u32> = None;
    let mut day: Option<u32> = None;
    let mut time: Option<(u32, u32, u32)> = None;
    let mut tz: Option<i16> = None;
    let mut candidate_year: Option<i64> = None;
    let mut candidate_day: Option<u32> = None;

    let mut idx = 0usize;
    while idx < tokens.len() {
        let tok = tokens[idx];
        let lower = tok.to_ascii_lowercase();

        // Embedded `<N> <unit> ago` relative clause.
        if idx + 2 < tokens.len() && tokens[idx + 2].eq_ignore_ascii_case("ago") {
            let count = if lower == "a" || lower == "an" {
                Some(1i64)
            } else {
                lower.parse::<i64>().ok()
            };
            if let Some(c) = count {
                let unit = tokens[idx + 1].to_ascii_lowercase();
                if let Some(new_secs) = subtract_relative_unit(base_secs, default_tz, c, &unit) {
                    base_secs = new_secs;
                    saw_date_or_time = true;
                    idx += 3;
                    continue;
                }
            }
        }

        // ISO date (`YYYY-MM-DD`, `YYYY/MM/DD`) or compact/US date token (`MM/DD/YYYY`).
        if let Ok(Some(ts)) = try_parse_iso_date(tok, default_tz) {
            let local = ts.seconds() + (ts.tz_minutes() as i64) * 60;
            let (y, m, d, hh, mm, ss) = unix_to_civil_utc(local);
            year = Some(y);
            month = Some(m);
            day = Some(d);
            if tok.len() > 10 {
                time = Some((hh, mm, ss));
            }
            explicit_ymd = true;
            saw_date_or_time = true;
            idx += 1;
            continue;
        }
        if let Ok(Some(ts)) = try_parse_compact_or_dmy_date(tok, default_tz) {
            let local = ts.seconds() + (ts.tz_minutes() as i64) * 60;
            let (y, m, d, hh, mm, ss) = unix_to_civil_utc(local);
            year = Some(y);
            month = Some(m);
            day = Some(d);
            if tok.len() > 10 {
                time = Some((hh, mm, ss));
            }
            explicit_ymd = true;
            saw_date_or_time = true;
            idx += 1;
            continue;
        }

        match lower.as_str() {
            "now" | "today" => {
                saw_date_or_time = true;
                idx += 1;
                continue;
            }
            "yesterday" => {
                base_secs -= 86_400;
                saw_date_or_time = true;
                idx += 1;
                continue;
            }
            "midnight" => {
                time = Some((0, 0, 0));
                saw_date_or_time = true;
                idx += 1;
                continue;
            }
            "noon" => {
                time = Some((12, 0, 0));
                saw_date_or_time = true;
                idx += 1;
                continue;
            }
            "tea" => {
                time = Some((17, 0, 0));
                saw_date_or_time = true;
                idx += 1;
                continue;
            }
            _ => {}
        }

        if month.is_none() {
            if let Some(m) = parse_month(&lower) {
                month = Some(m);
                saw_date_or_time = true;
                idx += 1;
                continue;
            }
        }
        if time.is_none() {
            if let Some(hms) = parse_ampm_time(&lower) {
                time = Some(hms);
                saw_date_or_time = true;
                idx += 1;
                continue;
            }
            if tok.contains(':') {
                if let Some((h, m, sec, rem)) = parse_hms_prefix(tok) {
                    if rem.is_empty() && h < 24 && m < 60 && sec < 60 {
                        time = Some((h, m, sec));
                        saw_date_or_time = true;
                        idx += 1;
                        continue;
                    }
                }
            }
        }
        if tz.is_none() {
            if let Some(parsed_tz) = parse_any_tz(tok) {
                tz = Some(parsed_tz);
                idx += 1;
                continue;
            }
        }
        if candidate_year.is_none() && tok.len() == 4 && tok.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(y) = tok.parse::<i64>() {
                if (1900..=9999).contains(&y) {
                    candidate_year = Some(y);
                    idx += 1;
                    continue;
                }
            }
        }
        if candidate_day.is_none() {
            if let Some(d) = parse_ordinal_day(tok) {
                candidate_day = Some(d);
            }
        }
        idx += 1;
    }

    if !saw_date_or_time {
        return None;
    }

    let eff_tz = tz.unwrap_or(default_tz);
    let local_base = base_secs + (eff_tz as i64) * 60;
    let (cur_y, cur_m, cur_d, cur_h, cur_min, cur_s) = unix_to_civil_utc(local_base);

    let eff_y = year
        .or(if month.is_some() { candidate_year } else { None })
        .unwrap_or(cur_y);
    let eff_m = month.unwrap_or(cur_m);
    let eff_d = day
        .or(if month.is_some() && !explicit_ymd {
            candidate_day
        } else {
            None
        })
        .unwrap_or(cur_d);
    if eff_d == 0 || eff_d > days_in_month(eff_y, eff_m) {
        return None;
    }
    let (hh, mm, ss) = match time {
        Some(t) => t,
        None if explicit_ymd => (0, 0, 0),
        None => (cur_h, cur_min, cur_s),
    };
    let secs = civil_to_unix(eff_y, eff_m, eff_d, hh, mm, ss, eff_tz);
    Some(Timestamp::new(secs, eff_tz))
}

/// Parses Git date formats:
/// - `"now"`
/// - Raw Git internal format: `<unix-seconds> <+hhmm|-hhmm>`
/// - Unix epoch prefix: `@<unix-seconds>[ <+hhmm|-hhmm>]`
/// - ISO 8601 / ISO-like: `YYYY-MM-DD[T ]HH:MM[:SS][.frac][Z|+HH:MM|+HHMM]` and `YYYY-MM-DD`
/// - RFC 2822: `[Day, ]DD Mon YYYY HH:MM[:SS] [tz]`
/// - Default Git / ctime: `[Day ]Mon DD HH:MM[:SS] YYYY [tz]` and `Mon DD YYYY HH:MM[:SS] [tz]`
/// - Relative / approxidate: `<N> <unit> ago`, `<N>.<unit>.ago`, `yesterday`, `today`,
///   `noon`, `midnight`, `tea`, `last week|month|year|<weekday>`
pub fn parse_git_date(input: &str, now: i64, default_tz_minutes: i16) -> Result<Timestamp, CliError> {
    let s = input.trim();
    if s.is_empty() {
        return Err(CliError::fatal("invalid date format: ''"));
    }

    // 1. Keyword "now"
    if s.eq_ignore_ascii_case("now") {
        return Ok(Timestamp::new(now, default_tz_minutes));
    }

    // 2. `@<seconds>[ <tz>]`
    if let Some(rest) = s.strip_prefix('@') {
        let mut parts = rest.split_whitespace();
        let secs_str = parts
            .next()
            .ok_or_else(|| CliError::fatal(format!("invalid date format: '{}'", input)))?;
        let secs = secs_str
            .parse::<i64>()
            .map_err(|_| CliError::fatal(format!("invalid date format: '{}'", input)))?;
        let tz = match parts.next() {
            Some(tz_tok) => {
                if parts.next().is_some() {
                    return Err(CliError::fatal(format!("invalid date format: '{}'", input)));
                }
                parse_any_tz(tz_tok)
                    .ok_or_else(|| CliError::fatal(format!("invalid date format: '{}'", input)))?
            }
            None => default_tz_minutes,
        };
        return Ok(Timestamp::new(secs, tz));
    }

    // 3. Raw `<unix-seconds> <+hhmm|-hhmm>` (requires explicit tz token, matching Git)
    if let Some(ts) = try_parse_raw_timestamp(s) {
        return Ok(ts);
    }

    // 3b. Bare Unix timestamp (e.g. `1112912233` without `@` or explicit timezone offset).
    // Matching Git's `date.c` (`match_digit`), integers >= 100_000_000 (9+ digits) are treated
    // as Unix epoch seconds (avoiding ambiguity with 4-digit years like `2008` or 8-digit
    // compact dates like `20080214`).
    if let Some(ts) = try_parse_bare_unix_timestamp(s, default_tz_minutes) {
        return Ok(ts);
    }

    // 4. ISO 8601 / ISO-like (`YYYY-MM-DD...`, `YYYY/MM/DD...`, `YYYY.MM.DD...`, compact
    //    `YYYYMMDDTHHMMSS...`, European `DD.MM.YYYY...`, US `MM/DD/YYYY...`)
    if let Some(ts) = try_parse_iso_date(s, default_tz_minutes)? {
        return Ok(ts);
    }
    if let Some(ts) = try_parse_compact_or_dmy_date(s, default_tz_minutes)? {
        return Ok(ts);
    }

    // 5. RFC 2822 / ctime / named-month dates
    if let Some(ts) = try_parse_named_month_date(s, now, default_tz_minutes)? {
        return Ok(ts);
    }

    // 6. Relative / approxidate expressions
    if let Some(ts) = try_parse_relative_date(s, now, default_tz_minutes) {
        return Ok(ts);
    }

    // 7. Natural-language approxidate fallback (e.g. "midnight the 12th of october, anno domini 1979")
    if let Some(ts) = try_parse_approxidate_tokens(s, now, default_tz_minutes) {
        return Ok(ts);
    }

    Err(CliError::fatal(format!("invalid date format: '{}'", input)))
}

fn try_parse_bare_unix_timestamp(s: &str, default_tz: i16) -> Option<Timestamp> {
    if s.len() < 9 || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let secs = s.parse::<i64>().ok()?;
    if secs >= 100_000_000 {
        Some(Timestamp::new(secs, default_tz))
    } else {
        None
    }
}

fn try_parse_raw_timestamp(s: &str) -> Option<Timestamp> {
    let mut parts = s.split_whitespace();
    let first = parts.next()?;
    let second = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    // Avoid misinterpreting e.g. "2020 +0000" when first looks like plain digits; in Git,
    // raw timestamp `<secs> <+hhmm>` is accepted for any integer >= 0 (or negative) with ±hhmm.
    let secs = first.parse::<i64>().ok()?;
    let tz = parse_numeric_tz(second)?;
    Some(Timestamp::new(secs, tz))
}

fn try_parse_iso_date(s: &str, default_tz: i16) -> Result<Option<Timestamp>, CliError> {
    let bytes = s.as_bytes();
    if bytes.len() < 10 {
        return Ok(None);
    }
    let sep = bytes[4];
    if !matches!(sep, b'-' | b'/' | b'.') || bytes[7] != sep {
        return Ok(None);
    }
    if !bytes[0..4].iter().all(|b| b.is_ascii_digit())
        || !bytes[5..7].iter().all(|b| b.is_ascii_digit())
        || !bytes[8..10].iter().all(|b| b.is_ascii_digit())
    {
        return Ok(None);
    }

    let year = s[0..4].parse::<i64>().unwrap();
    let month = s[5..7].parse::<u32>().unwrap();
    let day = s[8..10].parse::<u32>().unwrap();
    validate_ymd(year, month, day, s)?;

    let mut rest = &s[10..];
    if rest.is_empty() {
        let secs = civil_to_unix(year, month, day, 0, 0, 0, default_tz);
        return Ok(Some(Timestamp::new(secs, default_tz)));
    }

    // Expect `T`, `t`, `.` (reflog `@{YYYY-MM-DD.HH:MM:SS}`), or whitespace before time.
    let first = rest.as_bytes()[0];
    if matches!(first, b'T' | b't' | b' ' | b'\t' | b'.') {
        rest = rest[1..].trim_start();
    } else {
        return Ok(None);
    }

    if rest.is_empty() {
        let secs = civil_to_unix(year, month, day, 0, 0, 0, default_tz);
        return Ok(Some(Timestamp::new(secs, default_tz)));
    }

    let (hour, min, sec, after_time) = parse_hms_prefix(rest)
        .ok_or_else(|| CliError::fatal(format!("invalid date format: '{}'", s)))?;
    validate_hms(hour, min, sec, s)?;

    let tz_part = after_time.trim().trim_start_matches('.').trim();
    let tz = if tz_part.is_empty() {
        default_tz
    } else {
        parse_any_tz(tz_part)
            .ok_or_else(|| CliError::fatal(format!("invalid date format: '{}'", s)))?
    };

    let secs = civil_to_unix(year, month, day, hour, min, sec, tz);
    Ok(Some(Timestamp::new(secs, tz)))
}

/// Parses compact ISO 8601 (`YYYYMMDDTHHMMSS[.frac][ ][tz]`), European `DD.MM.YYYY[. | ][HH:MM[:SS]][. | ][tz]`,
/// and US `MM/DD/YYYY[ HH:MM[:SS]][ tz]`.
fn try_parse_compact_or_dmy_date(s: &str, default_tz: i16) -> Result<Option<Timestamp>, CliError> {
    let bytes = s.as_bytes();

    // Compact ISO 8601: `YYYYMMDD[T|t]HHMMSS[.frac][ ][tz]`
    if bytes.len() >= 15
        && bytes[0..8].iter().all(|b| b.is_ascii_digit())
        && matches!(bytes[8], b'T' | b't')
        && bytes[9..15].iter().all(|b| b.is_ascii_digit())
    {
        let year = s[0..4].parse::<i64>().unwrap();
        let month = s[4..6].parse::<u32>().unwrap();
        let day = s[6..8].parse::<u32>().unwrap();
        let hour = s[9..11].parse::<u32>().unwrap();
        let min = s[11..13].parse::<u32>().unwrap();
        let sec = s[13..15].parse::<u32>().unwrap();
        validate_ymd(year, month, day, s)?;
        validate_hms(hour, min, sec, s)?;
        let mut rest = &s[15..];
        if let Some(after_dot) = rest.strip_prefix('.').or_else(|| rest.strip_prefix(',')) {
            let digits = after_dot
                .bytes()
                .take_while(|b| b.is_ascii_digit())
                .count();
            if digits > 0 {
                rest = &after_dot[digits..];
            }
        }
        let tz_part = rest.trim();
        let tz = if tz_part.is_empty() {
            default_tz
        } else {
            parse_any_tz(tz_part)
                .ok_or_else(|| CliError::fatal(format!("invalid date format: '{}'", s)))?
        };
        let secs = civil_to_unix(year, month, day, hour, min, sec, tz);
        return Ok(Some(Timestamp::new(secs, tz)));
    }

    // `DD.MM.YYYY...` (European dot format, e.g. `07.04.2005.15:15:00.-0700`) or `MM/DD/YYYY...` (US)
    if bytes.len() >= 10
        && matches!(bytes[2], b'.' | b'/')
        && bytes[5] == bytes[2]
        && bytes[0..2].iter().all(|b| b.is_ascii_digit())
        && bytes[3..5].iter().all(|b| b.is_ascii_digit())
        && bytes[6..10].iter().all(|b| b.is_ascii_digit())
    {
        let sep = bytes[2];
        let p1 = s[0..2].parse::<u32>().unwrap();
        let p2 = s[3..5].parse::<u32>().unwrap();
        let year = s[6..10].parse::<i64>().unwrap();
        let (month, day) = if sep == b'.' { (p2, p1) } else { (p1, p2) };
        validate_ymd(year, month, day, s)?;

        let mut rest = &s[10..];
        if rest.is_empty() {
            let secs = civil_to_unix(year, month, day, 0, 0, 0, default_tz);
            return Ok(Some(Timestamp::new(secs, default_tz)));
        }
        let first = rest.as_bytes()[0];
        if matches!(first, b' ' | b'\t' | b'.' | b'T' | b't') {
            rest = rest[1..].trim_start();
        } else {
            return Ok(None);
        }
        if rest.is_empty() {
            let secs = civil_to_unix(year, month, day, 0, 0, 0, default_tz);
            return Ok(Some(Timestamp::new(secs, default_tz)));
        }
        let (hour, min, sec, after_time) = parse_hms_prefix(rest)
            .ok_or_else(|| CliError::fatal(format!("invalid date format: '{}'", s)))?;
        validate_hms(hour, min, sec, s)?;
        let tz_part = after_time.trim().trim_start_matches('.').trim();
        let tz = if tz_part.is_empty() {
            default_tz
        } else {
            parse_any_tz(tz_part)
                .ok_or_else(|| CliError::fatal(format!("invalid date format: '{}'", s)))?
        };
        let secs = civil_to_unix(year, month, day, hour, min, sec, tz);
        return Ok(Some(Timestamp::new(secs, tz)));
    }

    Ok(None)
}

fn parse_ordinal_day(tok: &str) -> Option<u32> {
    let lower = tok.to_ascii_lowercase();
    let num_str = lower
        .strip_suffix("st")
        .or_else(|| lower.strip_suffix("nd"))
        .or_else(|| lower.strip_suffix("rd"))
        .or_else(|| lower.strip_suffix("th"))
        .unwrap_or(&lower);
    if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let d = num_str.parse::<u32>().ok()?;
    if (1..=31).contains(&d) {
        Some(d)
    } else {
        None
    }
}

fn parse_ampm_time(tok: &str) -> Option<(u32, u32, u32)> {
    let lower = tok.to_ascii_lowercase();
    let (body, is_pm) = if let Some(b) = lower.strip_suffix("am") {
        (b, false)
    } else if let Some(b) = lower.strip_suffix("pm") {
        (b, true)
    } else {
        return None;
    };
    if body.is_empty() {
        return None;
    }
    let (mut h, m, s) = if body.contains(':') {
        let (hh, mm, ss, rem) = parse_hms_prefix(body)?;
        if !rem.is_empty() {
            return None;
        }
        (hh, mm, ss)
    } else {
        let hh = body.parse::<u32>().ok()?;
        (hh, 0, 0)
    };
    if h == 0 || h > 12 || m >= 60 || s >= 60 {
        return None;
    }
    if is_pm {
        if h != 12 {
            h += 12;
        }
    } else if h == 12 {
        h = 0;
    }
    Some((h, m, s))
}

fn try_parse_named_month_date(
    s: &str,
    now: i64,
    default_tz: i16,
) -> Result<Option<Timestamp>, CliError> {
    // Strip optional leading weekday ("Mon,", "Thursday,", "Thu").
    let tokens: Vec<&str> = s
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.len() < 2 {
        return Ok(None);
    }

    let mut idx = 0;
    if parse_weekday(tokens[0]).is_some() {
        idx = 1;
    }
    let rem = &tokens[idx..];
    if rem.len() < 2 {
        return Ok(None);
    }

    // Form A (RFC 2822): `DD Mon YYYY [HH:MM[:SS]] [TZ]`
    if rem.len() >= 3 {
        if let (Some(day), Some(month), Ok(year)) = (
            parse_ordinal_day(rem[0]),
            parse_month(rem[1]),
            rem[2].parse::<i64>(),
        ) {
            if year >= 100 {
                validate_ymd(year, month, day, s)?;
                let (hour, min, sec, tz) = parse_optional_time_and_tz(&rem[3..], default_tz, s)?;
                let secs = civil_to_unix(year, month, day, hour, min, sec, tz);
                return Ok(Some(Timestamp::new(secs, tz)));
            }
        }
    }

    // Form B (ctime / default git log): `Mon DD HH:MM[:SS] [TZ] YYYY [TZ]`
    // Form C: `Mon DD YYYY [HH:MM[:SS]] [TZ]`
    // Form D (approxidate): `Mon DD [5AM|noon|HH:MM[:SS]]` (defaulting year to `now`'s year)
    if let (Some(month), Some(day)) = (parse_month(rem[0]), parse_ordinal_day(rem[1])) {
        if rem.len() >= 3 && rem[2].contains(':') {
            let (hour, min, sec, leftover) = parse_hms_prefix(rem[2])
                .ok_or_else(|| CliError::fatal(format!("invalid date format: '{}'", s)))?;
            if !leftover.is_empty() {
                return Err(CliError::fatal(format!("invalid date format: '{}'", s)));
            }
            validate_hms(hour, min, sec, s)?;
            if rem.len() >= 4 {
                // `Mon DD HH:MM[:SS] YYYY [TZ]`
                if let Ok(year) = rem[3].parse::<i64>() {
                    validate_ymd(year, month, day, s)?;
                    let tz = match rem.get(4) {
                        None => default_tz,
                        Some(t) if rem.len() == 5 => parse_any_tz(t).ok_or_else(|| {
                            CliError::fatal(format!("invalid date format: '{}'", s))
                        })?,
                        _ => return Err(CliError::fatal(format!("invalid date format: '{}'", s))),
                    };
                    let secs = civil_to_unix(year, month, day, hour, min, sec, tz);
                    return Ok(Some(Timestamp::new(secs, tz)));
                }
                // `Mon DD HH:MM[:SS] TZ YYYY`
                if rem.len() == 5 {
                    if let (Some(tz), Ok(year)) = (parse_any_tz(rem[3]), rem[4].parse::<i64>()) {
                        validate_ymd(year, month, day, s)?;
                        let secs = civil_to_unix(year, month, day, hour, min, sec, tz);
                        return Ok(Some(Timestamp::new(secs, tz)));
                    }
                }
            }
            return Err(CliError::fatal(format!("invalid date format: '{}'", s)));
        } else if rem.len() >= 3 && rem[2].parse::<i64>().map_or(false, |y| y >= 100) {
            let year = rem[2].parse::<i64>().unwrap();
            validate_ymd(year, month, day, s)?;
            let (hour, min, sec, tz) = parse_optional_time_and_tz(&rem[3..], default_tz, s)?;
            let secs = civil_to_unix(year, month, day, hour, min, sec, tz);
            return Ok(Some(Timestamp::new(secs, tz)));
        } else {
            // `Mon DD [5AM|noon|midnight|tea]` without year
            let local_now = now + (default_tz as i64) * 60;
            let (cur_y, _m, _d, cur_h, cur_min, cur_s) = unix_to_civil_utc(local_now);
            validate_ymd(cur_y, month, day, s)?;
            let (hour, min, sec) = if rem.len() == 2 {
                (cur_h, cur_min, cur_s)
            } else if rem.len() == 3 {
                if let Some(hms) = parse_ampm_time(rem[2]) {
                    hms
                } else if rem[2].eq_ignore_ascii_case("noon") {
                    (12, 0, 0)
                } else if rem[2].eq_ignore_ascii_case("midnight") {
                    (0, 0, 0)
                } else if rem[2].eq_ignore_ascii_case("tea") {
                    (17, 0, 0)
                } else {
                    return Ok(None);
                }
            } else {
                return Ok(None);
            };
            let secs = civil_to_unix(cur_y, month, day, hour, min, sec, default_tz);
            return Ok(Some(Timestamp::new(secs, default_tz)));
        }
    }

    // Form E: `5AM Mon DD [YYYY]`
    if let Some((hour, min, sec)) = parse_ampm_time(rem[0]) {
        if rem.len() >= 3 {
            if let (Some(month), Some(day)) = (parse_month(rem[1]), parse_ordinal_day(rem[2])) {
                let local_now = now + (default_tz as i64) * 60;
                let (cur_y, _, _, _, _, _) = unix_to_civil_utc(local_now);
                let year = if rem.len() >= 4 {
                    rem[3]
                        .parse::<i64>()
                        .map_err(|_| CliError::fatal(format!("invalid date format: '{}'", s)))?
                } else {
                    cur_y
                };
                validate_ymd(year, month, day, s)?;
                let secs = civil_to_unix(year, month, day, hour, min, sec, default_tz);
                return Ok(Some(Timestamp::new(secs, default_tz)));
            }
        }
    }

    Ok(None)
}

fn parse_optional_time_and_tz(
    rem: &[&str],
    default_tz: i16,
    original: &str,
) -> Result<(u32, u32, u32, i16), CliError> {
    if rem.is_empty() {
        return Ok((0, 0, 0, default_tz));
    }
    let (hour, min, sec, after_time) = parse_hms_prefix(rem[0])
        .ok_or_else(|| CliError::fatal(format!("invalid date format: '{}'", original)))?;
    validate_hms(hour, min, sec, original)?;

    let tz = if !after_time.is_empty() {
        if rem.len() > 1 {
            return Err(CliError::fatal(format!(
                "invalid date format: '{}'",
                original
            )));
        }
        parse_any_tz(after_time)
            .ok_or_else(|| CliError::fatal(format!("invalid date format: '{}'", original)))?
    } else if rem.len() == 1 {
        default_tz
    } else if rem.len() == 2 {
        parse_any_tz(rem[1])
            .ok_or_else(|| CliError::fatal(format!("invalid date format: '{}'", original)))?
    } else {
        return Err(CliError::fatal(format!(
            "invalid date format: '{}'",
            original
        )));
    };
    Ok((hour, min, sec, tz))
}

fn try_parse_relative_date(s: &str, now: i64, default_tz: i16) -> Option<Timestamp> {
    let lower = s.to_ascii_lowercase();
    let norm = lower.replace(['.', ','], " ");
    let tokens: Vec<&str> = norm.split_whitespace().collect();
    if tokens.is_empty() {
        return None;
    }

    let local_now = now + (default_tz as i64) * 60;
    let (y, m, d, _hh, _mm, _ss) = unix_to_civil_utc(local_now);

    match tokens.as_slice() {
        ["yesterday"] => return Some(Timestamp::new(now - 86_400, default_tz)),
        ["today"] => return Some(Timestamp::new(now, default_tz)),
        ["noon"] => {
            let secs = civil_to_unix(y, m, d, 12, 0, 0, default_tz);
            return Some(Timestamp::new(secs, default_tz));
        }
        ["midnight"] => {
            let secs = civil_to_unix(y, m, d, 0, 0, 0, default_tz);
            return Some(Timestamp::new(secs, default_tz));
        }
        ["tea"] => {
            let secs = civil_to_unix(y, m, d, 17, 0, 0, default_tz);
            return Some(Timestamp::new(secs, default_tz));
        }
        ["last", unit] => {
            if let Some(secs) = subtract_relative_unit(now, default_tz, 1, unit) {
                return Some(Timestamp::new(secs, default_tz));
            }
            if let Some(target_wd) = parse_weekday(unit) {
                // Days since epoch: 1970-01-01 was Thursday (4, with Sun=0).
                let days = local_now.div_euclid(86_400);
                let cur_wd = (days + 4).rem_euclid(7) as u32;
                let mut diff = (cur_wd + 7 - target_wd) % 7;
                if diff == 0 {
                    diff = 7;
                }
                return Some(Timestamp::new(now - (diff as i64) * 86_400, default_tz));
            }
            return None;
        }
        _ => {}
    }

    // `<time-of-day>` standalone (`3:00`, `15:00`, `6am`) or combined with `yesterday`/`today`
    // or `<N> <unit> ago` (e.g. `12:34:56.3.days.ago`, `6am yesterday`, `noon yesterday`).
    let leading_hms: Option<(u32, u32, u32)> = if tokens[0] == "noon" {
        Some((12, 0, 0))
    } else if tokens[0] == "midnight" {
        Some((0, 0, 0))
    } else if tokens[0] == "tea" {
        Some((17, 0, 0))
    } else if let Some(hms) = parse_ampm_time(tokens[0]) {
        Some(hms)
    } else if tokens[0].contains(':') {
        parse_hms_prefix(tokens[0]).and_then(|(h, m, s, rem)| {
            if rem.is_empty() && h < 24 && m < 60 && s < 60 {
                Some((h, m, s))
            } else {
                None
            }
        })
    } else {
        None
    };

    if let Some((hh, mm, ss)) = leading_hms {
        if tokens.len() == 1 {
            let secs = civil_to_unix(y, m, d, hh, mm, ss, default_tz);
            return Some(Timestamp::new(secs, default_tz));
        }
        let rest_str = tokens[1..].join(" ");
        if let Some(base_ts) = try_parse_relative_date(&rest_str, now, default_tz) {
            let local_base = base_ts.seconds() + (default_tz as i64) * 60;
            let (by, bm, bd, _, _, _) = unix_to_civil_utc(local_base);
            let secs = civil_to_unix(by, bm, bd, hh, mm, ss, default_tz);
            return Some(Timestamp::new(secs, default_tz));
        }
    }

    // `<N> <unit> [<N> <unit> ...] ago`
    if tokens.len() >= 3 && *tokens.last()? == "ago" {
        let body = &tokens[..tokens.len() - 1];
        let mut ts = now;
        let mut i = 0;
        let mut matched_any = false;
        while i < body.len() {
            if body[i] == "and" {
                i += 1;
                continue;
            }
            let count = if body[i] == "a" || body[i] == "an" {
                1i64
            } else {
                body[i].parse::<i64>().ok()?
            };
            let unit = *body.get(i + 1)?;
            ts = subtract_relative_unit(ts, default_tz, count, unit)?;
            matched_any = true;
            i += 2;
        }
        if matched_any {
            return Some(Timestamp::new(ts, default_tz));
        }
    }

    None
}

fn try_parse_approxidate_tokens(s: &str, now: i64, default_tz: i16) -> Option<Timestamp> {
    let lower = s.to_ascii_lowercase();
    let norm = lower.replace([',', ';'], " ");
    let tokens: Vec<&str> = norm.split_whitespace().collect();
    if tokens.len() < 2 {
        return None;
    }

    let mut year: Option<i64> = None;
    let mut month: Option<u32> = None;
    let mut day: Option<u32> = None;
    let mut time: Option<(u32, u32, u32)> = None;
    let mut tz: Option<i16> = None;
    let mut saw_date_part = false;

    for tok in &tokens {
        match *tok {
            "the" | "of" | "on" | "at" | "in" | "anno" | "domini" | "ad" | "a.d." => continue,
            "midnight" => {
                time = Some((0, 0, 0));
                continue;
            }
            "noon" => {
                time = Some((12, 0, 0));
                continue;
            }
            "tea" => {
                time = Some((17, 0, 0));
                continue;
            }
            _ => {}
        }
        if parse_weekday(tok).is_some() {
            continue;
        }
        if month.is_none() {
            if let Some(m) = parse_month(tok) {
                month = Some(m);
                saw_date_part = true;
                continue;
            }
        }
        if time.is_none() {
            if let Some(hms) = parse_ampm_time(tok) {
                time = Some(hms);
                continue;
            }
            if tok.contains(':') {
                if let Some((h, m, sec, rem)) = parse_hms_prefix(tok) {
                    if rem.is_empty() && h < 24 && m < 60 && sec < 60 {
                        time = Some((h, m, sec));
                        continue;
                    }
                }
            }
        }
        if tz.is_none() {
            if let Some(parsed_tz) = parse_any_tz(tok) {
                tz = Some(parsed_tz);
                continue;
            }
        }
        if year.is_none() && tok.len() == 4 && tok.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(y) = tok.parse::<i64>() {
                if (1900..=9999).contains(&y) {
                    year = Some(y);
                    saw_date_part = true;
                    continue;
                }
            }
        }
        if day.is_none() {
            if let Some(d) = parse_ordinal_day(tok) {
                if (1..=31).contains(&d) {
                    day = Some(d);
                    saw_date_part = true;
                    continue;
                }
            }
        }
        // Unrecognized token: reject bogus strings.
        return None;
    }

    if !saw_date_part || month.is_none() {
        return None;
    }
    let eff_tz = tz.unwrap_or(default_tz);
    let local_now = now + (eff_tz as i64) * 60;
    let (cur_y, _cur_m, cur_d, cur_h, cur_min, cur_s) = unix_to_civil_utc(local_now);
    let eff_y = year.unwrap_or(cur_y);
    let eff_m = month?;
    let eff_d = day.unwrap_or(cur_d);
    let (hh, mm, ss) = time.unwrap_or((cur_h, cur_min, cur_s));
    if eff_d == 0 || eff_d > days_in_month(eff_y, eff_m) {
        return None;
    }
    let secs = civil_to_unix(eff_y, eff_m, eff_d, hh, mm, ss, eff_tz);
    Some(Timestamp::new(secs, eff_tz))
}

fn subtract_relative_unit(ts: i64, tz: i16, count: i64, unit: &str) -> Option<i64> {
    match unit {
        "sec" | "secs" | "second" | "seconds" => Some(ts - count),
        "min" | "mins" | "minute" | "minutes" => Some(ts - count * 60),
        "hr" | "hrs" | "hour" | "hours" => Some(ts - count * 3600),
        "day" | "days" => Some(ts - count * 86_400),
        "wk" | "wks" | "week" | "weeks" => Some(ts - count * 7 * 86_400),
        "mon" | "mons" | "month" | "months" => {
            let local = ts + (tz as i64) * 60;
            let (mut y, m, d, hh, mm, ss) = unix_to_civil_utc(local);
            let total_months = (y * 12 + (m as i64 - 1)) - count;
            y = total_months.div_euclid(12);
            let new_m = (total_months.rem_euclid(12) + 1) as u32;
            let max_d = days_in_month(y, new_m);
            let new_d = d.min(max_d);
            Some(civil_to_unix(y, new_m, new_d, hh, mm, ss, tz))
        }
        "yr" | "yrs" | "year" | "years" => {
            let local = ts + (tz as i64) * 60;
            let (y, m, d, hh, mm, ss) = unix_to_civil_utc(local);
            let new_y = y - count;
            let max_d = days_in_month(new_y, m);
            let new_d = d.min(max_d);
            Some(civil_to_unix(new_y, m, new_d, hh, mm, ss, tz))
        }
        _ => None,
    }
}

fn parse_hms_prefix(s: &str) -> Option<(u32, u32, u32, &str)> {
    let bytes = s.as_bytes();
    let (h, i1) = read_u32_digits(bytes, 0, 2)?;
    if bytes.get(i1) != Some(&b':') {
        return None;
    }
    let (m, i2) = read_u32_digits(bytes, i1 + 1, 2)?;
    let (sec, mut i3) = if bytes.get(i2) == Some(&b':') {
        read_u32_digits(bytes, i2 + 1, 2)?
    } else {
        (0, i2)
    };
    // Optional fractional seconds (`.123456` or `,123456`), leaving dot-separated
    // timezone suffixes such as `.-0700` or `.UTC` for the caller to parse.
    if matches!(bytes.get(i3), Some(b'.' | b',')) {
        if bytes.get(i3) == Some(&b'.')
            && bytes
                .get(i3 + 1)
                .is_some_and(|b| matches!(b, b'+' | b'-' | b'A'..=b'Z' | b'a'..=b'z'))
        {
            // Dot precedes a timezone token (e.g. `07.04.2005.15:15:00.-0700`).
        } else {
            let mut j = i3 + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j == i3 + 1 {
                return None;
            }
            i3 = j;
        }
    }
    Some((h, m, sec, &s[i3..]))
}

fn read_u32_digits(bytes: &[u8], start: usize, max_digits: usize) -> Option<(u32, usize)> {
    let mut val = 0u32;
    let mut i = start;
    let end = (start + max_digits).min(bytes.len());
    while i < end && bytes[i].is_ascii_digit() {
        val = val * 10 + (bytes[i] - b'0') as u32;
        i += 1;
    }
    if i == start {
        None
    } else {
        Some((val, i))
    }
}

fn parse_numeric_tz(s: &str) -> Option<i16> {
    let b = s.as_bytes();
    let sign = match *b.first()? {
        b'+' => 1i16,
        b'-' => -1i16,
        _ => return None,
    };
    let (hh, mm) = if b.len() == 5 && b[1..].iter().all(|c| c.is_ascii_digit()) {
        let h = ((b[1] - b'0') as i16) * 10 + (b[2] - b'0') as i16;
        let m = ((b[3] - b'0') as i16) * 10 + (b[4] - b'0') as i16;
        (h, m)
    } else if b.len() == 6
        && b[3] == b':'
        && b[1..3].iter().all(|c| c.is_ascii_digit())
        && b[4..6].iter().all(|c| c.is_ascii_digit())
    {
        let h = ((b[1] - b'0') as i16) * 10 + (b[2] - b'0') as i16;
        let m = ((b[4] - b'0') as i16) * 10 + (b[5] - b'0') as i16;
        (h, m)
    } else if b.len() == 3 && b[1..].iter().all(|c| c.is_ascii_digit()) {
        let h = ((b[1] - b'0') as i16) * 10 + (b[2] - b'0') as i16;
        (h, 0)
    } else {
        return None;
    };
    if hh > 23 || mm > 59 {
        return None;
    }
    Some(sign * (hh * 60 + mm))
}

fn parse_any_tz(s: &str) -> Option<i16> {
    if let Some(n) = parse_numeric_tz(s) {
        return Some(n);
    }
    match s.to_ascii_uppercase().as_str() {
        "Z" | "UTC" | "GMT" | "UT" => Some(0),
        "EST" | "CDT" => Some(-5 * 60),
        "EDT" => Some(-4 * 60),
        "CST" | "MDT" => Some(-6 * 60),
        "MST" | "PDT" => Some(-7 * 60),
        "PST" => Some(-8 * 60),
        "CET" | "BST" | "WEST" => Some(60),
        "CEST" | "EET" => Some(2 * 60),
        "EEST" | "MSK" => Some(3 * 60),
        "IST" => Some(5 * 60 + 30),
        "JST" | "KST" => Some(9 * 60),
        _ => None,
    }
}

fn parse_month(tok: &str) -> Option<u32> {
    match tok.to_ascii_lowercase().as_str() {
        "jan" | "january" => Some(1),
        "feb" | "february" => Some(2),
        "mar" | "march" => Some(3),
        "apr" | "april" => Some(4),
        "may" => Some(5),
        "jun" | "june" => Some(6),
        "jul" | "july" => Some(7),
        "aug" | "august" => Some(8),
        "sep" | "sept" | "september" => Some(9),
        "oct" | "october" => Some(10),
        "nov" | "november" => Some(11),
        "dec" | "december" => Some(12),
        _ => None,
    }
}

fn parse_weekday(tok: &str) -> Option<u32> {
    match tok.to_ascii_lowercase().as_str() {
        "sun" | "sunday" => Some(0),
        "mon" | "monday" => Some(1),
        "tue" | "tues" | "tuesday" => Some(2),
        "wed" | "wednesday" => Some(3),
        "thu" | "thur" | "thurs" | "thursday" => Some(4),
        "fri" | "friday" => Some(5),
        "sat" | "saturday" => Some(6),
        _ => None,
    }
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn validate_ymd(year: i64, month: u32, day: u32, original: &str) -> Result<(), CliError> {
    if !(1..=12).contains(&month) || day == 0 || day > days_in_month(year, month) {
        return Err(CliError::fatal(format!(
            "invalid date format: '{}'",
            original
        )));
    }
    Ok(())
}

fn validate_hms(hour: u32, min: u32, sec: u32, original: &str) -> Result<(), CliError> {
    if hour > 23 || min > 59 || sec > 60 {
        return Err(CliError::fatal(format!(
            "invalid date format: '{}'",
            original
        )));
    }
    Ok(())
}

/// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Howard Hinnant's days-to-civil inverse.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = if m <= 2 { y + 1 } else { y };
    (year, m, d)
}

fn civil_to_unix(
    year: i64,
    month: u32,
    day: u32,
    hour: u32,
    min: u32,
    sec: u32,
    tz_minutes: i16,
) -> i64 {
    let days = days_from_civil(year, month, day);
    let local_secs =
        days * 86_400 + (hour as i64) * 3600 + (min as i64) * 60 + (sec as i64);
    local_secs - (tz_minutes as i64) * 60
}

fn unix_to_civil_utc(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400) as u32;
    let (y, m, d) = civil_from_days(days);
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    (y, m, d, hh, mm, ss)
}

// ---------------------------------------------------------------------------
// C-style path quoting (`core.quotePath`)
// ---------------------------------------------------------------------------

/// Formats `path` using Git's C-style quoting rules (`quote_c_style`).
///
/// - When `quote_non_ascii` is `true` (default `core.quotePath = true`), bytes `>= 0x80` are
///   escaped as `\ooo` octal sequences and the whole path is wrapped in `"..."`.
/// - When `quote_non_ascii` is `false` (`core.quotePath = false`), bytes `>= 0x80` are passed
///   through verbatim, while control characters (`< 0x20`, `0x7f`), `"` and `\` are still quoted.
pub fn quote_path(path: &[u8], quote_non_ascii: bool) -> String {
    let needs_quote = path.iter().any(|&b| {
        b < 0x20 || b == b'"' || b == b'\\' || b == 0x7f || (quote_non_ascii && b >= 0x80)
    });
    if !needs_quote {
        return String::from_utf8_lossy(path).into_owned();
    }

    let mut out = Vec::with_capacity(path.len() + 8);
    out.push(b'"');
    for &b in path {
        match b {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            0x07 => out.extend_from_slice(b"\\a"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0c => out.extend_from_slice(b"\\f"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0x0b => out.extend_from_slice(b"\\v"),
            c if c < 0x20 || c == 0x7f || (quote_non_ascii && c >= 0x80) => {
                out.extend_from_slice(format!("\\{:03o}", c).as_bytes());
            }
            c => out.push(c),
        }
    }
    out.push(b'"');
    String::from_utf8_lossy(&out).into_owned()
}

/// Formats `path` honouring `core.quotePath` from `config` (defaults to `true`).
pub fn quote_path_for_config(path: &[u8], config: &Config) -> String {
    let quote_non_ascii = config
        .get_bool("core.quotepath")
        .and_then(|r| r.ok())
        .unwrap_or(true);
    quote_path(path, quote_non_ascii)
}

/// Unquotes a Git C-style quoted string (if wrapped in `"..."`) or returns raw UTF-8 bytes.
pub fn unquote_c_style(input: &str) -> Result<Vec<u8>, CliError> {
    let bytes = input.as_bytes();
    if bytes.first() != Some(&b'"') {
        return Ok(bytes.to_vec());
    }
    if bytes.len() < 2 || bytes.last() != Some(&b'"') {
        return Err(CliError::fatal(format!("unclosed quote in '{}'", input)));
    }
    let inner = &bytes[1..bytes.len() - 1];
    let mut out = Vec::with_capacity(inner.len());
    let mut i = 0;
    while i < inner.len() {
        if inner[i] != b'\\' {
            out.push(inner[i]);
            i += 1;
            continue;
        }
        i += 1;
        let Some(&esc) = inner.get(i) else {
            return Err(CliError::fatal(format!(
                "trailing backslash in quoted path '{}'",
                input
            )));
        };
        match esc {
            b'"' => {
                out.push(b'"');
                i += 1;
            }
            b'\\' => {
                out.push(b'\\');
                i += 1;
            }
            b'a' => {
                out.push(0x07);
                i += 1;
            }
            b'b' => {
                out.push(0x08);
                i += 1;
            }
            b'f' => {
                out.push(0x0c);
                i += 1;
            }
            b'n' => {
                out.push(b'\n');
                i += 1;
            }
            b'r' => {
                out.push(b'\r');
                i += 1;
            }
            b't' => {
                out.push(b'\t');
                i += 1;
            }
            b'v' => {
                out.push(0x0b);
                i += 1;
            }
            b'0'..=b'3' => {
                let d1 = inner.get(i + 1).copied();
                let d2 = inner.get(i + 2).copied();
                match (d1, d2) {
                    (Some(b1 @ b'0'..=b'7'), Some(b2 @ b'0'..=b'7')) => {
                        let val = ((esc - b'0') << 6) | ((b1 - b'0') << 3) | (b2 - b'0');
                        out.push(val);
                        i += 3;
                    }
                    _ => {
                        return Err(CliError::fatal(format!(
                            "invalid octal escape in '{}'",
                            input
                        )));
                    }
                }
            }
            _ => {
                return Err(CliError::fatal(format!(
                    "invalid escape '\\{}' in '{}'",
                    esc as char, input
                )));
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Pathspec construction & prefix relativization
// ---------------------------------------------------------------------------

/// Adjusts a single user-supplied path relative to `prefix` (`""` or `"sub/dir/"`) into a
/// normalized repository-relative path without leading or trailing slashes.
///
/// Rejects paths that escape above the repository root via `..`.
pub fn adjust_path_for_prefix(prefix: &str, path: &str) -> Result<String, CliError> {
    let slash_path = path.replace('\\', "/");
    let combined = if prefix.is_empty() {
        slash_path
    } else if slash_path.is_empty() || slash_path == "." {
        prefix.trim_end_matches('/').to_string()
    } else {
        format!("{}/{}", prefix.trim_end_matches('/'), slash_path)
    };
    let mut parts: Vec<&str> = Vec::new();
    for comp in combined.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(CliError::fatal(format!(
                        "'{}' is outside repository",
                        path
                    )));
                }
            }
            other => parts.push(other),
        }
    }
    Ok(parts.join("/"))
}

/// Builds a compiled [`Pathspec`] from either positional CLI arguments OR
/// `--pathspec-from-file=<file>` (with optional `--pathspec-file-nul`), applying `prefix`
/// relativization and global pathspec magic flags from `opts`.
pub fn build_pathspec(
    opts: &GlobalOpts,
    prefix: &str,
    positional: &[String],
    from_file: Option<&Path>,
    file_nul: bool,
) -> Result<Pathspec, CliError> {
    crate::cmd::pathspec::build_lib_pathspec(opts, prefix, positional, from_file, file_nul)
}

/// Pure testable helper that parses `--pathspec-from-file` bytes into a [`Pathspec`].
pub fn build_pathspec_from_bytes(
    opts: &GlobalOpts,
    prefix: &str,
    raw: &[u8],
    file_nul: bool,
) -> Result<Pathspec, CliError> {
    crate::cmd::pathspec::build_lib_pathspec_from_bytes(opts, prefix, raw, file_nul)
}

/// Validates and normalizes pathspec arguments against `repo`, rejecting absolute filesystem
/// paths that lie outside the working tree (or any absolute path when no work tree is active)
/// and rewriting absolute paths inside the working tree to `:(top)`-anchored repo-relative paths.
pub fn normalize_repo_pathspec_args(
    repo: &Repo,
    args: &[String],
) -> Result<Vec<String>, CliError> {
    let mut out = Vec::with_capacity(args.len());
    for raw in args {
        let (long_magic, pat) = split_pathspec_magic(raw);
        if pat.starts_with('/') {
            let Some(wt) = repo.paths().work_tree() else {
                return Err(CliError::fatal(format!(
                    "{}: '{}' is outside repository at '{}/.'",
                    raw,
                    pat,
                    repo.paths().git_dir().display()
                )));
            };
            let Some(rel) = strip_worktree_prefix(wt, Path::new(pat)) else {
                return Err(CliError::fatal(format!(
                    "{}: '{}' is outside repository at '{}'",
                    raw,
                    pat,
                    wt.display()
                )));
            };
            let rel_str = rel.to_string_lossy();
            let rewritten = match long_magic {
                Some(inner) if !inner.is_empty() => format!(":(top,{}){}", inner, rel_str),
                _ => format!(":(top){}", rel_str),
            };
            out.push(rewritten);
        } else {
            out.push(raw.clone());
        }
    }
    Ok(out)
}

fn split_pathspec_magic(raw: &str) -> (Option<&str>, &str) {
    if let Some(after) = raw.strip_prefix(":(") {
        if let Some(end) = after.find(')') {
            return (Some(&after[..end]), &after[end + 1..]);
        }
        return (None, raw);
    }
    if let Some(rest) = raw.strip_prefix(':') {
        let bytes = rest.as_bytes();
        let mut i = 0;
        while i < bytes.len() && matches!(bytes[i], b'/' | b'!' | b'^') {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b':' {
            i += 1;
        }
        return (None, &rest[i..]);
    }
    (None, raw)
}

fn normalize_lexical_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn canonicalize_existing_prefix(path: &Path) -> Option<PathBuf> {
    if let Ok(c) = fs::canonicalize(path) {
        return Some(c);
    }
    let mut tail = Vec::new();
    let mut cur = path;
    while let Some(parent) = cur.parent() {
        if let Some(name) = cur.file_name() {
            tail.push(name.to_os_string());
        }
        if let Ok(mut canon) = fs::canonicalize(parent) {
            for seg in tail.into_iter().rev() {
                canon.push(seg);
            }
            return Some(canon);
        }
        if parent == cur {
            break;
        }
        cur = parent;
    }
    None
}

fn strip_worktree_prefix(wt: &Path, target: &Path) -> Option<PathBuf> {
    let norm_wt = normalize_lexical_path(wt);
    let norm_target = normalize_lexical_path(target);
    if norm_target == norm_wt {
        return Some(PathBuf::new());
    }
    if let Ok(rel) = norm_target.strip_prefix(&norm_wt) {
        return Some(rel.to_path_buf());
    }
    if let (Ok(canon_wt), Some(canon_target)) = (
        fs::canonicalize(wt),
        canonicalize_existing_prefix(&norm_target),
    ) {
        if canon_target == canon_wt {
            return Some(PathBuf::new());
        }
        if let Ok(rel) = canon_target.strip_prefix(&canon_wt) {
            return Some(rel.to_path_buf());
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Revision, treeish & object abbreviation helpers
// ---------------------------------------------------------------------------

/// Resolves a single revision expression (e.g. `HEAD~2`, `v1.0^{commit}`, `a1b2c3d`) against
/// `repo`.
pub fn resolve_rev(repo: &Repo, expr: &str) -> Result<ObjectId, CliError> {
    resolve_rev_with_index(repo, None, expr)
}

/// Reads the leading 40-char hex object ID from `<git_dir>/FETCH_HEAD` (first entry).
pub fn resolve_fetch_head_oid(git_dir: &Path) -> Option<ObjectId> {
    let text = fs::read_to_string(git_dir.join("FETCH_HEAD")).ok()?;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 40 {
            if let Ok(oid) = ObjectId::from_hex(&trimmed[..40]) {
                return Some(oid);
            }
        }
    }
    None
}

/// If `expr` refers to `FETCH_HEAD` (bare or with a revision suffix like `~1`, `^`, `:`, `@{`),
/// rewrites the leading `FETCH_HEAD` token to its resolved 40-char hex OID from `.git/FETCH_HEAD`.
pub fn expand_fetch_head_expr(repo: &Repo, expr: &str) -> Option<String> {
    let rest = expr.strip_prefix("FETCH_HEAD")?;
    if !rest.is_empty() && !matches!(rest.as_bytes()[0], b'~' | b'^' | b':' | b'@') {
        return None;
    }
    let oid = resolve_fetch_head_oid(repo.paths().git_dir())?;
    Some(format!("{}{}", oid.to_hex(), rest))
}

/// Returns `true` if reflog updates should be written for `refname` according to
/// `core.logAllRefUpdates`, bare-repo defaults, existing reflog files, and `force_create`.
pub fn should_log_ref(repo: &Repo, refname: &str, force_create: bool) -> bool {
    if force_create || repo.refs().reflog_exists(refname) {
        return true;
    }
    let cfg_val = repo.config().get("core.logallrefupdates");
    match cfg_val
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("always") => true,
        Some("false") | Some("no") | Some("off") | Some("0") => false,
        Some("true") | Some("yes") | Some("on") | Some("1") | None => {
            if repo.paths().is_bare() && cfg_val.is_none() {
                return false;
            }
            refname == "HEAD"
                || refname.starts_with("refs/heads/")
                || refname.starts_with("refs/remotes/")
                || refname.starts_with("refs/notes/")
        }
        _ => false,
    }
}

/// Resolves a committer signature suitable for reflog entries, honoring `GIT_COMMITTER_*`
/// (including `GIT_COMMITTER_DATE`), git config (`committer.*`/`user.*`), and non-failing
/// system fallbacks so non-commit ref updates (such as `checkout`) never abort on missing config.
pub fn resolve_reflog_signature(repo: &Repo) -> Signature {
    let resolver = IdentResolver::new(repo.config());
    if let Ok(sig) = resolver.resolve_committer(None) {
        return sig;
    }
    let name = std::env::var("GIT_COMMITTER_NAME")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| repo.config().get("committer.name"))
        .or_else(|| repo.config().get("user.name"))
        .or_else(|| std::env::var("USER").ok().filter(|s| !s.is_empty()))
        .or_else(|| std::env::var("LOGNAME").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| "unknown".to_string());
    let email = std::env::var("GIT_COMMITTER_EMAIL")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| repo.config().get("committer.email"))
        .or_else(|| repo.config().get("user.email"))
        .or_else(|| std::env::var("EMAIL").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| "unknown@localhost".to_string());
    let now_secs = current_unix_seconds();
    let tz = local_tz_offset_minutes(now_secs);
    let when = std::env::var("GIT_COMMITTER_DATE")
        .ok()
        .filter(|s| !s.is_empty())
        .and_then(|s| parse_git_date(&s, now_secs, tz).ok())
        .unwrap_or_else(|| Timestamp::new(now_secs, tz));
    Signature::new(name, email, when)
}

/// If `name` is a worktree-scoped ref (`main-worktree/<ref>` or `worktrees/<wt>/<ref>`),
/// returns the [`RefStore`] rooted at that worktree's git dir together with the inner
/// per-worktree ref name.
pub fn resolve_worktree_ref_store(repo: &Repo, name: &str) -> Option<(RefStore, String)> {
    if let Some(inner) = name.strip_prefix("main-worktree/") {
        if !inner.is_empty() && RefName::is_per_worktree(inner) {
            let common = repo.paths().common_dir().to_path_buf();
            let paths =
                rgit_refs_config::RepoPaths::from_parts(common.clone(), common, None, false);
            let store = RefStore::open(&paths).ok()?;
            return Some((store, inner.to_string()));
        }
        return None;
    }
    if let Some(rest) = name.strip_prefix("worktrees/") {
        if let Some((wt_name, inner)) = rest.split_once('/') {
            if !wt_name.is_empty() && !inner.is_empty() && RefName::is_per_worktree(inner) {
                let wt_dir = repo.paths().common_dir().join("worktrees").join(wt_name);
                if wt_dir.is_dir() {
                    let paths = rgit_refs_config::RepoPaths::from_parts(
                        wt_dir,
                        repo.paths().common_dir().to_path_buf(),
                        None,
                        false,
                    );
                    let store = RefStore::open(&paths).ok()?;
                    return Some((store, inner.to_string()));
                }
            }
        }
    }
    None
}

/// Resolves a worktree-scoped ref (`main-worktree/<ref>` or `worktrees/<wt>/<ref>`),
/// returning `(oid, is_ambiguous)` where `is_ambiguous` is `true` if a normal DWIM ref
/// (such as `refs/heads/main-worktree/HEAD`) also exists.
pub fn resolve_worktree_ref(repo: &Repo, name: &str) -> Option<(ObjectId, bool)> {
    let (store, inner) = resolve_worktree_ref_store(repo, name)?;
    let oid = store.resolve(&inner).ok().flatten()?;
    let mut ambiguous = false;
    for candidate in [
        format!("refs/{}", name),
        format!("refs/tags/{}", name),
        format!("refs/heads/{}", name),
        format!("refs/remotes/{}", name),
        format!("refs/remotes/{}/HEAD", name),
    ] {
        if repo.refs().resolve(&candidate).ok().flatten().is_some() {
            ambiguous = true;
            break;
        }
    }
    Some((oid, ambiguous))
}

/// If `expr` starts with a worktree-scoped ref (`main-worktree/<ref>` or `worktrees/<wt>/<ref>`),
/// resolves it (emitting upstream's ambiguity warning to stderr when a matching `refs/...` exists)
/// and rewrites the leading token to its 40-char hex OID + remaining suffix.
pub fn expand_worktree_ref_expr(repo: &Repo, expr: &str) -> Option<String> {
    let split = expr.find(['~', '^', ':', '@']).unwrap_or(expr.len());
    let (base, tail) = expr.split_at(split);
    let (oid, ambiguous) = resolve_worktree_ref(repo, base)?;
    let warn_ambiguous = repo
        .config()
        .get_bool("core.warnambiguousrefs")
        .and_then(|r| r.ok())
        .unwrap_or(true);
    if ambiguous && warn_ambiguous {
        eprintln!("warning: refname '{}' is ambiguous.", base);
    }
    if let Some(after_at) = tail.strip_prefix("@{") {
        let close = after_at.find('}')?;
        let inside = &after_at[..close];
        let rest = &after_at[close + 1..];
        if !inside.is_empty() && inside.bytes().all(|b| b.is_ascii_digit()) {
            let idx = inside.parse::<usize>().ok()?;
            let (store, inner) = resolve_worktree_ref_store(repo, base)?;
            let entries = store.reflog(&inner).ok()?;
            let chosen = if entries.is_empty() && idx == 0 {
                oid
            } else {
                *entries.iter().rev().nth(idx)?.new_id()
            };
            return Some(format!("{}{}", chosen.to_hex(), rest));
        }
        return None;
    }
    Some(format!("{}{}", oid.to_hex(), tail))
}

/// Reads the reflog entries for `spec`, transparently resolving `main-worktree/<ref>` and
/// `worktrees/<wt>/<ref>` against the target worktree's git directory as well as standard
/// short/full ref names.
pub fn read_reflog_for_spec(
    repo: &Repo,
    spec: &str,
) -> Result<(String, Vec<ReflogEntry>), CliError> {
    if let Some((store, inner)) = resolve_worktree_ref_store(repo, spec) {
        let entries = store.reflog(&inner)?;
        return Ok((spec.to_string(), entries));
    }
    let full_ref = if repo.refs().reflog_exists(spec) || spec == "HEAD" || spec.starts_with("refs/")
    {
        spec.to_string()
    } else {
        let mut found = None;
        for prefix in ["refs/", "refs/tags/", "refs/heads/", "refs/remotes/"] {
            let candidate = format!("{}{}", prefix, spec);
            if repo.refs().reflog_exists(&candidate)
                || repo.refs().read(&candidate).ok().flatten().is_some()
            {
                found = Some(candidate);
                break;
            }
        }
        found.unwrap_or_else(|| spec.to_string())
    };
    let entries = repo.refs().reflog(&full_ref)?;
    Ok((full_ref, entries))
}

/// Result of querying a reflog at a specific timestamp (`<ref>@{<date>}`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReflogDateLookup {
    /// Resolved object ID (may be the all-zero OID if the matching reflog entry recorded a deletion).
    pub oid: ObjectId,
    /// Optional upstream-compatible warning emitted to stderr on history boundary / gap anomalies.
    pub warning: Option<String>,
}

/// Evaluates Git's exact `read_ref_at` boundary semantics over oldest-first `entries` for
/// `target_ts` (Unix epoch seconds).
///
/// - Before history (`target_ts < entries[0].ts`): returns oldest entry's `old` (if non-null) or
///   `new` OID and warns `warning: log for '<display_ref>' only goes back to <rfc2822>`.
/// - Middle of history (`entries[i].ts <= target_ts < entries[i+1].ts`): returns `entries[i].new`
///   (even if null), warning `warning: log for ref <full_ref> has gap after <rfc2822>` when
///   `entries[i].new != entries[i+1].old`.
/// - Exact end of history (`target_ts == entries.last().ts`): returns `entries.last().new` with
///   no warning.
/// - Past end of history (`target_ts > entries.last().ts`): returns `tip_oid` (if `Some`), warning
///   `warning: log for ref <full_ref> unexpectedly ended on <rfc2822>` when `tip_oid != entries.last().new`.
pub fn lookup_reflog_at_timestamp(
    display_ref: &str,
    full_ref: &str,
    tip_oid: Option<ObjectId>,
    entries: &[ReflogEntry],
    target_ts: i64,
) -> Option<ReflogDateLookup> {
    if entries.is_empty() {
        return None;
    }
    let fmt_rfc = |ts: &Timestamp| -> String {
        format_timestamp(ts, "rfc2822", None).unwrap_or_else(|_| ts.seconds().to_string())
    };
    let n = entries.len();
    for i in (0..n).rev() {
        let e = &entries[i];
        let ts = e.who().when().seconds();
        if ts <= target_ts {
            if i == n - 1 {
                if ts == target_ts {
                    return Some(ReflogDateLookup {
                        oid: *e.new_id(),
                        warning: None,
                    });
                }
                if let Some(tip) = tip_oid {
                    if tip != *e.new_id() {
                        return Some(ReflogDateLookup {
                            oid: tip,
                            warning: Some(format!(
                                "warning: log for ref {} unexpectedly ended on {}",
                                full_ref,
                                fmt_rfc(e.who().when())
                            )),
                        });
                    }
                    return Some(ReflogDateLookup {
                        oid: tip,
                        warning: None,
                    });
                }
                return Some(ReflogDateLookup {
                    oid: *e.new_id(),
                    warning: None,
                });
            } else {
                let next = &entries[i + 1];
                let warning = if *e.new_id() != *next.old() {
                    Some(format!(
                        "warning: log for ref {} has gap after {}",
                        full_ref,
                        fmt_rfc(e.who().when())
                    ))
                } else {
                    None
                };
                return Some(ReflogDateLookup {
                    oid: *e.new_id(),
                    warning,
                });
            }
        }
    }

    let oldest = &entries[0];
    let oid = if !oldest.old().is_null() {
        *oldest.old()
    } else {
        *oldest.new_id()
    };
    Some(ReflogDateLookup {
        oid,
        warning: Some(format!(
            "warning: log for '{}' only goes back to {}",
            display_ref,
            fmt_rfc(oldest.who().when())
        )),
    })
}

/// Resolves the target reflog `(display_ref, full_ref)` for a `<base>@{...}` selector:
/// - Empty base (`@{N}`, `@{date}`): targets the current attached branch (`refs/heads/<cur>`)
///   when attached, falling back to `HEAD` only when detached (`t1508`).
/// - Explicit `"HEAD"` or `"@"`: always targets `HEAD`.
/// - Any other ref name: resolves via DWIM ref/reflog lookup.
fn resolve_at_reflog_target(repo: &Repo, base: &str) -> Option<(String, String)> {
    if base.is_empty() {
        return match repo.refs().read_head().ok()? {
            Head::Attached { refname, .. } | Head::Unborn { refname } => {
                let short = refname
                    .strip_prefix("refs/heads/")
                    .unwrap_or(&refname)
                    .to_string();
                Some((short, refname))
            }
            Head::Detached { .. } => Some(("HEAD".to_string(), "HEAD".to_string())),
        };
    }
    if base == "HEAD" || base == "@" {
        return Some(("HEAD".to_string(), "HEAD".to_string()));
    }
    if resolve_worktree_ref_store(repo, base).is_some() {
        return Some((base.to_string(), base.to_string()));
    }
    if base.starts_with("refs/") || repo.refs().reflog_exists(base) {
        return Some((base.to_string(), base.to_string()));
    }
    for prefix in [
        "refs/",
        "refs/tags/",
        "refs/heads/",
        "refs/remotes/",
    ] {
        let cand = format!("{}{}", prefix, base);
        if repo.refs().reflog_exists(&cand)
            || repo.refs().read(&cand).ok().flatten().is_some()
        {
            return Some((base.to_string(), cand));
        }
    }
    let remote_head = format!("refs/remotes/{}/HEAD", base);
    if repo.refs().reflog_exists(&remote_head)
        || repo.refs().read(&remote_head).ok().flatten().is_some()
    {
        return Some((base.to_string(), remote_head));
    }
    None
}

/// If `expr` has the form `<ref>@{<date>}<tail>` (where `<date>` is not a numeric reflog index,
/// `@{-N}`, or `@{u}`/`@{upstream}`/`@{push}`), resolves it against the ref's reflog and returns
/// `(lookup, tail)`.
pub fn resolve_reflog_date_expr<'a>(
    repo: &Repo,
    expr: &'a str,
) -> Option<(ReflogDateLookup, &'a str)> {
    let at_pos = expr.find("@{")?;
    let before = &expr[..at_pos];
    if before.contains([':', '^', '~', '{', '}'])
        || before.contains("..")
        || before.chars().any(char::is_whitespace)
    {
        return None;
    }
    let after = &expr[at_pos + 2..];
    let close = after.find('}')?;
    let inside = &after[..close];
    let tail = &after[close + 1..];

    if inside.is_empty() || tail.starts_with("@{") {
        return None;
    }
    let is_numeric = inside.bytes().all(|b| b.is_ascii_digit())
        || (inside.starts_with('-')
            && inside.len() > 1
            && inside[1..].bytes().all(|b| b.is_ascii_digit()));
    if is_numeric
        || inside.eq_ignore_ascii_case("u")
        || inside.eq_ignore_ascii_case("upstream")
        || inside.eq_ignore_ascii_case("push")
    {
        return None;
    }

    let target_ts = parse_reflog_approxidate_now(inside).ok()?.seconds();
    let (display_ref, target_ref) = resolve_at_reflog_target(repo, before)?;
    let (full_ref, entries) = read_reflog_for_spec(repo, &target_ref).ok()?;
    if entries.is_empty() {
        return None;
    }
    let tip_oid = if let Some((store, inner)) = resolve_worktree_ref_store(repo, &target_ref) {
        store.resolve(&inner).ok().flatten()
    } else {
        repo.refs().resolve(&full_ref).ok().flatten()
    };
    let lookup =
        lookup_reflog_at_timestamp(&display_ref, &full_ref, tip_oid, &entries, target_ts)?;
    Some((lookup, tail))
}

/// Resolves leading numeric reflog selectors `<base>@{<n>}<tail>` with full upstream Git
/// `read_ref_at` semantics (`t1503`, `t1508`, `t2017`):
/// - Empty base (`@{n}`) targets the current attached branch reflog (`refs/heads/<cur>`) when
///   attached, and `HEAD` only when detached.
/// - `HEAD@{n}` and `@@{n}` always target `HEAD`.
/// - Chained `@{...}` immediately after `@{n}` (e.g. `@{0}@{0}`, `@{1}@{u}`) is rejected.
/// - `n == entries.len()` (`entries.len() >= 1`) returns `entries[0].old()` iff it is non-null.
/// - `n == 0` with an empty existing reflog file (or empty/HEAD base without reflog) falls back
///   to the current ref value, while non-HEAD refs without any reflog file fail.
fn resolve_numeric_reflog_expr<'a>(
    repo: &Repo,
    expr: &'a str,
) -> Result<Option<(ObjectId, &'a str)>, CliError> {
    let Some(at_pos) = expr.find("@{") else {
        return Ok(None);
    };
    let base = &expr[..at_pos];
    if base.contains([':', '^', '~', '{', '}'])
        || base.contains("..")
        || base.chars().any(char::is_whitespace)
    {
        return Ok(None);
    }
    let after = &expr[at_pos + 2..];
    let Some(close) = after.find('}') else {
        return Ok(None);
    };
    let inside = &after[..close];
    let tail = &after[close + 1..];

    if inside.is_empty() || !inside.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(None);
    }
    if tail.starts_with("@{") {
        return Err(CliError::fatal(format!(
            "ambiguous argument '{}': unknown revision or path not in the working tree.",
            expr
        )));
    }
    let n = inside.parse::<usize>().map_err(|_| {
        CliError::fatal(format!(
            "ambiguous argument '{}': unknown revision or path not in the working tree.",
            expr
        ))
    })?;

    let Some((display_ref, target_ref)) = resolve_at_reflog_target(repo, base) else {
        return Err(CliError::fatal(format!(
            "ambiguous argument '{}': unknown revision or path not in the working tree.",
            expr
        )));
    };

    let has_reflog = if let Some((store, inner)) = resolve_worktree_ref_store(repo, &target_ref) {
        store.reflog_exists(&inner)
    } else {
        repo.refs().reflog_exists(&target_ref)
    };

    let is_head_or_empty = base.is_empty() || base == "HEAD" || base == "@";
    if !has_reflog {
        if is_head_or_empty && n == 0 {
            if let Some(oid) = repo.refs().resolve(&target_ref)? {
                return Ok(Some((oid, tail)));
            }
        }
        return Err(CliError::fatal(format!(
            "ambiguous argument '{}': unknown revision or path not in the working tree.",
            expr
        )));
    }

    let (full_ref, entries) = read_reflog_for_spec(repo, &target_ref)?;
    if entries.is_empty() {
        if n == 0 {
            if let Some(oid) = repo.refs().resolve(&full_ref)? {
                return Ok(Some((oid, tail)));
            }
        }
        return Err(CliError::fatal(format!("log for {} is empty", full_ref)));
    }

    if n < entries.len() {
        return Ok(Some((*entries[entries.len() - 1 - n].new_id(), tail)));
    }
    if n == entries.len() {
        let oldest_old = *entries[0].old();
        if !oldest_old.is_null() {
            return Ok(Some((oldest_old, tail)));
        }
    }

    Err(CliError::fatal(format!(
        "log for '{}' only has {} entries",
        display_ref,
        entries.len()
    )))
}

/// Canonical SHA-1 hex of Git's well-known empty tree object (`tree 0\0`).
pub const EMPTY_TREE_HEX: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

/// Returns Git's canonical empty tree object ID (`4b825dc642cb6eb9a060e54bf8d69288fbee4904`).
pub fn empty_tree_oid() -> ObjectId {
    hash_object(ObjectKind::Tree, &[])
}

/// Rejects numeric reflog selectors `<ref>@{<n>}` when `<ref>` is a non-HEAD reference
/// without an existing reflog file (matching upstream Git's `read_ref_at` behavior in `t2017.8`).
///
/// Only inspects a leading `<ref>@{<n>}` prefix on a single revision expression; bails out with
/// `Ok(())` whenever the prefix before `@{` contains revision/path/range operators (`:`, `..`,
/// `^`, `~`, `{`, `}`, or whitespace) so `<rev>:<path>`, `^{/...}`, `:/...`, and unsplit ranges
/// are never misparsed.
pub(crate) fn check_missing_numeric_reflog(repo: &Repo, expr: &str) -> Result<(), CliError> {
    let trimmed = expr.strip_prefix('^').unwrap_or(expr);
    let Some(at_pos) = trimmed.find("@{") else {
        return Ok(());
    };
    let base = &trimmed[..at_pos];
    if base.contains([':', '^', '~', '{', '}'])
        || base.contains("..")
        || base.chars().any(char::is_whitespace)
    {
        return Ok(());
    }
    let rest = &trimmed[at_pos + 2..];
    let Some(close_rel) = rest.find('}') else {
        return Ok(());
    };
    let inner = &rest[..close_rel];
    if inner.is_empty() || !inner.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(());
    }
    if base.is_empty() || base == "HEAD" || base == "@" {
        return Ok(());
    }
    let full_ref = if base.starts_with("refs/") {
        base.to_string()
    } else {
        let mut found = None;
        for prefix in ["refs/heads/", "refs/remotes/", "refs/tags/", "refs/"] {
            let cand = format!("{}{}", prefix, base);
            if repo.refs().reflog_exists(&cand)
                || repo.refs().read(&cand).ok().flatten().is_some()
            {
                found = Some(cand);
                break;
            }
        }
        found.unwrap_or_else(|| base.to_string())
    };
    if !repo.refs().reflog_exists(&full_ref) {
        return Err(CliError::fatal(format!(
            "ambiguous argument '{}': unknown revision or path not in the working tree.",
            expr
        )));
    }
    Ok(())
}

/// Resolves a single revision expression with optional read-only index access (for `:<path>`
/// and `:<stage>:<path>`).
pub fn resolve_rev_with_index(
    repo: &Repo,
    index: Option<&dyn IndexView>,
    expr: &str,
) -> Result<ObjectId, CliError> {
    let head_name = current_head_refname(repo);
    let expanded;
    let effective = if let Some(fh) = expand_fetch_head_expr(repo, expr) {
        expanded = fh;
        expanded.as_str()
    } else if let Some(wt) = expand_worktree_ref_expr(repo, expr) {
        expanded = wt;
        expanded.as_str()
    } else if let Some((lookup, tail)) = resolve_reflog_date_expr(repo, expr) {
        if let Some(ref w) = lookup.warning {
            eprintln!("{}", w);
        }
        if tail.is_empty() {
            return Ok(lookup.oid);
        }
        expanded = format!("{}{}", lookup.oid.to_hex(), tail);
        expanded.as_str()
    } else if let Some((oid, tail)) = resolve_numeric_reflog_expr(repo, expr)? {
        if tail.is_empty() {
            return Ok(oid);
        }
        expanded = format!("{}{}", oid.to_hex(), tail);
        expanded.as_str()
    } else {
        expr
    };
    check_missing_numeric_reflog(repo, effective)?;
    match resolve_single_object(
        repo.odb(),
        repo.refs(),
        index,
        effective,
        head_name.as_deref(),
    ) {
        Ok(oid) => Ok(oid),
        Err(e) => {
            // Git treats the canonical empty tree (`4b825dc642cb6eb9a060e54bf8d69288fbee4904`)
            // as an internal virtual object even when not physically stored in `.git/objects`.
            let trimmed = effective.trim();
            let base = trimmed
                .strip_suffix("^{tree}")
                .or_else(|| trimmed.strip_suffix("^{}"))
                .unwrap_or(trimmed);
            if base.eq_ignore_ascii_case(EMPTY_TREE_HEX) {
                return Ok(empty_tree_oid());
            }
            Err(CliError::fatal(format!(
                "ambiguous argument '{}': {}",
                expr, e
            )))
        }
    }
}

fn current_head_refname(repo: &Repo) -> Option<String> {
    match repo.refs().read_head().ok()? {
        Head::Attached { refname, .. } | Head::Unborn { refname } => Some(refname),
        Head::Detached { .. } => None,
    }
}

/// Peels an object id (through annotated tags) to a `Commit`, or returns a fatal `CliError`.
pub fn peel_to_commit(odb: &Odb, id: &ObjectId) -> Result<ObjectId, CliError> {
    match peel(odb, id, ObjectKind::Commit)? {
        Some(commit_id) => Ok(commit_id),
        None => Err(CliError::fatal(format!("{} is not a commit", id))),
    }
}

/// Peels an object id (through annotated tags and commits) to a `Tree`, or returns a fatal
/// `CliError`.
pub fn peel_to_tree(odb: &Odb, id: &ObjectId) -> Result<ObjectId, CliError> {
    if *id == empty_tree_oid() {
        return Ok(*id);
    }
    match peel(odb, id, ObjectKind::Tree)? {
        Some(tree_id) => Ok(tree_id),
        None => Err(CliError::fatal(format!("{} is not a tree-ish", id))),
    }
}

/// Returns a uniquely abbreviated hex object id matching Git's `core.abbrev` and minimum-length
/// collision-avoidance rules.
///
/// - If `requested_len` is `Some(n)`: uses `n.clamp(4, 40)` as the starting length and grows
///   until unique in `odb` (or 40).
/// - Otherwise consults `core.abbrev` (`no`/`false` -> 40, integer -> clamped `4..=40`,
///   `auto`/unset -> default minimum 7) and grows until unique in `odb`.
pub fn abbrev_oid(
    odb: &Odb,
    config: &Config,
    id: &ObjectId,
    requested_len: Option<usize>,
) -> String {
    let min_len = if let Some(n) = requested_len {
        if n == 0 {
            return id.to_hex();
        }
        n.clamp(4, 40)
    } else if let Some(cfg_val) = config.get("core.abbrev") {
        let lower = cfg_val.trim().to_ascii_lowercase();
        if lower == "no" || lower == "false" {
            return id.to_hex();
        } else if lower == "auto" || lower.is_empty() {
            7
        } else if let Ok(n) = lower.parse::<usize>() {
            n.clamp(4, 40)
        } else {
            7
        }
    } else {
        7
    };

    if min_len >= 40 {
        return id.to_hex();
    }

    let full = id.to_hex();
    let mut len = min_len;
    while len < 40 {
        match odb.resolve_prefix(&full[..len]) {
            Ok(matches) if matches.len() <= 1 && matches.iter().all(|m| m == id) => {
                return full[..len].to_string();
            }
            Ok(_) => len += 1,
            Err(_) => return full[..len].to_string(),
        }
    }
    full
}

// ---------------------------------------------------------------------------
// Unwritable ODB permission diagnostics (`t0004`)
// ---------------------------------------------------------------------------

/// Returns `true` if `err` represents POSIX `EACCES` / `EPERM` (`PermissionDenied`).
pub fn is_permission_denied_io(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::PermissionDenied
        || matches!(err.raw_os_error(), Some(1) | Some(13))
}

fn is_permission_denied_msg(msg: &str) -> bool {
    msg.contains("Permission denied")
        || msg.contains("os error 13")
        || msg.contains("Operation not permitted")
}

/// Returns `true` if an `rgit_odb_pack::Error` was caused by unwritable ODB permissions.
pub fn is_odb_permission_denied_odb(err: &rgit_odb_pack::Error) -> bool {
    match err {
        rgit_odb_pack::Error::Io(e) => is_permission_denied_io(e),
        rgit_odb_pack::Error::Other(msg) => is_permission_denied_msg(msg),
        _ => false,
    }
}

/// Returns `true` if an `rgit_index_worktree::Error` was caused by unwritable ODB permissions.
pub fn is_odb_permission_denied_idx(err: &rgit_index_worktree::Error) -> bool {
    match err {
        rgit_index_worktree::Error::Io(e) => is_permission_denied_io(e),
        rgit_index_worktree::Error::Other(msg) => is_permission_denied_msg(msg),
        _ => false,
    }
}

/// Formats the repository's object database path for upstream-matching diagnostics
/// (e.g., `.git/objects` when relative to the current working directory).
pub fn display_object_dir(repo: &Repo) -> String {
    let obj_dir = repo.object_dir();
    if let Ok(rel) = obj_dir.strip_prefix(repo.cwd()) {
        let s = rel.to_string_lossy();
        if !s.is_empty() {
            return s.into_owned();
        }
    }
    if let (Ok(canon_obj), Ok(canon_cwd)) = (fs::canonicalize(obj_dir), fs::canonicalize(repo.cwd()))
    {
        if let Ok(rel) = canon_obj.strip_prefix(&canon_cwd) {
            let s = rel.to_string_lossy();
            if !s.is_empty() {
                return s.into_owned();
            }
        }
    }
    obj_dir.to_string_lossy().into_owned()
}

/// Prints Git's standard unwritable-ODB permission diagnostic line to stderr.
pub fn emit_odb_permission_denied(repo: &Repo) {
    eprintln!(
        "error: insufficient permission for adding an object to repository database {}",
        display_object_dir(repo)
    );
}

// ---------------------------------------------------------------------------
// Beyond-symlink path guard (`t0055`)
// ---------------------------------------------------------------------------

/// Returns `true` if any proper ancestor directory component of `rel` inside `work_tree`
/// is a symbolic link (`lstat`), or if `rel` ends with `/` and its final component is a symlink.
///
/// A symlink at the final component itself without a trailing slash (e.g., staging symlink `c`)
/// returns `false`; traversing beyond a symlink (e.g., `c/d`, `c/sub/d`, or `c/`) returns `true`.
pub fn has_symlink_leading_path(work_tree: &Path, rel: &[u8]) -> bool {
    let trailing_slash = rel.ends_with(b"/");
    let parts: Vec<&[u8]> = rel.split(|&b| b == b'/').filter(|p| !p.is_empty()).collect();
    let check_count = if trailing_slash {
        parts.len()
    } else {
        parts.len().saturating_sub(1)
    };
    if check_count == 0 {
        return false;
    }
    let mut cur = work_tree.to_path_buf();
    for comp in &parts[..check_count] {
        cur.push(OsStr::from_bytes(comp));
        match fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => return true,
            _ => {}
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Case-insensitive filesystem helpers (`t0050`)
// ---------------------------------------------------------------------------

/// Returns `true` if `core.ignorecase` is configured to true.
pub fn core_ignorecase(config: &Config) -> bool {
    config
        .get_bool("core.ignorecase")
        .and_then(|r| r.ok())
        .unwrap_or(false)
}

/// Canonicalizes leading directory components of `rel` on a case-insensitive filesystem
/// (`core.ignorecase = true`) against existing directory prefixes in `index` (and actual
/// on-disk directory entry names when not yet in `index`).
///
/// Matches upstream Git 2.39.5 (`dir.c`): directory prefixes are canonicalized to the
/// existing tracked/on-disk case (e.g., `dir1/DIR2/b` -> `dir1/dir2/b` when `dir1/dir2/a`
/// is in the index), while the final file basename is left untouched.
pub fn canonicalize_dir_case_for_index(work_tree: &Path, index: &Index, rel: &Path) -> PathBuf {
    let raw = rel.as_os_str().as_bytes();
    if raw.is_empty() {
        return rel.to_path_buf();
    }
    let comps: Vec<&[u8]> = raw.split(|&b| b == b'/').filter(|c| !c.is_empty()).collect();
    if comps.is_empty() {
        return rel.to_path_buf();
    }
    // Check if the path itself is an existing directory on disk; if so canonicalize all
    // components, otherwise canonicalize only the leading directory components (`0..len-1`).
    let mut probe_fs = work_tree.to_path_buf();
    for c in &comps {
        probe_fs.push(OsStr::from_bytes(c));
    }
    let is_dir_arg = fs::symlink_metadata(&probe_fs)
        .map(|m| m.is_dir())
        .unwrap_or(false);
    let dir_comp_count = if is_dir_arg {
        comps.len()
    } else {
        comps.len().saturating_sub(1)
    };
    if dir_comp_count == 0 {
        return rel.to_path_buf();
    }

    // Index existing directory prefixes (lowercased -> canonical prefix bytes).
    let mut idx_dirs: HashMap<Vec<u8>, Vec<u8>> = HashMap::new();
    for e in index.entries() {
        let p = e.path();
        for (pos, &b) in p.iter().enumerate() {
            if b == b'/' {
                let dir_prefix = &p[..pos];
                let key = dir_prefix.to_ascii_lowercase();
                idx_dirs.entry(key).or_insert_with(|| dir_prefix.to_vec());
            }
        }
    }

    let mut resolved_parts: Vec<Vec<u8>> = Vec::with_capacity(comps.len());
    let mut cur_fs = work_tree.to_path_buf();
    let mut cur_rel_lower = Vec::new();
    for (idx_i, &comp) in comps.iter().enumerate() {
        if idx_i < dir_comp_count {
            if !cur_rel_lower.is_empty() {
                cur_rel_lower.push(b'/');
            }
            cur_rel_lower.extend_from_slice(&comp.to_ascii_lowercase());
            if let Some(canon_prefix) = idx_dirs.get(&cur_rel_lower) {
                let seg = canon_prefix
                    .rsplit(|&b| b == b'/')
                    .next()
                    .unwrap_or(comp);
                resolved_parts.push(seg.to_vec());
                cur_fs.push(OsStr::from_bytes(seg));
                continue;
            }
            // Fallback: check actual directory entry name on disk.
            let mut matched_seg: Option<Vec<u8>> = None;
            if let Ok(rd) = fs::read_dir(&cur_fs) {
                for ent in rd.flatten() {
                    let name = ent.file_name();
                    let nb = name.as_os_str().as_bytes();
                    if nb.eq_ignore_ascii_case(comp) {
                        matched_seg = Some(nb.to_vec());
                        break;
                    }
                }
            }
            let chosen = matched_seg.unwrap_or_else(|| comp.to_vec());
            cur_fs.push(OsStr::from_bytes(&chosen));
            resolved_parts.push(chosen);
        } else {
            resolved_parts.push(comp.to_vec());
        }
    }

    let mut joined = Vec::new();
    for (k, part) in resolved_parts.iter().enumerate() {
        if k > 0 {
            joined.push(b'/');
        }
        joined.extend_from_slice(part);
    }
    PathBuf::from(OsStr::from_bytes(&joined))
}

fn flatten_tree_paths_recursive(
    odb: &Odb,
    tree_oid: &ObjectId,
    prefix: &[u8],
    out: &mut BTreeSet<Vec<u8>>,
) -> Result<(), CliError> {
    let Some(obj) = odb.read(tree_oid)? else {
        return Ok(());
    };
    let tree = Tree::parse(obj.data())?;
    for entry in tree.entries() {
        let mut path = Vec::with_capacity(prefix.len() + 1 + entry.name().len());
        if !prefix.is_empty() {
            path.extend_from_slice(prefix);
            path.push(b'/');
        }
        path.extend_from_slice(entry.name());
        if entry.mode() == FileMode::Tree {
            flatten_tree_paths_recursive(odb, entry.id(), &path, out)?;
        } else {
            out.insert(path);
        }
    }
    Ok(())
}

fn flatten_tree_leaves_recursive(
    odb: &Odb,
    tree_oid: &ObjectId,
    prefix: &[u8],
    out: &mut HashMap<Vec<u8>, (u32, ObjectId)>,
) -> Result<(), CliError> {
    let Some(obj) = odb.read(tree_oid)? else {
        return Ok(());
    };
    let tree = Tree::parse(obj.data())?;
    for entry in tree.entries() {
        let mut path = Vec::with_capacity(prefix.len() + 1 + entry.name().len());
        if !prefix.is_empty() {
            path.extend_from_slice(prefix);
            path.push(b'/');
        }
        path.extend_from_slice(entry.name());
        if entry.mode() == FileMode::Tree {
            flatten_tree_leaves_recursive(odb, entry.id(), &path, out)?;
        } else {
            out.insert(path, (entry.mode().to_octal(), *entry.id()));
        }
    }
    Ok(())
}

fn dir_has_unremoved_unignored_files_icase(
    work_tree: &Path,
    dir_rel: &[u8],
    removed_lower: &HashSet<Vec<u8>>,
    ignore: &IgnoreStack,
) -> bool {
    let mut stack = vec![dir_rel.to_vec()];
    while let Some(rel) = stack.pop() {
        let fs_dir = work_tree.join(OsStr::from_bytes(&rel));
        let Ok(rd) = fs::read_dir(&fs_dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let name = ent.file_name();
            let nb = name.as_os_str().as_bytes();
            if nb == b".git" {
                continue;
            }
            let mut child_rel = Vec::with_capacity(rel.len() + 1 + nb.len());
            if !rel.is_empty() {
                child_rel.extend_from_slice(&rel);
                child_rel.push(b'/');
            }
            child_rel.extend_from_slice(nb);
            let Ok(meta) = fs::symlink_metadata(ent.path()) else {
                continue;
            };
            if meta.is_dir() && !meta.file_type().is_symlink() {
                stack.push(child_rel);
            } else if !removed_lower.contains(&child_rel.to_ascii_lowercase())
                && !ignore.is_ignored(&child_rel, false)
            {
                return true;
            }
        }
    }
    false
}

/// On case-insensitive filesystems (`core.ignorecase = true`), resolves case-only rename
/// (`camelcase` -> `CamelCase`) and case-colliding directory/file transitions
/// (`gitweb/subdir/file` <-> `Gitweb`) safely before calling `rgit_index_worktree::checkout_tree`.
///
/// Only touches tracked entries that are being removed in `new_tree` and collide ASCII
/// case-insensitively with a path or directory prefix being added in `new_tree`, after
/// verifying the colliding files are clean and no unignored untracked files would be lost.
pub fn prepare_case_insensitive_tree_switch(
    repo: &Repo,
    index: &Index,
    old_tree: Option<&ObjectId>,
    new_tree: &ObjectId,
    force: bool,
) -> Result<(), CliError> {
    if !core_ignorecase(repo.config()) || index.entries().is_empty() {
        return Ok(());
    }
    let Ok(work_tree) = repo.work_tree() else {
        return Ok(());
    };

    let mut new_paths = BTreeSet::new();
    flatten_tree_paths_recursive(repo.odb(), new_tree, b"", &mut new_paths)?;

    let mut new_leaves_lower: HashSet<Vec<u8>> = HashSet::new();
    let mut new_dirs_lower: HashSet<Vec<u8>> = HashSet::new();
    for p in &new_paths {
        let low = p.to_ascii_lowercase();
        for (pos, &b) in low.iter().enumerate() {
            if b == b'/' {
                new_dirs_lower.insert(low[..pos].to_vec());
            }
        }
        new_leaves_lower.insert(low);
    }

    // Collect stage-0 entries present in `index` that are absent (exact match) from `new_paths`
    // and collide ASCII case-insensitively with either a leaf or directory prefix in `new_paths`.
    let mut colliding_removed: Vec<Vec<u8>> = Vec::new();
    let mut colliding_dirs_to_check: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut removed_lower: HashSet<Vec<u8>> = HashSet::new();

    for e in index.entries() {
        if e.stage() != 0 {
            continue;
        }
        let p = e.path();
        if new_paths.contains(p) {
            continue;
        }
        let low = p.to_ascii_lowercase();
        removed_lower.insert(low.clone());

        let mut collides = new_leaves_lower.contains(&low) || new_dirs_lower.contains(&low);
        if !collides {
            for (pos, &b) in low.iter().enumerate() {
                if b == b'/' && new_leaves_lower.contains(&low[..pos]) {
                    collides = true;
                    colliding_dirs_to_check.insert(p[..pos].to_vec());
                    break;
                }
            }
        }
        if collides {
            colliding_removed.push(p.to_vec());
        }
    }

    if colliding_removed.is_empty() {
        return Ok(());
    }

    if !force {
        let old_leaves = if let Some(ot) = old_tree {
            let mut m = HashMap::new();
            flatten_tree_leaves_recursive(repo.odb(), ot, b"", &mut m)?;
            Some(m)
        } else {
            None
        };
        for rel in &colliding_removed {
            if let Some(oe) = index.get(rel, 0) {
                if let Some(ref om) = old_leaves {
                    if om.get(rel).copied() != Some((oe.mode(), *oe.id())) {
                        return Err(CliError::fatal(format!(
                            "local changes to '{}' would be overwritten by checkout",
                            String::from_utf8_lossy(rel)
                        )));
                    }
                }
                let fs_path = work_tree.join(OsStr::from_bytes(rel));
                if let Ok(meta) = fs::symlink_metadata(&fs_path) {
                    let is_dirty = if meta.file_type().is_symlink() {
                        if !oe.is_symlink() {
                            true
                        } else {
                            let st = StatData::from_metadata(&meta);
                            let stat_matches = !oe.stat().is_zero()
                                && oe.stat().matches(&st)
                                && !index.is_entry_racy(oe);
                            if stat_matches {
                                false
                            } else {
                                fs::read_link(&fs_path)
                                    .map(|t| {
                                        hash_object(ObjectKind::Blob, t.as_os_str().as_bytes())
                                            != *oe.id()
                                    })
                                    .unwrap_or(true)
                            }
                        }
                    } else if meta.is_file() {
                        if oe.is_symlink() || oe.is_gitlink() {
                            true
                        } else {
                            let st = StatData::from_metadata(&meta);
                            let stat_matches = !oe.stat().is_zero()
                                && oe.stat().matches(&st)
                                && !index.is_entry_racy(oe);
                            if stat_matches {
                                false
                            } else {
                                fs::read(&fs_path)
                                    .map(|bytes| {
                                        hash_object(ObjectKind::Blob, &bytes) != *oe.id()
                                    })
                                    .unwrap_or(true)
                            }
                        }
                    } else if meta.is_dir() {
                        !oe.is_gitlink()
                    } else {
                        true
                    };
                    if is_dirty {
                        return Err(CliError::fatal(format!(
                            "local changes to '{}' would be overwritten by checkout",
                            String::from_utf8_lossy(rel)
                        )));
                    }
                }
            }
        }
        if !colliding_dirs_to_check.is_empty() {
            let ignore = IgnoreStack::load_repo_defaults(repo.paths(), repo.config())?;
            for dir_rel in &colliding_dirs_to_check {
                if dir_has_unremoved_unignored_files_icase(
                    work_tree,
                    dir_rel,
                    &removed_lower,
                    &ignore,
                ) {
                    return Err(CliError::fatal(format!(
                        "untracked working tree directory '{}' would be overwritten by checkout",
                        String::from_utf8_lossy(dir_rel)
                    )));
                }
            }
        }
    }

    // Safe to remove colliding tracked files and prune now-empty parent directories.
    colliding_removed.sort_by(|a, b| {
        let da = a.iter().filter(|&&x| x == b'/').count();
        let db = b.iter().filter(|&&x| x == b'/').count();
        db.cmp(&da).then_with(|| a.cmp(b))
    });
    for rel in &colliding_removed {
        let fs_path = work_tree.join(OsStr::from_bytes(rel));
        if let Ok(meta) = fs::symlink_metadata(&fs_path) {
            if meta.is_dir() && !meta.file_type().is_symlink() {
                let _ = fs::remove_dir(&fs_path);
            } else {
                let _ = fs::remove_file(&fs_path);
            }
            let mut cur = fs_path.parent();
            while let Some(dir) = cur {
                if dir == work_tree || !dir.starts_with(work_tree) {
                    break;
                }
                if fs::remove_dir(dir).is_err() {
                    break;
                }
                cur = dir.parent();
            }
        }
    }

    Ok(())
}

/// Checks whether any stage-0 `--assume-unchanged` index entry whose path is modified or removed
/// by `new_tree` has uncommitted local changes on disk, and refuses checkout just like upstream
/// Git's `verify_uptodate_1` (`t2106`).
fn check_assume_unchanged_overwrite(
    repo: &Repo,
    index: &Index,
    new_tree: &ObjectId,
) -> Result<(), CliError> {
    let candidates: Vec<&rgit_index_worktree::IndexEntry> = index
        .entries()
        .iter()
        .filter(|e| {
            e.stage() == 0 && e.flags().assume_unchanged() && !e.flags().skip_worktree()
        })
        .collect();
    if candidates.is_empty() {
        return Ok(());
    }
    let work_tree = match repo.work_tree() {
        Ok(wt) => wt,
        Err(_) => return Ok(()),
    };
    let mut new_entries = HashMap::new();
    flatten_tree_leaves_recursive(repo.odb(), new_tree, b"", &mut new_entries)?;
    let file_mode = repo
        .config()
        .get_bool("core.filemode")
        .and_then(|r| r.ok())
        .unwrap_or(true);
    let mut dirty = Vec::new();
    for entry in candidates {
        let rel = entry.path();
        if let Some(&(new_mode, new_oid)) = new_entries.get(rel) {
            if new_mode == entry.mode() && new_oid == *entry.id() {
                continue;
            }
        }
        let fs_path = work_tree.join(OsStr::from_bytes(rel));
        let Ok(meta) = fs::symlink_metadata(&fs_path) else {
            continue;
        };
        let is_dirty = if meta.file_type().is_symlink() {
            if entry.mode() != 0o120000 {
                true
            } else {
                fs::read_link(&fs_path)
                    .map(|t| hash_object(ObjectKind::Blob, t.as_os_str().as_bytes()) != *entry.id())
                    .unwrap_or(true)
            }
        } else if meta.is_file() {
            let mut disk_mode = if (meta.permissions().mode() & 0o111) != 0 {
                0o100755u32
            } else {
                0o100644u32
            };
            if !file_mode && (entry.mode() & 0o170000) == 0o100000 {
                disk_mode = entry.mode();
            }
            if disk_mode != entry.mode() {
                true
            } else {
                fs::read(&fs_path)
                    .map(|bytes| hash_object(ObjectKind::Blob, &bytes) != *entry.id())
                    .unwrap_or(true)
            }
        } else if meta.is_dir() {
            !entry.is_gitlink()
        } else {
            true
        };
        if is_dirty {
            dirty.push(String::from_utf8_lossy(rel).into_owned());
        }
    }
    if !dirty.is_empty() {
        eprintln!("error: Your local changes to the following files would be overwritten by checkout:");
        for p in &dirty {
            eprintln!("\t{}", p);
        }
        eprintln!("Please commit your changes or stash them before you switch branches.");
        eprintln!("Aborting");
        return Err(CliError::silent(1));
    }
    Ok(())
}

/// Prevents `checkout_tree` from following symbolic links in leading directory components when
/// removing entries absent in `new_tree` (e.g. `t2021.7`: `mv dir untracked && ln -s untracked dir && git checkout -f HEAD~`).
fn protect_symlink_leading_paths_for_checkout(
    repo: &Repo,
    index: &mut Index,
    new_tree: &ObjectId,
    force: bool,
) -> Result<(), CliError> {
    let Ok(wt) = repo.work_tree() else {
        return Ok(());
    };
    // Fast check: inspect each unique parent directory of nested index entries once.
    let mut checked_dirs: HashSet<&[u8]> = HashSet::new();
    let mut has_any_symlink_parent = false;
    for entry in index.entries() {
        let p = entry.path();
        if let Some(slash) = p.iter().rposition(|&b| b == b'/') {
            let parent = &p[..slash];
            if checked_dirs.insert(parent) && has_symlink_leading_path(wt, p) {
                has_any_symlink_parent = true;
                break;
            }
        }
    }
    if !has_any_symlink_parent {
        return Ok(());
    }

    let target_tree_id = peel_to_tree(repo.odb(), new_tree)?;
    let target_map = crate::cmd::worktree::flatten_tree(repo.odb(), &target_tree_id)?;

    // For index entries absent from `new_tree` whose leading path traverses a symlink on disk,
    // drop them from the index before `checkout_tree` runs so `checkout_tree` does not follow
    // the symlink and unlink files inside the symlink target directory.
    let mut drop_from_index: Vec<Vec<u8>> = Vec::new();
    for entry in index.entries() {
        let rel = entry.path();
        if !target_map.contains_key(rel) && has_symlink_leading_path(wt, rel) {
            drop_from_index.push(rel.to_vec());
        }
    }
    for rel in drop_from_index {
        index.remove(&rel, None);
    }

    // Under `--force`, if `new_tree` materializes a path beneath an obstructing symlink,
    // unlink the symlink itself (never following it) before checkout writes the directory.
    if force {
        for rel in target_map.keys() {
            if has_symlink_leading_path(wt, rel) {
                let parts: Vec<&[u8]> = rel.split(|&b| b == b'/').filter(|p| !p.is_empty()).collect();
                let mut cur = wt.to_path_buf();
                for comp in parts.iter().take(parts.len().saturating_sub(1)) {
                    cur.push(OsStr::from_bytes(comp));
                    if let Ok(meta) = fs::symlink_metadata(&cur) {
                        if meta.file_type().is_symlink() {
                            let _ = fs::remove_file(&cur);
                            break;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Case-insensitive-aware wrapper around `rgit_index_worktree::checkout_tree`.
///
/// Partial clones deliberately omit blobs, so the target tree cannot be materialized until
/// those blobs are fetched. Before any preflight/checkout work, [`prefetch_commit_tree_blobs`]
/// resolves `new_tree` to its **immediate** tree (peeling commits/tags) and fetches exactly the
/// blobs reachable from that tree that are missing locally. Commit parents are never visited,
/// so checking out a commit fetches only the worktree it materializes, not its history.
/// Repositories without a promisor remote stop after the cheap config discovery and do no
/// object reads or network work, keeping ordinary checkouts on the zero-redundant-read path.
pub fn checkout_tree_case_aware(
    repo: &Repo,
    index: &mut Index,
    old_tree: Option<&ObjectId>,
    new_tree: &ObjectId,
    opts: &CheckoutTreeOptions,
) -> Result<CheckoutTreeReport, CliError> {
    prefetch_commit_tree_blobs(repo, &[*new_tree])?;
    if !opts.force {
        check_assume_unchanged_overwrite(repo, index, new_tree)?;
    }
    protect_symlink_leading_paths_for_checkout(repo, index, new_tree, opts.force)?;
    prepare_case_insensitive_tree_switch(repo, index, old_tree, new_tree, opts.force)?;
    if !opts.force && config_has_clean_filter(repo.config()) {
        prepare_index_for_clean_filter_checkout(repo, index)?;
    }
    let report =
        checkout_tree(repo.paths(), repo.odb(), index, old_tree, new_tree, opts)
            .map_err(CliError::from)?;
    if config_has_filter_drivers(repo.config()) {
        apply_smudge_filters_to_worktree(repo, index, new_tree, opts.force)?;
    }
    Ok(report)
}

/// Resolves each tip to its **immediate** tree object, peeling one tag layer if needed.
///
/// Commits contribute only their own root tree; their parents are never visited, so callers
/// such as rebase can prefetch the merge base without pulling in unrelated upstream history.
/// Missing tips are skipped so a partially available object store cannot abort the walk.
fn collect_immediate_tree_roots(
    repo: &Repo,
    tips: &[ObjectId],
) -> Result<Vec<ObjectId>, CliError> {
    let mut tree_roots: Vec<ObjectId> = Vec::new();
    for &oid in tips {
        let Some(obj) = repo.odb().read(&oid)? else {
            continue;
        };
        match obj.kind() {
            ObjectKind::Commit => {
                tree_roots.push(*Commit::parse(obj.data())?.tree());
            }
            ObjectKind::Tree => tree_roots.push(oid),
            ObjectKind::Tag => {
                // Peel one tag layer; a tag-of-tag is unusual but harmless to follow once.
                if let Ok(tag) = rgit_object::Tag::parse(obj.data()) {
                    if let Ok(Some(target)) = repo.odb().read(tag.object()) {
                        match target.kind() {
                            ObjectKind::Tree => tree_roots.push(*tag.object()),
                            ObjectKind::Commit => {
                                tree_roots.push(*Commit::parse(target.data())?.tree());
                            }
                            ObjectKind::Tag | ObjectKind::Blob => {}
                        }
                    }
                }
            }
            ObjectKind::Blob => {}
        }
    }
    tree_roots.sort();
    tree_roots.dedup();
    Ok(tree_roots)
}

/// Prefetches the blobs needed to check out commit/tree tips in a partial clone.
///
/// `commits` may name commits, trees, or annotated tags. Only each tip's immediate tree is
/// walked, never its parents, so the merge base can be fetched without pulling in unrelated
/// upstream history. The promisor guard runs before any tip object is read, so ordinary
/// repositories without a promisor remote perform only a config lookup. Returns `true` only
/// when a fetch actually occurred.
pub fn prefetch_commit_tree_blobs(
    repo: &Repo,
    commits: &[ObjectId],
) -> Result<bool, CliError> {
    if commits.is_empty() || discover_repo_promisor(repo.paths())?.is_none() {
        return Ok(false);
    }
    let tree_roots = collect_immediate_tree_roots(repo, commits)?;
    prefetch_tree_blobs_known_promisor(repo, &tree_roots)
}

/// Fetches missing blobs reachable from the supplied tree roots in a partial clone.
///
/// The promisor remote is discovered through the shared
/// [`rgit_transport::discover_repo_promisor`] helper, and the exact missing set is fetched in
/// one batch through [`rgit_transport::lazy_fetch_objects`] (client `GIT_NO_LAZY_FETCH`
/// policy). Without a promisor remote this returns `false` before any object read or network
/// work, so ordinary repositories pay only one config lookup.
pub fn prefetch_tree_blobs(repo: &Repo, tree_roots: &[ObjectId]) -> Result<bool, CliError> {
    if tree_roots.is_empty() || discover_repo_promisor(repo.paths())?.is_none() {
        return Ok(false);
    }
    prefetch_tree_blobs_known_promisor(repo, tree_roots)
}

/// Shared fetch tail used after the promisor remote is known to exist.
fn prefetch_tree_blobs_known_promisor(
    repo: &Repo,
    tree_roots: &[ObjectId],
) -> Result<bool, CliError> {
    if tree_roots.is_empty() {
        return Ok(false);
    }
    let missing = collect_missing_blobs(repo.odb(), tree_roots, None)?;
    if missing.is_empty() {
        return Ok(false);
    }
    lazy_fetch_objects(repo.paths(), repo.odb(), &missing)?;
    Ok(true)
}

// ---------------------------------------------------------------------------
// Shared repository permission adjustment (`t1301`)
// ---------------------------------------------------------------------------

/// Parsed `core.sharedRepository` / `git init --shared=<value>` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedRepository {
    /// `false`, `umask`, `0`, or unset — honor process umask without modification.
    Umask,
    /// `true`, `group`, `1` — additive `0o660` (preserves bits preset by umask).
    Group,
    /// `all`, `world`, `everybody`, `2` — additive `0o664`.
    All,
    /// Explicit octal permission `0xxx` (owner `0o600` required) — forced mode.
    Forced(u32),
}

/// Parses a `core.sharedRepository` / `--shared` value matching upstream Git's `git_config_perm`.
pub fn parse_shared_repository(val: &str) -> Result<SharedRepository, CliError> {
    match val.trim().to_ascii_lowercase().as_str() {
        "false" | "umask" | "0" => Ok(SharedRepository::Umask),
        "true" | "group" | "1" => Ok(SharedRepository::Group),
        "all" | "world" | "everybody" | "2" => Ok(SharedRepository::All),
        other => {
            if let Some(oct) = other.strip_prefix('0') {
                if !oct.is_empty() && oct.bytes().all(|b| (b'0'..=b'7').contains(&b)) {
                    let mode = u32::from_str_radix(oct, 8).map_err(|_| {
                        CliError::fatal(format!("bad numeric value for --shared: '{}'", val))
                    })?;
                    if mode & 0o600 != 0o600 {
                        return Err(CliError::fatal(format!(
                            "problem with core.sharedRepository filemode value (0{:o}).\n\
                             The owner of files must always have read and write permissions.",
                            mode
                        )));
                    }
                    return Ok(SharedRepository::Forced(mode & 0o777));
                }
            }
            Err(CliError::fatal(format!(
                "invalid value for --shared: '{}'",
                val
            )))
        }
    }
}

/// Reads `core.sharedRepository` from `config` (defaults to [`SharedRepository::Umask`]).
pub fn shared_repository_from_config(config: &Config) -> SharedRepository {
    match config.get("core.sharedrepository") {
        Some(raw) => parse_shared_repository(&raw).unwrap_or(SharedRepository::Umask),
        None => SharedRepository::Umask,
    }
}

/// Computes the adjusted POSIX mode bits for a file or directory under `shared`, matching
/// upstream Git's `path.c:calc_shared_perm` + `adjust_shared_perm`.
///
/// Returns `None` when `shared == SharedRepository::Umask`.
pub fn calc_shared_perm(cur_mode: u32, is_dir: bool, shared: SharedRepository) -> Option<u32> {
    let (mut tweak, forced) = match shared {
        SharedRepository::Umask => return None,
        SharedRepository::Group => (0o660u32, false),
        SharedRepository::All => (0o664u32, false),
        SharedRepository::Forced(m) => (m & 0o777, true),
    };
    let mut mode = cur_mode & 0o7777;
    if (mode & 0o200) == 0 {
        // Owner write bit is absent (e.g., read-only object or umask 0277): do not grant write bits.
        tweak &= !0o222;
    }
    if (mode & 0o100) != 0 || is_dir {
        // Copy read bits to execute bits for executables and directories.
        tweak |= (tweak & 0o444) >> 2;
    }
    if forced {
        mode = (mode & !0o777) | tweak;
    } else {
        mode |= tweak;
    }
    if is_dir {
        mode |= (mode & 0o444) >> 2;
        mode |= 0o2000;
    }
    Some(mode)
}

/// Adjusts permissions on a single file or directory `path` according to `shared`.
///
/// Fast no-op when `shared == SharedRepository::Umask` or `path` is a symbolic link.
pub fn adjust_shared_perm_with(shared: SharedRepository, path: &Path) -> Result<(), CliError> {
    if shared == SharedRepository::Umask {
        return Ok(());
    }
    let Ok(meta) = fs::symlink_metadata(path) else {
        return Ok(());
    };
    if meta.file_type().is_symlink() {
        return Ok(());
    }
    let is_dir = meta.is_dir();
    let cur = meta.permissions().mode() & 0o7777;
    let Some(target) = calc_shared_perm(cur, is_dir, shared) else {
        return Ok(());
    };
    if target != cur {
        if fs::set_permissions(path, fs::Permissions::from_mode(target)).is_err() && is_dir {
            // Retry without setgid if OS/mount forbids setting S_ISGID.
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(target & !0o2000));
        }
    }
    Ok(())
}

/// Adjusts permissions on `path` according to `config`'s `core.sharedRepository` setting.
pub fn adjust_shared_perm(config: &Config, path: &Path) -> Result<(), CliError> {
    adjust_shared_perm_with(shared_repository_from_config(config), path)
}

/// Recursively adjusts permissions across `root` (and all subdirectories/files) according to `shared`.
///
/// Fast no-op when `shared == SharedRepository::Umask`.
pub fn adjust_shared_perm_tree_with(shared: SharedRepository, root: &Path) -> Result<(), CliError> {
    if shared == SharedRepository::Umask {
        return Ok(());
    }
    adjust_shared_perm_with(shared, root)?;
    if let Ok(entries) = fs::read_dir(root) {
        for entry in entries.flatten() {
            let p = entry.path();
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                adjust_shared_perm_tree_with(shared, &p)?;
            } else {
                adjust_shared_perm_with(shared, &p)?;
            }
        }
    }
    Ok(())
}

/// Recursively adjusts permissions across `root` according to `config`'s `core.sharedRepository`.
pub fn adjust_shared_perm_tree(config: &Config, root: &Path) -> Result<(), CliError> {
    adjust_shared_perm_tree_with(shared_repository_from_config(config), root)
}

/// Adjusts repository metadata permissions when `core.sharedRepository` is configured.
///
/// Zero-syscall no-op for non-shared repositories (`core.sharedRepository` unset/false/umask).
pub fn adjust_shared_perm_repo(repo: &Repo) -> Result<(), CliError> {
    let shared = shared_repository_from_config(repo.config());
    if shared == SharedRepository::Umask {
        return Ok(());
    }
    let gd = repo.paths().git_dir();
    let cd = repo.paths().common_dir();
    let od = repo.object_dir();
    adjust_shared_perm_tree_with(shared, gd)?;
    if cd != gd {
        adjust_shared_perm_tree_with(shared, cd)?;
    }
    if !od.starts_with(gd) && !od.starts_with(cd) {
        adjust_shared_perm_tree_with(shared, od)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// File mtime & object freshening (matching Git's `freshen_file` / `freshen_packed_object`)
// ---------------------------------------------------------------------------

/// Sets the modification time of `path` to `mtime` without using `unsafe`.
///
/// Tries read-only `File::open` + `File::set_modified` first (which works on POSIX/macOS for
/// owned `0o444` loose objects via `futimens`), falling back to briefly clearing the read-only
/// flag if needed and restoring the original permissions afterward.
pub fn set_file_mtime(path: &Path, mtime: SystemTime) -> bool {
    if let Ok(file) = fs::File::open(path) {
        if file.set_modified(mtime).is_ok() {
            return true;
        }
    }
    if let Ok(file) = fs::OpenOptions::new().write(true).open(path) {
        if file.set_modified(mtime).is_ok() {
            return true;
        }
    }
    if let Ok(meta) = fs::metadata(path) {
        let orig = meta.permissions();
        if orig.readonly() {
            let mut writable = orig.clone();
            writable.set_readonly(false);
            if fs::set_permissions(path, writable).is_ok() {
                let ok = fs::OpenOptions::new()
                    .write(true)
                    .open(path)
                    .and_then(|f| f.set_modified(mtime))
                    .is_ok();
                let _ = fs::set_permissions(path, orig);
                return ok;
            }
        }
    }
    false
}

/// Updates `path`'s mtime to `SystemTime::now()`, returning `true` on success.
pub fn freshen_file(path: &Path) -> bool {
    set_file_mtime(path, SystemTime::now())
}

/// Freshens the mtime of an existing local object (in a local packfile or as a local loose file).
///
/// Returns `true` if `oid` was found locally and its containing `.pack` or loose object file
/// was freshened.
pub fn freshen_object(odb: &Odb, oid: &ObjectId) -> bool {
    for pack in odb.packs() {
        if pack.index().offset_of(oid).ok().flatten().is_some()
            && freshen_file(pack.pack_path())
        {
            return true;
        }
    }
    let loose_path = odb.loose().path_for(oid);
    if loose_path.is_file() && freshen_file(&loose_path) {
        return true;
    }
    false
}

/// Writes an object to `odb` and freshens any pre-existing local loose file or containing `.pack`
/// file so concurrent `git gc --prune=<expire>` / `git prune --expire=<expire>` retains it.
///
/// Matches upstream Git's `write_object_file_prepare`: if `oid` already exists in a local pack or
/// loose file and freshening succeeds, returns `oid` without creating a duplicate loose file.
pub fn write_object_and_freshen(
    odb: &Odb,
    kind: ObjectKind,
    data: &[u8],
) -> Result<ObjectId, CliError> {
    let id = hash_object(kind, data);
    if freshen_object(odb, &id) {
        return Ok(id);
    }
    Ok(odb.write(kind, data)?)
}

/// Freshens `root_tree_oid` and every child subtree OID reachable from it in `odb`.
///
/// Used after `Index::write_tree_and_cache` so re-writing an already-existing tree object updates
/// its loose or pack mtime.
pub fn freshen_tree_objects(odb: &Odb, root_tree_oid: &ObjectId) {
    let mut visited: HashSet<ObjectId> = HashSet::new();
    let mut stack = vec![*root_tree_oid];
    while let Some(tree_oid) = stack.pop() {
        if !visited.insert(tree_oid) {
            continue;
        }
        let _ = freshen_object(odb, &tree_oid);
        if let Ok(Some(obj)) = odb.read(&tree_oid) {
            if obj.kind() == ObjectKind::Tree {
                if let Ok(tree) = Tree::parse(obj.data()) {
                    for entry in tree.entries() {
                        if entry.mode() == FileMode::Tree {
                            stack.push(*entry.id());
                        }
                    }
                }
            }
        }
    }
}

/// Loads the repository's default ignore stack (`core.excludesfile` / XDG global ignore +
/// `<common_dir>/info/exclude`), resolving relative `core.excludesfile` paths against the
/// worktree root (or `repo.cwd()` in bare repos) so `-C` and subdirectory invocations
/// always find relative exclude files.
pub fn load_repo_ignore_defaults(repo: &Repo) -> Result<IgnoreStack, CliError> {
    let config = repo.config();
    let mut stack = IgnoreStack::new();
    if let Some(Ok(ic)) = config.get_bool("core.ignorecase") {
        stack.set_ignore_case(ic);
    }

    let global_excludes = if let Some(p) = config.get_path("core.excludesfile") {
        if p.as_os_str().is_empty() {
            None
        } else if p.is_relative() {
            let base = repo.paths().work_tree().unwrap_or_else(|| repo.cwd());
            Some(base.join(p))
        } else {
            Some(p)
        }
    } else if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        Some(PathBuf::from(xdg).join("git/ignore"))
    } else {
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|h| PathBuf::from(h).join(".config/git/ignore"))
    };
    if let Some(p) = global_excludes {
        if p.is_file() {
            stack.add_file(Path::new(""), &p)?;
        }
    }

    let info_exclude = repo.paths().common_dir().join("info/exclude");
    if info_exclude.is_file() {
        stack.add_file(Path::new(""), &info_exclude)?;
    }

    Ok(stack)
}

/// Returns `true` when `dir` contains a `.git` directory or valid gitfile pointing to a
/// **foreign** repository (i.e. NOT equal to `our_git_dir`).
///
/// When `core.worktree` or `--git-dir` points at a repository located inside the worktree
/// (e.g. `git --git-dir=repo/.git add repo` or `git -C repo ls-files -o ..` when `core.worktree`
/// is the parent of `repo`), `repo/.git` is our own `git_dir` and `repo/` must be traversed
/// normally rather than treated as an embedded nested repository (`t2205`).
pub fn is_foreign_nested_git_repo(dir: &Path, our_git_dir: &Path) -> bool {
    let dot_git = dir.join(".git");
    let nested_git_dir = match fs::metadata(&dot_git) {
        Ok(m) if m.is_dir() => dot_git,
        Ok(m) if m.is_file() => match rgit_refs_config::repo::parse_gitfile(&dot_git) {
            Ok(gd) => gd,
            Err(_) => return false,
        },
        _ => return false,
    };
    let canon_nested = fs::canonicalize(&nested_git_dir).unwrap_or(nested_git_dir);
    let canon_ours = fs::canonicalize(our_git_dir).unwrap_or_else(|_| our_git_dir.to_path_buf());
    canon_nested != canon_ours
}

/// Applies Git's CRLF checkin clean filter (`text`, `text=auto`, `crlf`, `eol`, `core.autocrlf`)
/// to `data` for repository-relative `rel_path`.
///
/// Fast-paths immediately with `None` when `data` contains no `\r\n`. Returns `Some(normalized)`
/// only when conversion applies and replaces `\r\n` with `\n`.
pub fn clean_crlf_for_checkin(
    config: &Config,
    attrs: Option<&AttributeStack>,
    rel_path: &[u8],
    data: &[u8],
) -> Option<Vec<u8>> {
    clean_crlf_for_checkin_with_cr_check(config, attrs, rel_path, data, || false)
}

/// Applies Git's CRLF checkin clean filter, invoking `has_cr_in_index` lazily only when
/// automatic conversion (`text=auto`, `crlf=auto`, or `core.autocrlf=true|input`) would
/// otherwise normalize `\r\n` to `\n`.
///
/// Matches upstream Git's `crlf_to_git`: when the existing index blob already contains `\r`,
/// automatic conversion (`text=auto` / `core.autocrlf`) preserves CRLF rather than rewriting it,
/// whereas explicit `text`, `crlf`, or `eol=lf|crlf` always normalizes.
pub fn clean_crlf_for_checkin_with_cr_check<F>(
    config: &Config,
    attrs: Option<&AttributeStack>,
    rel_path: &[u8],
    data: &[u8],
    has_cr_in_index: F,
) -> Option<Vec<u8>>
where
    F: FnOnce() -> bool,
{
    if !data.windows(2).any(|w| w == b"\r\n") {
        return None;
    }

    let text_attr = attrs
        .map(|s| s.get(rel_path, "text"))
        .unwrap_or(AttributeValue::Unspecified);
    let crlf_attr = attrs
        .map(|s| s.get(rel_path, "crlf"))
        .unwrap_or(AttributeValue::Unspecified);
    let eol_attr = attrs
        .map(|s| s.get(rel_path, "eol"))
        .unwrap_or(AttributeValue::Unspecified);

    let is_binary = |buf: &[u8]| buf[..buf.len().min(8000)].contains(&0);

    let should_convert = match (&text_attr, &crlf_attr, &eol_attr) {
        (AttributeValue::Unset, _, _) => false,
        (AttributeValue::Unspecified, AttributeValue::Unset, _) => false,
        (AttributeValue::Set, _, _) | (_, AttributeValue::Set, _) => true,
        (_, _, AttributeValue::Value(v))
            if v.eq_ignore_ascii_case("lf") || v.eq_ignore_ascii_case("crlf") =>
        {
            true
        }
        (AttributeValue::Value(v), _, _) if v.eq_ignore_ascii_case("auto") => {
            !is_binary(data) && !has_cr_in_index()
        }
        (_, AttributeValue::Value(v), _) if v.eq_ignore_ascii_case("auto") => {
            !is_binary(data) && !has_cr_in_index()
        }
        _ => {
            let autocrlf = config.get("core.autocrlf").unwrap_or_default();
            if autocrlf.eq_ignore_ascii_case("true") || autocrlf.eq_ignore_ascii_case("input") {
                !is_binary(data) && !has_cr_in_index()
            } else {
                false
            }
        }
    };

    if !should_convert {
        return None;
    }

    let mut out = Vec::with_capacity(data.len());
    let mut i = 0;
    while i < data.len() {
        if i + 1 < data.len() && data[i] == b'\r' && data[i + 1] == b'\n' {
            out.push(b'\n');
            i += 2;
        } else {
            out.push(data[i]);
            i += 1;
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Pure-Rust clean / smudge filter drivers (`filter.<name>.clean` / `.smudge`)
// ---------------------------------------------------------------------------

fn config_has_filter_kind(config: &Config, suffix: &str) -> bool {
    let suffix_bytes = suffix.as_bytes();
    let min_len = 7 + suffix_bytes.len();
    let mut found_any = false;
    for (_, key, _) in config.entries() {
        let kb = key.as_bytes();
        if kb.len() > min_len
            && kb[..7].eq_ignore_ascii_case(b"filter.")
            && kb[kb.len() - suffix_bytes.len()..].eq_ignore_ascii_case(suffix_bytes)
        {
            found_any = true;
            break;
        }
    }
    if !found_any {
        return false;
    }
    let mut active: HashMap<&str, bool> = HashMap::new();
    for (_, key, val) in config.entries() {
        let kb = key.as_bytes();
        if kb.len() > min_len
            && kb[..7].eq_ignore_ascii_case(b"filter.")
            && kb[kb.len() - suffix_bytes.len()..].eq_ignore_ascii_case(suffix_bytes)
        {
            let driver = &key[7..key.len() - suffix_bytes.len()];
            let is_nonempty = val.as_deref().is_some_and(|s| !s.trim().is_empty());
            active.insert(driver, is_nonempty);
        }
    }
    active.values().any(|&v| v)
}

/// Fast-path check (zero I/O, zero allocations in the common case) for whether any non-empty
/// `filter.<name>.clean` driver is configured.
pub fn config_has_clean_filter(config: &Config) -> bool {
    config_has_filter_kind(config, ".clean")
}

/// Fast-path check (zero I/O, zero allocations in the common case) for whether any non-empty
/// `filter.<name>.smudge` driver is configured.
pub fn config_has_smudge_filter(config: &Config) -> bool {
    config_has_filter_kind(config, ".smudge")
}

/// Fast-path check for whether any `filter.<name>.clean` or `filter.<name>.smudge` driver is
/// configured.
pub fn config_has_filter_drivers(config: &Config) -> bool {
    config_has_clean_filter(config) || config_has_smudge_filter(config)
}

/// Tokenizes a simple shell command string supporting single quotes, double quotes, and
/// backslash escapes (pure Rust, zero subprocesses).
fn tokenize_filter_cmd(cmd: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut chars = cmd.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            ' ' | '\t' | '\r' | '\n' => {
                if in_token {
                    tokens.push(std::mem::take(&mut cur));
                    in_token = false;
                }
            }
            '\'' => {
                in_token = true;
                for sc in chars.by_ref() {
                    if sc == '\'' {
                        break;
                    }
                    cur.push(sc);
                }
            }
            '"' => {
                in_token = true;
                while let Some(dc) = chars.next() {
                    if dc == '"' {
                        break;
                    }
                    if dc == '\\' {
                        if let Some(&next) = chars.peek() {
                            if matches!(next, '"' | '\\' | '$' | '`') {
                                cur.push(chars.next().unwrap());
                                continue;
                            }
                        }
                    }
                    cur.push(dc);
                }
            }
            '\\' => {
                in_token = true;
                if let Some(esc) = chars.next() {
                    cur.push(esc);
                }
            }
            other => {
                in_token = true;
                cur.push(other);
            }
        }
    }
    if in_token {
        tokens.push(cur);
    }
    tokens
}

#[derive(Clone, Debug)]
enum SedAtom {
    Literal(u8),
    Any,
    Class { negated: bool, bitmap: [bool; 256] },
    ZeroOrMore(Box<SedAtom>),
}

#[derive(Clone, Debug)]
struct SedSubCmd {
    anchor_start: bool,
    anchor_end: bool,
    atoms: Vec<SedAtom>,
    replacement: Vec<u8>,
    global: bool,
    ignore_case: bool,
    occurrence: usize,
}

fn compile_sed_pattern(raw: &[u8]) -> (bool, bool, Vec<SedAtom>) {
    let mut pat = raw;
    let mut anchor_start = false;
    let mut anchor_end = false;
    if pat.first() == Some(&b'^') {
        anchor_start = true;
        pat = &pat[1..];
    }
    // Check for unescaped trailing `$`.
    if pat.last() == Some(&b'$') {
        let mut bs = 0usize;
        let mut k = pat.len() - 1;
        while k > 0 && pat[k - 1] == b'\\' {
            bs += 1;
            k -= 1;
        }
        if bs % 2 == 0 {
            anchor_end = true;
            pat = &pat[..pat.len() - 1];
        }
    }
    let mut atoms: Vec<SedAtom> = Vec::new();
    let mut i = 0;
    while i < pat.len() {
        let atom = match pat[i] {
            b'\\' if i + 1 < pat.len() => {
                i += 1;
                let b = match pat[i] {
                    b't' => b'\t',
                    b'r' => b'\r',
                    other => other,
                };
                SedAtom::Literal(b)
            }
            b'.' => SedAtom::Any,
            b'[' => {
                // Parse character class `[...]` (with optional leading `^` negation and `a-z` ranges).
                let start_i = i;
                i += 1;
                let negated = if i < pat.len() && pat[i] == b'^' {
                    i += 1;
                    true
                } else {
                    false
                };
                let mut bitmap = [false; 256];
                let mut first = true;
                let mut closed = false;
                while i < pat.len() {
                    if pat[i] == b']' && !first {
                        closed = true;
                        break;
                    }
                    first = false;
                    let ch = pat[i];
                    if i + 2 < pat.len() && pat[i + 1] == b'-' && pat[i + 2] != b']' {
                        let end = pat[i + 2];
                        if ch <= end {
                            for b in ch..=end {
                                bitmap[b as usize] = true;
                            }
                        }
                        i += 3;
                    } else {
                        bitmap[ch as usize] = true;
                        i += 1;
                    }
                }
                if closed {
                    SedAtom::Class { negated, bitmap }
                } else {
                    i = start_i;
                    SedAtom::Literal(b'[')
                }
            }
            b'*' if !atoms.is_empty() => {
                let prev = atoms.pop().unwrap();
                atoms.push(SedAtom::ZeroOrMore(Box::new(prev)));
                i += 1;
                continue;
            }
            b => SedAtom::Literal(b),
        };
        atoms.push(atom);
        i += 1;
    }
    (anchor_start, anchor_end, atoms)
}

fn sed_atom_matches(atom: &SedAtom, byte: u8, ignore_case: bool) -> bool {
    match atom {
        SedAtom::Any => true,
        SedAtom::Literal(b) => {
            if ignore_case {
                b.eq_ignore_ascii_case(&byte)
            } else {
                *b == byte
            }
        }
        SedAtom::Class { negated, bitmap } => {
            let hit = if ignore_case {
                bitmap[byte.to_ascii_lowercase() as usize]
                    || bitmap[byte.to_ascii_uppercase() as usize]
            } else {
                bitmap[byte as usize]
            };
            if *negated { !hit } else { hit }
        }
        SedAtom::ZeroOrMore(_) => false,
    }
}

fn match_sed_atoms(
    atoms: &[SedAtom],
    line: &[u8],
    pos: usize,
    anchor_end: bool,
    ignore_case: bool,
) -> Option<usize> {
    if atoms.is_empty() {
        return if !anchor_end || pos == line.len() {
            Some(pos)
        } else {
            None
        };
    }
    match &atoms[0] {
        SedAtom::ZeroOrMore(inner) => {
            let mut max_end = pos;
            while max_end < line.len() && sed_atom_matches(inner, line[max_end], ignore_case) {
                max_end += 1;
            }
            for try_pos in (pos..=max_end).rev() {
                if let Some(end) =
                    match_sed_atoms(&atoms[1..], line, try_pos, anchor_end, ignore_case)
                {
                    return Some(end);
                }
            }
            None
        }
        other => {
            if pos < line.len() && sed_atom_matches(other, line[pos], ignore_case) {
                match_sed_atoms(&atoms[1..], line, pos + 1, anchor_end, ignore_case)
            } else {
                None
            }
        }
    }
}

fn expand_sed_replacement(rep: &[u8], matched: &[u8], out: &mut Vec<u8>) {
    let mut i = 0;
    while i < rep.len() {
        if rep[i] == b'\\' && i + 1 < rep.len() {
            i += 1;
            match rep[i] {
                b'n' => out.push(b'\n'),
                b't' => out.push(b'\t'),
                b'r' => out.push(b'\r'),
                other => out.push(other),
            }
        } else if rep[i] == b'&' {
            out.extend_from_slice(matched);
        } else {
            out.push(rep[i]);
        }
        i += 1;
    }
}

fn parse_sed_script(script: &str) -> Option<Vec<SedSubCmd>> {
    let bytes = script.as_bytes();
    let mut cmds = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n' | b';') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] != b's' || i + 1 >= bytes.len() {
            return None;
        }
        i += 1;
        let delim = bytes[i];
        if delim == b'\n' || delim == b'\\' {
            return None;
        }
        i += 1;

        let mut pat = Vec::new();
        let mut found_pat_end = false;
        while i < bytes.len() {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                if bytes[i + 1] == delim {
                    pat.push(delim);
                } else {
                    pat.push(b'\\');
                    pat.push(bytes[i + 1]);
                }
                i += 2;
            } else if bytes[i] == delim {
                found_pat_end = true;
                i += 1;
                break;
            } else {
                pat.push(bytes[i]);
                i += 1;
            }
        }
        if !found_pat_end {
            return None;
        }

        let mut rep = Vec::new();
        let mut found_rep_end = false;
        while i < bytes.len() {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                if bytes[i + 1] == delim {
                    rep.push(delim);
                } else {
                    rep.push(b'\\');
                    rep.push(bytes[i + 1]);
                }
                i += 2;
            } else if bytes[i] == delim {
                found_rep_end = true;
                i += 1;
                break;
            } else {
                rep.push(bytes[i]);
                i += 1;
            }
        }
        if !found_rep_end {
            return None;
        }

        let mut global = false;
        let mut ignore_case = false;
        let mut occurrence = 1usize;
        while i < bytes.len() && !matches!(bytes[i], b';' | b'\n' | b' ' | b'\t') {
            match bytes[i] {
                b'g' => global = true,
                b'i' | b'I' => ignore_case = true,
                b'1'..=b'9' => occurrence = (bytes[i] - b'0') as usize,
                b'p' => {}
                _ => return None,
            }
            i += 1;
        }

        let (anchor_start, anchor_end, atoms) = compile_sed_pattern(&pat);
        cmds.push(SedSubCmd {
            anchor_start,
            anchor_end,
            atoms,
            replacement: rep,
            global,
            ignore_case,
            occurrence,
        });
    }
    if cmds.is_empty() {
        None
    } else {
        Some(cmds)
    }
}

fn apply_sed_sub_line(line: &[u8], cmd: &SedSubCmd) -> Vec<u8> {
    let mut out = Vec::with_capacity(line.len());
    let mut pos = 0usize;
    let mut match_count = 0usize;
    let mut replaced_any = false;

    while pos <= line.len() {
        if cmd.anchor_start && pos > 0 {
            out.extend_from_slice(&line[pos..]);
            break;
        }
        if let Some(end) =
            match_sed_atoms(&cmd.atoms, line, pos, cmd.anchor_end, cmd.ignore_case)
        {
            match_count += 1;
            let should_replace = cmd.global || (!replaced_any && match_count == cmd.occurrence);
            if should_replace {
                expand_sed_replacement(&cmd.replacement, &line[pos..end], &mut out);
                replaced_any = true;
                if !cmd.global || cmd.anchor_start {
                    out.extend_from_slice(&line[end..]);
                    break;
                }
                if end == pos {
                    if pos < line.len() {
                        out.push(line[pos]);
                    }
                    pos += 1;
                } else {
                    pos = end;
                }
                continue;
            }
        }
        if pos < line.len() {
            out.push(line[pos]);
        }
        pos += 1;
    }
    out
}

fn eval_sed_filter(args: &[String], input: &[u8]) -> Option<Vec<u8>> {
    let mut scripts: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "-e" {
            i += 1;
            let sc = args.get(i)?.as_str();
            scripts.push(sc);
        } else if let Some(rest) = arg.strip_prefix("-e") {
            scripts.push(rest);
        } else if matches!(arg, "-E" | "-r") {
            // Accepted for compatibility.
        } else if arg.starts_with('-') {
            return None;
        } else if scripts.is_empty() {
            scripts.push(arg);
        } else {
            return None;
        }
        i += 1;
    }
    if scripts.is_empty() {
        return None;
    }
    let mut cmds = Vec::new();
    for sc in scripts {
        cmds.extend(parse_sed_script(sc)?);
    }

    let mut out = Vec::with_capacity(input.len());
    let mut start = 0usize;
    while start < input.len() {
        let nl_pos = input[start..].iter().position(|&b| b == b'\n');
        let (line, has_nl, next_start) = match nl_pos {
            Some(off) => (&input[start..start + off], true, start + off + 1),
            None => (&input[start..], false, input.len()),
        };
        let mut cur = line.to_vec();
        for cmd in &cmds {
            cur = apply_sed_sub_line(&cur, cmd);
        }
        out.extend_from_slice(&cur);
        if has_nl {
            out.push(b'\n');
        }
        start = next_start;
    }
    Some(out)
}

fn expand_tr_set(spec: &str) -> Vec<u8> {
    let bytes = spec.as_bytes();
    let mut expanded: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        // POSIX character classes `[:name:]`.
        if bytes[i..].starts_with(b"[:") {
            if let Some(rel_end) = bytes[i + 2..].windows(2).position(|w| w == b":]") {
                let class_name = &bytes[i + 2..i + 2 + rel_end];
                let class_bytes: Option<Vec<u8>> = match class_name {
                    b"lower" => Some((b'a'..=b'z').collect()),
                    b"upper" => Some((b'A'..=b'Z').collect()),
                    b"digit" => Some((b'0'..=b'9').collect()),
                    b"alpha" => Some((b'A'..=b'Z').chain(b'a'..=b'z').collect()),
                    b"alnum" => Some(
                        (b'0'..=b'9')
                            .chain(b'A'..=b'Z')
                            .chain(b'a'..=b'z')
                            .collect(),
                    ),
                    b"space" => Some(vec![b' ', b'\t', b'\n', b'\r', 0x0b, 0x0c]),
                    b"blank" => Some(vec![b' ', b'\t']),
                    _ => None,
                };
                if let Some(cb) = class_bytes {
                    expanded.extend(cb);
                    i = i + 2 + rel_end + 2;
                    continue;
                }
            }
        }
        let ch = parse_tr_char(bytes, &mut i);
        if i + 1 < bytes.len() && bytes[i] == b'-' {
            i += 1;
            let end = parse_tr_char(bytes, &mut i);
            if ch <= end {
                for b in ch..=end {
                    expanded.push(b);
                }
            } else {
                expanded.push(ch);
                expanded.push(b'-');
                expanded.push(end);
            }
        } else {
            expanded.push(ch);
        }
    }
    expanded
}

fn parse_tr_char(bytes: &[u8], i: &mut usize) -> u8 {
    if bytes[*i] == b'\\' && *i + 1 < bytes.len() {
        *i += 1;
        let b = bytes[*i];
        if (b'0'..=b'7').contains(&b) {
            let mut val: u16 = (b - b'0') as u16;
            *i += 1;
            for _ in 0..2 {
                if *i < bytes.len() && (b'0'..=b'7').contains(&bytes[*i]) {
                    val = val * 8 + (bytes[*i] - b'0') as u16;
                    *i += 1;
                } else {
                    break;
                }
            }
            return (val & 0xff) as u8;
        }
        *i += 1;
        match b {
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            b'a' => 0x07,
            b'b' => 0x08,
            b'f' => 0x0c,
            b'v' => 0x0b,
            other => other,
        }
    } else {
        let b = bytes[*i];
        *i += 1;
        b
    }
}

fn eval_tr_filter(args: &[String], input: &[u8]) -> Option<Vec<u8>> {
    let mut delete_mode = false;
    let mut squeeze_mode = false;
    let mut sets: Vec<&str> = Vec::new();
    for arg in args {
        if sets.is_empty() && arg.starts_with('-') && arg.len() > 1 {
            for ch in arg[1..].chars() {
                match ch {
                    'd' => delete_mode = true,
                    's' => squeeze_mode = true,
                    _ => return None,
                }
            }
        } else {
            sets.push(arg.as_str());
        }
    }
    if delete_mode {
        let set1 = expand_tr_set(sets.first()?);
        let mut del = [false; 256];
        for b in set1 {
            del[b as usize] = true;
        }
        let squeeze_set = if squeeze_mode {
            let mut sq = [false; 256];
            if let Some(s2) = sets.get(1) {
                for b in expand_tr_set(s2) {
                    sq[b as usize] = true;
                }
            }
            Some(sq)
        } else {
            None
        };
        let mut out = Vec::with_capacity(input.len());
        for &b in input {
            if del[b as usize] {
                continue;
            }
            if let Some(ref sq) = squeeze_set {
                if sq[b as usize] && out.last() == Some(&b) {
                    continue;
                }
            }
            out.push(b);
        }
        return Some(out);
    }

    if sets.len() == 1 && squeeze_mode {
        let mut sq = [false; 256];
        for b in expand_tr_set(sets[0]) {
            sq[b as usize] = true;
        }
        let mut out = Vec::with_capacity(input.len());
        for &b in input {
            if sq[b as usize] && out.last() == Some(&b) {
                continue;
            }
            out.push(b);
        }
        return Some(out);
    }

    if sets.len() != 2 {
        return None;
    }
    let set1 = expand_tr_set(sets[0]);
    let set2 = expand_tr_set(sets[1]);
    if set2.is_empty() {
        return None;
    }
    let mut table: [u8; 256] = std::array::from_fn(|idx| idx as u8);
    let last2 = *set2.last().unwrap();
    for (idx, &b1) in set1.iter().enumerate() {
        let b2 = set2.get(idx).copied().unwrap_or(last2);
        table[b1 as usize] = b2;
    }
    let mut sq = [false; 256];
    if squeeze_mode {
        for &b in &set2 {
            sq[b as usize] = true;
        }
    }
    let mut out = Vec::with_capacity(input.len());
    for &b in input {
        let mapped = table[b as usize];
        if squeeze_mode && sq[mapped as usize] && out.last() == Some(&mapped) {
            continue;
        }
        out.push(mapped);
    }
    Some(out)
}

/// Evaluates a pure-Rust Git clean/smudge filter command (`cat`, `sed [-e] 's<d><pat><d><rep><d>[g]'`,
/// `tr`) on `input` without spawning any subprocess.
///
/// Returns `None` when `cmd` is empty or unrecognized.
pub fn eval_filter_command(cmd: &str, input: &[u8]) -> Option<Vec<u8>> {
    let tokens = tokenize_filter_cmd(cmd);
    let prog = tokens.first()?.as_str();
    let base = prog.rsplit('/').next().unwrap_or(prog);
    let args = &tokens[1..];
    match base {
        "cat" => {
            if args.is_empty() || (args.len() == 1 && args[0] == "-") {
                Some(input.to_vec())
            } else {
                None
            }
        }
        "sed" => eval_sed_filter(args, input),
        "tr" => eval_tr_filter(args, input),
        _ => None,
    }
}

/// Resolves the configured command for `filter.<driver>.<kind>` when `attrs` assigns
/// `filter=<driver>` to `rel_path`. Returns `None` for a missing, non-value or empty command.
fn resolve_filter_command(
    config: &Config,
    attrs: Option<&AttributeStack>,
    rel_path: &[u8],
    kind: &str,
) -> Option<String> {
    let AttributeValue::Value(driver) = attrs?.get(rel_path, "filter") else {
        return None;
    };
    let cmd = config.get(&format!("filter.{}.{}", driver, kind))?;
    if cmd.trim().is_empty() {
        return None;
    }
    Some(cmd)
}

/// Applies the configured `filter.<driver>.clean` command for `rel_path` if `attrs` assigns
/// `filter=<driver>` and a pure-Rust driver command is configured.
///
/// Zero-I/O fast path: returns `None` immediately when no `filter.*.clean` is configured.
pub fn apply_clean_filter(
    config: &Config,
    attrs: Option<&AttributeStack>,
    rel_path: &[u8],
    data: &[u8],
) -> Option<Vec<u8>> {
    if !config_has_clean_filter(config) {
        return None;
    }
    let cmd = resolve_filter_command(config, attrs, rel_path, "clean")?;
    eval_filter_command(&cmd, data)
}

/// Applies the configured `filter.<driver>.smudge` command for `rel_path` if `attrs` assigns
/// `filter=<driver>` and a pure-Rust driver command is configured.
///
/// Zero-I/O fast path: returns `None` immediately when no `filter.*.smudge` is configured.
pub fn apply_smudge_filter(
    config: &Config,
    attrs: Option<&AttributeStack>,
    rel_path: &[u8],
    data: &[u8],
) -> Option<Vec<u8>> {
    if !config_has_smudge_filter(config) {
        return None;
    }
    let cmd = resolve_filter_command(config, attrs, rel_path, "smudge")?;
    eval_filter_command(&cmd, data)
}

/// Repository-aware variant of [`apply_clean_filter`] that also runs arbitrary configured
/// commands through the [`crate::cmd::exec::run_filter_command`] subprocess facade.
///
/// The pure-Rust `cat`/`sed`/`tr` fast path is tried first; only commands outside that set
/// spawn a process. The `config_has_clean_filter` guard keeps the no-filter case at zero I/O
/// and zero spawns, which is what preserves the clean-`status` invariant.
pub fn apply_clean_filter_repo(
    repo: &Repo,
    attrs: Option<&AttributeStack>,
    rel_path: &[u8],
    data: &[u8],
) -> Option<Vec<u8>> {
    if !config_has_clean_filter(repo.config()) {
        return None;
    }
    let cmd = resolve_filter_command(repo.config(), attrs, rel_path, "clean")?;
    eval_filter_command(&cmd, data)
        .or_else(|| crate::cmd::exec::run_filter_command(repo, &cmd, data))
}

/// Repository-aware variant of [`apply_smudge_filter`] that also runs arbitrary configured
/// commands through the [`crate::cmd::exec::run_filter_command`] subprocess facade.
///
/// The pure-Rust `cat`/`sed`/`tr` fast path is tried first; only commands outside that set
/// spawn a process. The `config_has_smudge_filter` guard keeps the no-filter case at zero I/O
/// and zero spawns.
pub fn apply_smudge_filter_repo(
    repo: &Repo,
    attrs: Option<&AttributeStack>,
    rel_path: &[u8],
    data: &[u8],
) -> Option<Vec<u8>> {
    if !config_has_smudge_filter(repo.config()) {
        return None;
    }
    let cmd = resolve_filter_command(repo.config(), attrs, rel_path, "smudge")?;
    eval_filter_command(&cmd, data)
        .or_else(|| crate::cmd::exec::run_filter_command(repo, &cmd, data))
}

fn collect_gitattributes_from_tree(
    odb: &Odb,
    tree_oid: &ObjectId,
    dir_prefix: &Path,
    stack: &mut AttributeStack,
) {
    let Ok(Some(obj)) = odb.read(tree_oid) else {
        return;
    };
    let Ok(tree) = Tree::parse(obj.data()) else {
        return;
    };
    // Add `.gitattributes` at this directory level BEFORE recursing into subdirectories
    // so deeper `.gitattributes` files override shallower ones.
    for entry in tree.entries() {
        if entry.name() == b".gitattributes" && !entry.mode().is_tree() {
            if let Ok(Some(blob)) = odb.read(entry.id()) {
                let text = String::from_utf8_lossy(blob.data());
                stack.add_rules(dir_prefix, &text);
            }
        }
    }
    for entry in tree.entries() {
        if entry.mode().is_tree() {
            let sub_name = OsStr::from_bytes(entry.name());
            let sub_dir = if dir_prefix.as_os_str().is_empty() {
                PathBuf::from(sub_name)
            } else {
                dir_prefix.join(sub_name)
            };
            collect_gitattributes_from_tree(odb, entry.id(), &sub_dir, stack);
        }
    }
}

/// Loads an [`AttributeStack`] using `.gitattributes` blobs from `tree_oid` (plus global and
/// `.git/info/attributes` rules in standard Git precedence).
pub fn load_attrs_from_tree(repo: &Repo, tree_oid: &ObjectId) -> AttributeStack {
    let mut stack = AttributeStack::new();
    let _ = stack.load_global(repo.config());
    collect_gitattributes_from_tree(repo.odb(), tree_oid, Path::new(""), &mut stack);
    let _ = stack.add_info_attributes(repo.paths());
    stack
}

/// Loads an [`AttributeStack`] from the repository's working tree (root `.gitattributes` +
/// subdirectory `.gitattributes` files for any active index directories, plus global and
/// `.git/info/attributes`).
pub fn load_worktree_attrs_for_filter(repo: &Repo) -> AttributeStack {
    let mut stack = AttributeStack::new();
    let _ = stack.load_global(repo.config());
    if let Ok(wt) = repo.work_tree() {
        let root_attr = wt.join(".gitattributes");
        if root_attr.is_file() {
            let _ = stack.add_file(Path::new(""), &root_attr);
        }
    }
    let _ = stack.add_info_attributes(repo.paths());
    stack
}

/// Checks whether a worktree file's cleaned bytes (after `filter.<name>.clean`) match `expected_oid`.
///
/// Zero-I/O fast path: returns `false` immediately when no `filter.*.clean` is configured.
pub fn worktree_file_matches_oid_after_clean(
    repo: &Repo,
    attrs: &AttributeStack,
    rel_path: &[u8],
    disk_bytes: &[u8],
    expected_oid: &ObjectId,
) -> bool {
    if !config_has_clean_filter(repo.config()) {
        return false;
    }
    if let Some(cleaned) = apply_clean_filter_repo(repo, Some(attrs), rel_path, disk_bytes) {
        return hash_object(ObjectKind::Blob, &cleaned) == *expected_oid;
    }
    false
}

/// Before running non-forced `rgit_index_worktree::checkout_tree`, verifies racy/stat-mismatched
/// entries that have a configured `filter.<name>.clean` driver so clean smudged files are not
/// falsely rejected as locally modified by raw-byte racy hashing.
///
/// Zero-I/O fast path when no `filter.*.clean` driver is configured.
fn prepare_index_for_clean_filter_checkout(
    repo: &Repo,
    index: &mut Index,
) -> Result<(), CliError> {
    if !config_has_clean_filter(repo.config()) {
        return Ok(());
    }
    let Ok(wt) = repo.work_tree() else {
        return Ok(());
    };
    let attrs = load_worktree_attrs_for_filter(repo);
    let mut has_clean_filtered_match = false;
    let mut max_mtime_secs = index.mtime_secs().unwrap_or(0);

    // First pass: detect if any racy or stat-mismatched regular file matches its index OID
    // only after applying the clean filter.
    for entry in index.entries() {
        if entry.stage() != 0 || (entry.mode() & 0o170000) != 0o100000 {
            continue;
        }
        if !matches!(
            attrs.get(entry.path(), "filter"),
            AttributeValue::Value(_)
        ) {
            continue;
        }
        let fs_path = wt.join(OsStr::from_bytes(entry.path()));
        let Ok(meta) = fs::symlink_metadata(&fs_path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let disk_stat = StatData::from_metadata(&meta);
        let needs_check =
            index.is_entry_racy(entry) || !entry.stat().matches(&disk_stat);
        if !needs_check {
            continue;
        }
        if let Ok(raw) = fs::read(&fs_path) {
            if hash_object(ObjectKind::Blob, &raw) != *entry.id()
                && worktree_file_matches_oid_after_clean(
                    repo,
                    &attrs,
                    entry.path(),
                    &raw,
                    entry.id(),
                )
            {
                has_clean_filtered_match = true;
                max_mtime_secs = max_mtime_secs.max(disk_stat.mtime_secs() as i64);
            }
        }
    }

    if !has_clean_filtered_match {
        return Ok(());
    }

    // Second pass: before bumping in-memory `index.mtime` past `max_mtime_secs`, verify every
    // currently-racy entry so genuinely modified racy entries get smudged (`StatData::default()`)
    // and remain detected as dirty, while verified clean-filtered entries get their exact disk stat.
    let mut updates: Vec<(Vec<u8>, StatData)> = Vec::new();
    for entry in index.entries() {
        if entry.stage() != 0 || (entry.mode() & 0o170000) != 0o100000 {
            continue;
        }
        let fs_path = wt.join(OsStr::from_bytes(entry.path()));
        let Ok(meta) = fs::symlink_metadata(&fs_path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let disk_stat = StatData::from_metadata(&meta);
        let is_racy = index.is_entry_racy(entry) || (disk_stat.mtime_secs() as i64) > max_mtime_secs;
        let matches_stat = entry.stat().matches(&disk_stat);
        if !is_racy && matches_stat {
            continue;
        }
        let Ok(raw) = fs::read(&fs_path) else {
            continue;
        };
        let is_clean = hash_object(ObjectKind::Blob, &raw) == *entry.id()
            || worktree_file_matches_oid_after_clean(repo, &attrs, entry.path(), &raw, entry.id());
        if is_clean {
            max_mtime_secs = max_mtime_secs.max(disk_stat.mtime_secs() as i64);
            updates.push((entry.path().to_vec(), disk_stat));
        } else {
            updates.push((entry.path().to_vec(), StatData::default()));
        }
    }

    for (path, stat) in updates {
        if let Some(ent) = index.get_mut(&path, 0) {
            ent.set_stat(stat);
        }
    }
    index.set_mtime(max_mtime_secs + 1, 0);
    Ok(())
}

/// Applies `filter.<name>.smudge` (and restores raw blob bytes under `force` when a smudge
/// attribute was removed) across worktree files tracked in `index` using `.gitattributes` from
/// `target_tree`.
///
/// Updates index `StatData` for every rewritten file and returns `true` if `index` was modified.
/// Zero-I/O fast path: returns `Ok(false)` immediately when no filter drivers are configured.
pub fn apply_smudge_filters_to_worktree(
    repo: &Repo,
    index: &mut Index,
    target_tree: &ObjectId,
    force: bool,
) -> Result<bool, CliError> {
    if !config_has_filter_drivers(repo.config()) {
        return Ok(false);
    }
    let Ok(wt) = repo.work_tree() else {
        return Ok(false);
    };
    let attrs = load_attrs_from_tree(repo, target_tree);
    let mut mutated = false;

    for entry in index.entries_mut() {
        if entry.stage() != 0 {
            continue;
        }
        if entry.mode() != 0o100644 && entry.mode() != 0o100755 {
            continue;
        }
        let has_smudge_attr = matches!(
            attrs.get(entry.path(), "filter"),
            AttributeValue::Value(ref driver)
                if repo
                    .config()
                    .get(&format!("filter.{}.smudge", driver))
                    .is_some_and(|c| !c.trim().is_empty())
        );
        if !has_smudge_attr && !force {
            continue;
        }
        let fs_path = wt.join(OsStr::from_bytes(entry.path()));
        let Ok(meta) = fs::symlink_metadata(&fs_path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let Ok(Some(blob)) = repo.odb().read(entry.id()) else {
            continue;
        };
        let raw_blob = blob.into_data();
        let expected = if has_smudge_attr {
            apply_smudge_filter_repo(repo, Some(&attrs), entry.path(), &raw_blob)
                .unwrap_or_else(|| raw_blob.clone())
        } else {
            raw_blob.clone()
        };
        let Ok(disk_bytes) = fs::read(&fs_path) else {
            continue;
        };
        if disk_bytes == expected {
            continue;
        }
        if !force {
            // Do not clobber local user modifications on non-forced checkout: only rewrite
            // when the on-disk file currently holds the unsmudged raw blob or cleans back to it.
            let safe_to_rewrite = disk_bytes == raw_blob
                || apply_clean_filter_repo(repo, Some(&attrs), entry.path(), &disk_bytes)
                    .as_deref()
                    == Some(raw_blob.as_slice());
            if !safe_to_rewrite {
                continue;
            }
        }
        fs::write(&fs_path, &expected)?;
        let perms = if entry.mode() == 0o100755 {
            0o755
        } else {
            0o644
        };
        let _ = fs::set_permissions(&fs_path, fs::Permissions::from_mode(perms));
        if let Ok(new_meta) = fs::symlink_metadata(&fs_path) {
            entry.set_stat(StatData::from_metadata(&new_meta));
            mutated = true;
        }
    }
    Ok(mutated)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ident_resolver_precedence_and_overrides() {
        let cfg = Config::parse(
            "[user]\n\tname = Config User\n\temail = cfg@example.com\n\
             [author]\n\tname = Author Cfg\n",
        )
        .expect("cfg");

        // 1. Role-specific config (`author.name`) beats `user.name`; fallback email from `user.email`.
        let r1 = IdentResolver::with_env(&cfg, BTreeMap::new(), 1_700_000_000, -420);
        let a1 = r1.resolve_author(None, None).expect("author1");
        assert_eq!(a1.name(), "Author Cfg");
        assert_eq!(a1.email(), "cfg@example.com");
        assert_eq!(a1.when(), &Timestamp::new(1_700_000_000, -420));

        // 2. Committer uses `user.name` when `committer.name` is unset.
        let c1 = r1.resolve_committer(None).expect("committer1");
        assert_eq!(c1.name(), "Config User");
        assert_eq!(c1.email(), "cfg@example.com");

        // 3. Environment overrides config.
        let mut env = BTreeMap::new();
        env.insert("GIT_AUTHOR_NAME".into(), "Env Author".into());
        env.insert("GIT_AUTHOR_EMAIL".into(), "env@example.com".into());
        env.insert("GIT_AUTHOR_DATE".into(), "1112911993 -0700".into());
        let r2 = IdentResolver::with_env(&cfg, env, 1_700_000_000, 0);
        let a2 = r2.resolve_author(None, None).expect("author2");
        assert_eq!(a2.format(), "Env Author <env@example.com> 1112911993 -0700");

        // 4. Explicit --author and --date beat env.
        let a3 = r2
            .resolve_author(Some("CLI Person <cli@example.com>"), Some("@42 +0200"))
            .expect("author3");
        assert_eq!(a3.format(), "CLI Person <cli@example.com> 42 +0200");
    }

    #[test]
    fn ident_resolver_email_env_and_use_config_only() {
        let empty = Config::new();
        let mut env = BTreeMap::new();
        env.insert("USER".into(), "jdoe".into());
        env.insert("EMAIL".into(), "jdoe@mail.test".into());
        let r = IdentResolver::with_env(&empty, env, 100, 0);
        let sig = r.resolve_author(None, None).expect("fallback");
        assert_eq!(sig.name(), "jdoe");
        assert_eq!(sig.email(), "jdoe@mail.test");

        let strict = Config::parse("[user]\n\tuseConfigOnly = true\n").expect("strict");
        let mut env2 = BTreeMap::new();
        env2.insert("USER".into(), "jdoe".into());
        let r_strict = IdentResolver::with_env(&strict, env2, 100, 0);
        let err = r_strict.resolve_author(None, None).expect_err("must fail");
        assert_eq!(err.code, 128);

        // `EMAIL` must NOT satisfy `user.useConfigOnly = true` (t7517.3).
        let strict_named =
            Config::parse("[user]\n\tname = Test\n\tuseConfigOnly = true\n").expect("strict_named");
        let mut env_email = BTreeMap::new();
        env_email.insert("EMAIL".into(), "test@fail.com".into());
        let r_email = IdentResolver::with_env(&strict_named, env_email, 100, 0);
        assert_eq!(r_email.resolve_author(None, None).unwrap_err().code, 128);
        assert_eq!(r_email.resolve_committer(None).unwrap_err().code, 128);

        // Explicit `GIT_AUTHOR_EMAIL` still overrides even under `user.useConfigOnly = true`.
        let mut env_explicit = BTreeMap::new();
        env_explicit.insert("GIT_AUTHOR_EMAIL".into(), "ok@example.com".into());
        let r_explicit = IdentResolver::with_env(&strict_named, env_explicit, 100, 0);
        assert_eq!(
            r_explicit.resolve_author(None, None).unwrap().email(),
            "ok@example.com"
        );
    }

    #[test]
    fn parse_git_date_raw_and_epoch() {
        let ts1 = parse_git_date("1112911993 -0700", 0, 0).expect("raw");
        assert_eq!(ts1, Timestamp::new(1_112_911_993, -420));

        let ts2 = parse_git_date("@1112911993", 0, 120).expect("at");
        assert_eq!(ts2, Timestamp::new(1_112_911_993, 120));

        let ts3 = parse_git_date("@1112911993 +0530", 0, 0).expect("at tz");
        assert_eq!(ts3, Timestamp::new(1_112_911_993, 330));

        let ts4 = parse_git_date("now", 9999, -300).expect("now");
        assert_eq!(ts4, Timestamp::new(9999, -300));
    }

    #[test]
    fn parse_git_date_iso8601() {
        // 2005-04-07T15:13:13-07:00 == 1112911993 -0700
        let ts = parse_git_date("2005-04-07T15:13:13-07:00", 0, 0).expect("iso-t");
        assert_eq!(ts, Timestamp::new(1_112_911_993, -420));

        let ts2 = parse_git_date("2005-04-07 22:13:13Z", 0, -420).expect("iso-z");
        assert_eq!(ts2, Timestamp::new(1_112_911_993, 0));

        let ts3 = parse_git_date("2005-04-07 15:13:13 -0700", 0, 0).expect("iso-space");
        assert_eq!(ts3, Timestamp::new(1_112_911_993, -420));

        let ts4 = parse_git_date("1970-01-01", 0, 0).expect("epoch-date");
        assert_eq!(ts4, Timestamp::new(0, 0));

        assert!(parse_git_date("2023-02-29", 0, 0).is_err()); // not a leap year
        assert!(parse_git_date("2024-02-29", 0, 0).is_ok()); // leap year
    }

    #[test]
    fn parse_git_date_rfc2822_and_ctime() {
        let ts1 =
            parse_git_date("Thu, 7 Apr 2005 15:13:13 -0700", 0, 0).expect("rfc2822");
        assert_eq!(ts1, Timestamp::new(1_112_911_993, -420));

        let ts2 = parse_git_date("Thu Apr 7 15:13:13 2005 -0700", 0, 0).expect("ctime");
        assert_eq!(ts2, Timestamp::new(1_112_911_993, -420));

        let ts3 = parse_git_date("7 Apr 2005 22:13:13 GMT", 0, 0).expect("gmt");
        assert_eq!(ts3, Timestamp::new(1_112_911_993, 0));
    }

    #[test]
    fn parse_git_date_relative() {
        // 2024-03-31 12:00:00 UTC
        let base = civil_to_unix(2024, 3, 31, 12, 0, 0, 0);
        assert_eq!(
            parse_git_date("10 seconds ago", base, 0).unwrap().seconds(),
            base - 10
        );
        assert_eq!(
            parse_git_date("2.weeks.ago", base, 0).unwrap().seconds(),
            base - 14 * 86_400
        );
        assert_eq!(
            parse_git_date("1 day 2 hours ago", base, 0).unwrap().seconds(),
            base - 86_400 - 7200
        );
        assert_eq!(
            parse_git_date("yesterday", base, 0).unwrap().seconds(),
            base - 86_400
        );
        // 1 month before 2024-03-31 clamps cleanly to 2024-02-29 (leap year).
        let one_mon = parse_git_date("1 month ago", base, 0).unwrap().seconds();
        assert_eq!(one_mon, civil_to_unix(2024, 2, 29, 12, 0, 0, 0));
        // 1 year before 2024-02-29 clamps cleanly to 2023-02-28.
        let leap = civil_to_unix(2024, 2, 29, 12, 0, 0, 0);
        let one_yr = parse_git_date("1 year ago", leap, 0).unwrap().seconds();
        assert_eq!(one_yr, civil_to_unix(2023, 2, 28, 12, 0, 0, 0));
    }

    #[test]
    fn c_style_path_quoting_and_unquoting() {
        assert_eq!(quote_path(b"simple/path.txt", true), "simple/path.txt");
        assert_eq!(
            quote_path(b"a\tb\n\"c\\d", true),
            "\"a\\tb\\n\\\"c\\\\d\""
        );
        // Non-ASCII UTF-8 ("café" = c a f 0xc3 0xa9)
        let cafe = "café".as_bytes();
        assert_eq!(quote_path(cafe, true), "\"caf\\303\\251\"");
        assert_eq!(quote_path(cafe, false), "café");

        // Config wrapper
        let cfg_false = Config::parse("[core]\n\tquotePath = false\n").unwrap();
        assert_eq!(quote_path_for_config(cafe, &cfg_false), "café");
        let cfg_default = Config::new();
        assert_eq!(quote_path_for_config(cafe, &cfg_default), "\"caf\\303\\251\"");

        // Round-trip unquote
        let quoted = quote_path(b"caf\xc3\xa9\t\"line\"\n", true);
        assert_eq!(unquote_c_style(&quoted).unwrap(), b"caf\xc3\xa9\t\"line\"\n");
        assert_eq!(unquote_c_style("plain/path").unwrap(), b"plain/path");
        assert!(unquote_c_style("\"unclosed").is_err());
    }

    #[test]
    fn pathspec_prefix_and_from_file_bytes() {
        assert_eq!(
            adjust_path_for_prefix("src/sub/", "../lib.rs").unwrap(),
            "src/lib.rs"
        );
        assert_eq!(adjust_path_for_prefix("src/", ".").unwrap(), "src");
        assert!(adjust_path_for_prefix("src/", "../../outside").is_err());

        let opts = GlobalOpts::default();
        // Newline-separated with C-quoted entry
        let ps = build_pathspec_from_bytes(
            &opts,
            "pkg/",
            b"foo.rs\n\"bar\\t1.rs\"\n:/README.md\n",
            false,
        )
        .expect("ps");
        assert!(ps.matches(b"pkg/foo.rs", false));
        assert!(ps.matches(b"pkg/bar\t1.rs", false));
        assert!(ps.matches(b"README.md", false));
        assert!(!ps.matches(b"other/foo.rs", false));

        // NUL-separated (no unquoting)
        let ps_nul = build_pathspec_from_bytes(&opts, "a/", b"\"lit\".txt\0b.txt\0", true)
            .expect("ps_nul");
        assert!(ps_nul.matches(b"a/\"lit\".txt", false));
        assert!(ps_nul.matches(b"a/b.txt", false));

        // --pathspec-file-nul without --pathspec-from-file fails with 129
        let err = build_pathspec(&opts, "", &[], None, true).unwrap_err();
        assert_eq!(err.code, 129);

        // Combining positional + --pathspec-from-file fails with 128
        let err2 = build_pathspec(
            &opts,
            "",
            &["foo".into()],
            Some(Path::new("ps.txt")),
            false,
        )
        .unwrap_err();
        assert_eq!(err2.code, 128);
    }

    #[test]
    fn posix_tz_std_offset_parsing() {
        assert_eq!(parse_posix_tz_std_offset("EST5"), Some(-300));
        assert_eq!(parse_posix_tz_std_offset("CET-1"), Some(60));
        assert_eq!(parse_posix_tz_std_offset("IST-5:30"), Some(330));
        assert_eq!(parse_posix_tz_std_offset("UTC0"), Some(0));
    }

    #[test]
    fn resolve_rev_peel_and_abbrev_oid_against_real_repo() {
        use rgit_object::{Commit, FileMode, Tag, Tree, TreeEntry};
        use rgit_refs_config::RefName;

        let root = std::env::temp_dir().join(format!(
            "rgit-cli-util-rev-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let gd = root.join(".git");
        fs::create_dir_all(gd.join("objects")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::create_dir_all(gd.join("refs/tags")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n",
        )
        .unwrap();

        let repo = Repo::open_at(&GlobalOpts::default(), &root).expect("open_at");
        let blob_id = repo.odb().write(ObjectKind::Blob, b"hello\n").unwrap();
        let mut tree = Tree::new();
        tree.insert(TreeEntry::new(
            FileMode::Regular,
            b"hello.txt".to_vec(),
            blob_id,
        ));
        let tree_id = repo.odb().write(ObjectKind::Tree, &tree.serialize()).unwrap();
        let sig = Signature::new("Test", "t@example.com", Timestamp::new(1_700_000_000, 0));
        let commit = Commit::new(tree_id, vec![], sig.clone(), sig.clone(), vec![], "init\n");
        let commit_id = repo.odb().write(ObjectKind::Commit, &commit.serialize()).unwrap();
        let tag = Tag::new(
            commit_id,
            ObjectKind::Commit,
            "v1.0",
            Some(sig),
            "release\n",
        );
        let tag_id = repo.odb().write(ObjectKind::Tag, &tag.serialize()).unwrap();

        repo.refs()
            .update(&RefName::new("refs/heads/main").unwrap(), &commit_id, None, None)
            .unwrap();
        repo.refs()
            .update(&RefName::new("refs/tags/v1.0").unwrap(), &tag_id, None, None)
            .unwrap();

        assert_eq!(resolve_rev(&repo, "HEAD").unwrap(), commit_id);
        assert_eq!(resolve_rev(&repo, "v1.0").unwrap(), tag_id);
        assert_eq!(peel_to_commit(repo.odb(), &tag_id).unwrap(), commit_id);
        assert_eq!(peel_to_tree(repo.odb(), &tag_id).unwrap(), tree_id);
        assert_eq!(peel_to_tree(repo.odb(), &commit_id).unwrap(), tree_id);
        assert!(peel_to_commit(repo.odb(), &blob_id).is_err());
        assert!(peel_to_tree(repo.odb(), &blob_id).is_err());

        let short7 = abbrev_oid(repo.odb(), repo.config(), &commit_id, None);
        assert_eq!(short7.len(), 7);
        assert!(commit_id.to_hex().starts_with(&short7));

        let short4 = abbrev_oid(repo.odb(), repo.config(), &commit_id, Some(4));
        assert_eq!(short4.len(), 4);
        assert!(commit_id.to_hex().starts_with(&short4));

        let full_cfg = Config::parse("[core]\n\tabbrev = no\n").unwrap();
        assert_eq!(
            abbrev_oid(repo.odb(), &full_cfg, &commit_id, None),
            commit_id.to_hex()
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_git_date_bare_unix_compact_dmy_and_approxidate() {
        // Bare Unix timestamps (>= 100_000_000, 9+ digits) without `@` or tz
        let ts = parse_git_date("1112912233", 0, -420).expect("bare unix");
        assert_eq!(ts, Timestamp::new(1_112_912_233, -420));
        let boundary = parse_git_date("100000000", 0, 0).expect("9-digit boundary");
        assert_eq!(boundary, Timestamp::new(100_000_000, 0));
        assert!(parse_git_date("99999999", 0, 0).is_err());
        assert!(parse_git_date("2008", 0, 0).is_err());

        // Compact ISO 8601 (`YYYYMMDDTHHMMSS[.frac][tz]`)
        let compact = parse_git_date("20050407T151313-0700", 0, 0).expect("compact iso");
        assert_eq!(compact, Timestamp::new(1_112_911_993, -420));
        let compact_frac = parse_git_date("20050407T221313.500Z", 0, 0).expect("compact frac");
        assert_eq!(compact_frac, Timestamp::new(1_112_911_993, 0));

        // European dot format `DD.MM.YYYY[.HH:MM:SS.tz]` & US `MM/DD/YYYY` & 2-digit tz
        let eu = parse_git_date("07.04.2005.15:15:00.-0700", 0, 0).expect("eu dot");
        assert_eq!(eu, Timestamp::new(civil_to_unix(2005, 4, 7, 15, 15, 0, -420), -420));
        let us = parse_git_date("04/07/2005 15:13:13 -07", 0, 0).expect("us slash 2-digit tz");
        assert_eq!(us, Timestamp::new(1_112_911_993, -420));

        // Named-month with ordinal day, TZ-before-year, and yearless approxidate
        let ord = parse_git_date("Thu, 7th Apr 2005 15:13:13 -0700", 0, 0).expect("ordinal");
        assert_eq!(ord, Timestamp::new(1_112_911_993, -420));
        let tz_before_yr = parse_git_date("Apr 7 22:13:13 GMT 2005", 0, 0).expect("tz before year");
        assert_eq!(tz_before_yr, Timestamp::new(1_112_911_993, 0));

        let base = civil_to_unix(2024, 6, 15, 10, 30, 0, 0);
        let mon_noon = parse_git_date("Apr 7 noon", base, 0).expect("mon day noon");
        assert_eq!(mon_noon, Timestamp::new(civil_to_unix(2024, 4, 7, 12, 0, 0, 0), 0));
        let ampm_mon = parse_git_date("5AM Apr 7 2005", base, 0).expect("5AM mon day year");
        assert_eq!(ampm_mon, Timestamp::new(civil_to_unix(2005, 4, 7, 5, 0, 0, 0), 0));

        // Combined `<time> <relative>` approxidate forms
        let time_rel = parse_git_date("12:34:56.3.days.ago", base, 0).expect("time + days ago");
        assert_eq!(time_rel, Timestamp::new(civil_to_unix(2024, 6, 12, 12, 34, 56, 0), 0));
        let am_yest = parse_git_date("6am yesterday", base, 0).expect("6am yesterday");
        assert_eq!(am_yest, Timestamp::new(civil_to_unix(2024, 6, 14, 6, 0, 0, 0), 0));
    }

    #[test]
    fn fetch_head_resolution_and_pathspec_normalization() {
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-fh-ps-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let gd = root.join(".git");
        fs::create_dir_all(gd.join("objects")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n",
        )
        .unwrap();

        let opts = GlobalOpts::default();
        let repo = Repo::open_at(&opts, &root).unwrap();

        // Write a real commit and point FETCH_HEAD at it.
        let blob = repo.odb().write(ObjectKind::Blob, b"hello\n").unwrap();
        let mut tree = rgit_object::Tree::new();
        tree.insert(rgit_object::TreeEntry::new(
            rgit_object::FileMode::Regular,
            b"a.txt".to_vec(),
            blob,
        ));
        let tree_id = repo.odb().write(ObjectKind::Tree, &tree.serialize()).unwrap();
        let sig = Signature::new("T", "t@e", Timestamp::new(1000, 0));
        let commit = rgit_object::Commit::new(tree_id, vec![], sig.clone(), sig, vec![], "fh\n");
        let cid = repo.odb().write(ObjectKind::Commit, &commit.serialize()).unwrap();

        fs::write(
            gd.join("FETCH_HEAD"),
            format!("{}\t\tbranch 'main' of /tmp/src\n", cid.to_hex()),
        )
        .unwrap();

        assert_eq!(resolve_fetch_head_oid(&gd), Some(cid));
        assert_eq!(expand_fetch_head_expr(&repo, "FETCH_HEAD"), Some(cid.to_hex()));
        assert_eq!(
            expand_fetch_head_expr(&repo, "FETCH_HEAD~1"),
            Some(format!("{}~1", cid.to_hex()))
        );
        assert_eq!(expand_fetch_head_expr(&repo, "FETCH_HEAD_EXTRA"), None);
        assert_eq!(resolve_rev(&repo, "FETCH_HEAD").unwrap(), cid);

        // Pathspec normalization: reject outside absolute paths, rewrite inside absolute paths,
        // preserve short magic `:/foo` and `:!/home`, reject `:(exclude)/home`.
        let inside = root.join("sub/file.txt").to_string_lossy().into_owned();
        let ok_args = normalize_repo_pathspec_args(
            &repo,
            &[
                inside,
                ":/foo".to_string(),
                ":!/home".to_string(),
                "rel/path".to_string(),
            ],
        )
        .unwrap();
        assert_eq!(
            ok_args,
            vec![
                ":(top)sub/file.txt".to_string(),
                ":/foo".to_string(),
                ":!/home".to_string(),
                "rel/path".to_string(),
            ]
        );
        assert!(normalize_repo_pathspec_args(&repo, &["/home".to_string()]).is_err());
        assert!(normalize_repo_pathspec_args(&repo, &[":(exclude)/home".to_string()]).is_err());

        // Bare repo rejects all absolute pathspecs.
        let bare_root = std::env::temp_dir().join(format!(
            "rgit-cli-fh-bare-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&bare_root);
        fs::create_dir_all(bare_root.join("objects")).unwrap();
        fs::create_dir_all(bare_root.join("refs/heads")).unwrap();
        fs::write(bare_root.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            bare_root.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = true\n",
        )
        .unwrap();
        let bare_repo = Repo::open_at(&opts, &bare_root).unwrap();
        assert!(normalize_repo_pathspec_args(&bare_repo, &["/home".to_string()]).is_err());
        assert_eq!(
            normalize_repo_pathspec_args(&bare_repo, &[":/foo".to_string()]).unwrap(),
            vec![":/foo".to_string()]
        );

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&bare_root);
    }

    #[test]
    fn parse_and_calc_shared_repository_perms() {
        assert_eq!(parse_shared_repository("false").unwrap(), SharedRepository::Umask);
        assert_eq!(parse_shared_repository("umask").unwrap(), SharedRepository::Umask);
        assert_eq!(parse_shared_repository("0").unwrap(), SharedRepository::Umask);
        assert_eq!(parse_shared_repository("true").unwrap(), SharedRepository::Group);
        assert_eq!(parse_shared_repository("group").unwrap(), SharedRepository::Group);
        assert_eq!(parse_shared_repository("1").unwrap(), SharedRepository::Group);
        assert_eq!(parse_shared_repository("all").unwrap(), SharedRepository::All);
        assert_eq!(parse_shared_repository("world").unwrap(), SharedRepository::All);
        assert_eq!(parse_shared_repository("everybody").unwrap(), SharedRepository::All);
        assert_eq!(parse_shared_repository("2").unwrap(), SharedRepository::All);
        assert_eq!(
            parse_shared_repository("0660").unwrap(),
            SharedRepository::Forced(0o660)
        );
        assert_eq!(
            parse_shared_repository("0640").unwrap(),
            SharedRepository::Forced(0o640)
        );
        assert!(parse_shared_repository("0444").is_err());
        assert!(parse_shared_repository("bogus").is_err());

        // Umask returns None.
        assert_eq!(calc_shared_perm(0o644, false, SharedRepository::Umask), None);

        // Group preserves umask bits and adds group read/write (+ exec on dirs/exec files).
        assert_eq!(
            calc_shared_perm(0o644, false, SharedRepository::Group),
            Some(0o664)
        );
        assert_eq!(
            calc_shared_perm(0o600, false, SharedRepository::Group),
            Some(0o660)
        );
        assert_eq!(
            calc_shared_perm(0o400, false, SharedRepository::Group),
            Some(0o440)
        );
        assert_eq!(
            calc_shared_perm(0o700, false, SharedRepository::Group),
            Some(0o770)
        );
        assert_eq!(
            calc_shared_perm(0o700, true, SharedRepository::Group),
            Some(0o2770)
        );

        // All adds world read (+ exec on dirs).
        assert_eq!(
            calc_shared_perm(0o600, false, SharedRepository::All),
            Some(0o664)
        );
        assert_eq!(
            calc_shared_perm(0o700, true, SharedRepository::All),
            Some(0o2775)
        );

        // Forced octal overrides other bits while respecting read-only owner mode.
        assert_eq!(
            calc_shared_perm(0o644, false, SharedRepository::Forced(0o660)),
            Some(0o660)
        );
        assert_eq!(
            calc_shared_perm(0o444, false, SharedRepository::Forced(0o660)),
            Some(0o440)
        );
        assert_eq!(
            calc_shared_perm(0o755, true, SharedRepository::Forced(0o660)),
            Some(0o2770)
        );
        assert_eq!(
            calc_shared_perm(0o755, false, SharedRepository::Forced(0o640)),
            Some(0o750)
        );
    }

    #[test]
    fn symlink_leading_path_detection() {
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-symlink-guard-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("b/sub")).unwrap();
        fs::write(root.join("b/d"), b"ok").unwrap();
        std::os::unix::fs::symlink("b", root.join("c")).unwrap();

        assert!(!has_symlink_leading_path(&root, b"a"));
        assert!(!has_symlink_leading_path(&root, b"b/d"));
        assert!(!has_symlink_leading_path(&root, b"b/sub/e"));
        // Staging the symlink itself is permitted.
        assert!(!has_symlink_leading_path(&root, b"c"));
        // Traversing beyond symlink or trailing-slash symlink is rejected.
        assert!(has_symlink_leading_path(&root, b"c/d"));
        assert!(has_symlink_leading_path(&root, b"c/sub/e"));
        assert!(has_symlink_leading_path(&root, b"c/"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn canonicalize_dir_case_for_index_preserves_basename() {
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-icase-dir-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("dir1/dir2")).unwrap();
        fs::write(root.join("dir1/dir2/a"), b"a").unwrap();
        fs::write(root.join("dir1/dir2/b"), b"b").unwrap();

        let mut idx = Index::new();
        idx.insert(rgit_index_worktree::IndexEntry::new(
            rgit_index_worktree::StatData::default(),
            0o100644,
            ObjectId::from_bytes([0u8; 20]),
            0,
            b"dir1/dir2/a".to_vec(),
            rgit_index_worktree::EntryFlags::new(),
        ));
        idx.insert(rgit_index_worktree::IndexEntry::new(
            rgit_index_worktree::StatData::default(),
            0o100644,
            ObjectId::from_bytes([0u8; 20]),
            0,
            b"camelcase".to_vec(),
            rgit_index_worktree::EntryFlags::new(),
        ));

        // Leading directory components are canonicalized against index entries.
        assert_eq!(
            canonicalize_dir_case_for_index(&root, &idx, Path::new("dir1/DIR2/b")),
            PathBuf::from("dir1/dir2/b")
        );
        assert_eq!(
            canonicalize_dir_case_for_index(&root, &idx, Path::new("DIR1/DIR2/NewFile")),
            PathBuf::from("dir1/dir2/NewFile")
        );
        // Existing directory path canonicalizes all directory components.
        assert_eq!(
            canonicalize_dir_case_for_index(&root, &idx, Path::new("DIR1/DIR2")),
            PathBuf::from("dir1/dir2")
        );
        // Top-level file basename is NOT rewritten (preserves t0050.7).
        assert_eq!(
            canonicalize_dir_case_for_index(&root, &idx, Path::new("CamelCase")),
            PathBuf::from("CamelCase")
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn odb_permission_denied_classification() {
        let perm_io = io::Error::new(io::ErrorKind::PermissionDenied, "access denied");
        let not_found_io = io::Error::new(io::ErrorKind::NotFound, "missing");
        assert!(is_permission_denied_io(&perm_io));
        assert!(!is_permission_denied_io(&not_found_io));

        assert!(is_odb_permission_denied_odb(&rgit_odb_pack::Error::Io(
            io::Error::new(io::ErrorKind::PermissionDenied, "denied")
        )));
        assert!(is_odb_permission_denied_odb(&rgit_odb_pack::Error::Other(
            "Permission denied (os error 13)".into()
        )));
        assert!(!is_odb_permission_denied_odb(&rgit_odb_pack::Error::NotFound(
            "deadbeef".into()
        )));

        assert!(is_odb_permission_denied_idx(
            &rgit_index_worktree::Error::Io(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "denied"
            ))
        ));
        assert!(is_odb_permission_denied_idx(
            &rgit_index_worktree::Error::Other("Permission denied (os error 13)".into())
        ));
        assert!(!is_odb_permission_denied_idx(
            &rgit_index_worktree::Error::PathNotFound("file".into())
        ));
    }

    #[test]
    fn worktree_ref_resolution_ambiguity_and_reflog() {
        let root = std::env::temp_dir().join(format!(
            "rgit_cli_util_wtref_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let gd = root.join(".git");
        let wt1_gd = gd.join("worktrees/wt1");
        fs::create_dir_all(gd.join("objects")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::create_dir_all(&wt1_gd).unwrap();

        let oid_main = ObjectId::from_hex("1111111111111111111111111111111111111111").unwrap();
        let oid_wt1 = ObjectId::from_hex("2222222222222222222222222222222222222222").unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(gd.join("refs/heads/main"), format!("{}\n", oid_main.to_hex())).unwrap();
        fs::write(gd.join("refs/heads/wt1"), format!("{}\n", oid_wt1.to_hex())).unwrap();
        fs::write(wt1_gd.join("HEAD"), "ref: refs/heads/wt1\n").unwrap();
        fs::write(wt1_gd.join("commondir"), "../..\n").unwrap();
        let wt1_work = root.join("wt1");
        fs::create_dir_all(&wt1_work).unwrap();
        fs::write(wt1_gd.join("gitdir"), format!("{}\n", wt1_work.join(".git").display())).unwrap();
        fs::write(wt1_work.join(".git"), format!("gitdir: {}\n", wt1_gd.display())).unwrap();

        // Append reflog entry to main HEAD.
        let main_paths =
            rgit_refs_config::RepoPaths::from_parts(gd.clone(), gd.clone(), None, false);
        let main_store = RefStore::open(&main_paths).unwrap();
        let sig = Signature::new("Test", "t@example.com", Timestamp::new(1000, 0));
        main_store
            .append_reflog("HEAD", &ObjectId::null(), &oid_main, &sig, "commit (initial): a")
            .unwrap();

        // Open from main worktree and from linked worktree wt1 without mutating process CWD.
        let repo_main = Repo::open_at(&GlobalOpts::default(), &root).unwrap();
        let repo_wt1 = Repo::open_at(&GlobalOpts::default(), &wt1_work).unwrap();

        assert_eq!(
            resolve_worktree_ref(&repo_main, "main-worktree/HEAD"),
            Some((oid_main, false))
        );
        assert_eq!(
            resolve_worktree_ref(&repo_wt1, "main-worktree/HEAD"),
            Some((oid_main, false))
        );
        assert_eq!(
            resolve_worktree_ref(&repo_main, "worktrees/wt1/HEAD"),
            Some((oid_wt1, false))
        );
        assert_eq!(
            resolve_worktree_ref(&repo_wt1, "worktrees/wt1/HEAD"),
            Some((oid_wt1, false))
        );

        // Create ambiguous refs/heads/main-worktree/HEAD and refs/heads/worktrees/wt1/HEAD.
        fs::create_dir_all(gd.join("refs/heads/main-worktree")).unwrap();
        fs::write(
            gd.join("refs/heads/main-worktree/HEAD"),
            format!("{}\n", oid_main.to_hex()),
        )
        .unwrap();
        assert_eq!(
            resolve_worktree_ref(&repo_main, "main-worktree/HEAD"),
            Some((oid_main, true))
        );

        fs::create_dir_all(gd.join("refs/heads/worktrees/wt1")).unwrap();
        fs::write(
            gd.join("refs/heads/worktrees/wt1/HEAD"),
            format!("{}\n", oid_main.to_hex()),
        )
        .unwrap();
        assert_eq!(
            resolve_worktree_ref(&repo_main, "worktrees/wt1/HEAD"),
            Some((oid_wt1, true))
        );

        // Reflog of main-worktree/HEAD readable from both main and linked worktree.
        let (_, entries_main) = read_reflog_for_spec(&repo_main, "main-worktree/HEAD").unwrap();
        let (_, entries_wt1) = read_reflog_for_spec(&repo_wt1, "main-worktree/HEAD").unwrap();
        assert_eq!(entries_main.len(), 1);
        assert_eq!(entries_main[0].message(), "commit (initial): a");
        assert_eq!(entries_wt1.len(), 1);
        assert_eq!(entries_wt1[0].message(), "commit (initial): a");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn reflog_date_lookup_boundary_semantics() {
        let mk_oid = |byte: u8| ObjectId::from_bytes([byte; 20]);
        let a = mk_oid(0x11);
        let b = mk_oid(0x22);
        let c = mk_oid(0x33);
        let d = mk_oid(0x44);
        let z = ObjectId::null();
        let entry = |old: ObjectId, new_id: ObjectId, ts: i64| {
            ReflogEntry::new(
                old,
                new_id,
                Signature::new("Tester", "t@example.com", Timestamp::new(ts, 0)),
                "msg",
            )
        };

        // Empty reflog -> None
        assert!(lookup_reflog_at_timestamp("main", "refs/heads/main", Some(c), &[], 1000).is_none());

        // Entries:
        // [0] z -> a @ 1000
        // [1] a -> b @ 2000 (gap next: b != c)
        // [2] c -> z @ 3000 (zero OID in middle)
        // [3] z -> c @ 4000
        let entries = vec![
            entry(z, a, 1000),
            entry(a, b, 2000),
            entry(c, z, 3000),
            entry(z, c, 4000),
        ];

        // 1. Before history with null oldest.old -> returns oldest.new + warning.
        let before = lookup_reflog_at_timestamp("main", "refs/heads/main", Some(c), &entries, 500)
            .unwrap();
        assert_eq!(before.oid, a);
        assert!(before
            .warning
            .as_deref()
            .unwrap()
            .contains("warning: log for 'main' only goes back to"));

        // 1b. Before history with non-null oldest.old -> returns oldest.old + warning.
        let non_null_entries = vec![entry(a, b, 1000)];
        let before_nn =
            lookup_reflog_at_timestamp("main", "refs/heads/main", Some(b), &non_null_entries, 500)
                .unwrap();
        assert_eq!(before_nn.oid, a);
        assert!(before_nn.warning.is_some());

        // 2. Exact match in middle with continuous next -> no warning.
        let mid_ok = lookup_reflog_at_timestamp("main", "refs/heads/main", Some(c), &entries, 1500)
            .unwrap();
        assert_eq!(mid_ok.oid, a);
        assert!(mid_ok.warning.is_none());

        // 3. Middle with gap (entries[1].new == b != entries[2].old == c) -> returns b + gap warning.
        let gap = lookup_reflog_at_timestamp("main", "refs/heads/main", Some(c), &entries, 2500)
            .unwrap();
        assert_eq!(gap.oid, b);
        assert!(gap
            .warning
            .as_deref()
            .unwrap()
            .contains("warning: log for ref refs/heads/main has gap after"));

        // 4. Zero OID in middle (continuous with next) -> returns null OID, no warning.
        let zero_mid =
            lookup_reflog_at_timestamp("main", "refs/heads/main", Some(c), &entries, 3500).unwrap();
        assert_eq!(zero_mid.oid, z);
        assert!(zero_mid.warning.is_none());

        // 5. Exact end of history -> returns last.new, no warning even if tip differs.
        let exact_end =
            lookup_reflog_at_timestamp("main", "refs/heads/main", Some(d), &entries, 4000).unwrap();
        assert_eq!(exact_end.oid, c);
        assert!(exact_end.warning.is_none());

        // 6. Past end matching tip -> returns tip, no warning.
        let past_ok =
            lookup_reflog_at_timestamp("main", "refs/heads/main", Some(c), &entries, 5000).unwrap();
        assert_eq!(past_ok.oid, c);
        assert!(past_ok.warning.is_none());

        // 7. Past end mismatching tip -> returns tip + unexpectedly ended warning.
        let past_warn =
            lookup_reflog_at_timestamp("main", "refs/heads/main", Some(d), &entries, 5000).unwrap();
        assert_eq!(past_warn.oid, d);
        assert!(past_warn
            .warning
            .as_deref()
            .unwrap()
            .contains("warning: log for ref refs/heads/main unexpectedly ended on"));
    }

    #[test]
    fn write_object_and_freshen_updates_loose_and_pack_mtimes() {
        use rgit_odb_pack::{PackWriter, PackWriterOptions};
        use std::time::Duration;

        let root = std::env::temp_dir().join(format!(
            "rgit-cli-freshen-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let objects_dir = root.join("objects");
        fs::create_dir_all(objects_dir.join("pack")).unwrap();

        let odb = Odb::open(&objects_dir).unwrap();
        let data = b"freshen-me\n";
        let oid = write_object_and_freshen(&odb, ObjectKind::Blob, data).unwrap();
        let loose_path = odb.loose().path_for(&oid);
        assert!(loose_path.is_file());

        // Set loose object mtime 2 days in the past (even though loose objects are 0o444).
        let old_time = SystemTime::now() - Duration::from_secs(2 * 86_400);
        assert!(set_file_mtime(&loose_path, old_time));
        let mtime_before = fs::metadata(&loose_path).unwrap().modified().unwrap();
        assert!(mtime_before < SystemTime::now() - Duration::from_secs(86_400));

        // Re-writing the same blob freshens the loose object mtime to ~now.
        let oid2 = write_object_and_freshen(&odb, ObjectKind::Blob, data).unwrap();
        assert_eq!(oid, oid2);
        let mtime_after = fs::metadata(&loose_path).unwrap().modified().unwrap();
        assert!(mtime_after > SystemTime::now() - Duration::from_secs(60));

        // Pack the blob, remove loose copy, backdate the pack, and re-write: pack is freshened
        // and no redundant loose copy is written.
        let mut pw = PackWriter::new(objects_dir.join("pack"), PackWriterOptions::default());
        pw.add(ObjectKind::Blob, oid, data).unwrap();
        let res = pw.finish().unwrap();
        odb.loose().remove(&oid).unwrap();
        assert!(!loose_path.exists());

        assert!(set_file_mtime(&res.pack_path, old_time));
        let odb_packed = Odb::open(&objects_dir).unwrap();
        let oid3 = write_object_and_freshen(&odb_packed, ObjectKind::Blob, data).unwrap();
        assert_eq!(oid, oid3);
        let pack_mtime_after = fs::metadata(&res.pack_path).unwrap().modified().unwrap();
        assert!(pack_mtime_after > SystemTime::now() - Duration::from_secs(60));
        assert!(!loose_path.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn is_foreign_nested_git_repo_distinguishes_own_git_dir_from_foreign() {
        let root = std::env::temp_dir().join(format!(
            "rgit-cli-foreign-nested-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let own_repo = root.join("repo");
        let own_gd = own_repo.join(".git");
        let foreign_repo = root.join("foreign");
        let foreign_gd = foreign_repo.join(".git");
        let plain_dir = root.join("plain");
        let gitfile_own = root.join("linked_own");
        let gitfile_foreign = root.join("linked_foreign");

        fs::create_dir_all(&own_gd).unwrap();
        fs::create_dir_all(&foreign_gd).unwrap();
        fs::create_dir_all(&plain_dir).unwrap();
        fs::create_dir_all(&gitfile_own).unwrap();
        fs::create_dir_all(&gitfile_foreign).unwrap();

        fs::write(
            gitfile_own.join(".git"),
            format!("gitdir: {}\n", own_gd.display()),
        )
        .unwrap();
        fs::write(
            gitfile_foreign.join(".git"),
            format!("gitdir: {}\n", foreign_gd.display()),
        )
        .unwrap();

        assert!(!is_foreign_nested_git_repo(&own_repo, &own_gd));
        assert!(is_foreign_nested_git_repo(&foreign_repo, &own_gd));
        assert!(!is_foreign_nested_git_repo(&plain_dir, &own_gd));
        assert!(!is_foreign_nested_git_repo(&gitfile_own, &own_gd));
        assert!(is_foreign_nested_git_repo(&gitfile_foreign, &own_gd));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn lenient_reflog_approxidate_accepts_silly_dates_and_rejects_bogus() {
        let now = 1_700_000_000i64;
        let ts = parse_reflog_approxidate("3.hot.dogs.on.2001-09-17", now, 0).unwrap();
        // 2001-09-17 UTC starts at 1000684800 and ends at 1000771200.
        assert!(ts.seconds() >= 1_000_684_800 && ts.seconds() < 1_000_771_200);

        assert!(parse_reflog_approxidate("usptream", now, 0).is_err());
        assert!(parse_reflog_approxidate("utter.bogosity", now, 0).is_err());
        // Strict `parse_git_date` used by `t0006` remains strict.
        assert!(parse_git_date("3.hot.dogs.on.2001-09-17", now, 0).is_err());
    }

    #[test]
    fn eval_filter_command_supports_cat_sed_and_tr() {
        // `cat` identity filter
        assert_eq!(
            eval_filter_command("cat", b"hello\nworld\n").as_deref(),
            Some(b"hello\nworld\n".as_slice())
        );
        assert_eq!(
            eval_filter_command("/bin/cat -", b"abc").as_deref(),
            Some(b"abc".as_slice())
        );

        // `sed` with `-e`, single quotes, and `g` flag (`t3400` #30 exact command)
        assert_eq!(
            eval_filter_command(
                "sed -e 's/smudged/clean/g'",
                b"This text is smudged and smudged.\n"
            )
            .as_deref(),
            Some(b"This text is clean and clean.\n".as_slice())
        );
        assert_eq!(
            eval_filter_command(
                "sed -e 's/clean/smudged/g'",
                b"This text is clean.\n"
            )
            .as_deref(),
            Some(b"This text is smudged.\n".as_slice())
        );

        // `sed` without `-e`, without `g` (replaces only first occurrence per line)
        assert_eq!(
            eval_filter_command("sed 's/foo/bar/'", b"foo foo\nfoo\n").as_deref(),
            Some(b"bar foo\nbar\n".as_slice())
        );

        // `sed` with arbitrary delimiters, escaped delimiters, `&` backreference, and multiple `-e`
        assert_eq!(
            eval_filter_command(
                "sed -e 's|a/b|x\\|y|g' -e 's#[0-9]#(&)#g'",
                b"a/b and 1\n"
            )
            .as_deref(),
            Some(b"x|y and (1)\n".as_slice())
        );
        assert_eq!(
            eval_filter_command("sed 's@foo@bar@g'", b"foo-foo").as_deref(),
            Some(b"bar-bar".as_slice())
        );
        assert_eq!(
            eval_filter_command("sed 's/^start/BEGIN/'", b"start start\nno start\n").as_deref(),
            Some(b"BEGIN start\nno start\n".as_slice())
        );

        // `tr` translate, ranges, POSIX classes, and `-d` delete
        assert_eq!(
            eval_filter_command("tr 'a-z' 'A-Z'", b"Hello 123!\n").as_deref(),
            Some(b"HELLO 123!\n".as_slice())
        );
        assert_eq!(
            eval_filter_command("tr '[:upper:]' '[:lower:]'", b"ABC xyz").as_deref(),
            Some(b"abc xyz".as_slice())
        );
        assert_eq!(
            eval_filter_command("tr -d '\\r'", b"a\r\nb\r\n").as_deref(),
            Some(b"a\nb\n".as_slice())
        );

        // Empty or unknown command returns `None` without spawning
        assert_eq!(eval_filter_command("", b"x"), None);
        assert_eq!(eval_filter_command("nonexistent-filter-bin", b"x"), None);
    }

    #[test]
    fn filter_config_fast_path_and_attribute_dispatch() {
        // Empty config: fast-path returns false with zero I/O.
        let empty_cfg = Config::new();
        assert!(!config_has_clean_filter(&empty_cfg));
        assert!(!config_has_smudge_filter(&empty_cfg));
        assert!(!config_has_filter_drivers(&empty_cfg));

        let mut attrs = AttributeStack::new();
        attrs.add_rules(Path::new(""), "*.txt filter=test\nraw.txt -filter\n");
        assert_eq!(
            apply_clean_filter(&empty_cfg, Some(&attrs), b"a.txt", b"smudged\n"),
            None
        );
        assert_eq!(
            apply_smudge_filter(&empty_cfg, Some(&attrs), b"a.txt", b"clean\n"),
            None
        );

        // Configured filter driver: applies to `*.txt` except `-filter` paths.
        let cfg = Config::parse(
            "[filter \"test\"]\n\tclean = sed -e 's/smudged/clean/g'\n\tsmudge = sed -e 's/clean/smudged/g'\n",
        )
        .unwrap();
        assert!(config_has_clean_filter(&cfg));
        assert!(config_has_smudge_filter(&cfg));
        assert!(config_has_filter_drivers(&cfg));

        assert_eq!(
            apply_clean_filter(&cfg, Some(&attrs), b"a.txt", b"This text is smudged.\n")
                .as_deref(),
            Some(b"This text is clean.\n".as_slice())
        );
        assert_eq!(
            apply_smudge_filter(&cfg, Some(&attrs), b"a.txt", b"This text is clean.\n")
                .as_deref(),
            Some(b"This text is smudged.\n".as_slice())
        );
        // Unset `-filter` attribute skips filtering.
        assert_eq!(
            apply_clean_filter(&cfg, Some(&attrs), b"raw.txt", b"smudged\n"),
            None
        );
        assert_eq!(
            apply_smudge_filter(&cfg, Some(&attrs), b"raw.txt", b"clean\n"),
            None
        );
        // Unmatched extension skips filtering.
        assert_eq!(
            apply_clean_filter(&cfg, Some(&attrs), b"a.bin", b"smudged\n"),
            None
        );
    }

    #[test]
    fn prefetch_helpers_select_immediate_trees_and_noop_without_promisor() {
        use rgit_object::{Commit, FileMode, Tag, Tree, TreeEntry};

        let root = std::env::temp_dir().join(format!(
            "rgit-cli-prefetch-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let gd = root.join(".git");
        fs::create_dir_all(gd.join("objects")).unwrap();
        fs::create_dir_all(gd.join("refs/heads")).unwrap();
        fs::write(gd.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(
            gd.join("config"),
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n",
        )
        .unwrap();

        let repo = Repo::open_at(&GlobalOpts::default(), &root).expect("open_at");
        let blob_id = repo.odb().write(ObjectKind::Blob, b"hello\n").unwrap();
        let mut tree = Tree::new();
        tree.insert(TreeEntry::new(
            FileMode::Regular,
            b"hello.txt".to_vec(),
            blob_id,
        ));
        let tree_id = repo.odb().write(ObjectKind::Tree, &tree.serialize()).unwrap();
        let sig = Signature::new("Test", "t@example.com", Timestamp::new(1_700_000_000, 0));
        // A parent commit carries a different tree. Immediate-tree resolution must ignore it,
        // because prefetch/checkout only ever materialize the tip tree, never its history.
        let parent_blob = repo.odb().write(ObjectKind::Blob, b"parent\n").unwrap();
        let mut parent_tree = Tree::new();
        parent_tree.insert(TreeEntry::new(
            FileMode::Regular,
            b"parent.txt".to_vec(),
            parent_blob,
        ));
        let parent_tree_id = repo
            .odb()
            .write(ObjectKind::Tree, &parent_tree.serialize())
            .unwrap();
        let parent = Commit::new(
            parent_tree_id,
            vec![],
            sig.clone(),
            sig.clone(),
            vec![],
            "parent\n",
        );
        let parent_id = repo
            .odb()
            .write(ObjectKind::Commit, &parent.serialize())
            .unwrap();
        let commit = Commit::new(
            tree_id,
            vec![parent_id],
            sig.clone(),
            sig.clone(),
            vec![],
            "init\n",
        );
        let commit_id = repo
            .odb()
            .write(ObjectKind::Commit, &commit.serialize())
            .unwrap();
        let tag = Tag::new(commit_id, ObjectKind::Commit, "v1", Some(sig), "release\n");
        let tag_id = repo.odb().write(ObjectKind::Tag, &tag.serialize()).unwrap();
        let missing = ObjectId::null();

        // Path selection: commit/tree/tag peel to the immediate tree; blobs and absent tips
        // are skipped, and the result is deduplicated.
        let roots = collect_immediate_tree_roots(
            &repo,
            &[commit_id, tree_id, tag_id, blob_id, missing],
        )
        .unwrap();
        assert_eq!(roots, vec![tree_id]);

        // A repository without `extensions.partialClone` or `remote.*.promisor=true` must
        // return `false` from the guard before any object read or network work, even when
        // pointed at a nonexistent root.
        assert!(!prefetch_tree_blobs(&repo, &[]).unwrap());
        assert!(!prefetch_tree_blobs(&repo, &[missing]).unwrap());
        assert!(!prefetch_commit_tree_blobs(&repo, &[]).unwrap());
        assert!(!prefetch_commit_tree_blobs(&repo, &[commit_id, tree_id, tag_id]).unwrap());
        assert!(!prefetch_commit_tree_blobs(&repo, &[missing]).unwrap());

        let _ = fs::remove_dir_all(&root);
    }
}
