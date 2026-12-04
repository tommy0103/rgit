//! Identity lines (`Name <email> <unix-seconds> <+hhmm>`) and timestamp formatting.

use crate::error::{Error, Result};

/// A point in time with an explicit UTC offset, as stored in commit/tag identity lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Timestamp {
    seconds: i64,
    tz_minutes: i16,
}

impl Timestamp {
    /// Creates a timestamp from Unix seconds and a UTC offset in minutes (east positive).
    pub const fn new(seconds: i64, tz_minutes: i16) -> Self {
        Timestamp { seconds, tz_minutes }
    }

    /// Unix seconds since the epoch (may be negative).
    pub fn seconds(&self) -> i64 {
        self.seconds
    }

    /// UTC offset in minutes (east of UTC is positive).
    pub fn tz_minutes(&self) -> i16 {
        self.tz_minutes
    }

    /// Parses the `"<seconds> <+hhmm>"` tail of an identity line.
    ///
    /// Missing timezone defaults to `+0000`; invalid numeric fields or trailing garbage fail.
    pub fn parse(text: &str) -> Result<Self> {
        let mut it = text.split_whitespace();
        let secs_str = it
            .next()
            .ok_or_else(|| Error::BadNumber(text.to_string()))?;
        let secs = secs_str
            .parse::<i64>()
            .map_err(|_| Error::BadNumber(text.to_string()))?;
        let tz_minutes = match it.next() {
            Some(tz) => {
                if it.next().is_some() {
                    return Err(Error::Corrupt(format!(
                        "unexpected trailing tokens in timestamp: {}",
                        text
                    )));
                }
                parse_tz(tz).ok_or_else(|| Error::BadNumber(tz.to_string()))?
            }
            None => 0,
        };
        Ok(Timestamp {
            seconds: secs,
            tz_minutes,
        })
    }

    /// Canonical `"<seconds> <+hhmm>"` rendering.
    pub fn format(&self) -> String {
        format!("{} {}", self.seconds, format_tz(self.tz_minutes))
    }

    /// Formats the UTC offset as `"+hhmm"` or `"-hhmm"`.
    pub fn format_tz(&self) -> String {
        format_tz(self.tz_minutes)
    }

    /// Parses a timezone string (`+hhmm` / `-hhmm`) into signed minutes east of UTC.
    pub fn parse_tz(tz: &str) -> Result<i16> {
        parse_tz(tz).ok_or_else(|| Error::BadNumber(tz.to_string()))
    }
}

impl PartialEq for Signature {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.email == other.email && self.when == other.when
    }
}

impl Eq for Signature {}

/// An author/committer/tagger identity line.
#[derive(Clone, Debug)]
pub struct Signature {
    name: String,
    email: String,
    when: Timestamp,
    /// Preserved raw bytes when parsed from a non-UTF-8 or non-canonical line so
    /// round-tripping an existing commit/tag stays byte-for-byte identical.
    raw_line: Option<Vec<u8>>,
}

impl Signature {
    /// Builds a signature from its three parts.
    pub fn new(name: impl Into<String>, email: impl Into<String>, when: Timestamp) -> Self {
        Signature {
            name: name.into(),
            email: email.into(),
            when,
            raw_line: None,
        }
    }

    /// Display name (may contain arbitrary bytes in the wild; stored lossily as UTF-8).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Email address without angle brackets.
    pub fn email(&self) -> &str {
        &self.email
    }

    /// Timestamp and timezone.
    pub fn when(&self) -> &Timestamp {
        &self.when
    }

    /// Parses a full identity line from raw bytes (lossy UTF-8 for display fields, preserving
    /// exact raw bytes for round-trip fidelity when non-UTF-8 or non-canonical spacing appears).
    pub fn parse_bytes(line: &[u8]) -> Result<Self> {
        let mut sig = Self::parse_inner(line)?;
        let canonical = sig.format_canonical();
        if canonical.as_bytes() != line {
            sig.raw_line = Some(line.to_vec());
        }
        Ok(sig)
    }

    /// Parses a full identity line: `Name <email> <seconds> <+hhmm>`.
    ///
    /// Follows Git's `split_ident_line` semantics:
    /// - Email is delimited by `<` and `>`; to tolerate names containing `<`, we locate the
    ///   closing `>` and match it with the last `<` preceding it (while also rejecting lines
    ///   without a `<...>` pair).
    /// - Name is everything before that `<` with trailing ASCII spaces/tabs trimmed (empty name
    ///   and empty email are both allowed).
    /// - Remainder after `>` is parsed as `<seconds> [<+hhmm>]`; missing timezone defaults to
    ///   `+0000`.
    pub fn parse(line: &str) -> Result<Self> {
        Self::parse_bytes(line.as_bytes())
    }

    fn parse_inner(line: &[u8]) -> Result<Self> {
        let gt = line
            .iter()
            .rposition(|&b| b == b'>')
            .ok_or_else(|| {
                Error::Corrupt(format!(
                    "identity line has no '>': {}",
                    String::from_utf8_lossy(line)
                ))
            })?;
        let lt = line[..gt]
            .iter()
            .rposition(|&b| b == b'<')
            .ok_or_else(|| {
                Error::Corrupt(format!(
                    "identity line has no '<': {}",
                    String::from_utf8_lossy(line)
                ))
            })?;

        // Trim trailing ASCII spaces/tabs between name and '<'.
        let mut name_end = lt;
        while name_end > 0 && matches!(line[name_end - 1], b' ' | b'\t') {
            name_end -= 1;
        }
        let name = String::from_utf8_lossy(&line[..name_end]).into_owned();
        let email = String::from_utf8_lossy(&line[lt + 1..gt]).into_owned();

        let tail = std::str::from_utf8(&line[gt + 1..])
            .map_err(|_| Error::Corrupt("identity timestamp is not UTF-8".into()))?
            .trim();
        let when = Timestamp::parse(tail)?;

        Ok(Signature {
            name,
            email,
            when,
            raw_line: None,
        })
    }

    fn format_canonical(&self) -> String {
        format!("{} <{}> {}", self.name, self.email, self.when.format())
    }

    /// Canonical identity line rendering (`Name <email> <seconds> <+hhmm>`).
    ///
    /// Note: when constructed via [`Signature::new`] or parsed from a canonical line, this
    /// matches the raw bytes exactly. Use [`Signature::to_bytes`] when serializing parsed
    /// commit/tag objects to preserve non-canonical lines byte-for-byte.
    pub fn format(&self) -> String {
        self.format_canonical()
    }

    /// Raw bytes for serialization (preserves original non-UTF-8 or non-canonical bytes when
    /// parsed from disk, otherwise renders canonical ASCII/UTF-8).
    pub fn to_bytes(&self) -> Vec<u8> {
        if let Some(raw) = &self.raw_line {
            raw.clone()
        } else {
            self.format_canonical().into_bytes()
        }
    }
}

/// Sanitizes an author/committer/tagger name or email by stripping characters Git forbids
/// (`<`, `>`, `\n`, `\r`, `\0`) and trimming leading/trailing CRUD characters (`.`, `,`, `:`, `;`,
/// `<`, `>`, `"`, `'`, whitespace) as Git's `strbuf_addstr_without_crud` does.
pub fn sanitize_ident_field(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let is_crud = |b: u8| -> bool {
        b <= 32 || matches!(b, b'.' | b',' | b':' | b';' | b'<' | b'>' | b'"' | b'\\' | b'\'')
    };
    let mut start = 0;
    let mut end = bytes.len();
    while start < end && is_crud(bytes[start]) {
        start += 1;
    }
    while end > start && is_crud(bytes[end - 1]) {
        end -= 1;
    }
    let slice = &raw[start..end];
    let mut out = String::with_capacity(slice.len());
    for ch in slice.chars() {
        match ch {
            '\n' | '\r' | '\0' | '<' | '>' => {}
            other => out.push(other),
        }
    }
    out
}

fn parse_tz(tz: &str) -> Option<i16> {
    let bytes = tz.as_bytes();
    if bytes.len() != 5 {
        return None;
    }
    let sign = match bytes[0] {
        b'+' => 1i16,
        b'-' => -1i16,
        _ => return None,
    };
    if bytes[1..].iter().any(|b| !b.is_ascii_digit()) {
        return None;
    }
    let hh = ((bytes[1] - b'0') as i16) * 10 + (bytes[2] - b'0') as i16;
    let mm = ((bytes[3] - b'0') as i16) * 10 + (bytes[4] - b'0') as i16;
    if hh > 99 || mm > 59 {
        return None;
    }
    Some(sign * (hh * 60 + mm))
}

fn format_tz(minutes: i16) -> String {
    let sign = if minutes < 0 { '-' } else { '+' };
    let abs = minutes.unsigned_abs();
    format!("{}{:02}{:02}", sign, abs / 60, abs % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signature_round_trip() {
        let line = "A U Thor <author@example.com> 1112911993 -0700";
        let sig = Signature::parse(line).expect("parse");
        assert_eq!(sig.name(), "A U Thor");
        assert_eq!(sig.email(), "author@example.com");
        assert_eq!(sig.when().seconds(), 1_112_911_993);
        assert_eq!(sig.when().tz_minutes(), -420);
        assert_eq!(sig.format(), line);
    }

    #[test]
    fn timestamp_formats_zero_offset() {
        let ts = Timestamp::new(0, 0);
        assert_eq!(ts.format(), "0 +0000");
        assert_eq!(Timestamp::parse("1700000000 +0900").expect("parse").tz_minutes(), 540);
        assert!(Timestamp::parse("nope +0000").is_err());
        assert!(Timestamp::parse("12 +99").is_err());
    }

    #[test]
    fn name_may_contain_spaces_and_angle_free_text() {
        let sig = Signature::parse("Some One <a@b> 1 +0000").expect("parse");
        assert_eq!(sig.name(), "Some One");
    }

    #[test]
    fn ident_edge_cases() {
        // Name containing '<'
        let sig = Signature::parse("Foo <Bar <foo@example.com> 1234567890 +0200").expect("lt in name");
        assert_eq!(sig.name(), "Foo <Bar");
        assert_eq!(sig.email(), "foo@example.com");
        assert_eq!(sig.when().seconds(), 1_234_567_890);
        assert_eq!(sig.when().tz_minutes(), 120);
        assert_eq!(sig.to_bytes(), b"Foo <Bar <foo@example.com> 1234567890 +0200");

        // Empty name (no leading space before '<')
        let sig = Signature::parse("<noname@example.com> 42 -0530").expect("empty name");
        assert_eq!(sig.name(), "");
        assert_eq!(sig.email(), "noname@example.com");
        assert_eq!(sig.when().seconds(), 42);
        assert_eq!(sig.when().tz_minutes(), -330);
        // Preserves raw bytes for round-tripping
        assert_eq!(sig.to_bytes(), b"<noname@example.com> 42 -0530");

        // Empty name with leading space
        let sig = Signature::parse(" <noname@example.com> 42 +0000").expect("space empty name");
        assert_eq!(sig.name(), "");
        assert_eq!(sig.email(), "noname@example.com");
        assert_eq!(sig.to_bytes(), b" <noname@example.com> 42 +0000");

        // Empty email
        let sig = Signature::parse("No Email <> 100 +0000").expect("empty email");
        assert_eq!(sig.name(), "No Email");
        assert_eq!(sig.email(), "");
        assert_eq!(sig.format(), "No Email <> 100 +0000");

        // Both empty name and empty email
        let sig = Signature::parse("<> 0 +0000").expect("both empty");
        assert_eq!(sig.name(), "");
        assert_eq!(sig.email(), "");
        assert_eq!(sig.when().seconds(), 0);
        assert_eq!(sig.to_bytes(), b"<> 0 +0000");

        // Missing timezone defaults to +0000, while preserving raw bytes
        let sig = Signature::parse("Legacy <old@example.com> 1112911993").expect("missing tz");
        assert_eq!(sig.when().seconds(), 1_112_911_993);
        assert_eq!(sig.when().tz_minutes(), 0);
        assert_eq!(sig.format(), "Legacy <old@example.com> 1112911993 +0000");
        assert_eq!(sig.to_bytes(), b"Legacy <old@example.com> 1112911993");

        // Negative unix timestamp
        let sig = Signature::parse("Pre Epoch <pre@example.com> -100 -0000").expect("neg ts");
        assert_eq!(sig.when().seconds(), -100);
        assert_eq!(sig.when().tz_minutes(), 0);
        assert_eq!(sig.to_bytes(), b"Pre Epoch <pre@example.com> -100 -0000");

        // Non-UTF-8 raw bytes round-trip cleanly without panic
        let raw = b"J\xf6rg <joerg@example.com> 1000 +0100";
        let sig = Signature::parse_bytes(raw).expect("latin1");
        assert_eq!(sig.email(), "joerg@example.com");
        assert_eq!(sig.to_bytes(), raw);
    }

    #[test]
    fn ident_rejects_malformed() {
        assert!(Signature::parse("no brackets 100 +0000").is_err());
        assert!(Signature::parse("only <open 100 +0000").is_err());
        assert!(Signature::parse("only close> 100 +0000").is_err());
        assert!(Signature::parse("Name <e@x>").is_err());
        assert!(Signature::parse("Name <e@x> notanumber +0000").is_err());
        assert!(Signature::parse("Name <e@x> 100 +1260").is_err()); // minutes >= 60
        assert!(Signature::parse("Name <e@x> 100 0000").is_err());  // missing sign
        assert!(Signature::parse("Name <e@x> 100 +0000 extra").is_err());
        assert!(Signature::parse("Name <e@x> 100 +abcd").is_err());
    }

    #[test]
    fn sanitize_ident_strips_crud_and_forbidden() {
        assert_eq!(sanitize_ident_field("  ..Alice <Bob>..  "), "Alice Bob");
        assert_eq!(sanitize_ident_field("\"user@example.com\";"), "user@example.com");
        assert_eq!(sanitize_ident_field("a\nb\rc\0d"), "abcd");
        assert_eq!(sanitize_ident_field("..."), "");
    }
}
