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
    pub fn parse(text: &str) -> Result<Self> {
        let mut it = text.split_whitespace();
        let secs = it
            .next()
            .ok_or_else(|| Error::BadNumber(text.to_string()))?
            .parse::<i64>()
            .map_err(|_| Error::BadNumber(text.to_string()))?;
        let tz = it.next().unwrap_or("+0000");
        let tz_minutes = parse_tz(tz).ok_or_else(|| Error::BadNumber(tz.to_string()))?;
        Ok(Timestamp {
            seconds: secs,
            tz_minutes,
        })
    }

    /// Canonical `"<seconds> <+hhmm>"` rendering.
    pub fn format(&self) -> String {
        format!("{} {}", self.seconds, format_tz(self.tz_minutes))
    }
}

/// An author/committer/tagger identity line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signature {
    name: String,
    email: String,
    when: Timestamp,
}

impl Signature {
    /// Builds a signature from its three parts.
    pub fn new(name: impl Into<String>, email: impl Into<String>, when: Timestamp) -> Self {
        Signature {
            name: name.into(),
            email: email.into(),
            when,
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

    /// Parses a full identity line: `Name <email> <seconds> <+hhmm>`.
    ///
    /// The name is everything before the first `<` with trailing spaces removed; the email runs
    /// to the next `>`; the remainder is the timestamp tail.
    pub fn parse(line: &str) -> Result<Self> {
        let lt = line
            .find('<')
            .ok_or_else(|| Error::Corrupt(format!("identity line has no '<': {}", line)))?;
        let gt_rel = line[lt + 1..]
            .find('>')
            .ok_or_else(|| Error::Corrupt(format!("identity line has no '>': {}", line)))?;
        let gt = lt + 1 + gt_rel;
        let name = line[..lt].trim_end().to_string();
        let email = line[lt + 1..gt].to_string();
        let when = Timestamp::parse(line[gt + 1..].trim())?;
        Ok(Signature { name, email, when })
    }

    /// Canonical identity line rendering.
    pub fn format(&self) -> String {
        format!("{} <{}> {}", self.name, self.email, self.when.format())
    }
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
    let hh = ((bytes[1] - b'0') as i16) * 10 + (bytes[2] - b'0') as i16;
    let mm = ((bytes[3] - b'0') as i16) * 10 + (bytes[4] - b'0') as i16;
    if hh > 99 || mm > 59 || bytes[1..].iter().any(|b| !b.is_ascii_digit()) {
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
}
