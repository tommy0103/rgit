//! Opaque 20-byte SHA-1 object identity.

use crate::error::{Error, Result};
use std::fmt;

/// A Git object id (SHA-1 digest). The byte representation is private.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ObjectId {
    bytes: [u8; 20],
}

impl ObjectId {
    /// Wraps a raw 20-byte digest.
    pub const fn from_bytes(bytes: [u8; 20]) -> Self {
        ObjectId { bytes }
    }

    /// Copies exactly 20 bytes into a new id.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != 20 {
            return Err(Error::BadHex(format!("expected 20 bytes, got {}", bytes.len())));
        }
        let mut out = [0u8; 20];
        out.copy_from_slice(bytes);
        Ok(ObjectId { bytes: out })
    }

    /// Parses a full 40-character hexadecimal object name (case-insensitive).
    pub fn from_hex(hex: &str) -> Result<Self> {
        let bytes = hex.as_bytes();
        if bytes.len() != 40 {
            return Err(Error::BadHex(hex.to_string()));
        }
        let mut out = [0u8; 20];
        for (i, chunk) in bytes.chunks(2).enumerate() {
            let hi = hex_val(chunk[0]).ok_or_else(|| Error::BadHex(hex.to_string()))?;
            let lo = hex_val(chunk[1]).ok_or_else(|| Error::BadHex(hex.to_string()))?;
            out[i] = (hi << 4) | lo;
        }
        Ok(ObjectId { bytes: out })
    }

    /// The all-zero id used to mean "no object" (e.g. reflog creation entries).
    pub const fn null() -> Self {
        ObjectId { bytes: [0u8; 20] }
    }

    /// True when this is the all-zero id.
    pub fn is_null(&self) -> bool {
        self.bytes == [0u8; 20]
    }

    /// Raw digest bytes.
    pub fn as_bytes(&self) -> &[u8; 20] {
        &self.bytes
    }

    /// 40 lowercase hexadecimal characters.
    pub fn to_hex(&self) -> String {
        const LUT: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(40);
        for b in self.bytes {
            s.push(LUT[(b >> 4) as usize] as char);
            s.push(LUT[(b & 0x0f) as usize] as char);
        }
        s
    }

    /// First `len` hexadecimal characters (clamped to 40).
    pub fn abbreviated(&self, len: usize) -> String {
        let mut s = self.to_hex();
        s.truncate(len.min(40));
        s
    }

    /// True when `prefix` (hex, possibly shorter than 40) matches the start of this id.
    pub fn starts_with_hex(&self, prefix: &str) -> bool {
        let p = prefix.as_bytes();
        if p.is_empty() || p.len() > 40 {
            return false;
        }
        for (i, c) in p.iter().enumerate() {
            let Some(v) = hex_val(*c) else { return false };
            let byte = self.bytes[i / 2];
            let expected = if i % 2 == 0 { byte >> 4 } else { byte & 0x0f };
            if v != expected {
                return false;
            }
        }
        true
    }
}

impl fmt::Display for ObjectId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl fmt::Debug for ObjectId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ObjectId({})", self.to_hex())
    }
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEX: &str = "0123456789abcdef0123456789abcdef01234567";

    #[test]
    fn hex_round_trip() {
        let id = ObjectId::from_hex(HEX).expect("parse");
        assert_eq!(id.to_hex(), HEX);
        assert_eq!(ObjectId::from_hex(&HEX.to_uppercase()).expect("parse upper"), id);
    }

    #[test]
    fn rejects_bad_hex() {
        assert!(ObjectId::from_hex("abc").is_err());
        assert!(ObjectId::from_hex(&"z".repeat(40)).is_err());
    }

    #[test]
    fn null_and_prefix() {
        assert!(ObjectId::null().is_null());
        assert_eq!(ObjectId::null().to_hex(), "0".repeat(40));
        let id = ObjectId::from_hex(HEX).expect("parse");
        assert!(id.starts_with_hex("0123"));
        assert!(!id.starts_with_hex("0124"));
        assert!(!id.starts_with_hex(""));
    }

    #[test]
    fn ordering_is_bytewise() {
        let a = ObjectId::from_hex(&"0".repeat(40)).expect("a");
        let b = ObjectId::from_hex(&"1".repeat(40)).expect("b");
        assert!(a < b);
    }
}
