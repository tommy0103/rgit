//! Streaming SHA-1.
//!
//! Implementations MUST be byte-for-byte identical to the reference algorithm; a hardware
//! `std::arch::aarch64` fast path is permitted as long as a pure-safe scalar fallback exists
//! and both are covered by parity unit tests.

use crate::error::{Error, Result};

/// Incremental SHA-1 hasher.
#[derive(Clone, Debug)]
pub struct Sha1 {
    state: [u32; 5],
    buffer: [u8; 64],
    buffered: usize,
    total_len: u64,
}

impl Default for Sha1 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha1 {
    /// Creates a hasher primed with the SHA-1 initial state.
    pub fn new() -> Self {
        Sha1 {
            state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476, 0xc3d2_e1f0],
            buffer: [0u8; 64],
            buffered: 0,
            total_len: 0,
        }
    }

    /// Absorbs `data` into the hash state.
    pub fn update(&mut self, _data: &[u8]) {
        unimplemented!("rgit-hash-zlib: Sha1::update")
    }

    /// Consumes the hasher and returns the 20-byte digest.
    pub fn finish(self) -> [u8; 20] {
        unimplemented!("rgit-hash-zlib: Sha1::finish")
    }

    /// Number of bytes absorbed so far.
    pub fn len(&self) -> u64 {
        self.total_len
    }

    /// True when no bytes have been absorbed yet.
    pub fn is_empty(&self) -> bool {
        self.total_len == 0
    }
}

/// One-shot SHA-1 over `data`.
pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h = Sha1::new();
    h.update(data);
    h.finish()
}

/// SHA-1 over `data`, returning the digest as 40 lowercase hex characters.
pub fn sha1_hex(data: &[u8]) -> Result<String> {
    let digest = sha1(data);
    let mut out = String::with_capacity(40);
    for b in digest {
        out.push(char::from_digit((b >> 4) as u32, 16).ok_or(Error::Invalid("hex".into()))?);
        out.push(char::from_digit((b & 0x0f) as u32, 16).ok_or(Error::Invalid("hex".into()))?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hasher_starts_empty() {
        let h = Sha1::new();
        assert!(h.is_empty());
        assert_eq!(h.len(), 0);
    }
}
