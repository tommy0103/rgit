//! Zero-dependency cryptographic hashing (SHA-1), CRC32 and RFC 1950/1951 DEFLATE/zlib streams.
//!
//! This is the ONLY crate in the workspace permitted to use `std::arch::aarch64` hardware
//! intrinsics. Every accelerated routine MUST be paired with a pure-safe scalar fallback and
//! unit tests proving byte-for-byte parity. Inline assembly and foreign-function declarations
//! are forbidden across the whole workspace.
//!
//! ## Public surface (stable boundary for all higher crates)
//! - [`sha1`] / [`Sha1`]: streaming SHA-1 over arbitrary byte slices.
//! - [`crc32`] / [`Crc32`]: streaming IEEE CRC32 (pack `.idx` v2 trailer + pack checksum).
//! - [`inflate_zlib`] / [`inflate_raw`] / [`InflateStream`]: streaming DEFLATE decompression.
//! - [`deflate_zlib`] / [`deflate_raw`] / [`DeflateStream`]: streaming DEFLATE compression.
//! - [`CompressionLevel`]: coarse, allocation-free compression knob.

#![allow(dead_code)]

pub mod crc32;
pub mod error;
pub mod sha1;
pub mod zlib;

pub use crc32::{crc32, Crc32};
pub use error::{Error, Result};
pub use sha1::{sha1, Sha1};
pub use zlib::{
    deflate_raw, deflate_zlib, inflate_raw, inflate_zlib, CompressionLevel, DeflateStream,
    InflateStream,
};

/// Marker used by the CLI smoke path to prove the crate links.
pub fn crate_ready() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke() {
        assert!(crate_ready());
    }

    #[test]
    fn compression_level_round_trip() {
        for lvl in [
            CompressionLevel::Store,
            CompressionLevel::Fast,
            CompressionLevel::Default,
            CompressionLevel::Best,
        ] {
            assert!(lvl.as_u8() <= 9);
        }
    }
}
