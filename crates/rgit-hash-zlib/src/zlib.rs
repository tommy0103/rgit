//! RFC 1950 (zlib) / RFC 1951 (raw DEFLATE) streaming compression and decompression.
//!
//! Hidden invariants the implementation must uphold:
//! - Inflate must be *streaming and bounded*: callers feed chunks and drain output, so a
//!   multi-hundred-megabyte pack entry never materializes the whole compressed input in heap.
//! - Inflate must reject trailing garbage after the zlib adler32 trailer and must surface
//!   [`crate::error::Error::Truncated`] when input ends mid-stream.
//! - Deflate must emit a stream that stock zlib/gzip readers accept (verified by round-trip
//!   and by cross-checking generated packs with the host toolchain).

use crate::error::{Error, Result};

/// Coarse compression knob; mapped onto DEFLATE strategy parameters internally.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressionLevel {
    /// No compression: stored (uncompressed) DEFLATE blocks only.
    Store,
    /// Fast greedy matching.
    Fast,
    /// Balanced default (what `git` uses for most objects).
    Default,
    /// Maximum effort / smallest output.
    Best,
}

impl CompressionLevel {
    /// zlib-compatible numeric level (`0` = store, `9` = best).
    pub fn as_u8(self) -> u8 {
        match self {
            CompressionLevel::Store => 0,
            CompressionLevel::Fast => 1,
            CompressionLevel::Default => 6,
            CompressionLevel::Best => 9,
        }
    }

    /// Parses a numeric level, clamping into the supported range.
    pub fn from_u8(level: u8) -> CompressionLevel {
        match level {
            0 => CompressionLevel::Store,
            1..=3 => CompressionLevel::Fast,
            4..=7 => CompressionLevel::Default,
            _ => CompressionLevel::Best,
        }
    }
}

/// Streaming zlib/DEFLATE decompressor.
#[derive(Debug, Default)]
pub struct InflateStream {
    raw: bool,
    finished: bool,
}

impl InflateStream {
    /// Creates a zlib-wrapped (RFC 1950) decompressor.
    pub fn new() -> Self {
        InflateStream {
            raw: false,
            finished: false,
        }
    }

    /// Creates a raw DEFLATE (RFC 1951) decompressor.
    pub fn new_raw() -> Self {
        InflateStream {
            raw: true,
            finished: false,
        }
    }

    /// Feeds `chunk` and returns whatever output became available.
    pub fn update(&mut self, _chunk: &[u8]) -> Result<Vec<u8>> {
        Err(Error::Unimplemented("InflateStream::update"))
    }

    /// Signals end of input; returns any remaining output and validates the trailer.
    pub fn finish(self) -> Result<Vec<u8>> {
        Err(Error::Unimplemented("InflateStream::finish"))
    }

    /// True once the final block and (for zlib) the adler32 trailer were consumed.
    pub fn is_finished(&self) -> bool {
        self.finished
    }
}

/// Streaming zlib/DEFLATE compressor.
#[derive(Debug)]
pub struct DeflateStream {
    level: CompressionLevel,
    raw: bool,
}

impl DeflateStream {
    /// Creates a zlib-wrapped (RFC 1950) compressor.
    pub fn new(level: CompressionLevel) -> Self {
        DeflateStream {
            level,
            raw: false,
        }
    }

    /// Creates a raw DEFLATE (RFC 1951) compressor.
    pub fn new_raw(level: CompressionLevel) -> Self {
        DeflateStream {
            level,
            raw: true,
        }
    }

    /// Feeds `chunk` and returns any compressed bytes that became available.
    pub fn update(&mut self, _chunk: &[u8]) -> Result<Vec<u8>> {
        Err(Error::Unimplemented("DeflateStream::update"))
    }

    /// Flushes the final block (and zlib trailer) and returns the remaining bytes.
    pub fn finish(self) -> Result<Vec<u8>> {
        Err(Error::Unimplemented("DeflateStream::finish"))
    }

    /// Level this stream was created with.
    pub fn level(&self) -> CompressionLevel {
        self.level
    }
}

/// Decompresses a complete zlib (RFC 1950) stream.
///
/// `size_hint` is an optional expected output length used only to pre-size buffers; it never
/// changes the decoded bytes.
pub fn inflate_zlib(input: &[u8], size_hint: Option<usize>) -> Result<Vec<u8>> {
    let mut s = InflateStream::new();
    let mut out = s.update(input)?;
    out.extend(s.finish()?);
    if let Some(hint) = size_hint {
        debug_assert!(hint <= out.len() || !out.is_empty());
    }
    Ok(out)
}

/// Decompresses a complete raw DEFLATE (RFC 1951) stream.
pub fn inflate_raw(input: &[u8], size_hint: Option<usize>) -> Result<Vec<u8>> {
    let mut s = InflateStream::new_raw();
    let mut out = s.update(input)?;
    out.extend(s.finish()?);
    if let Some(hint) = size_hint {
        debug_assert!(hint <= out.len() || !out.is_empty());
    }
    Ok(out)
}

/// Compresses `data` into a complete zlib (RFC 1950) stream.
pub fn deflate_zlib(data: &[u8], level: CompressionLevel) -> Result<Vec<u8>> {
    let mut s = DeflateStream::new(level);
    let mut out = s.update(data)?;
    out.extend(s.finish()?);
    Ok(out)
}

/// Compresses `data` into a complete raw DEFLATE (RFC 1951) stream.
pub fn deflate_raw(data: &[u8], level: CompressionLevel) -> Result<Vec<u8>> {
    let mut s = DeflateStream::new_raw(level);
    let mut out = s.update(data)?;
    out.extend(s.finish()?);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_mapping_is_stable() {
        assert_eq!(CompressionLevel::Store.as_u8(), 0);
        assert_eq!(CompressionLevel::Default.as_u8(), 6);
        assert_eq!(CompressionLevel::Best.as_u8(), 9);
        assert_eq!(CompressionLevel::from_u8(0), CompressionLevel::Store);
        assert_eq!(CompressionLevel::from_u8(2), CompressionLevel::Fast);
        assert_eq!(CompressionLevel::from_u8(6), CompressionLevel::Default);
        assert_eq!(CompressionLevel::from_u8(200), CompressionLevel::Best);
    }

    #[test]
    fn streams_are_constructible() {
        assert!(!InflateStream::new().is_finished());
        assert_eq!(DeflateStream::new(CompressionLevel::Best).level(), CompressionLevel::Best);
    }
}
