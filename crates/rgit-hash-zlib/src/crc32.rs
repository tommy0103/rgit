//! Streaming IEEE CRC32 (used by pack `.idx` v2 trailers and pack checksums).

/// Incremental CRC32 (polynomial 0xEDB88320, the zlib/PNG variant).
#[derive(Clone, Debug)]
pub struct Crc32 {
    state: u32,
}

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32 {
    /// Creates a CRC32 accumulator with the standard initial value.
    pub fn new() -> Self {
        Crc32 { state: 0 }
    }

    /// Absorbs `data`.
    pub fn update(&mut self, _data: &[u8]) {
        unimplemented!("rgit-hash-zlib: Crc32::update")
    }

    /// Consumes the accumulator and returns the final CRC32 value.
    pub fn finish(self) -> u32 {
        unimplemented!("rgit-hash-zlib: Crc32::finish")
    }
}

/// One-shot CRC32 over `data`.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = Crc32::new();
    c.update(data);
    c.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulator_is_constructible() {
        let c = Crc32::new();
        assert_eq!(c.state, 0);
    }
}
