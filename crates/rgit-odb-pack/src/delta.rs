//! Pack delta encoding: header parsing and application.

use crate::error::{Error, Result};

/// Decoded delta header (`base_size`, `result_size`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaHeader {
    /// Size of the base object this delta applies to.
    pub base_size: u64,
    /// Size of the object produced by applying the delta.
    pub result_size: u64,
    /// Number of bytes consumed by the header.
    pub header_len: usize,
}

/// Parses the leading varint pair of a delta buffer.
pub fn parse_delta_header(_delta: &[u8]) -> Result<DeltaHeader> {
    Err(Error::Unimplemented("parse_delta_header"))
}

/// Applies `delta` to `base`, producing the reconstructed object payload.
///
/// Must reject deltas whose declared sizes disagree with the actual base/result lengths, and
/// must reject truncated instruction streams.
pub fn apply_delta(_base: &[u8], _delta: &[u8]) -> Result<Vec<u8>> {
    Err(Error::Unimplemented("apply_delta"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_type_is_constructible() {
        let h = DeltaHeader {
            base_size: 1,
            result_size: 2,
            header_len: 3,
        };
        assert_eq!(h.result_size, 2);
    }
}
