//! Streaming IEEE CRC32 (used by pack `.idx` v2 trailers and pack checksums).
//!
//! Uses a slice-by-8 scalar fallback and, on `aarch64` targets with ARMv8 CRC32 instructions,
//! hardware `std::arch::aarch64::__crc32*` intrinsics. Both paths are verified for byte-for-byte
//! parity.

const POLY: u32 = 0xedb8_8320;

const fn make_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut k = 0;
        while k < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ POLY;
            } else {
                crc >>= 1;
            }
            k += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }

    let mut t = 1usize;
    while t < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = (prev >> 8) ^ tables[0][(prev & 0xff) as usize];
            j += 1;
        }
        t += 1;
    }
    tables
}

static CRC32_TABLES: [[u32; 256]; 8] = make_tables();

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
    pub fn update(&mut self, data: &[u8]) {
        self.state = update_crc32(self.state, data);
    }

    /// Consumes the accumulator and returns the final CRC32 value.
    pub fn finish(self) -> u32 {
        self.state
    }
}

#[inline]
fn update_crc32(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: Runtime feature detection confirmed ARMv8 CRC32 instructions (`crc`).
            return unsafe { update_crc32_aarch64(crc, data) };
        }
    }
    update_crc32_scalar(crc, data)
}

/// Pure-safe slice-by-8 scalar CRC32 update.
pub(crate) fn update_crc32_scalar(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    let mut i = 0usize;
    let len = data.len();

    while i + 8 <= len {
        let lo = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]) ^ c;
        let hi = u32::from_le_bytes([data[i + 4], data[i + 5], data[i + 6], data[i + 7]]);
        c = CRC32_TABLES[7][(lo & 0xff) as usize]
            ^ CRC32_TABLES[6][((lo >> 8) & 0xff) as usize]
            ^ CRC32_TABLES[5][((lo >> 16) & 0xff) as usize]
            ^ CRC32_TABLES[4][((lo >> 24) & 0xff) as usize]
            ^ CRC32_TABLES[3][(hi & 0xff) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xff) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xff) as usize]
            ^ CRC32_TABLES[0][((hi >> 24) & 0xff) as usize];
        i += 8;
    }

    while i < len {
        c = CRC32_TABLES[0][((c ^ data[i] as u32) & 0xff) as usize] ^ (c >> 8);
        i += 1;
    }

    !c
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
pub(crate) unsafe fn update_crc32_aarch64(crc: u32, data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32b, __crc32d, __crc32h, __crc32w};

    let mut c = !crc;
    let mut i = 0usize;
    let len = data.len();

    while i + 8 <= len {
        let v = u64::from_le_bytes([
            data[i],
            data[i + 1],
            data[i + 2],
            data[i + 3],
            data[i + 4],
            data[i + 5],
            data[i + 6],
            data[i + 7],
        ]);
        c = __crc32d(c, v);
        i += 8;
    }
    if i + 4 <= len {
        let v = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        c = __crc32w(c, v);
        i += 4;
    }
    if i + 2 <= len {
        let v = u16::from_le_bytes([data[i], data[i + 1]]);
        c = __crc32h(c, v);
        i += 2;
    }
    if i < len {
        c = __crc32b(c, data[i]);
    }

    !c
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

    #[test]
    fn known_vectors() {
        assert_eq!(crc32(b""), 0x0000_0000);
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b"The quick brown fox jumps over the lazy dog"), 0x414f_a339);
        assert_eq!(crc32(&[0u8; 32]), 0x190a_55ad);
        assert_eq!(crc32(&[0xffu8; 32]), 0xff6c_ab0b);
    }

    #[test]
    fn streaming_chunk_invariance() {
        let data: Vec<u8> = (0..4099).map(|i| ((i * 131 + 7) & 0xff) as u8).collect();
        let expected = crc32(&data);
        for step in [1usize, 2, 3, 5, 7, 8, 9, 15, 16, 17, 63, 64, 257] {
            let mut c = Crc32::new();
            for chunk in data.chunks(step) {
                c.update(chunk);
            }
            assert_eq!(c.finish(), expected, "chunk size {}", step);
        }
    }

    #[test]
    fn hardware_scalar_parity() {
        let lengths = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 31, 32, 63, 64, 1000, 65537];
        let mut seed = 0x0123_4567_89ab_cdefu64;
        for &len in &lengths {
            let mut buf = Vec::with_capacity(len);
            for _ in 0..len {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                buf.push((seed >> 32) as u8);
            }
            let default_res = crc32(&buf);
            let scalar_res = update_crc32_scalar(0, &buf);
            assert_eq!(default_res, scalar_res, "parity mismatch at len {}", len);

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("crc") {
                let hw_res = unsafe { update_crc32_aarch64(0, &buf) };
                assert_eq!(hw_res, scalar_res, "explicit hw/scalar mismatch at len {}", len);
            }
        }
    }
}
