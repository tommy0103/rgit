//! Streaming SHA-1.
//!
//! Provides a pure-safe scalar implementation and, on `aarch64` targets with hardware SHA-1
//! support (`sha2` target feature), an accelerated `std::arch::aarch64` implementation.
//! Both paths produce byte-for-byte identical digests, verified by parity tests.

use crate::error::{Error, Result};

const INIT_STATE: [u32; 5] = [
    0x6745_2301,
    0xefcd_ab89,
    0x98ba_dcfe,
    0x1032_5476,
    0xc3d2_e1f0,
];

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
            state: INIT_STATE,
            buffer: [0u8; 64],
            buffered: 0,
            total_len: 0,
        }
    }

    /// Absorbs `data` into the hash state.
    pub fn update(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        let mut offset = 0;

        if self.buffered > 0 {
            let need = 64 - self.buffered;
            let take = need.min(data.len());
            self.buffer[self.buffered..self.buffered + take].copy_from_slice(&data[..take]);
            self.buffered += take;
            offset += take;
            if self.buffered == 64 {
                let block = self.buffer;
                compress_blocks(&mut self.state, &block);
                self.buffered = 0;
            }
        }

        let remaining = &data[offset..];
        let full_len = remaining.len() & !63;
        if full_len > 0 {
            compress_blocks(&mut self.state, &remaining[..full_len]);
            offset += full_len;
        }

        let tail = &data[offset..];
        if !tail.is_empty() {
            self.buffer[..tail.len()].copy_from_slice(tail);
            self.buffered = tail.len();
        }
    }

    /// Consumes the hasher and returns the 20-byte digest.
    pub fn finish(mut self) -> [u8; 20] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buffered] = 0x80;
        self.buffered += 1;

        if self.buffered > 56 {
            for b in &mut self.buffer[self.buffered..64] {
                *b = 0;
            }
            let block = self.buffer;
            compress_blocks(&mut self.state, &block);
            self.buffered = 0;
        }

        for b in &mut self.buffer[self.buffered..56] {
            *b = 0;
        }
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        compress_blocks(&mut self.state, &block);

        state_to_bytes(&self.state)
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

fn state_to_bytes(state: &[u32; 5]) -> [u8; 20] {
    let mut out = [0u8; 20];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[inline]
fn compress_blocks(state: &mut [u32; 5], blocks: &[u8]) {
    debug_assert_eq!(blocks.len() % 64, 0);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            // SAFETY: Runtime feature detection confirmed ARMv8 SHA-1 instructions (`sha2`).
            unsafe {
                compress_blocks_aarch64(state, blocks);
            }
            return;
        }
    }
    compress_blocks_scalar(state, blocks);
}

/// Pure-safe scalar SHA-1 block compression over one or more 64-byte blocks.
pub(crate) fn compress_blocks_scalar(state: &mut [u32; 5], blocks: &[u8]) {
    debug_assert_eq!(blocks.len() % 64, 0);
    for chunk in blocks.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];

        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ed9_eba1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1b_bcdcu32),
                _ => (b ^ c ^ d, 0xca62_c1d6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
    }
}

/// Pure-safe scalar one-shot SHA-1 (exposed internally for parity verification).
pub(crate) fn sha1_scalar(data: &[u8]) -> [u8; 20] {
    let mut state = INIT_STATE;
    let full = data.len() & !63;
    if full > 0 {
        compress_blocks_scalar(&mut state, &data[..full]);
    }
    let mut tail = [0u8; 64];
    let rem = &data[full..];
    tail[..rem.len()].copy_from_slice(rem);
    let mut idx = rem.len();
    tail[idx] = 0x80;
    idx += 1;
    if idx > 56 {
        compress_blocks_scalar(&mut state, &tail);
        tail = [0u8; 64];
    }
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress_blocks_scalar(&mut state, &tail);
    state_to_bytes(&state)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2")]
pub(crate) unsafe fn compress_blocks_aarch64(state: &mut [u32; 5], blocks: &[u8]) {
    use std::arch::aarch64::*;

    debug_assert_eq!(blocks.len() % 64, 0);

    let k0 = vdupq_n_u32(0x5a82_7999);
    let k1 = vdupq_n_u32(0x6ed9_eba1);
    let k2 = vdupq_n_u32(0x8f1b_bcdc);
    let k3 = vdupq_n_u32(0xca62_c1d6);

    let mut abcd = vld1q_u32(state.as_ptr());
    let mut e0 = state[4];

    for chunk in blocks.chunks_exact(64) {
        let ptr = chunk.as_ptr();
        let mut msg0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr)));
        let mut msg1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(16))));
        let mut msg2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(32))));
        let mut msg3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(48))));

        let abcd_saved = abcd;
        let e0_saved = e0;

        let mut tmp0 = vaddq_u32(msg0, k0);
        let mut tmp1 = vaddq_u32(msg1, k0);

        // Rounds 0..3
        let mut e1 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1cq_u32(abcd, e0, tmp0);
        msg0 = vsha1su0q_u32(msg0, msg1, msg2);

        // Rounds 4..7
        e0 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1cq_u32(abcd, e1, tmp1);
        tmp0 = vaddq_u32(msg2, k0);
        msg0 = vsha1su1q_u32(msg0, msg3);
        msg1 = vsha1su0q_u32(msg1, msg2, msg3);

        // Rounds 8..11
        e1 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1cq_u32(abcd, e0, tmp0);
        tmp1 = vaddq_u32(msg3, k0);
        msg1 = vsha1su1q_u32(msg1, msg0);
        msg2 = vsha1su0q_u32(msg2, msg3, msg0);

        // Rounds 12..15
        e0 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1cq_u32(abcd, e1, tmp1);
        tmp0 = vaddq_u32(msg0, k0);
        msg2 = vsha1su1q_u32(msg2, msg1);
        msg3 = vsha1su0q_u32(msg3, msg0, msg1);

        // Rounds 16..19
        e1 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1cq_u32(abcd, e0, tmp0);
        tmp1 = vaddq_u32(msg1, k1);
        msg3 = vsha1su1q_u32(msg3, msg2);
        msg0 = vsha1su0q_u32(msg0, msg1, msg2);

        // Rounds 20..23
        e0 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1pq_u32(abcd, e1, tmp1);
        tmp0 = vaddq_u32(msg2, k1);
        msg0 = vsha1su1q_u32(msg0, msg3);
        msg1 = vsha1su0q_u32(msg1, msg2, msg3);

        // Rounds 24..27
        e1 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1pq_u32(abcd, e0, tmp0);
        tmp1 = vaddq_u32(msg3, k1);
        msg1 = vsha1su1q_u32(msg1, msg0);
        msg2 = vsha1su0q_u32(msg2, msg3, msg0);

        // Rounds 28..31
        e0 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1pq_u32(abcd, e1, tmp1);
        tmp0 = vaddq_u32(msg0, k1);
        msg2 = vsha1su1q_u32(msg2, msg1);
        msg3 = vsha1su0q_u32(msg3, msg0, msg1);

        // Rounds 32..35
        e1 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1pq_u32(abcd, e0, tmp0);
        tmp1 = vaddq_u32(msg1, k1);
        msg3 = vsha1su1q_u32(msg3, msg2);
        msg0 = vsha1su0q_u32(msg0, msg1, msg2);

        // Rounds 36..39
        e0 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1pq_u32(abcd, e1, tmp1);
        tmp0 = vaddq_u32(msg2, k2);
        msg0 = vsha1su1q_u32(msg0, msg3);
        msg1 = vsha1su0q_u32(msg1, msg2, msg3);

        // Rounds 40..43
        e1 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1mq_u32(abcd, e0, tmp0);
        tmp1 = vaddq_u32(msg3, k2);
        msg1 = vsha1su1q_u32(msg1, msg0);
        msg2 = vsha1su0q_u32(msg2, msg3, msg0);

        // Rounds 44..47
        e0 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1mq_u32(abcd, e1, tmp1);
        tmp0 = vaddq_u32(msg0, k2);
        msg2 = vsha1su1q_u32(msg2, msg1);
        msg3 = vsha1su0q_u32(msg3, msg0, msg1);

        // Rounds 48..51
        e1 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1mq_u32(abcd, e0, tmp0);
        tmp1 = vaddq_u32(msg1, k2);
        msg3 = vsha1su1q_u32(msg3, msg2);
        msg0 = vsha1su0q_u32(msg0, msg1, msg2);

        // Rounds 52..55
        e0 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1mq_u32(abcd, e1, tmp1);
        tmp0 = vaddq_u32(msg2, k2);
        msg0 = vsha1su1q_u32(msg0, msg3);
        msg1 = vsha1su0q_u32(msg1, msg2, msg3);

        // Rounds 56..59
        e1 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1mq_u32(abcd, e0, tmp0);
        tmp1 = vaddq_u32(msg3, k3);
        msg1 = vsha1su1q_u32(msg1, msg0);
        msg2 = vsha1su0q_u32(msg2, msg3, msg0);

        // Rounds 60..63
        e0 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1pq_u32(abcd, e1, tmp1);
        tmp0 = vaddq_u32(msg0, k3);
        msg2 = vsha1su1q_u32(msg2, msg1);
        msg3 = vsha1su0q_u32(msg3, msg0, msg1);

        // Rounds 64..67
        e1 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1pq_u32(abcd, e0, tmp0);
        tmp1 = vaddq_u32(msg1, k3);
        msg3 = vsha1su1q_u32(msg3, msg2);

        // Rounds 68..71
        e0 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1pq_u32(abcd, e1, tmp1);
        tmp0 = vaddq_u32(msg2, k3);

        // Rounds 72..75
        e1 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1pq_u32(abcd, e0, tmp0);
        tmp1 = vaddq_u32(msg3, k3);

        // Rounds 76..79
        e0 = vsha1h_u32(vgetq_lane_u32(abcd, 0));
        abcd = vsha1pq_u32(abcd, e1, tmp1);

        abcd = vaddq_u32(abcd, abcd_saved);
        e0 = e0.wrapping_add(e0_saved);
    }

    vst1q_u32(state.as_mut_ptr(), abcd);
    state[4] = e0;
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

    fn to_hex(bytes: [u8; 20]) -> String {
        let mut s = String::with_capacity(40);
        for b in bytes {
            s.push(char::from_digit((b >> 4) as u32, 16).unwrap());
            s.push(char::from_digit((b & 0x0f) as u32, 16).unwrap());
        }
        s
    }

    #[test]
    fn hasher_starts_empty() {
        let h = Sha1::new();
        assert!(h.is_empty());
        assert_eq!(h.len(), 0);
    }

    #[test]
    fn known_vectors() {
        // FIPS 180-4 & RFC 3174 test vectors + Git empty blob/tree.
        assert_eq!(
            sha1_hex(b"").unwrap(),
            "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        );
        assert_eq!(
            sha1_hex(b"abc").unwrap(),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            sha1_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq").unwrap(),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
        assert_eq!(
            sha1_hex(b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu").unwrap(),
            "a49b2446a02c645bf419f995b67091253a04a259"
        );
        // 1,000,000 repetitions of 'a'
        let mut h = Sha1::new();
        let chunk = [b'a'; 1000];
        for _ in 0..1000 {
            h.update(&chunk);
        }
        assert_eq!(h.len(), 1_000_000);
        assert!(!h.is_empty());
        assert_eq!(
            to_hex(h.finish()),
            "34aa973cd4c4daa4f61eeb2bdbad27316534016f"
        );

        // Git empty blob ("blob 0\0") and empty tree ("tree 0\0")
        assert_eq!(
            sha1_hex(b"blob 0\0").unwrap(),
            "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
        );
        assert_eq!(
            sha1_hex(b"tree 0\0").unwrap(),
            "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
        );
    }

    #[test]
    fn streaming_chunk_boundary_invariance() {
        let mut data = Vec::with_capacity(4096);
        let mut x = 0x1234_5678_9abc_def0u64;
        for _ in 0..4096 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            data.push((x >> 33) as u8);
        }
        let expected = sha1(&data);
        for step in [1usize, 2, 3, 7, 13, 31, 55, 56, 57, 63, 64, 65, 127, 128, 257] {
            let mut h = Sha1::new();
            for chunk in data.chunks(step) {
                h.update(chunk);
            }
            assert_eq!(h.len(), data.len() as u64);
            assert_eq!(h.finish(), expected, "mismatch for chunk size {}", step);
        }
    }

    #[test]
    fn hardware_scalar_parity_edge_and_random_lengths() {
        let edge_lengths = [
            0usize, 1, 2, 3, 4, 15, 16, 31, 32, 54, 55, 56, 57, 58, 63, 64, 65, 119, 120, 127,
            128, 129, 191, 192, 193, 255, 256, 511, 512, 1023, 1024, 4096, 16384, 65537,
        ];
        let mut seed = 0xdead_beef_cafe_babeu64;
        for &len in &edge_lengths {
            let mut buf = Vec::with_capacity(len);
            for _ in 0..len {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                buf.push((seed >> 24) as u8);
            }
            let hw_or_default = sha1(&buf);
            let scalar = sha1_scalar(&buf);
            assert_eq!(hw_or_default, scalar, "parity mismatch at len {}", len);
        }

        // Also explicitly compare block compression directly on aarch64 when sha2 is present.
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("sha2") {
            let mut blocks = vec![0u8; 64 * 17];
            for (i, b) in blocks.iter_mut().enumerate() {
                *b = ((i * 73 + 19) & 0xff) as u8;
            }
            let mut s_hw = INIT_STATE;
            let mut s_sc = INIT_STATE;
            unsafe {
                compress_blocks_aarch64(&mut s_hw, &blocks);
            }
            compress_blocks_scalar(&mut s_sc, &blocks);
            assert_eq!(s_hw, s_sc);
        }
    }
}
