//! Pack delta encoding: header parsing, delta application, and block-indexed delta generation.
//!
//! Git's pack delta format consists of:
//! 1. Two little-endian 7-bit varints (`base_size`, `result_size`).
//! 2. A sequence of instructions:
//!    - Copy (`cmd & 0x80 != 0`): low 4 bits select up to 4 little-endian offset bytes (`off0..3`),
//!      next 3 bits select up to 3 little-endian size bytes (`sz0..2`). A decoded copy size of `0`
//!      represents `0x10000` (65,536 bytes).
//!    - Insert (`cmd & 0x80 == 0 && cmd != 0`): copies the next `cmd` (`1..=127`) literal bytes
//!      from the delta stream to the output.
//!    - Opcode `0x00` is reserved and rejected.
//!
//! For encoding, [`DeltaIndex`] builds a fixed-stride 16-byte fingerprint index over a base buffer
//! with bounded bucket chains so `PackWriter` can index each sliding-window candidate once and
//! generate compact Git deltas with early abort when exceeding `max_delta_size`.

use crate::error::{Error, Result};

/// Minimum and stride size for block fingerprints (matches Git's `RABIN_WINDOW` = 16).
const BLOCK_SIZE: usize = 16;

/// Maximum chain entries stored per hash bucket to guarantee bounded O(1) lookup time even on
/// pathological repetitive bases.
const MAX_BUCKET_CHAIN: usize = 64;

/// Maximum copy size encodable in a single Git copy instruction (24-bit max: 0x00ff_ffff, or
/// 0x10000 when size==0). We cap individual copy instructions at 0x00ff_ffff (~16 MiB).
const MAX_COPY_LEN: usize = 0x00ff_ffff;

/// Maximum literal bytes in a single Git insert instruction.
const MAX_INSERT_LEN: usize = 127;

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

/// Decodes one little-endian 7-bit varint from `input[pos..]`, advancing `pos`.
#[inline]
fn decode_varint(input: &[u8], pos: &mut usize) -> Result<u64> {
    let mut val: u64 = 0;
    let mut shift: u32 = 0;

    loop {
        if *pos >= input.len() {
            return Err(Error::Corrupt("truncated delta header varint".into()));
        }
        let byte = input[*pos];
        *pos += 1;

        let low = (byte & 0x7f) as u64;
        if shift >= 64 || (shift == 63 && low > 1) {
            return Err(Error::Corrupt("delta header varint overflow".into()));
        }
        val |= low << shift;

        if byte & 0x80 == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

/// Encodes a little-endian 7-bit varint into `out`.
#[inline]
fn encode_varint(mut val: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Parses the leading varint pair of a delta buffer.
pub fn parse_delta_header(delta: &[u8]) -> Result<DeltaHeader> {
    let mut pos = 0usize;
    let base_size = decode_varint(delta, &mut pos)?;
    let result_size = decode_varint(delta, &mut pos)?;
    Ok(DeltaHeader {
        base_size,
        result_size,
        header_len: pos,
    })
}

/// Applies `delta` to `base`, producing the reconstructed object payload.
///
/// Rejects deltas whose declared sizes disagree with the actual base/result lengths, reserved
/// opcode `0`, out-of-bounds base copies, output overflow, and truncated instruction streams.
pub fn apply_delta(base: &[u8], delta: &[u8]) -> Result<Vec<u8>> {
    let header = parse_delta_header(delta)?;

    if base.len() as u64 != header.base_size {
        return Err(Error::Corrupt(format!(
            "delta base size mismatch: expected {}, got {}",
            header.base_size,
            base.len()
        )));
    }

    let result_size = usize::try_from(header.result_size).map_err(|_| {
        Error::Corrupt(format!(
            "delta result size {} exceeds platform usize",
            header.result_size
        ))
    })?;

    // Cap initial reservation so a corrupt header claiming gigabytes cannot OOM before validation.
    let initial_cap = result_size.min(1024 * 1024);
    let mut out = Vec::with_capacity(initial_cap);
    let mut pos = header.header_len;

    while pos < delta.len() {
        let cmd = delta[pos];
        pos += 1;

        if cmd & 0x80 != 0 {
            // Copy from base.
            let mut cp_off: usize = 0;
            let mut cp_size: usize = 0;

            if cmd & 0x01 != 0 {
                if pos >= delta.len() {
                    return Err(Error::Corrupt("truncated delta copy offset byte 0".into()));
                }
                cp_off |= delta[pos] as usize;
                pos += 1;
            }
            if cmd & 0x02 != 0 {
                if pos >= delta.len() {
                    return Err(Error::Corrupt("truncated delta copy offset byte 1".into()));
                }
                cp_off |= (delta[pos] as usize) << 8;
                pos += 1;
            }
            if cmd & 0x04 != 0 {
                if pos >= delta.len() {
                    return Err(Error::Corrupt("truncated delta copy offset byte 2".into()));
                }
                cp_off |= (delta[pos] as usize) << 16;
                pos += 1;
            }
            if cmd & 0x08 != 0 {
                if pos >= delta.len() {
                    return Err(Error::Corrupt("truncated delta copy offset byte 3".into()));
                }
                cp_off |= (delta[pos] as usize) << 24;
                pos += 1;
            }

            if cmd & 0x10 != 0 {
                if pos >= delta.len() {
                    return Err(Error::Corrupt("truncated delta copy size byte 0".into()));
                }
                cp_size |= delta[pos] as usize;
                pos += 1;
            }
            if cmd & 0x20 != 0 {
                if pos >= delta.len() {
                    return Err(Error::Corrupt("truncated delta copy size byte 1".into()));
                }
                cp_size |= (delta[pos] as usize) << 8;
                pos += 1;
            }
            if cmd & 0x40 != 0 {
                if pos >= delta.len() {
                    return Err(Error::Corrupt("truncated delta copy size byte 2".into()));
                }
                cp_size |= (delta[pos] as usize) << 16;
                pos += 1;
            }

            if cp_size == 0 {
                cp_size = 0x10000;
            }

            let cp_end = cp_off.checked_add(cp_size).ok_or_else(|| {
                Error::Corrupt("delta copy offset + size overflow".into())
            })?;
            if cp_end > base.len() {
                return Err(Error::Corrupt(format!(
                    "delta copy range {}..{} out of base bounds ({})",
                    cp_off,
                    cp_end,
                    base.len()
                )));
            }

            let new_out_len = out.len().checked_add(cp_size).ok_or_else(|| {
                Error::Corrupt("delta output length overflow".into())
            })?;
            if new_out_len > result_size {
                return Err(Error::Corrupt(format!(
                    "delta output exceeds declared result size {}",
                    result_size
                )));
            }

            out.extend_from_slice(&base[cp_off..cp_end]);
        } else if cmd != 0 {
            // Insert literal bytes from delta stream.
            let insert_len = cmd as usize;
            let src_end = pos.checked_add(insert_len).ok_or_else(|| {
                Error::Corrupt("delta insert length overflow".into())
            })?;
            if src_end > delta.len() {
                return Err(Error::Corrupt(format!(
                    "truncated delta insert payload: need {} bytes, have {}",
                    insert_len,
                    delta.len() - pos
                )));
            }

            let new_out_len = out.len().checked_add(insert_len).ok_or_else(|| {
                Error::Corrupt("delta output length overflow".into())
            })?;
            if new_out_len > result_size {
                return Err(Error::Corrupt(format!(
                    "delta output exceeds declared result size {}",
                    result_size
                )));
            }

            out.extend_from_slice(&delta[pos..src_end]);
            pos = src_end;
        } else {
            return Err(Error::Corrupt("reserved delta opcode 0".into()));
        }
    }

    if out.len() != result_size {
        return Err(Error::Corrupt(format!(
            "delta result size mismatch: expected {}, produced {}",
            result_size,
            out.len()
        )));
    }

    Ok(out)
}

// ============================================================================
// Block-indexed delta encoder
// ============================================================================

/// Computes a fast 64-bit fingerprint of a 16-byte block (FNV-1a mixed with avalanche finalizer).
#[inline]
fn hash_block16(block: &[u8]) -> u64 {
    debug_assert!(block.len() >= BLOCK_SIZE);
    let lo = u64::from_le_bytes([
        block[0], block[1], block[2], block[3], block[4], block[5], block[6], block[7],
    ]);
    let hi = u64::from_le_bytes([
        block[8], block[9], block[10], block[11], block[12], block[13], block[14], block[15],
    ]);
    let mut h = lo.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ hi.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 30;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    h
}

/// Reusable fixed-stride 16-byte block index over a base buffer for fast delta creation.
///
/// `PackWriter` can construct a `DeltaIndex` once per sliding-window slot and test multiple
/// target objects against the same base without re-indexing it.
#[derive(Clone, Debug)]
pub struct DeltaIndex<'a> {
    base: &'a [u8],
    /// Mask (`buckets.len() - 1`) for power-of-two hash table.
    mask: usize,
    /// Per-bucket index into `entries` (u32::MAX means empty).
    head: Vec<u32>,
    /// Flat chain storage: `(block_offset, fingerprint, next_entry)`.
    entries: Vec<IndexEntry>,
}

#[derive(Clone, Copy, Debug)]
struct IndexEntry {
    offset: u32,
    hash: u64,
    next: u32,
}

const EMPTY_SLOT: u32 = u32::MAX;

impl<'a> DeltaIndex<'a> {
    /// Builds a fixed-stride 16-byte block index over `base`.
    ///
    /// Bases larger than `u32::MAX` only index the leading `u32::MAX` prefix (Git copy offsets
    /// are 32-bit unsigned integers).
    pub fn new(base: &'a [u8]) -> Self {
        let indexable_len = base.len().min(u32::MAX as usize);
        let num_blocks = indexable_len / BLOCK_SIZE;

        if num_blocks == 0 {
            return DeltaIndex {
                base,
                mask: 0,
                head: Vec::new(),
                entries: Vec::new(),
            };
        }

        // Choose a power-of-two table size with load factor <= 0.5.
        let min_buckets = (num_blocks * 2).max(16);
        let bucket_count = min_buckets.next_power_of_two();
        let mask = bucket_count - 1;

        let mut head = vec![EMPTY_SLOT; bucket_count];
        let mut bucket_lens = vec![0u16; bucket_count];
        let mut entries = Vec::with_capacity(num_blocks);

        // Index non-overlapping 16-byte blocks in forward order, capping chain length per bucket.
        // We skip the final block if it would overlap, matching Git's fixed-stride indexing.
        let mut off = 0usize;
        while off + BLOCK_SIZE <= indexable_len {
            let h = hash_block16(&base[off..off + BLOCK_SIZE]);
            let bucket = (h as usize) & mask;
            if (bucket_lens[bucket] as usize) < MAX_BUCKET_CHAIN {
                let entry_idx = entries.len() as u32;
                entries.push(IndexEntry {
                    offset: off as u32,
                    hash: h,
                    next: head[bucket],
                });
                head[bucket] = entry_idx;
                bucket_lens[bucket] += 1;
            }
            off += BLOCK_SIZE;
        }

        DeltaIndex {
            base,
            mask,
            head,
            entries,
        }
    }

    /// The underlying base slice.
    pub fn base(&self) -> &'a [u8] {
        self.base
    }

    /// Generates a Git delta stream transforming `self.base` into `target`.
    ///
    /// Returns `None` if `max_delta_size` is set and the resulting delta would exceed it.
    pub fn create_delta(&self, target: &[u8], max_delta_size: Option<usize>) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(target.len().clamp(32, 4096));
        encode_varint(self.base.len() as u64, &mut out);
        encode_varint(target.len() as u64, &mut out);

        if let Some(limit) = max_delta_size {
            if out.len() > limit {
                return None;
            }
        }

        if target.is_empty() {
            return Some(out);
        }

        // Fast path: if base has no indexed blocks (< 16 bytes), emit literals only.
        if self.head.is_empty() {
            emit_inserts(target, &mut out, max_delta_size)?;
            return Some(out);
        }

        let base = self.base;
        let base_limit = base.len().min(u32::MAX as usize);
        let mut pos = 0usize;
        let mut pending_lit_start = 0usize;

        while pos + BLOCK_SIZE <= target.len() {
            let h = hash_block16(&target[pos..pos + BLOCK_SIZE]);
            let bucket = (h as usize) & self.mask;

            let mut best_off = 0usize;
            let mut best_len = 0usize;
            let mut best_back = 0usize;

            let mut cur = self.head[bucket];
            while cur != EMPTY_SLOT {
                let entry = self.entries[cur as usize];
                cur = entry.next;

                if entry.hash != h {
                    continue;
                }

                let cand_off = entry.offset as usize;
                // Verify the 16-byte anchor actually matches before extending.
                if base[cand_off..cand_off + BLOCK_SIZE] != target[pos..pos + BLOCK_SIZE] {
                    continue;
                }

                // Extend backwards into pending unmatched literals (up to start of pending run).
                let max_back = (pos - pending_lit_start).min(cand_off);
                let mut back = 0usize;
                while back < max_back && base[cand_off - back - 1] == target[pos - back - 1] {
                    back += 1;
                }

                // Extend forwards as far as bytes match.
                let mut fwd = BLOCK_SIZE;
                let max_fwd = (base_limit - cand_off).min(target.len() - pos);
                while fwd + 8 <= max_fwd
                    && base[cand_off + fwd..cand_off + fwd + 8]
                        == target[pos + fwd..pos + fwd + 8]
                {
                    fwd += 8;
                }
                while fwd < max_fwd && base[cand_off + fwd] == target[pos + fwd] {
                    fwd += 1;
                }

                let total_len = back + fwd;
                if total_len > best_len {
                    best_len = total_len;
                    best_off = cand_off - back;
                    best_back = back;
                    // Early out if we matched to the end of target or a huge block.
                    if pos + fwd == target.len() || total_len >= 4096 {
                        break;
                    }
                }
            }

            if best_len >= BLOCK_SIZE {
                let match_target_start = pos - best_back;
                if match_target_start > pending_lit_start {
                    emit_inserts(
                        &target[pending_lit_start..match_target_start],
                        &mut out,
                        max_delta_size,
                    )?;
                }

                emit_copy(best_off, best_len, &mut out, max_delta_size)?;
                pos = match_target_start + best_len;
                pending_lit_start = pos;
            } else {
                // No match at this position; advance by 1 byte.
                // Check budget eagerly against worst-case pending literal cost so doomed deltas
                // abort early.
                pos += 1;
                if let Some(limit) = max_delta_size {
                    let pending_len = pos - pending_lit_start;
                    let pending_cost = pending_len + pending_len.div_ceil(MAX_INSERT_LEN);
                    if out.len() + pending_cost > limit {
                        return None;
                    }
                }
            }
        }

        if pending_lit_start < target.len() {
            emit_inserts(&target[pending_lit_start..], &mut out, max_delta_size)?;
        }

        if let Some(limit) = max_delta_size {
            if out.len() > limit {
                return None;
            }
        }

        Some(out)
    }
}

/// Generates a compact, valid Git delta stream transforming `base` into `target`.
///
/// Returns `None` when `max_delta_size` is provided and no delta within that byte budget is found.
pub fn create_delta(base: &[u8], target: &[u8], max_delta_size: Option<usize>) -> Option<Vec<u8>> {
    let index = DeltaIndex::new(base);
    index.create_delta(target, max_delta_size)
}

/// Emits one or more Git insert instructions (up to 127 bytes each), aborting early on budget.
fn emit_inserts(mut slice: &[u8], out: &mut Vec<u8>, max_delta_size: Option<usize>) -> Option<()> {
    while !slice.is_empty() {
        let take = slice.len().min(MAX_INSERT_LEN);
        if let Some(limit) = max_delta_size {
            if out.len() + 1 + take > limit {
                return None;
            }
        }
        out.push(take as u8);
        out.extend_from_slice(&slice[..take]);
        slice = &slice[take..];
    }
    Some(())
}

/// Emits one or more Git copy instructions for `base[offset..offset + len]`.
fn emit_copy(
    mut offset: usize,
    mut len: usize,
    out: &mut Vec<u8>,
    max_delta_size: Option<usize>,
) -> Option<()> {
    while len > 0 {
        let chunk = len.min(MAX_COPY_LEN);
        let mut cmd: u8 = 0x80;
        let mut buf = [0u8; 8];
        let mut n = 1usize;

        if offset & 0x0000_00ff != 0 {
            cmd |= 0x01;
            buf[n] = (offset & 0xff) as u8;
            n += 1;
        }
        if offset & 0x0000_ff00 != 0 {
            cmd |= 0x02;
            buf[n] = ((offset >> 8) & 0xff) as u8;
            n += 1;
        }
        if offset & 0x00ff_0000 != 0 {
            cmd |= 0x04;
            buf[n] = ((offset >> 16) & 0xff) as u8;
            n += 1;
        }
        if offset & 0xff00_0000 != 0 {
            cmd |= 0x08;
            buf[n] = ((offset >> 24) & 0xff) as u8;
            n += 1;
        }

        // Size 0x10000 (65536) is encoded compactly by omitting all size bytes (size == 0).
        if chunk != 0x10000 {
            if chunk & 0x00_00ff != 0 {
                cmd |= 0x10;
                buf[n] = (chunk & 0xff) as u8;
                n += 1;
            }
            if chunk & 0x00_ff00 != 0 {
                cmd |= 0x20;
                buf[n] = ((chunk >> 8) & 0xff) as u8;
                n += 1;
            }
            if chunk & 0xff_0000 != 0 {
                cmd |= 0x40;
                buf[n] = ((chunk >> 16) & 0xff) as u8;
                n += 1;
            }
        }

        buf[0] = cmd;

        if let Some(limit) = max_delta_size {
            if out.len() + n > limit {
                return None;
            }
        }

        out.extend_from_slice(&buf[..n]);
        offset += chunk;
        len -= chunk;
    }
    Some(())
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

    #[test]
    fn parse_delta_header_edge_cases() {
        // Zero sizes.
        let h = parse_delta_header(&[0x00, 0x00]).expect("zeros");
        assert_eq!(
            h,
            DeltaHeader {
                base_size: 0,
                result_size: 0,
                header_len: 2,
            }
        );

        // Multi-byte varints: 128 = [0x80, 0x01], 0x12345 = [0xc5, 0xc6, 0x04].
        let mut buf = Vec::new();
        encode_varint(128, &mut buf);
        encode_varint(0x12345, &mut buf);
        buf.push(0x99); // trailing instruction byte
        let h = parse_delta_header(&buf).expect("multi-byte");
        assert_eq!(h.base_size, 128);
        assert_eq!(h.result_size, 0x12345);
        assert_eq!(h.header_len, 5);

        // Maximum u64 varint (10 bytes: nine 0xff bytes + 0x01).
        let mut max_buf = Vec::new();
        encode_varint(u64::MAX, &mut max_buf);
        encode_varint(42, &mut max_buf);
        let h = parse_delta_header(&max_buf).expect("u64::MAX");
        assert_eq!(h.base_size, u64::MAX);
        assert_eq!(h.result_size, 42);
        assert_eq!(h.header_len, 11);

        // Overflow: 10th byte with value > 1 (e.g. 0x02).
        let overflow = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02, 0x00];
        assert!(matches!(parse_delta_header(&overflow), Err(Error::Corrupt(_))));

        // Overflow: 11 continuation bytes.
        let overflow2 = [0x80; 11];
        assert!(matches!(parse_delta_header(&overflow2), Err(Error::Corrupt(_))));

        // Truncated headers.
        assert!(matches!(parse_delta_header(&[]), Err(Error::Corrupt(_))));
        assert!(matches!(parse_delta_header(&[0x80]), Err(Error::Corrupt(_))));
        assert!(matches!(parse_delta_header(&[0x05]), Err(Error::Corrupt(_))));
        assert!(matches!(parse_delta_header(&[0x05, 0x81]), Err(Error::Corrupt(_))));
    }

    #[test]
    fn apply_delta_inserts_copies_64k_zero_size_and_chains() {
        // Pure insert.
        let mut delta = Vec::new();
        encode_varint(0, &mut delta);
        encode_varint(5, &mut delta);
        delta.push(5);
        delta.extend_from_slice(b"hello");
        assert_eq!(apply_delta(b"", &delta).expect("insert"), b"hello");

        // Copy + insert + copy.
        let base = b"The quick brown fox jumps over the lazy dog.";
        let mut delta = Vec::new();
        encode_varint(base.len() as u64, &mut delta);
        encode_varint(10 + 4 + 4, &mut delta);
        // Copy "The quick " (off=0, len=10): cmd = 0x80 | 0x10 (size byte 0 only)
        delta.extend_from_slice(&[0x90, 10]);
        // Insert "red "
        delta.push(4);
        delta.extend_from_slice(b"red ");
        // Copy "fox." -> actually "fox " (off=16, len=4): cmd = 0x80 | 0x01 | 0x10
        delta.extend_from_slice(&[0x91, 16, 4]);
        assert_eq!(
            apply_delta(base, &delta).expect("copy+insert+copy"),
            b"The quick red fox "
        );

        // 64 KiB copy encoded with size == 0 (no size bytes set, cmd == 0x80).
        let big_base: Vec<u8> = (0..70_000).map(|i| (i * 31 % 251) as u8).collect();
        let mut delta64k = Vec::new();
        encode_varint(big_base.len() as u64, &mut delta64k);
        encode_varint(0x10000 + 3, &mut delta64k);
        // Copy 0x10000 bytes from offset 100 (0x0064): cmd = 0x80 | 0x01 (off0=100, size=0 => 65536).
        delta64k.extend_from_slice(&[0x81, 100]);
        // Insert 3 trailing bytes.
        delta64k.extend_from_slice(&[3, b'E', b'N', b'D']);
        let reconstructed = apply_delta(&big_base, &delta64k).expect("64k copy");
        assert_eq!(reconstructed.len(), 0x10000 + 3);
        assert_eq!(&reconstructed[..0x10000], &big_base[100..100 + 0x10000]);
        assert_eq!(&reconstructed[0x10000..], b"END");

        // Multi-step chain: v0 -> v1 -> v2 -> v3.
        let v0 = b"line 1\nline 2\nline 3\nline 4\nline 5\n".to_vec();
        let v1 = b"line 1\nline TWO\nline 3\nline 4\nline 5\n".to_vec();
        let v2 = b"HEADER\nline 1\nline TWO\nline 3\nline 4\nline 5\n".to_vec();
        let v3 = b"HEADER\nline 1\nline TWO\nline 4\nline 5\nFOOTER\n".to_vec();

        let d01 = create_delta(&v0, &v1, None).expect("d01");
        let d12 = create_delta(&v1, &v2, None).expect("d12");
        let d23 = create_delta(&v2, &v3, None).expect("d23");

        let r1 = apply_delta(&v0, &d01).expect("r1");
        let r2 = apply_delta(&r1, &d12).expect("r2");
        let r3 = apply_delta(&r2, &d23).expect("r3");
        assert_eq!(r1, v1);
        assert_eq!(r2, v2);
        assert_eq!(r3, v3);
    }

    #[test]
    fn apply_delta_strict_error_detection() {
        let base = b"abcdefghij";

        // 1. Base size mismatch.
        let mut d = vec![];
        encode_varint(5, &mut d);
        encode_varint(0, &mut d);
        assert!(matches!(apply_delta(base, &d), Err(Error::Corrupt(_))));

        // 2. Result size mismatch (produced fewer bytes than declared).
        let mut d = vec![];
        encode_varint(base.len() as u64, &mut d);
        encode_varint(5, &mut d);
        d.extend_from_slice(&[2, b'a', b'b']);
        assert!(matches!(apply_delta(base, &d), Err(Error::Corrupt(_))));

        // 3. Output overflow (copy/insert exceeds declared result_size).
        let mut d = vec![];
        encode_varint(base.len() as u64, &mut d);
        encode_varint(2, &mut d);
        d.extend_from_slice(&[3, b'a', b'b', b'c']);
        assert!(matches!(apply_delta(base, &d), Err(Error::Corrupt(_))));

        // 4. Reserved opcode 0.
        let mut d = vec![];
        encode_varint(base.len() as u64, &mut d);
        encode_varint(0, &mut d);
        d.push(0x00);
        assert!(matches!(apply_delta(base, &d), Err(Error::Corrupt(_))));

        // 5. Out-of-bounds copy from base.
        let mut d = vec![];
        encode_varint(base.len() as u64, &mut d);
        encode_varint(5, &mut d);
        // off=8, size=5 -> 8..13 > 10
        d.extend_from_slice(&[0x91, 8, 5]);
        assert!(matches!(apply_delta(base, &d), Err(Error::Corrupt(_))));

        // 6. Truncated copy operands (offset/size bytes missing).
        for flag in [0x01u8, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40] {
            let mut d = vec![];
            encode_varint(base.len() as u64, &mut d);
            encode_varint(1, &mut d);
            d.push(0x80 | flag);
            assert!(
                matches!(apply_delta(base, &d), Err(Error::Corrupt(_))),
                "flag 0x{:02x} should reject truncated operand",
                flag
            );
        }

        // 7. Truncated insert payload.
        let mut d = vec![];
        encode_varint(base.len() as u64, &mut d);
        encode_varint(5, &mut d);
        d.extend_from_slice(&[5, b'a', b'b']); // only 2 of 5 bytes present
        assert!(matches!(apply_delta(base, &d), Err(Error::Corrupt(_))));
    }

    #[test]
    fn create_delta_round_trip_compression_and_budget() {
        // Empty -> empty, empty -> non-empty, non-empty -> empty.
        for (base, target) in [
            (&b""[..], &b""[..]),
            (&b""[..], &b"short text"[..]),
            (&b"some base data"[..], &b""[..]),
            (&b"tiny"[..], &b"tiny"[..]),
        ] {
            let d = create_delta(base, target, None).expect("delta");
            assert_eq!(apply_delta(base, &d).expect("apply"), target);
        }

        // Multi-KiB similar buffers (simulating edited source file of ~64 KiB + edits).
        let mut base = Vec::with_capacity(80_000);
        for line in 0..2000 {
            base.extend_from_slice(
                format!("fn sample_function_{:04}(x: usize) -> usize {{ x + {} }}\n", line, line)
                    .as_bytes(),
            );
        }
        let mut target = base.clone();
        // Prepend a comment, replace a middle section, append a footer.
        let mut edited = b"// Edited header comment added at top of file\n".to_vec();
        edited.extend_from_slice(&target[..20_000]);
        edited.extend_from_slice(b"// Middle patch inserted here!\n");
        edited.extend_from_slice(&target[20_500..60_000]);
        edited.extend_from_slice(&target[60_000..]);
        edited.extend_from_slice(b"// Trailing footer line\n");
        target = edited;

        let index = DeltaIndex::new(&base);
        let delta = index.create_delta(&target, None).expect("delta");
        let reconstructed = apply_delta(&base, &delta).expect("apply");
        assert_eq!(reconstructed, target);

        // Compression ratio check: delta must be tiny compared to ~110 KiB target.
        assert!(
            delta.len() < 512,
            "expected compact delta (< 512 B) for minor edits on {} B buffer, got {} B",
            target.len(),
            delta.len()
        );

        // Identical large buffer (> 64 KiB) exercises 0x10000 copy encoding and huge matches.
        let identical_delta = index.create_delta(&base, None).expect("identical delta");
        assert_eq!(apply_delta(&base, &identical_delta).expect("apply identical"), base);
        assert!(
            identical_delta.len() < 32,
            "identical buffer delta should be just header + copy, got {} B",
            identical_delta.len()
        );

        // max_delta_size cutoff: exact budget succeeds, budget - 1 returns None.
        let exact = index.create_delta(&target, Some(delta.len()));
        assert_eq!(exact.as_deref(), Some(delta.as_slice()));
        let too_small = index.create_delta(&target, Some(delta.len() - 1));
        assert!(too_small.is_none());

        // Completely unrelated incompressible buffer aborts cleanly under tight budget.
        let mut random_target = Vec::with_capacity(4096);
        let mut s: u32 = 0x55aa_1234;
        for _ in 0..4096 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            random_target.push((s >> 24) as u8);
        }
        assert!(index.create_delta(&random_target, Some(512)).is_none());
        let full_random = index.create_delta(&random_target, None).expect("unbounded");
        assert_eq!(apply_delta(&base, &full_random).expect("apply random"), random_target);
    }

    #[test]
    fn create_delta_handles_repetitive_and_shifted_blocks() {
        // Pathological all-identical base exercises MAX_BUCKET_CHAIN cap without hanging.
        let base = vec![b'A'; 4096];
        let mut target = vec![b'A'; 4096];
        target[2000] = b'B';
        let delta = create_delta(&base, &target, None).expect("repetitive delta");
        assert_eq!(apply_delta(&base, &delta).expect("apply repetitive"), target);
        assert!(delta.len() < 64);

        // Non-16-byte-aligned shift in target: backward extension should absorb the misaligned prefix.
        let base2: Vec<u8> = (0..2048).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
        let mut target2 = b"PREFIX!".to_vec(); // 7 bytes (unaligned!)
        target2.extend_from_slice(&base2);
        let delta2 = create_delta(&base2, &target2, None).expect("shifted delta");
        assert_eq!(apply_delta(&base2, &delta2).expect("apply shifted"), target2);
        // High-offset (> 64 KiB) copy exercising multi-byte offset and multi-byte size encoding.
        let mut big_base = vec![0u8; 100_000];
        let mut prng: u64 = 0x9e37_79b9_7f4a_7c15;
        for b in &mut big_base {
            prng = prng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (prng >> 32) as u8;
        }
        let target_slice = &big_base[70_000..90_000];
        let d_hi = create_delta(&big_base, target_slice, None).expect("high offset delta");
        assert_eq!(apply_delta(&big_base, &d_hi).expect("apply high offset"), target_slice);
        assert!(d_hi.len() < 32, "expected single copy instruction, got {} B", d_hi.len());

        // Exact 0x10000 (65536) byte copy from a 16-byte aligned base offset emits compact size==0.
        let aligned_off = 12_352; // 12352 % 16 == 0
        let exact_64k = &big_base[aligned_off..aligned_off + 0x10000];
        let d_64k = create_delta(&big_base, exact_64k, None).expect("exact 64k delta");
        assert_eq!(apply_delta(&big_base, &d_64k).expect("apply 64k"), exact_64k);
        // Header (3 bytes base + 3 bytes target) + copy cmd (1 + 2 offset bytes, 0 size bytes) = 9 B.
        assert_eq!(d_64k.len(), 9, "expected exact compact size==0 copy");
        assert_eq!(d_64k[6] & 0xf0, 0x80, "size bits must be 0 for 0x10000 copy");

        // Unaligned 0x10000 byte copy also extends backwards to cover the whole slice in 1 copy.
        let unaligned_64k = &big_base[12_345..12_345 + 0x10000];
        let d_unaligned = create_delta(&big_base, unaligned_64k, None).expect("unaligned 64k");
        assert_eq!(
            apply_delta(&big_base, &d_unaligned).expect("apply unaligned 64k"),
            unaligned_64k
        );
        assert_eq!(d_unaligned.len(), 9, "backward extension should produce single 64k copy");
        assert_eq!(d_unaligned[6] & 0xf0, 0x80);
    }
}
