//! RFC 1950 (zlib) / RFC 1951 (raw DEFLATE) streaming compression and decompression.
//!
//! Hidden invariants upheld by this module:
//! - Inflate is *streaming and bounded*: callers feed chunks and drain output, keeping a fixed
//!   32 KiB sliding window rather than buffering the whole compressed input or output stream.
//! - Inflate rejects trailing garbage after the stream end (both zlib and raw) unless explicitly
//!   used via `update_into`, and reports [`Error::Truncated`] if input ends prematurely.
//! - Deflate emits RFC 1950/1951 streams accepted by stock zlib readers across all
//!   [`CompressionLevel`] settings (stored, fixed Huffman, and dynamic Huffman blocks).

use crate::error::{Error, Result};

// ============================================================================
// Constants & RFC 1951 tables
// ============================================================================

const WINDOW_SIZE: usize = 32768;
const WINDOW_MASK: usize = WINDOW_SIZE - 1;
const MIN_MATCH: usize = 3;
const MAX_MATCH: usize = 258;
const MAX_BITS: usize = 15;

// Length codes 257..=285 -> base length and extra bits.
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

// Distance codes 0..=29 -> base distance and extra bits.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

// Code-length alphabet order (RFC 1951 section 3.2.7).
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

// ============================================================================
// Adler-32 checksum (RFC 1950)
// ============================================================================

const ADLER_MOD: u32 = 65521;
// Maximum bytes processed before modulo reduction without u32 overflow of s2.
const ADLER_NMAX: usize = 5552;

#[derive(Clone, Debug)]
struct Adler32 {
    s1: u32,
    s2: u32,
}

impl Adler32 {
    fn new() -> Self {
        Adler32 { s1: 1, s2: 0 }
    }

    fn update(&mut self, data: &[u8]) {
        let mut s1 = self.s1;
        let mut s2 = self.s2;
        for chunk in data.chunks(ADLER_NMAX) {
            let mut i = 0;
            let len = chunk.len();
            while i + 8 <= len {
                s1 += chunk[i] as u32;
                s2 += s1;
                s1 += chunk[i + 1] as u32;
                s2 += s1;
                s1 += chunk[i + 2] as u32;
                s2 += s1;
                s1 += chunk[i + 3] as u32;
                s2 += s1;
                s1 += chunk[i + 4] as u32;
                s2 += s1;
                s1 += chunk[i + 5] as u32;
                s2 += s1;
                s1 += chunk[i + 6] as u32;
                s2 += s1;
                s1 += chunk[i + 7] as u32;
                s2 += s1;
                i += 8;
            }
            while i < len {
                s1 += chunk[i] as u32;
                s2 += s1;
                i += 1;
            }
            s1 %= ADLER_MOD;
            s2 %= ADLER_MOD;
        }
        self.s1 = s1;
        self.s2 = s2;
    }

    fn finish(&self) -> u32 {
        (self.s2 << 16) | self.s1
    }
}

// ============================================================================
// Public CompressionLevel
// ============================================================================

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

// ============================================================================
// Huffman decoder (two-level lookup table for fast streaming inflate)
// ============================================================================

const FAST_BITS: u32 = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;
const FAST_MASK: u32 = (FAST_SIZE as u32) - 1;

/// Entry encoding:
/// - `0`: invalid code
/// - bit 15 clear: leaf entry; bits 0..11 = symbol, bits 11..15 = code length (1..=15)
/// - bit 15 set: sub-table pointer; bits 0..11 = sub-table offset in `sub`, bits 11..15 = sub_bits (1..=6)
#[derive(Clone, Debug)]
struct HuffmanDecoder {
    fast: Box<[u16; FAST_SIZE]>,
    sub: Vec<u16>,
    max_bits: u32,
}

impl Default for HuffmanDecoder {
    fn default() -> Self {
        HuffmanDecoder {
            fast: Box::new([0u16; FAST_SIZE]),
            sub: Vec::new(),
            max_bits: 0,
        }
    }
}

fn reverse_bits(mut code: u32, bits: u32) -> u32 {
    let mut rev = 0u32;
    for _ in 0..bits {
        rev = (rev << 1) | (code & 1);
        code >>= 1;
    }
    rev
}

impl HuffmanDecoder {
    fn build(lengths: &[u8], allow_empty: bool) -> Result<Self> {
        let mut count = [0u32; MAX_BITS + 1];
        let mut max_bits = 0usize;
        for &len in lengths {
            let l = len as usize;
            if l > MAX_BITS {
                return Err(Error::Corrupt("huffman code length > 15".into()));
            }
            if l > 0 {
                count[l] += 1;
                if l > max_bits {
                    max_bits = l;
                }
            }
        }

        if max_bits == 0 {
            if allow_empty {
                return Ok(Self::default());
            } else {
                return Err(Error::Corrupt("empty huffman alphabet".into()));
            }
        }

        // Check for oversubscribed / incomplete Huffman tree (RFC 1951).
        let mut left: i32 = 1;
        for &c in &count[1..=MAX_BITS] {
            left <<= 1;
            left -= c as i32;
            if left < 0 {
                return Err(Error::Corrupt("oversubscribed huffman tree".into()));
            }
        }
        // An incomplete tree is only valid if there is a single symbol with length 1 (RFC 1951 / zlib).
        if left > 0 && !(max_bits == 1 && count[1] == 1 && allow_empty) {
            // Note: zlib allows single-code trees for distance (and sometimes literal/length) tables.
            let total_codes: u32 = count[1..=MAX_BITS].iter().sum();
            if !(total_codes == 1 && max_bits == 1) {
                return Err(Error::Corrupt("incomplete huffman tree".into()));
            }
        }

        let mut next_code = [0u32; MAX_BITS + 1];
        let mut code = 0u32;
        for bits in 1..=MAX_BITS {
            code = (code + count[bits - 1]) << 1;
            next_code[bits] = code;
        }

        let mut fast = Box::new([0u16; FAST_SIZE]);
        let mut sub = Vec::new();

        // First determine which prefixes need sub-tables and their required width.
        let mut sub_bits_for_prefix = [0u8; FAST_SIZE];
        let mut codes_per_sym: Vec<(u16, u8, u32)> = Vec::with_capacity(lengths.len());

        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let c = next_code[len as usize];
            next_code[len as usize] += 1;
            let rev = reverse_bits(c, len as u32);
            codes_per_sym.push((sym as u16, len, rev));
            if (len as u32) > FAST_BITS {
                let prefix = (rev & FAST_MASK) as usize;
                let extra = len - (FAST_BITS as u8);
                if extra > sub_bits_for_prefix[prefix] {
                    sub_bits_for_prefix[prefix] = extra;
                }
            }
        }

        // Allocate sub-tables.
        for prefix in 0..FAST_SIZE {
            let sb = sub_bits_for_prefix[prefix];
            if sb > 0 {
                let offset = sub.len();
                if offset >= 2048 {
                    return Err(Error::Corrupt("huffman sub-table overflow".into()));
                }
                let size = 1usize << sb;
                sub.resize(offset + size, 0u16);
                fast[prefix] = 0x8000 | ((sb as u16) << 11) | (offset as u16);
            }
        }

        // Populate fast table and sub-tables.
        for &(sym, len, rev) in &codes_per_sym {
            let entry = ((len as u16) << 11) | sym;
            if (len as u32) <= FAST_BITS {
                let step = 1usize << len;
                let mut idx = rev as usize;
                while idx < FAST_SIZE {
                    fast[idx] = entry;
                    idx += step;
                }
            } else {
                let prefix = (rev & FAST_MASK) as usize;
                let meta = fast[prefix];
                let sb = ((meta >> 11) & 0x0f) as u32;
                let offset = (meta & 0x07ff) as usize;
                let sub_len = (len as u32) - FAST_BITS;
                let sub_code = (rev >> FAST_BITS) as usize;
                let sub_size = 1usize << sb;
                let step = 1usize << sub_len;
                let mut idx = sub_code;
                while idx < sub_size {
                    sub[offset + idx] = entry;
                    idx += step;
                }
            }
        }

        Ok(HuffmanDecoder {
            fast,
            sub,
            max_bits: max_bits as u32,
        })
    }

    fn fixed_litlen() -> Self {
        let mut lengths = [0u8; 288];
        for b in &mut lengths[0..144] {
            *b = 8;
        }
        for b in &mut lengths[144..256] {
            *b = 9;
        }
        for b in &mut lengths[256..280] {
            *b = 7;
        }
        for b in &mut lengths[280..288] {
            *b = 8;
        }
        Self::build(&lengths, false).expect("valid fixed litlen table")
    }

    fn fixed_dist() -> Self {
        let lengths = [5u8; 32];
        Self::build(&lengths, false).expect("valid fixed dist table")
    }

    /// Decodes one symbol using bits currently in `bitbuf` (`nbits` valid bits).
    /// Returns `Ok(Some((sym, consumed_bits)))` if enough bits are present,
    /// `Ok(None)` if more input bits are needed, or `Err(Corrupt)` on an invalid code.
    #[inline]
    fn decode(&self, bitbuf: u64, nbits: u32) -> Result<Option<(u16, u32)>> {
        if self.max_bits == 0 {
            return Err(Error::Corrupt("symbol in empty huffman table".into()));
        }
        if nbits == 0 {
            return Ok(None);
        }
        let entry = self.fast[(bitbuf as u32 & FAST_MASK) as usize];
        if entry == 0 {
            if nbits < self.max_bits {
                return Ok(None);
            }
            return Err(Error::Corrupt("invalid huffman code".into()));
        }
        if entry & 0x8000 == 0 {
            let bits = (entry >> 11) as u32;
            if nbits < bits {
                return Ok(None);
            }
            return Ok(Some((entry & 0x07ff, bits)));
        }

        // Sub-table lookup.
        if nbits <= FAST_BITS {
            return Ok(None);
        }
        let sb = ((entry >> 11) & 0x0f) as u32;
        let offset = (entry & 0x07ff) as usize;
        let sub_mask = (1u32 << sb) - 1;
        let sub_idx = ((bitbuf >> FAST_BITS) as u32 & sub_mask) as usize;
        let sub_entry = self.sub[offset + sub_idx];
        if sub_entry == 0 {
            if nbits < FAST_BITS + sb {
                return Ok(None);
            }
            return Err(Error::Corrupt("invalid long huffman code".into()));
        }
        let bits = (sub_entry >> 11) as u32;
        if nbits < bits {
            return Ok(None);
        }
        Ok(Some((sub_entry & 0x07ff, bits)))
    }
}

// ============================================================================
// Streaming Inflate state machine
// ============================================================================

#[derive(Debug)]
enum InflateState {
    ZlibHeader {
        buf: [u8; 2],
        have: usize,
    },
    BlockHeader,
    StoredLen {
        buf: [u8; 4],
        have: usize,
    },
    StoredCopy {
        remaining: usize,
    },
    DynamicCounts,
    DynamicCodeLengths {
        hlit: usize,
        hdist: usize,
        hclen: usize,
        idx: usize,
        cl_lens: [u8; 19],
    },
    DynamicTables {
        hlit: usize,
        hdist: usize,
        cl_dec: HuffmanDecoder,
        lens: Vec<u8>,
        pending_sym: Option<u16>,
    },
    DecodeLitLen,
    DecodeLenExtra {
        base: u16,
        extra: u8,
    },
    DecodeDist {
        length: usize,
    },
    DecodeDistExtra {
        length: usize,
        base: u16,
        extra: u8,
    },
    ZlibTrailer {
        buf: [u8; 4],
        have: usize,
    },
    Done,
}

/// Streaming zlib/DEFLATE decompressor.
///
/// Maintains a bounded 32 KiB sliding window and decodes incrementally across arbitrary
/// chunk boundaries without buffering the full compressed input.
#[derive(Debug)]
pub struct InflateStream {
    raw: bool,
    finished: bool,
    state: InflateState,
    bfinal: bool,
    bitbuf: u64,
    nbits: u32,
    litlen: HuffmanDecoder,
    dist: HuffmanDecoder,
    window: Box<[u8; WINDOW_SIZE]>,
    win_pos: usize,
    win_filled: usize,
    adler: Adler32,
    total_in: u64,
    total_out: u64,
}

impl Default for InflateStream {
    fn default() -> Self {
        Self::new()
    }
}

impl InflateStream {
    /// Creates a zlib-wrapped (RFC 1950) decompressor.
    pub fn new() -> Self {
        Self::new_inner(false)
    }

    /// Creates a raw DEFLATE (RFC 1951) decompressor.
    pub fn new_raw() -> Self {
        Self::new_inner(true)
    }

    fn new_inner(raw: bool) -> Self {
        InflateStream {
            raw,
            finished: false,
            state: if raw {
                InflateState::BlockHeader
            } else {
                InflateState::ZlibHeader {
                    buf: [0; 2],
                    have: 0,
                }
            },
            bfinal: false,
            bitbuf: 0,
            nbits: 0,
            litlen: HuffmanDecoder::default(),
            dist: HuffmanDecoder::default(),
            window: Box::new([0u8; WINDOW_SIZE]),
            win_pos: 0,
            win_filled: 0,
            adler: Adler32::new(),
            total_in: 0,
            total_out: 0,
        }
    }

    /// Total compressed input bytes consumed so far (exact end of stream once `is_finished()`).
    pub fn total_in(&self) -> u64 {
        self.total_in
    }

    /// Total uncompressed output bytes produced so far.
    pub fn total_out(&self) -> u64 {
        self.total_out
    }

    /// Feeds `chunk` and returns whatever output became available.
    ///
    /// Rejects trailing garbage bytes after the end of the compressed stream.
    pub fn update(&mut self, chunk: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let consumed = self.update_into(chunk, &mut out)?;
        if consumed < chunk.len() {
            return Err(Error::Corrupt(format!(
                "trailing garbage ({} bytes) after compressed stream",
                chunk.len() - consumed
            )));
        }
        Ok(out)
    }

    /// Feeds `chunk`, appending decoded bytes to `out` and returning how many bytes of `chunk`
    /// were consumed. Stops immediately at the end of the compressed stream without treating
    /// subsequent bytes in `chunk` as an error (useful for back-to-back streams in Git packs).
    pub fn update_into(&mut self, chunk: &[u8], out: &mut Vec<u8>) -> Result<usize> {
        let mut pos = 0usize;
        let out_start = out.len();
        // Bytes already buffered inside `self.bitbuf` before this call started.
        let initial_buffered_bytes = (self.nbits / 8) as usize;

        loop {
            match &mut self.state {
                InflateState::Done => {
                    self.finished = true;
                    break;
                }

                InflateState::ZlibHeader { buf, have } => {
                    while *have < 2 && pos < chunk.len() {
                        buf[*have] = chunk[pos];
                        *have += 1;
                        pos += 1;
                        self.total_in += 1;
                    }
                    if *have < 2 {
                        break;
                    }
                    let cmf = buf[0];
                    let flg = buf[1];
                    let cm = cmf & 0x0f;
                    let cinfo = cmf >> 4;
                    if cm != 8 {
                        return Err(Error::Corrupt(format!("unsupported zlib CM {}", cm)));
                    }
                    if cinfo > 7 {
                        return Err(Error::Corrupt(format!(
                            "invalid zlib window size CINFO {}",
                            cinfo
                        )));
                    }
                    let check = ((cmf as u16) << 8) | (flg as u16);
                    if !check.is_multiple_of(31) {
                        return Err(Error::Corrupt("zlib header FCHECK failed".into()));
                    }
                    if flg & 0x20 != 0 {
                        return Err(Error::Corrupt("zlib preset dictionary unsupported".into()));
                    }
                    self.state = InflateState::BlockHeader;
                }

                InflateState::BlockHeader => {
                    while self.nbits < 3 && pos < chunk.len() {
                        self.bitbuf |= (chunk[pos] as u64) << self.nbits;
                        self.nbits += 8;
                        pos += 1;
                        self.total_in += 1;
                    }
                    if self.nbits < 3 {
                        break;
                    }
                    self.bfinal = (self.bitbuf & 1) != 0;
                    let btype = ((self.bitbuf >> 1) & 3) as u8;
                    self.bitbuf >>= 3;
                    self.nbits -= 3;

                    match btype {
                        0 => {
                            // Align to byte boundary.
                            let drop = self.nbits & 7;
                            self.bitbuf >>= drop;
                            self.nbits -= drop;
                            // Drain any full bytes already sitting in bitbuf into StoredLen.
                            let mut buf = [0u8; 4];
                            let mut have = 0;
                            while self.nbits >= 8 && have < 4 {
                                buf[have] = (self.bitbuf & 0xff) as u8;
                                self.bitbuf >>= 8;
                                self.nbits -= 8;
                                have += 1;
                            }
                            self.state = InflateState::StoredLen { buf, have };
                        }
                        1 => {
                            self.litlen = HuffmanDecoder::fixed_litlen();
                            self.dist = HuffmanDecoder::fixed_dist();
                            self.state = InflateState::DecodeLitLen;
                        }
                        2 => {
                            self.state = InflateState::DynamicCounts;
                        }
                        _ => {
                            return Err(Error::Corrupt("reserved DEFLATE block type 3".into()));
                        }
                    }
                }

                InflateState::StoredLen { buf, have } => {
                    while *have < 4 && self.nbits >= 8 {
                        buf[*have] = (self.bitbuf & 0xff) as u8;
                        self.bitbuf >>= 8;
                        self.nbits -= 8;
                        *have += 1;
                    }
                    while *have < 4 && pos < chunk.len() {
                        buf[*have] = chunk[pos];
                        *have += 1;
                        pos += 1;
                        self.total_in += 1;
                    }
                    if *have < 4 {
                        break;
                    }
                    let len = u16::from_le_bytes([buf[0], buf[1]]);
                    let nlen = u16::from_le_bytes([buf[2], buf[3]]);
                    if len != !nlen {
                        return Err(Error::Corrupt("stored block LEN/NLEN mismatch".into()));
                    }
                    if len == 0 {
                        self.finish_block();
                    } else {
                        self.state = InflateState::StoredCopy {
                            remaining: len as usize,
                        };
                    }
                }

                InflateState::StoredCopy { remaining } => {
                    // First drain any buffered whole bytes from bitbuf.
                    while *remaining > 0 && self.nbits >= 8 {
                        let b = (self.bitbuf & 0xff) as u8;
                        self.bitbuf >>= 8;
                        self.nbits -= 8;
                        out.push(b);
                        self.window[self.win_pos] = b;
                        self.win_pos = (self.win_pos + 1) & WINDOW_MASK;
                        if self.win_filled < WINDOW_SIZE {
                            self.win_filled += 1;
                        }
                        self.total_out += 1;
                        *remaining -= 1;
                    }
                    if *remaining == 0 {
                        self.finish_block();
                        continue;
                    }
                    if pos >= chunk.len() {
                        break;
                    }
                    let take = (*remaining).min(chunk.len() - pos);
                    let slice = &chunk[pos..pos + take];
                    out.extend_from_slice(slice);
                    copy_into_window(&mut self.window, &mut self.win_pos, &mut self.win_filled, slice);
                    pos += take;
                    self.total_in += take as u64;
                    self.total_out += take as u64;
                    *remaining -= take;
                    if *remaining == 0 {
                        self.finish_block();
                    }
                }

                InflateState::DynamicCounts => {
                    while self.nbits < 14 && pos < chunk.len() {
                        self.bitbuf |= (chunk[pos] as u64) << self.nbits;
                        self.nbits += 8;
                        pos += 1;
                        self.total_in += 1;
                    }
                    if self.nbits < 14 {
                        break;
                    }
                    let hlit = (self.bitbuf & 0x1f) as usize + 257;
                    let hdist = ((self.bitbuf >> 5) & 0x1f) as usize + 1;
                    let hclen = ((self.bitbuf >> 10) & 0x0f) as usize + 4;
                    self.bitbuf >>= 14;
                    self.nbits -= 14;

                    if hlit > 286 || hdist > 30 {
                        return Err(Error::Corrupt(format!(
                            "invalid dynamic header counts hlit={} hdist={}",
                            hlit, hdist
                        )));
                    }

                    self.state = InflateState::DynamicCodeLengths {
                        hlit,
                        hdist,
                        hclen,
                        idx: 0,
                        cl_lens: [0u8; 19],
                    };
                }

                InflateState::DynamicCodeLengths {
                    hlit,
                    hdist,
                    hclen,
                    idx,
                    cl_lens,
                } => {
                    let mut need_more = false;
                    while *idx < *hclen {
                        while self.nbits < 3 && pos < chunk.len() {
                            self.bitbuf |= (chunk[pos] as u64) << self.nbits;
                            self.nbits += 8;
                            pos += 1;
                            self.total_in += 1;
                        }
                        if self.nbits < 3 {
                            need_more = true;
                            break;
                        }
                        cl_lens[CL_ORDER[*idx]] = (self.bitbuf & 7) as u8;
                        self.bitbuf >>= 3;
                        self.nbits -= 3;
                        *idx += 1;
                    }
                    if need_more {
                        break;
                    }
                    let cl_dec = HuffmanDecoder::build(cl_lens, false)?;
                    let hlit_v = *hlit;
                    let hdist_v = *hdist;
                    self.state = InflateState::DynamicTables {
                        hlit: hlit_v,
                        hdist: hdist_v,
                        cl_dec,
                        lens: Vec::with_capacity(hlit_v + hdist_v),
                        pending_sym: None,
                    };
                }

                InflateState::DynamicTables {
                    hlit,
                    hdist,
                    cl_dec,
                    lens,
                    pending_sym,
                } => {
                    let total = *hlit + *hdist;
                    let mut need_more = false;
                    while lens.len() < total {
                        // Refill bitbuf up to 56 bits.
                        while self.nbits <= 56 && pos < chunk.len() {
                            self.bitbuf |= (chunk[pos] as u64) << self.nbits;
                            self.nbits += 8;
                            pos += 1;
                            self.total_in += 1;
                        }

                        let sym = if let Some(s) = *pending_sym {
                            s
                        } else {
                            match cl_dec.decode(self.bitbuf, self.nbits)? {
                                Some((s, bits)) => {
                                    self.bitbuf >>= bits;
                                    self.nbits -= bits;
                                    s
                                }
                                None => {
                                    need_more = true;
                                    break;
                                }
                            }
                        };

                        match sym {
                            0..=15 => {
                                lens.push(sym as u8);
                                *pending_sym = None;
                            }
                            16 => {
                                if self.nbits < 2 {
                                    *pending_sym = Some(sym);
                                    need_more = true;
                                    break;
                                }
                                let repeat = (self.bitbuf & 3) as usize + 3;
                                self.bitbuf >>= 2;
                                self.nbits -= 2;
                                *pending_sym = None;
                                let prev = *lens.last().ok_or_else(|| {
                                    Error::Corrupt("code 16 with no previous length".into())
                                })?;
                                if lens.len() + repeat > total {
                                    return Err(Error::Corrupt(
                                        "dynamic code lengths overflow".into(),
                                    ));
                                }
                                lens.resize(lens.len() + repeat, prev);
                            }
                            17 => {
                                if self.nbits < 3 {
                                    *pending_sym = Some(sym);
                                    need_more = true;
                                    break;
                                }
                                let repeat = (self.bitbuf & 7) as usize + 3;
                                self.bitbuf >>= 3;
                                self.nbits -= 3;
                                *pending_sym = None;
                                if lens.len() + repeat > total {
                                    return Err(Error::Corrupt(
                                        "dynamic code lengths overflow".into(),
                                    ));
                                }
                                lens.resize(lens.len() + repeat, 0);
                            }
                            18 => {
                                if self.nbits < 7 {
                                    *pending_sym = Some(sym);
                                    need_more = true;
                                    break;
                                }
                                let repeat = (self.bitbuf & 0x7f) as usize + 11;
                                self.bitbuf >>= 7;
                                self.nbits -= 7;
                                *pending_sym = None;
                                if lens.len() + repeat > total {
                                    return Err(Error::Corrupt(
                                        "dynamic code lengths overflow".into(),
                                    ));
                                }
                                lens.resize(lens.len() + repeat, 0);
                            }
                            _ => {
                                return Err(Error::Corrupt(format!(
                                    "invalid code-length symbol {}",
                                    sym
                                )));
                            }
                        }
                    }

                    if need_more {
                        break;
                    }

                    let hlit_v = *hlit;
                    if lens[256] == 0 {
                        return Err(Error::Corrupt("missing end-of-block symbol 256".into()));
                    }
                    let litlen = HuffmanDecoder::build(&lens[..hlit_v], false)?;
                    let dist = HuffmanDecoder::build(&lens[hlit_v..], true)?;
                    self.litlen = litlen;
                    self.dist = dist;
                    self.state = InflateState::DecodeLitLen;
                }

                InflateState::DecodeLitLen => {
                    // Tight inner loop for maximum inflate throughput.
                    loop {
                        while self.nbits <= 56 && pos < chunk.len() {
                            self.bitbuf |= (chunk[pos] as u64) << self.nbits;
                            self.nbits += 8;
                            pos += 1;
                            self.total_in += 1;
                        }
                        let (sym, bits) = match self.litlen.decode(self.bitbuf, self.nbits)? {
                            Some(v) => v,
                            None => break,
                        };
                        self.bitbuf >>= bits;
                        self.nbits -= bits;

                        if sym < 256 {
                            let b = sym as u8;
                            out.push(b);
                            self.window[self.win_pos] = b;
                            self.win_pos = (self.win_pos + 1) & WINDOW_MASK;
                            if self.win_filled < WINDOW_SIZE {
                                self.win_filled += 1;
                            }
                            self.total_out += 1;
                        } else if sym == 256 {
                            self.finish_block();
                            break;
                        } else if sym <= 285 {
                            let idx = (sym - 257) as usize;
                            let base = LEN_BASE[idx];
                            let extra = LEN_EXTRA[idx];
                            if extra == 0 {
                                // Fast path: try decoding distance immediately if bits available.
                                let length = base as usize;
                                if let Some((dsym, dbits)) =
                                    self.dist.decode(self.bitbuf, self.nbits)?
                                {
                                    self.bitbuf >>= dbits;
                                    self.nbits -= dbits;
                                    if dsym >= 30 {
                                        return Err(Error::Corrupt(format!(
                                            "invalid distance code {}",
                                            dsym
                                        )));
                                    }
                                    let dbase = DIST_BASE[dsym as usize];
                                    let dextra = DIST_EXTRA[dsym as usize];
                                    if self.nbits >= dextra as u32 {
                                        let dist_val = dbase as usize
                                            + if dextra == 0 {
                                                0
                                            } else {
                                                let v = (self.bitbuf & ((1u64 << dextra) - 1))
                                                    as usize;
                                                self.bitbuf >>= dextra;
                                                self.nbits -= dextra as u32;
                                                v
                                            };
                                        self.copy_match(out, dist_val, length)?;
                                    } else {
                                        self.state = InflateState::DecodeDistExtra {
                                            length,
                                            base: dbase,
                                            extra: dextra,
                                        };
                                        break;
                                    }
                                } else {
                                    self.state = InflateState::DecodeDist { length };
                                    break;
                                }
                            } else if self.nbits >= extra as u32 {
                                let length = base as usize
                                    + (self.bitbuf & ((1u64 << extra) - 1)) as usize;
                                self.bitbuf >>= extra;
                                self.nbits -= extra as u32;
                                self.state = InflateState::DecodeDist { length };
                                break;
                            } else {
                                self.state = InflateState::DecodeLenExtra { base, extra };
                                break;
                            }
                        } else {
                            return Err(Error::Corrupt(format!(
                                "invalid litlen symbol {}",
                                sym
                            )));
                        }
                    }

                    // If we broke because we ran out of input while still in DecodeLitLen, exit outer loop.
                    if matches!(self.state, InflateState::DecodeLitLen) {
                        break;
                    }
                }

                InflateState::DecodeLenExtra { base, extra } => {
                    let extra_u32 = *extra as u32;
                    while self.nbits < extra_u32 && pos < chunk.len() {
                        self.bitbuf |= (chunk[pos] as u64) << self.nbits;
                        self.nbits += 8;
                        pos += 1;
                        self.total_in += 1;
                    }
                    if self.nbits < extra_u32 {
                        break;
                    }
                    let length =
                        *base as usize + (self.bitbuf & ((1u64 << extra_u32) - 1)) as usize;
                    self.bitbuf >>= extra_u32;
                    self.nbits -= extra_u32;
                    self.state = InflateState::DecodeDist { length };
                }

                InflateState::DecodeDist { length } => {
                    while self.nbits <= 56 && pos < chunk.len() {
                        self.bitbuf |= (chunk[pos] as u64) << self.nbits;
                        self.nbits += 8;
                        pos += 1;
                        self.total_in += 1;
                    }
                    let (dsym, dbits) = match self.dist.decode(self.bitbuf, self.nbits)? {
                        Some(v) => v,
                        None => break,
                    };
                    self.bitbuf >>= dbits;
                    self.nbits -= dbits;
                    if dsym >= 30 {
                        return Err(Error::Corrupt(format!("invalid distance code {}", dsym)));
                    }
                    let base = DIST_BASE[dsym as usize];
                    let extra = DIST_EXTRA[dsym as usize];
                    let length_v = *length;
                    if extra == 0 {
                        self.copy_match(out, base as usize, length_v)?;
                        self.state = InflateState::DecodeLitLen;
                    } else {
                        self.state = InflateState::DecodeDistExtra {
                            length: length_v,
                            base,
                            extra,
                        };
                    }
                }

                InflateState::DecodeDistExtra {
                    length,
                    base,
                    extra,
                } => {
                    let extra_u32 = *extra as u32;
                    while self.nbits < extra_u32 && pos < chunk.len() {
                        self.bitbuf |= (chunk[pos] as u64) << self.nbits;
                        self.nbits += 8;
                        pos += 1;
                        self.total_in += 1;
                    }
                    if self.nbits < extra_u32 {
                        break;
                    }
                    let dist_val =
                        *base as usize + (self.bitbuf & ((1u64 << extra_u32) - 1)) as usize;
                    self.bitbuf >>= extra_u32;
                    self.nbits -= extra_u32;
                    let length_v = *length;
                    self.copy_match(out, dist_val, length_v)?;
                    self.state = InflateState::DecodeLitLen;
                }

                InflateState::ZlibTrailer { buf, have } => {
                    while *have < 4 && self.nbits >= 8 {
                        buf[*have] = (self.bitbuf & 0xff) as u8;
                        self.bitbuf >>= 8;
                        self.nbits -= 8;
                        *have += 1;
                    }
                    while *have < 4 && pos < chunk.len() {
                        buf[*have] = chunk[pos];
                        *have += 1;
                        pos += 1;
                        self.total_in += 1;
                    }
                    if *have < 4 {
                        break;
                    }

                    // Update Adler-32 with any bytes emitted in this call before verifying.
                    if out.len() > out_start {
                        self.adler.update(&out[out_start..]);
                    }
                    let expected = u32::from_be_bytes(*buf);
                    let actual = self.adler.finish();
                    if expected != actual {
                        return Err(Error::Corrupt(format!(
                            "zlib adler32 mismatch: expected {:08x}, got {:08x}",
                            expected, actual
                        )));
                    }

                    // Return any unread buffered whole bytes back to the caller's slice position.
                    let unused_bytes = (self.nbits / 8) as usize;
                    debug_assert!(unused_bytes <= pos + initial_buffered_bytes);
                    let give_back = unused_bytes.min(pos);
                    pos -= give_back;
                    self.total_in -= unused_bytes as u64;
                    self.bitbuf = 0;
                    self.nbits = 0;

                    self.state = InflateState::Done;
                    self.finished = true;
                    return Ok(pos);
                }
            }
        }

        if !self.raw && out.len() > out_start {
            self.adler.update(&out[out_start..]);
        }

        // If raw DEFLATE just reached Done, give back any unused full bytes buffered in bitbuf.
        if self.raw && self.finished && self.nbits >= 8 {
            let unused_bytes = (self.nbits / 8) as usize;
            debug_assert!(unused_bytes <= pos + initial_buffered_bytes);
            let give_back = unused_bytes.min(pos);
            pos -= give_back;
            self.total_in -= unused_bytes as u64;
            self.bitbuf = 0;
            self.nbits = 0;
        }

        Ok(pos)
    }

    fn finish_block(&mut self) {
        if self.bfinal {
            // Discard remaining padding bits in current byte.
            let drop = self.nbits & 7;
            self.bitbuf >>= drop;
            self.nbits -= drop;
            if self.raw {
                self.state = InflateState::Done;
                self.finished = true;
            } else {
                let mut buf = [0u8; 4];
                let mut have = 0;
                while self.nbits >= 8 && have < 4 {
                    buf[have] = (self.bitbuf & 0xff) as u8;
                    self.bitbuf >>= 8;
                    self.nbits -= 8;
                    have += 1;
                }
                self.state = InflateState::ZlibTrailer { buf, have };
            }
        } else {
            self.state = InflateState::BlockHeader;
        }
    }

    #[inline]
    fn copy_match(&mut self, out: &mut Vec<u8>, dist: usize, length: usize) -> Result<()> {
        if dist == 0 || dist > self.win_filled {
            return Err(Error::Corrupt(format!(
                "match distance {} exceeds window ({})",
                dist, self.win_filled
            )));
        }

        out.reserve(length);
        let mut src = (self.win_pos + WINDOW_SIZE - dist) & WINDOW_MASK;
        let mut dst = self.win_pos;

        if dist == 1 {
            // RLE fill fast path.
            let b = self.window[src];
            out.resize(out.len() + length, b);
            for _ in 0..length {
                self.window[dst] = b;
                dst = (dst + 1) & WINDOW_MASK;
            }
        } else if dist >= length
            && src + length <= WINDOW_SIZE
            && dst + length <= WINDOW_SIZE
        {
            // Non-overlapping, non-wrapping contiguous copy.
            out.extend_from_slice(&self.window[src..src + length]);
            self.window.copy_within(src..src + length, dst);
            dst = (dst + length) & WINDOW_MASK;
        } else {
            for _ in 0..length {
                let b = self.window[src];
                src = (src + 1) & WINDOW_MASK;
                out.push(b);
                self.window[dst] = b;
                dst = (dst + 1) & WINDOW_MASK;
            }
        }

        self.win_pos = dst;
        self.win_filled = (self.win_filled + length).min(WINDOW_SIZE);
        self.total_out += length as u64;
        Ok(())
    }

    /// Signals end of input; returns any remaining output and validates the trailer.
    pub fn finish(self) -> Result<Vec<u8>> {
        if !self.finished {
            return Err(Error::Truncated);
        }
        Ok(Vec::new())
    }

    /// True once the final block and (for zlib) the adler32 trailer were consumed.
    pub fn is_finished(&self) -> bool {
        self.finished
    }
}

#[inline]
fn copy_into_window(window: &mut [u8; WINDOW_SIZE], win_pos: &mut usize, win_filled: &mut usize, data: &[u8]) {
    if data.len() >= WINDOW_SIZE {
        let tail = &data[data.len() - WINDOW_SIZE..];
        window.copy_from_slice(tail);
        *win_pos = 0;
        *win_filled = WINDOW_SIZE;
        return;
    }
    let first = (WINDOW_SIZE - *win_pos).min(data.len());
    window[*win_pos..*win_pos + first].copy_from_slice(&data[..first]);
    let rem = data.len() - first;
    if rem > 0 {
        window[..rem].copy_from_slice(&data[first..]);
        *win_pos = rem;
    } else {
        *win_pos = (*win_pos + first) & WINDOW_MASK;
    }
    *win_filled = (*win_filled + data.len()).min(WINDOW_SIZE);
}

// ============================================================================
// Streaming Deflate compressor (LZ77 + Dynamic/Fixed/Stored Huffman)
// ============================================================================

const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_MASK: usize = HASH_SIZE - 1;
const MAX_BLOCK_TOKENS: usize = 16384;
const MAX_STORED_BLOCK: usize = 65535;

#[derive(Clone, Copy, Debug)]
enum Token {
    Lit(u8),
    Match { len: u16, dist: u16 },
}

#[derive(Debug)]
struct BitWriter {
    buf: u64,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter { buf: 0, nbits: 0 }
    }

    #[inline]
    fn write_bits(&mut self, value: u32, count: u32, out: &mut Vec<u8>) {
        self.buf |= (value as u64) << self.nbits;
        self.nbits += count;
        while self.nbits >= 8 {
            out.push((self.buf & 0xff) as u8);
            self.buf >>= 8;
            self.nbits -= 8;
        }
    }

    fn align_byte(&mut self, out: &mut Vec<u8>) {
        if self.nbits > 0 {
            out.push((self.buf & 0xff) as u8);
            self.buf = 0;
            self.nbits = 0;
        }
    }
}

#[inline]
fn length_code(len: usize) -> (u16, u32, u32) {
    debug_assert!((MIN_MATCH..=MAX_MATCH).contains(&len));
    if len == 258 {
        return (285, 0, 0);
    }
    // Linear scan over 28 entries or quick table; 28-entry scan is tiny, or direct lookup:
    let mut lo = 0usize;
    let mut hi = 28usize;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if (LEN_BASE[mid] as usize) <= len {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let sym = 257 + lo as u16;
    let extra_bits = LEN_EXTRA[lo] as u32;
    let extra_val = (len - LEN_BASE[lo] as usize) as u32;
    (sym, extra_bits, extra_val)
}

#[inline]
fn distance_code(dist: usize) -> (u16, u32, u32) {
    debug_assert!((1..=WINDOW_SIZE).contains(&dist));
    let mut lo = 0usize;
    let mut hi = 30usize;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if (DIST_BASE[mid] as usize) <= dist {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let sym = lo as u16;
    let extra_bits = DIST_EXTRA[lo] as u32;
    let extra_val = (dist - DIST_BASE[lo] as usize) as u32;
    (sym, extra_bits, extra_val)
}

/// Builds canonical Huffman code lengths (<= `max_bits`) from symbol frequencies using the
/// length-limited package-merge / Kraft-balanced algorithm.
fn build_code_lengths(freqs: &[u32], max_bits: usize) -> Vec<u8> {
    let n = freqs.len();
    let mut lengths = vec![0u8; n];

    let mut active: Vec<(u32, usize)> = freqs
        .iter()
        .enumerate()
        .filter(|&(_, &f)| f > 0)
        .map(|(sym, &f)| (f, sym))
        .collect();

    if active.is_empty() {
        return lengths;
    }
    if active.len() == 1 {
        lengths[active[0].1] = 1;
        return lengths;
    }

    // Sort by frequency ascending, then symbol ascending for determinism.
    active.sort_unstable();

    // Package-merge algorithm guarantees optimal length-limited prefix codes with length <= max_bits.
    let m = active.len();
    // Each item in a list is (weight, Vec<symbol_index_in_active>).
    let mut prev_list: Vec<(u64, Vec<usize>)> = Vec::new();

    for _level in 0..max_bits {
        // Combine packages from prev_list (pairs) with the base symbols.
        let mut packages: Vec<(u64, Vec<usize>)> = Vec::with_capacity(prev_list.len() / 2);
        let mut i = 0;
        while i + 1 < prev_list.len() {
            let w = prev_list[i].0 + prev_list[i + 1].0;
            let mut syms = Vec::with_capacity(prev_list[i].1.len() + prev_list[i + 1].1.len());
            syms.extend_from_slice(&prev_list[i].1);
            syms.extend_from_slice(&prev_list[i + 1].1);
            packages.push((w, syms));
            i += 2;
        }

        // Merge sorted base symbols and sorted packages.
        let mut merged: Vec<(u64, Vec<usize>)> = Vec::with_capacity(m + packages.len());
        let mut bi = 0;
        let mut pi = 0;
        while bi < m && pi < packages.len() {
            let bw = active[bi].0 as u64;
            if bw <= packages[pi].0 {
                merged.push((bw, vec![bi]));
                bi += 1;
            } else {
                merged.push(std::mem::take(&mut packages[pi]));
                pi += 1;
            }
        }
        while bi < m {
            merged.push((active[bi].0 as u64, vec![bi]));
            bi += 1;
        }
        while pi < packages.len() {
            merged.push(std::mem::take(&mut packages[pi]));
            pi += 1;
        }
        prev_list = merged;
    }

    let take = (2 * m - 2).min(prev_list.len());
    let mut active_lens = vec![0u8; m];
    for item in prev_list.iter().take(take) {
        for &idx in &item.1 {
            active_lens[idx] += 1;
        }
    }
    for (idx, &(_, sym)) in active.iter().enumerate() {
        lengths[sym] = active_lens[idx];
    }
    lengths
}

/// Computes canonical reversed bit codes for a code-length table.
fn build_canonical_codes(lengths: &[u8]) -> Vec<u16> {
    let mut count = [0u32; MAX_BITS + 1];
    for &l in lengths {
        if l > 0 {
            count[l as usize] += 1;
        }
    }
    let mut next_code = [0u32; MAX_BITS + 1];
    let mut code = 0u32;
    for bits in 1..=MAX_BITS {
        code = (code + count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut codes = vec![0u16; lengths.len()];
    for (sym, &l) in lengths.iter().enumerate() {
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] += 1;
            codes[sym] = reverse_bits(c, l as u32) as u16;
        }
    }
    codes
}

fn fixed_litlen_lengths() -> [u8; 288] {
    let mut lengths = [0u8; 288];
    for b in &mut lengths[0..144] {
        *b = 8;
    }
    for b in &mut lengths[144..256] {
        *b = 9;
    }
    for b in &mut lengths[256..280] {
        *b = 7;
    }
    for b in &mut lengths[280..288] {
        *b = 8;
    }
    lengths
}

fn fixed_dist_lengths() -> [u8; 30] {
    [5u8; 30]
}

/// RLE-encodes combined litlen + dist code lengths into `(sym, extra_bits, extra_val)` items.
fn rle_encode_lengths(combined: &[u8]) -> Vec<(u8, u8, u8)> {
    let mut out = Vec::with_capacity(combined.len());
    let mut i = 0;
    while i < combined.len() {
        let len = combined[i];
        let mut run = 1usize;
        while i + run < combined.len() && combined[i + run] == len {
            run += 1;
        }
        if len == 0 {
            let mut rem = run;
            while rem > 0 {
                if rem >= 11 {
                    let take = rem.min(138);
                    out.push((18, 7, (take - 11) as u8));
                    rem -= take;
                } else if rem >= 3 {
                    out.push((17, 3, (rem - 3) as u8));
                    rem = 0;
                } else {
                    for _ in 0..rem {
                        out.push((0, 0, 0));
                    }
                    rem = 0;
                }
            }
        } else {
            out.push((len, 0, 0));
            let mut rem = run - 1;
            while rem > 0 {
                if rem >= 3 {
                    let take = rem.min(6);
                    out.push((16, 2, (take - 3) as u8));
                    rem -= take;
                } else {
                    for _ in 0..rem {
                        out.push((len, 0, 0));
                    }
                    rem = 0;
                }
            }
        }
        i += run;
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct LevelParams {
    max_chain: usize,
    good_match: usize,
    nice_match: usize,
    lazy_match: usize,
}

impl LevelParams {
    fn for_level(level: CompressionLevel) -> Self {
        match level {
            CompressionLevel::Store => LevelParams {
                max_chain: 0,
                good_match: 0,
                nice_match: 0,
                lazy_match: 0,
            },
            CompressionLevel::Fast => LevelParams {
                max_chain: 8,
                good_match: 4,
                nice_match: 32,
                lazy_match: 0,
            },
            CompressionLevel::Default => LevelParams {
                max_chain: 64,
                good_match: 16,
                nice_match: 128,
                lazy_match: 16,
            },
            CompressionLevel::Best => LevelParams {
                max_chain: 256,
                good_match: 32,
                nice_match: 258,
                lazy_match: 64,
            },
        }
    }
}

/// Streaming zlib/DEFLATE compressor.
///
/// Uses a bounded 64 KiB sliding window (32 KiB history + 32 KiB lookahead) with hash-chain
/// LZ77 matching and optimal block selection (stored, fixed Huffman, or dynamic Huffman).
#[derive(Debug)]
pub struct DeflateStream {
    level: CompressionLevel,
    raw: bool,
    header_written: bool,
    adler: Adler32,
    bw: BitWriter,

    // Stored-mode buffer (only used when level == Store)
    store_buf: Vec<u8>,

    // LZ77 sliding window: [0..WINDOW_SIZE] history, [WINDOW_SIZE..2*WINDOW_SIZE] lookahead.
    window: Vec<u8>,
    /// Current lookahead position in `window`.
    strstart: usize,
    /// Valid bytes in `window` (`strstart <= fill <= 2 * WINDOW_SIZE`).
    fill: usize,
    /// Hash chains for 3-byte sequences.
    head: Vec<u16>,
    prev: Vec<u16>,
    /// Tokens accumulated for the current DEFLATE block.
    tokens: Vec<Token>,
    /// Raw uncompressed bytes corresponding to the current block (for stored-block fallback).
    block_raw: Vec<u8>,
    /// Pending lazy match (if `lazy_match > 0`).
    pending_lit: Option<u8>,
    pending_match: Option<(usize, usize)>,
}

impl DeflateStream {
    /// Creates a zlib-wrapped (RFC 1950) compressor.
    pub fn new(level: CompressionLevel) -> Self {
        Self::new_inner(level, false)
    }

    /// Creates a raw DEFLATE (RFC 1951) compressor.
    pub fn new_raw(level: CompressionLevel) -> Self {
        Self::new_inner(level, true)
    }

    fn new_inner(level: CompressionLevel, raw: bool) -> Self {
        let is_store = level == CompressionLevel::Store;
        DeflateStream {
            level,
            raw,
            header_written: false,
            adler: Adler32::new(),
            bw: BitWriter::new(),
            store_buf: Vec::new(),
            window: if is_store {
                Vec::new()
            } else {
                vec![0u8; WINDOW_SIZE * 2]
            },
            strstart: 0,
            fill: 0,
            head: if is_store {
                Vec::new()
            } else {
                vec![0u16; HASH_SIZE]
            },
            prev: if is_store {
                Vec::new()
            } else {
                vec![0u16; WINDOW_SIZE]
            },
            tokens: Vec::new(),
            block_raw: Vec::new(),
            pending_lit: None,
            pending_match: None,
        }
    }

    /// Feeds `chunk` and returns any compressed bytes that became available.
    pub fn update(&mut self, chunk: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.write_header_if_needed(&mut out);

        if chunk.is_empty() {
            return Ok(out);
        }

        if !self.raw {
            self.adler.update(chunk);
        }

        if self.level == CompressionLevel::Store {
            self.update_store(chunk, &mut out);
            return Ok(out);
        }

        self.update_lz77(chunk, &mut out);
        Ok(out)
    }

    /// Flushes the final block (and zlib trailer) and returns the remaining bytes.
    pub fn finish(mut self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.write_header_if_needed(&mut out);

        if self.level == CompressionLevel::Store {
            self.finish_store(&mut out);
        } else {
            self.finish_lz77(&mut out);
        }

        self.bw.align_byte(&mut out);

        if !self.raw {
            let adler = self.adler.finish();
            out.extend_from_slice(&adler.to_be_bytes());
        }
        Ok(out)
    }

    /// Level this stream was created with.
    pub fn level(&self) -> CompressionLevel {
        self.level
    }

    fn write_header_if_needed(&mut self, out: &mut Vec<u8>) {
        if self.raw || self.header_written {
            return;
        }
        self.header_written = true;
        // CMF = 0x78 (DEFLATE, 32 KiB window).
        // FLG: FLEVEL reflects compression effort, FCHECK makes (CMF*256 + FLG) % 31 == 0.
        let cmf: u8 = 0x78;
        let flevel: u8 = match self.level {
            CompressionLevel::Store => 0,
            CompressionLevel::Fast => 1,
            CompressionLevel::Default => 2,
            CompressionLevel::Best => 3,
        };
        let flg_base = flevel << 6;
        let rem = (((cmf as u16) << 8) | (flg_base as u16)) % 31;
        let fcheck = ((31 - rem) % 31) as u8;
        out.push(cmf);
        out.push(flg_base | fcheck);
    }

    // ---- Store mode ----

    fn update_store(&mut self, mut chunk: &[u8], out: &mut Vec<u8>) {
        while !chunk.is_empty() {
            let space = MAX_STORED_BLOCK - self.store_buf.len();
            let take = space.min(chunk.len());
            self.store_buf.extend_from_slice(&chunk[..take]);
            chunk = &chunk[take..];
            if self.store_buf.len() == MAX_STORED_BLOCK {
                // Only emit non-final if we know we still might get more data, or emit now and
                // let finish() emit an empty final block if nothing follows.
                let data = std::mem::take(&mut self.store_buf);
                self.emit_stored_block(&data, false, out);
            }
        }
    }

    fn finish_store(&mut self, out: &mut Vec<u8>) {
        let data = std::mem::take(&mut self.store_buf);
        self.emit_stored_block(&data, true, out);
    }

    fn emit_stored_block(&mut self, data: &[u8], bfinal: bool, out: &mut Vec<u8>) {
        debug_assert!(data.len() <= MAX_STORED_BLOCK);
        self.bw.write_bits(bfinal as u32, 1, out);
        self.bw.write_bits(0, 2, out); // BTYPE = 00 (stored)
        self.bw.align_byte(out);
        let len = data.len() as u16;
        let nlen = !len;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(data);
    }

    // ---- LZ77 mode ----

    #[inline]
    fn hash3(window: &[u8], pos: usize) -> usize {
        let a = window[pos] as usize;
        let b = window[pos + 1] as usize;
        let c = window[pos + 2] as usize;
        ((a << 10) ^ (b << 5) ^ c) & HASH_MASK
    }

    #[inline]
    fn insert_hash(&mut self, pos: usize) -> usize {
        let h = Self::hash3(&self.window, pos);
        let prev_pos = self.head[h] as usize;
        self.prev[pos & WINDOW_MASK] = prev_pos as u16;
        self.head[h] = pos as u16;
        prev_pos
    }

    fn slide_window(&mut self) {
        self.window.copy_within(WINDOW_SIZE..2 * WINDOW_SIZE, 0);
        self.strstart -= WINDOW_SIZE;
        self.fill -= WINDOW_SIZE;
        for h in &mut self.head {
            let v = *h as usize;
            *h = v.saturating_sub(WINDOW_SIZE) as u16;
        }
        for p in &mut self.prev {
            let v = *p as usize;
            *p = v.saturating_sub(WINDOW_SIZE) as u16;
        }
    }

    fn find_best_match(
        &self,
        pos: usize,
        mut cur: usize,
        prev_best_len: usize,
        params: LevelParams,
    ) -> Option<(usize, usize)> {
        let avail = (self.fill - pos).min(MAX_MATCH);
        if avail < MIN_MATCH {
            return None;
        }
        let max_dist = pos.min(WINDOW_SIZE);
        if max_dist == 0 {
            return None;
        }
        let limit = pos.saturating_sub(WINDOW_SIZE);

        let mut best_len = prev_best_len.max(MIN_MATCH - 1);
        let mut best_dist = 0usize;
        let mut chain = params.max_chain;
        if best_len >= params.good_match {
            chain >>= 2;
        }
        let nice = params.nice_match.min(avail);
        let win = &self.window;

        let mut steps = 0;
        while cur > limit && cur < pos && steps < chain {
            steps += 1;
            let dist = pos - cur;
            if dist > WINDOW_SIZE {
                break;
            }
            // Quick rejection on end byte and first two bytes.
            if best_len < avail
                && win[cur + best_len] == win[pos + best_len]
                && win[cur] == win[pos]
                && win[cur + 1] == win[pos + 1]
                && win[cur + 2] == win[pos + 2]
            {
                let mut len = 3;
                while len < avail && win[cur + len] == win[pos + len] {
                    len += 1;
                }
                if len > best_len {
                    best_len = len;
                    best_dist = dist;
                    if best_len >= nice {
                        break;
                    }
                }
            }
            let next = self.prev[cur & WINDOW_MASK] as usize;
            if next >= cur {
                break;
            }
            cur = next;
        }

        if best_dist > 0 && best_len >= MIN_MATCH {
            Some((best_len, best_dist))
        } else {
            None
        }
    }

    fn update_lz77(&mut self, mut chunk: &[u8], out: &mut Vec<u8>) {
        let params = LevelParams::for_level(self.level);
        while !chunk.is_empty() {
            if self.strstart >= WINDOW_SIZE + WINDOW_SIZE / 2 {
                self.slide_window();
            }
            let space = 2 * WINDOW_SIZE - self.fill;
            let take = space.min(chunk.len());
            self.window[self.fill..self.fill + take].copy_from_slice(&chunk[..take]);
            self.fill += take;
            chunk = &chunk[take..];

            self.compress_available(false, params, out);
        }
    }

    fn finish_lz77(&mut self, out: &mut Vec<u8>) {
        let params = LevelParams::for_level(self.level);
        self.compress_available(true, params, out);
        self.flush_block(true, out);
    }

    fn compress_available(&mut self, flush_all: bool, params: LevelParams, out: &mut Vec<u8>) {
        let min_lookahead = if flush_all { 0 } else { MAX_MATCH + 2 };

        while self.fill - self.strstart > min_lookahead {
            let pos = self.strstart;
            let avail = self.fill - pos;

            let cur_match = if avail >= MIN_MATCH {
                let prev_head = self.insert_hash(pos);
                if prev_head > 0 && prev_head < pos {
                    self.find_best_match(pos, prev_head, 0, params)
                } else {
                    None
                }
            } else {
                None
            };

            if params.lazy_match > 0 {
                if let Some((plen, pdist)) = self.pending_match.take() {
                    let plit = self.pending_lit.take().unwrap();
                    if let Some((clen, cdist)) = cur_match {
                        if clen > plen {
                            // Lazy match won: emit the deferred literal and defer this better match.
                            self.push_lit(plit, out);
                            if clen < params.lazy_match && avail > 1 {
                                self.pending_lit = Some(self.window[pos]);
                                self.pending_match = Some((clen, cdist));
                                self.strstart += 1;
                                continue;
                            } else {
                                self.push_match(clen, cdist, pos, out);
                                let end = pos + clen;
                                for p in (pos + 1)..end {
                                    if p + MIN_MATCH <= self.fill {
                                        self.insert_hash(p);
                                    }
                                }
                                self.strstart = end;
                                continue;
                            }
                        }
                    }
                    // Previous match won: emit it (started at pos - 1).
                    self.push_match(plen, pdist, pos - 1, out);
                    let end = (pos - 1) + plen;
                    for p in (pos + 1)..end {
                        if p + MIN_MATCH <= self.fill {
                            self.insert_hash(p);
                        }
                    }
                    self.strstart = end;
                    continue;
                }

                if let Some((len, dist)) = cur_match {
                    if len < params.lazy_match && avail > 1 {
                        self.pending_lit = Some(self.window[pos]);
                        self.pending_match = Some((len, dist));
                        self.strstart += 1;
                        continue;
                    }
                    self.push_match(len, dist, pos, out);
                    let end = pos + len;
                    for p in (pos + 1)..end {
                        if p + MIN_MATCH <= self.fill {
                            self.insert_hash(p);
                        }
                    }
                    self.strstart = end;
                } else {
                    let b = self.window[pos];
                    self.push_lit(b, out);
                    self.strstart += 1;
                }
            } else if let Some((len, dist)) = cur_match {
                self.push_match(len, dist, pos, out);
                let end = pos + len;
                for p in (pos + 1)..end {
                    if p + MIN_MATCH <= self.fill {
                        self.insert_hash(p);
                    }
                }
                self.strstart = end;
            } else {
                let b = self.window[pos];
                self.push_lit(b, out);
                self.strstart += 1;
            }
        }

        if flush_all {
            if let Some((plen, pdist)) = self.pending_match.take() {
                let _ = self.pending_lit.take();
                let start = self.strstart - 1;
                self.push_match(plen, pdist, start, out);
                self.strstart = start + plen;
            }
            while self.strstart < self.fill {
                let b = self.window[self.strstart];
                self.push_lit(b, out);
                self.strstart += 1;
            }
        }
    }

    #[inline]
    fn push_lit(&mut self, b: u8, out: &mut Vec<u8>) {
        self.tokens.push(Token::Lit(b));
        self.block_raw.push(b);
        if self.tokens.len() >= MAX_BLOCK_TOKENS || self.block_raw.len() >= MAX_STORED_BLOCK {
            self.flush_block(false, out);
        }
    }

    #[inline]
    fn push_match(&mut self, len: usize, dist: usize, pos: usize, out: &mut Vec<u8>) {
        // Ensure block_raw stays <= MAX_STORED_BLOCK so stored fallback is always single-block.
        if self.block_raw.len() + len > MAX_STORED_BLOCK {
            self.flush_block(false, out);
        }
        self.tokens.push(Token::Match {
            len: len as u16,
            dist: dist as u16,
        });
        self.block_raw.extend_from_slice(&self.window[pos..pos + len]);
        if self.tokens.len() >= MAX_BLOCK_TOKENS {
            self.flush_block(false, out);
        }
    }

    fn flush_block(&mut self, bfinal: bool, out: &mut Vec<u8>) {
        let tokens = std::mem::take(&mut self.tokens);
        let raw = std::mem::take(&mut self.block_raw);

        if tokens.is_empty() && !bfinal {
            return;
        }
        if tokens.is_empty() && bfinal {
            // Emit minimal empty fixed block (3 header bits + 7-bit EOB = 10 bits).
            self.bw.write_bits(1, 1, out); // BFINAL = 1
            self.bw.write_bits(1, 2, out); // BTYPE = 01 (fixed)
            self.bw.write_bits(0, 7, out); // symbol 256 in fixed table is 0000000
            return;
        }

        // Gather symbol frequencies.
        let mut litlen_freq = [0u32; 286];
        let mut dist_freq = [0u32; 30];
        let mut extra_bits_total = 0usize;

        for &tok in &tokens {
            match tok {
                Token::Lit(b) => litlen_freq[b as usize] += 1,
                Token::Match { len, dist } => {
                    let (lsym, lextra, _) = length_code(len as usize);
                    let (dsym, dextra, _) = distance_code(dist as usize);
                    litlen_freq[lsym as usize] += 1;
                    dist_freq[dsym as usize] += 1;
                    extra_bits_total += (lextra + dextra) as usize;
                }
            }
        }
        litlen_freq[256] = 1; // End-of-block symbol.

        // 1. Compute stored block bit cost (only if raw fits in one stored block).
        let stored_bits = if raw.len() <= MAX_STORED_BLOCK {
            let pad = (8 - ((self.bw.nbits + 3) & 7)) & 7;
            3 + pad as usize + 32 + raw.len() * 8
        } else {
            usize::MAX
        };

        // 2. Compute fixed Huffman bit cost.
        let fixed_ll_lens = fixed_litlen_lengths();
        let fixed_d_lens = fixed_dist_lengths();
        let mut fixed_bits = 3 + extra_bits_total;
        for (sym, &freq) in litlen_freq.iter().enumerate() {
            fixed_bits += freq as usize * fixed_ll_lens[sym] as usize;
        }
        for (sym, &freq) in dist_freq.iter().enumerate() {
            fixed_bits += freq as usize * fixed_d_lens[sym] as usize;
        }

        // 3. Build dynamic Huffman tables and compute bit cost.
        let dyn_ll_lens = build_code_lengths(&litlen_freq, 15);
        let mut dyn_d_lens = build_code_lengths(&dist_freq, 15);
        // RFC 1951 requires at least 1 distance code length (even if 0).
        if !dyn_d_lens.iter().any(|&l| l > 0) {
            dyn_d_lens[0] = 1;
        }

        let mut hlit = 286usize;
        while hlit > 257 && dyn_ll_lens[hlit - 1] == 0 {
            hlit -= 1;
        }
        let mut hdist = 30usize;
        while hdist > 1 && dyn_d_lens[hdist - 1] == 0 {
            hdist -= 1;
        }

        let mut combined = Vec::with_capacity(hlit + hdist);
        combined.extend_from_slice(&dyn_ll_lens[..hlit]);
        combined.extend_from_slice(&dyn_d_lens[..hdist]);

        let rle = rle_encode_lengths(&combined);
        let mut cl_freq = [0u32; 19];
        for &(sym, _, _) in &rle {
            cl_freq[sym as usize] += 1;
        }
        let cl_lens = build_code_lengths(&cl_freq, 7);
        let mut hclen = 19usize;
        while hclen > 4 && cl_lens[CL_ORDER[hclen - 1]] == 0 {
            hclen -= 1;
        }

        let mut dyn_bits = 3 + 5 + 5 + 4 + hclen * 3 + extra_bits_total;
        for &(sym, ebits, _) in &rle {
            dyn_bits += cl_lens[sym as usize] as usize + ebits as usize;
        }
        for (sym, &freq) in litlen_freq.iter().enumerate() {
            dyn_bits += freq as usize * dyn_ll_lens[sym] as usize;
        }
        for (sym, &freq) in dist_freq.iter().enumerate() {
            dyn_bits += freq as usize * dyn_d_lens[sym] as usize;
        }

        // Pick the smallest encoding.
        if stored_bits <= fixed_bits && stored_bits <= dyn_bits {
            self.emit_stored_block(&raw, bfinal, out);
        } else if fixed_bits <= dyn_bits {
            self.bw.write_bits(bfinal as u32, 1, out);
            self.bw.write_bits(1, 2, out); // BTYPE = 01 (fixed)
            let ll_codes = build_canonical_codes(&fixed_ll_lens);
            let d_codes = build_canonical_codes(&fixed_d_lens);
            self.emit_tokens(&tokens, &fixed_ll_lens, &ll_codes, &fixed_d_lens, &d_codes, out);
        } else {
            self.bw.write_bits(bfinal as u32, 1, out);
            self.bw.write_bits(2, 2, out); // BTYPE = 10 (dynamic)
            self.bw.write_bits((hlit - 257) as u32, 5, out);
            self.bw.write_bits((hdist - 1) as u32, 5, out);
            self.bw.write_bits((hclen - 4) as u32, 4, out);
            for &cl_sym in &CL_ORDER[..hclen] {
                self.bw.write_bits(cl_lens[cl_sym] as u32, 3, out);
            }
            let cl_codes = build_canonical_codes(&cl_lens);
            for &(sym, ebits, eval) in &rle {
                self.bw
                    .write_bits(cl_codes[sym as usize] as u32, cl_lens[sym as usize] as u32, out);
                if ebits > 0 {
                    self.bw.write_bits(eval as u32, ebits as u32, out);
                }
            }
            let ll_codes = build_canonical_codes(&dyn_ll_lens);
            let d_codes = build_canonical_codes(&dyn_d_lens);
            self.emit_tokens(&tokens, &dyn_ll_lens, &ll_codes, &dyn_d_lens, &d_codes, out);
        }
    }

    fn emit_tokens(
        &mut self,
        tokens: &[Token],
        ll_lens: &[u8],
        ll_codes: &[u16],
        d_lens: &[u8],
        d_codes: &[u16],
        out: &mut Vec<u8>,
    ) {
        for &tok in tokens {
            match tok {
                Token::Lit(b) => {
                    let s = b as usize;
                    self.bw.write_bits(ll_codes[s] as u32, ll_lens[s] as u32, out);
                }
                Token::Match { len, dist } => {
                    let (lsym, lextra, lval) = length_code(len as usize);
                    let ls = lsym as usize;
                    self.bw.write_bits(ll_codes[ls] as u32, ll_lens[ls] as u32, out);
                    if lextra > 0 {
                        self.bw.write_bits(lval, lextra, out);
                    }
                    let (dsym, dextra, dval) = distance_code(dist as usize);
                    let ds = dsym as usize;
                    self.bw.write_bits(d_codes[ds] as u32, d_lens[ds] as u32, out);
                    if dextra > 0 {
                        self.bw.write_bits(dval, dextra, out);
                    }
                }
            }
        }
        // End-of-block symbol 256.
        self.bw.write_bits(ll_codes[256] as u32, ll_lens[256] as u32, out);
    }
}

// ============================================================================
// One-shot helpers
// ============================================================================

/// Decompresses a complete zlib (RFC 1950) stream.
///
/// `size_hint` is an optional expected output length used only to pre-size buffers; it never
/// changes the decoded bytes.
pub fn inflate_zlib(input: &[u8], size_hint: Option<usize>) -> Result<Vec<u8>> {
    let mut s = InflateStream::new();
    let mut out = match size_hint {
        Some(hint) => Vec::with_capacity(hint.min(16 * 1024 * 1024)),
        None => Vec::new(),
    };
    let consumed = s.update_into(input, &mut out)?;
    if consumed < input.len() {
        return Err(Error::Corrupt(format!(
            "trailing garbage ({} bytes) after zlib stream",
            input.len() - consumed
        )));
    }
    let tail = s.finish()?;
    out.extend_from_slice(&tail);
    Ok(out)
}

/// Decompresses a complete raw DEFLATE (RFC 1951) stream.
pub fn inflate_raw(input: &[u8], size_hint: Option<usize>) -> Result<Vec<u8>> {
    let mut s = InflateStream::new_raw();
    let mut out = match size_hint {
        Some(hint) => Vec::with_capacity(hint.min(16 * 1024 * 1024)),
        None => Vec::new(),
    };
    let consumed = s.update_into(input, &mut out)?;
    if consumed < input.len() {
        return Err(Error::Corrupt(format!(
            "trailing garbage ({} bytes) after raw deflate stream",
            input.len() - consumed
        )));
    }
    let tail = s.finish()?;
    out.extend_from_slice(&tail);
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

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn prng_bytes(len: usize, mut seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.push((seed >> 33) as u8);
        }
        out
    }

    fn text_corpus(len: usize) -> Vec<u8> {
        let base = b"The quick brown fox jumps over the lazy dog. \
                     commit 0123456789abcdef0123456789abcdef01234567\n\
                     tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n\
                     author Alice <alice@example.com> 1700000000 +0000\n\
                     Lorem ipsum dolor sit amet, consectetur adipiscing elit.\n";
        let mut out = Vec::with_capacity(len);
        let mut i = 0usize;
        while out.len() < len {
            let take = base.len().min(len - out.len());
            out.extend_from_slice(&base[..take]);
            if out.len() < len {
                out.push(((i * 37 + 13) & 0x7f) as u8);
            }
            i += 1;
        }
        out
    }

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
        assert_eq!(
            DeflateStream::new(CompressionLevel::Best).level(),
            CompressionLevel::Best
        );
    }

    #[test]
    fn inflate_known_stock_zlib_vectors() {
        // Empty payload compressed with standard zlib (python3 zlib.compress(b""))
        let z_empty: &[u8] = &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01];
        assert_eq!(inflate_zlib(z_empty, Some(0)).unwrap(), b"");

        // "hello" compressed with standard zlib (python3 zlib.compress(b"hello"))
        let z_hello: &[u8] = &[
            0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x06, 0x2c, 0x02, 0x15,
        ];
        assert_eq!(inflate_zlib(z_hello, Some(5)).unwrap(), b"hello");

        // "blob 0\0" (Git empty blob loose object) compressed with stock zlib
        let z_blob0: &[u8] = &[
            0x78, 0x01, 0x4b, 0xca, 0xc9, 0x4f, 0x52, 0x30, 0x60, 0x00, 0x00, 0x09, 0xb0, 0x01,
            0xf0,
        ];
        assert_eq!(inflate_zlib(z_blob0, Some(7)).unwrap(), b"blob 0\0");

        // Stored block zlib stream for "abc" (level 0)
        let z_stored: &[u8] = &[
            0x78, 0x01, 0x01, 0x03, 0x00, 0xfc, 0xff, b'a', b'b', b'c', 0x02, 0x4d, 0x01, 0x27,
        ];
        assert_eq!(inflate_zlib(z_stored, Some(3)).unwrap(), b"abc");

        // Dynamic Huffman (BTYPE=2) stream generated by stock zlib
        let z_dyn: &[u8] = &[
            0x78, 0x9c, 0xed, 0xd0, 0x67, 0xa2, 0x81, 0x00, 0x00, 0x00, 0xe0, 0xab, 0x44, 0x66,
            0x56, 0x99, 0x09, 0x21, 0x91, 0x4d, 0x85, 0x92, 0x92, 0xd5, 0x30, 0xa2, 0x08, 0x49,
            0x9c, 0xdd, 0x1d, 0xde, 0xef, 0xf7, 0x1d, 0xe1, 0x03, 0x10, 0x62, 0xa2, 0x3c, 0xa2,
            0x58, 0x4f, 0x3a, 0x03, 0xe9, 0xc6, 0x44, 0x7d, 0x46, 0x4b, 0x7d, 0xe9, 0xe2, 0x4b,
            0x93, 0x53, 0xd5, 0x81, 0x4a, 0x83, 0xe5, 0xc5, 0x9f, 0x21, 0x67, 0x9a, 0x13, 0x2b,
            0x0f, 0x64, 0xd3, 0x9f, 0x6d, 0xce, 0xf4, 0x57, 0xac, 0x32, 0x94, 0x2d, 0x30, 0xdb,
            0xe2, 0x74, 0x37, 0x5e, 0x19, 0xad, 0xac, 0x40, 0xae, 0xc5, 0xef, 0xdd, 0x04, 0x3e,
            0x5a, 0x5f, 0x03, 0x79, 0x8a, 0x3f, 0xbc, 0x13, 0xd5, 0xf1, 0xfa, 0x16, 0xcc, 0xb7,
            0xe7, 0x07, 0x2f, 0x59, 0xa5, 0x37, 0xb7, 0x50, 0xa1, 0x2d, 0x1c, 0xbd, 0x54, 0x8d,
            0xde, 0xda, 0x21, 0xb4, 0x23, 0x9c, 0x3e, 0xa9, 0x3a, 0xb3, 0xbd, 0x87, 0xd1, 0xee,
            0xe2, 0xf4, 0x85, 0xeb, 0xec, 0xee, 0x1e, 0x29, 0x76, 0x45, 0xe3, 0x8b, 0x10, 0xac,
            0xf2, 0x88, 0x60, 0x3d, 0xf1, 0x0c, 0x20, 0x8d, 0x89, 0xf2, 0x8c, 0x62, 0x7d, 0xe9,
            0xec, 0x4b, 0x37, 0xa6, 0xea, 0x13, 0x2a, 0xf5, 0x97, 0x17, 0x5f, 0x86, 0x9c, 0x6a,
            0x0e, 0x54, 0x1e, 0x2c, 0x4d, 0x7f, 0xa6, 0x39, 0xd3, 0x5e, 0xb1, 0xf2, 0x50, 0x36,
            0xc1, 0x6c, 0x93, 0xd3, 0x5f, 0xf1, 0xca, 0x70, 0x65, 0x81, 0xb9, 0x16, 0xb7, 0x77,
            0xe3, 0xf8, 0x68, 0x75, 0x0d, 0xe4, 0x28, 0x7e, 0xff, 0x4e, 0xe0, 0xe3, 0xf5, 0x35,
            0x98, 0xa7, 0xe6, 0x87, 0x77, 0xb2, 0x3a, 0xde, 0xdc, 0x82, 0x85, 0xf6, 0xfc, 0xe8,
            0x25, 0x6b, 0xf4, 0xc6, 0x0e, 0x15, 0x3a, 0xc2, 0xf1, 0x93, 0xaa, 0x31, 0x5b, 0x3b,
            0x8c, 0x76, 0x16, 0xa7, 0x0f, 0x5c, 0x67, 0x76, 0xf7, 0x70, 0xb1, 0xbb, 0x30, 0xbe,
            0x30, 0xc1, 0xee, 0x1e, 0x91, 0x62, 0x4f, 0x34, 0x80, 0xff, 0x9c, 0xbf, 0xe6, 0xfc,
            0x00, 0x46, 0xae, 0xb8, 0x93,
        ];
        let expected_dyn: Vec<u8> = (0..600).map(|i| ((i * 17 + (i / 3)) % 95 + 32) as u8).collect();
        assert_eq!(inflate_zlib(z_dyn, Some(600)).unwrap(), expected_dyn);
    }

    #[test]
    fn round_trip_all_levels_various_payloads() {
        let levels = [
            CompressionLevel::Store,
            CompressionLevel::Fast,
            CompressionLevel::Default,
            CompressionLevel::Best,
        ];
        let payloads: Vec<Vec<u8>> = vec![
            vec![],
            vec![0],
            b"a".to_vec(),
            b"ab".to_vec(),
            b"abc".to_vec(),
            b"hello world".to_vec(),
            vec![b'A'; 10000],
            text_corpus(500),
            text_corpus(100_000),
            prng_bytes(1000, 1),
            prng_bytes(80_000, 2),
        ];

        for (pi, data) in payloads.iter().enumerate() {
            for &lvl in &levels {
                let comp = deflate_zlib(data, lvl).unwrap();
                let decomp = inflate_zlib(&comp, Some(data.len())).unwrap();
                assert_eq!(
                    &decomp, data,
                    "zlib round-trip failed payload={} level={:?}",
                    pi, lvl
                );

                let comp_raw = deflate_raw(data, lvl).unwrap();
                let decomp_raw = inflate_raw(&comp_raw, Some(data.len())).unwrap();
                assert_eq!(
                    &decomp_raw, data,
                    "raw round-trip failed payload={} level={:?}",
                    pi, lvl
                );
            }
        }

        // Verify actual compression occurs on repetitive text.
        let corpus = text_corpus(100_000);
        let c_store = deflate_zlib(&corpus, CompressionLevel::Store).unwrap();
        let c_fast = deflate_zlib(&corpus, CompressionLevel::Fast).unwrap();
        let c_def = deflate_zlib(&corpus, CompressionLevel::Default).unwrap();
        let c_best = deflate_zlib(&corpus, CompressionLevel::Best).unwrap();
        assert!(c_fast.len() < corpus.len() / 5, "fast should compress text");
        assert!(c_def.len() < corpus.len() / 10, "default should compress text");
        assert!(c_best.len() <= c_def.len() + 64, "best should be compact");
        assert!(c_store.len() > corpus.len());
    }

    #[test]
    fn chunk_boundary_independence() {
        let data = text_corpus(150_000);
        for &lvl in &[
            CompressionLevel::Store,
            CompressionLevel::Fast,
            CompressionLevel::Default,
            CompressionLevel::Best,
        ] {
            // Streaming deflate with odd chunk sizes.
            let mut ds = DeflateStream::new(lvl);
            let mut comp = Vec::new();
            for chunk in data.chunks(137) {
                comp.extend(ds.update(chunk).unwrap());
            }
            comp.extend(ds.finish().unwrap());

            // Streaming inflate with tiny, odd, and medium chunk sizes.
            for step in [1usize, 2, 3, 7, 19, 64, 513, 4096] {
                let mut is = InflateStream::new();
                let mut out = Vec::new();
                for chunk in comp.chunks(step) {
                    out.extend(is.update(chunk).unwrap());
                }
                assert!(is.is_finished(), "not finished for lvl={:?} step={}", lvl, step);
                out.extend(is.finish().unwrap());
                assert_eq!(out, data, "mismatch for lvl={:?} step={}", lvl, step);
            }
        }
    }

    #[test]
    fn multi_megabyte_streaming_inflate_64kib_chunks() {
        // Build a 4 MiB payload with mixed compressible + high-entropy segments.
        let mut data = Vec::with_capacity(4 * 1024 * 1024);
        let text = text_corpus(65536);
        let rand = prng_bytes(32768, 0x4242);
        while data.len() < 4 * 1024 * 1024 {
            data.extend_from_slice(&text);
            data.extend_from_slice(&rand);
        }
        data.truncate(4 * 1024 * 1024);

        // Compress in 64 KiB chunks.
        let mut ds = DeflateStream::new(CompressionLevel::Default);
        let mut compressed = Vec::new();
        for chunk in data.chunks(65536) {
            compressed.extend(ds.update(chunk).unwrap());
        }
        compressed.extend(ds.finish().unwrap());

        // One-shot inflate.
        let oneshot = inflate_zlib(&compressed, Some(data.len())).unwrap();
        assert_eq!(oneshot, data);

        // Streaming inflate in 64 KiB chunks, verifying incremental emission and bounded working set.
        let mut is = InflateStream::new();
        let mut streamed = Vec::with_capacity(data.len());
        let mut chunks_with_output = 0usize;
        for chunk in compressed.chunks(65536) {
            let piece = is.update(chunk).unwrap();
            if !piece.is_empty() {
                chunks_with_output += 1;
            }
            streamed.extend_from_slice(&piece);
        }
        assert!(is.is_finished());
        assert_eq!(is.total_in(), compressed.len() as u64);
        assert_eq!(is.total_out(), data.len() as u64);
        streamed.extend(is.finish().unwrap());

        assert_eq!(streamed, oneshot);
        assert!(chunks_with_output > 1, "inflate must emit incrementally");
    }

    #[test]
    fn malformed_and_truncated_stream_rejection() {
        let sample = text_corpus(4096);
        let valid = deflate_zlib(&sample, CompressionLevel::Default).unwrap();

        // 1. Every strict prefix must fail with Truncated (or Corrupt if header incomplete/invalid).
        for cut in 0..valid.len() {
            let mut is = InflateStream::new();
            let res = is.update(&valid[..cut]).and_then(|_| is.finish());
            assert!(
                matches!(res, Err(Error::Truncated)),
                "cut={} expected Truncated, got {:?}",
                cut,
                res
            );
        }

        // 2. Trailing garbage must be rejected as Corrupt.
        let mut with_garbage = valid.clone();
        with_garbage.push(0x00);
        assert!(matches!(
            inflate_zlib(&with_garbage, None),
            Err(Error::Corrupt(_))
        ));

        // Streaming update must also reject trailing garbage fed in a subsequent chunk.
        let mut is = InflateStream::new();
        let _ = is.update(&valid).unwrap();
        assert!(is.is_finished());
        assert!(matches!(is.update(&[0xff]), Err(Error::Corrupt(_))));

        // 3. Corrupted Adler-32 trailer must be rejected.
        let mut bad_adler = valid.clone();
        let last = bad_adler.len() - 1;
        bad_adler[last] ^= 0x01;
        assert!(matches!(
            inflate_zlib(&bad_adler, None),
            Err(Error::Corrupt(_))
        ));

        // 4. Bad zlib header FCHECK.
        assert!(matches!(
            inflate_zlib(&[0x78, 0x9d, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01], None),
            Err(Error::Corrupt(_))
        ));

        // 5. Unsupported compression method (CM != 8).
        assert!(matches!(
            inflate_zlib(&[0x79, 0x85, 0x00], None),
            Err(Error::Corrupt(_))
        ));

        // 6. Preset dictionary flag set (FDICT).
        assert!(matches!(
            inflate_zlib(&[0x78, 0xbb, 0x00, 0x00, 0x00, 0x00], None),
            Err(Error::Corrupt(_))
        ));

        // 7. Reserved BTYPE = 3 (raw).
        assert!(matches!(inflate_raw(&[0b0000_0111], None), Err(Error::Corrupt(_))));

        // 8. Stored block LEN != !NLEN (raw).
        assert!(matches!(
            inflate_raw(&[0x01, 0x03, 0x00, 0x00, 0x00], None),
            Err(Error::Corrupt(_))
        ));

        // 9. Back-to-back streams with update_into report exact consumed bytes (both one-shot and chunked).
        let mut concat = valid.clone();
        concat.extend_from_slice(&valid);
        let mut is1 = InflateStream::new();
        let mut out1 = Vec::new();
        let consumed1 = is1.update_into(&concat, &mut out1).unwrap();
        assert!(is1.is_finished());
        assert_eq!(consumed1, valid.len());
        assert_eq!(out1, sample);

        let mut is2 = InflateStream::new();
        let mut out2 = Vec::new();
        let consumed2 = is2.update_into(&concat[consumed1..], &mut out2).unwrap();
        assert!(is2.is_finished());
        assert_eq!(consumed2, valid.len());
        assert_eq!(out2, sample);

        // Also test chunked back-to-back with small chunks crossing the trailer boundary.
        for chunk_sz in [1usize, 3, 5, 7, 13] {
            let mut stream = InflateStream::new();
            let mut decoded = Vec::new();
            let mut offset = 0usize;
            while !stream.is_finished() {
                let end = (offset + chunk_sz).min(concat.len());
                let used = stream.update_into(&concat[offset..end], &mut decoded).unwrap();
                offset += used;
                if used == 0 && !stream.is_finished() {
                    panic!("stalled without finishing");
                }
            }
            assert_eq!(stream.total_in(), valid.len() as u64);
            assert_eq!(offset, valid.len(), "chunk_sz={} offset mismatch", chunk_sz);
            assert_eq!(decoded, sample);
        }
    }

    #[test]
    fn rle_and_overlapping_distance_copies() {
        // Test dist=1, dist=2, dist=3, and dist=32768 boundary matches.
        let mut data = Vec::new();
        data.extend(std::iter::repeat_n(b'X', 5000));
        for _ in 0..2000 {
            data.extend_from_slice(b"AB");
        }
        for _ in 0..2000 {
            data.extend_from_slice(b"XYZ");
        }
        // Pattern repeating at exact 32768-byte distance.
        let marker = b"EXACT_WINDOW_BOUNDARY_MARKER_1234567890";
        data.extend_from_slice(marker);
        data.extend_from_slice(&prng_bytes(WINDOW_SIZE - marker.len(), 99));
        data.extend_from_slice(marker);

        for &lvl in &[
            CompressionLevel::Fast,
            CompressionLevel::Default,
            CompressionLevel::Best,
        ] {
            let comp = deflate_zlib(&data, lvl).unwrap();
            let decomp = inflate_zlib(&comp, Some(data.len())).unwrap();
            assert_eq!(decomp, data, "failed at level {:?}", lvl);
        }
    }
}
