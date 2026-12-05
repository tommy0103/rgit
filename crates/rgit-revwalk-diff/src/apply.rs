//! Patch parsing and application (`git apply`).
//!
//! Hidden invariants:
//! - Preserves exact skeleton signatures (`Patch`, `ApplyOptions`, `IndexUpdate`, `ApplyResult`,
//!   `parse_patch`, `apply_patch`) while adding [`apply_patch_with_index`] for `--cached`/`--index`
//!   and optional 3-way merge fallback without depending on `rgit-index-worktree`.
//! - Never writes `.git/index` directly; returns exact `Vec<IndexUpdate>` records for the caller.
//! - Rejects path traversal (`..`, absolute paths, `.git` components, NUL bytes) before touching
//!   any filesystem path.
//! - In default (non-`--reject`) mode, validates all patches in memory first so a failure in a
//!   later file leaves the worktree untouched (atomic all-or-nothing semantics).

use crate::diff::{Hunk, Line, LineKind};
use crate::error::{Error, Result};
use crate::indexview::IndexView;
use rgit_object::{hash_object, ObjectId, ObjectKind};
use rgit_odb_pack::{apply_delta, Odb};
use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

/// One parsed patch (a single `diff --git` / `---`/`+++` file section).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Patch {
    /// Old path as written in the patch (`None` for creation).
    pub old_path: Option<Vec<u8>>,
    /// New path as written in the patch (`None` for deletion).
    pub new_path: Option<Vec<u8>>,
    /// Old mode, when the patch declares one.
    pub old_mode: Option<u32>,
    /// New mode, when the patch declares one.
    pub new_mode: Option<u32>,
    /// Old blob id from the `index` line.
    pub old_id: Option<ObjectId>,
    /// New blob id from the `index` line.
    pub new_id: Option<ObjectId>,
    /// True when the patch is a pure rename with no content change.
    pub rename_only: bool,
    /// True when the patch carries binary content (`GIT binary patch` / `Binary files ...`).
    pub binary: bool,
    /// Raw unified-diff hunks.
    pub hunks: Vec<crate::diff::Hunk>,
}

/// Options controlling patch application.
#[derive(Clone, Debug, Default)]
pub struct ApplyOptions {
    /// Only check whether the patch applies (`--check`).
    pub check_only: bool,
    /// Apply to the index instead of the worktree (`--cached`).
    pub cached: bool,
    /// Apply to both worktree and index (`--index`).
    pub index: bool,
    /// Allow fuzzy line matching (`-C<n>` / default fuzz).
    pub fuzz: usize,
    /// Ignore whitespace when matching context (`--ignore-whitespace`).
    pub ignore_whitespace: bool,
    /// Strip `n` leading path components (`-p<n>`).
    pub strip: usize,
    /// Directory to apply inside (`--directory`).
    pub directory: Option<PathBuf>,
    /// Apply in reverse (`-R`).
    pub reverse: bool,
    /// Write `.rej` files and apply cleanly matching hunks (`--reject`).
    pub reject: bool,
}

/// An index mutation produced by applying a patch with `--index` / `--cached`.
///
/// The revision/diff layer never writes the index itself; the caller (index crate or CLI)
/// applies these updates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexUpdate {
    /// Repository-relative path.
    pub path: Vec<u8>,
    /// New mode, when changed.
    pub mode: Option<u32>,
    /// New blob id, when content changed.
    pub id: Option<ObjectId>,
    /// True when the path must be removed from the index.
    pub remove: bool,
}

/// Outcome of applying patches.
#[derive(Clone, Debug, Default)]
pub struct ApplyResult {
    /// Paths successfully applied.
    pub applied: Vec<PathBuf>,
    /// Index updates the caller must commit (empty unless `--index`/`--cached`).
    pub index_updates: Vec<IndexUpdate>,
    /// Paths that failed to apply, with rejection details.
    pub rejected: Vec<(PathBuf, String)>,
}

impl ApplyResult {
    /// True when every patch applied cleanly.
    pub fn is_clean(&self) -> bool {
        self.rejected.is_empty()
    }
}

/// Callback type for `--3way` fallback when a patch fails to apply cleanly to the target file
/// but the base blob is available in `Odb`.
///
/// Arguments: `(path, base_bytes, ours_bytes, theirs_bytes) -> Result<(merged_bytes, had_conflicts)>`.
pub type ThreeWayHook<'a> =
    &'a dyn Fn(&Path, &[u8], &[u8], &[u8]) -> Result<(Vec<u8>, bool)>;

// ---------------------------------------------------------------------------
// Internal metadata encoding on `Patch` (preserving exact `Patch` public fields)
// ---------------------------------------------------------------------------

/// Internal sentinel `Hunk.funcname` prefix for `\ No newline at end of file` metadata
/// encoded on individual hunks or binary payloads without changing `Patch`'s public fields.
const NO_NL_MARKER_OLD: &str = "\x1eNO_NL_OLD";
const NO_NL_MARKER_NEW: &str = "\x1eNO_NL_NEW";
const BINARY_DATA_PREFIX: &str = "\x1eGIT_BINARY:";
const COPY_FLAG_SENTINEL: &str = "\x1eCOPY_FROM";

/// Decoded binary payload from a `GIT binary patch` section.
#[derive(Clone, Debug, PartialEq, Eq)]
enum BinaryFragment {
    Literal { expected_len: usize, data: Vec<u8> },
    Delta { expected_len: usize, delta: Vec<u8> },
}

#[derive(Clone, Debug, Default)]
struct BinaryPatchData {
    forward: Option<BinaryFragment>,
    reverse: Option<BinaryFragment>,
}

// ---------------------------------------------------------------------------
// Pure-Rust RFC 1950 / RFC 1951 (zlib) inflate for `GIT binary patch`
// ---------------------------------------------------------------------------
// Note: `rgit-revwalk-diff` depends only on `rgit-object`, `rgit-refs-config`, and
// `rgit-odb-pack` (no direct `rgit-hash-zlib` dependency in `Cargo.toml`). Keeping a compact,
// self-contained, pure-safe RFC 1950/1951 inflater here avoids modifying `Cargo.toml` while
// fully decoding Git binary patches (stored, fixed, and dynamic Huffman).

const DEFLATE_LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const DEFLATE_LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DEFLATE_DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DEFLATE_DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const DEFLATE_CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn ensure(&mut self, n: u32) -> Result<()> {
        while self.bit_cnt < n {
            if self.byte_pos >= self.data.len() {
                return Err(Error::BadInput("truncated zlib stream in binary patch".into()));
            }
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_cnt % 8;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_u16_le(&mut self) -> Result<u16> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_byte(&mut self) -> Result<u8> {
        Ok(self.read_bits(8)? as u8)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize > 15 {
                return Err(Error::BadInput("invalid Huffman code length".into()));
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for bits in 1..=15 {
            offsets[bits] = total;
            total += counts[bits] as usize;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize];
                symbols[idx] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(HuffTable { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;
        for len in 1..=15 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(Error::BadInput("invalid Huffman code in binary patch".into()))
    }
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in data {
        s1 = (s1 + b as u32) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn inflate_zlib_bytes(input: &[u8]) -> Result<Vec<u8>> {
    if input.len() < 6 {
        return Err(Error::BadInput("zlib stream too short in binary patch".into()));
    }
    let cmf = input[0];
    let flg = input[1];
    if (cmf & 0x0f) != 8 || (((cmf as u16) << 8) | (flg as u16)) % 31 != 0 {
        return Err(Error::BadInput("invalid zlib header in binary patch".into()));
    }
    let mut start = 2usize;
    if (flg & 0x20) != 0 {
        if input.len() < 10 {
            return Err(Error::BadInput("truncated zlib dict header".into()));
        }
        start += 4;
    }

    let mut br = BitReader::new(&input[start..]);
    let mut out = Vec::new();

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_u16_le()?;
                let nlen = br.read_u16_le()?;
                if len != !nlen {
                    return Err(Error::BadInput("corrupt stored block in binary patch".into()));
                }
                for _ in 0..len {
                    out.push(br.read_byte()?);
                }
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    let mut lit_lens = vec![0u8; 288];
                    for i in 0..=143 {
                        lit_lens[i] = 8;
                    }
                    for i in 144..=255 {
                        lit_lens[i] = 9;
                    }
                    for i in 256..=279 {
                        lit_lens[i] = 7;
                    }
                    for i in 280..=287 {
                        lit_lens[i] = 8;
                    }
                    let dist_lens = vec![5u8; 32];
                    (HuffTable::build(&lit_lens)?, HuffTable::build(&dist_lens)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[DEFLATE_CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_table = HuffTable::build(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_table.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().ok_or_else(|| {
                                    Error::BadInput("invalid repeat in Huffman table".into())
                                })?;
                                let rep = br.read_bits(2)? as usize + 3;
                                for _ in 0..rep {
                                    lens.push(prev);
                                }
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lens.resize(lens.len() + rep, 0);
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lens.resize(lens.len() + rep, 0);
                            }
                            _ => {
                                return Err(Error::BadInput("invalid code length symbol".into()));
                            }
                        }
                    }
                    if lens.len() != total {
                        return Err(Error::BadInput("Huffman table length overflow".into()));
                    }
                    (
                        HuffTable::build(&lens[..hlit])?,
                        HuffTable::build(&lens[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_table.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let len_idx = (sym - 257) as usize;
                        if len_idx >= DEFLATE_LEN_BASE.len() {
                            return Err(Error::BadInput("invalid DEFLATE length symbol".into()));
                        }
                        let length = DEFLATE_LEN_BASE[len_idx] as usize
                            + br.read_bits(DEFLATE_LEN_EXTRA[len_idx] as u32)? as usize;
                        let dist_sym = dist_table.decode(&mut br)? as usize;
                        if dist_sym >= DEFLATE_DIST_BASE.len() {
                            return Err(Error::BadInput("invalid DEFLATE distance symbol".into()));
                        }
                        let dist = DEFLATE_DIST_BASE[dist_sym] as usize
                            + br.read_bits(DEFLATE_DIST_EXTRA[dist_sym] as u32)? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err(Error::BadInput("DEFLATE back-reference out of bounds".into()));
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err(Error::BadInput("invalid DEFLATE block type".into())),
        }
        if bfinal != 0 {
            break;
        }
    }

    br.align_byte();
    let c0 = br.read_byte()? as u32;
    let c1 = br.read_byte()? as u32;
    let c2 = br.read_byte()? as u32;
    let c3 = br.read_byte()? as u32;
    let expected_adler = (c0 << 24) | (c1 << 16) | (c2 << 8) | c3;
    if adler32(&out) != expected_adler {
        return Err(Error::BadInput("zlib Adler-32 checksum mismatch in binary patch".into()));
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// Git base85 decoding (used in `GIT binary patch`)
// ---------------------------------------------------------------------------

const BASE85_ALPHABET: &[u8; 85] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~";

fn base85_val(b: u8) -> Option<u32> {
    BASE85_ALPHABET.iter().position(|&c| c == b).map(|i| i as u32)
}

fn decode_base85_line(line: &[u8]) -> Result<Vec<u8>> {
    if line.is_empty() {
        return Err(Error::BadInput("empty base85 line".into()));
    }
    let expected_bytes = match line[0] {
        b'A'..=b'Z' => (line[0] - b'A' + 1) as usize,
        b'a'..=b'z' => (line[0] - b'a' + 27) as usize,
        _ => {
            return Err(Error::BadInput(format!(
                "invalid base85 length prefix '{}'",
                line[0] as char
            )));
        }
    };
    let body = &line[1..];
    let groups = expected_bytes.div_ceil(4);
    if body.len() != groups * 5 {
        return Err(Error::BadInput(format!(
            "base85 line length mismatch: expected {}, got {}",
            groups * 5,
            body.len()
        )));
    }
    let mut out = Vec::with_capacity(groups * 4);
    for chunk in body.chunks_exact(5) {
        let mut acc: u64 = 0;
        for &c in chunk {
            let v = base85_val(c).ok_or_else(|| {
                Error::BadInput(format!("invalid base85 character '{}'", c as char))
            })?;
            acc = acc * 85 + v as u64;
        }
        if acc > u32::MAX as u64 {
            return Err(Error::BadInput("base85 group overflow".into()));
        }
        let w = acc as u32;
        out.extend_from_slice(&w.to_be_bytes());
    }
    out.truncate(expected_bytes);
    Ok(out)
}

// ---------------------------------------------------------------------------
// C-quoted path unescaping & path parsing
// ---------------------------------------------------------------------------

/// Unescapes a Git C-quoted path (`"..."`), handling `\a`, `\b`, `\f`, `\n`, `\r`, `\t`, `\v`,
/// `\"`, `\\`, and 3-digit octal escapes `\NNN`.
fn unquote_c_path(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() >= 2 && raw[0] == b'"' && raw[raw.len() - 1] == b'"' {
        let inner = &raw[1..raw.len() - 1];
        let mut out = Vec::with_capacity(inner.len());
        let mut i = 0;
        while i < inner.len() {
            if inner[i] != b'\\' {
                out.push(inner[i]);
                i += 1;
                continue;
            }
            i += 1;
            if i >= inner.len() {
                return Err(Error::BadInput("trailing backslash in C-quoted path".into()));
            }
            match inner[i] {
                b'a' => {
                    out.push(0x07);
                    i += 1;
                }
                b'b' => {
                    out.push(0x08);
                    i += 1;
                }
                b'f' => {
                    out.push(0x0c);
                    i += 1;
                }
                b'n' => {
                    out.push(b'\n');
                    i += 1;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 1;
                }
                b't' => {
                    out.push(b'\t');
                    i += 1;
                }
                b'v' => {
                    out.push(0x0b);
                    i += 1;
                }
                b'"' => {
                    out.push(b'"');
                    i += 1;
                }
                b'\\' => {
                    out.push(b'\\');
                    i += 1;
                }
                b'0'..=b'7' => {
                    if i + 2 >= inner.len()
                        || !matches!(inner[i + 1], b'0'..=b'7')
                        || !matches!(inner[i + 2], b'0'..=b'7')
                    {
                        return Err(Error::BadInput(
                            "invalid octal escape in C-quoted path".into(),
                        ));
                    }
                    let val = ((inner[i] - b'0') as u16) * 64
                        + ((inner[i + 1] - b'0') as u16) * 8
                        + ((inner[i + 2] - b'0') as u16);
                    if val > 255 {
                        return Err(Error::BadInput("octal escape > 255 in C-quoted path".into()));
                    }
                    out.push(val as u8);
                    i += 3;
                }
                other => {
                    return Err(Error::BadInput(format!(
                        "unknown escape '\\{}' in C-quoted path",
                        other as char
                    )));
                }
            }
        }
        Ok(out)
    } else {
        Ok(raw.to_vec())
    }
}

/// Parses a single path from a `--- ` / `+++ ` header line (stripping trailing `\t...` timestamp
/// or trailing `\t` appended by Git for filenames with spaces).
fn parse_header_path(rest: &[u8]) -> Result<Option<Vec<u8>>> {
    let trimmed = if rest.starts_with(b"\"") {
        // Find matching closing quote.
        let mut i = 1;
        let mut escaped = false;
        while i < rest.len() {
            if escaped {
                escaped = false;
            } else if rest[i] == b'\\' {
                escaped = true;
            } else if rest[i] == b'"' {
                break;
            }
            i += 1;
        }
        if i >= rest.len() {
            return Err(Error::BadInput("unterminated quoted path in diff header".into()));
        }
        unquote_c_path(&rest[..=i])?
    } else {
        // Tab separates filename from timestamp in unified diffs (`--- a/f\t2024-...`).
        let end = rest
            .iter()
            .position(|&b| b == b'\t')
            .unwrap_or(rest.len());
        rest[..end].to_vec()
    };

    if trimmed == b"/dev/null" {
        Ok(None)
    } else {
        Ok(Some(trimmed))
    }
}

/// Parses the two paths after `diff --git `.
/// Handles quoted paths and unquoted paths (including spaces when `a/<p> b/<p>` match).
fn parse_diff_git_paths(rest: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut pos = 0;
    while pos < rest.len() && rest[pos] == b' ' {
        pos += 1;
    }
    let slice = &rest[pos..];

    if slice.starts_with(b"\"") {
        let (first, next) = parse_one_token_from_diff_git(slice)?;
        let mut p2 = next;
        while p2 < slice.len() && slice[p2] == b' ' {
            p2 += 1;
        }
        let (second, _) = parse_one_token_from_diff_git(&slice[p2..])?;
        return Ok((first, second));
    }

    // Fast path: if the second path is quoted, split right before `"`.
    if let Some(qpos) = slice.windows(2).position(|w| w == b" \"") {
        let first = slice[..qpos].to_vec();
        let (second, _) = parse_one_token_from_diff_git(&slice[qpos + 1..])?;
        return Ok((first, second));
    }

    // Unquoted paths: if there is a single space, split there.
    let spaces: Vec<usize> = slice
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| if b == b' ' { Some(i) } else { None })
        .collect();

    if spaces.is_empty() {
        return Err(Error::BadInput("malformed diff --git header".into()));
    }
    if spaces.len() == 1 {
        let sp = spaces[0];
        return Ok((slice[..sp].to_vec(), slice[sp + 1..].to_vec()));
    }

    // Multiple spaces (e.g. path contains a space): look for split where strip-1 components match.
    for &sp in &spaces {
        let left = &slice[..sp];
        let right = &slice[sp + 1..];
        let l_tail = left
            .iter()
            .position(|&b| b == b'/')
            .map(|i| &left[i + 1..]);
        let r_tail = right
            .iter()
            .position(|&b| b == b'/')
            .map(|i| &right[i + 1..]);
        if l_tail.is_some() && l_tail == r_tail {
            return Ok((left.to_vec(), right.to_vec()));
        }
    }

    // Fallback: split at first space.
    let sp = spaces[0];
    Ok((slice[..sp].to_vec(), slice[sp + 1..].to_vec()))
}

fn parse_one_token_from_diff_git(slice: &[u8]) -> Result<(Vec<u8>, usize)> {
    if slice.starts_with(b"\"") {
        let mut i = 1;
        let mut escaped = false;
        while i < slice.len() {
            if escaped {
                escaped = false;
            } else if slice[i] == b'\\' {
                escaped = true;
            } else if slice[i] == b'"' {
                let path = unquote_c_path(&slice[..=i])?;
                return Ok((path, i + 1));
            }
            i += 1;
        }
        Err(Error::BadInput("unterminated quote in diff --git header".into()))
    } else {
        let end = slice
            .iter()
            .position(|&b| b == b' ')
            .unwrap_or(slice.len());
        Ok((slice[..end].to_vec(), end))
    }
}

fn parse_octal_mode(bytes: &[u8]) -> Option<u32> {
    let s = std::str::from_utf8(bytes).ok()?.trim();
    u32::from_str_radix(s, 8).ok()
}

/// Parses `@@ -old_start[,old_count] +new_start[,new_count] @@[ funcname]`.
fn parse_hunk_header(line: &[u8]) -> Result<(usize, usize, usize, usize, Option<String>)> {
    if !line.starts_with(b"@@ ") {
        return Err(Error::BadInput("invalid hunk header".into()));
    }
    let after_open = &line[3..];
    let close_pos = after_open
        .windows(3)
        .position(|w| w == b" @@")
        .ok_or_else(|| Error::BadInput("unterminated hunk header".into()))?;
    let range_str = std::str::from_utf8(&after_open[..close_pos])
        .map_err(|_| Error::BadInput("non-UTF-8 hunk range".into()))?;
    let mut parts = range_str.split_whitespace();
    let old_part = parts
        .next()
        .ok_or_else(|| Error::BadInput("missing old hunk range".into()))?;
    let new_part = parts
        .next()
        .ok_or_else(|| Error::BadInput("missing new hunk range".into()))?;

    let (old_start, old_count) = parse_range(old_part, '-')?;
    let (new_start, new_count) = parse_range(new_part, '+')?;

    let rest = &after_open[close_pos + 3..];
    let funcname = if rest.is_empty() {
        None
    } else {
        let trimmed = rest.strip_prefix(b" ").unwrap_or(rest);
        if trimmed.is_empty() {
            None
        } else {
            Some(String::from_utf8_lossy(trimmed).into_owned())
        }
    };

    Ok((old_start, old_count, new_start, new_count, funcname))
}

fn parse_range(tok: &str, prefix: char) -> Result<(usize, usize)> {
    let body = tok
        .strip_prefix(prefix)
        .ok_or_else(|| Error::BadInput(format!("invalid hunk range '{}'", tok)))?;
    if let Some((a, b)) = body.split_once(',') {
        let start = a
            .parse::<usize>()
            .map_err(|_| Error::BadInput(format!("invalid hunk start '{}'", a)))?;
        let count = b
            .parse::<usize>()
            .map_err(|_| Error::BadInput(format!("invalid hunk count '{}'", b)))?;
        Ok((start, count))
    } else {
        let start = body
            .parse::<usize>()
            .map_err(|_| Error::BadInput(format!("invalid hunk start '{}'", body)))?;
        Ok((start, 1))
    }
}

/// Encodes `BinaryPatchData` into an internal marker `Hunk` attached to `patch.hunks` so
/// `Patch`'s exact skeleton struct fields remain untouched while carrying full binary payloads.
fn encode_binary_hunk(data: &BinaryPatchData) -> Hunk {
    let mut lines = Vec::new();
    if let Some(frag) = &data.forward {
        let (kind_tag, expected_len, payload) = match frag {
            BinaryFragment::Literal { expected_len, data } => (b'L', *expected_len, data.as_slice()),
            BinaryFragment::Delta {
                expected_len,
                delta,
            } => (b'D', *expected_len, delta.as_slice()),
        };
        let mut buf = Vec::with_capacity(1 + 8 + payload.len());
        buf.push(kind_tag);
        buf.extend_from_slice(&(expected_len as u64).to_be_bytes());
        buf.extend_from_slice(payload);
        lines.push(Line {
            kind: LineKind::Added,
            content: buf,
        });
    }
    if let Some(frag) = &data.reverse {
        let (kind_tag, expected_len, payload) = match frag {
            BinaryFragment::Literal { expected_len, data } => (b'L', *expected_len, data.as_slice()),
            BinaryFragment::Delta {
                expected_len,
                delta,
            } => (b'D', *expected_len, delta.as_slice()),
        };
        let mut buf = Vec::with_capacity(1 + 8 + payload.len());
        buf.push(kind_tag);
        buf.extend_from_slice(&(expected_len as u64).to_be_bytes());
        buf.extend_from_slice(payload);
        lines.push(Line {
            kind: LineKind::Removed,
            content: buf,
        });
    }
    Hunk {
        old_start: 0,
        old_count: 0,
        new_start: 0,
        new_count: 0,
        funcname: Some(BINARY_DATA_PREFIX.to_string()),
        lines,
    }
}

fn decode_binary_hunks(hunks: &[Hunk]) -> Option<BinaryPatchData> {
    let hunk = hunks
        .iter()
        .find(|h| h.funcname.as_deref() == Some(BINARY_DATA_PREFIX))?;
    let mut out = BinaryPatchData::default();
    for line in &hunk.lines {
        if line.content.len() < 9 {
            continue;
        }
        let kind_tag = line.content[0];
        let mut len_bytes = [0u8; 8];
        len_bytes.copy_from_slice(&line.content[1..9]);
        let expected_len = u64::from_be_bytes(len_bytes) as usize;
        let payload = line.content[9..].to_vec();
        let frag = match kind_tag {
            b'L' => BinaryFragment::Literal {
                expected_len,
                data: payload,
            },
            b'D' => BinaryFragment::Delta {
                expected_len,
                delta: payload,
            },
            _ => continue,
        };
        match line.kind {
            LineKind::Added => out.forward = Some(frag),
            LineKind::Removed => out.reverse = Some(frag),
            LineKind::Context => {}
        }
    }
    Some(out)
}

fn is_meta_hunk(h: &Hunk) -> bool {
    matches!(
        h.funcname.as_deref(),
        Some(BINARY_DATA_PREFIX) | Some(COPY_FLAG_SENTINEL)
    )
}

fn is_copy_patch(p: &Patch) -> bool {
    p.hunks
        .iter()
        .any(|h| h.funcname.as_deref() == Some(COPY_FLAG_SENTINEL))
}

fn split_no_nl_flags(funcname: &Option<String>) -> (Option<String>, bool, bool) {
    let Some(s) = funcname else {
        return (None, false, false);
    };
    let mut rest = s.as_str();
    let mut no_nl_old = false;
    let mut no_nl_new = false;
    loop {
        if let Some(r) = rest.strip_suffix(NO_NL_MARKER_NEW) {
            no_nl_new = true;
            rest = r;
        } else if let Some(r) = rest.strip_suffix(NO_NL_MARKER_OLD) {
            no_nl_old = true;
            rest = r;
        } else {
            break;
        }
    }
    let clean = if rest.is_empty() {
        None
    } else {
        Some(rest.to_string())
    };
    (clean, no_nl_old, no_nl_new)
}

fn attach_no_nl_flags(funcname: &mut Option<String>, no_nl_old: bool, no_nl_new: bool) {
    if !no_nl_old && !no_nl_new {
        return;
    }
    let mut s = funcname.take().unwrap_or_default();
    if no_nl_old {
        s.push_str(NO_NL_MARKER_OLD);
    }
    if no_nl_new {
        s.push_str(NO_NL_MARKER_NEW);
    }
    *funcname = Some(s);
}

/// Parses a unified diff (possibly containing several file sections).
///
/// Supports:
/// - `diff --git a/... b/...` sections (with optional commit message / email preamble before
///   the first patch)
/// - Plain unified diffs starting directly with `--- ` / `+++ `
/// - Extended headers: `old mode`, `new mode`, `deleted file mode`, `new file mode`,
///   `rename from`, `rename to`, `copy from`, `copy to`, `similarity index`, `dissimilarity index`,
///   `index <old>..<new> [<mode>]`
/// - C-quoted filenames with escapes and octal UTF-8 bytes
/// - `\ No newline at end of file` markers
/// - `GIT binary patch` (base85 + zlib `literal` & `delta` forward/reverse payloads) and
///   `Binary files ... differ`
pub fn parse_patch(text: &[u8]) -> Result<Vec<Patch>> {
    // Split into raw lines without trailing `\n` (and strip `\r` only on header lines where safe).
    let mut raw_lines: Vec<&[u8]> = Vec::new();
    let mut start = 0;
    for (i, &b) in text.iter().enumerate() {
        if b == b'\n' {
            raw_lines.push(&text[start..i]);
            start = i + 1;
        }
    }
    if start < text.len() {
        raw_lines.push(&text[start..]);
    }

    let mut patches: Vec<Patch> = Vec::new();
    let mut idx = 0;

    while idx < raw_lines.len() {
        let line = strip_cr(raw_lines[idx]);

        if let Some(rest) = line.strip_prefix(b"diff --git ") {
            let (old_hdr, new_hdr) = parse_diff_git_paths(rest)?;
            let mut patch = Patch {
                old_path: Some(old_hdr),
                new_path: Some(new_hdr),
                ..Patch::default()
            };
            idx += 1;

            let mut saw_rename_from = false;
            let mut saw_rename_to = false;
            let mut saw_copy = false;
            let mut saw_new_file_mode = false;
            let mut saw_deleted_file_mode = false;

            // Parse extended headers until `--- `, `GIT binary patch`, `Binary files`, next `diff --git`, or EOF.
            while idx < raw_lines.len() {
                let l = strip_cr(raw_lines[idx]);
                if l.starts_with(b"diff --git ") {
                    break;
                } else if let Some(m) = l.strip_prefix(b"old mode ") {
                    patch.old_mode = parse_octal_mode(m);
                    idx += 1;
                } else if let Some(m) = l.strip_prefix(b"new mode ") {
                    patch.new_mode = parse_octal_mode(m);
                    idx += 1;
                } else if let Some(m) = l.strip_prefix(b"new file mode ") {
                    patch.new_mode = parse_octal_mode(m);
                    patch.old_path = None;
                    saw_new_file_mode = true;
                    idx += 1;
                } else if let Some(m) = l.strip_prefix(b"deleted file mode ") {
                    patch.old_mode = parse_octal_mode(m);
                    patch.new_path = None;
                    saw_deleted_file_mode = true;
                    idx += 1;
                } else if let Some(p) = l.strip_prefix(b"rename from ") {
                    // Rename header paths have no `a/` prefix; prepend `a/` only if original
                    // `diff --git` had a prefix so `-p1` strips consistently.
                    let unquoted = unquote_c_path(p)?;
                    patch.old_path = Some(preserve_prefix_if_needed(patch.old_path.as_deref(), unquoted, b"a/"));
                    saw_rename_from = true;
                    idx += 1;
                } else if let Some(p) = l.strip_prefix(b"rename to ") {
                    let unquoted = unquote_c_path(p)?;
                    patch.new_path = Some(preserve_prefix_if_needed(patch.new_path.as_deref(), unquoted, b"b/"));
                    saw_rename_to = true;
                    idx += 1;
                } else if let Some(p) = l.strip_prefix(b"copy from ") {
                    let unquoted = unquote_c_path(p)?;
                    patch.old_path = Some(preserve_prefix_if_needed(patch.old_path.as_deref(), unquoted, b"a/"));
                    saw_copy = true;
                    idx += 1;
                } else if let Some(p) = l.strip_prefix(b"copy to ") {
                    let unquoted = unquote_c_path(p)?;
                    patch.new_path = Some(preserve_prefix_if_needed(patch.new_path.as_deref(), unquoted, b"b/"));
                    saw_copy = true;
                    idx += 1;
                } else if l.starts_with(b"similarity index ")
                    || l.starts_with(b"dissimilarity index ")
                {
                    idx += 1;
                } else if let Some(rest) = l.strip_prefix(b"index ") {
                    parse_index_header(rest, &mut patch);
                    idx += 1;
                } else if l.starts_with(b"--- ") {
                    let old_p = parse_header_path(&l[4..])?;
                    if old_p.is_none() {
                        patch.old_path = None;
                    } else if !saw_new_file_mode {
                        patch.old_path = old_p;
                    }
                    idx += 1;
                    if idx < raw_lines.len() {
                        let l2 = strip_cr(raw_lines[idx]);
                        if let Some(p2) = l2.strip_prefix(b"+++ ") {
                            let new_p = parse_header_path(p2)?;
                            if new_p.is_none() {
                                patch.new_path = None;
                            } else if !saw_deleted_file_mode {
                                patch.new_path = new_p;
                            }
                            idx += 1;
                        }
                    }
                    parse_hunks(&raw_lines, &mut idx, &mut patch.hunks)?;
                    break;
                } else if l == b"GIT binary patch" {
                    patch.binary = true;
                    idx += 1;
                    let bin_data = parse_git_binary_patch(&raw_lines, &mut idx)?;
                    patch.hunks.push(encode_binary_hunk(&bin_data));
                    break;
                } else if l.starts_with(b"Binary files ") && l.ends_with(b" differ") {
                    patch.binary = true;
                    idx += 1;
                    break;
                } else {
                    break;
                }
            }

            if saw_rename_from && saw_rename_to && patch.hunks.is_empty() && !patch.binary {
                patch.rename_only = true;
            }
            if saw_copy {
                patch.hunks.push(Hunk {
                    old_start: 0,
                    old_count: 0,
                    new_start: 0,
                    new_count: 0,
                    funcname: Some(COPY_FLAG_SENTINEL.to_string()),
                    lines: Vec::new(),
                });
            }
            patches.push(patch);
        } else if line.starts_with(b"--- ")
            && idx + 1 < raw_lines.len()
            && strip_cr(raw_lines[idx + 1]).starts_with(b"+++ ")
        {
            // Plain unified diff without `diff --git` header.
            let old_path = parse_header_path(&line[4..])?;
            let new_path = parse_header_path(&strip_cr(raw_lines[idx + 1])[4..])?;
            idx += 2;
            let mut patch = Patch {
                old_path,
                new_path,
                ..Patch::default()
            };
            parse_hunks(&raw_lines, &mut idx, &mut patch.hunks)?;
            if !patch.hunks.is_empty() {
                patches.push(patch);
            }
        } else {
            // Skip preamble / commit message / separator lines.
            idx += 1;
        }
    }

    Ok(patches)
}

fn strip_cr(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r").unwrap_or(line)
}

fn preserve_prefix_if_needed(existing: Option<&[u8]>, bare: Vec<u8>, default_prefix: &[u8]) -> Vec<u8> {
    if let Some(ex) = existing {
        if ex.starts_with(default_prefix) && !bare.starts_with(default_prefix) {
            let mut prefixed = Vec::with_capacity(default_prefix.len() + bare.len());
            prefixed.extend_from_slice(default_prefix);
            prefixed.extend_from_slice(&bare);
            return prefixed;
        }
    }
    bare
}

fn parse_index_header(rest: &[u8], patch: &mut Patch) {
    // Format: `<old_hex>..<new_hex>[ <mode>]`
    let s = match std::str::from_utf8(rest) {
        Ok(v) => v.trim(),
        Err(_) => return,
    };
    let mut parts = s.split_whitespace();
    if let Some(range) = parts.next() {
        if let Some((old_hex, new_hex)) = range.split_once("..") {
            if old_hex.len() == 40 {
                if let Ok(oid) = ObjectId::from_hex(old_hex) {
                    patch.old_id = if oid.is_null() { None } else { Some(oid) };
                }
            }
            if new_hex.len() == 40 {
                if let Ok(oid) = ObjectId::from_hex(new_hex) {
                    patch.new_id = if oid.is_null() { None } else { Some(oid) };
                }
            }
        }
    }
    if let Some(mode_str) = parts.next() {
        if let Ok(m) = u32::from_str_radix(mode_str, 8) {
            if patch.old_mode.is_none() && patch.old_path.is_some() {
                patch.old_mode = Some(m);
            }
            if patch.new_mode.is_none() && patch.new_path.is_some() {
                patch.new_mode = Some(m);
            }
        }
    }
}

fn parse_hunks(raw_lines: &[&[u8]], idx: &mut usize, hunks: &mut Vec<Hunk>) -> Result<()> {
    while *idx < raw_lines.len() {
        let hdr_line = strip_cr(raw_lines[*idx]);
        if !hdr_line.starts_with(b"@@ ") {
            break;
        }
        let (old_start, old_count, new_start, new_count, mut funcname) =
            parse_hunk_header(hdr_line)?;
        *idx += 1;

        let mut lines = Vec::new();
        let mut old_seen = 0usize;
        let mut new_seen = 0usize;
        let mut no_nl_old = false;
        let mut no_nl_new = false;
        let mut last_kind: Option<LineKind> = None;

        while *idx < raw_lines.len() && (old_seen < old_count || new_seen < new_count) {
            let l = raw_lines[*idx];
            if l.starts_with(b"\\ ") {
                // `\ No newline at end of file`
                match last_kind {
                    Some(LineKind::Removed) => no_nl_old = true,
                    Some(LineKind::Added) => no_nl_new = true,
                    Some(LineKind::Context) => {
                        no_nl_old = true;
                        no_nl_new = true;
                    }
                    None => {}
                }
                *idx += 1;
                continue;
            }
            if l.is_empty() {
                // Some mailers strip trailing space on empty context lines.
                if old_seen < old_count && new_seen < new_count {
                    lines.push(Line {
                        kind: LineKind::Context,
                        content: Vec::new(),
                    });
                    old_seen += 1;
                    new_seen += 1;
                    last_kind = Some(LineKind::Context);
                    *idx += 1;
                    continue;
                } else {
                    break;
                }
            }
            match l[0] {
                b' ' => {
                    lines.push(Line {
                        kind: LineKind::Context,
                        content: l[1..].to_vec(),
                    });
                    old_seen += 1;
                    new_seen += 1;
                    last_kind = Some(LineKind::Context);
                    *idx += 1;
                }
                b'-' => {
                    lines.push(Line {
                        kind: LineKind::Removed,
                        content: l[1..].to_vec(),
                    });
                    old_seen += 1;
                    last_kind = Some(LineKind::Removed);
                    *idx += 1;
                }
                b'+' => {
                    lines.push(Line {
                        kind: LineKind::Added,
                        content: l[1..].to_vec(),
                    });
                    new_seen += 1;
                    last_kind = Some(LineKind::Added);
                    *idx += 1;
                }
                _ => {
                    return Err(Error::BadInput(format!(
                        "corrupt hunk line: {}",
                        String::from_utf8_lossy(l)
                    )));
                }
            }
        }

        // Consume trailing `\ No newline at end of file` immediately following the last hunk line.
        while *idx < raw_lines.len() && raw_lines[*idx].starts_with(b"\\ ") {
            match last_kind {
                Some(LineKind::Removed) => no_nl_old = true,
                Some(LineKind::Added) => no_nl_new = true,
                Some(LineKind::Context) => {
                    no_nl_old = true;
                    no_nl_new = true;
                }
                None => {}
            }
            *idx += 1;
        }

        if old_seen != old_count || new_seen != new_count {
            return Err(Error::BadInput(format!(
                "corrupt hunk: expected -{}/+{}, got -{}/+{}",
                old_count, new_count, old_seen, new_seen
            )));
        }

        attach_no_nl_flags(&mut funcname, no_nl_old, no_nl_new);
        hunks.push(Hunk {
            old_start,
            old_count,
            new_start,
            new_count,
            funcname,
            lines,
        });
    }
    Ok(())
}

fn parse_git_binary_patch(raw_lines: &[&[u8]], idx: &mut usize) -> Result<BinaryPatchData> {
    let mut data = BinaryPatchData::default();
    let mut slot = 0usize;

    while *idx < raw_lines.len() && slot < 2 {
        let l = strip_cr(raw_lines[*idx]);
        if l.is_empty() {
            *idx += 1;
            continue;
        }
        let is_literal = l.starts_with(b"literal ");
        let is_delta = l.starts_with(b"delta ");
        if !is_literal && !is_delta {
            break;
        }
        let num_bytes = if is_literal { &l[8..] } else { &l[6..] };
        let expected_len = std::str::from_utf8(num_bytes)
            .map_err(|_| Error::BadInput("invalid binary patch length".into()))?
            .trim()
            .parse::<usize>()
            .map_err(|_| Error::BadInput("invalid binary patch length".into()))?;
        *idx += 1;

        let mut compressed = Vec::new();
        while *idx < raw_lines.len() {
            let bl = strip_cr(raw_lines[*idx]);
            if bl.is_empty() {
                *idx += 1;
                break;
            }
            compressed.extend_from_slice(&decode_base85_line(bl)?);
            *idx += 1;
        }

        let inflated = inflate_zlib_bytes(&compressed)?;
        if inflated.len() != expected_len {
            return Err(Error::BadInput(format!(
                "binary patch inflated size mismatch: expected {}, got {}",
                expected_len,
                inflated.len()
            )));
        }
        let frag = if is_literal {
            BinaryFragment::Literal {
                expected_len,
                data: inflated,
            }
        } else {
            BinaryFragment::Delta {
                expected_len,
                delta: inflated,
            }
        };
        if slot == 0 {
            data.forward = Some(frag);
        } else {
            data.reverse = Some(frag);
        }
        slot += 1;
    }

    Ok(data)
}

// ---------------------------------------------------------------------------
// Path stripping, directory prefixing & path traversal guards
// ---------------------------------------------------------------------------

/// Applies `-p<strip>` and `--directory`, then validates the resulting repository-relative path
/// against traversal (`..`, absolute paths, root/prefix components, `.git` components, NUL bytes).
fn resolve_patch_path(raw: &[u8], options: &ApplyOptions) -> Result<PathBuf> {
    if raw.contains(&0) {
        return Err(Error::BadInput("patch path contains NUL byte".into()));
    }
    let s = std::str::from_utf8(raw)
        .map_err(|_| Error::BadInput("patch path is not valid UTF-8".into()))?;

    // Check raw path for leading `/` before stripping unless strip > 0 eats leading empty segments?
    // Git rejects absolute paths and `..` even before/after stripping.
    let mut parts: Vec<&str> = s.split('/').collect();
    if options.strip > 0 {
        // Strip leading `options.strip` components (note: leading `/` creates an empty first element).
        if parts.len() <= options.strip {
            return Err(Error::BadInput(format!(
                "cannot strip {} components from path '{}'",
                options.strip, s
            )));
        }
        parts.drain(0..options.strip);
    }

    let stripped = parts.join("/");
    if stripped.is_empty() || stripped.starts_with('/') {
        return Err(Error::BadInput(format!(
            "refused path outside working tree: '{}'",
            s
        )));
    }

    let mut rel = PathBuf::new();
    if let Some(dir) = &options.directory {
        for comp in dir.components() {
            match comp {
                Component::Normal(c) => {
                    check_safe_component(c.to_string_lossy().as_ref())?;
                    rel.push(c);
                }
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(Error::BadInput(format!(
                        "refused --directory outside working tree: '{}'",
                        dir.display()
                    )));
                }
            }
        }
    }

    for seg in stripped.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(Error::BadInput(format!(
                "path traversal rejected in patch path: '{}'",
                s
            )));
        }
        check_safe_component(seg)?;
        rel.push(seg);
    }

    if rel.as_os_str().is_empty() {
        return Err(Error::BadInput(format!("empty target path for '{}'", s)));
    }

    Ok(rel)
}

fn check_safe_component(seg: &str) -> Result<()> {
    if seg == ".." || seg.eq_ignore_ascii_case(".git") {
        return Err(Error::BadInput(format!(
            "refused protected path component '{}'",
            seg
        )));
    }
    Ok(())
}

fn path_to_git_bytes(p: &Path) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, comp) in p.components().enumerate() {
        if i > 0 {
            out.push(b'/');
        }
        if let Component::Normal(c) = comp {
            out.extend_from_slice(c.to_string_lossy().as_bytes());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Text line matching, fuzz/offset search, whitespace comparison, .rej writer
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct TextDoc {
    lines: Vec<Vec<u8>>,
    trailing_nl: bool,
}

impl TextDoc {
    fn from_bytes(data: &[u8]) -> Self {
        if data.is_empty() {
            return TextDoc {
                lines: Vec::new(),
                trailing_nl: true,
            };
        }
        let trailing_nl = data.ends_with(b"\n");
        let mut lines = Vec::new();
        let mut start = 0;
        for (i, &b) in data.iter().enumerate() {
            if b == b'\n' {
                lines.push(data[start..i].to_vec());
                start = i + 1;
            }
        }
        if start < data.len() {
            lines.push(data[start..].to_vec());
        }
        TextDoc { lines, trailing_nl }
    }

    fn to_bytes(&self) -> Vec<u8> {
        if self.lines.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (i, line) in self.lines.iter().enumerate() {
            out.extend_from_slice(line);
            if i + 1 < self.lines.len() || self.trailing_nl {
                out.push(b'\n');
            }
        }
        out
    }
}

/// Compares two lines with optional `--ignore-whitespace` (Git's `--ignore-space-change` /
/// `--ignore-whitespace`: collapses runs of spaces/tabs/`\r` and ignores trailing whitespace).
fn lines_equal(file_line: &[u8], patch_line: &[u8], ignore_whitespace: bool) -> bool {
    if !ignore_whitespace {
        return file_line == patch_line;
    }
    normalize_ws(file_line) == normalize_ws(patch_line)
}

fn normalize_ws(line: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(line.len());
    let mut in_ws = false;
    for &b in line {
        if matches!(b, b' ' | b'\t' | b'\r') {
            in_ws = true;
        } else {
            if in_ws {
                out.push(b' ');
                in_ws = false;
            }
            out.push(b);
        }
    }
    // Trailing whitespace is stripped (we don't flush `in_ws` at end).
    out
}

/// Effective direction-adjusted hunk (handles `-R` reversal cleanly).
#[derive(Clone, Debug)]
struct EffectiveHunk {
    old_start: usize,
    old_count: usize,
    new_start: usize,
    new_count: usize,
    funcname: Option<String>,
    lines: Vec<Line>,
    no_nl_old: bool,
    no_nl_new: bool,
}

impl EffectiveHunk {
    fn from_hunk(h: &Hunk, reverse: bool) -> Self {
        let (clean_fn, no_nl_old, no_nl_new) = split_no_nl_flags(&h.funcname);
        if !reverse {
            EffectiveHunk {
                old_start: h.old_start,
                old_count: h.old_count,
                new_start: h.new_start,
                new_count: h.new_count,
                funcname: clean_fn,
                lines: h.lines.clone(),
                no_nl_old,
                no_nl_new,
            }
        } else {
            let flipped_lines = h
                .lines
                .iter()
                .map(|l| Line {
                    kind: match l.kind {
                        LineKind::Context => LineKind::Context,
                        LineKind::Added => LineKind::Removed,
                        LineKind::Removed => LineKind::Added,
                    },
                    content: l.content.clone(),
                })
                .collect();
            EffectiveHunk {
                old_start: h.new_start,
                old_count: h.new_count,
                new_start: h.old_start,
                new_count: h.old_count,
                funcname: clean_fn,
                lines: flipped_lines,
                no_nl_old: no_nl_new,
                no_nl_new: no_nl_old,
            }
        }
    }

    fn format_rejected(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(
            format!(
                "@@ -{},{} +{},{} @@",
                self.old_start, self.old_count, self.new_start, self.new_count
            )
            .as_bytes(),
        );
        if let Some(fn_ctx) = &self.funcname {
            out.push(b' ');
            out.extend_from_slice(fn_ctx.as_bytes());
        }
        out.push(b'\n');
        let last_old = self
            .lines
            .iter()
            .rposition(|l| matches!(l.kind, LineKind::Context | LineKind::Removed));
        let last_new = self
            .lines
            .iter()
            .rposition(|l| matches!(l.kind, LineKind::Context | LineKind::Added));

        for (i, line) in self.lines.iter().enumerate() {
            let prefix = match line.kind {
                LineKind::Context => b' ',
                LineKind::Removed => b'-',
                LineKind::Added => b'+',
            };
            out.push(prefix);
            out.extend_from_slice(&line.content);
            out.push(b'\n');
            if self.no_nl_old && last_old == Some(i) && line.kind == LineKind::Removed {
                out.extend_from_slice(b"\\ No newline at end of file\n");
            }
            if self.no_nl_new && last_new == Some(i) && line.kind == LineKind::Added {
                out.extend_from_slice(b"\\ No newline at end of file\n");
            }
            if self.no_nl_old
                && self.no_nl_new
                && last_old == Some(i)
                && last_new == Some(i)
                && line.kind == LineKind::Context
            {
                out.extend_from_slice(b"\\ No newline at end of file\n");
            }
        }
        out
    }
}

/// Applies a single hunk to `doc` with offset search and optional `fuzz` (trimming up to `fuzz`
/// leading and trailing context lines when exact context fails).
///
/// Returns `Ok(new_line_delta)` on match or `Err(reason)` if no valid position matched.
fn apply_single_hunk(
    doc: &mut TextDoc,
    hunk: &EffectiveHunk,
    line_offset: isize,
    options: &ApplyOptions,
) -> std::result::Result<isize, String> {
    let leading_ctx = hunk
        .lines
        .iter()
        .take_while(|l| l.kind == LineKind::Context)
        .count();
    let trailing_ctx = hunk
        .lines
        .iter()
        .rev()
        .take_while(|l| l.kind == LineKind::Context)
        .count();

    let max_fuzz = options.fuzz.min(leading_ctx.max(trailing_ctx));

    for fuzz in 0..=max_fuzz {
        let trim_lead = fuzz.min(leading_ctx);
        let trim_trail = fuzz.min(trailing_ctx);
        // Ensure we don't cross over in an all-context hunk.
        let end_idx = hunk.lines.len().saturating_sub(trim_trail);
        if trim_lead > end_idx {
            continue;
        }
        let sub_lines = &hunk.lines[trim_lead..end_idx];
        let expected_old: Vec<&[u8]> = sub_lines
            .iter()
            .filter(|l| matches!(l.kind, LineKind::Context | LineKind::Removed))
            .map(|l| l.content.as_slice())
            .collect();

        // Ideal 0-based start position in `doc.lines`:
        // For `old_start == 0` (insertion at start of empty/file), ideal is 0.
        let base_zero = if hunk.old_start == 0 {
            0isize
        } else {
            (hunk.old_start as isize - 1) + line_offset + (trim_lead as isize)
        };

        let found_pos = find_match_position(
            &doc.lines,
            &expected_old,
            base_zero,
            options.ignore_whitespace,
            |pos| {
                // When the trailing context of the hunk is intact (trim_trail == 0) and
                // the old side has lines, enforce trailing-newline parity at EOF:
                // - If the old hunk specifies `\ No newline at end of file` (`hunk.no_nl_old`),
                //   the match MUST reach EOF AND `doc.trailing_nl` MUST be `false`.
                // - If the match reaches EOF (`pos + expected_old.len() == doc.lines.len()`),
                //   `doc.trailing_nl` MUST equal `!hunk.no_nl_old` (so a patch expecting a
                //   trailing newline does not silently match an EOF line lacking one).
                if trim_trail == 0 && !expected_old.is_empty() {
                    let at_eof = pos + expected_old.len() == doc.lines.len();
                    if hunk.no_nl_old && !at_eof {
                        return false;
                    }
                    if at_eof && doc.trailing_nl != !hunk.no_nl_old {
                        return false;
                    }
                }
                true
            },
        );

        if let Some(pos) = found_pos {
            let old_len = expected_old.len();
            let mut replacement: Vec<Vec<u8>> = Vec::new();
            let mut old_cursor = pos;
            for l in sub_lines {
                match l.kind {
                    LineKind::Context => {
                        // Preserve original file's whitespace on matched context lines.
                        replacement.push(doc.lines[old_cursor].clone());
                        old_cursor += 1;
                    }
                    LineKind::Removed => {
                        old_cursor += 1;
                    }
                    LineKind::Added => {
                        replacement.push(l.content.clone());
                    }
                }
            }

            let matched_to_eof = pos + old_len == doc.lines.len();
            let new_len = replacement.len();
            doc.lines.splice(pos..pos + old_len, replacement);

            // Update trailing newline state when modifying the end of the file.
            if matched_to_eof && trim_trail == 0 {
                if hunk.no_nl_new {
                    doc.trailing_nl = false;
                } else if hunk.no_nl_old && !hunk.no_nl_new {
                    doc.trailing_nl = true;
                } else if !doc.lines.is_empty() && hunk.old_start == 0 {
                    doc.trailing_nl = !hunk.no_nl_new;
                }
            }

            let delta = new_len as isize - old_len as isize;
            let applied_offset =
                (pos as isize) - (if hunk.old_start == 0 { 0 } else { hunk.old_start as isize - 1 })
                    - (trim_lead as isize);
            return Ok(applied_offset + delta);
        }
    }

    Err(format!(
        "hunk at line {} failed to apply",
        hunk.old_start
    ))
}

fn find_match_position<F>(
    file_lines: &[Vec<u8>],
    pattern: &[&[u8]],
    ideal: isize,
    ignore_whitespace: bool,
    extra_check: F,
) -> Option<usize>
where
    F: Fn(usize) -> bool,
{
    if pattern.is_empty() {
        let clamped = ideal.clamp(0, file_lines.len() as isize) as usize;
        return if extra_check(clamped) {
            Some(clamped)
        } else {
            None
        };
    }
    if pattern.len() > file_lines.len() {
        return None;
    }
    let max_start = file_lines.len() - pattern.len();
    let matches_at = |start: usize| -> bool {
        if !extra_check(start) {
            return false;
        }
        for (i, pat) in pattern.iter().enumerate() {
            if !lines_equal(&file_lines[start + i], pat, ignore_whitespace) {
                return false;
            }
        }
        true
    };

    // Check exact ideal position first, then search outward symmetrically (distance 1, 2, ...).
    let clamped_ideal = ideal.clamp(0, max_start as isize) as usize;
    if ideal >= 0 && (ideal as usize) <= max_start && matches_at(ideal as usize) {
        return Some(ideal as usize);
    }
    for dist in 1..=file_lines.len() {
        let forward = clamped_ideal.checked_add(dist);
        let backward = clamped_ideal.checked_sub(dist);
        if let Some(f) = forward {
            if f <= max_start && matches_at(f) {
                return Some(f);
            }
        }
        if let Some(b) = backward {
            if b <= max_start && matches_at(b) {
                return Some(b);
            }
        }
        if forward.is_none_or(|f| f > max_start) && backward.is_none() {
            break;
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Planned filesystem / index operations for atomic application
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct VirtualFile {
    bytes: Vec<u8>,
    mode: u32,
}

#[derive(Clone, Debug)]
struct PlannedReject {
    rej_path: PathBuf,
    display_path: String,
    hunks: Vec<EffectiveHunk>,
}

/// Applies `patches` to `work_tree`, returning the mutations performed.
///
/// For `--cached` / `--index` or `--3way` support, see [`apply_patch_with_index`].
pub fn apply_patch(
    work_tree: &Path,
    patches: &[Patch],
    options: &ApplyOptions,
) -> Result<ApplyResult> {
    apply_patch_with_index(work_tree, patches, options, None, None, None)
}

fn check_no_symlink_ancestors(
    work_tree: &Path,
    rel: &Path,
    virtual_fs: &HashMap<PathBuf, Option<VirtualFile>>,
    options: &ApplyOptions,
    index: Option<&dyn IndexView>,
) -> Result<()> {
    let mut prefix = PathBuf::new();
    let comps: Vec<_> = rel.components().collect();
    // Walk strictly intermediate parent components (`0..comps.len() - 1`).
    for comp in comps.iter().take(comps.len().saturating_sub(1)) {
        prefix.push(comp);
        if let Some(entry) = virtual_fs.get(&prefix) {
            if let Some(vf) = entry {
                if vf.mode == 0o120000 {
                    return Err(Error::BadInput(format!(
                        "affected file '{}' is beyond a symbolic link",
                        rel.display()
                    )));
                }
            }
            // If `virtual_fs` explicitly deleted the symlink (`None`), it's no longer a symlink.
            continue;
        }
        if options.cached {
            if let Some(idx_view) = index {
                let git_prefix = path_to_git_bytes(&prefix);
                if let Some(entry) = idx_view.find(&git_prefix, 0) {
                    if entry.mode == 0o120000 {
                        return Err(Error::BadInput(format!(
                            "affected file '{}' is beyond a symbolic link",
                            rel.display()
                        )));
                    }
                }
            }
        } else {
            let abs_prefix = work_tree.join(&prefix);
            if let Ok(meta) = fs::symlink_metadata(&abs_prefix) {
                if meta.file_type().is_symlink() {
                    return Err(Error::BadInput(format!(
                        "affected file '{}' is beyond a symbolic link",
                        rel.display()
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Applies `patches` with optional read-only [`IndexView`], [`Odb`] (needed to read base blobs
/// for `--cached` / `--index` / `--3way` and to store newly created blobs for `IndexUpdate`),
/// and an optional [`ThreeWayHook`] invoked when a text patch fails to apply cleanly.
///
/// Never mutates `.git/index`; returns all required index mutations in
/// [`ApplyResult::index_updates`].
pub fn apply_patch_with_index(
    work_tree: &Path,
    patches: &[Patch],
    options: &ApplyOptions,
    index: Option<&dyn IndexView>,
    odb: Option<&Odb>,
    three_way: Option<ThreeWayHook<'_>>,
) -> Result<ApplyResult> {
    let mut result = ApplyResult::default();
    let mut virtual_fs: HashMap<PathBuf, Option<VirtualFile>> = HashMap::new();
    let mut planned_rejects: Vec<PlannedReject> = Vec::new();
    let mut pending_updates: Vec<IndexUpdate> = Vec::new();
    let mut pending_applied: Vec<PathBuf> = Vec::new();

    for patch in patches {
        let is_copy = is_copy_patch(patch);
        let (eff_old_raw, eff_new_raw, eff_old_mode, eff_new_mode, eff_old_id) = if !options.reverse
        {
            (
                patch.old_path.as_deref(),
                patch.new_path.as_deref(),
                patch.old_mode,
                patch.new_mode,
                patch.old_id,
            )
        } else {
            (
                patch.new_path.as_deref(),
                patch.old_path.as_deref(),
                patch.new_mode,
                patch.old_mode,
                patch.new_id,
            )
        };

        let old_rel = match eff_old_raw {
            Some(p) => Some(resolve_patch_path(p, options)?),
            None => None,
        };
        let new_rel = match eff_new_raw {
            Some(p) => Some(resolve_patch_path(p, options)?),
            None => None,
        };

        // Guard against symlink traversal in any intermediate directory component (both on disk
        // and from symlinks created earlier in the same patch stream).
        if let Some(ref p) = old_rel {
            check_no_symlink_ancestors(work_tree, p, &virtual_fs, options, index)?;
        }
        if let Some(ref p) = new_rel {
            check_no_symlink_ancestors(work_tree, p, &virtual_fs, options, index)?;
        }

        let is_create = old_rel.is_none() || (is_copy && !options.reverse);
        let is_delete = new_rel.is_none() || (is_copy && options.reverse);
        let is_rename = !is_copy
            && old_rel.is_some()
            && new_rel.is_some()
            && old_rel != new_rel;

        let target_rel = new_rel
            .clone()
            .or_else(|| old_rel.clone())
            .ok_or_else(|| Error::BadInput("patch has neither old nor new path".into()))?;

        // Load current target/source content from virtual overlay -> index (if --cached) -> worktree.
        let read_source = |rel: &Path, vfs: &HashMap<PathBuf, Option<VirtualFile>>| -> Result<Option<VirtualFile>> {
            if let Some(entry) = vfs.get(rel) {
                return Ok(entry.clone());
            }
            if options.cached {
                let Some(idx_view) = index else {
                    return Err(Error::BadInput(
                        "--cached requires an IndexView".into(),
                    ));
                };
                let git_path = path_to_git_bytes(rel);
                if let Some(entry) = idx_view.find(&git_path, 0) {
                    let bytes = if let Some(store) = odb {
                        match store.read(entry.id)? {
                            Some(obj) => obj.into_data(),
                            None => {
                                return Err(Error::BadInput(format!(
                                    "index blob {} for '{}' missing from ODB",
                                    entry.id,
                                    rel.display()
                                )));
                            }
                        }
                    } else {
                        return Err(Error::BadInput(
                            "--cached requires an Odb to read indexed blobs".into(),
                        ));
                    };
                    return Ok(Some(VirtualFile {
                        bytes,
                        mode: entry.mode,
                    }));
                }
                return Ok(None);
            }

            let abs = work_tree.join(rel);
            match fs::symlink_metadata(&abs) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        let target = fs::read_link(&abs)?;
                        Ok(Some(VirtualFile {
                            bytes: target.to_string_lossy().as_bytes().to_vec(),
                            mode: 0o120000,
                        }))
                    } else if meta.is_file() {
                        let bytes = fs::read(&abs)?;
                        let mode = read_file_mode(&meta);
                        Ok(Some(VirtualFile { bytes, mode }))
                    } else {
                        Ok(None)
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(Error::Io(e)),
            }
        };

        // If `--index` is enabled (not `--cached`), verify index matches worktree (or exists) when index is provided.
        if options.index && !options.cached {
            if let (Some(idx_view), Some(store), Some(src_rel)) = (index, odb, old_rel.as_deref()) {
                let git_path = path_to_git_bytes(src_rel);
                if let Some(entry) = idx_view.find(&git_path, 0) {
                    if let Some(wt_file) = read_source(src_rel, &virtual_fs)? {
                        let wt_id = hash_object(ObjectKind::Blob, &wt_file.bytes);
                        if &wt_id != entry.id {
                            let msg = format!(
                                "{}: does not match index",
                                src_rel.display()
                            );
                            if !options.reject {
                                result.rejected.push((target_rel.clone(), msg));
                                return Ok(result);
                            } else {
                                result.rejected.push((target_rel.clone(), msg));
                                continue;
                            }
                        }
                    }
                } else if !is_create {
                    let msg = format!("{}: does not exist in index", src_rel.display());
                    let _ = store;
                    result.rejected.push((target_rel.clone(), msg));
                    if !options.reject {
                        return Ok(result);
                    }
                    continue;
                }
            }
        }

        // Handle creation checks: destination must not already exist.
        if is_create && !is_copy {
            if read_source(&target_rel, &virtual_fs)?.is_some() {
                let msg = format!("{}: already exists", target_rel.display());
                result.rejected.push((target_rel.clone(), msg));
                if !options.reject {
                    return Ok(result);
                }
                continue;
            }
        }
        if is_copy && !options.reverse {
            if let Some(dst) = &new_rel {
                if read_source(dst, &virtual_fs)?.is_some() {
                    let msg = format!("{}: already exists", dst.display());
                    result.rejected.push((dst.clone(), msg));
                    if !options.reject {
                        return Ok(result);
                    }
                    continue;
                }
            }
        }

        let src_file = if let Some(src) = &old_rel {
            read_source(src, &virtual_fs)?
        } else {
            None
        };

        if !is_create && src_file.is_none() {
            let msg = format!("{}: does not exist", target_rel.display());
            result.rejected.push((target_rel.clone(), msg));
            if !options.reject {
                return Ok(result);
            }
            continue;
        }

        // Guard against symlink/regular-file type mismatch: reject patching a symlink with a
        // regular-file patch (or vice versa) unless the patch explicitly declares old mode 120000.
        if let Some(ref sf) = src_file {
            let target_is_symlink = sf.mode == 0o120000;
            let patch_expects_symlink = eff_old_mode == Some(0o120000);
            if target_is_symlink != patch_expects_symlink {
                let msg = format!(
                    "{}: file type mismatch (expected {}, found {})",
                    target_rel.display(),
                    if patch_expects_symlink {
                        "symbolic link"
                    } else {
                        "regular file"
                    },
                    if target_is_symlink {
                        "symbolic link"
                    } else {
                        "regular file"
                    }
                );
                result.rejected.push((target_rel.clone(), msg));
                if !options.reject {
                    return Ok(result);
                }
                continue;
            }
        }

        let current_bytes = src_file.as_ref().map(|f| f.bytes.as_slice()).unwrap_or(&[]);
        let current_mode = src_file
            .as_ref()
            .map(|f| f.mode)
            .or(eff_old_mode)
            .unwrap_or(0o100644);

        // Compute new file bytes.
        let mut rejected_hunks: Vec<EffectiveHunk> = Vec::new();
        let new_bytes: Vec<u8> = if patch.binary {
            match decode_binary_hunks(&patch.hunks) {
                Some(bin_data) => {
                    let chosen = if options.reverse {
                        bin_data.reverse.as_ref()
                    } else {
                        bin_data.forward.as_ref()
                    };
                    match chosen {
                        Some(BinaryFragment::Literal { data, .. }) => data.clone(),
                        Some(BinaryFragment::Delta { delta, .. }) => {
                            match apply_delta(current_bytes, delta) {
                                Ok(out) => out,
                                Err(e) => {
                                    let msg = format!(
                                        "binary delta failed for {}: {}",
                                        target_rel.display(),
                                        e
                                    );
                                    result.rejected.push((target_rel.clone(), msg));
                                    if !options.reject {
                                        return Ok(result);
                                    }
                                    continue;
                                }
                            }
                        }
                        None => {
                            let msg = format!(
                                "binary patch for {} has no {} payload",
                                target_rel.display(),
                                if options.reverse { "reverse" } else { "forward" }
                            );
                            result.rejected.push((target_rel.clone(), msg));
                            if !options.reject {
                                return Ok(result);
                            }
                            continue;
                        }
                    }
                }
                None => {
                    let msg = format!(
                        "cannot apply binary patch to '{}' without full binary payload",
                        target_rel.display()
                    );
                    result.rejected.push((target_rel.clone(), msg));
                    if !options.reject {
                        return Ok(result);
                    }
                    continue;
                }
            }
        } else {
            let text_hunks: Vec<EffectiveHunk> = patch
                .hunks
                .iter()
                .filter(|h| !is_meta_hunk(h))
                .map(|h| EffectiveHunk::from_hunk(h, options.reverse))
                .collect();

            if text_hunks.is_empty() {
                current_bytes.to_vec()
            } else {
                let mut doc = TextDoc::from_bytes(current_bytes);
                let mut offset: isize = 0;
                for h in &text_hunks {
                    match apply_single_hunk(&mut doc, h, offset, options) {
                        Ok(new_off) => {
                            offset = new_off;
                        }
                        Err(_) => {
                            rejected_hunks.push(h.clone());
                        }
                    }
                }

                if !rejected_hunks.is_empty() {
                    // Optional --3way fallback when base blob is known in ODB.
                    let mut resolved_by_3way = None;
                    if let (Some(hook), Some(store), Some(base_id)) = (three_way, odb, eff_old_id) {
                        if let Some(base_obj) = store.read(&base_id)? {
                            let base_bytes = base_obj.into_data();
                            let mut base_doc = TextDoc::from_bytes(&base_bytes);
                            let mut base_ok = true;
                            let mut base_off = 0isize;
                            for h in &text_hunks {
                                match apply_single_hunk(&mut base_doc, h, base_off, options) {
                                    Ok(o) => base_off = o,
                                    Err(_) => {
                                        base_ok = false;
                                        break;
                                    }
                                }
                            }
                            if base_ok {
                                let theirs_bytes = base_doc.to_bytes();
                                let (merged, had_conflicts) =
                                    hook(&target_rel, &base_bytes, current_bytes, &theirs_bytes)?;
                                if had_conflicts {
                                    result.rejected.push((
                                        target_rel.clone(),
                                        format!("3-way merge conflict in {}", target_rel.display()),
                                    ));
                                }
                                resolved_by_3way = Some(merged);
                            }
                        }
                    }

                    if let Some(merged) = resolved_by_3way {
                        rejected_hunks.clear();
                        merged
                    } else if options.reject {
                        result.rejected.push((
                            target_rel.clone(),
                            format!(
                                "{} hunk(s) rejected in {}",
                                rejected_hunks.len(),
                                target_rel.display()
                            ),
                        ));
                        let rej_path = append_rej_extension(&target_rel);
                        planned_rejects.push(PlannedReject {
                            rej_path,
                            display_path: String::from_utf8_lossy(&path_to_git_bytes(&target_rel))
                                .into_owned(),
                            hunks: rejected_hunks,
                        });
                        // Keep partially applied hunks in `doc`.
                        doc.to_bytes()
                    } else {
                        result.rejected.push((
                            target_rel.clone(),
                            format!(
                                "patch failed: {}:{}",
                                target_rel.display(),
                                rejected_hunks[0].old_start
                            ),
                        ));
                        // Atomic abort: do not write anything.
                        return Ok(result);
                    }
                } else {
                    doc.to_bytes()
                }
            }
        };

        let final_mode = eff_new_mode.unwrap_or(current_mode);

        // Update virtual filesystem and planned index updates.
        if is_delete {
            if let Some(old_p) = &old_rel {
                virtual_fs.insert(old_p.clone(), None);
                if options.cached || options.index {
                    pending_updates.push(IndexUpdate {
                        path: path_to_git_bytes(old_p),
                        mode: None,
                        id: None,
                        remove: true,
                    });
                }
                pending_applied.push(old_p.clone());
            }
        } else {
            if is_rename {
                if let Some(old_p) = &old_rel {
                    virtual_fs.insert(old_p.clone(), None);
                    if options.cached || options.index {
                        pending_updates.push(IndexUpdate {
                            path: path_to_git_bytes(old_p),
                            mode: None,
                            id: None,
                            remove: true,
                        });
                    }
                }
            }
            let blob_id = if options.cached || options.index {
                if let Some(store) = odb {
                    if !options.check_only {
                        store.write(ObjectKind::Blob, &new_bytes)?
                    } else {
                        hash_object(ObjectKind::Blob, &new_bytes)
                    }
                } else {
                    hash_object(ObjectKind::Blob, &new_bytes)
                }
            } else {
                hash_object(ObjectKind::Blob, &new_bytes)
            };

            virtual_fs.insert(
                target_rel.clone(),
                Some(VirtualFile {
                    bytes: new_bytes,
                    mode: final_mode,
                }),
            );
            if options.cached || options.index {
                pending_updates.push(IndexUpdate {
                    path: path_to_git_bytes(&target_rel),
                    mode: Some(final_mode),
                    id: Some(blob_id),
                    remove: false,
                });
            }
            pending_applied.push(target_rel);
        }
    }

    // Commit phase (skipped under `--check`).
    if !options.check_only {
        if !options.cached {
            // Apply deletions first so a delete-symlink + create-file-in-dir sequence succeeds,
            // then create/update remaining entries.
            for (rel, entry) in &virtual_fs {
                if entry.is_none() {
                    let abs = work_tree.join(rel);
                    match fs::remove_file(&abs) {
                        Ok(()) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => return Err(Error::Io(e)),
                    }
                }
            }
            for (rel, entry) in &virtual_fs {
                if let Some(vf) = entry {
                    let abs = work_tree.join(rel);
                    if let Some(parent) = abs.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    if vf.mode == 0o120000 {
                        write_symlink(&abs, &vf.bytes)?;
                    } else {
                        // Remove existing symlink before writing a regular file.
                        if let Ok(m) = fs::symlink_metadata(&abs) {
                            if m.file_type().is_symlink() {
                                fs::remove_file(&abs)?;
                            }
                        }
                        fs::write(&abs, &vf.bytes)?;
                        apply_file_mode(&abs, vf.mode)?;
                    }
                }
            }

            // Emit `.rej` files if `--reject` collected failed hunks.
            for rej in &planned_rejects {
                let abs_rej = work_tree.join(&rej.rej_path);
                if let Some(parent) = abs_rej.parent() {
                    fs::create_dir_all(parent)?;
                }
                let mut content = Vec::new();
                content.extend_from_slice(
                    format!(
                        "diff a/{p} b/{p}\t(rejected hunks)\n",
                        p = rej.display_path
                    )
                    .as_bytes(),
                );
                for h in &rej.hunks {
                    content.extend_from_slice(&h.format_rejected());
                }
                fs::write(&abs_rej, content)?;
            }
        }
    }

    result.applied = pending_applied;
    result.index_updates = pending_updates;
    Ok(result)
}

fn append_rej_extension(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".rej");
    PathBuf::from(os)
}

#[cfg(unix)]
fn read_file_mode(meta: &fs::Metadata) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    if meta.permissions().mode() & 0o111 != 0 {
        0o100755
    } else {
        0o100644
    }
}

#[cfg(not(unix))]
fn read_file_mode(_meta: &fs::Metadata) -> u32 {
    0o100644
}

#[cfg(unix)]
fn apply_file_mode(path: &Path, mode: u32) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let unix_mode = if mode == 0o100755 { 0o755 } else { 0o644 };
    fs::set_permissions(path, fs::Permissions::from_mode(unix_mode))?;
    Ok(())
}

#[cfg(not(unix))]
fn apply_file_mode(_path: &Path, _mode: u32) -> Result<()> {
    Ok(())
}

#[cfg(unix)]
fn write_symlink(path: &Path, target_bytes: &[u8]) -> Result<()> {
    use std::os::unix::fs::symlink;
    let _ = fs::remove_file(path);
    let target = std::str::from_utf8(target_bytes)
        .map_err(|_| Error::BadInput("non-UTF-8 symlink target".into()))?;
    symlink(target, path)?;
    Ok(())
}

#[cfg(not(unix))]
fn write_symlink(path: &Path, target_bytes: &[u8]) -> Result<()> {
    fs::write(path, target_bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexview::IndexEntryView;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_worktree() -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit_apply_test_{}_{}",
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    struct MockIndex {
        entries: Vec<(Vec<u8>, u8, u32, ObjectId, u64)>,
    }

    impl IndexView for MockIndex {
        fn len(&self) -> usize {
            self.entries.len()
        }
        fn entry(&self, n: usize) -> Option<IndexEntryView<'_>> {
            let e = self.entries.get(n)?;
            Some(IndexEntryView {
                path: &e.0,
                stage: e.1,
                mode: e.2,
                id: &e.3,
                size: e.4,
                assume_unchanged: false,
                skip_worktree: false,
            })
        }
        fn find(&self, path: &[u8], stage: u8) -> Option<IndexEntryView<'_>> {
            self.entries
                .iter()
                .find(|e| e.0.as_slice() == path && e.1 == stage)
                .map(|e| IndexEntryView {
                    path: &e.0,
                    stage: e.1,
                    mode: e.2,
                    id: &e.3,
                    size: e.4,
                    assume_unchanged: false,
                    skip_worktree: false,
                })
        }
        fn has_conflicts(&self) -> bool {
            self.entries.iter().any(|e| e.1 != 0)
        }
    }

    #[test]
    fn parse_and_apply_multifile_add_modify_delete_rename_mode_cquote_no_nl() {
        let wt = temp_worktree();
        fs::write(wt.join("mod.txt"), b"alpha\nbeta\ngamma\n").unwrap();
        fs::write(wt.join("del.txt"), b"bye\n").unwrap();
        fs::write(wt.join("oldname.txt"), b"same content\n").unwrap();
        fs::write(wt.join("nonl.txt"), b"line1\nline2").unwrap();

        let patch_text = concat!(
            "diff --git a/added.txt b/added.txt\n",
            "new file mode 100755\n",
            "index 0000000..45b983b\n",
            "--- /dev/null\n",
            "+++ b/added.txt\n",
            "@@ -0,0 +1,2 @@\n",
            "+#!/bin/sh\n",
            "+echo hi\n",
            "diff --git a/mod.txt b/mod.txt\n",
            "index 1111111..2222222 100644\n",
            "--- a/mod.txt\n",
            "+++ b/mod.txt\n",
            "@@ -1,3 +1,3 @@\n",
            " alpha\n",
            "-beta\n",
            "+BETA\n",
            " gamma\n",
            "diff --git a/del.txt b/del.txt\n",
            "deleted file mode 100644\n",
            "index 3333333..0000000\n",
            "--- a/del.txt\n",
            "+++ /dev/null\n",
            "@@ -1 +0,0 @@\n",
            "-bye\n",
            "diff --git a/oldname.txt b/newname.txt\n",
            "old mode 100644\n",
            "new mode 100755\n",
            "similarity index 100%\n",
            "rename from oldname.txt\n",
            "rename to newname.txt\n",
            "diff --git \"a/sp \\\"q\\\"\\tname.txt\" \"b/sp \\\"q\\\"\\tname.txt\"\n",
            "new file mode 100644\n",
            "--- /dev/null\n",
            "+++ \"b/sp \\\"q\\\"\\tname.txt\"\t\n",
            "@@ -0,0 +1 @@\n",
            "+quoted!\n",
            "diff --git a/nonl.txt b/nonl.txt\n",
            "--- a/nonl.txt\n",
            "+++ b/nonl.txt\n",
            "@@ -1,2 +1,2 @@\n",
            " line1\n",
            "-line2\n",
            "\\ No newline at end of file\n",
            "+line2_mod\n",
            "\\ No newline at end of file\n",
        );

        let patches = parse_patch(patch_text.as_bytes()).unwrap();
        assert_eq!(patches.len(), 6);
        assert!(patches[3].rename_only);
        assert_eq!(patches[3].new_mode, Some(0o100755));
        assert_eq!(
            patches[4].new_path.as_deref(),
            Some(&b"b/sp \"q\"\tname.txt"[..])
        );

        // --check verifies without mutating disk
        let check_opts = ApplyOptions {
            check_only: true,
            strip: 1,
            ..ApplyOptions::default()
        };
        let check_res = apply_patch(&wt, &patches, &check_opts).unwrap();
        assert!(check_res.is_clean());
        assert!(!wt.join("added.txt").exists());
        assert_eq!(fs::read(wt.join("mod.txt")).unwrap(), b"alpha\nbeta\ngamma\n");

        // Real apply
        let opts = ApplyOptions {
            strip: 1,
            ..ApplyOptions::default()
        };
        let res = apply_patch(&wt, &patches, &opts).unwrap();
        assert!(res.is_clean());
        assert_eq!(fs::read(wt.join("added.txt")).unwrap(), b"#!/bin/sh\necho hi\n");
        assert_eq!(fs::read(wt.join("mod.txt")).unwrap(), b"alpha\nBETA\ngamma\n");
        assert!(!wt.join("del.txt").exists());
        assert!(!wt.join("oldname.txt").exists());
        assert_eq!(fs::read(wt.join("newname.txt")).unwrap(), b"same content\n");
        assert_eq!(
            fs::read(wt.join("sp \"q\"\tname.txt")).unwrap(),
            b"quoted!\n"
        );
        assert_eq!(fs::read(wt.join("nonl.txt")).unwrap(), b"line1\nline2_mod");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_ne!(fs::metadata(wt.join("added.txt")).unwrap().permissions().mode() & 0o111, 0);
            assert_ne!(fs::metadata(wt.join("newname.txt")).unwrap().permissions().mode() & 0o111, 0);
        }

        // Reverse apply (`-R`) restores exact original worktree state
        let rev_opts = ApplyOptions {
            strip: 1,
            reverse: true,
            ..ApplyOptions::default()
        };
        let rev_res = apply_patch(&wt, &patches, &rev_opts).unwrap();
        assert!(rev_res.is_clean());
        assert!(!wt.join("added.txt").exists());
        assert_eq!(fs::read(wt.join("mod.txt")).unwrap(), b"alpha\nbeta\ngamma\n");
        assert_eq!(fs::read(wt.join("del.txt")).unwrap(), b"bye\n");
        assert_eq!(fs::read(wt.join("oldname.txt")).unwrap(), b"same content\n");
        assert!(!wt.join("newname.txt").exists());
        assert!(!wt.join("sp \"q\"\tname.txt").exists());
        assert_eq!(fs::read(wt.join("nonl.txt")).unwrap(), b"line1\nline2");

        let _ = fs::remove_dir_all(&wt);
    }

    #[test]
    fn parse_and_apply_git_binary_patch_literal_and_delta() {
        let wt = temp_worktree();
        let mut orig_bin = Vec::new();
        for _ in 0..2 {
            for b in 0u8..=255 {
                orig_bin.push(b);
            }
        }
        fs::write(wt.join("bin.dat"), &orig_bin).unwrap();

        // Real `git diff --binary` output captured from Git 2.39.5:
        let binary_patch = concat!(
            "diff --git a/bin.dat b/bin.dat\n",
            "index 553a99f955221f149c3a4ee0df0b19c117d744bf..46c74a23f91d1f66239b46ce0e452cd8f66bb42e 100644\n",
            "GIT binary patch\n",
            "delta 15\n",
            "WcmZo*>0nvF#Niqd66DCh$OHf%MFT<r\n",
            "\n",
            "delta 6\n",
            "NcmeBRX<%8v1ONt@0kZ%A\n",
            "\n",
            "diff --git a/new.bin b/new.bin\n",
            "new file mode 100644\n",
            "index 0000000000000000000000000000000000000000..3718208c68e4301ac18209bde0a13e3129cdd8f9\n",
            "GIT binary patch\n",
            "literal 9\n",
            "QcmZQzWXed*$;tl@00~(G7XSbN\n",
            "\n",
            "literal 0\n",
            "HcmV?d00001\n",
            "\n",
        );

        let patches = parse_patch(binary_patch.as_bytes()).unwrap();
        assert_eq!(patches.len(), 2);
        assert!(patches[0].binary);
        assert!(patches[1].binary);

        let opts = ApplyOptions {
            strip: 1,
            ..ApplyOptions::default()
        };
        let res = apply_patch(&wt, &patches, &opts).unwrap();
        assert!(res.is_clean());

        let mut expected_bin = orig_bin.clone();
        expected_bin.extend_from_slice(b"EXTRA\x00\x01\x02");
        assert_eq!(fs::read(wt.join("bin.dat")).unwrap(), expected_bin);
        assert_eq!(
            fs::read(wt.join("new.bin")).unwrap(),
            b"\x00\x01\x02hello\xff"
        );

        // Reverse binary delta + literal
        let rev_opts = ApplyOptions {
            strip: 1,
            reverse: true,
            ..ApplyOptions::default()
        };
        let rev = apply_patch(&wt, &patches, &rev_opts).unwrap();
        assert!(rev.is_clean());
        assert_eq!(fs::read(wt.join("bin.dat")).unwrap(), orig_bin);
        assert!(!wt.join("new.bin").exists());

        let _ = fs::remove_dir_all(&wt);
    }

    #[test]
    fn offset_fuzz_ignore_whitespace_directory_strip_and_reject() {
        let wt = temp_worktree();
        fs::create_dir_all(wt.join("sub")).unwrap();
        // File shifted down by 3 lines, trailing whitespace differs, outer context altered.
        fs::write(
            wt.join("sub/f.txt"),
            b"extra1\nextra2\nextra3\nctx_changed\nctx2   \ntarget\nctx3\nctx_changed_end\n",
        )
        .unwrap();

        let patch_text = concat!(
            "diff --git a/x/y/f.txt b/x/y/f.txt\n",
            "--- a/x/y/f.txt\n",
            "+++ b/x/y/f.txt\n",
            "@@ -1,5 +1,5 @@\n",
            " ctx1\n",
            " ctx2\n",
            "-target\n",
            "+REPLACED\n",
            " ctx3\n",
            " ctx4\n",
        );
        let patches = parse_patch(patch_text.as_bytes()).unwrap();

        // Without fuzz + ignore_whitespace, fails cleanly and leaves file untouched.
        let strict_opts = ApplyOptions {
            strip: 3,
            directory: Some(PathBuf::from("sub")),
            ..ApplyOptions::default()
        };
        let strict_res = apply_patch(&wt, &patches, &strict_opts).unwrap();
        assert!(!strict_res.is_clean());
        assert!(!wt.join("sub/f.txt.rej").exists());

        // With --reject, writes exact `.rej` file.
        let rej_opts = ApplyOptions {
            strip: 3,
            directory: Some(PathBuf::from("sub")),
            reject: true,
            ..ApplyOptions::default()
        };
        let rej_res = apply_patch(&wt, &patches, &rej_opts).unwrap();
        assert!(!rej_res.is_clean());
        let rej_content = fs::read_to_string(wt.join("sub/f.txt.rej")).unwrap();
        assert_eq!(
            rej_content,
            concat!(
                "diff a/sub/f.txt b/sub/f.txt\t(rejected hunks)\n",
                "@@ -1,5 +1,5 @@\n",
                " ctx1\n",
                " ctx2\n",
                "-target\n",
                "+REPLACED\n",
                " ctx3\n",
                " ctx4\n",
            )
        );
        fs::remove_file(wt.join("sub/f.txt.rej")).unwrap();

        // With fuzz = 1 and ignore_whitespace = true, matches at offset +3 preserving file's ws.
        let fuzzy_opts = ApplyOptions {
            strip: 3,
            directory: Some(PathBuf::from("sub")),
            fuzz: 1,
            ignore_whitespace: true,
            ..ApplyOptions::default()
        };
        let fuzzy_res = apply_patch(&wt, &patches, &fuzzy_opts).unwrap();
        assert!(fuzzy_res.is_clean());
        assert_eq!(
            fs::read(wt.join("sub/f.txt")).unwrap(),
            b"extra1\nextra2\nextra3\nctx_changed\nctx2   \nREPLACED\nctx3\nctx_changed_end\n"
        );

        let _ = fs::remove_dir_all(&wt);
    }

    #[test]
    fn path_traversal_and_dot_git_are_rejected() {
        let wt = temp_worktree();
        for bad_path in [
            "a/../../escape.txt",
            "/etc/passwd",
            "a/.git/hooks/pre-commit",
            "a/.GIT/config",
        ] {
            let patch_text = format!(
                "diff --git {p} {p}\nnew file mode 100644\n--- /dev/null\n+++ {p}\n@@ -0,0 +1 @@\n+evil\n",
                p = bad_path
            );
            let patches = parse_patch(patch_text.as_bytes()).unwrap();
            let opts = ApplyOptions {
                strip: if bad_path.starts_with("a/") { 1 } else { 0 },
                ..ApplyOptions::default()
            };
            assert!(
                apply_patch(&wt, &patches, &opts).is_err(),
                "expected traversal rejection for {}",
                bad_path
            );
        }
        let _ = fs::remove_dir_all(&wt);
    }

    #[test]
    fn cached_and_index_return_exact_index_updates_without_mutating_index() {
        let wt = temp_worktree();
        let objects_dir = wt.join(".git/objects");
        fs::create_dir_all(&objects_dir).unwrap();
        let odb = Odb::open(&objects_dir).unwrap();

        let orig_bytes = b"one\ntwo\nthree\n";
        let orig_id = odb.write(ObjectKind::Blob, orig_bytes).unwrap();
        let del_id = odb.write(ObjectKind::Blob, b"gone\n").unwrap();

        let idx = MockIndex {
            entries: vec![
                (b"a.txt".to_vec(), 0, 0o100644, orig_id, orig_bytes.len() as u64),
                (b"del.txt".to_vec(), 0, 0o100644, del_id, 5),
            ],
        };

        let patch_text = concat!(
            "diff --git a/a.txt b/a.txt\n",
            "--- a/a.txt\n",
            "+++ b/a.txt\n",
            "@@ -1,3 +1,3 @@\n",
            " one\n",
            "-two\n",
            "+TWO\n",
            " three\n",
            "diff --git a/del.txt b/del.txt\n",
            "deleted file mode 100644\n",
            "--- a/del.txt\n",
            "+++ /dev/null\n",
            "@@ -1 +0,0 @@\n",
            "-gone\n",
            "diff --git a/new.txt b/new.txt\n",
            "new file mode 100755\n",
            "--- /dev/null\n",
            "+++ b/new.txt\n",
            "@@ -0,0 +1 @@\n",
            "+created\n",
        );
        let patches = parse_patch(patch_text.as_bytes()).unwrap();

        // --cached: does NOT touch worktree, writes blobs to ODB, returns exact IndexUpdates.
        let cached_opts = ApplyOptions {
            cached: true,
            strip: 1,
            ..ApplyOptions::default()
        };
        let res = apply_patch_with_index(&wt, &patches, &cached_opts, Some(&idx), Some(&odb), None)
            .unwrap();
        assert!(res.is_clean());
        assert!(!wt.join("a.txt").exists());
        assert!(!wt.join("new.txt").exists());
        assert!(!wt.join(".git/index").exists());

        let expected_a_id = hash_object(ObjectKind::Blob, b"one\nTWO\nthree\n");
        let expected_new_id = hash_object(ObjectKind::Blob, b"created\n");
        assert_eq!(
            res.index_updates,
            vec![
                IndexUpdate {
                    path: b"a.txt".to_vec(),
                    mode: Some(0o100644),
                    id: Some(expected_a_id),
                    remove: false,
                },
                IndexUpdate {
                    path: b"del.txt".to_vec(),
                    mode: None,
                    id: None,
                    remove: true,
                },
                IndexUpdate {
                    path: b"new.txt".to_vec(),
                    mode: Some(0o100755),
                    id: Some(expected_new_id),
                    remove: false,
                },
            ]
        );
        // Verify new blobs were persisted in ODB.
        assert_eq!(
            odb.read(&expected_a_id).unwrap().unwrap().data(),
            b"one\nTWO\nthree\n"
        );
        assert_eq!(
            odb.read(&expected_new_id).unwrap().unwrap().data(),
            b"created\n"
        );

        // --index: requires worktree match, mutates worktree AND returns IndexUpdates.
        fs::write(wt.join("a.txt"), orig_bytes).unwrap();
        fs::write(wt.join("del.txt"), b"gone\n").unwrap();
        let index_opts = ApplyOptions {
            index: true,
            strip: 1,
            ..ApplyOptions::default()
        };
        let res2 =
            apply_patch_with_index(&wt, &patches, &index_opts, Some(&idx), Some(&odb), None)
                .unwrap();
        assert!(res2.is_clean());
        assert_eq!(fs::read(wt.join("a.txt")).unwrap(), b"one\nTWO\nthree\n");
        assert!(!wt.join("del.txt").exists());
        assert_eq!(fs::read(wt.join("new.txt")).unwrap(), b"created\n");
        assert_eq!(res2.index_updates, res.index_updates);

        let _ = fs::remove_dir_all(&wt);
    }

    #[test]
    fn copy_patch_three_way_hook_and_binary_differ_placeholder() {
        let wt = temp_worktree();
        let objects_dir = wt.join(".git/objects");
        fs::create_dir_all(&objects_dir).unwrap();
        let odb = Odb::open(&objects_dir).unwrap();

        // 1. Copy patch (`copy from` / `copy to`) keeps original file and creates modified copy.
        fs::write(wt.join("src.txt"), b"a\nb\n").unwrap();
        let copy_patch = concat!(
            "diff --git a/src.txt b/dst.txt\n",
            "similarity index 66%\n",
            "copy from src.txt\n",
            "copy to dst.txt\n",
            "--- a/src.txt\n",
            "+++ b/dst.txt\n",
            "@@ -1,2 +1,3 @@\n",
            " a\n",
            " b\n",
            "+c\n",
        );
        let patches = parse_patch(copy_patch.as_bytes()).unwrap();
        let opts = ApplyOptions {
            strip: 1,
            ..ApplyOptions::default()
        };
        let res = apply_patch(&wt, &patches, &opts).unwrap();
        assert!(res.is_clean());
        assert_eq!(fs::read(wt.join("src.txt")).unwrap(), b"a\nb\n");
        assert_eq!(fs::read(wt.join("dst.txt")).unwrap(), b"a\nb\nc\n");

        // 2. `Binary files ... differ` parses with `binary == true` and rejects cleanly on apply.
        let bin_diff = "diff --git a/x.bin b/x.bin\nindex 1111111..2222222 100644\nBinary files a/x.bin and b/x.bin differ\n";
        let bin_patches = parse_patch(bin_diff.as_bytes()).unwrap();
        assert_eq!(bin_patches.len(), 1);
        assert!(bin_patches[0].binary);
        fs::write(wt.join("x.bin"), b"\x00\x01").unwrap();
        let bin_res = apply_patch(&wt, &bin_patches, &opts).unwrap();
        assert!(!bin_res.is_clean());

        // 3. `--3way` fallback hook invoked when direct hunk apply fails and base blob is in ODB.
        let base_bytes = b"top\nmid\nbot\n";
        let base_id = odb.write(ObjectKind::Blob, base_bytes).unwrap();
        // Worktree modified `mid` so direct context fails.
        fs::write(wt.join("three.txt"), b"top\nOURS\nbot\n").unwrap();
        let p3_text = format!(
            "diff --git a/three.txt b/three.txt\nindex {}..{} 100644\n--- a/three.txt\n+++ b/three.txt\n@@ -1,3 +1,3 @@\n top\n-mid\n+THEIRS\n bot\n",
            base_id.to_hex(),
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        );
        let p3 = parse_patch(p3_text.as_bytes()).unwrap();
        let hook = |_path: &Path, base: &[u8], ours: &[u8], theirs: &[u8]| -> Result<(Vec<u8>, bool)> {
            assert_eq!(base, b"top\nmid\nbot\n");
            assert_eq!(ours, b"top\nOURS\nbot\n");
            assert_eq!(theirs, b"top\nTHEIRS\nbot\n");
            Ok((b"top\nMERGED\nbot\n".to_vec(), false))
        };
        let res3 =
            apply_patch_with_index(&wt, &p3, &opts, None, Some(&odb), Some(&hook)).unwrap();
        assert!(res3.is_clean());
        assert_eq!(fs::read(wt.join("three.txt")).unwrap(), b"top\nMERGED\nbot\n");

        let _ = fs::remove_dir_all(&wt);
    }

    #[test]
    fn symlink_traversal_and_symlink_type_mismatch_rejected() {
        let wt = temp_worktree();
        let outside = temp_worktree();

        // 1. Pre-existing symlink directory pointing outside work_tree.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, wt.join("sub")).unwrap();
            let escape_patch = concat!(
                "diff --git a/sub/escaped.txt b/sub/escaped.txt\n",
                "new file mode 100644\n",
                "--- /dev/null\n",
                "+++ b/sub/escaped.txt\n",
                "@@ -0,0 +1 @@\n",
                "+pwned\n",
            );
            let patches = parse_patch(escape_patch.as_bytes()).unwrap();
            let opts = ApplyOptions {
                strip: 1,
                ..ApplyOptions::default()
            };
            let err = apply_patch(&wt, &patches, &opts).unwrap_err();
            assert!(
                err.to_string().contains("beyond a symbolic link"),
                "unexpected error: {}",
                err
            );
            assert!(!outside.join("escaped.txt").exists());
        }

        // 2. Symlink created earlier in the same patch, followed by file inside it.
        let wt2 = temp_worktree();
        let symlink_then_file = concat!(
            "diff --git a/linkdir b/linkdir\n",
            "new file mode 120000\n",
            "--- /dev/null\n",
            "+++ b/linkdir\n",
            "@@ -0,0 +1 @@\n",
            "+../outside\n",
            "\\ No newline at end of file\n",
            "diff --git a/linkdir/pwn.txt b/linkdir/pwn.txt\n",
            "new file mode 100644\n",
            "--- /dev/null\n",
            "+++ b/linkdir/pwn.txt\n",
            "@@ -0,0 +1 @@\n",
            "+pwned\n",
        );
        let patches2 = parse_patch(symlink_then_file.as_bytes()).unwrap();
        let opts = ApplyOptions {
            strip: 1,
            ..ApplyOptions::default()
        };
        let err2 = apply_patch(&wt2, &patches2, &opts).unwrap_err();
        assert!(
            err2.to_string().contains("beyond a symbolic link"),
            "unexpected error: {}",
            err2
        );
        assert!(!wt2.join("linkdir").exists());

        // 3. Regular-file patch applied onto an existing symlink must be rejected without
        // modifying the symlink target; explicit mode 120000 patch succeeds.
        #[cfg(unix)]
        {
            let wt3 = temp_worktree();
            let victim = outside.join("victim.txt");
            fs::write(&victim, b"a\nb\n").unwrap();
            std::os::unix::fs::symlink(&victim, wt3.join("nl.txt")).unwrap();

            let reg_patch = concat!(
                "diff --git a/nl.txt b/nl.txt\n",
                "--- a/nl.txt\n",
                "+++ b/nl.txt\n",
                "@@ -1,2 +1,2 @@\n",
                " a\n",
                "-b\n",
                "+B\n",
            );
            let p_reg = parse_patch(reg_patch.as_bytes()).unwrap();
            let res_reg = apply_patch(&wt3, &p_reg, &opts).unwrap();
            assert!(!res_reg.is_clean(), "regular patch must reject symlink target");
            assert_eq!(fs::read(&victim).unwrap(), b"a\nb\n");

            // Explicit symlink modification (mode 120000) succeeds.
            let wt4 = temp_worktree();
            std::os::unix::fs::symlink("old_target", wt4.join("sym.txt")).unwrap();
            let sym_patch = concat!(
                "diff --git a/sym.txt b/sym.txt\n",
                "index 1111111..2222222 120000\n",
                "--- a/sym.txt\n",
                "+++ b/sym.txt\n",
                "@@ -1 +1 @@\n",
                "-old_target\n",
                "\\ No newline at end of file\n",
                "+new_target\n",
                "\\ No newline at end of file\n",
            );
            let p_sym = parse_patch(sym_patch.as_bytes()).unwrap();
            let res_sym = apply_patch(&wt4, &p_sym, &opts).unwrap();
            assert!(res_sym.is_clean(), "explicit 120000 symlink patch failed: {:?}", res_sym.rejected);
            assert_eq!(
                fs::read_link(wt4.join("sym.txt")).unwrap(),
                PathBuf::from("new_target")
            );
            let _ = fs::remove_dir_all(&wt3);
            let _ = fs::remove_dir_all(&wt4);
        }

        let _ = fs::remove_dir_all(&wt);
        let _ = fs::remove_dir_all(&wt2);
        let _ = fs::remove_dir_all(&outside);
    }

    #[test]
    fn no_newline_at_eof_strict_validation() {
        let wt = temp_worktree();
        let opts = ApplyOptions {
            strip: 1,
            ..ApplyOptions::default()
        };

        // Patch removes trailing newline (`-b` with newline -> `+b\ No newline`).
        let remove_nl = concat!(
            "diff --git a/nl.txt b/nl.txt\n",
            "--- a/nl.txt\n",
            "+++ b/nl.txt\n",
            "@@ -1,2 +1,2 @@\n",
            " a\n",
            "-b\n",
            "+b\n",
            "\\ No newline at end of file\n",
        );
        let p_rm = parse_patch(remove_nl.as_bytes()).unwrap();

        // Must FAIL when target file already lacks a trailing newline.
        fs::write(wt.join("nl.txt"), b"a\nb").unwrap();
        let res_bad = apply_patch(&wt, &p_rm, &opts).unwrap();
        assert!(!res_bad.is_clean(), "expected rejection when file already lacks trailing newline");

        // Must SUCCEED when target file has a trailing newline.
        fs::write(wt.join("nl.txt"), b"a\nb\n").unwrap();
        let res_ok = apply_patch(&wt, &p_rm, &opts).unwrap();
        assert!(res_ok.is_clean());
        assert_eq!(fs::read(wt.join("nl.txt")).unwrap(), b"a\nb");

        // Patch expects no trailing newline (`-b\ No newline` -> `+b` with newline).
        let add_nl = concat!(
            "diff --git a/nl.txt b/nl.txt\n",
            "--- a/nl.txt\n",
            "+++ b/nl.txt\n",
            "@@ -1,2 +1,2 @@\n",
            " a\n",
            "-b\n",
            "\\ No newline at end of file\n",
            "+b\n",
        );
        let p_add = parse_patch(add_nl.as_bytes()).unwrap();

        // Must FAIL when file already has trailing newline.
        fs::write(wt.join("nl.txt"), b"a\nb\n").unwrap();
        assert!(!apply_patch(&wt, &p_add, &opts).unwrap().is_clean());

        // Must FAIL when matched lines are NOT at EOF (`a\nb\nc\n`).
        fs::write(wt.join("nl.txt"), b"a\nb\nc\n").unwrap();
        assert!(!apply_patch(&wt, &p_add, &opts).unwrap().is_clean());

        // Must SUCCEED when file lacks trailing newline at EOF.
        fs::write(wt.join("nl.txt"), b"a\nb").unwrap();
        assert!(apply_patch(&wt, &p_add, &opts).unwrap().is_clean());
        assert_eq!(fs::read(wt.join("nl.txt")).unwrap(), b"a\nb\n");

        let _ = fs::remove_dir_all(&wt);
    }

    #[test]
    fn empty_file_creation_and_deletion_without_hunks() {
        let wt = temp_worktree();
        let add_empty = concat!(
            "diff --git a/empty.txt b/empty.txt\n",
            "new file mode 100644\n",
            "index 0000000..e69de29\n",
        );
        let patches = parse_patch(add_empty.as_bytes()).unwrap();
        assert_eq!(patches.len(), 1);
        assert!(patches[0].old_path.is_none());
        assert_eq!(patches[0].new_path.as_deref(), Some(&b"b/empty.txt"[..]));
        assert!(patches[0].hunks.is_empty());

        let opts = ApplyOptions {
            strip: 1,
            ..ApplyOptions::default()
        };
        let res = apply_patch(&wt, &patches, &opts).unwrap();
        assert!(res.is_clean());
        assert!(wt.join("empty.txt").is_file());
        assert_eq!(fs::read(wt.join("empty.txt")).unwrap(), b"");

        let del_empty = concat!(
            "diff --git a/empty.txt b/empty.txt\n",
            "deleted file mode 100644\n",
            "index e69de29..0000000\n",
        );
        let del_patches = parse_patch(del_empty.as_bytes()).unwrap();
        assert_eq!(del_patches.len(), 1);
        assert_eq!(del_patches[0].old_path.as_deref(), Some(&b"a/empty.txt"[..]));
        assert!(del_patches[0].new_path.is_none());

        let del_res = apply_patch(&wt, &del_patches, &opts).unwrap();
        assert!(del_res.is_clean());
        assert!(!wt.join("empty.txt").exists());

        let _ = fs::remove_dir_all(&wt);
    }
}
