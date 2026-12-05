//! Content search (`grep`) with a zero-dependency NFA regular expression engine.
//!
//! Hidden invariants:
//! - Compiled regexes execute via a Thompson/Pike NFA simulation over UTF-8 / raw byte lines,
//!   giving predictable $O(N \cdot M)$ worst-case time without catastrophic backtracking.
//! - Binary blobs are skipped via [`crate::diff::is_binary_blob`] (NUL within first 8000 bytes)
//!   unless [`GrepOptions::text`] (`-a`) is enabled.
//! - Supports literals, `.`, `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}`, `^`, `$`, `[...]` (ranges,
//!   negation `[^...]`, POSIX classes like `[:alpha:]`, `[:digit:]`, `[:space:]`, `[:alnum:]`,
//!   `[:xdigit:]`, `[:upper:]`, `[:lower:]`, `[:punct:]`, `[:blank:]`, `[:cntrl:]`,
//!   `[:graph:]`, `[:print:]`, `[:word:]`), grouping `(...)`, alternation `|`, and escapes
//!   (`\d`, `\D`, `\w`, `\W`, `\s`, `\S`, `\b`, `\B`, `\t`, `\r`, `\n`, `\<`, `\>`, and literal
//!   escaped metacharacters).

use crate::diff::is_binary_blob;
use crate::error::{Error, Result};
use rgit_object::{ObjectId, ObjectKind};
use rgit_odb_pack::Odb;

/// Grep configuration.
#[derive(Clone, Debug, Default)]
pub struct GrepOptions {
    /// Fixed-string matching (`-F`).
    pub fixed_strings: bool,
    /// Case-insensitive matching (`-i`).
    pub ignore_case: bool,
    /// Invert match (`-v`).
    pub invert: bool,
    /// Match whole words only (`-w`).
    pub word_regexp: bool,
    /// Print line numbers (`-n`).
    pub line_numbers: bool,
    /// Treat binary files as text (`-a`).
    pub text: bool,
    /// Maximum matches per file.
    pub max_count: Option<usize>,
}

/// One matching line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrepMatch {
    /// Path (or `<tree>:<path>` for tree searches).
    pub path: String,
    /// 1-based line number.
    pub line_number: usize,
    /// Matching line content without the trailing newline.
    pub line: Vec<u8>,
}

/// Searches `blobs` (path, object id pairs) for `pattern`.
pub fn grep_blobs(
    odb: &Odb,
    blobs: &[(String, ObjectId)],
    pattern: &str,
    options: &GrepOptions,
) -> Result<Vec<GrepMatch>> {
    let matcher = Matcher::compile(pattern, options)?;
    let mut matches = Vec::new();

    for (path, oid) in blobs {
        let Some(obj) = odb.read(oid)? else {
            return Err(Error::Other(format!("object {} not found", oid)));
        };
        if obj.kind() != ObjectKind::Blob {
            continue;
        }
        grep_buffer(path, obj.data(), &matcher, options, &mut matches);
    }

    Ok(matches)
}

/// Searches raw `data` for `pattern` under `options`, returning matches tagged with `path`.
pub fn grep_bytes(
    path: &str,
    data: &[u8],
    pattern: &str,
    options: &GrepOptions,
) -> Result<Vec<GrepMatch>> {
    let matcher = Matcher::compile(pattern, options)?;
    let mut matches = Vec::new();
    grep_buffer(path, data, &matcher, options, &mut matches);
    Ok(matches)
}

fn grep_buffer(
    path: &str,
    data: &[u8],
    matcher: &Matcher,
    options: &GrepOptions,
    out: &mut Vec<GrepMatch>,
) {
    if !options.text && is_binary_blob(data) {
        return;
    }
    if options.max_count == Some(0) {
        return;
    }

    let mut file_matches = 0usize;
    let mut start = 0usize;
    let mut line_no = 1usize;

    while start < data.len() {
        let nl = data[start..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|rel| start + rel);
        let line_end = nl.unwrap_or(data.len());
        let line = &data[start..line_end];

        let raw_matched = matcher.is_match(line);
        let matched = if options.invert {
            !raw_matched
        } else {
            raw_matched
        };

        if matched {
            out.push(GrepMatch {
                path: path.to_string(),
                line_number: line_no,
                line: line.to_vec(),
            });
            file_matches += 1;
            if let Some(limit) = options.max_count {
                if file_matches >= limit {
                    break;
                }
            }
        }

        match nl {
            Some(pos) => {
                start = pos + 1;
                line_no += 1;
            }
            None => break,
        }
    }
}

// ---------------------------------------------------------------------------
// Word boundary helper
// ---------------------------------------------------------------------------

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_word_boundary(line: &[u8], pos: usize) -> bool {
    let prev = pos > 0 && is_word_byte(line[pos - 1]);
    let next = pos < line.len() && is_word_byte(line[pos]);
    prev != next
}

#[inline]
fn is_word_start(line: &[u8], pos: usize) -> bool {
    let prev = pos > 0 && is_word_byte(line[pos - 1]);
    let next = pos < line.len() && is_word_byte(line[pos]);
    !prev && next
}

#[inline]
fn is_word_end(line: &[u8], pos: usize) -> bool {
    let prev = pos > 0 && is_word_byte(line[pos - 1]);
    let next = pos < line.len() && is_word_byte(line[pos]);
    prev && !next
}

// ---------------------------------------------------------------------------
// Compiled matcher (Fixed-string or NFA Regex)
// ---------------------------------------------------------------------------

enum Matcher {
    Fixed {
        needle: Vec<u8>,
        ignore_case: bool,
        word_regexp: bool,
    },
    Regex {
        prog: Program,
        word_regexp: bool,
    },
}

impl Matcher {
    fn compile(pattern: &str, options: &GrepOptions) -> Result<Self> {
        if options.fixed_strings {
            let needle = if options.ignore_case {
                pattern
                    .as_bytes()
                    .iter()
                    .map(|b| b.to_ascii_lowercase())
                    .collect()
            } else {
                pattern.as_bytes().to_vec()
            };
            return Ok(Matcher::Fixed {
                needle,
                ignore_case: options.ignore_case,
                word_regexp: options.word_regexp,
            });
        }

        let ast = RegexParser::new(pattern, options.ignore_case).parse()?;
        let prog = Compiler::compile(&ast)?;
        Ok(Matcher::Regex {
            prog,
            word_regexp: options.word_regexp,
        })
    }

    fn is_match(&self, line: &[u8]) -> bool {
        match self {
            Matcher::Fixed {
                needle,
                ignore_case,
                word_regexp,
            } => match_fixed(line, needle, *ignore_case, *word_regexp),
            Matcher::Regex { prog, word_regexp } => prog.is_match(line, *word_regexp),
        }
    }
}

fn match_fixed(line: &[u8], needle: &[u8], ignore_case: bool, word_regexp: bool) -> bool {
    if needle.is_empty() {
        // Against Git 2.39.5, `git grep -F -w ''` matches nothing because `word_match` requires
        // a non-empty match span (`end > start`). Without `-w`, empty string matches every line.
        return !word_regexp;
    }

    if needle.len() > line.len() {
        return false;
    }

    for start in 0..=line.len() - needle.len() {
        let slice = &line[start..start + needle.len()];
        let eq = if ignore_case {
            slice
                .iter()
                .zip(needle.iter())
                .all(|(&a, &b)| a.to_ascii_lowercase() == b)
        } else {
            slice == needle
        };
        if !eq {
            continue;
        }
        if !word_regexp {
            return true;
        }
        let end = start + needle.len();
        let prev_ok = start == 0 || !is_word_byte(line[start - 1]);
        let next_ok = end == line.len() || !is_word_byte(line[end]);
        if prev_ok && next_ok {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Regex AST & Recursive-Descent Parser
// ---------------------------------------------------------------------------

/// 256-bit ASCII/byte bitmap for fast O(1) character class matching.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ByteSet {
    bits: [u64; 4],
}

impl ByteSet {
    fn empty() -> Self {
        ByteSet { bits: [0; 4] }
    }

    fn insert(&mut self, b: u8) {
        self.bits[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    fn insert_ci(&mut self, b: u8, ignore_case: bool) {
        if ignore_case {
            self.insert(b.to_ascii_lowercase());
            self.insert(b.to_ascii_uppercase());
        } else {
            self.insert(b);
        }
    }

    fn insert_range(&mut self, start: u8, end: u8, ignore_case: bool) {
        for b in start..=end {
            self.insert_ci(b, ignore_case);
        }
    }

    fn union_with(&mut self, other: &ByteSet) {
        for i in 0..4 {
            self.bits[i] |= other.bits[i];
        }
    }

    fn invert(&mut self) {
        for i in 0..4 {
            self.bits[i] = !self.bits[i];
        }
    }

    #[inline]
    fn contains(&self, b: u8) -> bool {
        (self.bits[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    fn from_posix_class(name: &str, ignore_case: bool) -> Option<Self> {
        let mut set = ByteSet::empty();
        match name {
            "alnum" => {
                set.insert_range(b'0', b'9', false);
                set.insert_range(b'A', b'Z', false);
                set.insert_range(b'a', b'z', false);
            }
            "alpha" => {
                set.insert_range(b'A', b'Z', false);
                set.insert_range(b'a', b'z', false);
            }
            "ascii" => {
                set.insert_range(0x00, 0x7F, false);
            }
            "blank" => {
                set.insert(b' ');
                set.insert(b'\t');
            }
            "cntrl" => {
                set.insert_range(0x00, 0x1F, false);
                set.insert(0x7F);
            }
            "digit" => {
                set.insert_range(b'0', b'9', false);
            }
            "graph" => {
                set.insert_range(0x21, 0x7E, false);
            }
            "lower" => {
                set.insert_range(b'a', b'z', ignore_case);
            }
            "print" => {
                set.insert_range(0x20, 0x7E, false);
            }
            "punct" => {
                for b in 0x21u8..=0x7E {
                    if !b.is_ascii_alphanumeric() {
                        set.insert(b);
                    }
                }
            }
            "space" => {
                for &b in b" \t\r\n\x0b\x0c" {
                    set.insert(b);
                }
            }
            "upper" => {
                set.insert_range(b'A', b'Z', ignore_case);
            }
            "word" => {
                set.insert_range(b'0', b'9', false);
                set.insert_range(b'A', b'Z', false);
                set.insert_range(b'a', b'z', false);
                set.insert(b'_');
            }
            "xdigit" => {
                set.insert_range(b'0', b'9', false);
                set.insert_range(b'A', b'F', false);
                set.insert_range(b'a', b'f', false);
            }
            _ => return None,
        }
        Some(set)
    }

    fn digit() -> Self {
        let mut s = ByteSet::empty();
        s.insert_range(b'0', b'9', false);
        s
    }

    fn word() -> Self {
        let mut s = ByteSet::empty();
        s.insert_range(b'0', b'9', false);
        s.insert_range(b'A', b'Z', false);
        s.insert_range(b'a', b'z', false);
        s.insert(b'_');
        s
    }

    fn space() -> Self {
        let mut s = ByteSet::empty();
        for &b in b" \t\r\n\x0b\x0c" {
            s.insert(b);
        }
        s
    }
}

#[derive(Clone, Debug)]
enum Anchor {
    Start,
    End,
    WordBoundary,
    NotWordBoundary,
    WordStart,
    WordEnd,
}

#[derive(Clone, Debug)]
enum Ast {
    Empty,
    AnyByte,
    Byte(u8, bool), // (byte, ignore_case)
    Class(ByteSet),
    Anchor(Anchor),
    Concat(Vec<Ast>),
    Alt(Vec<Ast>),
    Repeat {
        inner: Box<Ast>,
        min: usize,
        max: Option<usize>,
    },
}

/// Cap on expanded repetition count to guard against DoS patterns like `a{1000000}`.
const MAX_REPEAT_BOUND: usize = 4096;

struct RegexParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    ignore_case: bool,
}

impl<'a> RegexParser<'a> {
    fn new(pattern: &'a str, ignore_case: bool) -> Self {
        RegexParser {
            bytes: pattern.as_bytes(),
            pos: 0,
            ignore_case,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn parse(mut self) -> Result<Ast> {
        let expr = self.parse_alt()?;
        if self.pos < self.bytes.len() {
            return Err(Error::BadInput(format!(
                "unexpected '{}' at offset {} in regex",
                self.bytes[self.pos] as char, self.pos
            )));
        }
        Ok(expr)
    }

    fn parse_alt(&mut self) -> Result<Ast> {
        let mut branches = vec![self.parse_concat()?];
        while self.peek() == Some(b'|') {
            self.pos += 1;
            branches.push(self.parse_concat()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(Ast::Alt(branches))
        }
    }

    fn parse_concat(&mut self) -> Result<Ast> {
        let mut items = Vec::new();
        while let Some(b) = self.peek() {
            if b == b'|' || b == b')' {
                break;
            }
            let atom = self.parse_atom()?;
            let quantified = self.parse_quantifier(atom)?;
            items.push(quantified);
        }
        match items.len() {
            0 => Ok(Ast::Empty),
            1 => Ok(items.pop().unwrap()),
            _ => Ok(Ast::Concat(items)),
        }
    }

    fn parse_atom(&mut self) -> Result<Ast> {
        let b = self
            .next()
            .ok_or_else(|| Error::BadInput("unexpected end of regex".into()))?;
        match b {
            b'.' => Ok(Ast::AnyByte),
            b'^' => Ok(Ast::Anchor(Anchor::Start)),
            b'$' => Ok(Ast::Anchor(Anchor::End)),
            b'(' => {
                // Support optional `(?:...)` non-capturing group syntax transparently.
                if self.bytes[self.pos..].starts_with(b"?:") {
                    self.pos += 2;
                }
                let inner = self.parse_alt()?;
                if self.next() != Some(b')') {
                    return Err(Error::BadInput("unclosed '(' in regex".into()));
                }
                Ok(inner)
            }
            b'[' => self.parse_char_class(),
            b'\\' => self.parse_escape(),
            b'*' | b'+' | b'?' => Err(Error::BadInput(format!(
                "dangling quantifier '{}' in regex",
                b as char
            ))),
            other => Ok(Ast::Byte(other, self.ignore_case)),
        }
    }

    fn parse_escape(&mut self) -> Result<Ast> {
        let b = self
            .next()
            .ok_or_else(|| Error::BadInput("trailing '\\' in regex".into()))?;
        match b {
            b'd' => Ok(Ast::Class(ByteSet::digit())),
            b'D' => {
                let mut s = ByteSet::digit();
                s.invert();
                Ok(Ast::Class(s))
            }
            b'w' => Ok(Ast::Class(ByteSet::word())),
            b'W' => {
                let mut s = ByteSet::word();
                s.invert();
                Ok(Ast::Class(s))
            }
            b's' => Ok(Ast::Class(ByteSet::space())),
            b'S' => {
                let mut s = ByteSet::space();
                s.invert();
                Ok(Ast::Class(s))
            }
            b'b' => Ok(Ast::Anchor(Anchor::WordBoundary)),
            b'B' => Ok(Ast::Anchor(Anchor::NotWordBoundary)),
            b'<' => Ok(Ast::Anchor(Anchor::WordStart)),
            b'>' => Ok(Ast::Anchor(Anchor::WordEnd)),
            b't' => Ok(Ast::Byte(b'\t', false)),
            b'r' => Ok(Ast::Byte(b'\r', false)),
            b'n' => Ok(Ast::Byte(b'\n', false)),
            other => Ok(Ast::Byte(other, self.ignore_case)),
        }
    }

    fn parse_quantifier(&mut self, mut atom: Ast) -> Result<Ast> {
        loop {
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    // Consume optional lazy `?` suffix (equivalent for boolean `is_match`).
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = Ast::Repeat {
                        inner: Box::new(atom),
                        min: 0,
                        max: None,
                    };
                }
                Some(b'+') => {
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = Ast::Repeat {
                        inner: Box::new(atom),
                        min: 1,
                        max: None,
                    };
                }
                Some(b'?') => {
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = Ast::Repeat {
                        inner: Box::new(atom),
                        min: 0,
                        max: Some(1),
                    };
                }
                Some(b'{') => {
                    if let Some((min, max, next_pos)) = self.try_parse_braced_quantifier()? {
                        self.pos = next_pos;
                        if self.peek() == Some(b'?') {
                            self.pos += 1;
                        }
                        atom = Ast::Repeat {
                            inner: Box::new(atom),
                            min,
                            max,
                        };
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        Ok(atom)
    }

    /// Parses `{m}`, `{m,}`, or `{m,n}`. If the `{...}` does not form a valid numeric bound
    /// (e.g. literal `{foo}`), returns `Ok(None)` so `{` is handled as a literal byte by the
    /// caller on the next iteration. Returns `Err` for malformed bounds like `{5,2}` or
    /// excessive repetition counts.
    fn try_parse_braced_quantifier(&self) -> Result<Option<(usize, Option<usize>, usize)>> {
        debug_assert_eq!(self.bytes[self.pos], b'{');
        let mut i = self.pos + 1;
        let min_start = i;
        while i < self.bytes.len() && self.bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == min_start || i >= self.bytes.len() {
            return Ok(None);
        }
        let min_str = std::str::from_utf8(&self.bytes[min_start..i]).unwrap();
        let min: usize = min_str
            .parse()
            .map_err(|_| Error::BadInput("quantifier bound overflow".into()))?;

        if self.bytes[i] == b'}' {
            if min > MAX_REPEAT_BOUND {
                return Err(Error::BadInput("quantifier bound too large".into()));
            }
            return Ok(Some((min, Some(min), i + 1)));
        }

        if self.bytes[i] != b',' {
            return Ok(None);
        }
        i += 1;
        if i >= self.bytes.len() {
            return Ok(None);
        }
        if self.bytes[i] == b'}' {
            if min > MAX_REPEAT_BOUND {
                return Err(Error::BadInput("quantifier bound too large".into()));
            }
            return Ok(Some((min, None, i + 1)));
        }

        let max_start = i;
        while i < self.bytes.len() && self.bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == max_start || i >= self.bytes.len() || self.bytes[i] != b'}' {
            return Ok(None);
        }
        let max_str = std::str::from_utf8(&self.bytes[max_start..i]).unwrap();
        let max: usize = max_str
            .parse()
            .map_err(|_| Error::BadInput("quantifier bound overflow".into()))?;
        if max < min {
            return Err(Error::BadInput(format!(
                "invalid quantifier range {{{},{}}}",
                min, max
            )));
        }
        if max > MAX_REPEAT_BOUND {
            return Err(Error::BadInput("quantifier bound too large".into()));
        }
        Ok(Some((min, Some(max), i + 1)))
    }

    fn parse_char_class(&mut self) -> Result<Ast> {
        let negate = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };

        let mut set = ByteSet::empty();
        let mut first = true;

        while let Some(b) = self.peek() {
            if b == b']' && !first {
                self.pos += 1;
                if negate {
                    set.invert();
                }
                return Ok(Ast::Class(set));
            }
            first = false;

            // Check for POSIX bracket expression `[:name:]`.
            if b == b'[' && self.bytes.get(self.pos + 1) == Some(&b':') {
                if let Some(rel_end) = find_subslice(&self.bytes[self.pos + 2..], b":]") {
                    let name_bytes = &self.bytes[self.pos + 2..self.pos + 2 + rel_end];
                    let name = std::str::from_utf8(name_bytes).map_err(|_| {
                        Error::BadInput("non-UTF-8 POSIX character class name".into())
                    })?;
                    let posix = ByteSet::from_posix_class(name, self.ignore_case).ok_or_else(
                        || Error::BadInput(format!("unknown POSIX character class [:{}:]", name)),
                    )?;
                    set.union_with(&posix);
                    self.pos += 2 + rel_end + 2;
                    continue;
                }
            }

            // Read one character item (or escaped shorthand class).
            let item = self.parse_class_item()?;
            match item {
                ClassItem::Set(sub) => set.union_with(&sub),
                ClassItem::Byte(start_b) => {
                    // Check if followed by `-<end>` (where `<end>` is not the closing `]`).
                    if self.peek() == Some(b'-')
                        && self.bytes.get(self.pos + 1).is_some_and(|&nb| nb != b']')
                    {
                        self.pos += 1; // consume `-`
                        let end_item = self.parse_class_item()?;
                        match end_item {
                            ClassItem::Byte(end_b) => {
                                if start_b > end_b {
                                    return Err(Error::BadInput(format!(
                                        "invalid character range '{}-{}'",
                                        start_b as char, end_b as char
                                    )));
                                }
                                set.insert_range(start_b, end_b, self.ignore_case);
                            }
                            ClassItem::Set(sub) => {
                                // Unusual like `[a-\d]`: treat `-` as literal.
                                set.insert_ci(start_b, self.ignore_case);
                                set.insert(b'-');
                                set.union_with(&sub);
                            }
                        }
                    } else {
                        set.insert_ci(start_b, self.ignore_case);
                    }
                }
            }
        }

        Err(Error::BadInput("unclosed '[' character class in regex".into()))
    }

    fn parse_class_item(&mut self) -> Result<ClassItem> {
        let b = self
            .next()
            .ok_or_else(|| Error::BadInput("unclosed '[' character class in regex".into()))?;
        if b == b'\\' {
            let esc = self
                .next()
                .ok_or_else(|| Error::BadInput("trailing '\\' in character class".into()))?;
            match esc {
                b'd' => Ok(ClassItem::Set(ByteSet::digit())),
                b'D' => {
                    let mut s = ByteSet::digit();
                    s.invert();
                    Ok(ClassItem::Set(s))
                }
                b'w' => Ok(ClassItem::Set(ByteSet::word())),
                b'W' => {
                    let mut s = ByteSet::word();
                    s.invert();
                    Ok(ClassItem::Set(s))
                }
                b's' => Ok(ClassItem::Set(ByteSet::space())),
                b'S' => {
                    let mut s = ByteSet::space();
                    s.invert();
                    Ok(ClassItem::Set(s))
                }
                b't' => Ok(ClassItem::Byte(b'\t')),
                b'r' => Ok(ClassItem::Byte(b'\r')),
                b'n' => Ok(ClassItem::Byte(b'\n')),
                other => Ok(ClassItem::Byte(other)),
            }
        } else {
            Ok(ClassItem::Byte(b))
        }
    }
}

enum ClassItem {
    Byte(u8),
    Set(ByteSet),
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

// ---------------------------------------------------------------------------
// Thompson NFA Bytecode Compiler & Simulator
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Inst {
    Byte(u8, bool),
    AnyByte,
    Class(ByteSet),
    Anchor(Anchor),
    Jump(usize),
    Split(usize, usize),
    Match,
}

struct Program {
    insts: Vec<Inst>,
}

/// Hard cap on compiled NFA instructions to avoid pathological memory blowup on nested `{m,n}`.
const MAX_COMPILED_INSTS: usize = 65_536;

struct Compiler {
    insts: Vec<Inst>,
}

impl Compiler {
    fn compile(ast: &Ast) -> Result<Program> {
        let mut c = Compiler { insts: Vec::new() };
        c.emit_ast(ast)?;
        c.push(Inst::Match)?;
        Ok(Program { insts: c.insts })
    }

    fn push(&mut self, inst: Inst) -> Result<usize> {
        if self.insts.len() >= MAX_COMPILED_INSTS {
            return Err(Error::BadInput("compiled regex exceeds size limit".into()));
        }
        let idx = self.insts.len();
        self.insts.push(inst);
        Ok(idx)
    }

    fn emit_ast(&mut self, ast: &Ast) -> Result<()> {
        match ast {
            Ast::Empty => Ok(()),
            Ast::AnyByte => {
                self.push(Inst::AnyByte)?;
                Ok(())
            }
            Ast::Byte(b, ci) => {
                self.push(Inst::Byte(*b, *ci))?;
                Ok(())
            }
            Ast::Class(set) => {
                self.push(Inst::Class(set.clone()))?;
                Ok(())
            }
            Ast::Anchor(a) => {
                self.push(Inst::Anchor(a.clone()))?;
                Ok(())
            }
            Ast::Concat(items) => {
                for item in items {
                    self.emit_ast(item)?;
                }
                Ok(())
            }
            Ast::Alt(branches) => {
                // Chain binary splits: Split(branch_i, next_alt) ... Jump(end)
                let mut jumps_to_end = Vec::with_capacity(branches.len());
                for (idx, branch) in branches.iter().enumerate() {
                    let is_last = idx + 1 == branches.len();
                    if is_last {
                        self.emit_ast(branch)?;
                    } else {
                        let split_pc = self.push(Inst::Split(0, 0))?;
                        let branch_start = self.insts.len();
                        self.emit_ast(branch)?;
                        let jmp_pc = self.push(Inst::Jump(0))?;
                        jumps_to_end.push(jmp_pc);
                        let next_branch = self.insts.len();
                        self.insts[split_pc] = Inst::Split(branch_start, next_branch);
                    }
                }
                let end_pc = self.insts.len();
                for jmp_pc in jumps_to_end {
                    self.insts[jmp_pc] = Inst::Jump(end_pc);
                }
                Ok(())
            }
            Ast::Repeat { inner, min, max } => {
                // Emit `min` mandatory copies.
                for _ in 0..*min {
                    self.emit_ast(inner)?;
                }
                match *max {
                    Some(max_n) => {
                        // Emit `max_n - min` optional copies.
                        for _ in *min..max_n {
                            let split_pc = self.push(Inst::Split(0, 0))?;
                            let body_start = self.insts.len();
                            self.emit_ast(inner)?;
                            let after = self.insts.len();
                            self.insts[split_pc] = Inst::Split(body_start, after);
                        }
                    }
                    None => {
                        // Unbounded tail: `(inner)*`.
                        let loop_start = self.insts.len();
                        let split_pc = self.push(Inst::Split(0, 0))?;
                        let body_start = self.insts.len();
                        self.emit_ast(inner)?;
                        self.push(Inst::Jump(loop_start))?;
                        let after = self.insts.len();
                        self.insts[split_pc] = Inst::Split(body_start, after);
                    }
                }
                Ok(())
            }
        }
    }
}

impl Program {
    /// Returns `true` if `self` matches anywhere inside `line`.
    /// When `word_regexp` is true, requires the matched span `[start..end]` to be non-empty
    /// (`end > start`, matching Git's `word_match` semantics), begin at a non-word-preceded
    /// boundary (`start == 0 || !is_word_byte(line[start - 1])`), and end at a non-word-followed
    /// boundary (`end == line.len() || !is_word_byte(line[end])`).
    fn is_match(&self, line: &[u8], word_regexp: bool) -> bool {
        let n_insts = self.insts.len();
        let mut pending: Vec<usize> = Vec::new();
        let mut active: Vec<usize> = Vec::new();
        let mut next_pending: Vec<usize> = Vec::new();
        let mut visited_gen = vec![0u32; n_insts];
        let mut gen_id = 0u32;
        let mut stack: Vec<usize> = Vec::new();

        for pos in 0..=line.len() {
            gen_id = gen_id.wrapping_add(1);
            if gen_id == 0 {
                visited_gen.fill(0);
                gen_id = 1;
            }
            active.clear();

            // Expand all states carried from previous byte consumption (these have consumed >= 1 byte).
            for &pc in &pending {
                self.add_state(pc, line, pos, &mut active, &mut visited_gen, gen_id, &mut stack);
            }
            pending.clear();

            // When `word_regexp` is enabled, check acceptance BEFORE injecting the fresh start
            // state at `pos`, so only paths that have consumed at least one byte (`end > start`)
            // can accept. This matches Git 2.39.5 `git grep -E -w`, where zero-length matches
            // (e.g. `.*` on empty line, `a*` on non-`a` lines, or empty pattern `""`) are rejected.
            if word_regexp {
                let end_ok = pos == line.len() || !is_word_byte(line[pos]);
                if end_ok {
                    for &pc in &active {
                        if matches!(self.insts[pc], Inst::Match) {
                            return true;
                        }
                    }
                }
            }

            // Inject fresh start at `pos`.
            if !word_regexp || pos == 0 || !is_word_byte(line[pos - 1]) {
                self.add_state(0, line, pos, &mut active, &mut visited_gen, gen_id, &mut stack);
            }

            // Without `word_regexp`, zero-length matches (including fresh start at `pos`) are valid.
            if !word_regexp {
                for &pc in &active {
                    if matches!(self.insts[pc], Inst::Match) {
                        return true;
                    }
                }
            }

            if pos == line.len() {
                break;
            }

            // Consume `line[pos]` and collect successor PCs for `pos + 1`.
            let b = line[pos];
            next_pending.clear();
            for &pc in &active {
                let matched = match &self.insts[pc] {
                    Inst::Byte(expected, ci) => {
                        if *ci {
                            b.to_ascii_lowercase() == expected.to_ascii_lowercase()
                        } else {
                            b == *expected
                        }
                    }
                    Inst::AnyByte => b != b'\n',
                    Inst::Class(set) => set.contains(b),
                    Inst::Anchor(_) | Inst::Jump(_) | Inst::Split(_, _) | Inst::Match => false,
                };
                if matched {
                    next_pending.push(pc + 1);
                }
            }
            std::mem::swap(&mut pending, &mut next_pending);
        }

        false
    }

    #[allow(clippy::too_many_arguments)]
    fn add_state(
        &self,
        start_pc: usize,
        line: &[u8],
        pos: usize,
        active: &mut Vec<usize>,
        visited_gen: &mut [u32],
        gen_id: u32,
        stack: &mut Vec<usize>,
    ) {
        stack.push(start_pc);
        while let Some(pc) = stack.pop() {
            if visited_gen[pc] == gen_id {
                continue;
            }
            visited_gen[pc] = gen_id;
            match &self.insts[pc] {
                Inst::Jump(target) => stack.push(*target),
                Inst::Split(a, b) => {
                    stack.push(*b);
                    stack.push(*a);
                }
                Inst::Anchor(anchor) => {
                    let ok = match anchor {
                        Anchor::Start => pos == 0,
                        Anchor::End => pos == line.len(),
                        Anchor::WordBoundary => is_word_boundary(line, pos),
                        Anchor::NotWordBoundary => !is_word_boundary(line, pos),
                        Anchor::WordStart => is_word_start(line, pos),
                        Anchor::WordEnd => is_word_end(line, pos),
                    };
                    if ok {
                        stack.push(pc + 1);
                    }
                }
                Inst::Byte(_, _) | Inst::AnyByte | Inst::Class(_) | Inst::Match => {
                    active.push(pc);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_odb(label: &str) -> (PathBuf, Odb) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "rgit_grep_test_{}_{}_{}",
            label,
            std::process::id(),
            nanos
        ));
        let objects = dir.join("objects");
        fs::create_dir_all(&objects).unwrap();
        let odb = Odb::open(&objects).unwrap();
        (dir, odb)
    }

    #[test]
    fn regex_features_alternation_groups_quantifiers_classes_anchors() {
        let (dir, odb) = make_temp_odb("regex_features");
        let content = concat!(
            "hello world\n",
            "FOO BAR\n",
            "abbbbc\n",
            "ac\n",
            "abc\n",
            "123 abc\n",
            "xyz 456\n",
            "   \tindented\n",
            "foo.bar\n",
            "fooXbar\n",
            "end_anchor\n",
            "end_anchor_more\n",
        );
        let oid = odb.write(ObjectKind::Blob, content.as_bytes()).unwrap();
        let blobs = vec![("sample.txt".to_string(), oid)];

        // Alternation + groups
        let m = grep_blobs(&odb, &blobs, "(hello|FOO) (world|BAR)", &GrepOptions::default())
            .unwrap();
        let lines: Vec<(usize, &[u8])> = m.iter().map(|x| (x.line_number, x.line.as_slice())).collect();
        assert_eq!(lines, vec![(1, b"hello world".as_slice()), (2, b"FOO BAR".as_slice())]);

        // Quantifiers {m,n}, {m,}, {m}, ?, +, *
        let m = grep_blobs(&odb, &blobs, "^ab{2,4}c$", &GrepOptions::default()).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].line_number, 3);
        assert_eq!(m[0].line, b"abbbbc");

        let m = grep_blobs(&odb, &blobs, "^ab?c$", &GrepOptions::default()).unwrap();
        let nums: Vec<usize> = m.iter().map(|x| x.line_number).collect();
        assert_eq!(nums, vec![4, 5]);

        let m = grep_blobs(&odb, &blobs, "^ab+c$", &GrepOptions::default()).unwrap();
        let nums: Vec<usize> = m.iter().map(|x| x.line_number).collect();
        assert_eq!(nums, vec![3, 5]);

        let m = grep_blobs(&odb, &blobs, "^ab*c$", &GrepOptions::default()).unwrap();
        let nums: Vec<usize> = m.iter().map(|x| x.line_number).collect();
        assert_eq!(nums, vec![3, 4, 5]);

        // POSIX classes [:digit:], [:alpha:], [:space:] and negated character classes
        let m = grep_blobs(
            &odb,
            &blobs,
            "^[[:digit:]]+ [[:alpha:]]+$",
            &GrepOptions::default(),
        )
        .unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].line_number, 6);

        let m = grep_blobs(
            &odb,
            &blobs,
            "^[[:space:]]+[^0-9]+$",
            &GrepOptions::default(),
        )
        .unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].line_number, 8);

        // Escaped metacharacter vs dot wildcard
        let m = grep_blobs(&odb, &blobs, r"foo\.bar", &GrepOptions::default()).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].line_number, 9);

        let m = grep_blobs(&odb, &blobs, "foo.bar", &GrepOptions::default()).unwrap();
        let nums: Vec<usize> = m.iter().map(|x| x.line_number).collect();
        assert_eq!(nums, vec![9, 10]);

        // Start & end anchors
        let m = grep_blobs(&odb, &blobs, "^end_anchor$", &GrepOptions::default()).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].line_number, 11);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn grep_flags_fixed_ignore_case_invert_word_binary_text_max_count() {
        let (dir, odb) = make_temp_odb("flags");
        let text_blob = odb
            .write(
                ObjectKind::Blob,
                b"hello world\nfoo_bar\nfoo bar\nFOO BAR\nfoo.bar\n123 abc\n",
            )
            .unwrap();
        let bin_blob = odb
            .write(ObjectKind::Blob, b"prefix\x00hello world\nsecond hello\n")
            .unwrap();
        // NUL at offset 8000 (8001st byte) is NOT binary in Git!
        let mut edge_non_binary = vec![b'x'; 8000];
        edge_non_binary.push(0);
        edge_non_binary.extend_from_slice(b"\nhello_after_8000\n");
        let edge_blob = odb
            .write(ObjectKind::Blob, &edge_non_binary)
            .unwrap();

        let blobs = vec![
            ("a.txt".to_string(), text_blob),
            ("bin.dat".to_string(), bin_blob),
        ];

        // -F fixed strings treats `.` literally
        let opts = GrepOptions {
            fixed_strings: true,
            ..Default::default()
        };
        let m = grep_blobs(&odb, &blobs, "foo.bar", &opts).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].path, "a.txt");
        assert_eq!(m[0].line_number, 5);

        // -w whole word (regex)
        let opts = GrepOptions {
            word_regexp: true,
            ..Default::default()
        };
        let m = grep_blobs(&odb, &blobs, "foo", &opts).unwrap();
        let nums: Vec<usize> = m.iter().map(|x| x.line_number).collect();
        // Matches line 3 (`foo bar`) and line 5 (`foo.bar`), NOT line 2 (`foo_bar`) or line 4 (`FOO BAR`)
        assert_eq!(nums, vec![3, 5]);

        // -w -i whole word case-insensitive
        let opts = GrepOptions {
            word_regexp: true,
            ignore_case: true,
            ..Default::default()
        };
        let m = grep_blobs(&odb, &blobs, "foo", &opts).unwrap();
        let nums: Vec<usize> = m.iter().map(|x| x.line_number).collect();
        assert_eq!(nums, vec![3, 4, 5]);

        // -F -w -i fixed whole word case-insensitive
        let opts = GrepOptions {
            fixed_strings: true,
            word_regexp: true,
            ignore_case: true,
            ..Default::default()
        };
        let m = grep_blobs(&odb, &blobs, "foo", &opts).unwrap();
        let nums: Vec<usize> = m.iter().map(|x| x.line_number).collect();
        assert_eq!(nums, vec![3, 4, 5]);

        // -v invert match
        let opts = GrepOptions {
            invert: true,
            ..Default::default()
        };
        let m = grep_blobs(&odb, &blobs[..1], "foo", &opts).unwrap();
        let nums: Vec<usize> = m.iter().map(|x| x.line_number).collect();
        assert_eq!(nums, vec![1, 4, 6]);

        // Binary skipping by default vs -a (`text: true`)
        let m = grep_blobs(&odb, &blobs, "hello", &GrepOptions::default()).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].path, "a.txt");

        let opts = GrepOptions {
            text: true,
            ..Default::default()
        };
        let m = grep_blobs(&odb, &blobs, "hello", &opts).unwrap();
        assert_eq!(m.len(), 3);
        assert_eq!(m[0].path, "a.txt");
        assert_eq!(m[1].path, "bin.dat");
        assert_eq!(m[1].line_number, 1);
        assert_eq!(m[2].path, "bin.dat");
        assert_eq!(m[2].line_number, 2);

        // NUL at offset 8000 is not skipped as binary
        let edge_blobs = vec![("edge.txt".to_string(), edge_blob)];
        let m = grep_blobs(&odb, &edge_blobs, "hello_after_8000", &GrepOptions::default()).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].line_number, 2);

        // max_count per file
        let opts = GrepOptions {
            ignore_case: true,
            max_count: Some(2),
            ..Default::default()
        };
        let m = grep_blobs(&odb, &blobs, "foo", &opts).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].line_number, 2);
        assert_eq!(m[1].line_number, 3);

        // max_count = Some(0) yields no matches
        let opts = GrepOptions {
            max_count: Some(0),
            ..Default::default()
        };
        let m = grep_blobs(&odb, &blobs, "foo", &opts).unwrap();
        assert!(m.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn regex_linear_time_no_catastrophic_backtracking() {
        // Classic backtracking trap `(a+)+b` against `"a"*60` finishes instantly in NFA.
        let line = vec![b'a'; 60];
        let m = grep_bytes("f", &line, "(a+)+b", &GrepOptions::default()).unwrap();
        assert!(m.is_empty());

        let mut matching = vec![b'a'; 60];
        matching.push(b'b');
        let m = grep_bytes("f", &matching, "(a+)+b", &GrepOptions::default()).unwrap();
        assert_eq!(m.len(), 1);
    }

    #[test]
    fn regex_word_regexp_with_alternation_and_boundaries() {
        // Ensure `-w` enforces word boundaries around the entire regex match, not just one branch.
        let data = b"cat\ncaterpillar\nmy_cat\ndog\ndoghouse\nmy dog here\n";
        let opts = GrepOptions {
            word_regexp: true,
            ..Default::default()
        };
        let m = grep_bytes("f", data, "cat|dog", &opts).unwrap();
        let nums: Vec<usize> = m.iter().map(|x| x.line_number).collect();
        assert_eq!(nums, vec![1, 4, 6]);
    }

    #[test]
    fn regex_word_regexp_rejects_zero_length_matches() {
        // Against Git 2.39.5, `-w` rejects zero-length matches (`end > start`):
        // - `git grep -E -w '.*'` skips empty lines and matches non-empty lines
        // - `git grep -E -w 'a*'` matches only lines containing whole-word `a+` (not empty/non-`a` lines)
        // - `git grep -E -w ''` and `git grep -F -w ''` match nothing
        let data = b"\n   \n---\nabc\nfoo bar\n_x_\na\na!\n!a\n";
        let word_re = GrepOptions {
            word_regexp: true,
            ..Default::default()
        };
        let word_fixed = GrepOptions {
            fixed_strings: true,
            word_regexp: true,
            ..Default::default()
        };

        // `.*` with `-w`: skips line 1 (empty), matches lines 2..=9
        let m = grep_bytes("f", data, ".*", &word_re).unwrap();
        let nums: Vec<usize> = m.iter().map(|x| x.line_number).collect();
        assert_eq!(nums, vec![2, 3, 4, 5, 6, 7, 8, 9]);

        // `a*` with `-w`: matches only lines 7 (`a`), 8 (`a!`), 9 (`!a`)
        let m = grep_bytes("f", data, "a*", &word_re).unwrap();
        let nums: Vec<usize> = m.iter().map(|x| x.line_number).collect();
        assert_eq!(nums, vec![7, 8, 9]);

        // `a?` with `-w`: matches only lines 7, 8, 9
        let m = grep_bytes("f", data, "a?", &word_re).unwrap();
        let nums: Vec<usize> = m.iter().map(|x| x.line_number).collect();
        assert_eq!(nums, vec![7, 8, 9]);

        // `b*` with `-w`: no standalone `b+` word anywhere -> empty
        let m = grep_bytes("f", data, "b*", &word_re).unwrap();
        assert!(m.is_empty());

        // `^$` with `-w`: zero-length match -> empty
        let m = grep_bytes("f", data, "^$", &word_re).unwrap();
        assert!(m.is_empty());

        // Empty pattern `""` with `-w` (both regex and fixed): matches nothing
        assert!(grep_bytes("f", data, "", &word_re).unwrap().is_empty());
        assert!(grep_bytes("f", data, "", &word_fixed).unwrap().is_empty());

        // Empty pattern `""` without `-w` still matches every line
        let m = grep_bytes("f", data, "", &GrepOptions::default()).unwrap();
        assert_eq!(m.len(), 9);
        let m = grep_bytes(
            "f",
            data,
            "",
            &GrepOptions {
                fixed_strings: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(m.len(), 9);
    }

    #[test]
    fn regex_errors_on_invalid_syntax() {
        assert!(grep_bytes("f", b"abc", "(unclosed", &GrepOptions::default()).is_err());
        assert!(grep_bytes("f", b"abc", "[unclosed", &GrepOptions::default()).is_err());
        assert!(grep_bytes("f", b"abc", "a{5,2}", &GrepOptions::default()).is_err());
        assert!(grep_bytes("f", b"abc", "[[:bogus:]]", &GrepOptions::default()).is_err());
    }
}
