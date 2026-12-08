//! Userdiff drivers (built-in language patterns, `.gitattributes` & `diff.<driver>.*` config
//! resolution) and a pure-Rust, zero-dependency POSIX ERE/BRE regex engine.
//!
//! Shared between:
//! - `cmd/diff.rs` (hunk header funcname detection `@@ ... @@ <funcname>`)
//! - `cmd/diff_word.rs` (word-diff tokenization via `diff.<driver>.wordRegex` / `diff.wordRegex`)
//! - `cmd/line_log.rs` (`git log -L :<funcname>:<file>` function boundary detection)

use crate::cli_util::CliError;
use crate::global::GlobalOpts;
use crate::repo::Repo;
use rgit_refs_config::config::split_key;
use rgit_refs_config::{AttributeStack, AttributeValue, Config};
use std::path::Path;

// ---------------------------------------------------------------------------
// POSIX ERE / BRE Regex Engine (byte-oriented, leftmost-longest PikeVM)
// ---------------------------------------------------------------------------

/// A matched byte span with optional capture group 1 span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RegexMatch {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) group1: Option<(usize, usize)>,
}

/// 256-bit byte set for O(1) character class matching.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ByteSet([u64; 4]);

impl ByteSet {
    fn empty() -> Self {
        ByteSet([0; 4])
    }

    #[inline]
    fn set(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    #[inline]
    fn clear(&mut self, b: u8) {
        self.0[(b >> 6) as usize] &= !(1u64 << (b & 63));
    }

    #[inline]
    fn contains(&self, b: u8) -> bool {
        (self.0[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    fn invert(&mut self) {
        for word in &mut self.0 {
            *word = !*word;
        }
    }

    fn set_icase(&mut self, b: u8, icase: bool) {
        self.set(b);
        if icase {
            if b.is_ascii_lowercase() {
                self.set(b.to_ascii_uppercase());
            } else if b.is_ascii_uppercase() {
                self.set(b.to_ascii_lowercase());
            }
        }
    }

    fn add_posix_class(&mut self, name: &[u8], icase: bool) -> Result<(), String> {
        match name {
            b"alnum" => {
                for b in 0u8..=127 {
                    if b.is_ascii_alphanumeric() {
                        self.set(b);
                    }
                }
            }
            b"alpha" => {
                for b in 0u8..=127 {
                    if b.is_ascii_alphabetic() {
                        self.set(b);
                    }
                }
            }
            b"blank" => {
                self.set(b' ');
                self.set(b'\t');
            }
            b"cntrl" => {
                for b in 0u8..=127 {
                    if b.is_ascii_control() {
                        self.set(b);
                    }
                }
            }
            b"digit" => {
                for b in b'0'..=b'9' {
                    self.set(b);
                }
            }
            b"graph" => {
                for b in 0u8..=127 {
                    if b.is_ascii_graphic() {
                        self.set(b);
                    }
                }
            }
            b"lower" => {
                for b in b'a'..=b'z' {
                    self.set_icase(b, icase);
                }
            }
            b"print" => {
                for b in 0x20u8..=0x7e {
                    self.set(b);
                }
            }
            b"punct" => {
                for b in 0u8..=127 {
                    if b.is_ascii_punctuation() {
                        self.set(b);
                    }
                }
            }
            b"space" => {
                for &b in b" \t\n\r\x0b\x0c" {
                    self.set(b);
                }
            }
            b"upper" => {
                for b in b'A'..=b'Z' {
                    self.set_icase(b, icase);
                }
            }
            b"xdigit" => {
                for b in 0u8..=127 {
                    if b.is_ascii_hexdigit() {
                        self.set(b);
                    }
                }
            }
            _ => {
                return Err(format!(
                    "unknown character class [: {} :]",
                    String::from_utf8_lossy(name)
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum Ast {
    Empty,
    Byte(u8),
    AnyNonNl,
    Class(ByteSet),
    Bol,
    Eol,
    WordStart,
    WordEnd,
    Seq(Vec<Ast>),
    Alt(Vec<Ast>),
    /// Capture group: `Some(1)` for group 1, `None` for other groups (no slot saved).
    Group(Option<usize>, Box<Ast>),
    Repeat {
        inner: Box<Ast>,
        min: usize,
        max: Option<usize>,
    },
}

struct RegexParser<'a> {
    src: &'a [u8],
    pos: usize,
    extended: bool,
    icase: bool,
    newline_sensitive: bool,
    next_group: usize,
}

impl<'a> RegexParser<'a> {
    fn new(src: &'a [u8], extended: bool, icase: bool, newline_sensitive: bool) -> Self {
        RegexParser {
            src,
            pos: 0,
            extended,
            icase,
            newline_sensitive,
            next_group: 1,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn parse_all(mut self) -> Result<Ast, String> {
        let ast = self.parse_alt(false)?;
        if self.pos < self.src.len() {
            return Err(format!(
                "unexpected trailing token at offset {}",
                self.pos
            ));
        }
        Ok(ast)
    }

    fn parse_alt(&mut self, in_group: bool) -> Result<Ast, String> {
        let mut branches = vec![self.parse_seq(in_group)?];
        while self.extended && self.peek() == Some(b'|') {
            self.pos += 1;
            branches.push(self.parse_seq(in_group)?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(Ast::Alt(branches))
        }
    }

    fn parse_seq(&mut self, in_group: bool) -> Result<Ast, String> {
        let mut items: Vec<Ast> = Vec::new();
        let mut at_branch_start = true;

        while let Some(b) = self.peek() {
            if self.extended {
                if b == b'|' {
                    break;
                }
                if b == b')' {
                    if in_group {
                        break;
                    }
                    // In POSIX ERE, an unmatched `)` is matched literally.
                    self.pos += 1;
                    let atom = Ast::Byte(b')');
                    items.push(self.parse_quantifiers(atom)?);
                    at_branch_start = false;
                    continue;
                }
            } else if in_group
                && b == b'\\'
                && self.src.get(self.pos + 1) == Some(&b')')
            {
                break;
            }

            let atom = self.parse_atom(at_branch_start, in_group)?;
            let is_bol = matches!(atom, Ast::Bol);
            let quantified = self.parse_quantifiers(atom)?;
            items.push(quantified);
            // In BRE, `*` immediately after leading `^` is literal.
            at_branch_start = !self.extended && at_branch_start && is_bol;
        }

        match items.len() {
            0 => Ok(Ast::Empty),
            1 => Ok(items.pop().unwrap()),
            _ => Ok(Ast::Seq(items)),
        }
    }

    fn parse_atom(&mut self, at_branch_start: bool, in_group: bool) -> Result<Ast, String> {
        let b = self.src[self.pos];
        match b {
            b'^' => {
                self.pos += 1;
                if self.extended || at_branch_start {
                    Ok(Ast::Bol)
                } else {
                    Ok(Ast::Byte(b'^'))
                }
            }
            b'$' => {
                self.pos += 1;
                if self.extended {
                    Ok(Ast::Eol)
                } else {
                    let at_end = self.pos == self.src.len()
                        || (in_group
                            && self.src.get(self.pos) == Some(&b'\\')
                            && self.src.get(self.pos + 1) == Some(&b')'));
                    if at_end {
                        Ok(Ast::Eol)
                    } else {
                        Ok(Ast::Byte(b'$'))
                    }
                }
            }
            b'.' => {
                self.pos += 1;
                Ok(Ast::AnyNonNl)
            }
            b'[' => self.parse_bracket(),
            b'(' if self.extended => {
                self.pos += 1;
                let gnum = self.next_group;
                self.next_group += 1;
                let inner = self.parse_alt(true)?;
                if self.peek() != Some(b')') {
                    return Err("unclosed '('".to_string());
                }
                self.pos += 1;
                Ok(Ast::Group(if gnum == 1 { Some(1) } else { None }, Box::new(inner)))
            }
            b'*' | b'+' | b'?' if self.extended => {
                Err(format!("unescaped quantifier '{}' with no preceding atom", b as char))
            }
            b'*' if !self.extended && at_branch_start => {
                self.pos += 1;
                Ok(Ast::Byte(b'*'))
            }
            b'\\' => {
                self.pos += 1;
                let Some(next) = self.peek() else {
                    return Err("trailing backslash".to_string());
                };
                if !self.extended && next == b'(' {
                    self.pos += 1;
                    let gnum = self.next_group;
                    self.next_group += 1;
                    let inner = self.parse_alt(true)?;
                    if self.src.get(self.pos) != Some(&b'\\')
                        || self.src.get(self.pos + 1) != Some(&b')')
                    {
                        return Err("unclosed '\\('".to_string());
                    }
                    self.pos += 2;
                    return Ok(Ast::Group(
                        if gnum == 1 { Some(1) } else { None },
                        Box::new(inner),
                    ));
                }
                if next == b'<' {
                    self.pos += 1;
                    return Ok(Ast::WordStart);
                }
                if next == b'>' {
                    self.pos += 1;
                    return Ok(Ast::WordEnd);
                }
                self.pos += 1;
                Ok(Ast::Byte(next))
            }
            _ => {
                self.pos += 1;
                Ok(Ast::Byte(b))
            }
        }
    }

    fn parse_quantifiers(&mut self, mut atom: Ast) -> Result<Ast, String> {
        loop {
            let Some(b) = self.peek() else {
                break;
            };
            if self.extended {
                match b {
                    b'*' => {
                        self.pos += 1;
                        atom = Ast::Repeat {
                            inner: Box::new(atom),
                            min: 0,
                            max: None,
                        };
                    }
                    b'+' => {
                        self.pos += 1;
                        atom = Ast::Repeat {
                            inner: Box::new(atom),
                            min: 1,
                            max: None,
                        };
                    }
                    b'?' => {
                        self.pos += 1;
                        atom = Ast::Repeat {
                            inner: Box::new(atom),
                            min: 0,
                            max: Some(1),
                        };
                    }
                    b'{' => {
                        if let Some((min, max)) = self.try_parse_bound(false)? {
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
            } else {
                match b {
                    b'*' => {
                        self.pos += 1;
                        atom = Ast::Repeat {
                            inner: Box::new(atom),
                            min: 0,
                            max: None,
                        };
                    }
                    b'\\' if self.src.get(self.pos + 1) == Some(&b'{') => {
                        let Some((min, max)) = self.try_parse_bound(true)? else {
                            return Err("invalid BRE repetition '\\{...\\}'".to_string());
                        };
                        atom = Ast::Repeat {
                            inner: Box::new(atom),
                            min,
                            max,
                        };
                    }
                    _ => break,
                }
            }
        }
        Ok(atom)
    }

    /// Parses `{m}`, `{m,}`, `{m,n}` (ERE) or `\{m\}`, `\{m,\}`, `\{m,n\}` (BRE).
    fn try_parse_bound(&mut self, bre: bool) -> Result<Option<(usize, Option<usize>)>, String> {
        let save = self.pos;
        if bre {
            self.pos += 2; // skip `\{`
        } else {
            self.pos += 1; // skip `{`
        }
        let d1_start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == d1_start {
            self.pos = save;
            if bre {
                return Err("invalid repetition bound".to_string());
            }
            return Ok(None);
        }
        let min: usize = std::str::from_utf8(&self.src[d1_start..self.pos])
            .ok()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| "repetition count overflow".to_string())?;
        if min > 255 {
            return Err("repetition count exceeds limit".to_string());
        }

        let max = if self.peek() == Some(b',') {
            self.pos += 1;
            let d2_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == d2_start {
                None
            } else {
                let m: usize = std::str::from_utf8(&self.src[d2_start..self.pos])
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| "repetition count overflow".to_string())?;
                if m > 255 || m < min {
                    return Err("invalid repetition range".to_string());
                }
                Some(m)
            }
        } else {
            Some(min)
        };

        if bre {
            if self.src.get(self.pos) == Some(&b'\\') && self.src.get(self.pos + 1) == Some(&b'}') {
                self.pos += 2;
                Ok(Some((min, max)))
            } else {
                Err("unclosed '\\{'".to_string())
            }
        } else if self.peek() == Some(b'}') {
            self.pos += 1;
            Ok(Some((min, max)))
        } else {
            self.pos = save;
            Ok(None)
        }
    }

    fn parse_bracket(&mut self) -> Result<Ast, String> {
        // Check macOS/BSD word boundary shorthand `[[:<:]]` and `[[:>:]]`.
        if self.src[self.pos..].starts_with(b"[[:<:]]") {
            self.pos += 7;
            return Ok(Ast::WordStart);
        }
        if self.src[self.pos..].starts_with(b"[[:>:]]") {
            self.pos += 7;
            return Ok(Ast::WordEnd);
        }

        self.pos += 1; // consume `[`
        let negate = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };

        let mut set = ByteSet::empty();
        let mut first = true;
        let mut prev_single: Option<u8> = None;

        while let Some(b) = self.peek() {
            if b == b']' && !first {
                self.pos += 1;
                if let Some(p) = prev_single.take() {
                    set.set_icase(p, self.icase);
                }
                if negate {
                    set.invert();
                    if self.newline_sensitive {
                        set.clear(b'\n');
                    }
                }
                return Ok(Ast::Class(set));
            }
            first = false;

            // POSIX named character class `[:name:]`.
            if b == b'[' && self.src.get(self.pos + 1) == Some(&b':') {
                if let Some(p) = prev_single.take() {
                    set.set_icase(p, self.icase);
                }
                let start = self.pos + 2;
                let mut end = start;
                while end + 1 < self.src.len()
                    && !(self.src[end] == b':' && self.src[end + 1] == b']')
                {
                    end += 1;
                }
                if end + 1 >= self.src.len() {
                    return Err("unclosed POSIX character class".to_string());
                }
                set.add_posix_class(&self.src[start..end], self.icase)?;
                self.pos = end + 2;
                continue;
            }

            // Range `lo-hi`.
            if b == b'-' {
                if let Some(lo) = prev_single {
                    if let Some(&hi) = self.src.get(self.pos + 1) {
                        if hi != b']' {
                            if lo > hi {
                                return Err(format!(
                                    "invalid character range {}-{}",
                                    lo as char, hi as char
                                ));
                            }
                            for c in lo..=hi {
                                set.set_icase(c, self.icase);
                            }
                            prev_single = None;
                            self.pos += 2;
                            continue;
                        }
                    }
                }
            }

            if let Some(p) = prev_single.take() {
                set.set_icase(p, self.icase);
            }
            prev_single = Some(b);
            self.pos += 1;
        }

        Err("unclosed '['".to_string())
    }
}

#[derive(Clone, Debug)]
enum Inst {
    Match,
    Byte(u8),
    ByteIcase(u8),
    AnyNonNl,
    Class(Box<ByteSet>),
    Bol,
    Eol,
    WordStart,
    WordEnd,
    Split(usize, usize),
    Jump(usize),
    /// Save slot 0 = group1 start, slot 1 = group1 end.
    Save(u8),
}

struct Compiler {
    code: Vec<Inst>,
    icase: bool,
    newline_sensitive: bool,
}

impl Compiler {
    fn compile(ast: &Ast, icase: bool, newline_sensitive: bool) -> Vec<Inst> {
        let mut c = Compiler {
            code: Vec::new(),
            icase,
            newline_sensitive,
        };
        c.emit(ast);
        c.code.push(Inst::Match);
        c.code
    }

    fn emit(&mut self, ast: &Ast) {
        match ast {
            Ast::Empty => {}
            Ast::Byte(b) => {
                if self.icase && b.is_ascii_alphabetic() {
                    self.code.push(Inst::ByteIcase(b.to_ascii_lowercase()));
                } else {
                    self.code.push(Inst::Byte(*b));
                }
            }
            Ast::AnyNonNl => {
                if self.newline_sensitive {
                    self.code.push(Inst::AnyNonNl);
                } else {
                    let mut all = ByteSet::empty();
                    all.invert();
                    self.code.push(Inst::Class(Box::new(all)));
                }
            }
            Ast::Class(set) => {
                self.code.push(Inst::Class(Box::new(set.clone())));
            }
            Ast::Bol => self.code.push(Inst::Bol),
            Ast::Eol => self.code.push(Inst::Eol),
            Ast::WordStart => self.code.push(Inst::WordStart),
            Ast::WordEnd => self.code.push(Inst::WordEnd),
            Ast::Seq(items) => {
                for item in items {
                    self.emit(item);
                }
            }
            Ast::Alt(branches) => {
                if branches.is_empty() {
                    return;
                }
                let mut jumps = Vec::with_capacity(branches.len().saturating_sub(1));
                for (idx, br) in branches.iter().enumerate() {
                    if idx + 1 < branches.len() {
                        let split_pc = self.code.len();
                        self.code.push(Inst::Split(0, 0));
                        let left_pc = self.code.len();
                        self.emit(br);
                        let jmp_pc = self.code.len();
                        self.code.push(Inst::Jump(0));
                        jumps.push(jmp_pc);
                        let right_pc = self.code.len();
                        self.code[split_pc] = Inst::Split(left_pc, right_pc);
                    } else {
                        self.emit(br);
                    }
                }
                let end_pc = self.code.len();
                for j in jumps {
                    self.code[j] = Inst::Jump(end_pc);
                }
            }
            Ast::Group(slot, inner) => {
                if *slot == Some(1) {
                    self.code.push(Inst::Save(0));
                    self.emit(inner);
                    self.code.push(Inst::Save(1));
                } else {
                    self.emit(inner);
                }
            }
            Ast::Repeat { inner, min, max } => {
                for _ in 0..*min {
                    self.emit(inner);
                }
                match max {
                    Some(m) => {
                        for _ in *min..*m {
                            let split_pc = self.code.len();
                            self.code.push(Inst::Split(0, 0));
                            let body_pc = self.code.len();
                            self.emit(inner);
                            let after_pc = self.code.len();
                            self.code[split_pc] = Inst::Split(body_pc, after_pc);
                        }
                    }
                    None => {
                        let loop_pc = self.code.len();
                        let split_pc = self.code.len();
                        self.code.push(Inst::Split(0, 0));
                        let body_pc = self.code.len();
                        self.emit(inner);
                        self.code.push(Inst::Jump(loop_pc));
                        let after_pc = self.code.len();
                        self.code[split_pc] = Inst::Split(body_pc, after_pc);
                    }
                }
            }
        }
    }
}

/// Returns true iff every execution path of `ast` begins with `^` (`Ast::Bol`).
fn ast_is_bol_anchored(ast: &Ast) -> bool {
    match ast {
        Ast::Bol => true,
        Ast::Seq(items) => items.first().map_or(false, ast_is_bol_anchored),
        Ast::Group(_, inner) => ast_is_bol_anchored(inner),
        Ast::Alt(branches) => !branches.is_empty() && branches.iter().all(ast_is_bol_anchored),
        _ => false,
    }
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Compiled POSIX ERE/BRE regular expression with leftmost-longest PikeVM execution.
#[derive(Clone, Debug)]
pub(crate) struct PosixRegex {
    code: Vec<Inst>,
    anchored_bol: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Group1Span {
    start: Option<usize>,
    end: Option<usize>,
}

impl Group1Span {
    const NONE: Self = Group1Span {
        start: None,
        end: None,
    };

    /// POSIX leftmost-longest preference between two candidate group-1 captures at the same pc.
    fn is_better_than(self, other: Self) -> bool {
        match (self.start, other.start) {
            (Some(a), Some(b)) => {
                if a != b {
                    a < b
                } else {
                    match (self.end, other.end) {
                        (Some(ae), Some(be)) => ae > be,
                        (Some(_), None) => true,
                        _ => false,
                    }
                }
            }
            (Some(_), None) => true,
            _ => false,
        }
    }
}

impl PosixRegex {
    /// Compiles a POSIX ERE (`extended = true`) or BRE (`extended = false`) pattern.
    pub(crate) fn compile(
        pattern: &[u8],
        extended: bool,
        icase: bool,
    ) -> Result<Self, String> {
        let ast = RegexParser::new(pattern, extended, icase, true).parse_all()?;
        let anchored_bol = ast_is_bol_anchored(&ast);
        let code = Compiler::compile(&ast, icase, true);
        Ok(PosixRegex { code, anchored_bol })
    }

    /// Finds the leftmost-longest match in `text` starting at or after `search_from`.
    pub(crate) fn find_from(&self, text: &[u8], search_from: usize) -> Option<RegexMatch> {
        if search_from > text.len() {
            return None;
        }
        let max_start = if self.anchored_bol && !text.contains(&b'\n') {
            if search_from == 0 {
                0
            } else {
                return None;
            }
        } else {
            text.len()
        };

        let n_inst = self.code.len();
        let mut cur_active: Vec<usize> = Vec::with_capacity(n_inst.min(64));
        let mut next_active: Vec<usize> = Vec::with_capacity(n_inst.min(64));
        let mut cur_cap: Vec<Option<Group1Span>> = vec![None; n_inst];
        let mut next_cap: Vec<Option<Group1Span>> = vec![None; n_inst];
        let mut stack: Vec<(usize, Group1Span)> = Vec::with_capacity(64);
        let mut seen_gen: Vec<u32> = vec![0; n_inst];
        let mut seen_cap: Vec<Group1Span> = vec![Group1Span::NONE; n_inst];
        let mut gen: u32 = 0;

        for start_pos in search_from..=max_start {
            if self.anchored_bol && start_pos > 0 && text[start_pos - 1] != b'\n' {
                continue;
            }
            cur_active.clear();
            for c in &mut cur_cap {
                *c = None;
            }

            gen = gen.wrapping_add(1);
            if gen == 0 {
                seen_gen.fill(0);
                gen = 1;
            }

            // Seed initial epsilon closure at `start_pos`.
            let mut best_match: Option<(usize, Group1Span)> = None;
            self.add_epsilon_states(
                text,
                start_pos,
                0,
                Group1Span::NONE,
                &mut cur_active,
                &mut cur_cap,
                &mut stack,
                &mut seen_gen,
                &mut seen_cap,
                gen,
                &mut best_match,
            );

            let mut pos = start_pos;
            while !cur_active.is_empty() && pos < text.len() {
                let ch = text[pos];
                next_active.clear();

                gen = gen.wrapping_add(1);
                if gen == 0 {
                    seen_gen.fill(0);
                    gen = 1;
                }

                for &pc in &cur_active {
                    let cap = cur_cap[pc].take().unwrap();
                    let matched = match &self.code[pc] {
                        Inst::Byte(b) => ch == *b,
                        Inst::ByteIcase(lb) => ch.to_ascii_lowercase() == *lb,
                        Inst::AnyNonNl => ch != b'\n',
                        Inst::Class(set) => set.contains(ch),
                        _ => false,
                    };
                    if matched {
                        self.add_epsilon_states(
                            text,
                            pos + 1,
                            pc + 1,
                            cap,
                            &mut next_active,
                            &mut next_cap,
                            &mut stack,
                            &mut seen_gen,
                            &mut seen_cap,
                            gen,
                            &mut best_match,
                        );
                    }
                }

                std::mem::swap(&mut cur_active, &mut next_active);
                std::mem::swap(&mut cur_cap, &mut next_cap);
                pos += 1;
            }

            // Drain any leftover `cur_cap` slots if loop ended at `pos == text.len()`.
            for &pc in &cur_active {
                cur_cap[pc] = None;
            }

            if let Some((end_pos, g1)) = best_match {
                let group1 = match (g1.start, g1.end) {
                    (Some(s), Some(e)) => Some((s, e)),
                    _ => None,
                };
                return Some(RegexMatch {
                    start: start_pos,
                    end: end_pos,
                    group1,
                });
            }
        }

        None
    }

    /// Finds the leftmost-longest match anywhere in `text`.
    pub(crate) fn find(&self, text: &[u8]) -> Option<RegexMatch> {
        self.find_from(text, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_epsilon_states(
        &self,
        text: &[u8],
        pos: usize,
        start_pc: usize,
        start_cap: Group1Span,
        out_active: &mut Vec<usize>,
        out_cap: &mut [Option<Group1Span>],
        stack: &mut Vec<(usize, Group1Span)>,
        seen_gen: &mut [u32],
        seen_cap: &mut [Group1Span],
        gen: u32,
        best_match: &mut Option<(usize, Group1Span)>,
    ) {
        stack.clear();
        stack.push((start_pc, start_cap));

        while let Some((pc, cap)) = stack.pop() {
            match &self.code[pc] {
                Inst::Match => {
                    let replace = match *best_match {
                        None => true,
                        Some((prev_end, prev_cap)) => {
                            pos > prev_end
                                || (pos == prev_end && cap.is_better_than(prev_cap))
                        }
                    };
                    if replace {
                        *best_match = Some((pos, cap));
                    }
                }
                Inst::Jump(target) => {
                    if seen_gen[pc] != gen || cap.is_better_than(seen_cap[pc]) {
                        seen_gen[pc] = gen;
                        seen_cap[pc] = cap;
                        stack.push((*target, cap));
                    }
                }
                Inst::Split(a, b) => {
                    if seen_gen[pc] != gen || cap.is_better_than(seen_cap[pc]) {
                        seen_gen[pc] = gen;
                        seen_cap[pc] = cap;
                        // Push `b` first so `a` is explored first (LIFO).
                        stack.push((*b, cap));
                        stack.push((*a, cap));
                    }
                }
                Inst::Save(slot) => {
                    let mut ncap = cap;
                    if *slot == 0 {
                        ncap.start = Some(pos);
                    } else {
                        ncap.end = Some(pos);
                    }
                    stack.push((pc + 1, ncap));
                }
                Inst::Bol => {
                    if pos == 0 || text.get(pos.wrapping_sub(1)) == Some(&b'\n') {
                        stack.push((pc + 1, cap));
                    }
                }
                Inst::Eol => {
                    if pos == text.len() || text.get(pos) == Some(&b'\n') {
                        stack.push((pc + 1, cap));
                    }
                }
                Inst::WordStart => {
                    let prev_word = pos > 0 && is_word_byte(text[pos - 1]);
                    let next_word = pos < text.len() && is_word_byte(text[pos]);
                    if !prev_word && next_word {
                        stack.push((pc + 1, cap));
                    }
                }
                Inst::WordEnd => {
                    let prev_word = pos > 0 && is_word_byte(text[pos - 1]);
                    let next_word = pos < text.len() && is_word_byte(text[pos]);
                    if prev_word && !next_word {
                        stack.push((pc + 1, cap));
                    }
                }
                // Consuming instruction: record into active set.
                Inst::Byte(_) | Inst::ByteIcase(_) | Inst::AnyNonNl | Inst::Class(_) => {
                    match out_cap[pc] {
                        None => {
                            out_cap[pc] = Some(cap);
                            out_active.push(pc);
                        }
                        Some(existing) => {
                            if cap.is_better_than(existing) {
                                out_cap[pc] = Some(cap);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Built-in Userdiff Drivers (Git 2.39.5 `userdiff.c`, sorted alphabetically)
// ---------------------------------------------------------------------------

/// Definition of a built-in language userdiff driver.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BuiltinDriver {
    pub(crate) name: &'static str,
    pub(crate) funcname_pattern: &'static [u8],
    pub(crate) funcname_icase: bool,
    pub(crate) word_regex: &'static [u8],
}

/// Suffix appended to every built-in `wordRegex` (matches Git's `PATTERNS`/`IPATTERN` macros):
/// falls back to single non-whitespace bytes or multi-byte UTF-8 sequences.
const WORD_REGEX_TAIL: &[u8] = b"|[^[:space:]]|[\xc0-\xff][\x80-\xbf]+";

/// All 25 built-in Git 2.39.5 userdiff drivers, kept in strict alphabetical order.
pub(crate) const BUILTIN_DRIVERS: &[BuiltinDriver] = &[
    BuiltinDriver {
        name: "ada",
        funcname_pattern: concat!(
            "!^(.*[ \t])?(is[ \t]+new|renames|is[ \t]+separate)([ \t].*)?$\n",
            "!^[ \t]*with[ \t].*$\n",
            "^[ \t]*((procedure|function)[ \t]+.*)$\n",
            "^[ \t]*((package|protected|task)[ \t]+.*)$"
        )
        .as_bytes(),
        funcname_icase: true,
        word_regex: concat!(
            "[a-zA-Z][a-zA-Z0-9_]*",
            "|[-+]?[0-9][0-9#_.aAbBcCdDeEfF]*([eE][+-]?[0-9_]+)?",
            "|=>|\\.\\.|\\*\\*|:=|/=|>=|<=|<<|>>|<>"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "bash",
        funcname_pattern: concat!(
            "^[ \t]*((",
            "(function[ \t]+)?[a-zA-Z_][a-zA-Z0-9_]*[ \t]*\\([ \t]*\\)",
            "|function[ \t]+[a-zA-Z_][a-zA-Z0-9_]*[ \t]+",
            ")[ \t]*(\\{|\\(|\\[\\[|if|case|while|until|for|select).*)$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|\\$[a-zA-Z0-9_@#?$!-]+",
            "|[-+0-9.]+",
            "|&&|\\|\\||<<-?|>>|<=|>=|==|!=|;;|;&|;;&|\\|&|>&|<&|<>|<<<|=~"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "bibtex",
        funcname_pattern: b"(@[a-zA-Z]{1,}[ \t]*\\{\\{?[^,}]*,)",
        funcname_icase: false,
        word_regex: b"[^]={}[ \t]+|[][={}]",
    },
    BuiltinDriver {
        name: "cpp",
        funcname_pattern: concat!(
            "!^[ \t]*[A-Za-z_][A-Za-z_0-9]*:[[:space:]]*($|/[/*])\n",
            "^((::[[:space:]]*)?[A-Za-z_].*)$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|0[xXbB][0-9a-fA-F]+[lLuU]*",
            "|[0-9]+(\\.[0-9]*)?([eE][+-]?[0-9]+)?[fFlLuU]*",
            "|\\.[0-9]+([eE][+-]?[0-9]+)?[fFlL]*",
            "|->\\*?|\\.\\*|<<=?|>>=?|<=>|[-+/*%&|^!=<>]=|\\+\\+|--|&&|\\|\\||::"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "csharp",
        funcname_pattern: concat!(
            "^[ \t]*(((static|public|internal|private|protected|new|virtual|sealed|override|un",
            "safe|async)[ \t]+)*[][<>@.~_[:alnum:]]+[ \t]+[<>@._[:alnum:]]+[ \t]*\\(.*\\))[ \t]*$\n",
            "^[ \t]*(((static|public|internal|private|protected|new|un",
            "safe|sealed|abstract|partial)[ \t]+)*(class|enum|interface|struct)[ \t]+.*)$\n",
            "^[ \t]*(namespace[ \t]+.*)$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|[-+0-9.e]+[fFlL]?",
            "|0[xXbB]?[0-9a-fA-F]+[lL]?",
            "|[-+*/<>%&^|=!]=|--|\\+\\+|<<=?|>>=?|&&|\\|\\||::|->"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "css",
        funcname_pattern: concat!(
            "![:;][[:space:]]*$\n",
            "^[:[@.#]?[_a-zA-Z].*$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: concat!(
            "-?[a-zA-Z_][a-zA-Z0-9_-]*",
            "|#[0-9a-fA-F]+",
            "|!important",
            "|[0-9]+(\\.[0-9]+)?"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "dts",
        funcname_pattern: concat!(
            "!;[ \t]*$\n",
            "!^[ \t]*$\n",
            "!^[ \t]*/\\*\n",
            "^[ \t]*((/|&[a-zA-Z0-9_]+|[a-zA-Z0-9_,+.-]+(@[0-9a-fA-F,]+)?([ \t]*:[ \t]*[a-zA-Z0-9_,+.-]+(@[0-9a-fA-F,]+)?)*)([ \t]*(/\\*.*\\*/))?[ \t]*\\{.*)$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: b"[a-zA-Z0-9,._+#?-]+|<<|>>|<=|>=|==|!=|&&|\\|\\|",
    },
    BuiltinDriver {
        name: "elixir",
        funcname_pattern: concat!(
            "^[ \t]*((def(macro|module|impl|protocol|p|macrop|guard|guardp|delegate|struct|exception|overridable)?|test)[ \t].*)$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: concat!(
            "[@:]?[a-zA-Z0-9@_?!]+",
            "|[-+]?0[xob][0-9a-fA-F_]+",
            "|[-+]?[0-9][0-9_]*(\\.[0-9_]+)?([eE][-+]?[0-9_]+)?",
            "|<>|\\|\\|\\|?|&&&?|===?|!==?|<=|>=|<-|->|\\|>|<<<|>>>|<<|>>|\\^\\^\\^|~~~|\\.\\.\\.?"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "fortran",
        funcname_pattern: concat!(
            "!^([C*]|[ \t]*!)\n",
            "!^[ \t]*MODULE[ \t]+PROCEDURE[ \t]\n",
            "^[ \t]*((([^!'\" \t][^!'\"]*[ \t])?(PROGRAM|MODULE|SUBROUTINE|FUNCTION|BLOCK[ \t]*DATA))([ \t(].*)?)$"
        )
        .as_bytes(),
        funcname_icase: true,
        word_regex: concat!(
            "[a-zA-Z0-9_]+",
            "|([0-9]+\\.?[0-9]*|\\.[0-9]+)([eEdDqQ][+-]?[0-9]+)?",
            "|\\*\\*|//|==|/=|<=|>=|\\.[a-zA-Z]+\\."
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "fountain",
        funcname_pattern: b"^((\\.|(INT|EXT|EST|INT\\./EXT|INT/EXT|I/E)[. ]).+)$",
        funcname_icase: false,
        word_regex: b"[^ \t]+",
    },
    BuiltinDriver {
        name: "golang",
        funcname_pattern: concat!(
            "^[ \t]*(func[ \t]*.*)$\n",
            "^[ \t]*(type[ \t].*(struct|interface)[ \t]*\\{?)$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|[-+0-9.eE]+i?",
            "|0[xX]?[0-9a-fA-F]+i?",
            "|[-+*/<>%&^|=!:]=|--|\\+\\+|<<=?|>>=?|&\\^=?|&&|\\|\\||<-|\\.\\.\\."
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "html",
        funcname_pattern: b"^[ \t]*(<[Hh][1-6]([ \t].*)?>.*)$",
        funcname_icase: false,
        word_regex: b"[^<>= \t]+",
    },
    BuiltinDriver {
        name: "java",
        funcname_pattern: concat!(
            "!^[ \t]*(catch|do|for|if|instanceof|new|return|switch|throw|while)([^a-zA-Z0-9_]|$)\n",
            "^[ \t]*([A-Za-z_][][A-Za-z_0-9_<>,.?& \t]*[ \t]+[A-Za-z_][A-Za-z_0-9]*[ \t]*\\([^;]*)$\n",
            "^[ \t]*(([A-Za-z_][A-Za-z_0-9]*[ \t]+)*(class|interface|enum|record)[ \t]+.*)$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|[-+0-9.e]+[fFlL]?",
            "|0[xXbB]?[0-9a-fA-F]+[lL]?",
            "|[-+*/<>%&^|=!]=|--|\\+\\+|<<=?|>>=?|&&|\\|\\||::|->"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "kotlin",
        funcname_pattern: b"^[ \t]*(([a-z]+[ \t]+)*(fun|class|interface)[ \t]+.*)$",
        funcname_icase: false,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|0[xX][0-9a-fA-F][0-9a-fA-F_]*[lLuU]*",
            "|0[bB][01][01_]*[lLuU]*",
            "|([0-9][0-9_]*(\\.[0-9][0-9_]*)?|\\.[0-9][0-9_]*)([eE][+-]?[0-9][0-9_]*)?[fFlLuU]*",
            "|===|!==|<<=?|>>=?|[-+*/%&^|!=<>]=|--|\\+\\+|&&|\\|\\||->|::|\\.\\.|\\?\\.|\\?:|!!"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "markdown",
        funcname_pattern: b"^ {0,3}(#{1,6}([ \t].*|$))$",
        funcname_icase: false,
        word_regex: b"[^<>= \t]+",
    },
    BuiltinDriver {
        name: "matlab",
        funcname_pattern: concat!(
            "^[[:space:]]*((classdef|function)[[:space:]].*)$\n",
            "^[[:space:]]*((%%+|##+)[[:space:]].*)$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|[-+0-9.e]+",
            "|\\.\\*|\\./|\\.\\^|\\.\\\\|\\.'|&&|\\|\\||<=|>=|==|~="
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "objc",
        funcname_pattern: concat!(
            "!^[ \t]*(do|for|if|else|return|switch|while)\n",
            "^[ \t]*([-+][ \t]*\\([^)]*\\)[ \t]*[a-zA-Z_].*)$\n",
            "^[ \t]*(@(implementation|interface|protocol)[ \t]+.*)$\n",
            "^([A-Za-z_].*)$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|[-+0-9.e]+[fFlL]?",
            "|0[xXbB]?[0-9a-fA-F]+[lL]?",
            "|[-+*/<>%&^|=!]=|--|\\+\\+|<<=?|>>=?|&&|\\|\\||::|->"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "pascal",
        funcname_pattern: concat!(
            "^(((class[ \t]+)?(procedure|function)|constructor|destructor|interface|implementation|initialization|finalization)[ \t]*.*)$"
        )
        .as_bytes(),
        funcname_icase: true,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|[-+0-9.e]+[fFlL]?",
            "|0[xXbB]?[0-9a-fA-F]+[lL]?",
            "|[-+*/<>%&^|=!:]=|--|\\+\\+|<<=?|>>=?|&&|\\|\\||::|->|<>|\\.\\."
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "perl",
        funcname_pattern: concat!(
            "^(package .*)$\n",
            "^(sub [[:alnum:]_':]+[ \t]*((\\([^)]*\\)|:[ \t]*[^;{]*)[ \t]*)*(\\{|$).*)$\n",
            "^(=[a-zA-Z].*)$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|[$@%&*][a-zA-Z0-9_]+",
            "|[-+0-9.e]+",
            "|0[xXbB]?[0-9a-fA-F]+",
            "|=>|->|[-+*/.<>%&^|=!~]=|--|\\+\\+|<<=?|>>=?|&&|\\|\\||::"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "php",
        funcname_pattern: concat!(
            "^[\t ]*(((public|protected|private|static|abstract|final)[\t ]+)*function[\t ]+.*)$\n",
            "^[\t ]*(((abstract|final)[\t ]+)?(class|interface|trait|enum)[\t ]+.*)$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|[-+0-9.e]+",
            "|0[xXbB]?[0-9a-fA-F]+",
            "|[-+*/.<>%&^|=!]=|--|\\+\\+|<<=?|>>=?|&&|\\|\\||::|->|=>"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "python",
        funcname_pattern: b"^[ \t]*((class|(async[ \t]+)?def)[ \t].*)$",
        funcname_icase: false,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|[-+0-9.e]+[jJlL]?",
            "|0[xX]?[0-9a-fA-F]+[lL]?",
            "|[-+*/<>%&^|=!]=|//=?|<<=?|>>=?|\\*\\*=?"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "ruby",
        funcname_pattern: b"^[ \t]*((class|module|def)[ \t].*)$",
        funcname_icase: false,
        word_regex: concat!(
            "(@|@@|\\$)?[a-zA-Z_][a-zA-Z0-9_]*",
            "|\\?(\\\\[CM]-)*[^[:space:]]",
            "|[-+0-9.e]+",
            "|0[xXbB]?[0-9a-fA-F]+",
            "|[-+*/<>%&^|=!~]=|===|=~|!~|--|\\+\\+|<<=?|>>=?|&&|\\|\\||::|=>|\\.\\.\\.?"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "rust",
        funcname_pattern: concat!(
            "^[ \t]*((pub(\\([^)]+\\))?[ \t]+)?",
            "((async|const|un",
            "safe|extern([ \t]+\"[^\"]+\")?)[ \t]+)*",
            "(struct|enum|union|mod|trait|fn|impl|macro_rules!)[< \t]+[^;]*)$"
        )
        .as_bytes(),
        funcname_icase: false,
        word_regex: concat!(
            "[a-zA-Z_][a-zA-Z0-9_]*",
            "|[0-9][0-9_a-fA-F.oxb+-]*",
            "|[-+*/<>%&^|=!]=|<<=?|>>=?|&&|\\|\\||::|->|=>|\\.\\.=?"
        )
        .as_bytes(),
    },
    BuiltinDriver {
        name: "scheme",
        funcname_pattern: b"^[ \t]*(\\(((define|def|class|module|library)[^ \t()]*)[ \t].*)$",
        funcname_icase: false,
        word_regex: b"\\|[^|]*\\||(\\\\.|[^][:space:]()\"'{},'`|;\\\\])+",
    },
    BuiltinDriver {
        name: "tex",
        funcname_pattern: b"^(\\\\((sub)*section|chapter|part|paragraph|subparagraph)\\*?(\\[[^]]*\\])?\\{.*)$",
        funcname_icase: false,
        word_regex: b"\\\\[a-zA-Z@]+|\\\\.|[a-zA-Z0-9]+",
    },
];

/// Looks up a built-in userdiff driver by name.
pub(crate) fn find_builtin_driver(name: &str) -> Option<&'static BuiltinDriver> {
    BUILTIN_DRIVERS
        .binary_search_by_key(&name, |d| d.name)
        .ok()
        .map(|idx| &BUILTIN_DRIVERS[idx])
}

// ---------------------------------------------------------------------------
// Funcname Matcher (`def_ff` default + compiled multi-rule `ff_regexp`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct FuncnameRule {
    negated: bool,
    regex: PosixRegex,
}

/// Compiled hunk-header / `-L :<funcname>:` function-boundary matcher.
#[derive(Clone, Debug)]
pub(crate) enum FuncnameMatcher {
    /// Upstream Git's default `xdiff/xemit.c:def_ff` predicate (`[A-Za-z_$]` at column 0).
    Default,
    /// Ordered list of positive and `!`-negated regex rules (`ff_regexp`).
    Rules(Vec<FuncnameRule>),
}

/// Upstream Git's default xdiff funcname line predicate (`xdiff/xemit.c:def_ff`):
/// a line starts a function/block header iff its first byte is ASCII alphabetic, `_`, or `$`.
#[inline]
pub(crate) fn is_default_funcname_line(line: &[u8]) -> bool {
    matches!(
        line.first(),
        Some(&b) if b.is_ascii_alphabetic() || b == b'_' || b == b'$'
    )
}

/// Formats a raw funcname byte slice for `@@ ... @@ <funcname>`:
/// caps at 80 bytes, trims any incomplete/invalid trailing UTF-8 sequence, and trims trailing
/// ASCII whitespace (`' '`, `'\t'`, `'\r'`, `'\n'`) matching Git's `xdl_emit_hunk_hdr`.
fn format_funcname_bytes(raw: &[u8]) -> Option<String> {
    let mut end = raw.len();
    while end > 0 && matches!(raw[end - 1], b' ' | b'\t' | b'\r' | b'\n') {
        end -= 1;
    }
    let slice = &raw[..end.min(80)];
    if slice.is_empty() {
        return None;
    }
    let valid_end = match std::str::from_utf8(slice) {
        Ok(_) => slice.len(),
        Err(e) => e.valid_up_to(),
    };
    let mut valid_slice = &slice[..valid_end];
    while let Some(&last) = valid_slice.last() {
        if matches!(last, b' ' | b'\t' | b'\r' | b'\n') {
            valid_slice = &valid_slice[..valid_slice.len() - 1];
        } else {
            break;
        }
    }
    if valid_slice.is_empty() {
        None
    } else {
        Some(String::from_utf8_lossy(valid_slice).into_owned())
    }
}

impl FuncnameMatcher {
    /// Compiles a newline-separated `funcname` (BRE) or `xfuncname` (ERE) pattern string.
    ///
    /// Enforces Git's invariant that the last expression must not be negated (`!`), returning
    /// exit-128 `CliError::fatal` with `: Last expression must not be negated:` on violation.
    pub(crate) fn compile(
        pattern: &[u8],
        extended: bool,
        icase: bool,
    ) -> Result<Self, CliError> {
        let mut rules = Vec::new();
        let mut last_negated: Option<&[u8]> = None;

        for raw_line in pattern.split(|&b| b == b'\n') {
            if raw_line.is_empty() && rules.is_empty() && pattern.is_empty() {
                continue;
            }
            let (negated, pat) = if let Some(rest) = raw_line.strip_prefix(b"!") {
                (true, rest)
            } else if let Some(rest) = raw_line.strip_prefix(b"\\!") {
                (false, rest)
            } else {
                (false, raw_line)
            };

            let regex = PosixRegex::compile(pat, extended, icase).map_err(|e| {
                CliError::fatal(format!(
                    "invalid regular expression '{}': {}",
                    String::from_utf8_lossy(pat),
                    e
                ))
            })?;
            if negated {
                last_negated = Some(raw_line);
            } else {
                last_negated = None;
            }
            rules.push(FuncnameRule { negated, regex });
        }

        if let Some(last) = last_negated {
            return Err(CliError::fatal(format!(
                "{}: Last expression must not be negated: {}",
                String::from_utf8_lossy(pattern),
                String::from_utf8_lossy(last)
            )));
        }

        if rules.is_empty() {
            Ok(FuncnameMatcher::Default)
        } else {
            Ok(FuncnameMatcher::Rules(rules))
        }
    }

    /// Evaluates `line` (without trailing `\n`) and returns the formatted hunk-header label
    /// if the line is a function/block header.
    pub(crate) fn match_line(&self, line: &[u8]) -> Option<String> {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        match self {
            FuncnameMatcher::Default => {
                if is_default_funcname_line(line) {
                    format_funcname_bytes(line)
                } else {
                    None
                }
            }
            FuncnameMatcher::Rules(rules) => {
                for rule in rules {
                    if let Some(m) = rule.regex.find(line) {
                        if rule.negated {
                            return None;
                        }
                        let (s, e) = m.group1.unwrap_or((m.start, m.end));
                        return format_funcname_bytes(&line[s..e]);
                    }
                }
                None
            }
        }
    }

    /// Returns true iff `line` is recognized as a function/block boundary (used by `line_log.rs`).
    pub(crate) fn is_funcname_line(&self, line: &[u8]) -> bool {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        match self {
            FuncnameMatcher::Default => is_default_funcname_line(line),
            FuncnameMatcher::Rules(rules) => {
                for rule in rules {
                    if rule.regex.find(line).is_some() {
                        return !rule.negated;
                    }
                }
                false
            }
        }
    }

    /// Scans backwards from strictly before 0-based `start_idx` in `old_lines` to find the nearest
    /// preceding funcname label.
    pub(crate) fn find_funcname_before(
        &self,
        old_lines: &[(&[u8], bool)],
        start_idx: usize,
    ) -> Option<String> {
        let mut i = start_idx.min(old_lines.len());
        while i > 0 {
            i -= 1;
            if let Some(label) = self.match_line(old_lines[i].0) {
                return Some(label);
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Driver Resolution (`.gitattributes` + `diff.<driver>.*` config + built-ins)
// ---------------------------------------------------------------------------

/// Looks up the `diff=<driver>` attribute name bound to `path`, if any.
pub(crate) fn resolve_driver_name(attrs: Option<&AttributeStack>, path: &[u8]) -> Option<String> {
    let stack = attrs?;
    match stack.get(path, "diff") {
        AttributeValue::Value(driver) if !driver.is_empty() => Some(driver),
        _ => None,
    }
}

/// Scans `config.entries()` in order for the last `diff.<driver>.funcname` or
/// `diff.<driver>.xfuncname` setting (matching Git's last-one-wins semantics).
fn find_config_funcname(config: &Config, driver: &str) -> Option<(String, bool)> {
    let mut found: Option<(String, bool)> = None;
    for (_scope, key, val) in config.entries() {
        let Some((sec, Some(sub), var)) = split_key(key) else {
            continue;
        };
        if sec.eq_ignore_ascii_case("diff") && sub == driver {
            if var.eq_ignore_ascii_case("funcname") {
                if let Some(v) = val {
                    found = Some((v.clone(), false));
                }
            } else if var.eq_ignore_ascii_case("xfuncname") {
                if let Some(v) = val {
                    found = Some((v.clone(), true));
                }
            }
        }
    }
    found
}

/// Scans `config.entries()` in order for the last `diff.<driver>.wordRegex` setting.
fn find_config_driver_word_regex(config: &Config, driver: &str) -> Option<String> {
    let mut found: Option<String> = None;
    for (_scope, key, val) in config.entries() {
        let Some((sec, Some(sub), var)) = split_key(key) else {
            continue;
        };
        if sec.eq_ignore_ascii_case("diff")
            && sub == driver
            && var.eq_ignore_ascii_case("wordregex")
        {
            if let Some(v) = val {
                found = Some(v.clone());
            }
        }
    }
    found
}

/// Resolves and compiles the [`FuncnameMatcher`] for `path` from `.gitattributes`,
/// `diff.<driver>.funcname` / `diff.<driver>.xfuncname`, and built-in drivers.
pub(crate) fn resolve_funcname_matcher(
    config: Option<&Config>,
    attrs: Option<&AttributeStack>,
    path: &[u8],
) -> Result<FuncnameMatcher, CliError> {
    let Some(driver) = resolve_driver_name(attrs, path) else {
        return Ok(FuncnameMatcher::Default);
    };

    if let Some(cfg) = config {
        if let Some((pat, extended)) = find_config_funcname(cfg, &driver) {
            return FuncnameMatcher::compile(pat.as_bytes(), extended, false);
        }
    }

    if let Some(builtin) = find_builtin_driver(&driver) {
        return FuncnameMatcher::compile(builtin.funcname_pattern, true, builtin.funcname_icase);
    }

    Ok(FuncnameMatcher::Default)
}

/// Resolves and compiles the word-diff [`PosixRegex`] for `path` according to Git's precedence:
/// 1. CLI `--word-diff-regex` / `--color-words=<regex>`
/// 2. `.gitattributes` `diff=<driver>` -> `diff.<driver>.wordRegex` config -> built-in driver `wordRegex`
/// 3. `diff.wordRegex` config
/// 4. `None` (default non-whitespace runs)
pub(crate) fn resolve_word_regex(
    config: Option<&Config>,
    attrs: Option<&AttributeStack>,
    path: &[u8],
    cli_word_regex: Option<&str>,
) -> Result<Option<PosixRegex>, CliError> {
    if let Some(pat) = cli_word_regex {
        let re = PosixRegex::compile(pat.as_bytes(), true, false).map_err(|e| {
            CliError::fatal(format!("invalid regular expression: {}: {}", pat, e))
        })?;
        return Ok(Some(re));
    }

    if let Some(driver) = resolve_driver_name(attrs, path) {
        if let Some(cfg) = config {
            if let Some(pat) = find_config_driver_word_regex(cfg, &driver) {
                let re = PosixRegex::compile(pat.as_bytes(), true, false).map_err(|e| {
                    CliError::fatal(format!("invalid regular expression: {}: {}", pat, e))
                })?;
                return Ok(Some(re));
            }
        }
        if let Some(builtin) = find_builtin_driver(&driver) {
            let mut full = Vec::with_capacity(builtin.word_regex.len() + WORD_REGEX_TAIL.len());
            full.extend_from_slice(builtin.word_regex);
            full.extend_from_slice(WORD_REGEX_TAIL);
            let re = PosixRegex::compile(&full, true, false).map_err(|e| {
                CliError::fatal(format!(
                    "invalid built-in wordRegex for '{}': {}",
                    builtin.name, e
                ))
            })?;
            return Ok(Some(re));
        }
    }

    if let Some(cfg) = config {
        if let Some(pat) = cfg.get("diff.wordregex") {
            let re = PosixRegex::compile(pat.as_bytes(), true, false).map_err(|e| {
                CliError::fatal(format!("invalid regular expression: {}: {}", pat, e))
            })?;
            return Ok(Some(re));
        }
    }

    Ok(None)
}

/// Loads `.gitattributes` for `--no-index` diffs (global + repo root/info or cwd `.gitattributes`).
pub(crate) fn load_no_index_attrs(
    global: &GlobalOpts,
    config: Option<&Config>,
) -> Option<AttributeStack> {
    let mut stack = AttributeStack::new();
    if let Some(cfg) = config {
        let _ = stack.load_global(cfg);
    }
    let mut g_no_chdir = global.clone();
    g_no_chdir.chdirs.clear();
    if let Ok(Some(repo)) = Repo::discover_optional(&g_no_chdir) {
        if let Ok(wt) = repo.work_tree() {
            let root_attr = wt.join(".gitattributes");
            if root_attr.is_file() {
                let _ = stack.add_file(Path::new(""), &root_attr);
            }
            if let Ok(cwd) = std::env::current_dir() {
                let cwd_attr = cwd.join(".gitattributes");
                if cwd != wt && cwd_attr.is_file() {
                    let _ = stack.add_file(Path::new(""), &cwd_attr);
                }
            }
        }
        let _ = stack.add_info_attributes(repo.paths());
    } else {
        let cwd_attr = Path::new(".gitattributes");
        if cwd_attr.is_file() {
            let _ = stack.add_file(Path::new(""), cwd_attr);
        }
    }
    Some(stack)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_drivers_sorted_and_all_compile() {
        assert_eq!(BUILTIN_DRIVERS.len(), 25);
        for w in BUILTIN_DRIVERS.windows(2) {
            assert!(
                w[0].name < w[1].name,
                "builtin drivers not sorted: {} >= {}",
                w[0].name,
                w[1].name
            );
        }
        for d in BUILTIN_DRIVERS {
            let fm = FuncnameMatcher::compile(d.funcname_pattern, true, d.funcname_icase)
                .unwrap_or_else(|e| panic!("funcname failed for {}: {:?}", d.name, e));
            assert!(matches!(fm, FuncnameMatcher::Rules(_)));

            let mut full = Vec::with_capacity(d.word_regex.len() + WORD_REGEX_TAIL.len());
            full.extend_from_slice(d.word_regex);
            full.extend_from_slice(WORD_REGEX_TAIL);
            PosixRegex::compile(&full, true, false)
                .unwrap_or_else(|e| panic!("wordRegex failed for {}: {}", d.name, e));
        }
    }

    #[test]
    fn posix_leftmost_longest_prefers_utf8_over_single_byte() {
        let mut pat = Vec::new();
        pat.extend_from_slice(b"[a-z]+");
        pat.extend_from_slice(WORD_REGEX_TAIL);
        let re = PosixRegex::compile(&pat, true, false).unwrap();
        let text = "é!".as_bytes();
        let m = re.find(text).unwrap();
        assert_eq!((m.start, m.end), (0, 2));
    }

    #[test]
    fn negated_last_expression_rejected() {
        let err = FuncnameMatcher::compile(b"!static", false, false).unwrap_err();
        assert_eq!(err.code, 128);
        assert!(err.message.contains(": Last expression must not be negated:"));
    }

    #[test]
    fn custom_bre_and_group1_extraction() {
        let fm = FuncnameMatcher::compile(b"!static\n!String\n[^ \t].*s.*", false, false).unwrap();
        assert_eq!(fm.match_line(b"\tpublic static void main()"), None);
        assert_eq!(fm.match_line(b"\t\tString s=\" \";"), None);
        assert_eq!(
            fm.match_line(b"public class Beer"),
            Some("public class Beer".to_string())
        );

        let fm2 = FuncnameMatcher::compile(b"......Beer$", false, false).unwrap();
        assert_eq!(
            fm2.match_line(b"public class RIGHT_Beer"),
            Some("RIGHT_Beer".to_string())
        );

        let fm3 = FuncnameMatcher::compile(b"^[ \t]*((public|static).*)$", true, false).unwrap();
        assert_eq!(
            fm3.match_line(b"\tpublic static void main(String RIGHT[])"),
            Some("public static void main(String RIGHT[])".to_string())
        );
    }

    #[test]
    fn builtin_dts_root_and_icase_drivers() {
        let dts = find_builtin_driver("dts").unwrap();
        let dts_fm = FuncnameMatcher::compile(dts.funcname_pattern, true, dts.funcname_icase).unwrap();
        assert_eq!(
            dts_fm.match_line(b"/ { RIGHT /* comment */"),
            Some("/ { RIGHT /* comment */".to_string())
        );
        assert_eq!(dts_fm.match_line(b"\t/* ignored comment */"), None);

        let fortran = find_builtin_driver("fortran").unwrap();
        let ft_fm =
            FuncnameMatcher::compile(fortran.funcname_pattern, true, fortran.funcname_icase)
                .unwrap();
        assert_eq!(
            ft_fm.match_line(b"  subroutine Right_Sub(x)"),
            Some("subroutine Right_Sub(x)".to_string())
        );
        assert_eq!(
            ft_fm.match_line(b"  recursive integer function Right_Fn(x)"),
            Some("recursive integer function Right_Fn(x)".to_string())
        );
        assert_eq!(ft_fm.match_line(b"  module procedure skip_me"), None);

        let ada = find_builtin_driver("ada").unwrap();
        let ada_fm =
            FuncnameMatcher::compile(ada.funcname_pattern, true, ada.funcname_icase).unwrap();
        assert_eq!(
            ada_fm.match_line(b"  PROCEDURE Right_Proc IS"),
            Some("PROCEDURE Right_Proc IS".to_string())
        );
        assert_eq!(ada_fm.match_line(b"  procedure Foo is new Bar;"), None);
    }

    #[test]
    fn config_funcname_vs_xfuncname_last_one_wins() {
        let cfg = Config::parse(
            "[diff \"custom3\"]\n\tfuncname = Beer$\n\txfuncname = ^[ \t]*((public|static).*)$\n",
        )
        .unwrap();
        let (pat, ext) = find_config_funcname(&cfg, "custom3").unwrap();
        assert!(ext);
        assert_eq!(pat, "^[ \t]*((public|static).*)$");
        // Subsections are case-sensitive in Git config.
        assert!(find_config_funcname(&cfg, "Custom3").is_none());
    }

    #[test]
    fn format_funcname_truncates_utf8_and_trailing_space() {
        let n = "日本語";
        let line1 = format!("A {}", n.repeat(13));
        assert_eq!(
            format_funcname_bytes(line1.as_bytes()),
            Some(format!("A {}日本", n.repeat(8)))
        );
        let line2 = format!("L  {}", n.repeat(13));
        assert_eq!(
            format_funcname_bytes(line2.as_bytes()),
            Some(format!("L  {}日", n.repeat(8)))
        );
        let mut spaced = b"func".to_vec();
        spaced.extend(std::iter::repeat_n(b' ', 77));
        spaced.extend_from_slice(b"end");
        assert_eq!(format_funcname_bytes(&spaced), Some("func".to_string()));
        assert_eq!(
            format_funcname_bytes(b"func_\xff_name()"),
            Some("func_".to_string())
        );
    }
}
