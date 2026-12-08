//! Word-diff engine (`--word-diff=plain|color|porcelain|none`, `--color-words[=<regex>]`,
//! `--word-diff-regex=<regex>`) implementing Git 2.39.5's `diff_words_show` /
//! `fn_out_diff_words_aux` / `color_fwrite_lines` semantics.
//!
//! Built on top of [`crate::cmd::diff_userdiff::PosixRegex`] and
//! [`crate::cmd::diff_userdiff::resolve_word_regex`], keeping line-level unified hunks
//! decoupled from word-level tokenization, Myers word diffing, cross-line chunk splitting,
//! and ANSI color formatting.

use crate::cmd::diff_format::DiffColors;
use crate::cmd::diff_opts::WordDiffMode;
use crate::cmd::diff_userdiff::PosixRegex;
use rgit_revwalk_diff::{diff_blobs, DiffAlgorithm, DiffOptions, Hunk, LineKind};

/// Emits one hunk in word-diff mode (`Plain`, `Color`, or `Porcelain`).
///
/// Mirrors Git 2.39.5's `diff_words_append` / `diff_words_flush` / `diff_words_show`:
/// - Contiguous `Removed` and `Added` lines are concatenated into separate `minus` and
///   `plus` buffers (each line terminated by `\n`), tokenized per line into word spans
///   (never crossing `\n`), diffed with Myers' linear-space word diff, and rendered via
///   `fn_out_diff_words_aux` with `color_fwrite_lines` cross-line splitting.
/// - `Context` lines flush any preceding `-`/`+` block and emit directly according to
///   `mode`, `colors`, and `suppress_blank_empty`.
/// - `\ No newline at end of file` markers are never emitted in word-diff mode.
pub(crate) fn emit_word_diff_hunk(
    out: &mut Vec<u8>,
    h: &Hunk,
    mode: WordDiffMode,
    word_regex: Option<&PosixRegex>,
    colors: Option<&DiffColors>,
    suppress_blank_empty: bool,
) {
    if mode == WordDiffMode::None {
        return;
    }

    let mut i = 0;
    while i < h.lines.len() {
        if h.lines[i].kind == LineKind::Context {
            emit_context_line(out, &h.lines[i].content, mode, colors, suppress_blank_empty);
            i += 1;
            continue;
        }

        // Collect contiguous Removed + Added block into `minus_text` and `plus_text`.
        let mut minus_text: Vec<u8> = Vec::new();
        let mut plus_text: Vec<u8> = Vec::new();
        while i < h.lines.len() && h.lines[i].kind != LineKind::Context {
            match h.lines[i].kind {
                LineKind::Removed => {
                    minus_text.extend_from_slice(&h.lines[i].content);
                    minus_text.push(b'\n');
                }
                LineKind::Added => {
                    plus_text.extend_from_slice(&h.lines[i].content);
                    plus_text.push(b'\n');
                }
                LineKind::Context => unreachable!(),
            }
            i += 1;
        }

        diff_words_show(out, &minus_text, &plus_text, mode, word_regex, colors);
    }
}

/// Emits a single context line outside a `-`/`+` edit block.
fn emit_context_line(
    out: &mut Vec<u8>,
    content: &[u8],
    mode: WordDiffMode,
    colors: Option<&DiffColors>,
    suppress_blank_empty: bool,
) {
    match mode {
        WordDiffMode::Porcelain => {
            if !(suppress_blank_empty && content.is_empty()) {
                out.push(b' ');
                if let Some(c) = colors {
                    emit_with_trailing_cr_reset(out, content, c.reset.as_bytes());
                } else {
                    out.extend_from_slice(content);
                }
            }
            out.push(b'\n');
            out.extend_from_slice(b"~\n");
        }
        WordDiffMode::Plain | WordDiffMode::Color => {
            if !content.is_empty() {
                if let Some(c) = colors {
                    emit_with_trailing_cr_reset(out, content, c.reset.as_bytes());
                } else {
                    out.extend_from_slice(content);
                }
            }
            out.push(b'\n');
        }
        WordDiffMode::None => {}
    }
}

/// Writes `content` followed by `reset`, keeping a trailing `\r` after `reset` (matching
/// Git's `emit_line_0` CR handling).
fn emit_with_trailing_cr_reset(out: &mut Vec<u8>, content: &[u8], reset: &[u8]) {
    if let Some(body) = content.strip_suffix(b"\r") {
        out.extend_from_slice(body);
        out.extend_from_slice(reset);
        out.push(b'\r');
    } else {
        out.extend_from_slice(content);
        out.extend_from_slice(reset);
    }
}

// ---------------------------------------------------------------------------
// Line-bounded word tokenization
// ---------------------------------------------------------------------------

/// Tokenizes `text` (whose lines are terminated by `\n`) into `(start, end)` byte spans
/// of words, strictly within each line (words never cross `\n`).
///
/// - When `word_regex` is `Some(re)`: repeatedly calls `re.find_from(line, pos)`; non-empty
///   matches become words and zero-length matches advance `pos` by 1 byte cleanly.
/// - When `word_regex` is `None`: maximal runs of non-ASCII-whitespace bytes on each line
///   (matching Git's `find_word_boundaries` with `isspace`).
fn tokenize_block_words(text: &[u8], word_regex: Option<&PosixRegex>) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut line_start = 0;

    while line_start < text.len() {
        let nl_rel = text[line_start..]
            .iter()
            .position(|&b| b == b'\n')
            .unwrap_or(text.len() - line_start);
        let line_end = line_start + nl_rel;
        let line = &text[line_start..line_end];

        if let Some(re) = word_regex {
            let mut pos = 0;
            while pos < line.len() {
                match re.find_from(line, pos) {
                    Some(m) => {
                        if m.end > m.start {
                            spans.push((line_start + m.start, line_start + m.end));
                            pos = m.end;
                        } else {
                            // Zero-length match: skip one byte as non-word (matches Git's
                            // `if (match.rm_so == match.rm_eo) ptr++` loop guard).
                            pos = m.end + 1;
                        }
                    }
                    None => break,
                }
            }
        } else {
            let mut pos = 0;
            while pos < line.len() {
                while pos < line.len() && is_git_space(line[pos]) {
                    pos += 1;
                }
                let start = pos;
                while pos < line.len() && !is_git_space(line[pos]) {
                    pos += 1;
                }
                if pos > start {
                    spans.push((line_start + start, line_start + pos));
                }
            }
        }

        line_start = if line_end < text.len() {
            line_end + 1
        } else {
            text.len()
        };
    }

    spans
}

#[inline]
fn is_git_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

// ---------------------------------------------------------------------------
// Myers word-level diff (via `rgit_revwalk_diff::diff_blobs` = xdiff Myers + compaction)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WordEdit {
    Same(usize, usize),
    Del(usize),
    Add(usize),
}

/// Computes the word-level edit script between `a` and `b` using the exact same xdiff
/// pipeline as Git 2.39.5's `diff_words_show`: join each side's line-bounded words with
/// `\n` into synthetic byte buffers and run `rgit_revwalk_diff::diff_blobs` with
/// `DiffAlgorithm::Myers`, `text: true`, and `context: 0` (which runs `PreparedFiles`
/// unique-element pruning, Myers shortest-edit-script, and `compact_changes` on both sides).
fn myers_word_diff(a: &[&[u8]], b: &[&[u8]]) -> Vec<WordEdit> {
    if a.is_empty() {
        return (0..b.len()).map(WordEdit::Add).collect();
    }
    if b.is_empty() {
        return (0..a.len()).map(WordEdit::Del).collect();
    }

    let a_cap: usize = a.iter().map(|w| w.len() + 1).sum();
    let b_cap: usize = b.iter().map(|w| w.len() + 1).sum();
    let mut a_buf = Vec::with_capacity(a_cap);
    for w in a {
        a_buf.extend_from_slice(w);
        a_buf.push(b'\n');
    }
    let mut b_buf = Vec::with_capacity(b_cap);
    for w in b {
        b_buf.extend_from_slice(w);
        b_buf.push(b'\n');
    }

    let opts = DiffOptions {
        algorithm: DiffAlgorithm::Myers,
        context: 0,
        inter_hunk_context: 0,
        function_context: false,
        text: true,
        ignore_all_space: false,
        ignore_space_change: false,
        ignore_blank_lines: false,
        ignore_case: false,
        detect_renames: false,
        detect_copies: false,
        rename_threshold: 50,
        copy_threshold: 50,
        pathspec: None,
        include_unmerged: false,
    };

    let hunks = diff_blobs(&a_buf, &b_buf, &opts).unwrap_or_default();
    let mut edits = Vec::with_capacity(a.len() + b.len());
    let mut mi = 0usize;
    let mut pi = 0usize;

    for h in hunks {
        let old_start_0 = if h.old_count == 0 {
            h.old_start
        } else {
            h.old_start.saturating_sub(1)
        };
        let new_start_0 = if h.new_count == 0 {
            h.new_start
        } else {
            h.new_start.saturating_sub(1)
        };

        while mi < old_start_0 && pi < new_start_0 {
            edits.push(WordEdit::Same(mi, pi));
            mi += 1;
            pi += 1;
        }
        for _ in 0..h.old_count {
            edits.push(WordEdit::Del(mi));
            mi += 1;
        }
        for _ in 0..h.new_count {
            edits.push(WordEdit::Add(pi));
            pi += 1;
        }
    }

    while mi < a.len() && pi < b.len() {
        edits.push(WordEdit::Same(mi, pi));
        mi += 1;
        pi += 1;
    }

    edits
}

// ---------------------------------------------------------------------------
// Git `diff_words_show` / `fn_out_diff_words_aux` rendering engine
// ---------------------------------------------------------------------------

/// Runs word-level diff on one contiguous `-`/`+` block and emits formatted output.
fn diff_words_show(
    out: &mut Vec<u8>,
    minus_text: &[u8],
    plus_text: &[u8],
    mode: WordDiffMode,
    word_regex: Option<&PosixRegex>,
    colors: Option<&DiffColors>,
) {
    // Pure deletion block (`plus_text` is empty): Git's `diff_words_show` fast path
    // bypasses word tokenization and prints `minus_text` directly via `color_fwrite_lines`.
    if plus_text.is_empty() {
        emit_changed_lines(out, minus_text, false, mode, colors);
        return;
    }

    let minus_spans = tokenize_block_words(minus_text, word_regex);
    let plus_spans = tokenize_block_words(plus_text, word_regex);

    let minus_words: Vec<&[u8]> = minus_spans
        .iter()
        .map(|&(s, e)| &minus_text[s..e])
        .collect();
    let plus_words: Vec<&[u8]> = plus_spans
        .iter()
        .map(|&(s, e)| &plus_text[s..e])
        .collect();

    let edits = myers_word_diff(&minus_words, &plus_words);

    let mut plus_cur: usize = 0;
    let mut unchanged_buf: Vec<u8> = Vec::new();
    let mut minus_range: Option<(usize, usize)> = None;
    let mut plus_range: Option<(usize, usize)> = None;

    for edit in edits {
        match edit {
            WordEdit::Del(mi) => {
                let (s, e) = minus_spans[mi];
                minus_range = Some(match minus_range {
                    None => (s, e),
                    Some((first, _)) => (first, e),
                });
            }
            WordEdit::Add(pi) => {
                let (s, e) = plus_spans[pi];
                plus_range = Some(match plus_range {
                    None => (s, e),
                    Some((first, _)) => (first, e),
                });
            }
            WordEdit::Same(_mi, pi) => {
                let (ps, pe) = plus_spans[pi];
                flush_pending_change(
                    out,
                    minus_text,
                    plus_text,
                    &mut plus_cur,
                    &mut unchanged_buf,
                    &mut minus_range,
                    &mut plus_range,
                    mode,
                    colors,
                );
                // Everything in `plus_text[plus_cur..pe]` (inter-word gap + matched word)
                // is unchanged.
                let _ = ps;
                unchanged_buf.extend_from_slice(&plus_text[plus_cur..pe]);
                plus_cur = pe;
            }
        }
    }

    // Flush any trailing pending change and trailing text in `plus_text`.
    flush_pending_change(
        out,
        minus_text,
        plus_text,
        &mut plus_cur,
        &mut unchanged_buf,
        &mut minus_range,
        &mut plus_range,
        mode,
        colors,
    );

    if plus_cur < plus_text.len() {
        unchanged_buf.extend_from_slice(&plus_text[plus_cur..]);
    }
    flush_unchanged(out, &mut unchanged_buf, mode);
}

#[allow(clippy::too_many_arguments)]
fn flush_pending_change(
    out: &mut Vec<u8>,
    minus_text: &[u8],
    plus_text: &[u8],
    plus_cur: &mut usize,
    unchanged_buf: &mut Vec<u8>,
    minus_range: &mut Option<(usize, usize)>,
    plus_range: &mut Option<(usize, usize)>,
    mode: WordDiffMode,
    colors: Option<&DiffColors>,
) {
    let mr = minus_range.take();
    let pr = plus_range.take();
    if mr.is_none() && pr.is_none() {
        return;
    }

    // If there are added words, any non-word text in `plus_text` before `pf` is unchanged
    // and precedes the `-`/`+` chunk (matching `diff_words_show` advancing `plus.text` up
    // to `plus_first`).
    if let Some((pf, _)) = pr {
        if *plus_cur < pf {
            unchanged_buf.extend_from_slice(&plus_text[*plus_cur..pf]);
            *plus_cur = pf;
        }
    }

    flush_unchanged(out, unchanged_buf, mode);

    if let Some((mf, ml)) = mr {
        emit_changed_lines(out, &minus_text[mf..ml], false, mode, colors);
    }
    if let Some((pf, pl)) = pr {
        emit_changed_lines(out, &plus_text[pf..pl], true, mode, colors);
        *plus_cur = pl;
    }
}

/// Flushes accumulated unchanged text (split on `\n` for porcelain mode).
fn flush_unchanged(out: &mut Vec<u8>, unchanged_buf: &mut Vec<u8>, mode: WordDiffMode) {
    if unchanged_buf.is_empty() {
        return;
    }
    match mode {
        WordDiffMode::Plain | WordDiffMode::Color => {
            out.extend_from_slice(unchanged_buf);
        }
        WordDiffMode::Porcelain => {
            let mut pos = 0;
            while pos < unchanged_buf.len() {
                if let Some(rel_nl) = unchanged_buf[pos..].iter().position(|&b| b == b'\n') {
                    let seg = &unchanged_buf[pos..pos + rel_nl];
                    if !seg.is_empty() {
                        out.push(b' ');
                        out.extend_from_slice(seg);
                        out.push(b'\n');
                    }
                    out.extend_from_slice(b"~\n");
                    pos += rel_nl + 1;
                } else {
                    let seg = &unchanged_buf[pos..];
                    if !seg.is_empty() {
                        out.push(b' ');
                        out.extend_from_slice(seg);
                        out.push(b'\n');
                    }
                    break;
                }
            }
        }
        WordDiffMode::None => {}
    }
    unchanged_buf.clear();
}

/// Emits a deleted (`is_add == false`) or added (`is_add == true`) byte slice, splitting on
/// `\n` in exact parity with Git's `color_fwrite_lines` / `output_line_wrapper`:
/// - For each non-empty segment before a `\n` (or at the end of `data`):
///   - `Color`: `<color><seg><reset>` (if `colors` is `Some`, else `<seg>`)
///   - `Plain`: `<color>[-<seg>-]<reset>` or `<color>{+<seg>+}<reset>` (omitting ANSI codes
///     when `colors` is `None`)
///   - `Porcelain`: `<color>-<seg>\n<reset>` or `<color>+<seg>\n<reset>`
/// - For each `\n` byte in `data`:
///   - `Color` / `Plain`: `\n`
///   - `Porcelain`: `~\n`
/// - Empty segments (e.g. blank lines inside a multi-line slice) emit no delimiters/colors.
fn emit_changed_lines(
    out: &mut Vec<u8>,
    data: &[u8],
    is_add: bool,
    mode: WordDiffMode,
    colors: Option<&DiffColors>,
) {
    let color_start: &[u8] = match colors {
        Some(c) => {
            if is_add {
                c.new.as_bytes()
            } else {
                c.old.as_bytes()
            }
        }
        None => b"",
    };
    let color_reset: &[u8] = match colors {
        Some(c) => c.reset.as_bytes(),
        None => b"",
    };

    let mut pos = 0;
    while pos < data.len() {
        let (seg, has_nl, next_pos) =
            if let Some(rel_nl) = data[pos..].iter().position(|&b| b == b'\n') {
                (&data[pos..pos + rel_nl], true, pos + rel_nl + 1)
            } else {
                (&data[pos..], false, data.len())
            };

        if !seg.is_empty() {
            match mode {
                WordDiffMode::Color => {
                    if !color_start.is_empty() {
                        out.extend_from_slice(color_start);
                        out.extend_from_slice(seg);
                        out.extend_from_slice(color_reset);
                    } else {
                        out.extend_from_slice(seg);
                    }
                }
                WordDiffMode::Plain => {
                    let (open, close): (&[u8], &[u8]) = if is_add {
                        (b"{+", b"+}")
                    } else {
                        (b"[-", b"-]")
                    };
                    if !color_start.is_empty() {
                        out.extend_from_slice(color_start);
                        out.extend_from_slice(open);
                        out.extend_from_slice(seg);
                        out.extend_from_slice(close);
                        out.extend_from_slice(color_reset);
                    } else {
                        out.extend_from_slice(open);
                        out.extend_from_slice(seg);
                        out.extend_from_slice(close);
                    }
                }
                WordDiffMode::Porcelain => {
                    let prefix = if is_add { b'+' } else { b'-' };
                    if !color_start.is_empty() {
                        out.extend_from_slice(color_start);
                        out.push(prefix);
                        out.extend_from_slice(seg);
                        out.push(b'\n');
                        out.extend_from_slice(color_reset);
                    } else {
                        out.push(prefix);
                        out.extend_from_slice(seg);
                        out.push(b'\n');
                    }
                }
                WordDiffMode::None => {}
            }
        }

        if has_nl {
            match mode {
                WordDiffMode::Color | WordDiffMode::Plain => out.push(b'\n'),
                WordDiffMode::Porcelain => out.extend_from_slice(b"~\n"),
                WordDiffMode::None => {}
            }
        }

        pos = next_pos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_revwalk_diff::Line;

    fn make_hunk(spec: &[(LineKind, &[u8])]) -> Hunk {
        Hunk {
            old_start: 1,
            old_count: spec.iter().filter(|(k, _)| *k != LineKind::Added).count(),
            new_start: 1,
            new_count: spec.iter().filter(|(k, _)| *k != LineKind::Removed).count(),
            funcname: None,
            lines: spec
                .iter()
                .map(|(k, c)| Line {
                    kind: *k,
                    content: c.to_vec(),
                })
                .collect(),
        }
    }

    fn default_colors() -> DiffColors {
        DiffColors::from_config(None)
    }

    fn lcs_len_reference(a: &[&[u8]], b: &[&[u8]]) -> usize {
        let mut dp = vec![vec![0usize; b.len() + 1]; a.len() + 1];
        for i in (0..a.len()).rev() {
            for j in (0..b.len()).rev() {
                dp[i][j] = if a[i] == b[j] {
                    dp[i + 1][j + 1] + 1
                } else {
                    dp[i + 1][j].max(dp[i][j + 1])
                };
            }
        }
        dp[0][0]
    }

    #[test]
    fn myers_word_diff_matches_reference_dp_on_random_inputs() {
        let vocab: &[&[u8]] = &[b"a", b"b", b"c", b"d", b"e"];
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next = || -> usize {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as usize
        };

        for _ in 0..200 {
            let n = next() % 20;
            let m = next() % 20;
            let a: Vec<&[u8]> = (0..n).map(|_| vocab[next() % vocab.len()]).collect();
            let b: Vec<&[u8]> = (0..m).map(|_| vocab[next() % vocab.len()]).collect();

            let edits = myers_word_diff(&a, &b);

            // Reconstruct a and b and verify exact identity & optimal edit script length.
            let mut rec_a = Vec::new();
            let mut rec_b = Vec::new();
            let mut same_count = 0usize;
            for e in &edits {
                match *e {
                    WordEdit::Same(i, j) => {
                        assert_eq!(a[i], b[j]);
                        rec_a.push(a[i]);
                        rec_b.push(b[j]);
                        same_count += 1;
                    }
                    WordEdit::Del(i) => rec_a.push(a[i]),
                    WordEdit::Add(j) => rec_b.push(b[j]),
                }
            }
            assert_eq!(rec_a, a);
            assert_eq!(rec_b, b);
            assert_eq!(same_count, lcs_len_reference(&a, &b));
        }
    }

    #[test]
    fn tokenize_zero_length_regex_skips_cleanly() {
        let re = PosixRegex::compile(b"[a-z\n]*", true, false).unwrap();
        let text = b"h(4),hh[44]\n";
        let spans = tokenize_block_words(text, Some(&re));
        let words: Vec<&[u8]> = spans.iter().map(|&(s, e)| &text[s..e]).collect();
        assert_eq!(words, vec![&b"h"[..], &b"hh"[..]]);
    }

    #[test]
    fn cross_line_deleted_and_added_words_match_git() {
        let h = make_hunk(&[
            (LineKind::Removed, b"x a"),
            (LineKind::Removed, b"b y"),
            (LineKind::Added, b"x c"),
            (LineKind::Added, b"d y"),
        ]);

        let mut out_plain = Vec::new();
        emit_word_diff_hunk(&mut out_plain, &h, WordDiffMode::Plain, None, None, false);
        assert_eq!(out_plain, b"x [-a-]\n[-b-]{+c+}\n{+d+} y\n");

        let mut out_porc = Vec::new();
        emit_word_diff_hunk(&mut out_porc, &h, WordDiffMode::Porcelain, None, None, false);
        assert_eq!(out_porc, b" x \n-a\n~\n-b\n+c\n~\n+d\n  y\n~\n");
    }

    #[test]
    fn pure_deletion_block_with_blank_lines() {
        let h = make_hunk(&[
            (LineKind::Context, b"a"),
            (LineKind::Removed, b"b1"),
            (LineKind::Removed, b""),
            (LineKind::Removed, b"b2"),
            (LineKind::Context, b"c"),
        ]);
        let colors = default_colors();

        let mut out_plain = Vec::new();
        emit_word_diff_hunk(&mut out_plain, &h, WordDiffMode::Plain, None, None, false);
        assert_eq!(out_plain, b"a\n[-b1-]\n\n[-b2-]\nc\n");

        let mut out_color = Vec::new();
        emit_word_diff_hunk(
            &mut out_color,
            &h,
            WordDiffMode::Color,
            None,
            Some(&colors),
            false,
        );
        assert_eq!(
            out_color,
            b"a\x1b[m\n\x1b[31mb1\x1b[m\n\n\x1b[31mb2\x1b[m\nc\x1b[m\n"
        );

        let mut out_porc = Vec::new();
        emit_word_diff_hunk(&mut out_porc, &h, WordDiffMode::Porcelain, None, None, false);
        assert_eq!(out_porc, b" a\n~\n-b1\n~\n~\n-b2\n~\n c\n~\n");
    }

    #[test]
    fn plain_with_color_and_suppress_blank_empty() {
        let h = make_hunk(&[
            (LineKind::Context, b"a"),
            (LineKind::Context, b""),
            (LineKind::Removed, b"b"),
            (LineKind::Added, b"c"),
        ]);
        let colors = default_colors();

        let mut out = Vec::new();
        emit_word_diff_hunk(
            &mut out,
            &h,
            WordDiffMode::Plain,
            None,
            Some(&colors),
            false,
        );
        assert_eq!(
            out,
            b"a\x1b[m\n\n\x1b[31m[-b-]\x1b[m\x1b[32m{+c+}\x1b[m\n"
        );

        let mut out_porc_sbe = Vec::new();
        emit_word_diff_hunk(
            &mut out_porc_sbe,
            &h,
            WordDiffMode::Porcelain,
            None,
            None,
            true,
        );
        assert_eq!(out_porc_sbe, b" a\n~\n\n~\n-b\n+c\n~\n");
    }

    #[test]
    fn word_diff_color_flag_parse_order_and_func_color() {
        use crate::cmd::diff_opts::{parse_diff_cli_opts, DiffCliOpts};
        use rgit_refs_config::Config;

        let parse = |args: &[&str]| -> DiffCliOpts {
            let owned: Vec<String> = args.iter().map(|s| s.to_string()).collect();
            let (opts, rest) = parse_diff_cli_opts(&owned).unwrap();
            assert!(rest.is_empty());
            opts
        };

        let o1 = parse(&["--color-words"]);
        assert_eq!(o1.word_diff, Some(WordDiffMode::Color));
        assert!(o1.color);

        let o2 = parse(&["--color-words=[a-z]+"]);
        assert_eq!(o2.word_diff, Some(WordDiffMode::Color));
        assert_eq!(o2.word_diff_regex.as_deref(), Some("[a-z]+"));
        assert!(o2.color);

        let o3 = parse(&["--no-color", "--word-diff=color"]);
        assert_eq!(o3.word_diff, Some(WordDiffMode::Color));
        assert!(o3.color);

        let o4 = parse(&["--word-diff=color", "--no-color"]);
        assert_eq!(o4.word_diff, Some(WordDiffMode::Color));
        assert!(!o4.color);

        let o5 = parse(&["--color", "--word-diff=plain"]);
        assert_eq!(o5.word_diff, Some(WordDiffMode::Plain));
        assert!(o5.color);

        let o6 = parse(&["--color", "--word-diff=porcelain"]);
        assert_eq!(o6.word_diff, Some(WordDiffMode::Porcelain));
        assert!(o6.color);

        let o7 = parse(&["--color", "--word-diff=none"]);
        assert_eq!(o7.word_diff, Some(WordDiffMode::None));
        assert!(o7.color);

        let o8 = parse(&["--word-diff=plain", "--word-diff=none"]);
        assert_eq!(o8.word_diff, Some(WordDiffMode::None));
        assert!(!o8.color);

        let cfg = Config::parse("[diff \"color\"]\n[color \"diff\"]\n\tfunc = magenta\n").unwrap();
        let colors = DiffColors::from_config(Some(&cfg));
        assert_eq!(colors.func, "\x1b[35m");

        let cfg2 = Config::parse("[diff \"color\"]\n\tfunc = cyan\n").unwrap();
        let colors2 = DiffColors::from_config(Some(&cfg2));
        assert_eq!(colors2.func, "\x1b[36m");

        let default_c = DiffColors::from_config(None);
        assert_eq!(default_c.func, "");
    }

    #[test]
    fn myers_word_diff_compacts_duplicate_insertion_and_preserves_cr() {
        let a: &[&[u8]] = &[b"e", b"*", b"f"];
        let b: &[&[u8]] = &[b"e", b"*", b"*", b"f"];
        let edits = myers_word_diff(a, b);
        assert_eq!(
            edits,
            vec![
                WordEdit::Same(0, 0),
                WordEdit::Same(1, 1),
                WordEdit::Add(2),
                WordEdit::Same(2, 3),
            ]
        );

        let cr_a: &[&[u8]] = &[b"a\r"];
        let cr_b: &[&[u8]] = &[b"a"];
        let cr_edits = myers_word_diff(cr_a, cr_b);
        assert_eq!(cr_edits, vec![WordEdit::Del(0), WordEdit::Add(0)]);
    }
}
