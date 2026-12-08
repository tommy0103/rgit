//! Fuzzy line-matching heuristic for `git blame --ignore-rev` / `--ignore-revs-file`.
//!
//! Mirrors upstream Git's `fuzzy.c` separation from `blame.c`:
//! - Represents each line as a multiset ("fingerprint") of adjacent lowercased byte pairs
//!   (bigrams), collapsing runs of ASCII whitespace into single `' '` boundaries and bracketing
//!   non-empty lines with leading and trailing `' '` sentinels.
//! - Computes multiset intersection similarity between parent and target lines, applying Git's
//!   position-distance weight `raw_sim * (1000 - dist)` around each target line's proportional
//!   offset in the parent hunk (`+-10` local search window, falling back to full-hunk search for
//!   strong `raw_sim >= 10` matches when nothing matches locally).
//! - Recursively selects the highest-certainty (`2 * best_sim - second_best_sim`) match in the
//!   current `(parent_range, target_range)` window, subtracts the matched target fingerprint from
//!   the matched parent fingerprint (allowing one split parent line to match multiple target lines
//!   while preventing duplicate reuse of identical tokens), and recurses on the order-preserving
//!   prefix and suffix subranges.

/// Default half-width of the local search window around a target line's proportional position in
/// the parent hunk.
const MAX_SEARCH_DISTANCE_A: usize = 10;

/// Minimum raw bigram overlap required to accept a match outside the local `+-10` window when
/// no local candidate matched.
const MIN_FAR_MATCH_SIMILARITY: i64 = 10;

/// Sorted multiset of packed `(u8, u8)` bigrams representing a single line.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Fingerprint {
    pairs: Vec<u16>,
}

impl Fingerprint {
    fn from_line(line: &[u8]) -> Self {
        let mut pairs: Vec<u16> = Vec::with_capacity(line.len().saturating_add(1));
        let mut last_was_space = true;
        let mut prev: u8 = b' ';

        for &b in line {
            if b.is_ascii_whitespace() {
                if !last_was_space {
                    pairs.push(pack_pair(prev, b' '));
                    last_was_space = true;
                }
            } else {
                let ch = b.to_ascii_lowercase();
                if last_was_space {
                    pairs.push(pack_pair(b' ', ch));
                    last_was_space = false;
                } else {
                    pairs.push(pack_pair(prev, ch));
                }
                prev = ch;
            }
        }

        if !last_was_space {
            pairs.push(pack_pair(prev, b' '));
        }

        pairs.sort_unstable();
        Self { pairs }
    }

    fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Multiset intersection cardinality `sum_g min(count_a[g], count_b[g])`.
    fn intersection_count(&self, other: &Self) -> i64 {
        let a = &self.pairs;
        let b = &other.pairs;
        let (mut i, mut j) = (0usize, 0usize);
        let mut count = 0i64;
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    count += 1;
                    i += 1;
                    j += 1;
                }
            }
        }
        count
    }

    /// Multiset difference `self := self \ other` (in place).
    fn subtract(&mut self, other: &Self) {
        if self.pairs.is_empty() || other.pairs.is_empty() {
            return;
        }
        let b = &other.pairs;
        let mut out = Vec::with_capacity(self.pairs.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.pairs.len() && j < b.len() {
            match self.pairs[i].cmp(&b[j]) {
                std::cmp::Ordering::Less => {
                    out.push(self.pairs[i]);
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    i += 1;
                    j += 1;
                }
            }
        }
        if i < self.pairs.len() {
            out.extend_from_slice(&self.pairs[i..]);
        }
        self.pairs = out;
    }
}

#[inline]
fn pack_pair(a: u8, b: u8) -> u16 {
    ((a as u16) << 8) | (b as u16)
}

/// Matches changed target lines in `target_lines[target_start..target_end]` against parent lines
/// in `parent_lines[parent_start..parent_end]`.
///
/// Returns a `Vec<Option<usize>>` of length `target_end.saturating_sub(target_start)` where each
/// `Some(p_idx)` is a 0-based line index into `parent_lines` (`parent_start <= p_idx < parent_end`)
/// and `None` indicates an unblamable line.
pub(crate) fn fuzzy_find_matching_lines(
    parent_lines: &[Vec<u8>],
    target_lines: &[Vec<u8>],
    parent_start: usize,
    parent_end: usize,
    target_start: usize,
    target_end: usize,
) -> Vec<Option<usize>> {
    let len_b = target_end.saturating_sub(target_start);
    let mut result = vec![None; len_b];
    if len_b == 0 || parent_start >= parent_end || parent_end > parent_lines.len() || target_end > target_lines.len() {
        return result;
    }

    let len_a = parent_end - parent_start;
    let mut fp_a: Vec<Fingerprint> = parent_lines[parent_start..parent_end]
        .iter()
        .map(|l| Fingerprint::from_line(l))
        .collect();
    let fp_b: Vec<Fingerprint> = target_lines[target_start..target_end]
        .iter()
        .map(|l| Fingerprint::from_line(l))
        .collect();

    fuzzy_find_matching_lines_recurse(0, 0, len_a, len_b, &mut fp_a, &fp_b, &mut result);

    for slot in &mut result {
        if let Some(rel_a) = slot {
            *rel_a += parent_start;
        }
    }
    result
}

/// Evaluates candidate parent lines in `a_range` against target line `b`, returning
/// `(best_a, best_sim, second_best_sim)`.
fn find_best_for_line(
    fp_a: &[Fingerprint],
    fp_b_line: &Fingerprint,
    start_a: usize,
    length_a: usize,
    closest_line_a: usize,
) -> (Option<usize>, i64, i64) {
    let end_a = start_a + length_a;
    let local_start = closest_line_a
        .saturating_sub(MAX_SEARCH_DISTANCE_A)
        .max(start_a);
    let local_end = closest_line_a
        .saturating_add(MAX_SEARCH_DISTANCE_A + 1)
        .min(end_a);

    let mut best_a: Option<usize> = None;
    let mut best_sim: i64 = 0;
    let mut second_best_sim: i64 = 0;

    for a in local_start..local_end {
        if fp_a[a].is_empty() {
            continue;
        }
        let raw = fp_a[a].intersection_count(fp_b_line);
        if raw <= 0 {
            continue;
        }
        let dist = a.abs_diff(closest_line_a) as i64;
        let sim = raw * (1000 - dist);
        if sim > best_sim {
            second_best_sim = best_sim;
            best_sim = sim;
            best_a = Some(a);
        } else if sim > second_best_sim {
            second_best_sim = sim;
        }
    }

    if best_a.is_some() {
        return (best_a, best_sim, second_best_sim);
    }

    // No match in the local +-10 window: fall back to the rest of the parent hunk for strong
    // matches (raw_sim >= MIN_FAR_MATCH_SIMILARITY).
    if local_start > start_a || local_end < end_a {
        for a in (start_a..local_start).chain(local_end..end_a) {
            if fp_a[a].is_empty() {
                continue;
            }
            let raw = fp_a[a].intersection_count(fp_b_line);
            if raw < MIN_FAR_MATCH_SIMILARITY {
                continue;
            }
            let dist = (a.abs_diff(closest_line_a) as i64).min(999);
            let sim = raw * (1000 - dist);
            if sim > best_sim {
                second_best_sim = best_sim;
                best_sim = sim;
                best_a = Some(a);
            } else if sim > second_best_sim {
                second_best_sim = sim;
            }
        }
    }

    (best_a, best_sim, second_best_sim)
}

fn fuzzy_find_matching_lines_recurse(
    start_a: usize,
    start_b: usize,
    length_a: usize,
    length_b: usize,
    fp_a: &mut [Fingerprint],
    fp_b: &[Fingerprint],
    result: &mut [Option<usize>],
) {
    if length_a == 0 || length_b == 0 {
        return;
    }

    let mut most_certain_certainty: i64 = -1;
    let mut most_certain_a: Option<usize> = None;
    let mut most_certain_b: usize = 0;

    for b in start_b..(start_b + length_b) {
        if fp_b[b].is_empty() {
            continue;
        }

        // Proportional center position in A matching Git's `fuzzy.c` integer rounding:
        // `start_a + ((b - start_b) * 2 + 1) * length_a / (length_b * 2)`.
        let num = ((b - start_b) as u128 * 2 + 1) * (length_a as u128);
        let den = (length_b as u128) * 2;
        let closest_line_a = start_a + (num / den) as usize;

        let (best_a, best_sim, second_best_sim) =
            find_best_for_line(fp_a, &fp_b[b], start_a, length_a, closest_line_a);

        if let Some(a) = best_a {
            let certainty = best_sim * 2 - second_best_sim;
            if certainty > most_certain_certainty {
                most_certain_certainty = certainty;
                most_certain_a = Some(a);
                most_certain_b = b;
            }
        }
    }

    let Some(matched_a) = most_certain_a else {
        return;
    };

    result[most_certain_b] = Some(matched_a);

    // Subtract matched target bigrams from the matched parent line so split lines can still
    // attribute their remaining tokens to `matched_a`, while preventing identical lines from
    // reusing already-consumed tokens.
    fp_a[matched_a].subtract(&fp_b[most_certain_b]);

    // Recurse on prefix subrange `[start_a ..= matched_a]` and `[start_b .. most_certain_b]`.
    let left_len_b = most_certain_b - start_b;
    if left_len_b > 0 {
        let left_len_a = matched_a - start_a + 1;
        fuzzy_find_matching_lines_recurse(
            start_a,
            start_b,
            left_len_a,
            left_len_b,
            fp_a,
            fp_b,
            result,
        );
    }

    // Recurse on suffix subrange `[matched_a .. start_a + length_a]` and
    // `[most_certain_b + 1 .. start_b + length_b]`.
    let right_start_b = most_certain_b + 1;
    let right_len_b = (start_b + length_b) - right_start_b;
    if right_len_b > 0 {
        let right_len_a = (start_a + length_a) - matched_a;
        fuzzy_find_matching_lines_recurse(
            matched_a,
            right_start_b,
            right_len_a,
            right_len_b,
            fp_a,
            fp_b,
            result,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(items: &[&str]) -> Vec<Vec<u8>> {
        items.iter().map(|s| s.as_bytes().to_vec()).collect()
    }

    #[test]
    fn fingerprint_collapses_whitespace_and_folds_case() {
        let f1 = Fingerprint::from_line(b"  Foo\t\tBar  ");
        let f2 = Fingerprint::from_line(b"foo bar");
        assert_eq!(f1, f2);
        assert!(Fingerprint::from_line(b"   \t  ").is_empty());
        assert!(Fingerprint::from_line(b"").is_empty());
        assert_eq!(
            Fingerprint::from_line(b"{").intersection_count(&Fingerprint::from_line(b"}")),
            0
        );
    }

    #[test]
    fn fuzzy_matches_split_lines_and_unblamable_braces() {
        let a = lines(&[
            "\tif (rows) *rows = field->rows;",
            "\tif (cols) *cols = field->cols;",
        ]);
        let b = lines(&[
            "\tif (rows) {",
            "\t\t*rows = field->rows;",
            "\t}",
            "\tif (cols) {",
            "\t\t*cols = field->cols;",
            "\t}",
        ]);
        let got = fuzzy_find_matching_lines(&a, &b, 0, a.len(), 0, b.len());
        assert_eq!(got, vec![Some(0), Some(0), None, Some(1), Some(1), None]);
    }

    #[test]
    fn fuzzy_handles_ties_order_and_piggy_in_the_middle() {
        // Two close matches vs one less close match (t8014 test 10)
        let a10 = lines(&["abcdef", "abcdef", "ghijkl"]);
        let b10 = lines(&["gh", "abcdefx"]);
        assert_eq!(
            fuzzy_find_matching_lines(&a10, &b10, 0, a10.len(), 0, b10.len()),
            vec![None, Some(1)]
        );

        // Piggy in the middle (t8014 test 11)
        let a11 = lines(&["abcdefg", "ijklmn", "abcdefgh"]);
        let b11 = lines(&["abcdefghx", "ijklm"]);
        assert_eq!(
            fuzzy_find_matching_lines(&a11, &b11, 0, a11.len(), 0, b11.len()),
            vec![Some(0), Some(1)]
        );

        // Same line twice tie-breaks by position (t8014 test 7)
        let a7 = lines(&["abc", "abc"]);
        let b7 = lines(&["abcd", "abcd"]);
        assert_eq!(
            fuzzy_find_matching_lines(&a7, &b7, 0, a7.len(), 0, b7.len()),
            vec![Some(0), Some(1)]
        );

        // Enforce line order (t8014 test 8)
        let a8 = lines(&["abcdef", "ghijkl", "ab"]);
        let b8 = lines(&["ghijk", "abcd"]);
        assert_eq!(
            fuzzy_find_matching_lines(&a8, &b8, 0, a8.len(), 0, b8.len()),
            vec![Some(1), Some(2)]
        );
    }

    #[test]
    fn fuzzy_empty_parent_window_returns_all_none() {
        let a = lines(&["L1", "L2"]);
        let b = lines(&["L3", "L4"]);
        assert_eq!(
            fuzzy_find_matching_lines(&a, &b, 2, 2, 0, 2),
            vec![None, None]
        );
    }
}
