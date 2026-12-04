//! Git-compatible wildmatch (glob) engine used by `.gitignore`, `.gitattributes`,
//! pathspecs, and `[includeIf "gitdir:..."]`.
//!
//! Implements upstream Git's `wildmatch.c` semantics:
//! - `*` matches any sequence of characters (excluding `/` when `pathname` is true)
//! - `?` matches any single character (excluding `/` when `pathname` is true)
//! - `**` matches across `/` boundaries when `pathname` is true:
//!   - `**/foo` matches `foo` and `a/b/foo`
//!   - `foo/**` matches everything under `foo/`
//!   - `a/**/b` matches `a/b`, `a/x/b`, `a/x/y/b`
//! - `[abc]`, `[a-z]`, `[!a-z]`, `[^a-z]`, POSIX classes `[:alpha:]`, `[:alnum:]`,
//!   `[:blank:]`, `[:cntrl:]`, `[:digit:]`, `[:graph:]`, `[:lower:]`, `[:print:]`,
//!   `[:punct:]`, `[:space:]`, `[:upper:]`, `[:xdigit:]`
//! - `\` escapes the next character
//! - Optional case-insensitive matching (`icase`)

/// Options controlling wildmatch behavior.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WildmatchFlags {
    /// `*` and `?` do not match `/`; `**` handles path components specially.
    pub pathname: bool,
    /// Case-insensitive ASCII matching.
    pub icase: bool,
}

/// Returns `true` if `pattern` matches `text` under `flags`.
pub(crate) fn wildmatch(pattern: &[u8], text: &[u8], flags: WildmatchFlags) -> bool {
    // Use an iterative/memoized backtracking matcher to guarantee bounded time
    // (no exponential blowup on adversarial patterns like `*a*a*a*a*b`).
    let m = pattern.len();
    let n = text.len();
    let mut visited = vec![false; (m + 1) * (n + 1)];
    match_rec(pattern, text, 0, 0, flags, &mut visited)
}

fn eq_byte(a: u8, b: u8, icase: bool) -> bool {
    if icase {
        a.to_ascii_lowercase() == b.to_ascii_lowercase()
    } else {
        a == b
    }
}

fn match_rec(
    pat: &[u8],
    txt: &[u8],
    mut pi: usize,
    mut ti: usize,
    flags: WildmatchFlags,
    visited: &mut [bool],
) -> bool {
    let stride = txt.len() + 1;
    let key = pi * stride + ti;
    if visited[key] {
        return false;
    }
    visited[key] = true;

    while pi < pat.len() {
        let p = pat[pi];
        match p {
            b'\\' => {
                pi += 1;
                if pi >= pat.len() {
                    // Trailing lone backslash does not match anything in Git's wildmatch.
                    return false;
                }
                if ti >= txt.len() || !eq_byte(pat[pi], txt[ti], flags.icase) {
                    return false;
                }
                pi += 1;
                ti += 1;
            }
            b'?' => {
                if ti >= txt.len() {
                    return false;
                }
                if flags.pathname && txt[ti] == b'/' {
                    return false;
                }
                pi += 1;
                ti += 1;
            }
            b'*' => {
                // Check for special `**` in pathname mode.
                if flags.pathname && pi + 1 < pat.len() && pat[pi + 1] == b'*' {
                    let prev_ok = pi == 0 || pat[pi - 1] == b'/';
                    let mut star_end = pi + 2;
                    // Only collapse `**` as special when it is a full path segment
                    // (bounded by start or `/` on the left, and end or `/` on the right).
                    let next_is_slash = star_end < pat.len() && pat[star_end] == b'/';
                    let next_is_end = star_end == pat.len();
                    if prev_ok && (next_is_slash || next_is_end) {
                        if next_is_end {
                            // Trailing `/**` or standalone `**` matches everything remaining.
                            return true;
                        }
                        // Pattern has `**/rest`: skip `**/` and match `rest` at `ti`
                        // or after any `/` in `txt[ti..]`.
                        star_end += 1; // skip '/'
                        // Zero directories matched:
                        if match_rec(pat, txt, star_end, ti, flags, visited) {
                            return true;
                        }
                        // One or more directory components matched:
                        let mut k = ti;
                        while k < txt.len() {
                            if txt[k] == b'/'
                                && match_rec(pat, txt, star_end, k + 1, flags, visited)
                            {
                                return true;
                            }
                            k += 1;
                        }
                        return false;
                    }
                }

                // Collapse consecutive `*` (outside the special `**` segment above).
                while pi + 1 < pat.len() && pat[pi + 1] == b'*' {
                    pi += 1;
                }
                pi += 1; // advance past `*`

                // If `*` is at the end of the pattern:
                if pi == pat.len() {
                    if flags.pathname {
                        return !txt[ti..].contains(&b'/');
                    }
                    return true;
                }

                // Try matching 0 or more characters (stopping at `/` if pathname).
                let mut k = ti;
                loop {
                    if match_rec(pat, txt, pi, k, flags, visited) {
                        return true;
                    }
                    if k >= txt.len() {
                        break;
                    }
                    if flags.pathname && txt[k] == b'/' {
                        break;
                    }
                    k += 1;
                }
                return false;
            }
            b'[' => {
                if ti >= txt.len() {
                    return false;
                }
                if flags.pathname && txt[ti] == b'/' {
                    return false;
                }
                match match_bracket(pat, pi, txt[ti], flags.icase) {
                    Some((matched, next_pi)) => {
                        if !matched {
                            return false;
                        }
                        pi = next_pi;
                        ti += 1;
                    }
                    None => {
                        // Unclosed `[` fails to match in Git's wildmatch.
                        return false;
                    }
                }
            }
            _ => {
                if ti >= txt.len() || !eq_byte(p, txt[ti], flags.icase) {
                    return false;
                }
                pi += 1;
                ti += 1;
            }
        }
    }

    ti == txt.len()
}

/// Parses a `[...]` bracket expression starting at `pat[start] == b'['`.
/// Returns `Some((matched, next_index_after_closing_bracket))` or `None` if unclosed.
fn match_bracket(pat: &[u8], start: usize, ch: u8, icase: bool) -> Option<(bool, usize)> {
    let mut i = start + 1;
    if i >= pat.len() {
        return None;
    }

    let negated = if pat[i] == b'!' || pat[i] == b'^' {
        i += 1;
        true
    } else {
        false
    };

    let ch_cmp = if icase { ch.to_ascii_lowercase() } else { ch };
    let mut matched = false;
    let mut first = true;

    while i < pat.len() {
        if pat[i] == b']' && !first {
            return Some((if negated { !matched } else { matched }, i + 1));
        }
        first = false;

        // Check for POSIX character class `[:name:]`.
        if pat[i] == b'[' && i + 1 < pat.len() && pat[i + 1] == b':' {
            if let Some(end_class) = find_posix_class_end(pat, i + 2) {
                let class_name = &pat[i + 2..end_class];
                if match_posix_class(class_name, ch, icase) {
                    matched = true;
                }
                i = end_class + 2; // skip `:]`
                continue;
            }
        }

        // Parse a literal or escaped start char of an item (possibly a range `a-z`).
        let mut c1 = pat[i];
        if c1 == b'\\' {
            i += 1;
            if i >= pat.len() {
                return None;
            }
            c1 = pat[i];
        }
        i += 1;

        // Check for range `c1-c2` (when `-` is not immediately followed by `]`).
        if i + 1 < pat.len() && pat[i] == b'-' && pat[i + 1] != b']' {
            i += 1; // skip '-'
            let mut c2 = pat[i];
            if c2 == b'\\' {
                i += 1;
                if i >= pat.len() {
                    return None;
                }
                c2 = pat[i];
            }
            i += 1;
            let lo = if icase { c1.to_ascii_lowercase() } else { c1 };
            let hi = if icase { c2.to_ascii_lowercase() } else { c2 };
            if ch_cmp >= lo && ch_cmp <= hi {
                matched = true;
            }
        } else {
            let c1_cmp = if icase { c1.to_ascii_lowercase() } else { c1 };
            if ch_cmp == c1_cmp {
                matched = true;
            }
        }
    }

    None // unclosed `[`
}

fn find_posix_class_end(pat: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    while i + 1 < pat.len() {
        if pat[i] == b':' && pat[i + 1] == b']' {
            return Some(i);
        }
        if !pat[i].is_ascii_alphabetic() {
            return None;
        }
        i += 1;
    }
    None
}

fn match_posix_class(name: &[u8], ch: u8, icase: bool) -> bool {
    match name {
        b"alnum" => ch.is_ascii_alphanumeric(),
        b"alpha" => ch.is_ascii_alphabetic(),
        b"blank" => ch == b' ' || ch == b'\t',
        b"cntrl" => ch.is_ascii_control(),
        b"digit" => ch.is_ascii_digit(),
        b"graph" => ch.is_ascii_graphic(),
        b"lower" => {
            if icase {
                ch.is_ascii_alphabetic()
            } else {
                ch.is_ascii_lowercase()
            }
        }
        b"print" => ch.is_ascii_graphic() || ch == b' ',
        b"punct" => ch.is_ascii_punctuation(),
        b"space" => matches!(ch, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c),
        b"upper" => {
            if icase {
                ch.is_ascii_alphabetic()
            } else {
                ch.is_ascii_uppercase()
            }
        }
        b"xdigit" => ch.is_ascii_hexdigit(),
        _ => false,
    }
}

/// Returns `true` if `s` contains any unescaped glob metacharacter (`*`, `?`, `[`).
pub(crate) fn has_glob_meta(s: &[u8]) -> bool {
    let mut i = 0;
    while i < s.len() {
        match s[i] {
            b'\\' => i += 2,
            b'*' | b'?' | b'[' => return true,
            _ => i += 1,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wm(pat: &str, txt: &str, pathname: bool, icase: bool) -> bool {
        wildmatch(
            pat.as_bytes(),
            txt.as_bytes(),
            WildmatchFlags { pathname, icase },
        )
    }

    #[test]
    fn basic_stars_and_questions() {
        assert!(wm("*.rs", "foo.rs", true, false));
        assert!(!wm("*.rs", "a/foo.rs", true, false));
        assert!(wm("*.rs", "a/foo.rs", false, false));
        assert!(wm("a?c", "abc", true, false));
        assert!(!wm("a?c", "a/c", true, false));
        assert!(wm("a?c", "a/c", false, false));
    }

    #[test]
    fn doublestar_semantics() {
        assert!(wm("**/foo", "foo", true, false));
        assert!(wm("**/foo", "a/foo", true, false));
        assert!(wm("**/foo", "a/b/c/foo", true, false));
        assert!(!wm("**/foo", "a/barfoo", true, false));

        assert!(wm("abc/**", "abc/x", true, false));
        assert!(wm("abc/**", "abc/x/y/z", true, false));
        assert!(!wm("abc/**", "abc", true, false));

        assert!(wm("a/**/b", "a/b", true, false));
        assert!(wm("a/**/b", "a/x/b", true, false));
        assert!(wm("a/**/b", "a/x/y/b", true, false));
        assert!(!wm("a/**/b", "ax/b", true, false));
    }

    #[test]
    fn brackets_and_posix_classes() {
        assert!(wm("[a-z]", "m", true, false));
        assert!(!wm("[a-z]", "M", true, false));
        assert!(wm("[a-z]", "M", true, true));
        assert!(wm("[!a-z]", "5", true, false));
        assert!(wm("[^a-z]", "5", true, false));
        assert!(!wm("[!a-z]", "m", true, false));
        assert!(wm("[]a]", "]", true, false));
        assert!(wm("[[:digit:]][[:alpha:]]", "7Z", true, false));
        assert!(!wm("[[:digit:]][[:alpha:]]", "a7", true, false));
        assert!(!wm("[abc", "a", true, false)); // unclosed bracket
    }

    #[test]
    fn escapes_and_case_folding() {
        assert!(wm(r"foo\*bar", "foo*bar", true, false));
        assert!(!wm(r"foo\*bar", "fooxxxbar", true, false));
        assert!(wm("Foo/Bar*.TXT", "foo/bar123.txt", true, true));
        assert!(!wm("Foo/Bar*.TXT", "foo/bar123.txt", true, false));
    }

    #[test]
    fn pathological_pattern_completes_quickly() {
        let pat = "*a*a*a*a*a*a*a*a*a*a*a*a*b";
        let txt = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        assert!(!wm(pat, txt, false, false));
    }
}
