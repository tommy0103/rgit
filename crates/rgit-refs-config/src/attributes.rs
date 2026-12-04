//! `.gitattributes` lookup (used for `diff`/`merge` drivers, `text`, `eol`, `filter`,
//! `binary` macro, and custom `[attr]` macros).
//!
//! Implements upstream Git's `gitattributes(5)` semantics:
//! - Patterns use the same wildmatch rules as `.gitignore`, EXCEPT:
//!   - Negative patterns (`!pattern`) are NOT allowed (ignored as invalid).
//!   - Directory-only patterns (trailing `/`) do not match files.
//!   - Patterns containing `/` match relative to the layer's `base`; patterns without `/`
//!     match the basename.
//!   - Quoted patterns (`"pattern with spaces"`) are supported with C-style escapes.
//! - Built-in macro `binary` expands to `-diff -merge -text`.
//! - Custom `[attr]name attr1 -attr2 ...` macro definitions (in root/info/global layers)
//!   expand recursively in order.
//! - Precedence: later (deeper) layers win over earlier (shallower) layers; within a layer
//!   later lines win over earlier lines; within a line later tokens win over earlier tokens.

use crate::config::Config;
use crate::error::Result;
use crate::ignore::{normalize_base, strip_base_prefix, trim_slashes};
use crate::repo::RepoPaths;
use crate::wildmatch::{has_glob_meta, wildmatch, WildmatchFlags};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

/// Value of a single attribute for a path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttributeValue {
    /// `attr` — set.
    Set,
    /// `-attr` — explicitly unset.
    Unset,
    /// `attr=value` — string value.
    Value(String),
    /// `!attr` — unspecified (overrides outer rules).
    Unspecified,
}

#[derive(Clone, Debug)]
struct AttrAssignment {
    name: String,
    value: AttributeValue,
}

#[derive(Clone, Debug)]
struct AttrRule {
    pattern: Vec<u8>,
    anchored: bool,
    is_literal: bool,
    assignments: Vec<AttrAssignment>,
}

#[derive(Clone, Debug)]
struct AttrLayer {
    base_prefix: Vec<u8>,
    rules: Vec<AttrRule>,
    macros: Vec<(String, Vec<AttrAssignment>)>,
}

/// An ordered stack of attribute files, each anchored at its own base directory.
#[derive(Clone, Debug, Default)]
pub struct AttributeStack {
    layers: Vec<AttrLayer>,
}

impl AttributeStack {
    /// An empty stack.
    pub fn new() -> Self {
        AttributeStack { layers: Vec::new() }
    }

    /// Loads global (`core.attributesFile` / XDG default) and repository-level
    /// `<common_dir>/info/attributes` files (lowest precedence first).
    ///
    /// Note: in Git, `<common_dir>/info/attributes` actually has HIGHEST precedence (above
    /// worktree `.gitattributes`), while `core.attributesFile` has LOWEST precedence (below
    /// root `.gitattributes`). Callers loading worktree `.gitattributes` can call
    /// [`AttributeStack::load_global`] -> add `.gitattributes` layers -> [`AttributeStack::add_info_attributes`].
    pub fn load_global(&mut self, config: &Config) -> Result<()> {
        let global_path = if let Some(p) = config.get_path("core.attributesfile") {
            if p.as_os_str().is_empty() {
                None
            } else {
                Some(p)
            }
        } else {
            default_xdg_attributes_path()
        };
        if let Some(p) = global_path {
            if p.is_file() {
                self.add_file(Path::new(""), &p)?;
            }
        }
        Ok(())
    }

    /// Appends `<common_dir>/info/attributes` (highest precedence in upstream Git).
    pub fn add_info_attributes(&mut self, repo: &RepoPaths) -> Result<()> {
        let info = repo.common_dir().join("info/attributes");
        if info.is_file() {
            self.add_file(Path::new(""), &info)?;
        }
        Ok(())
    }

    /// Appends the rules of one attributes file whose patterns are relative to `base`.
    pub fn add_file(&mut self, base: &Path, path: &Path) -> Result<()> {
        let bytes = fs::read(path)?;
        let text = String::from_utf8_lossy(&bytes);
        self.add_rules(base, &text);
        Ok(())
    }

    /// Appends raw attributes text anchored at `base`.
    pub fn add_rules(&mut self, base: &Path, text: &str) {
        let base_prefix = normalize_base(base);
        let allow_macros = base_prefix.is_empty();
        let (rules, macros) = parse_attr_text(text, allow_macros);
        self.layers.push(AttrLayer {
            base_prefix,
            rules,
            macros,
        });
    }

    /// Number of layers currently loaded.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// True when no layer is loaded.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Resolves one attribute for a repository-relative path.
    pub fn get(&self, rel_path: &[u8], name: &str) -> AttributeValue {
        let resolved = self.resolve_map(rel_path);
        resolved
            .get(name)
            .cloned()
            .unwrap_or(AttributeValue::Unspecified)
    }

    /// Resolves every attribute mentioned by any layer for a path, sorted by attribute name.
    pub fn all(&self, rel_path: &[u8]) -> Vec<(String, AttributeValue)> {
        self.resolve_map(rel_path).into_iter().collect()
    }

    fn resolve_map(&self, rel_path: &[u8]) -> BTreeMap<String, AttributeValue> {
        let path = trim_slashes(rel_path);
        if path.is_empty() {
            return BTreeMap::new();
        }

        // Collect built-in + custom macros across layers (later definitions override earlier).
        let mut macros: HashMap<String, Vec<AttrAssignment>> = HashMap::new();
        macros.insert(
            "binary".to_string(),
            vec![
                AttrAssignment {
                    name: "diff".into(),
                    value: AttributeValue::Unset,
                },
                AttrAssignment {
                    name: "merge".into(),
                    value: AttributeValue::Unset,
                },
                AttrAssignment {
                    name: "text".into(),
                    value: AttributeValue::Unset,
                },
            ],
        );
        for layer in &self.layers {
            for (mname, mbody) in &layer.macros {
                macros.insert(mname.clone(), mbody.clone());
            }
        }

        // Apply layers from lowest precedence to highest, rules from first to last.
        let mut out: BTreeMap<String, AttributeValue> = BTreeMap::new();
        for layer in &self.layers {
            let Some(sub_path) = strip_base_prefix(path, &layer.base_prefix, false) else {
                continue;
            };
            let basename = match sub_path.iter().rposition(|&b| b == b'/') {
                Some(idx) => &sub_path[idx + 1..],
                None => sub_path,
            };
            for rule in &layer.rules {
                if attr_rule_matches(rule, sub_path, basename) {
                    apply_assignments(&rule.assignments, &macros, &mut out, 0);
                }
            }
        }
        out
    }
}

fn default_xdg_attributes_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join("git/attributes"));
        }
    }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".config/git/attributes"))
}

fn apply_assignments(
    assignments: &[AttrAssignment],
    macros: &HashMap<String, Vec<AttrAssignment>>,
    out: &mut BTreeMap<String, AttributeValue>,
    depth: usize,
) {
    if depth > 16 {
        return;
    }
    for assign in assignments {
        out.insert(assign.name.clone(), assign.value.clone());
        // In upstream Git (`git check-attr`), only a set macro (`macro`) expands its body;
        // `-macro` and `!macro` only affect the macro attribute itself without modifying
        // or overwriting the expanded attributes.
        if assign.value == AttributeValue::Set {
            if let Some(expansion) = macros.get(&assign.name) {
                apply_assignments(expansion, macros, out, depth + 1);
            }
        }
    }
}

fn parse_attr_text(
    text: &str,
    allow_macros: bool,
) -> (Vec<AttrRule>, Vec<(String, Vec<AttrAssignment>)>) {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut rules = Vec::new();
    let mut macros = Vec::new();

    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trimmed = line.trim_start_matches(|c| c == ' ' || c == '\t');
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        // Macro definition: `[attr]name attr1 -attr2 ...`
        if let Some(rest) = trimmed.strip_prefix("[attr]") {
            if !allow_macros {
                continue;
            }
            let mut parts = rest.split_ascii_whitespace();
            let Some(mname) = parts.next() else {
                continue;
            };
            if !is_valid_attr_name(mname) {
                continue;
            }
            let assignments: Vec<AttrAssignment> =
                parts.filter_map(parse_attr_token).collect();
            if !assignments.is_empty() {
                macros.push((mname.to_string(), assignments));
            }
            continue;
        }

        let Some((pat_bytes, rest)) = parse_attr_pattern(trimmed) else {
            continue;
        };
        if pat_bytes.is_empty() || pat_bytes[0] == b'!' || pat_bytes.ends_with(b"/") {
            // Negative patterns and trailing-slash dir patterns are disallowed in gitattributes.
            continue;
        }

        let assignments: Vec<AttrAssignment> = rest
            .split_ascii_whitespace()
            .filter_map(parse_attr_token)
            .collect();
        if assignments.is_empty() {
            continue;
        }

        let mut slice = pat_bytes.as_slice();
        let anchored = slice.contains(&b'/');
        if slice.starts_with(b"/") {
            slice = &slice[1..];
        }
        if slice.is_empty() {
            continue;
        }
        let is_literal = !has_glob_meta(slice) && !slice.contains(&b'\\');

        rules.push(AttrRule {
            pattern: slice.to_vec(),
            anchored,
            is_literal,
            assignments,
        });
    }

    (rules, macros)
}

/// Parses the pattern token at the start of an attribute line (supports `"quoted"` patterns).
fn parse_attr_pattern(line: &str) -> Option<(Vec<u8>, &str)> {
    if let Some(after_quote) = line.strip_prefix('"') {
        let bytes = after_quote.as_bytes();
        let mut pat = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'"' => {
                    return Some((pat, &after_quote[i + 1..]));
                }
                b'\\' if i + 1 < bytes.len() => {
                    i += 1;
                    let c = match bytes[i] {
                        b'n' => b'\n',
                        b't' => b'\t',
                        b'r' => b'\r',
                        b'\\' => b'\\',
                        b'"' => b'"',
                        other => other,
                    };
                    pat.push(c);
                    i += 1;
                }
                b => {
                    pat.push(b);
                    i += 1;
                }
            }
        }
        None // unclosed quote
    } else {
        let split_at = line
            .find(|c: char| c == ' ' || c == '\t')
            .unwrap_or(line.len());
        Some((line[..split_at].as_bytes().to_vec(), &line[split_at..]))
    }
}

fn parse_attr_token(tok: &str) -> Option<AttrAssignment> {
    if let Some(name) = tok.strip_prefix('!') {
        if is_valid_attr_name(name) {
            return Some(AttrAssignment {
                name: name.to_string(),
                value: AttributeValue::Unspecified,
            });
        }
        return None;
    }
    if let Some(name) = tok.strip_prefix('-') {
        if is_valid_attr_name(name) {
            return Some(AttrAssignment {
                name: name.to_string(),
                value: AttributeValue::Unset,
            });
        }
        return None;
    }
    if let Some(eq) = tok.find('=') {
        let name = &tok[..eq];
        let val = &tok[eq + 1..];
        if is_valid_attr_name(name) {
            return Some(AttrAssignment {
                name: name.to_string(),
                value: AttributeValue::Value(val.to_string()),
            });
        }
        return None;
    }
    if is_valid_attr_name(tok) {
        return Some(AttrAssignment {
            name: tok.to_string(),
            value: AttributeValue::Set,
        });
    }
    None
}

fn is_valid_attr_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes[0] == b'-' {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn attr_rule_matches(rule: &AttrRule, sub_path: &[u8], basename: &[u8]) -> bool {
    let target = if rule.anchored { sub_path } else { basename };
    if rule.is_literal {
        return rule.pattern.as_slice() == target;
    }
    wildmatch(
        &rule.pattern,
        target,
        WildmatchFlags {
            pathname: true,
            icase: false,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_stack_is_unspecified() {
        let s = AttributeStack::new();
        assert!(s.is_empty());
        assert_eq!(s.get(b"a.txt", "text"), AttributeValue::Unspecified);
        assert!(s.all(b"a.txt").is_empty());
    }

    #[test]
    fn set_unset_value_unspecified_and_macros() {
        let mut s = AttributeStack::new();
        s.add_rules(
            Path::new(""),
            "\
[attr]rustsrc text eol=lf diff=rust
*.rs rustsrc
*.png binary
special.png !text merge
\"file with spaces.txt\" custom=yes
",
        );

        assert_eq!(s.get(b"src/lib.rs", "text"), AttributeValue::Set);
        assert_eq!(
            s.get(b"src/lib.rs", "eol"),
            AttributeValue::Value("lf".into())
        );
        assert_eq!(
            s.get(b"src/lib.rs", "diff"),
            AttributeValue::Value("rust".into())
        );

        assert_eq!(s.get(b"logo.png", "binary"), AttributeValue::Set);
        assert_eq!(s.get(b"logo.png", "diff"), AttributeValue::Unset);
        assert_eq!(s.get(b"logo.png", "merge"), AttributeValue::Unset);
        assert_eq!(s.get(b"logo.png", "text"), AttributeValue::Unset);

        assert_eq!(s.get(b"special.png", "text"), AttributeValue::Unspecified);
        assert_eq!(s.get(b"special.png", "merge"), AttributeValue::Set);
        assert_eq!(s.get(b"special.png", "diff"), AttributeValue::Unset);

        assert_eq!(
            s.get(b"file with spaces.txt", "custom"),
            AttributeValue::Value("yes".into())
        );
    }

    #[test]
    fn deeper_layer_overrides_shallower() {
        let mut s = AttributeStack::new();
        s.add_rules(Path::new(""), "*.txt text eol=lf\n");
        s.add_rules(Path::new("win"), "*.txt eol=crlf\n");

        assert_eq!(
            s.get(b"README.txt", "eol"),
            AttributeValue::Value("lf".into())
        );
        assert_eq!(
            s.get(b"win/README.txt", "eol"),
            AttributeValue::Value("crlf".into())
        );
        assert_eq!(s.get(b"win/README.txt", "text"), AttributeValue::Set);
    }

    #[test]
    fn unset_and_unspecified_macro_do_not_expand_or_overwrite() {
        let mut s = AttributeStack::new();
        s.add_rules(
            Path::new(""),
            "\
[attr]m1 a -b c=1
*.b -binary
*.e text diff merge
*.e -binary
*.f text diff merge
*.f !binary
*.y -m1
*.z !m1
*.w a=2 b c=3
*.w -m1
*.v a=2 b c=3
*.v !m1
",
        );

        // -binary only unsets `binary`; it does NOT set diff/merge/text.
        assert_eq!(s.get(b"x.b", "binary"), AttributeValue::Unset);
        assert_eq!(s.get(b"x.b", "diff"), AttributeValue::Unspecified);
        assert_eq!(s.get(b"x.b", "merge"), AttributeValue::Unspecified);
        assert_eq!(s.get(b"x.b", "text"), AttributeValue::Unspecified);

        // -binary / !binary do NOT overwrite already-set diff/merge/text.
        assert_eq!(s.get(b"x.e", "binary"), AttributeValue::Unset);
        assert_eq!(s.get(b"x.e", "diff"), AttributeValue::Set);
        assert_eq!(s.get(b"x.e", "merge"), AttributeValue::Set);
        assert_eq!(s.get(b"x.e", "text"), AttributeValue::Set);

        assert_eq!(s.get(b"x.f", "binary"), AttributeValue::Unspecified);
        assert_eq!(s.get(b"x.f", "diff"), AttributeValue::Set);
        assert_eq!(s.get(b"x.f", "merge"), AttributeValue::Set);
        assert_eq!(s.get(b"x.f", "text"), AttributeValue::Set);

        // Custom macros follow the exact same rule.
        assert_eq!(s.get(b"x.y", "m1"), AttributeValue::Unset);
        assert_eq!(s.get(b"x.y", "a"), AttributeValue::Unspecified);
        assert_eq!(s.get(b"x.y", "b"), AttributeValue::Unspecified);
        assert_eq!(s.get(b"x.y", "c"), AttributeValue::Unspecified);

        assert_eq!(s.get(b"x.z", "m1"), AttributeValue::Unspecified);
        assert_eq!(s.get(b"x.z", "a"), AttributeValue::Unspecified);

        assert_eq!(s.get(b"x.w", "m1"), AttributeValue::Unset);
        assert_eq!(s.get(b"x.w", "a"), AttributeValue::Value("2".into()));
        assert_eq!(s.get(b"x.w", "b"), AttributeValue::Set);
        assert_eq!(s.get(b"x.w", "c"), AttributeValue::Value("3".into()));

        assert_eq!(s.get(b"x.v", "m1"), AttributeValue::Unspecified);
        assert_eq!(s.get(b"x.v", "a"), AttributeValue::Value("2".into()));
        assert_eq!(s.get(b"x.v", "b"), AttributeValue::Set);
        assert_eq!(s.get(b"x.v", "c"), AttributeValue::Value("3".into()));
    }
}
