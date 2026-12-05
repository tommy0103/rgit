//! Remotes and refspecs.

use crate::error::{Error, Result};
use crate::url::rewrite_url_with_config;
use rgit_refs_config::{CheckRefFormatOptions, Config, RefName};

/// A parsed refspec (`[+]<src>[:<dst>]` or `^<src>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefSpec {
    /// Force update (`+` prefix).
    pub force: bool,
    /// Source pattern (`refs/heads/*`, a single ref, a 40-hex OID, or empty for delete).
    pub src: String,
    /// Destination pattern (`refs/remotes/origin/*`, a single ref, or empty).
    pub dst: String,
    /// True when the pattern contains a `*`.
    pub wildcard: bool,
    /// True when this is a negative refspec (`^<src>`).
    pub negative: bool,
}

impl RefSpec {
    /// True when this refspec deletes the destination (`:<dst>`).
    pub fn is_delete(&self) -> bool {
        self.src.is_empty() && !self.dst.is_empty()
    }

    /// True when this is a negative (`^`) exclusion refspec.
    pub fn is_negative(&self) -> bool {
        self.negative
    }

    /// True when `refname` matches this refspec's source pattern.
    pub fn matches_src(&self, refname: &str) -> bool {
        if self.src.is_empty() {
            return false;
        }
        if self.wildcard {
            match_wildcard(&self.src, refname).is_some()
        } else {
            self.src == refname
        }
    }

    /// Maps `refname` from source to destination through this refspec,
    /// or `None` when it does not match (or when this refspec is negative, a delete,
    /// or has no destination).
    pub fn map(&self, refname: &str) -> Option<String> {
        if self.negative || self.is_delete() || self.dst.is_empty() {
            return None;
        }
        if self.wildcard {
            let captured = match_wildcard(&self.src, refname)?;
            let (dst_prefix, dst_suffix) = self.dst.split_once('*')?;
            Some(format!("{}{}{}", dst_prefix, captured, dst_suffix))
        } else if self.src == refname {
            Some(self.dst.clone())
        } else {
            None
        }
    }

    /// Reverse-maps a destination refname back to its source refname,
    /// or `None` when it does not match (or when this refspec is negative, a delete,
    /// or has no destination).
    pub fn map_reverse(&self, dst_refname: &str) -> Option<String> {
        if self.negative || self.is_delete() || self.src.is_empty() || self.dst.is_empty() {
            return None;
        }
        if self.wildcard {
            let captured = match_wildcard(&self.dst, dst_refname)?;
            let (src_prefix, src_suffix) = self.src.split_once('*')?;
            Some(format!("{}{}{}", src_prefix, captured, src_suffix))
        } else if self.dst == dst_refname {
            Some(self.src.clone())
        } else {
            None
        }
    }
}

/// Parses a Git refspec string.
///
/// Supports:
/// - Exact refspecs: `refs/heads/main:refs/remotes/origin/main`, `refs/heads/main`, `HEAD`
/// - Forced refspecs: `+refs/heads/main:refs/remotes/origin/main`
/// - Delete refspecs: `:refs/heads/old` (or `+:refs/heads/old`)
/// - Negative refspecs: `^refs/heads/wip`, `^refs/heads/wip/*` (no `+` or `:`)
/// - Wildcard refspecs: `+refs/heads/*:refs/remotes/origin/*`, `refs/heads/feat-*:refs/remotes/origin/feat-*`
///   (at most one `*` per side; when both `src` and `dst` are non-empty, wildcard presence must match)
pub fn parse_refspec(spec: &str) -> Result<RefSpec> {
    if spec.is_empty() {
        return Err(Error::BadRefSpec(spec.to_string()));
    }

    // Negative refspec: `^<pattern>` (cannot have `+` or `:`).
    if let Some(rest) = spec.strip_prefix('^') {
        if rest.is_empty() || rest.starts_with('+') || rest.contains(':') {
            return Err(Error::BadRefSpec(spec.to_string()));
        }
        validate_refspec_pattern(rest, spec, true)?;
        let wildcard = rest.contains('*');
        return Ok(RefSpec {
            force: false,
            src: rest.to_string(),
            dst: String::new(),
            wildcard,
            negative: true,
        });
    }

    let (force, body) = match spec.strip_prefix('+') {
        Some(rest) => (true, rest),
        None => (false, spec),
    };

    if body.is_empty() || body.starts_with('^') {
        return Err(Error::BadRefSpec(spec.to_string()));
    }

    let (src, dst) = match body.split_once(':') {
        Some((s, d)) => (s, d),
        None => (body, ""),
    };

    if src.is_empty() && dst.is_empty() {
        return Err(Error::BadRefSpec(spec.to_string()));
    }

    // Delete refspec: `:<dst>` (wildcards are not allowed on delete).
    if src.is_empty() {
        if dst.contains('*') {
            return Err(Error::BadRefSpec(spec.to_string()));
        }
        validate_refspec_pattern(dst, spec, false)?;
        return Ok(RefSpec {
            force,
            src: String::new(),
            dst: dst.to_string(),
            wildcard: false,
            negative: false,
        });
    }

    // Validate `src`.
    validate_refspec_pattern(src, spec, true)?;
    let src_stars = src.bytes().filter(|&b| b == b'*').count();
    if src_stars > 1 {
        return Err(Error::BadRefSpec(spec.to_string()));
    }

    if dst.is_empty() {
        return Ok(RefSpec {
            force,
            src: src.to_string(),
            dst: String::new(),
            wildcard: src_stars == 1,
            negative: false,
        });
    }

    // Both `src` and `dst` are non-empty: validate `dst` and ensure wildcard parity.
    validate_refspec_pattern(dst, spec, true)?;
    let dst_stars = dst.bytes().filter(|&b| b == b'*').count();
    if dst_stars > 1 || src_stars != dst_stars {
        return Err(Error::BadRefSpec(spec.to_string()));
    }

    Ok(RefSpec {
        force,
        src: src.to_string(),
        dst: dst.to_string(),
        wildcard: src_stars == 1,
        negative: false,
    })
}

/// True when any negative refspec in `specs` matches `refname`.
pub fn is_excluded_by_negative(specs: &[RefSpec], refname: &str) -> bool {
    specs
        .iter()
        .any(|s| s.negative && s.matches_src(refname))
}

/// Maps a single source ref through a slice of refspecs (honouring negative exclusions).
///
/// Returns `Some((dst, force))` for the first matching positive refspec with a destination,
/// or `None` if excluded by any negative refspec or unmatched.
pub fn map_ref_with_specs(specs: &[RefSpec], refname: &str) -> Option<(String, bool)> {
    if is_excluded_by_negative(specs, refname) {
        return None;
    }
    for spec in specs {
        if spec.negative || spec.is_delete() {
            continue;
        }
        if let Some(dst) = spec.map(refname) {
            return Some((dst, spec.force));
        }
    }
    None
}

/// Resolves a list of source refnames against a sequence of positive and negative refspecs.
///
/// Returns `(src, dst, force)` triples in refspec order, skipping any source ref matched by
/// a negative (`^`) refspec. Duplicate `(src, dst)` pairs are merged (ORing `force`).
pub fn resolve_refspecs(specs: &[RefSpec], src_refs: &[&str]) -> Vec<(String, String, bool)> {
    let mut out: Vec<(String, String, bool)> = Vec::new();
    for spec in specs {
        if spec.negative || spec.is_delete() || spec.dst.is_empty() {
            continue;
        }
        for &src in src_refs {
            if is_excluded_by_negative(specs, src) {
                continue;
            }
            if let Some(dst) = spec.map(src) {
                if let Some(existing) = out.iter_mut().find(|(s, d, _)| s == src && d == &dst) {
                    existing.2 |= spec.force;
                } else {
                    out.push((src.to_string(), dst, spec.force));
                }
            }
        }
    }
    out
}

fn validate_refspec_pattern(part: &str, full_spec: &str, allow_wildcard: bool) -> Result<()> {
    // Allow full 40-hex OIDs verbatim on source (they also pass check_format with allow_onelevel,
    // except this documents the intent explicitly).
    if part.len() == 40 && part.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Ok(());
    }
    let opts = CheckRefFormatOptions {
        allow_onelevel: true,
        refspec_pattern: allow_wildcard,
        normalize: false,
    };
    RefName::check_format(part, opts).map_err(|_| Error::BadRefSpec(full_spec.to_string()))?;
    Ok(())
}

fn match_wildcard<'a>(pattern: &str, refname: &'a str) -> Option<&'a str> {
    let (prefix, suffix) = pattern.split_once('*')?;
    if refname.len() < prefix.len() + suffix.len() {
        return None;
    }
    if !refname.starts_with(prefix) || !refname.ends_with(suffix) {
        return None;
    }
    let captured = &refname[prefix.len()..refname.len() - suffix.len()];
    // Guard against matching an empty path segment between slashes or trailing slash
    // (e.g. `refs/heads/*` vs `refs/heads/`, or `refs/*/bar` vs `refs//bar`).
    if captured.is_empty() && prefix.ends_with('/') && (suffix.is_empty() || suffix.starts_with('/'))
    {
        return None;
    }
    Some(captured)
}

/// A configured remote.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Remote {
    /// Remote name (`origin`).
    pub name: String,
    /// Fetch URL.
    pub url: Option<String>,
    /// Push URL (defaults to `url`).
    pub push_url: Option<String>,
    /// Fetch refspecs, in order.
    pub fetch: Vec<String>,
    /// Push refspecs, in order.
    pub push: Vec<String>,
    /// Mirror mode (`remote.<name>.mirror`).
    pub mirror: bool,
    /// Tag following behaviour (`--tags` / `remote.<name>.tagOpt`).
    pub tag_opt: Option<String>,
    /// Prune on fetch.
    pub prune: bool,
}

impl Remote {
    /// Reads `remote.<name>.*` from a configuration view.
    ///
    /// Returns `Ok(None)` when no `remote.<name>.*` keys exist in `config`.
    pub fn from_config(config: &Config, name: &str) -> Result<Option<Remote>> {
        let prefix = format!("remote.{}.", name);
        let mut found = false;
        let mut fetch = Vec::new();
        let mut push = Vec::new();

        for (_scope, key, val_opt) in config.entries() {
            let Some(var) = key.strip_prefix(&prefix) else {
                continue;
            };
            // Ensure `var` is a direct variable on `remote.<name>`, not a nested subsection
            // (e.g. `remote.foo.bar.url` when looking up `foo`).
            if var.contains('.') {
                continue;
            }
            found = true;
            match var {
                "fetch" => {
                    if let Some(v) = val_opt.as_deref() {
                        if v.is_empty() {
                            fetch.clear();
                        } else {
                            fetch.push(v.to_string());
                        }
                    }
                }
                "push" => {
                    if let Some(v) = val_opt.as_deref() {
                        if v.is_empty() {
                            push.clear();
                        } else {
                            push.push(v.to_string());
                        }
                    }
                }
                _ => {}
            }
        }

        if !found {
            return Ok(None);
        }

        let url = config.get(&format!("remote.{}.url", name));
        let push_url = config.get(&format!("remote.{}.pushurl", name));
        let tag_opt = config.get(&format!("remote.{}.tagopt", name));
        let mirror = match config.get_bool(&format!("remote.{}.mirror", name)) {
            Some(res) => res?,
            None => false,
        };
        let prune = match config.get_bool(&format!("remote.{}.prune", name)) {
            Some(res) => res?,
            None => false,
        };

        Ok(Some(Remote {
            name: name.to_string(),
            url,
            push_url,
            fetch,
            push,
            mirror,
            tag_opt,
            prune,
        }))
    }

    /// Lists every configured remote in `config` (in first-seen order).
    pub fn list_all(config: &Config) -> Result<Vec<Remote>> {
        let mut out = Vec::new();
        for name in config.subsections("remote") {
            if let Some(remote) = Remote::from_config(config, &name)? {
                out.push(remote);
            }
        }
        Ok(out)
    }

    /// Effective fetch URL after applying `url.<base>.insteadOf` config rewrites.
    pub fn effective_fetch_url(&self, config: &Config) -> Option<String> {
        self.url
            .as_deref()
            .map(|u| rewrite_url_with_config(u, config, false))
    }

    /// Effective push URL: when explicit `pushurl` is configured, rewrites it with
    /// `url.<base>.insteadOf` only (matching Git's `remote.c`); otherwise rewrites `url`
    /// with `url.<base>.pushInsteadOf` (falling back to `insteadOf`).
    pub fn effective_push_url(&self, config: &Config) -> Option<String> {
        if let Some(pu) = &self.push_url {
            return Some(rewrite_url_with_config(pu, config, false));
        }
        self.url
            .as_deref()
            .map(|u| rewrite_url_with_config(u, config, true))
    }

    /// Effective fetch refspecs.
    pub fn fetch_specs(&self) -> Result<Vec<RefSpec>> {
        let mut out = Vec::new();
        for s in &self.fetch {
            out.push(parse_refspec(s)?);
        }
        Ok(out)
    }

    /// Effective push refspecs (falls back to fetch refspecs).
    pub fn push_specs(&self) -> Result<Vec<RefSpec>> {
        let source = if self.push.is_empty() {
            &self.fetch
        } else {
            &self.push
        };
        let mut out = Vec::new();
        for s in source {
            out.push(parse_refspec(s)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_exact_force_delete_negative_refspecs() {
        let r = parse_refspec("refs/heads/main:refs/remotes/origin/main").unwrap();
        assert!(!r.force);
        assert!(!r.wildcard);
        assert!(!r.negative);
        assert!(!r.is_delete());
        assert!(r.matches_src("refs/heads/main"));
        assert!(!r.matches_src("refs/heads/dev"));
        assert_eq!(
            r.map("refs/heads/main").as_deref(),
            Some("refs/remotes/origin/main")
        );
        assert_eq!(r.map("refs/heads/dev"), None);
        assert_eq!(
            r.map_reverse("refs/remotes/origin/main").as_deref(),
            Some("refs/heads/main")
        );
        assert_eq!(r.map_reverse("refs/remotes/origin/dev"), None);

        let f = parse_refspec("+refs/heads/main:refs/heads/main").unwrap();
        assert!(f.force);
        assert!(!f.wildcard);

        let d = parse_refspec(":refs/heads/obsolete").unwrap();
        assert!(d.is_delete());
        assert!(!d.negative);
        assert!(!d.matches_src("refs/heads/obsolete"));
        assert_eq!(d.map("refs/heads/obsolete"), None);
        assert_eq!(d.map_reverse("refs/heads/obsolete"), None);

        let n = parse_refspec("^refs/heads/wip/*").unwrap();
        assert!(n.negative);
        assert!(n.wildcard);
        assert!(!n.force);
        assert!(!n.is_delete());
        assert!(n.matches_src("refs/heads/wip/foo"));
        assert!(!n.matches_src("refs/heads/main"));
        assert_eq!(n.map("refs/heads/wip/foo"), None);

        // One-sided refspec (src only, e.g. `HEAD` or 40-hex OID)
        let h = parse_refspec("HEAD").unwrap();
        assert_eq!(h.src, "HEAD");
        assert_eq!(h.dst, "");
        assert!(h.matches_src("HEAD"));
        assert_eq!(h.map("HEAD"), None);

        let oid = "0123456789abcdef0123456789abcdef01234567";
        let o = parse_refspec(&format!("{}:refs/heads/pinned", oid)).unwrap();
        assert_eq!(o.map(oid).as_deref(), Some("refs/heads/pinned"));
        assert_eq!(o.map_reverse("refs/heads/pinned").as_deref(), Some(oid));
    }

    #[test]
    fn wildcard_mapping_and_reverse() {
        let w = parse_refspec("+refs/heads/*:refs/remotes/origin/*").unwrap();
        assert!(w.force);
        assert!(w.wildcard);
        assert!(w.matches_src("refs/heads/main"));
        assert!(w.matches_src("refs/heads/topic/sub"));
        assert!(!w.matches_src("refs/tags/v1"));
        assert!(!w.matches_src("refs/heads/"));
        assert_eq!(
            w.map("refs/heads/topic/sub").as_deref(),
            Some("refs/remotes/origin/topic/sub")
        );
        assert_eq!(
            w.map_reverse("refs/remotes/origin/topic/sub").as_deref(),
            Some("refs/heads/topic/sub")
        );

        // Partial-component glob
        let g = parse_refspec("refs/heads/release-*:refs/remotes/up/rel-*").unwrap();
        assert_eq!(
            g.map("refs/heads/release-2.0").as_deref(),
            Some("refs/remotes/up/rel-2.0")
        );
        assert_eq!(
            g.map("refs/heads/release-").as_deref(),
            Some("refs/remotes/up/rel-")
        );
        assert_eq!(
            g.map_reverse("refs/remotes/up/rel-2.0").as_deref(),
            Some("refs/heads/release-2.0")
        );

        // Mid-path wildcard must not match empty component (`refs//bar`)
        let mid = parse_refspec("refs/*/bar:refs/remotes/up/*/bar").unwrap();
        assert_eq!(
            mid.map("refs/heads/bar").as_deref(),
            Some("refs/remotes/up/heads/bar")
        );
        assert_eq!(mid.map("refs//bar"), None);
    }

    #[test]
    fn rejects_invalid_refspecs() {
        let bad = [
            "",
            "+",
            ":",
            "+:",
            "^",
            "^+refs/heads/main",
            "+^refs/heads/main",
            "^refs/heads/a:refs/heads/b",
            ":refs/heads/*",
            // Mismatched wildcards
            "refs/heads/*:refs/remotes/origin/main",
            "refs/heads/main:refs/remotes/origin/*",
            // Multiple wildcards on one side
            "refs/*/heads/*:refs/*/remotes/*",
            // Invalid refnames
            "refs/heads/a..b:refs/heads/c",
            "refs/heads/a@{1}:refs/heads/c",
            "refs/heads/a b:refs/heads/c",
            "refs/heads//a:refs/heads/c",
            "/refs/heads/a:refs/heads/c",
            "refs/heads/a/:refs/heads/c",
            "refs/heads/a.lock:refs/heads/c",
            "refs/heads/a:refs/heads/b:refs/heads/c",
            "refs/heads/a\x01b",
        ];
        for s in bad {
            assert!(
                parse_refspec(s).is_err(),
                "expected '{}' to be rejected as invalid refspec",
                s
            );
        }
    }

    #[test]
    fn multi_refspec_resolution_with_negative_exclusions() {
        let specs: Vec<RefSpec> = [
            "+refs/heads/*:refs/remotes/origin/*",
            "^refs/heads/wip/*",
            "^refs/heads/secret",
            "refs/tags/v*:refs/tags/v*",
        ]
        .iter()
        .map(|s| parse_refspec(s).unwrap())
        .collect();

        let remote_refs = [
            "refs/heads/main",
            "refs/heads/wip/a",
            "refs/heads/secret",
            "refs/heads/dev",
            "refs/tags/v1.0",
            "refs/tags/other",
        ];

        let resolved = resolve_refspecs(&specs, &remote_refs);
        assert_eq!(
            resolved,
            vec![
                (
                    "refs/heads/main".into(),
                    "refs/remotes/origin/main".into(),
                    true
                ),
                (
                    "refs/heads/dev".into(),
                    "refs/remotes/origin/dev".into(),
                    true
                ),
                ("refs/tags/v1.0".into(), "refs/tags/v1.0".into(), false),
            ]
        );

        assert!(is_excluded_by_negative(&specs, "refs/heads/wip/x"));
        assert!(!is_excluded_by_negative(&specs, "refs/heads/main"));
        assert_eq!(
            map_ref_with_specs(&specs, "refs/heads/main"),
            Some(("refs/remotes/origin/main".into(), true))
        );
        assert_eq!(map_ref_with_specs(&specs, "refs/heads/wip/x"), None);
    }

    #[test]
    fn remote_from_config_and_list_all() {
        let cfg = Config::parse(
            r#"
[remote "origin"]
    url = https://github.com/org/repo.git
    fetch = +refs/heads/*:refs/remotes/origin/*
    fetch = ^refs/heads/private/*
    prune = true
    tagOpt = --no-tags
[remote "upstream"]
    url = gh:up/repo.git
    pushurl = ssh://git@github.com/up/repo.git
    fetch = +refs/heads/main:refs/remotes/upstream/main
    push = refs/heads/main:refs/heads/main
    mirror = false
[remote "origin.extra"]
    url = /tmp/extra.git
[url "https://github.com/"]
    insteadOf = gh:
"#,
        )
        .unwrap();

        assert_eq!(Remote::from_config(&cfg, "nonexistent").unwrap(), None);

        let origin = Remote::from_config(&cfg, "origin").unwrap().unwrap();
        assert_eq!(origin.name, "origin");
        assert_eq!(
            origin.url.as_deref(),
            Some("https://github.com/org/repo.git")
        );
        assert_eq!(origin.push_url, None);
        assert_eq!(
            origin.fetch,
            vec![
                "+refs/heads/*:refs/remotes/origin/*",
                "^refs/heads/private/*"
            ]
        );
        assert!(origin.prune);
        assert!(!origin.mirror);
        assert_eq!(origin.tag_opt.as_deref(), Some("--no-tags"));
        assert_eq!(origin.fetch_specs().unwrap().len(), 2);

        let upstream = Remote::from_config(&cfg, "upstream").unwrap().unwrap();
        assert_eq!(
            upstream.effective_fetch_url(&cfg).as_deref(),
            Some("https://github.com/up/repo.git")
        );
        assert_eq!(
            upstream.effective_push_url(&cfg).as_deref(),
            Some("ssh://git@github.com/up/repo.git")
        );
        assert_eq!(upstream.push_specs().unwrap().len(), 1);

        let all = Remote::list_all(&cfg).unwrap();
        let names: Vec<&str> = all.iter().map(|r| r.name.as_str()).collect();
        assert_eq!(names, vec!["origin", "upstream", "origin.extra"]);
    }

    #[test]
    fn explicit_pushurl_applies_instead_of_not_push_instead_of() {
        let cfg = Config::parse(
            r#"
[remote "origin"]
    url = https://example.com/repo.git
    pushurl = gh:org/repo.git
[url "https://github.com/"]
    insteadOf = gh:
[url "ssh://git@github.com/"]
    pushInsteadOf = gh:
"#,
        )
        .unwrap();
        let origin = Remote::from_config(&cfg, "origin").unwrap().unwrap();
        assert_eq!(
            origin.effective_push_url(&cfg).as_deref(),
            Some("https://github.com/org/repo.git")
        );
    }

    #[test]
    fn empty_fetch_config_resets_previous_specs() {
        let cfg = Config::parse(
            r#"
[remote "origin"]
    url = /tmp/repo.git
    fetch = +refs/heads/*:refs/remotes/origin/*
    fetch =
    fetch = +refs/heads/main:refs/remotes/origin/main
"#,
        )
        .unwrap();
        let origin = Remote::from_config(&cfg, "origin").unwrap().unwrap();
        assert_eq!(
            origin.fetch,
            vec!["+refs/heads/main:refs/remotes/origin/main"]
        );
    }
}
