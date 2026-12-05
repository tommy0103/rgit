//! Remote URL parsing, HTTP URL breakdown, default clone directory extraction,
//! and `url.<base>.insteadOf` / `pushInsteadOf` config rewriting.

use crate::error::{Error, Result};
use rgit_refs_config::Config;

/// A parsed remote URL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Url {
    /// A local filesystem path or a bare repository path.
    Local {
        /// Absolute or relative path.
        path: String,
    },
    /// `file:///path`
    File {
        /// Path component.
        path: String,
    },
    /// `http://` or `https://`
    Http {
        /// Full URL text.
        url: String,
    },
    /// `ssh://[user@]host[:port]/path`
    Ssh {
        /// Optional user.
        user: Option<String>,
        /// Host name (IPv6 addresses are stored without surrounding brackets).
        host: String,
        /// Optional port.
        port: Option<u16>,
        /// Path on the remote.
        path: String,
    },
    /// SCP-style `[user@]host:path`
    Scp {
        /// Optional user.
        user: Option<String>,
        /// Host name (IPv6 addresses are stored without surrounding brackets).
        host: String,
        /// Path on the remote (may be relative).
        path: String,
    },
}

/// Parsed components of an `http://` or `https://` URL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpUrlParts {
    /// Normalized lowercase scheme (`"http"` or `"https"`).
    pub scheme: String,
    /// Optional username from `user[:pass]@`.
    pub user: Option<String>,
    /// Optional password from `user:pass@`.
    pub password: Option<String>,
    /// Hostname or IPv6 literal (without surrounding `[` `]`).
    pub host: String,
    /// Effective TCP port (80 for `http`, 443 for `https`, or explicit port).
    pub port: u16,
    /// Explicitly specified port, if present in the URL.
    pub explicit_port: Option<u16>,
    /// Request path (always starts with `/`, defaults to `"/"`).
    pub path: String,
    /// Optional query string (without the leading `?`).
    pub query: Option<String>,
}

impl HttpUrlParts {
    /// Parses an `http://` or `https://` URL into its structured components.
    pub fn parse(url: &str) -> Result<Self> {
        if has_control_chars(url) || url.chars().any(|c| c.is_ascii_whitespace()) {
            return Err(Error::BadUrl(format!(
                "invalid whitespace or control character in URL: {}",
                url
            )));
        }

        let Some((scheme_raw, rest)) = url.split_once("://") else {
            return Err(Error::BadUrl(format!("missing scheme in HTTP URL: {}", url)));
        };
        let scheme = scheme_raw.to_ascii_lowercase();
        let default_port = match scheme.as_str() {
            "http" => 80u16,
            "https" => 443u16,
            _ => {
                return Err(Error::BadUrl(format!(
                    "expected http:// or https:// scheme in URL: {}",
                    url
                )));
            }
        };

        // Strip any fragment (`#...`).
        let without_frag = match rest.split_once('#') {
            Some((before, _)) => before,
            None => rest,
        };

        // Split authority from path/query at the first `/` or `?`.
        let auth_end = without_frag
            .find(['/', '?'])
            .unwrap_or(without_frag.len());
        let authority = &without_frag[..auth_end];
        let tail = &without_frag[auth_end..];

        if authority.is_empty() {
            return Err(Error::BadUrl(format!("missing host in URL: {}", url)));
        }

        let (user, password, hostport) = match authority.rsplit_once('@') {
            Some((userinfo, hp)) => {
                let (u, p) = match userinfo.split_once(':') {
                    Some((u, p)) => (
                        if u.is_empty() { None } else { Some(u.to_string()) },
                        Some(p.to_string()),
                    ),
                    None => (
                        if userinfo.is_empty() {
                            None
                        } else {
                            Some(userinfo.to_string())
                        },
                        None,
                    ),
                };
                (u, p, hp)
            }
            None => (None, None, authority),
        };

        let (host, explicit_port) = parse_host_and_port(hostport, url)?;
        let port = explicit_port.unwrap_or(default_port);

        let (path, query) = if tail.is_empty() {
            ("/".to_string(), None)
        } else if let Some(q) = tail.strip_prefix('?') {
            ("/".to_string(), Some(q.to_string()))
        } else if let Some((p, q)) = tail.split_once('?') {
            (p.to_string(), Some(q.to_string()))
        } else {
            (tail.to_string(), None)
        };

        Ok(HttpUrlParts {
            scheme,
            user,
            password,
            host,
            port,
            explicit_port,
            path,
            query,
        })
    }

    /// True when the scheme is `https`.
    pub fn is_https(&self) -> bool {
        self.scheme == "https"
    }

    /// Formatted HTTP `Host` header value (brackets IPv6 literals and omits default ports).
    pub fn host_header(&self) -> String {
        let host_fmt = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        let default_port = if self.is_https() { 443 } else { 80 };
        if self.port != default_port {
            format!("{}:{}", host_fmt, self.port)
        } else {
            host_fmt
        }
    }

    /// Formatted `host:port` address suitable for `TcpStream::connect`.
    pub fn socket_addr_str(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    /// Path plus optional `?query`.
    pub fn path_and_query(&self) -> String {
        match &self.query {
            Some(q) => format!("{}?{}", self.path, q),
            None => self.path.clone(),
        }
    }

    /// `user:password` credential string for HTTP Basic auth when present.
    pub fn basic_auth_userinfo(&self) -> Option<String> {
        if self.user.is_none() && self.password.is_none() {
            return None;
        }
        Some(format!(
            "{}:{}",
            self.user.as_deref().unwrap_or(""),
            self.password.as_deref().unwrap_or("")
        ))
    }

    /// Path without trailing slashes (empty string for `"/"`), useful when appending
    /// Smart HTTP service suffixes such as `/info/refs` or `/git-upload-pack`.
    pub fn path_without_trailing_slashes(&self) -> &str {
        self.path.trim_end_matches('/')
    }
}

impl Url {
    /// Path component for local-ish and SSH URLs.
    pub fn path(&self) -> Option<&str> {
        match self {
            Url::Local { path } | Url::File { path } => Some(path),
            Url::Ssh { path, .. } | Url::Scp { path, .. } => Some(path),
            Url::Http { .. } => None,
        }
    }

    /// True when the URL requires an SSH client.
    pub fn is_ssh(&self) -> bool {
        matches!(self, Url::Ssh { .. } | Url::Scp { .. })
    }

    /// Parses structured HTTP URL components if this is a [`Url::Http`].
    pub fn http_parts(&self) -> Result<Option<HttpUrlParts>> {
        match self {
            Url::Http { url } => HttpUrlParts::parse(url).map(Some),
            _ => Ok(None),
        }
    }
}

/// Parses a remote URL string.
///
/// Handles:
/// - `ssh://[user@]host[:port]/path` (and `git+ssh://`, `ssh+git://`), including IPv6 `[::1]`
/// - `http://` and `https://`
/// - `file:///path` and `file://localhost/path`
/// - Explicit rejection of `git://` and unsupported/malformed schemes
/// - SCP-style `[user@]host:path` and `[user@][::1]:path` (only when no `/` precedes `:`)
/// - Plain local paths (including `./foo:bar` and `/abs/a:b`)
pub fn parse_url(url: &str) -> Result<Url> {
    if url.is_empty() {
        return Err(Error::BadUrl("empty url".into()));
    }
    if url.bytes().any(|b| b == 0) {
        return Err(Error::BadUrl("url contains NUL byte".into()));
    }

    // Check for `scheme://...`.
    if let Some(scheme_end) = url.find("://") {
        let scheme_part = &url[..scheme_end];
        if scheme_part.is_empty() {
            return Err(Error::BadUrl(format!("missing scheme in URL: {}", url)));
        }
        if is_valid_scheme(scheme_part) {
            let rest = &url[scheme_end + 3..];
            return parse_scheme_url(&scheme_part.to_ascii_lowercase(), rest, url);
        }
    }

    // No valid `scheme://` prefix: distinguish SCP syntax from local paths.
    // First check IPv6 bracketed SCP: `[user@][ipv6]:path` (no `/` before `[`).
    if let Some(res) = try_parse_bracketed_scp(url) {
        return res;
    }

    // Standard SCP `[user@]host:path` only when no `/` precedes the first `:`.
    if let Some(colon_idx) = url.find(':') {
        let before_colon = &url[..colon_idx];
        let after_colon = &url[colon_idx + 1..];

        // Git's `url_is_local_not_ssh`: any `/` before `:` means a local path (e.g. `./a:b`, `/d/a:b`).
        if before_colon.contains('/') {
            return Ok(Url::Local {
                path: url.to_string(),
            });
        }

        // Windows drive letter path like `C:\repo` -> local path.
        if before_colon.len() == 1
            && before_colon.as_bytes()[0].is_ascii_alphabetic()
            && after_colon.starts_with('\\')
        {
            return Ok(Url::Local {
                path: url.to_string(),
            });
        }

        return parse_scp_url(before_colon, after_colon, url);
    }

    Ok(Url::Local {
        path: url.to_string(),
    })
}

/// Extracts the default directory name for `git clone <url>` (matching Git's `git_url_basename`).
///
/// Strips trailing `/`, trailing `/.git`, and a trailing `.git` suffix. Returns `None` when
/// no sensible directory name can be derived (e.g. `.`, `..`, `/`, or `.git`).
pub fn default_clone_dir(url: &Url) -> Option<String> {
    let (raw_path, fallback_host): (String, Option<String>) = match url {
        Url::Local { path } | Url::File { path } => (path.clone(), None),
        Url::Ssh { host, path, .. } | Url::Scp { host, path, .. } => {
            (path.clone(), Some(host.clone()))
        }
        Url::Http { url: full } => match HttpUrlParts::parse(full) {
            Ok(parts) => (parts.path, Some(parts.host)),
            Err(_) => {
                let without_frag = full.split('#').next().unwrap_or(full);
                let without_query = without_frag.split('?').next().unwrap_or(without_frag);
                (without_query.to_string(), None)
            }
        },
    };

    let mut s = raw_path.trim_end_matches('/');

    // Handle `<dir>/.git` (possibly with trailing slashes already stripped).
    if let Some(prefix) = s.strip_suffix("/.git") {
        s = prefix.trim_end_matches('/');
    }

    // Take the final path segment.
    let mut name = match s.rsplit_once('/') {
        Some((_, last)) => last,
        None => s,
    };

    if name.is_empty() {
        if let Some(ref host) = fallback_host {
            name = host.as_str();
        }
    }

    if name == ".git" {
        return None;
    }
    if let Some(stripped) = name.strip_suffix(".git") {
        if !stripped.is_empty() {
            name = stripped;
        }
    }

    if name.is_empty() || name == "." || name == ".." {
        return None;
    }

    Some(name.to_string())
}

/// Rewrites `url` according to `url.<base>.insteadOf` and (when `is_push` is true)
/// `url.<base>.pushInsteadOf` entries in `config`.
///
/// Follows Git's semantics:
/// - When `is_push` is true, `pushInsteadOf` is checked first; if any `pushInsteadOf` prefix
///   matches, the longest matching `pushInsteadOf` wins and `insteadOf` is not applied.
/// - Otherwise, the longest matching `insteadOf` prefix wins.
/// - Ties in prefix length prefer the later config entry (allowing `-c` overrides).
/// - Rewriting is applied at most once (non-recursive).
pub fn rewrite_url_with_config(url: &str, config: &Config, is_push: bool) -> String {
    let mut best_push: Option<(&str, usize)> = None;
    let mut best_fetch: Option<(&str, usize)> = None;

    for (_scope, key, val_opt) in config.entries() {
        let Some(rest) = key.strip_prefix("url.") else {
            continue;
        };
        let Some((base, var)) = rest.rsplit_once('.') else {
            continue;
        };
        if base.is_empty() {
            continue;
        }
        let Some(prefix) = val_opt.as_deref() else {
            continue;
        };
        if prefix.is_empty() || !url.starts_with(prefix) {
            continue;
        }

        let len = prefix.len();
        if var == "pushinsteadof" && is_push {
            if best_push.map_or(true, |(_, best_len)| len >= best_len) {
                best_push = Some((base, len));
            }
        } else if var == "insteadof" {
            if best_fetch.map_or(true, |(_, best_len)| len >= best_len) {
                best_fetch = Some((base, len));
            }
        }
    }

    let chosen = if is_push {
        best_push.or(best_fetch)
    } else {
        best_fetch
    };

    match chosen {
        Some((base, len)) => format!("{}{}", base, &url[len..]),
        None => url.to_string(),
    }
}

fn is_valid_scheme(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn has_control_chars(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn parse_scheme_url(scheme: &str, rest: &str, full_url: &str) -> Result<Url> {
    match scheme {
        "file" => parse_file_url(rest, full_url),
        "http" | "https" => {
            let _ = HttpUrlParts::parse(full_url)?;
            Ok(Url::Http {
                url: full_url.to_string(),
            })
        }
        "ssh" | "git+ssh" | "ssh+git" => parse_ssh_url(rest, full_url),
        "git" => Err(Error::BadUrl(format!(
            "unsupported git:// protocol in URL: {}",
            full_url
        ))),
        other => Err(Error::BadUrl(format!(
            "unsupported URL scheme '{}://' in URL: {}",
            other, full_url
        ))),
    }
}

fn parse_file_url(rest: &str, full_url: &str) -> Result<Url> {
    if has_control_chars(rest) {
        return Err(Error::BadUrl(format!(
            "control character in file:// URL: {}",
            full_url
        )));
    }
    if rest.starts_with('/') {
        return Ok(Url::File {
            path: rest.to_string(),
        });
    }
    if let Some((host, after_slash)) = rest.split_once('/') {
        if host.eq_ignore_ascii_case("localhost") {
            return Ok(Url::File {
                path: format!("/{}", after_slash),
            });
        }
        return Err(Error::BadUrl(format!(
            "non-local host '{}' in file:// URL: {}",
            host, full_url
        )));
    }
    Err(Error::BadUrl(format!(
        "missing path in file:// URL: {}",
        full_url
    )))
}

fn parse_ssh_url(rest: &str, full_url: &str) -> Result<Url> {
    if has_control_chars(rest) {
        return Err(Error::BadUrl(format!(
            "control character in ssh:// URL: {}",
            full_url
        )));
    }
    let Some((authority, after_slash)) = rest.split_once('/') else {
        return Err(Error::BadUrl(format!(
            "missing path in ssh:// URL: {}",
            full_url
        )));
    };
    if authority.is_empty() {
        return Err(Error::BadUrl(format!(
            "missing host in ssh:// URL: {}",
            full_url
        )));
    }

    let (user, hostport) = match authority.rsplit_once('@') {
        Some((u, hp)) => {
            if u.is_empty() || u.chars().any(|c| c.is_ascii_whitespace()) {
                return Err(Error::BadUrl(format!(
                    "invalid user in ssh:// URL: {}",
                    full_url
                )));
            }
            (Some(u.to_string()), hp)
        }
        None => (None, authority),
    };

    let (host, port) = parse_host_and_port(hostport, full_url)?;

    // Match Git's `connect.c`: `ssh://host/~user/repo` strips the leading `/` before `~`.
    let path = if after_slash.starts_with('~') {
        after_slash.to_string()
    } else {
        format!("/{}", after_slash)
    };

    Ok(Url::Ssh {
        user,
        host,
        port,
        path,
    })
}

fn parse_host_and_port(hostport: &str, full_url: &str) -> Result<(String, Option<u16>)> {
    if hostport.is_empty() {
        return Err(Error::BadUrl(format!("empty host in URL: {}", full_url)));
    }
    if hostport.chars().any(|c| c.is_ascii_whitespace()) || has_control_chars(hostport) {
        return Err(Error::BadUrl(format!(
            "invalid whitespace/control character in host: {}",
            full_url
        )));
    }

    if let Some(after_open) = hostport.strip_prefix('[') {
        let Some(close_idx) = after_open.find(']') else {
            return Err(Error::BadUrl(format!(
                "unclosed IPv6 bracket in URL: {}",
                full_url
            )));
        };
        let host = &after_open[..close_idx];
        let remainder = &after_open[close_idx + 1..];
        if host.is_empty() || host.contains('[') || host.contains('/') {
            return Err(Error::BadUrl(format!(
                "invalid IPv6 host in URL: {}",
                full_url
            )));
        }
        let port = if remainder.is_empty() {
            None
        } else if let Some(port_str) = remainder.strip_prefix(':') {
            Some(parse_port(port_str, full_url)?)
        } else {
            return Err(Error::BadUrl(format!(
                "unexpected characters after IPv6 host in URL: {}",
                full_url
            )));
        };
        return Ok((host.to_string(), port));
    }

    if hostport.contains('[') || hostport.contains(']') {
        return Err(Error::BadUrl(format!(
            "unexpected bracket in host in URL: {}",
            full_url
        )));
    }

    if let Some((host, port_str)) = hostport.split_once(':') {
        if host.is_empty() {
            return Err(Error::BadUrl(format!("empty host in URL: {}", full_url)));
        }
        if port_str.contains(':') {
            return Err(Error::BadUrl(format!(
                "unbracketed IPv6 or extra colon in host: {}",
                full_url
            )));
        }
        let port = parse_port(port_str, full_url)?;
        Ok((host.to_string(), Some(port)))
    } else {
        Ok((hostport.to_string(), None))
    }
}

fn parse_port(port_str: &str, full_url: &str) -> Result<u16> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::BadUrl(format!(
            "invalid port '{}' in URL: {}",
            port_str, full_url
        )));
    }
    let port: u16 = port_str
        .parse()
        .map_err(|_| Error::BadUrl(format!("port out of range '{}' in URL: {}", port_str, full_url)))?;
    if port == 0 {
        return Err(Error::BadUrl(format!(
            "port 0 is invalid in URL: {}",
            full_url
        )));
    }
    Ok(port)
}

/// Checks for IPv6 bracketed SCP syntax: `[user@][ipv6]:path`.
fn try_parse_bracketed_scp(url: &str) -> Option<Result<Url>> {
    // Only consider brackets that occur before any `/`.
    let first_slash = url.find('/').unwrap_or(url.len());
    let head = &url[..first_slash];
    let open_idx = head.find('[')?;

    let prefix = &url[..open_idx];
    // Must either be empty (no user) or end with `@` (user@).
    let user = if prefix.is_empty() {
        None
    } else if let Some(u) = prefix.strip_suffix('@') {
        if u.is_empty() || u.contains(':') || u.chars().any(|c| c.is_ascii_whitespace()) || has_control_chars(u) {
            return Some(Err(Error::BadUrl(format!(
                "invalid user in SCP URL: {}",
                url
            ))));
        }
        Some(u.to_string())
    } else {
        // Something like `foo[bar]` — treat as local path unless there's a colon elsewhere.
        return None;
    };

    let after_open = &url[open_idx + 1..];
    let Some(close_idx) = after_open.find(']') else {
        // If there's a colon inside an unclosed bracket before `/`, reject as malformed IPv6 SCP.
        if head[open_idx..].contains(':') {
            return Some(Err(Error::BadUrl(format!(
                "unclosed IPv6 bracket in SCP URL: {}",
                url
            ))));
        }
        return None;
    };

    let host = &after_open[..close_idx];
    if host.contains('/') {
        return None;
    }

    let after_close = &after_open[close_idx + 1..];
    let Some(path) = after_close.strip_prefix(':') else {
        // If there's a colon after `]` with intervening junk before `/`, reject; otherwise local path.
        if let Some(c) = after_close.find(':') {
            if !after_close[..c].contains('/') {
                return Some(Err(Error::BadUrl(format!(
                    "malformed bracketed SCP URL: {}",
                    url
                ))));
            }
        }
        return None;
    };

    if host.is_empty() || host.contains('[') || host.chars().any(|c| c.is_ascii_whitespace()) || has_control_chars(host) {
        return Some(Err(Error::BadUrl(format!(
            "invalid host in bracketed SCP URL: {}",
            url
        ))));
    }
    if path.is_empty() || has_control_chars(path) {
        return Some(Err(Error::BadUrl(format!(
            "invalid or missing path in SCP URL: {}",
            url
        ))));
    }

    Some(Ok(Url::Scp {
        user,
        host: host.to_string(),
        path: path.to_string(),
    }))
}

fn parse_scp_url(before_colon: &str, after_colon: &str, full_url: &str) -> Result<Url> {
    if before_colon.is_empty() {
        return Err(Error::BadUrl(format!(
            "missing host in SCP URL: {}",
            full_url
        )));
    }
    if after_colon.is_empty() {
        return Err(Error::BadUrl(format!(
            "missing path in SCP URL: {}",
            full_url
        )));
    }
    if has_control_chars(before_colon) || has_control_chars(after_colon) {
        return Err(Error::BadUrl(format!(
            "control character in SCP URL: {}",
            full_url
        )));
    }

    let (user, host) = match before_colon.rsplit_once('@') {
        Some((u, h)) => {
            if u.is_empty()
                || h.is_empty()
                || u.chars().any(|c| c.is_ascii_whitespace())
                || h.chars().any(|c| c.is_ascii_whitespace())
            {
                return Err(Error::BadUrl(format!(
                    "invalid user@host in SCP URL: {}",
                    full_url
                )));
            }
            (Some(u.to_string()), h.to_string())
        }
        None => {
            if before_colon.chars().any(|c| c.is_ascii_whitespace()) {
                return Err(Error::BadUrl(format!(
                    "invalid host in SCP URL: {}",
                    full_url
                )));
            }
            (None, before_colon.to_string())
        }
    };

    if host.contains('[') || host.contains(']') {
        return Err(Error::BadUrl(format!(
            "malformed bracket in SCP host: {}",
            full_url
        )));
    }

    Ok(Url::Scp {
        user,
        host,
        path: after_colon.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accessors() {
        let u = Url::Ssh {
            user: Some("git".into()),
            host: "example.com".into(),
            port: Some(2222),
            path: "/srv/repo.git".into(),
        };
        assert!(u.is_ssh());
        assert_eq!(u.path(), Some("/srv/repo.git"));
        assert!(!Url::Http {
            url: "http://x/".into()
        }
        .is_ssh());
        assert_eq!(
            Url::Local {
                path: "/tmp/r".into()
            }
            .path(),
            Some("/tmp/r")
        );
    }

    #[test]
    fn parse_local_paths_including_colons_after_slash() {
        assert_eq!(
            parse_url("/srv/repos/app.git").unwrap(),
            Url::Local {
                path: "/srv/repos/app.git".into()
            }
        );
        assert_eq!(
            parse_url("relative/repo").unwrap(),
            Url::Local {
                path: "relative/repo".into()
            }
        );
        assert_eq!(
            parse_url("./foo:bar").unwrap(),
            Url::Local {
                path: "./foo:bar".into()
            }
        );
        assert_eq!(
            parse_url("/abs/a:b").unwrap(),
            Url::Local {
                path: "/abs/a:b".into()
            }
        );
        assert_eq!(
            parse_url("dir/sub:repo.git").unwrap(),
            Url::Local {
                path: "dir/sub:repo.git".into()
            }
        );
        assert_eq!(
            parse_url("C:\\Users\\dev\\repo").unwrap(),
            Url::Local {
                path: "C:\\Users\\dev\\repo".into()
            }
        );
    }

    #[test]
    fn parse_file_urls() {
        assert_eq!(
            parse_url("file:///srv/repo.git").unwrap(),
            Url::File {
                path: "/srv/repo.git".into()
            }
        );
        assert_eq!(
            parse_url("file://localhost/srv/repo.git").unwrap(),
            Url::File {
                path: "/srv/repo.git".into()
            }
        );
        assert_eq!(
            parse_url("FILE://LOCALHOST/tmp/my repo").unwrap(),
            Url::File {
                path: "/tmp/my repo".into()
            }
        );
        assert!(parse_url("file://otherhost/srv/repo.git").is_err());
        assert!(parse_url("file://").is_err());
        assert!(parse_url("file://localhost").is_err());
    }

    #[test]
    fn parse_http_and_https_urls_and_parts() {
        let u = parse_url("http://example.com/org/repo.git").unwrap();
        assert_eq!(
            u,
            Url::Http {
                url: "http://example.com/org/repo.git".into()
            }
        );
        let parts = u.http_parts().unwrap().unwrap();
        assert_eq!(parts.scheme, "http");
        assert_eq!(parts.host, "example.com");
        assert_eq!(parts.port, 80);
        assert_eq!(parts.explicit_port, None);
        assert_eq!(parts.path, "/org/repo.git");
        assert_eq!(parts.query, None);
        assert_eq!(parts.host_header(), "example.com");
        assert_eq!(parts.socket_addr_str(), "example.com:80");

        let parts2 =
            HttpUrlParts::parse("https://alice:s3cr3t@[::1]:8443/git/repo.git?service=git-upload-pack")
                .unwrap();
        assert!(parts2.is_https());
        assert_eq!(parts2.user.as_deref(), Some("alice"));
        assert_eq!(parts2.password.as_deref(), Some("s3cr3t"));
        assert_eq!(parts2.host, "::1");
        assert_eq!(parts2.port, 8443);
        assert_eq!(parts2.explicit_port, Some(8443));
        assert_eq!(parts2.path, "/git/repo.git");
        assert_eq!(parts2.query.as_deref(), Some("service=git-upload-pack"));
        assert_eq!(parts2.host_header(), "[::1]:8443");
        assert_eq!(parts2.socket_addr_str(), "[::1]:8443");
        assert_eq!(
            parts2.path_and_query(),
            "/git/repo.git?service=git-upload-pack"
        );
        assert_eq!(
            parts2.basic_auth_userinfo().as_deref(),
            Some("alice:s3cr3t")
        );

        // Default path when omitted
        let parts3 = HttpUrlParts::parse("http://localhost:8080").unwrap();
        assert_eq!(parts3.path, "/");
        assert_eq!(parts3.path_without_trailing_slashes(), "");
        assert_eq!(parts3.host_header(), "localhost:8080");

        // Reject malformed HTTP URLs
        assert!(parse_url("http://").is_err());
        assert!(parse_url("http:///path").is_err());
        assert!(parse_url("http://host:notaport/repo").is_err());
        assert!(parse_url("http://host:0/repo").is_err());
        assert!(parse_url("http://host:70000/repo").is_err());
        assert!(parse_url("http://host:/repo").is_err());
        assert!(parse_url("http://[::1/repo").is_err());
        assert!(parse_url("https://host/repo with space").is_err());
    }

    #[test]
    fn parse_ssh_urls_including_ipv6_and_ports() {
        assert_eq!(
            parse_url("ssh://git@example.com:2222/srv/repo.git").unwrap(),
            Url::Ssh {
                user: Some("git".into()),
                host: "example.com".into(),
                port: Some(2222),
                path: "/srv/repo.git".into(),
            }
        );
        assert_eq!(
            parse_url("ssh://example.com/srv/repo.git").unwrap(),
            Url::Ssh {
                user: None,
                host: "example.com".into(),
                port: None,
                path: "/srv/repo.git".into(),
            }
        );
        assert_eq!(
            parse_url("ssh://git@[::1]:2200/srv/repo.git").unwrap(),
            Url::Ssh {
                user: Some("git".into()),
                host: "::1".into(),
                port: Some(2200),
                path: "/srv/repo.git".into(),
            }
        );
        assert_eq!(
            parse_url("ssh://[::1]/repo.git").unwrap(),
            Url::Ssh {
                user: None,
                host: "::1".into(),
                port: None,
                path: "/repo.git".into(),
            }
        );
        // `ssh://host/~user/repo.git` strips leading `/` before `~`
        assert_eq!(
            parse_url("ssh://example.com/~alice/repo.git").unwrap(),
            Url::Ssh {
                user: None,
                host: "example.com".into(),
                port: None,
                path: "~alice/repo.git".into(),
            }
        );
        // `git+ssh://` alias
        assert_eq!(
            parse_url("git+ssh://git@host/repo.git").unwrap(),
            Url::Ssh {
                user: Some("git".into()),
                host: "host".into(),
                port: None,
                path: "/repo.git".into(),
            }
        );

        // Malformed ssh:// URLs
        assert!(parse_url("ssh://host").is_err());
        assert!(parse_url("ssh:///path").is_err());
        assert!(parse_url("ssh://@host/path").is_err());
        assert!(parse_url("ssh://host:abc/path").is_err());
        assert!(parse_url("ssh://host:0/path").is_err());
        assert!(parse_url("ssh://host:99999/path").is_err());
        assert!(parse_url("ssh://[::1/path").is_err());
        assert!(parse_url("ssh://::1/path").is_err());
    }

    #[test]
    fn parse_scp_urls_and_ipv6_scp() {
        assert_eq!(
            parse_url("git@github.com:org/repo.git").unwrap(),
            Url::Scp {
                user: Some("git".into()),
                host: "github.com".into(),
                path: "org/repo.git".into(),
            }
        );
        assert_eq!(
            parse_url("example.com:/srv/repo.git").unwrap(),
            Url::Scp {
                user: None,
                host: "example.com".into(),
                path: "/srv/repo.git".into(),
            }
        );
        assert_eq!(
            parse_url("[::1]:repo.git").unwrap(),
            Url::Scp {
                user: None,
                host: "::1".into(),
                path: "repo.git".into(),
            }
        );
        assert_eq!(
            parse_url("git@[::1]:/srv/repo.git").unwrap(),
            Url::Scp {
                user: Some("git".into()),
                host: "::1".into(),
                path: "/srv/repo.git".into(),
            }
        );

        // Malformed SCP URLs
        assert!(parse_url("git@host:").is_err());
        assert!(parse_url("host:").is_err());
        assert!(parse_url(":path").is_err());
        assert!(parse_url("@host:path").is_err());
        assert!(parse_url("git@:path").is_err());
        assert!(parse_url("[::1]:").is_err());
        assert!(parse_url("[]:path").is_err());
        assert!(parse_url("[::1").is_err());
    }

    #[test]
    fn rejects_git_scheme_and_malformed_urls() {
        assert!(matches!(
            parse_url("git://example.com/repo.git"),
            Err(Error::BadUrl(_))
        ));
        assert!(matches!(
            parse_url("ftp://example.com/repo.git"),
            Err(Error::BadUrl(_))
        ));
        assert!(matches!(parse_url(""), Err(Error::BadUrl(_))));
        assert!(matches!(parse_url("://host/repo"), Err(Error::BadUrl(_))));
    }

    #[test]
    fn clone_dir_derivation() {
        let cases = [
            ("https://github.com/org/repo.git", Some("repo")),
            ("https://github.com/org/repo.git/", Some("repo")),
            ("https://github.com/org/repo/", Some("repo")),
            ("http://example.com/repo.git?foo=1", Some("repo")),
            ("http://example.com/", Some("example.com")),
            ("git@github.com:org/repo.git", Some("repo")),
            ("ssh://git@host:2222/srv/project.git", Some("project")),
            ("file:///tmp/my-repo.git", Some("my-repo")),
            ("/tmp/work/myrepo/.git", Some("myrepo")),
            ("/tmp/work/myrepo/.git/", Some("myrepo")),
            ("/tmp/work/repo.git.git", Some("repo.git")),
            ("bare_dir", Some("bare_dir")),
            (".", None),
            ("..", None),
            ("/", None),
            (".git", None),
        ];
        for (raw, expected) in cases {
            let parsed = parse_url(raw).expect(raw);
            assert_eq!(
                default_clone_dir(&parsed).as_deref(),
                expected,
                "url={}",
                raw
            );
        }
    }

    #[test]
    fn instead_of_and_push_instead_of_rewriting() {
        let cfg = Config::parse(
            r#"
[url "https://github.com/"]
    insteadOf = gh:
[url "https://github.com/myorg/"]
    insteadOf = gh:org/
[url "ssh://git@github.com/"]
    pushInsteadOf = https://github.com/
    pushInsteadOf = gh:
[url "https://gitlab.com/"]
    insteadOf = gl:
"#,
        )
        .unwrap();

        // Longest prefix wins for insteadOf
        assert_eq!(
            rewrite_url_with_config("gh:alice/repo.git", &cfg, false),
            "https://github.com/alice/repo.git"
        );
        assert_eq!(
            rewrite_url_with_config("gh:org/repo.git", &cfg, false),
            "https://github.com/myorg/repo.git"
        );

        // pushInsteadOf takes precedence over insteadOf when pushing
        assert_eq!(
            rewrite_url_with_config("gh:alice/repo.git", &cfg, true),
            "ssh://git@github.com/alice/repo.git"
        );
        assert_eq!(
            rewrite_url_with_config("https://github.com/alice/repo.git", &cfg, true),
            "ssh://git@github.com/alice/repo.git"
        );

        // Fallback to insteadOf on push when no pushInsteadOf matches
        assert_eq!(
            rewrite_url_with_config("gl:bob/proj.git", &cfg, true),
            "https://gitlab.com/bob/proj.git"
        );

        // Unmatched URL unchanged
        assert_eq!(
            rewrite_url_with_config("https://example.org/x.git", &cfg, false),
            "https://example.org/x.git"
        );
    }
}
