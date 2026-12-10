//! Git commit trailer parser & applicator (matching Git 2.39.5 `trailer.c` semantics).
//!
//! Supports `trailer.separators`, `trailer.where` (`end` | `start` | `after` | `before`),
//! `trailer.ifexists` (`addIfDifferentNeighbor` | `addIfDifferent` | `add` | `replace` | `doNothing`),
//! `trailer.ifmissing` (`add` | `doNothing`), and per-token
//! `trailer.<token>.{key,where,ifexists,ifmissing,command,cmd}` overrides while preserving
//! arbitrary non-UTF-8 bytes in the commit body.
//!
//! [`apply_trailers_bytes`] is the pure in-process API and never runs commands.
//! [`apply_trailers_with_runner`] additionally executes configured commands through the
//! caller-supplied runner: `.cmd` wins over the deprecated `.command`, an empty-valued
//! argument is synthesized for every `.command` rule before explicit `--trailer` arguments
//! (Git 2.39.5), and a failed command contributes an empty value instead of aborting.

use rgit_refs_config::Config;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrailerWhere {
    End,
    Start,
    After,
    Before,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrailerIfExists {
    AddIfDifferentNeighbor,
    AddIfDifferent,
    Add,
    Replace,
    DoNothing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrailerIfMissing {
    Add,
    DoNothing,
}

#[derive(Clone, Debug, Default)]
struct TokenRule {
    /// Subsection name from `trailer.<name>.*` exactly as configured (used for auto command tokens).
    name: String,
    /// Subsection name lowercased for case-insensitive matching.
    name_lower: String,
    /// Optional explicit `trailer.<name>.key` value (may include separator & space, e.g. `"Bug #"` or `"Acked-by"`).
    key: Option<String>,
    /// Deprecated `trailer.<name>.command`: the first `$ARG` is replaced with the value.
    command: Option<String>,
    /// Preferred `trailer.<name>.cmd`: the value is passed as the first argv entry (`$1`).
    cmd: Option<String>,
    where_: Option<TrailerWhere>,
    if_exists: Option<TrailerIfExists>,
    if_missing: Option<TrailerIfMissing>,
}

impl TokenRule {
    /// Returns the executable command and whether the value must be passed as argv.
    /// `.cmd` takes precedence over the deprecated `.command`, matching Git 2.39.5.
    fn command_spec(&self) -> Option<(&str, bool)> {
        if let Some(ref cmd) = self.cmd {
            Some((cmd, true))
        } else {
            self.command.as_deref().map(|command| (command, false))
        }
    }

    /// Token Git uses for an automatically-added command trailer (`key` verbatim, else name).
    fn command_token(&self) -> &str {
        self.key.as_deref().unwrap_or(&self.name)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TrailerConfig {
    pub(crate) separators: Vec<u8>,
    pub(crate) default_where: TrailerWhere,
    pub(crate) default_if_exists: TrailerIfExists,
    pub(crate) default_if_missing: TrailerIfMissing,
    token_rules: Vec<TokenRule>,
}

impl Default for TrailerConfig {
    fn default() -> Self {
        Self {
            separators: vec![b':'],
            default_where: TrailerWhere::End,
            default_if_exists: TrailerIfExists::AddIfDifferentNeighbor,
            default_if_missing: TrailerIfMissing::Add,
            token_rules: Vec::new(),
        }
    }
}

impl TrailerConfig {
    pub(crate) fn from_config(config: &Config) -> Self {
        let mut cfg = Self::default();
        if let Some(seps) = config.get("trailer.separators") {
            if !seps.is_empty() {
                cfg.separators = seps.into_bytes();
            }
        }
        if let Some(w) = config.get("trailer.where") {
            if let Some(parsed) = parse_where(&w) {
                cfg.default_where = parsed;
            }
        }
        if let Some(ie) = config.get("trailer.ifexists") {
            if let Some(parsed) = parse_if_exists(&ie) {
                cfg.default_if_exists = parsed;
            }
        }
        if let Some(im) = config.get("trailer.ifmissing") {
            if let Some(parsed) = parse_if_missing(&im) {
                cfg.default_if_missing = parsed;
            }
        }

        // Collect all `trailer.<subsection>.<var>` entries in config order.
        for (_scope, full_key, val_opt) in config.entries() {
            let Some(val) = val_opt.as_deref() else {
                continue;
            };
            let Some((section, Some(sub), var)) = rgit_refs_config::config::split_key(full_key) else {
                continue;
            };
            if !section.eq_ignore_ascii_case("trailer") {
                continue;
            }
            let sub_lower = sub.to_ascii_lowercase();
            let rule = if let Some(existing) = cfg
                .token_rules
                .iter_mut()
                .find(|r| r.name_lower == sub_lower)
            {
                existing
            } else {
                cfg.token_rules.push(TokenRule {
                    name: sub.to_string(),
                    name_lower: sub_lower,
                    ..TokenRule::default()
                });
                cfg.token_rules.last_mut().unwrap()
            };
            match var.to_ascii_lowercase().as_str() {
                "key" => rule.key = Some(val.to_string()),
                "command" => rule.command = Some(val.to_string()),
                "cmd" => rule.cmd = Some(val.to_string()),
                "where" => {
                    if let Some(w) = parse_where(val) {
                        rule.where_ = Some(w);
                    }
                }
                "ifexists" => {
                    if let Some(ie) = parse_if_exists(val) {
                        rule.if_exists = Some(ie);
                    }
                }
                "ifmissing" => {
                    if let Some(im) = parse_if_missing(val) {
                        rule.if_missing = Some(im);
                    }
                }
                _ => {}
            }
        }

        cfg
    }

    fn default_sep(&self) -> u8 {
        self.separators.first().copied().unwrap_or(b':')
    }

    fn is_separator(&self, b: u8) -> bool {
        self.separators.contains(&b)
    }

    /// Returns whether `token` (without trailing separator/spaces) matches a configured
    /// `trailer.<name>.*` subsection or its `key`.
    fn is_configured_token(&self, token: &str) -> bool {
        // Also accept a token that already carries the configured key's separator
        // (auto command items use `token_from_item`, i.e. the key verbatim).
        let lower = self
            .strip_key_separator(token.trim())
            .to_ascii_lowercase();
        for rule in &self.token_rules {
            if rule.name_lower == lower {
                return true;
            }
            if let Some(ref k) = rule.key {
                let k_tok = self.strip_key_separator(k).to_ascii_lowercase();
                if k_tok == lower {
                    return true;
                }
            }
        }
        false
    }

    fn find_rule(&self, token: &str) -> Option<&TokenRule> {
        let lower = self
            .strip_key_separator(token.trim())
            .to_ascii_lowercase();
        // Exact match against subsection name or configured key token.
        for rule in &self.token_rules {
            if rule.name_lower == lower {
                return Some(rule);
            }
            if let Some(ref k) = rule.key {
                let k_tok = self.strip_key_separator(k).to_ascii_lowercase();
                if k_tok == lower {
                    return Some(rule);
                }
            }
        }
        None
    }

    /// Strips any trailing separator + surrounding whitespace from a configured `trailer.<name>.key`.
    fn strip_key_separator<'a>(&self, key: &'a str) -> &'a str {
        let trimmed = key.trim_end_matches(|c: char| c == ' ' || c == '\t');
        if let Some(last) = trimmed.as_bytes().last().copied() {
            if self.is_separator(last) {
                return trimmed[..trimmed.len() - 1].trim_end();
            }
        }
        trimmed
    }

    /// Formats a key+value into a canonical trailer line (e.g. `"Acked-by: Peff"`, `"Bug #42"`).
    fn format_trailer(&self, raw_token: &str, value: &str, rule: Option<&TokenRule>) -> (String, String) {
        let val_trimmed = value.trim();
        if let Some(key_cfg) = rule.and_then(|r| r.key.as_deref()) {
            // Check if the configured key already ends with a separator (optionally followed by whitespace).
            let trimmed_ws = key_cfg.trim_end_matches(|c: char| c == ' ' || c == '\t');
            let trailing_ws = &key_cfg[trimmed_ws.len()..];
            if let Some(last_b) = trimmed_ws.as_bytes().last().copied() {
                if self.is_separator(last_b) {
                    let norm_tok = self.strip_key_separator(key_cfg).to_string();
                    // Keep separator & any explicit trailing whitespace from `key_cfg` verbatim
                    // (e.g. `trailer.bug.key="Bug #"` -> `"Bug #42"`, `key="Reported-by: "` -> `"Reported-by: val"`).
                    let line = if val_trimmed.is_empty() {
                        trimmed_ws.to_string()
                    } else {
                        format!("{}{}{}", trimmed_ws, trailing_ws, val_trimmed)
                    };
                    return (norm_tok, line);
                }
            }
            let sep = self.default_sep() as char;
            let norm_tok = trimmed_ws.to_string();
            let line = if val_trimmed.is_empty() {
                format!("{}{}", trimmed_ws, sep)
            } else {
                format!("{}{} {}", trimmed_ws, sep, val_trimmed)
            };
            return (norm_tok, line);
        }

        let tok = raw_token.trim();
        let sep = self.default_sep() as char;
        let line = if val_trimmed.is_empty() {
            format!("{}{}", tok, sep)
        } else {
            format!("{}{} {}", tok, sep, val_trimmed)
        };
        (tok.to_string(), line)
    }
}

fn parse_where(s: &str) -> Option<TrailerWhere> {
    match s.trim().to_ascii_lowercase().as_str() {
        "end" => Some(TrailerWhere::End),
        "start" => Some(TrailerWhere::Start),
        "after" => Some(TrailerWhere::After),
        "before" => Some(TrailerWhere::Before),
        _ => None,
    }
}

fn parse_if_exists(s: &str) -> Option<TrailerIfExists> {
    match s.trim().to_ascii_lowercase().as_str() {
        "addifdifferentneighbor" => Some(TrailerIfExists::AddIfDifferentNeighbor),
        "addifdifferent" => Some(TrailerIfExists::AddIfDifferent),
        "add" => Some(TrailerIfExists::Add),
        "replace" => Some(TrailerIfExists::Replace),
        "donothing" => Some(TrailerIfExists::DoNothing),
        _ => None,
    }
}

fn parse_if_missing(s: &str) -> Option<TrailerIfMissing> {
    match s.trim().to_ascii_lowercase().as_str() {
        "add" => Some(TrailerIfMissing::Add),
        "donothing" => Some(TrailerIfMissing::DoNothing),
        _ => None,
    }
}

#[derive(Clone, Debug)]
struct ParsedTrailer {
    /// Canonical token (trimmed, without separator), compared case-insensitively.
    token: String,
    /// Trimmed value after separator.
    value: String,
    /// Exact full line bytes (without trailing `\n`), including any folded continuation lines.
    raw_lines: Vec<Vec<u8>>,
}

impl ParsedTrailer {
    fn same_token(&self, other_token: &str) -> bool {
        self.token.eq_ignore_ascii_case(other_token)
    }

    fn same_token_and_value(&self, other_token: &str, other_value: &str) -> bool {
        self.same_token(other_token) && self.value == other_value
    }
}

fn is_valid_token_bytes(b: &[u8]) -> bool {
    !b.is_empty() && b.iter().all(|&c| c.is_ascii_alphanumeric() || c == b'-')
}

/// Attempts to parse a single line as `<token>[ ]<sep><value>` where `<sep>` is in `cfg.separators`.
/// Returns `(token, sep_byte, trimmed_value)`.
fn parse_trailer_line<'a>(line: &'a [u8], cfg: &TrailerConfig) -> Option<(String, u8, String)> {
    // Reject folded continuations or lines starting with whitespace.
    if line.is_empty() || line[0].is_ascii_whitespace() {
        return None;
    }
    // Find first byte matching any configured separator.
    let sep_idx = line.iter().position(|&b| cfg.is_separator(b))?;
    let sep = line[sep_idx];
    let raw_tok = &line[..sep_idx];
    // For non-`:` separators (like `Bug #42`), whitespace before separator is allowed.
    let tok_trimmed = if sep == b':' {
        raw_tok
    } else {
        let mut end = raw_tok.len();
        while end > 0 && (raw_tok[end - 1] == b' ' || raw_tok[end - 1] == b'\t') {
            end -= 1;
        }
        &raw_tok[..end]
    };
    if !is_valid_token_bytes(tok_trimmed) {
        return None;
    }
    let val_bytes = &line[sep_idx + 1..];
    // For `:`, standard RFC822 trailer requires either whitespace after `:` or empty value.
    if sep == b':' && !val_bytes.is_empty() && val_bytes[0] != b' ' && val_bytes[0] != b'\t' {
        return None;
    }
    let token = String::from_utf8_lossy(tok_trimmed).into_owned();
    let value = String::from_utf8_lossy(val_bytes).trim().to_string();
    Some((token, sep, value))
}

fn is_cherry_picked_line(line: &[u8]) -> bool {
    line.starts_with(b"(cherry picked from commit ")
}

/// Splits `msg` into logical lines (stripping `\n` and optional `\r`) and returns the
/// start line index of the trailer block in the final paragraph, if one exists.
///
/// Mirrors Git's `trailer.c` `find_trailer_start`:
/// - Never treats a single-paragraph message (paragraph starting at line 0) as a trailer block.
/// - Requires at least one trailer line; if non-trailer lines appear in the same paragraph,
///   requires at least one git-generated (`Signed-off-by` / cherry-pick) or configured trailer
///   key AND at least 25% trailer ratio (`trailer_lines * 3 >= total_non_cont_lines`).
pub(crate) fn find_trailer_block_start(lines: &[&[u8]], cfg: &TrailerConfig) -> Option<usize> {
    // Strip trailing blank lines.
    let mut end = lines.len();
    while end > 0 && lines[end - 1].iter().all(|b| b.is_ascii_whitespace()) {
        end -= 1;
    }
    if end == 0 {
        return None;
    }

    // Find start of last non-blank paragraph.
    let mut para_start = end;
    while para_start > 0 && !lines[para_start - 1].iter().all(|b| b.is_ascii_whitespace()) {
        para_start -= 1;
    }

    // Rule: A single-paragraph message (starting at line 0, or only blank lines before it) is
    // the commit subject/title and NEVER a trailer block (`t7502.56`).
    let has_prior_nonblank = lines[..para_start]
        .iter()
        .any(|l| !l.iter().all(|b| b.is_ascii_whitespace()));
    if !has_prior_nonblank {
        return None;
    }

    let para = &lines[para_start..end];
    let mut trailer_lines = 0usize;
    let mut non_trailer_lines = 0usize;
    let mut recognized_prefix = false;
    let mut in_trailer = false;

    for &line in para {
        if is_cherry_picked_line(line) {
            trailer_lines += 1;
            recognized_prefix = true;
            in_trailer = false;
            continue;
        }
        if let Some((tok, _sep, _val)) = parse_trailer_line(line, cfg) {
            trailer_lines += 1;
            if tok.eq_ignore_ascii_case("Signed-off-by") || cfg.is_configured_token(&tok) {
                recognized_prefix = true;
            }
            in_trailer = true;
            continue;
        }
        if in_trailer && !line.is_empty() && (line[0] == b' ' || line[0] == b'\t') {
            // Folded continuation line of previous trailer.
            continue;
        }
        non_trailer_lines += 1;
        in_trailer = false;
    }

    if trailer_lines == 0 {
        return None;
    }
    if non_trailer_lines == 0 {
        return Some(para_start);
    }
    // Mixed paragraph: only accepted when a recognized/configured trailer is present and
    // trailer lines account for at least 25% (`trailer_lines * 3 >= total`, matching Git's `trailer.c`).
    if recognized_prefix && trailer_lines * 3 >= (trailer_lines + non_trailer_lines) {
        return Some(para_start);
    }
    None
}

fn split_lines_bytes(msg: &[u8]) -> Vec<&[u8]> {
    if msg.is_empty() {
        return Vec::new();
    }
    let trimmed = msg.strip_suffix(b"\n").unwrap_or(msg);
    trimmed
        .split(|&b| b == b'\n')
        .map(|l| l.strip_suffix(b"\r").unwrap_or(l))
        .collect()
}

/// Appends `Signed-off-by: ...` to `msg` according to Git's signoff & trailer-block rules.
///
/// When `for_empty_editor` is true and `msg` is empty, returns `\n\n<sob>\n` so the editor
/// places the signoff on the third line after two empty lines (`t7502.57`).
pub(crate) fn append_signoff_bytes(
    msg: &[u8],
    sob_line: &str,
    cfg: &TrailerConfig,
    for_empty_editor: bool,
) -> Vec<u8> {
    let lines = split_lines_bytes(msg);
    let is_effectively_empty = lines
        .iter()
        .all(|l| l.iter().all(|b| b.is_ascii_whitespace()));
    if is_effectively_empty {
        let mut out = Vec::new();
        if for_empty_editor {
            out.extend_from_slice(b"\n\n");
        }
        out.extend_from_slice(sob_line.as_bytes());
        out.push(b'\n');
        return out;
    }

    // Check if the trailer block already ends with the exact SOB line (matches Git 2.39.5
    // `sequencer.c` `append_signoff` / `t3511` #8, #10, #11).
    if let Some(tb_start) = find_trailer_block_start(&lines, cfg) {
        let mut end = lines.len();
        while end > 0 && lines[end - 1].iter().all(|b| b.is_ascii_whitespace()) {
            end -= 1;
        }
        // Only suppress duplicate when the trailing line matches `sob_line`.
        if end > tb_start && lines[end - 1].trim_ascii() == sob_line.as_bytes() {
            return msg.to_vec();
        }
        // Append directly to the trailer block (no blank line before SOB).
        let mut out = msg.to_vec();
        while out.ends_with(b"\n\n") {
            out.pop();
        }
        if !out.ends_with(b"\n") {
            out.push(b'\n');
        }
        out.extend_from_slice(sob_line.as_bytes());
        out.push(b'\n');
        return out;
    }

    // No trailer block yet: append a blank line, then SOB.
    let mut out = msg.to_vec();
    while out.ends_with(b"\n\n") {
        out.pop();
    }
    if !out.ends_with(b"\n") {
        out.push(b'\n');
    }
    out.push(b'\n');
    out.extend_from_slice(sob_line.as_bytes());
    out.push(b'\n');
    out
}

/// A configured trailer command runner: `(command, value, pass_argument)` -> trimmed stdout.
///
/// `pass_argument` is `true` for `trailer.<token>.cmd` (the value is bound as `$1`) and
/// `false` for the deprecated `trailer.<token>.command` (only the first `$ARG` is replaced).
/// `None` means the command failed; callers must treat that as Git's empty-string result.
pub(crate) type TrailerCommandRunner<'a> = dyn Fn(&str, &str, bool) -> Option<String> + 'a;

/// Applies `--trailer <arg>` entries in order to `msg` according to `cfg`.
///
/// This is the pure, in-process entry point: configured `trailer.*.command`/`.cmd` values
/// are ignored entirely (neither executed nor auto-added). Use
/// [`apply_trailers_with_runner`] when commands are configured.
pub(crate) fn apply_trailers_bytes(
    msg: &[u8],
    raw_trailers: &[String],
    cfg: &TrailerConfig,
) -> Vec<u8> {
    apply_trailers_impl(msg, raw_trailers, cfg, None)
}

/// Applies trailers with command-backed token rules, matching Git's `interpret-trailers`.
///
/// Before the explicit `--trailer` arguments, an empty-valued argument item is synthesized
/// for every configured `trailer.<token>.command` rule (Git 2.39.5 behavior), causing the
/// command to run once and its output to become the value. Explicit arguments run the command
/// again with their value (or the existing trailer value when the argument has none).
pub(crate) fn apply_trailers_with_runner(
    msg: &[u8],
    raw_trailers: &[String],
    cfg: &TrailerConfig,
    runner: &TrailerCommandRunner<'_>,
) -> Vec<u8> {
    apply_trailers_impl(msg, raw_trailers, cfg, Some(runner))
}

fn apply_trailers_impl(
    msg: &[u8],
    raw_trailers: &[String],
    cfg: &TrailerConfig,
    runner: Option<&TrailerCommandRunner<'_>>,
) -> Vec<u8> {
    let has_auto_command = runner.is_some()
        && cfg
            .token_rules
            .iter()
            .any(|rule| rule.command.is_some());
    if raw_trailers.is_empty() && !has_auto_command {
        return msg.to_vec();
    }

    let lines = split_lines_bytes(msg);
    let mut end = lines.len();
    while end > 0 && lines[end - 1].iter().all(|b| b.is_ascii_whitespace()) {
        end -= 1;
    }

    let tb_start = find_trailer_block_start(&lines[..end], cfg);
    let (body_lines, mut items): (&[&[u8]], Vec<ParsedTrailer>) = match tb_start {
        Some(start) => {
            let mut body_end = start;
            while body_end > 0 && lines[body_end - 1].iter().all(|b| b.is_ascii_whitespace()) {
                body_end -= 1;
            }
            let parsed = parse_existing_trailer_block(&lines[start..end], cfg);
            (&lines[..body_end], parsed)
        }
        None => (&lines[..end], Vec::new()),
    };

    // Git adds an empty-valued arg item for each configured `.command` (not `.cmd`) before
    // processing the command line, even when `command`/`cmd` precedence later runs `.cmd`.
    if runner.is_some() {
        for rule in &cfg.token_rules {
            if rule.command.is_some() {
                apply_trailer_arg(&mut items, rule.command_token(), "", cfg, runner);
            }
        }
    }

    for raw in raw_trailers {
        match split_cli_trailer_arg(raw, cfg) {
            Some((raw_tok, raw_val)) => {
                apply_trailer_arg(&mut items, raw_tok, raw_val, cfg, runner);
            }
            None => {
                // Fallback: append literal line at end if no separator found.
                items.push(ParsedTrailer {
                    token: String::new(),
                    value: String::new(),
                    raw_lines: vec![raw.as_bytes().to_vec()],
                });
            }
        }
    }

    // Reassemble message.
    let mut out = Vec::new();
    for line in body_lines {
        out.extend_from_slice(line);
        out.push(b'\n');
    }
    if !items.is_empty() {
        if !body_lines.is_empty() {
            out.push(b'\n');
        }
        for item in &items {
            for rl in &item.raw_lines {
                out.extend_from_slice(rl);
                out.push(b'\n');
            }
        }
    }
    out
}

fn parse_existing_trailer_block(para: &[&[u8]], cfg: &TrailerConfig) -> Vec<ParsedTrailer> {
    let mut items: Vec<ParsedTrailer> = Vec::new();
    for &line in para {
        if !items.is_empty() && !line.is_empty() && (line[0] == b' ' || line[0] == b'\t') {
            if let Some(last) = items.last_mut() {
                last.raw_lines.push(line.to_vec());
                if !last.value.is_empty() {
                    last.value.push(' ');
                }
                last.value
                    .push_str(String::from_utf8_lossy(line).trim());
            }
            continue;
        }
        if let Some((token, _sep, value)) = parse_trailer_line(line, cfg) {
            items.push(ParsedTrailer {
                token,
                value,
                raw_lines: vec![line.to_vec()],
            });
        } else {
            // Non-trailer line inside a recognized trailer block: keep intact as opaque item.
            items.push(ParsedTrailer {
                token: String::new(),
                value: String::new(),
                raw_lines: vec![line.to_vec()],
            });
        }
    }
    items
}

fn split_cli_trailer_arg<'a>(raw: &'a str, cfg: &TrailerConfig) -> Option<(&'a str, &'a str)> {
    // CLI `--trailer` accepts `=`, `:`, or any configured separator in `trailer.separators`.
    let bytes = raw.as_bytes();
    let idx = bytes
        .iter()
        .position(|&b| b == b'=' || b == b':' || cfg.is_separator(b))?;
    Some((&raw[..idx], &raw[idx + 1..]))
}

/// Applies one trailer argument (token/value) following Git's `apply_arg_*` state machine.
///
/// When the token has a configured command, the command is invoked *before* comparing
/// against existing trailers: `.cmd` receives the argument as `$1`, `.command` replaces the
/// first `$ARG`. A failed command behaves like Git's empty-string result, so it never panics
/// and still participates in `ifexists`/`ifmissing` decisions.
fn apply_trailer_arg(
    items: &mut Vec<ParsedTrailer>,
    raw_tok: &str,
    raw_val: &str,
    cfg: &TrailerConfig,
    runner: Option<&TrailerCommandRunner<'_>>,
) {
    let rule = cfg.find_rule(raw_tok);
    let (norm_tok, _) = cfg.format_trailer(raw_tok, "", rule);
    let val_trimmed = raw_val.trim().to_string();

    let where_ = rule.and_then(|r| r.where_).unwrap_or(cfg.default_where);
    let if_exists = rule
        .and_then(|r| r.if_exists)
        .unwrap_or(cfg.default_if_exists);
    let if_missing = rule
        .and_then(|r| r.if_missing)
        .unwrap_or(cfg.default_if_missing);
    let command = rule.and_then(TokenRule::command_spec);

    let run_command = |argument: &str| -> Option<String> {
        match (runner, command) {
            (Some(runner), Some((cmd, pass_argument))) => {
                Some(runner(cmd, argument, pass_argument).unwrap_or_default())
            }
            _ => None,
        }
    };

    let matching_indices: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, it)| !it.token.is_empty() && it.same_token(&norm_tok))
        .map(|(i, _)| i)
        .collect();

    if matching_indices.is_empty() {
        match if_missing {
            TrailerIfMissing::DoNothing => return,
            TrailerIfMissing::Add => {
                let value = run_command(&val_trimmed).unwrap_or(val_trimmed);
                let (_, line) = cfg.format_trailer(raw_tok, &value, rule);
                let new_item = ParsedTrailer {
                    token: norm_tok,
                    value,
                    raw_lines: vec![line.into_bytes()],
                };
                match where_ {
                    TrailerWhere::End | TrailerWhere::After => items.push(new_item),
                    TrailerWhere::Start | TrailerWhere::Before => items.insert(0, new_item),
                }
            }
        }
        return;
    }

    // Git scans backwards for `end`/`after` and forwards for `start`/`before`; the first
    // matching trailer in that direction supplies the default command argument.
    let source_idx = match where_ {
        TrailerWhere::End | TrailerWhere::After => *matching_indices.last().unwrap(),
        TrailerWhere::Start | TrailerWhere::Before => *matching_indices.first().unwrap(),
    };
    let command_arg = if val_trimmed.is_empty() {
        items[source_idx].value.clone()
    } else {
        val_trimmed.clone()
    };
    let value = run_command(&command_arg).unwrap_or(val_trimmed);
    let val_trimmed = value.clone();
    let (_, line) = cfg.format_trailer(raw_tok, &value, rule);
    let new_item = ParsedTrailer {
        token: norm_tok.clone(),
        value,
        raw_lines: vec![line.into_bytes()],
    };

    // Token already exists in trailer block.
    match if_exists {
        TrailerIfExists::DoNothing => {}
        TrailerIfExists::Replace => {
            // Remove all existing trailers with the same token, then insert at target location.
            let insert_after_orig = *matching_indices.last().unwrap();
            let insert_before_orig = *matching_indices.first().unwrap();
            let mut new_list: Vec<ParsedTrailer> = Vec::with_capacity(items.len());
            let mut insert_pos_after = 0usize;
            let mut insert_pos_before = None;
            for (idx, it) in items.drain(..).enumerate() {
                if !it.token.is_empty() && it.same_token(&norm_tok) {
                    if idx == insert_before_orig && insert_pos_before.is_none() {
                        insert_pos_before = Some(new_list.len());
                    }
                    if idx == insert_after_orig {
                        insert_pos_after = new_list.len();
                    }
                    continue;
                }
                new_list.push(it);
            }
            match where_ {
                TrailerWhere::End => new_list.push(new_item),
                TrailerWhere::Start => new_list.insert(0, new_item),
                TrailerWhere::After => new_list.insert(insert_pos_after, new_item),
                TrailerWhere::Before => {
                    new_list.insert(insert_pos_before.unwrap_or(0), new_item)
                }
            }
            *items = new_list;
        }
        TrailerIfExists::Add => {
            insert_at_where(items, &matching_indices, where_, new_item);
        }
        TrailerIfExists::AddIfDifferent => {
            let exists_exact = matching_indices
                .iter()
                .any(|&i| items[i].same_token_and_value(&norm_tok, &val_trimmed));
            if !exists_exact {
                insert_at_where(items, &matching_indices, where_, new_item);
            }
        }
        TrailerIfExists::AddIfDifferentNeighbor => {
            let neighbor_same = match where_ {
                TrailerWhere::End => items
                    .last()
                    .map_or(false, |it| it.same_token_and_value(&norm_tok, &val_trimmed)),
                TrailerWhere::Start => items
                    .first()
                    .map_or(false, |it| it.same_token_and_value(&norm_tok, &val_trimmed)),
                TrailerWhere::After => {
                    let last_idx = *matching_indices.last().unwrap();
                    items[last_idx].same_token_and_value(&norm_tok, &val_trimmed)
                }
                TrailerWhere::Before => {
                    let first_idx = *matching_indices.first().unwrap();
                    items[first_idx].same_token_and_value(&norm_tok, &val_trimmed)
                }
            };
            if !neighbor_same {
                insert_at_where(items, &matching_indices, where_, new_item);
            }
        }
    }
}

fn insert_at_where(
    items: &mut Vec<ParsedTrailer>,
    matching_indices: &[usize],
    where_: TrailerWhere,
    new_item: ParsedTrailer,
) {
    match where_ {
        TrailerWhere::End => items.push(new_item),
        TrailerWhere::Start => items.insert(0, new_item),
        TrailerWhere::After => {
            let pos = matching_indices.last().map_or(items.len(), |&i| i + 1);
            items.insert(pos, new_item);
        }
        TrailerWhere::Before => {
            let pos = matching_indices.first().copied().unwrap_or(0);
            items.insert(pos, new_item);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_from(text: &str) -> TrailerConfig {
        let c = Config::parse(text).unwrap();
        TrailerConfig::from_config(&c)
    }

    #[test]
    fn single_liner_with_colon_is_not_trailer_block() {
        let cfg = TrailerConfig::default();
        let out = append_signoff_bytes(
            b"hello: kitty\n",
            "Signed-off-by: C O Mitter <committer@example.com>",
            &cfg,
            false,
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "hello: kitty\n\nSigned-off-by: C O Mitter <committer@example.com>\n"
        );
    }

    #[test]
    fn signoff_respects_configured_trailer_token_in_mixed_paragraph() {
        let msg = b"subject\n\nnon-trailer line\nMyfooter: x\n";
        let default_cfg = TrailerConfig::default();
        let out_default = append_signoff_bytes(msg, "Signed-off-by: A <a@b>", &default_cfg, false);
        assert_eq!(
            String::from_utf8(out_default).unwrap(),
            "subject\n\nnon-trailer line\nMyfooter: x\n\nSigned-off-by: A <a@b>\n"
        );

        let custom_cfg = cfg_from("[trailer \"Myfooter\"]\n\tifexists = add\n");
        let out_custom = append_signoff_bytes(msg, "Signed-off-by: A <a@b>", &custom_cfg, false);
        assert_eq!(
            String::from_utf8(out_custom).unwrap(),
            "subject\n\nnon-trailer line\nMyfooter: x\nSigned-off-by: A <a@b>\n"
        );
    }

    #[test]
    fn trailers_where_ifexists_ifmissing_and_separators() {
        let base = b"hello\n\nSigned-off-by: C O Mitter <committer@example.com>\nSigned-off-by: C1 E1\nHelped-by: C2 E2\nReported-by: C3 E3\nMentored-by: C4 E4\n";

        let replace_cfg = cfg_from("[trailer]\n\tifexists = replace\n");
        let replaced = apply_trailers_bytes(
            base,
            &["Mentored-by: C4 E4".into(), "Helped-by: C3 E3".into()],
            &replace_cfg,
        );
        assert_eq!(
            String::from_utf8(replaced).unwrap(),
            "hello\n\nSigned-off-by: C O Mitter <committer@example.com>\nSigned-off-by: C1 E1\nReported-by: C3 E3\nMentored-by: C4 E4\nHelped-by: C3 E3\n"
        );

        let before_cfg = cfg_from("[trailer]\n\twhere = before\n");
        let before = apply_trailers_bytes(
            base,
            &["Mentored-by: C3 E3".into(), "Mentored-by: C2 E2".into()],
            &before_cfg,
        );
        assert_eq!(
            String::from_utf8(before).unwrap(),
            "hello\n\nSigned-off-by: C O Mitter <committer@example.com>\nSigned-off-by: C1 E1\nHelped-by: C2 E2\nReported-by: C3 E3\nMentored-by: C2 E2\nMentored-by: C3 E3\nMentored-by: C4 E4\n"
        );

        let sep_cfg =
            cfg_from("[trailer]\n\tseparators = \":=#\"\n[trailer \"bug\"]\n\tkey = \"Bug #\"\n");
        let bug = apply_trailers_bytes(b"I hate bug\n", &["bug = 42".into()], &sep_cfg);
        assert_eq!(String::from_utf8(bug).unwrap(), "I hate bug\n\nBug #42\n");
    }

    #[test]
    fn command_trailer_runs_with_arg_and_auto_adds_once() {
        let cfg = cfg_from(
            "[trailer \"report\"]\n\tkey = \"Reported-by: \"\n\tifexists = replace\n\tcommand = \"report-cmd\"\n",
        );
        let calls = std::cell::RefCell::new(Vec::new());
        let runner = |command: &str, value: &str, pass_argument: bool| {
            calls
                .borrow_mut()
                .push((command.to_string(), value.to_string(), pass_argument));
            Some(format!("from:{}", value))
        };
        let out = apply_trailers_with_runner(
            b"hello\n\nReported-by: C3 E3\n",
            &["report = author".into()],
            &cfg,
            &runner,
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "hello\n\nReported-by: from:author\n"
        );
        // The synthesized auto item runs first with the existing trailer value, then the
        // explicit argument reruns it with `author`; `.command` never passes argv.
        assert_eq!(
            calls.into_inner(),
            vec![
                ("report-cmd".to_string(), "C3 E3".to_string(), false),
                ("report-cmd".to_string(), "author".to_string(), false),
            ]
        );
    }

    #[test]
    fn cmd_takes_precedence_and_binds_value_as_argv() {
        let cfg = cfg_from(
            "[trailer \"fix\"]\n\tcmd = \"preferred-cmd\"\n\tcommand = \"deprecated-cmd\"\n",
        );
        let calls = std::cell::RefCell::new(Vec::new());
        let runner = |command: &str, value: &str, pass_argument: bool| {
            calls
                .borrow_mut()
                .push((command.to_string(), value.to_string(), pass_argument));
            Some(format!("{}:{}", command, value))
        };
        // Both knobs are configured, so Git still synthesizes the `.command` auto item; the
        // point is that every invocation (auto and explicit) executes `.cmd`, never `.command`.
        let out = apply_trailers_with_runner(b"subject\n", &["fix = HEAD".into()], &cfg, &runner);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("fix: preferred-cmd:HEAD"), "{text}");
        assert!(!text.contains("deprecated"), "{text}");
        for (command, _value, pass_argument) in calls.into_inner() {
            assert_eq!(command, "preferred-cmd");
            assert!(pass_argument);
        }
    }

    #[test]
    fn failing_command_yields_empty_value_without_panicking() {
        let cfg = cfg_from(
            "[trailer \"fix\"]\n\tkey = \"Fixes\"\n\tifexists = replace\n\tcommand = \"false\"\n",
        );
        let runner = |_command: &str, _value: &str, _pass_argument: bool| None;
        let out = apply_trailers_with_runner(
            b"hello\n\nFixes: Z\n",
            &["fix = HEAD".into()],
            &cfg,
            &runner,
        );
        assert_eq!(String::from_utf8(out).unwrap(), "hello\n\nFixes:\n");
    }

    #[test]
    fn pure_wrapper_ignores_configured_commands() {
        let cfg = cfg_from("[trailer \"fix\"]\n\tcommand = \"should-not-run\"\n");
        // No runner: the explicit value is used verbatim and no auto command item is created.
        assert_eq!(
            String::from_utf8(apply_trailers_bytes(b"subject\n", &["fix = HEAD".into()], &cfg))
                .unwrap(),
            "subject\n\nfix: HEAD\n"
        );
        assert_eq!(
            String::from_utf8(apply_trailers_bytes(b"subject\n", &[], &cfg)).unwrap(),
            "subject\n"
        );
    }
}
