//! Whitespace rule parsing, line checking/fixing, blank-at-EOF helpers,
//! `--inaccurate-eof` fixup, and worktree<->git EOL clean/smudge filters for
//! `git apply`.
//!
//! Resolves per-path `.gitattributes` via
//! [`crate::cmd::pathspec::load_repo_attributes_for_pathspec`] and delegates
//! checkin CRLF cleaning to
//! [`crate::cli_util::clean_crlf_for_checkin_with_cr_check`].

use crate::cli_util::{clean_crlf_for_checkin_with_cr_check, CliError};
use crate::cmd::apply_engine::{path_to_slash_bytes, path_to_slash_string, ResolvedPatch};
use crate::cmd::pathspec::load_repo_attributes_for_pathspec;
use crate::repo::Repo;
use rgit_index_worktree::Index;
use rgit_odb_pack::Odb;
use rgit_refs_config::{AttributeStack, AttributeValue, Config};
use rgit_revwalk_diff::LineKind;
use std::fs;
use std::path::Path;

/// Policy for handling whitespace errors during `git apply`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WhitespaceAction {
    Nowarn,
    Warn,
    Fix,
    Error,
    ErrorAll,
}

impl WhitespaceAction {
    pub(crate) fn parse(s: &str) -> Result<Self, CliError> {
        match s {
            "nowarn" => Ok(WhitespaceAction::Nowarn),
            "warn" => Ok(WhitespaceAction::Warn),
            "fix" | "strip" => Ok(WhitespaceAction::Fix),
            "error" => Ok(WhitespaceAction::Error),
            "error-all" => Ok(WhitespaceAction::ErrorAll),
            other => Err(CliError::fatal(format!(
                "unrecognized whitespace option '{}'",
                other
            ))),
        }
    }

    pub(crate) fn is_error(self) -> bool {
        matches!(self, WhitespaceAction::Error | WhitespaceAction::ErrorAll)
    }
}

/// Effective whitespace rules for a single path (combining `core.whitespace` and
/// `.gitattributes` `whitespace` attributes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WsRule {
    pub blank_at_eol: bool,
    pub blank_at_eof: bool,
    pub space_before_tab: bool,
    pub indent_with_non_tab: bool,
    pub tab_in_indent: bool,
    pub cr_at_eol: bool,
    pub tab_width: usize,
}

impl Default for WsRule {
    fn default() -> Self {
        WsRule {
            blank_at_eol: true,
            blank_at_eof: true,
            space_before_tab: true,
            indent_with_non_tab: false,
            tab_in_indent: false,
            cr_at_eol: false,
            tab_width: 8,
        }
    }
}

impl WsRule {
    /// Returns a rule with all checks disabled and the given `tab_width`.
    pub(crate) fn disabled(tab_width: usize) -> Self {
        WsRule {
            blank_at_eol: false,
            blank_at_eof: false,
            space_before_tab: false,
            indent_with_non_tab: false,
            tab_in_indent: false,
            cr_at_eol: false,
            tab_width: tab_width.clamp(1, 64),
        }
    }

    /// Applies a comma-separated whitespace rule specification (as in `core.whitespace`
    /// or `.gitattributes` `whitespace=...`).
    pub(crate) fn apply_spec(&mut self, spec: &str) {
        for raw in spec.split(',') {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            let (neg, name) = match tok.strip_prefix('-') {
                Some(rest) => (true, rest.trim()),
                None => (false, tok),
            };
            if let Some(tw) = name.strip_prefix("tabwidth=") {
                if !neg {
                    if let Ok(n) = tw.trim().parse::<usize>() {
                        if (1..=64).contains(&n) {
                            self.tab_width = n;
                        }
                    }
                }
                continue;
            }
            match name {
                "blank-at-eol" => self.blank_at_eol = !neg,
                "blank-at-eof" => self.blank_at_eof = !neg,
                "trailing-space" | "trailing" | "trail" => {
                    self.blank_at_eol = !neg;
                    self.blank_at_eof = !neg;
                }
                "space-before-tab" | "space-before" | "space" => self.space_before_tab = !neg,
                "indent-with-non-tab" | "indent" => self.indent_with_non_tab = !neg,
                "tab-in-indent" | "tab" => self.tab_in_indent = !neg,
                "cr-at-eol" => self.cr_at_eol = !neg,
                _ => {}
            }
        }
    }

    /// Parses the repository-wide baseline rule from `core.whitespace`.
    pub(crate) fn from_config(config: &Config) -> Self {
        let mut rule = WsRule::default();
        if let Some(raw) = config.get("core.whitespace") {
            rule.apply_spec(&raw);
        }
        rule
    }

    /// Resolves the effective rule for `rel_path` according to upstream Git's
    /// `whitespace_rule()` precedence:
    /// - `whitespace` unset (`-whitespace`): all rules disabled.
    /// - `whitespace` set (bare `whitespace`): default rules + `indent-with-non-tab`,
    ///   inheriting `tab_width` from `core.whitespace`.
    /// - `whitespace=<spec>`: starts from [`WsRule::default()`] (tabwidth 8) and applies
    ///   `<spec>` (ignoring `core.whitespace`).
    /// - unspecified (`!whitespace` or no match): falls back to `core.whitespace`.
    pub(crate) fn for_path(
        config: &Config,
        attrs: Option<&AttributeStack>,
        rel_path: &[u8],
    ) -> Self {
        let base = Self::from_config(config);
        let Some(stack) = attrs else {
            return base;
        };
        match stack.get(rel_path, "whitespace") {
            AttributeValue::Unspecified => base,
            AttributeValue::Unset => Self::disabled(base.tab_width),
            AttributeValue::Set => WsRule {
                blank_at_eol: true,
                blank_at_eof: true,
                space_before_tab: true,
                indent_with_non_tab: true,
                tab_in_indent: false,
                cr_at_eol: false,
                tab_width: base.tab_width,
            },
            AttributeValue::Value(spec) => {
                let mut r = WsRule::default();
                r.apply_spec(&spec);
                r
            }
        }
    }
}

/// Per-line whitespace error flags reported by [`ws_check_line`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WsErrorFlags {
    pub blank_at_eol: bool,
    pub space_before_tab: bool,
    pub indent_with_non_tab: bool,
    pub tab_in_indent: bool,
}

impl WsErrorFlags {
    pub(crate) fn any(self) -> bool {
        self.blank_at_eol
            || self.space_before_tab
            || self.indent_with_non_tab
            || self.tab_in_indent
    }

    pub(crate) fn describe(self) -> &'static str {
        if self.blank_at_eol {
            "trailing whitespace"
        } else if self.tab_in_indent {
            "tab in indent"
        } else if self.space_before_tab {
            "space before tab in indent"
        } else {
            "indent with spaces"
        }
    }
}

/// Accumulator for whitespace diagnostics across a `git apply` invocation.
#[derive(Clone, Debug, Default)]
pub(crate) struct WsReport {
    pub errors: usize,
    pub suppressed: usize,
}

impl WsReport {
    pub(crate) fn record(
        &mut self,
        action: WhitespaceAction,
        quiet: bool,
        path_disp: &str,
        line_no: usize,
        msg: &str,
    ) {
        self.errors += 1;
        if quiet {
            return;
        }
        if action == WhitespaceAction::ErrorAll || self.errors <= 5 {
            eprintln!("{}:{}: {}.", path_disp, line_no, msg);
        } else {
            self.suppressed += 1;
        }
    }

    pub(crate) fn finish_summary(&self, quiet: bool) {
        if !quiet && self.suppressed > 0 {
            eprintln!(
                "warning: squelched {} whitespace error{}",
                self.suppressed,
                if self.suppressed == 1 { "" } else { "s" }
            );
        }
    }

    pub(crate) fn into_error_if_fatal(&self, action: WhitespaceAction) -> Result<(), CliError> {
        if self.errors > 0 && action.is_error() {
            return Err(CliError::fail(format!(
                "{} line{} add{} whitespace errors.",
                self.errors,
                if self.errors == 1 { "" } else { "s" },
                if self.errors == 1 { "s" } else { "" }
            )));
        }
        Ok(())
    }
}

/// Shared whitespace & EOL conversion context for a `git apply` run.
#[derive(Clone, Debug)]
pub(crate) struct ApplyWsContext {
    config: Config,
    attrs: Option<AttributeStack>,
    pub action: WhitespaceAction,
    pub quiet: bool,
}

impl ApplyWsContext {
    pub(crate) fn new(
        repo: Option<&Repo>,
        config: &Config,
        index: Option<&Index>,
        action: WhitespaceAction,
        quiet: bool,
    ) -> Self {
        let attrs = load_apply_attributes(repo, index);
        ApplyWsContext {
            config: config.clone(),
            attrs,
            action,
            quiet,
        }
    }

    /// Resolves the effective [`WsRule`] for repository-relative `rel_path`.
    pub(crate) fn rule_for_path(&self, rel_path: &[u8]) -> WsRule {
        WsRule::for_path(&self.config, self.attrs.as_ref(), rel_path)
    }

    /// Cleans worktree bytes to canonical Git representation (CRLF -> LF when enabled by
    /// `.gitattributes` / `core.autocrlf`, respecting `has_cr_in_index` for `text=auto`).
    pub(crate) fn convert_worktree_to_git(
        &self,
        rel_path: &[u8],
        data: &[u8],
        index: Option<&Index>,
        odb: Option<&Odb>,
    ) -> Vec<u8> {
        convert_worktree_to_git(&self.config, self.attrs.as_ref(), rel_path, data, index, odb)
    }

    /// Smudges canonical Git bytes to worktree representation (LF -> CRLF when enabled by
    /// `eol=crlf`, `text`/`text=auto` + `core.eol=CRLF`, or `core.autocrlf=true`).
    pub(crate) fn convert_git_to_worktree(&self, rel_path: &[u8], data: &[u8]) -> Vec<u8> {
        convert_git_to_worktree(&self.config, self.attrs.as_ref(), rel_path, data)
    }
}

/// Loads `.gitattributes` for `git apply` using the shared
/// [`load_repo_attributes_for_pathspec`] helper.
pub(crate) fn load_apply_attributes(
    repo: Option<&Repo>,
    index: Option<&Index>,
) -> Option<AttributeStack> {
    let repo = repo?;
    load_repo_attributes_for_pathspec(repo, index, None).ok()
}

/// Returns `true` if `line` (already stripped of `\n`) consists solely of whitespace
/// (`' '`, `'\t'`, or `'\r'`), matching upstream Git's `ws_blank_line()`.
pub(crate) fn is_blank_line(line: &[u8]) -> bool {
    line.iter().all(|&b| matches!(b, b' ' | b'\t' | b'\r'))
}

#[inline]
fn is_eol_ws(b: u8, cr_at_eol: bool) -> bool {
    b == b' ' || b == b'\t' || (!cr_at_eol && b == b'\r')
}

/// Checks a single line (without trailing `\n`) against `rule`.
pub(crate) fn ws_check_line(line: &[u8], rule: &WsRule) -> WsErrorFlags {
    let mut flags = WsErrorFlags::default();

    let eff_len = if rule.cr_at_eol && line.ends_with(b"\r") {
        line.len() - 1
    } else {
        line.len()
    };
    let eff = &line[..eff_len];

    let mut trailing_start = eff_len;
    while trailing_start > 0 && is_eol_ws(eff[trailing_start - 1], rule.cr_at_eol) {
        trailing_start -= 1;
    }
    if rule.blank_at_eol && trailing_start < eff_len {
        flags.blank_at_eol = true;
    }

    let indent_limit = if rule.blank_at_eol {
        trailing_start
    } else {
        eff_len
    };
    let mut indent_end = 0usize;
    while indent_end < indent_limit && matches!(eff[indent_end], b' ' | b'\t') {
        indent_end += 1;
    }

    let tw = rule.tab_width.max(1);
    let mut consecutive_spaces = 0usize;
    for &b in &eff[..indent_end] {
        if b == b' ' {
            consecutive_spaces += 1;
            if rule.indent_with_non_tab && consecutive_spaces >= tw {
                flags.indent_with_non_tab = true;
            }
        } else {
            // b == b'\t'
            if rule.tab_in_indent {
                flags.tab_in_indent = true;
            }
            if rule.space_before_tab && consecutive_spaces > 0 {
                flags.space_before_tab = true;
            }
            consecutive_spaces = 0;
        }
    }

    flags
}

/// Fixes whitespace errors on a single line (without trailing `\n`) according to `rule`,
/// leaving non-violating lines untouched and guaranteeing idempotence under [`ws_check_line`].
pub(crate) fn ws_fix_line(line: &[u8], rule: &WsRule) -> Vec<u8> {
    let preserve_cr = rule.cr_at_eol && line.ends_with(b"\r");
    let eff = if preserve_cr {
        &line[..line.len() - 1]
    } else {
        line
    };

    let body_end = if rule.blank_at_eol {
        let mut end = eff.len();
        while end > 0 && is_eol_ws(eff[end - 1], rule.cr_at_eol) {
            end -= 1;
        }
        end
    } else {
        eff.len()
    };
    let body = &eff[..body_end];

    let mut indent_end = 0usize;
    while indent_end < body.len() && matches!(body[indent_end], b' ' | b'\t') {
        indent_end += 1;
    }
    let indent = &body[..indent_end];
    let rest = &body[indent_end..];
    let tw = rule.tab_width.max(1);

    let mut out = Vec::with_capacity(body.len() + usize::from(preserve_cr) + tw);

    if indent_end == 0 {
        out.extend_from_slice(body);
    } else if rule.tab_in_indent {
        let mut col = 0usize;
        for &b in indent {
            if b == b'\t' {
                let n = tw - (col % tw);
                out.resize(out.len() + n, b' ');
                col += n;
            } else {
                out.push(b' ');
                col += 1;
            }
        }
        out.extend_from_slice(rest);
    } else if rule.space_before_tab || rule.indent_with_non_tab {
        let mut consecutive_spaces = 0usize;
        for &b in indent {
            if b == b' ' {
                consecutive_spaces += 1;
                if rule.indent_with_non_tab && consecutive_spaces == tw {
                    out.push(b'\t');
                    consecutive_spaces = 0;
                }
            } else {
                // b == b'\t'
                if rule.space_before_tab && consecutive_spaces > 0 {
                    let tabs = (consecutive_spaces / tw) + 1;
                    out.resize(out.len() + tabs, b'\t');
                    consecutive_spaces = 0;
                } else {
                    out.resize(out.len() + consecutive_spaces, b' ');
                    consecutive_spaces = 0;
                    out.push(b'\t');
                }
            }
        }
        out.resize(out.len() + consecutive_spaces, b' ');
        out.extend_from_slice(rest);
    } else {
        out.extend_from_slice(body);
    }

    if preserve_cr {
        out.push(b'\r');
    }
    out
}

/// Inspects (and, for `WhitespaceAction::Fix`, rewrites) added lines in all resolved patches
/// according to per-path whitespace rules, recording any diagnostics in `report`.
pub(crate) fn inspect_and_fix_patch_whitespace(
    patches: &mut [ResolvedPatch],
    reverse: bool,
    ws_ctx: &ApplyWsContext,
    report: &mut WsReport,
) {
    if ws_ctx.action == WhitespaceAction::Nowarn {
        return;
    }
    let added_kind = if reverse {
        LineKind::Removed
    } else {
        LineKind::Added
    };

    for rp in patches.iter_mut() {
        if rp.patch.is_binary {
            continue;
        }
        let target_rel = if reverse {
            rp.old_rel.as_deref().or(rp.new_rel.as_deref())
        } else {
            rp.new_rel.as_deref().or(rp.old_rel.as_deref())
        };
        let path_bytes = target_rel.map(path_to_slash_bytes).unwrap_or_default();
        let path_disp = target_rel.map(path_to_slash_string).unwrap_or_default();
        let rule = ws_ctx.rule_for_path(&path_bytes);

        for hunk in &mut rp.patch.hunks {
            let mut line_no = if reverse {
                hunk.old_start
            } else {
                hunk.new_start
            };
            for line in &mut hunk.lines {
                if line.kind == added_kind {
                    let flags = ws_check_line(&line.content, &rule);
                    if flags.any() {
                        if ws_ctx.action == WhitespaceAction::Fix {
                            line.content = ws_fix_line(&line.content, &rule);
                        } else {
                            report.record(
                                ws_ctx.action,
                                ws_ctx.quiet,
                                &path_disp,
                                line_no,
                                flags.describe(),
                            );
                        }
                    }
                    line_no += 1;
                } else if line.kind == LineKind::Context {
                    line_no += 1;
                }
            }
        }
    }
}

/// Handles `--inaccurate-eof` by reconciling missing `\ No newline at end of file` markers
/// against the target worktree file.
pub(crate) fn apply_inaccurate_eof_fixup(
    patches: &mut [ResolvedPatch],
    work_tree: &Path,
    reverse: bool,
    ignore_whitespace: bool,
) {
    for rp in patches.iter_mut() {
        let Some(last_hunk) = rp.patch.hunks.last_mut() else {
            continue;
        };
        let target_rel = if reverse {
            rp.new_rel.as_deref().or(rp.old_rel.as_deref())
        } else {
            rp.old_rel.as_deref().or(rp.new_rel.as_deref())
        };
        let Some(rel) = target_rel else {
            continue;
        };
        let Ok(file_bytes) = fs::read(work_tree.join(rel)) else {
            continue;
        };
        let file_lines = count_lines_no_nl(&file_bytes);
        let hunk_end = last_hunk.old_start.saturating_sub(1) + last_hunk.old_count;
        if hunk_end < file_lines {
            continue;
        }
        if last_hunk.no_nl_old || last_hunk.no_nl_new {
            continue;
        }
        let has_nl = file_bytes.ends_with(b"\n");
        if ignore_whitespace && has_nl {
            last_hunk.no_nl_new = true;
        } else {
            last_hunk.no_nl_old = true;
            last_hunk.no_nl_new = true;
        }
    }
}

fn count_lines_no_nl(raw: &[u8]) -> usize {
    if raw.is_empty() {
        return 0;
    }
    let mut count = raw.iter().filter(|&&b| b == b'\n').count();
    if !raw.ends_with(b"\n") {
        count += 1;
    }
    count
}

/// Cleans worktree bytes to canonical Git format (CRLF -> LF when enabled by `.gitattributes`
/// or `core.autocrlf`), lazily inspecting the existing stage-0 index blob for `\r` when
/// automatic conversion (`text=auto`, `crlf=auto`, or `core.autocrlf`) applies.
pub(crate) fn convert_worktree_to_git(
    config: &Config,
    attrs: Option<&AttributeStack>,
    rel_path: &[u8],
    data: &[u8],
    index: Option<&Index>,
    odb: Option<&Odb>,
) -> Vec<u8> {
    if !data.windows(2).any(|w| w == b"\r\n") {
        return data.to_vec();
    }
    clean_crlf_for_checkin_with_cr_check(config, attrs, rel_path, data, || {
        let (Some(idx), Some(store)) = (index, odb) else {
            return false;
        };
        idx.get(rel_path, 0)
            .filter(|e| !e.flags().intent_to_add())
            .is_some_and(|e| {
                store
                    .read(e.id())
                    .ok()
                    .flatten()
                    .is_some_and(|obj| obj.data().contains(&b'\r'))
            })
    })
    .unwrap_or_else(|| data.to_vec())
}

/// Smudges canonical Git bytes to worktree format (LF -> CRLF when enabled by `eol=crlf`,
/// `text`/`text=auto`/`crlf`/`crlf=auto` + `core.eol=CRLF`, or `core.autocrlf=true`).
pub(crate) fn convert_git_to_worktree(
    config: &Config,
    attrs: Option<&AttributeStack>,
    rel_path: &[u8],
    data: &[u8],
) -> Vec<u8> {
    if !data.contains(&b'\n') {
        return data.to_vec();
    }

    let text_attr = attrs
        .map(|s| s.get(rel_path, "text"))
        .unwrap_or(AttributeValue::Unspecified);
    let crlf_attr = attrs
        .map(|s| s.get(rel_path, "crlf"))
        .unwrap_or(AttributeValue::Unspecified);
    let eol_attr = attrs
        .map(|s| s.get(rel_path, "eol"))
        .unwrap_or(AttributeValue::Unspecified);

    // `-text` or unspecified `text` with `-crlf` disables EOL conversion.
    if matches!(text_attr, AttributeValue::Unset)
        || (matches!(text_attr, AttributeValue::Unspecified)
            && matches!(crlf_attr, AttributeValue::Unset))
    {
        return data.to_vec();
    }

    let autocrlf = config.get("core.autocrlf").unwrap_or_default();
    let core_eol_crlf = config
        .get("core.eol")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("crlf"));

    let output_crlf = |auto_mode: bool| -> Option<bool> {
        // Explicit `eol=` attribute overrides `core.autocrlf` / `core.eol`.
        if let AttributeValue::Value(ref v) = eol_attr {
            if v.eq_ignore_ascii_case("lf") {
                return None;
            }
            if v.eq_ignore_ascii_case("crlf") {
                return Some(false);
            }
        }
        if autocrlf.eq_ignore_ascii_case("true") {
            Some(auto_mode)
        } else if autocrlf.eq_ignore_ascii_case("input") {
            None
        } else if core_eol_crlf {
            Some(auto_mode)
        } else {
            None
        }
    };

    // Determine whether to convert and whether auto-mode binary/CR guards apply.
    let auto_mode_opt: Option<bool> = match (&text_attr, &crlf_attr, &eol_attr) {
        (_, _, AttributeValue::Value(v)) if v.eq_ignore_ascii_case("lf") => None,
        (_, _, AttributeValue::Value(v)) if v.eq_ignore_ascii_case("crlf") => Some(false),
        (AttributeValue::Set, _, _) | (_, AttributeValue::Set, _) => output_crlf(false),
        (AttributeValue::Value(v), _, _) if v.eq_ignore_ascii_case("auto") => output_crlf(true),
        (_, AttributeValue::Value(v), _) if v.eq_ignore_ascii_case("auto") => output_crlf(true),
        _ => {
            if autocrlf.eq_ignore_ascii_case("true") {
                Some(true)
            } else {
                None
            }
        }
    };

    let Some(is_auto) = auto_mode_opt else {
        return data.to_vec();
    };

    if is_auto {
        let is_binary = data[..data.len().min(8000)].contains(&0);
        if is_binary || data.contains(&b'\r') {
            return data.to_vec();
        }
    }

    let mut out = Vec::with_capacity(data.len() + 32);
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' && (i == 0 || data[i - 1] != b'\r') {
            out.push(b'\r');
        }
        out.push(b);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ws_rule_for_path_precedence() {
        let cfg = Config::parse("[core]\n\twhitespace = -trailing,indent,tabwidth=4\n").unwrap();
        let mut attrs = AttributeStack::new();
        attrs.add_rules(
            Path::new(""),
            concat!(
                "/* whitespace=blank-at-eol\n",
                "sub/* whitespace=-blank-at-eol\n",
                "none.txt -whitespace\n",
                "set.txt whitespace\n",
            ),
        );

        // `sub/file1` matches `sub/* whitespace=-blank-at-eol`: starts from default (tw=8),
        // disables blank-at-eol, leaves blank-at-eof & space-before-tab enabled.
        let r_sub = WsRule::for_path(&cfg, Some(&attrs), b"sub/file1");
        assert!(!r_sub.blank_at_eol);
        assert!(r_sub.blank_at_eof);
        assert!(r_sub.space_before_tab);
        assert!(!r_sub.indent_with_non_tab);
        assert_eq!(r_sub.tab_width, 8);

        // `-whitespace` disables all rules.
        let r_none = WsRule::for_path(&cfg, Some(&attrs), b"none.txt");
        assert!(!r_none.blank_at_eol);
        assert!(!r_none.blank_at_eof);
        assert!(!r_none.space_before_tab);
        assert!(!r_none.indent_with_non_tab);
        assert!(!r_none.tab_in_indent);

        // Bare `whitespace` enables default + indent-with-non-tab with config tabwidth.
        let r_set = WsRule::for_path(&cfg, Some(&attrs), b"set.txt");
        assert!(r_set.blank_at_eol);
        assert!(r_set.blank_at_eof);
        assert!(r_set.space_before_tab);
        assert!(r_set.indent_with_non_tab);
        assert!(!r_set.tab_in_indent);
        assert_eq!(r_set.tab_width, 4);

        // Unmatched path falls back to `core.whitespace`.
        let r_other = WsRule::for_path(&cfg, Some(&attrs), b"dir/a/b.txt");
        assert!(!r_other.blank_at_eol);
        assert!(!r_other.blank_at_eof);
        assert!(r_other.indent_with_non_tab);
        assert_eq!(r_other.tab_width, 4);
    }

    #[test]
    fn ws_check_and_fix_matrix_idempotent() {
        let samples: &[(&[u8], &str)] = &[
            (b"An SP in an ordinary line\tand a HT.", ""),
            (b"\tA HT (%).", "%"),
            (b" \tA SP and a HT (@%).", "@%"),
            (b" \t A SP, a HT and a SP (@%).", "@%"),
            (b"       Seven SP.", ""),
            (b"        Eight SP (#).", "#"),
            (b"       \tSeven SP and a HT (@%).", "@%"),
            (b"        \tEight SP and a HT (@#%).", "@#%"),
            (b"       \t Seven SP, a HT and a SP (@%).", "@%"),
            (b"        \t Eight SP, a HT and a SP (@#%).", "@#%"),
            (b"               Fifteen SP (#).", "#"),
            (b"               \tFifteen SP and a HT (@#%).", "@#%"),
            (b"                Sixteen SP (#=).", "#="),
            (b"                \tSixteen SP and a HT (@#%=).", "@#%="),
            (b"     a  Five SP, a non WS, two SP.", ""),
            (b"A line with a (!) trailing SP ", "!"),
            (b"A line with a (!) trailing HT\t", "!"),
        ];

        for &t in &[false, true] {
            for &s in &[false, true] {
                for &i in &[false, true] {
                    for &h in &[false, true] {
                        if i && h {
                            continue;
                        }
                        for &tw in &[8usize, 16usize] {
                            let rule = WsRule {
                                blank_at_eol: t,
                                blank_at_eof: t,
                                space_before_tab: s,
                                indent_with_non_tab: i,
                                tab_in_indent: h,
                                cr_at_eol: false,
                                tab_width: tw,
                            };
                            for &(line, marks) in samples {
                                let expect_hit = (t && marks.contains('!'))
                                    || (s && marks.contains('@'))
                                    || (i && tw == 8 && marks.contains('#'))
                                    || (i && tw == 16 && marks.contains('='))
                                    || (h && marks.contains('%'));
                                let flags = ws_check_line(line, &rule);
                                assert_eq!(
                                    flags.any(),
                                    expect_hit,
                                    "check mismatch for {:?} under {:?}",
                                    String::from_utf8_lossy(line),
                                    rule
                                );
                                let fixed = ws_fix_line(line, &rule);
                                assert_eq!(
                                    fixed != line,
                                    expect_hit,
                                    "fix change mismatch for {:?} under {:?}: got {:?}",
                                    String::from_utf8_lossy(line),
                                    rule,
                                    String::from_utf8_lossy(&fixed)
                                );
                                assert!(
                                    !ws_check_line(&fixed, &rule).any(),
                                    "fixed line still fails check: {:?} -> {:?} under {:?}",
                                    String::from_utf8_lossy(line),
                                    String::from_utf8_lossy(&fixed),
                                    rule
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ws_cr_at_eol_behavior() {
        let mut r = WsRule::default();
        assert!(ws_check_line(b"hello\r", &r).blank_at_eol);
        assert_eq!(ws_fix_line(b"hello\r", &r), b"hello");

        r.cr_at_eol = true;
        assert!(!ws_check_line(b"hello\r", &r).any());
        assert_eq!(ws_fix_line(b"hello\r", &r), b"hello\r");
        assert!(ws_check_line(b"hello  \r", &r).blank_at_eol);
        assert_eq!(ws_fix_line(b"hello  \r", &r), b"hello\r");
        assert_eq!(ws_fix_line(b"   \r", &r), b"\r");
        assert!(is_blank_line(b"   \r"));
        assert!(is_blank_line(b"\r"));
    }

    #[test]
    fn eol_smudge_text_auto_with_core_eol_crlf() {
        let cfg = Config::parse("[core]\n\teol = CRLF\n").unwrap();
        let mut attrs = AttributeStack::new();
        attrs.add_rules(Path::new(""), "one text=auto\nbin -text\nlf eol=lf\n");

        assert_eq!(
            convert_git_to_worktree(&cfg, Some(&attrs), b"one", b"a\nb\n"),
            b"a\r\nb\r\n"
        );
        // Existing CR in repo blob disables auto smudge.
        assert_eq!(
            convert_git_to_worktree(&cfg, Some(&attrs), b"one", b"a\r\nb\r\n"),
            b"a\r\nb\r\n"
        );
        // `-text` and `eol=lf` never convert.
        assert_eq!(
            convert_git_to_worktree(&cfg, Some(&attrs), b"bin", b"a\n"),
            b"a\n"
        );
        assert_eq!(
            convert_git_to_worktree(&cfg, Some(&attrs), b"lf", b"a\n"),
            b"a\n"
        );
    }
}
