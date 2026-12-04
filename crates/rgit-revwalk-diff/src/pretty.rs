//! Pretty-printing of commits and tags (`log --format=`, `show`, `for-each-ref`).

use crate::error::{Error, Result};
use rgit_object::{Commit, ObjectId, Tag};

/// Formatting options shared by `log`, `show` and `for-each-ref`.
#[derive(Clone, Debug)]
pub struct PrettyOptions {
    /// Number of hex characters for abbreviated ids (`--abbrev=<n>`).
    pub abbrev: usize,
    /// Date format name (`--date=`): `default`, `iso`, `iso-strict`, `rfc`, `short`, `raw`, ...
    pub date_format: String,
    /// Render dates in the commit's own timezone instead of the local one.
    pub use_commit_tz: bool,
    /// Apply mailmap to identities (requires a mailmap source supplied by the caller).
    pub mailmap: bool,
}

impl Default for PrettyOptions {
    fn default() -> Self {
        PrettyOptions {
            abbrev: 7,
            date_format: "default".to_string(),
            use_commit_tz: false,
            mailmap: false,
        }
    }
}

/// Expands a `--format=` / `--pretty=` placeholder string for `commit`.
///
/// Placeholders include `%H %h %T %t %P %p %an %ae %ad %aD %ar %at %ai %aI %cn %ce %cd %ct %ci
/// %s %f %b %B %N %e %n %% %x00` and `%C(...)` colour directives.
pub fn format_commit(
    _commit: &Commit,
    _format: &str,
    _options: &PrettyOptions,
    _resolved: Option<&ObjectId>,
) -> Result<String> {
    Err(Error::Unimplemented("format_commit"))
}

/// Expands a `--format=` string for an annotated tag.
pub fn format_tag(_tag: &Tag, _format: &str, _options: &PrettyOptions) -> Result<String> {
    Err(Error::Unimplemented("format_tag"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_pretty_options() {
        let o = PrettyOptions::default();
        assert_eq!(o.abbrev, 7);
        assert_eq!(o.date_format, "default");
        assert!(!o.use_commit_tz);
    }
}
