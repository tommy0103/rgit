//! Remotes and refspecs.

use crate::error::{Error, Result};
use rgit_refs_config::Config;

/// A parsed refspec (`[+]<src>:<dst>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefSpec {
    /// Force update (`+` prefix).
    pub force: bool,
    /// Source pattern (`refs/heads/*`, a single ref, or empty for delete).
    pub src: String,
    /// Destination pattern (`refs/remotes/origin/*`, a single ref, or empty).
    pub dst: String,
    /// True when the source side contains a `*`.
    pub wildcard: bool,
    /// True when the refspec only deletes (`:` with empty src).
    pub negative: bool,
}

impl RefSpec {
    /// True when this refspec deletes the destination.
    pub fn is_delete(&self) -> bool {
        self.src.is_empty() && !self.dst.is_empty()
    }

    /// Maps `refname` through this refspec, or `None` when it does not match.
    pub fn map(&self, _refname: &str) -> Option<String> {
        None
    }
}

/// Parses a refspec string.
pub fn parse_refspec(_spec: &str) -> Result<RefSpec> {
    Err(Error::Unimplemented("parse_refspec"))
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
    pub fn from_config(_config: &Config, _name: &str) -> Result<Option<Remote>> {
        Err(Error::Unimplemented("Remote::from_config"))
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
        let source = if self.push.is_empty() { &self.fetch } else { &self.push };
        let mut out = Vec::new();
        for s in source {
            out.push(parse_refspec(s)?);
        }
        Ok(out)
    }
}
