//! `git bisect` state machine (`.git/BISECT_*` files plus a bisection walk).

use crate::error::{Error, Result};
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::{RefStore, RepoPaths};

/// Persisted bisect state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BisectState {
    /// Original `HEAD` commit when bisecting started.
    pub start_head: Option<ObjectId>,
    /// Branch name bisect started from.
    pub start_branch: Option<String>,
    /// Known-good commits.
    pub good: Vec<ObjectId>,
    /// Known-bad commits.
    pub bad: Vec<ObjectId>,
    /// Skipped commits.
    pub skip: Vec<ObjectId>,
    /// Currently checked-out candidate.
    pub current: Option<ObjectId>,
}

/// Bisection session bound to a repository.
#[derive(Debug)]
pub struct Bisect<'a> {
    repo: &'a RepoPaths,
    odb: &'a Odb,
    refs: &'a RefStore,
}

impl<'a> Bisect<'a> {
    /// Opens (or creates) a bisect session.
    pub fn open(repo: &'a RepoPaths, odb: &'a Odb, refs: &'a RefStore) -> Self {
        Bisect { repo, odb, refs }
    }

    /// Reads the persisted state (`None` when no session is in progress).
    pub fn state(&self) -> Result<Option<BisectState>> {
        Err(Error::Unimplemented("Bisect::state"))
    }

    /// Starts a session.
    pub fn start(&self, _bad: Option<ObjectId>, _good: &[ObjectId], _branch: Option<&str>) -> Result<()> {
        Err(Error::Unimplemented("Bisect::start"))
    }

    /// Records a good/bad/skip verdict for `commit` (defaults to `HEAD`).
    pub fn mark(&self, _verdict: &str, _commit: Option<ObjectId>) -> Result<()> {
        Err(Error::Unimplemented("Bisect::mark"))
    }

    /// Computes the next candidate commit to test.
    pub fn next_candidate(&self) -> Result<Option<ObjectId>> {
        Err(Error::Unimplemented("Bisect::next_candidate"))
    }

    /// Ends the session, restoring the original `HEAD`.
    pub fn reset(&self) -> Result<()> {
        let _ = (self.repo, self.odb, self.refs);
        Err(Error::Unimplemented("Bisect::reset"))
    }
}
