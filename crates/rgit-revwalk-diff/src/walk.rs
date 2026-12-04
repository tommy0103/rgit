//! Lazy commit-graph walking.

use crate::error::{Error, Result};
use rgit_object::ObjectId;
use rgit_odb_pack::Odb;
use rgit_refs_config::Pathspec;

/// Output ordering for a revision walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Committer date, newest first (default).
    CommitDate,
    /// Author date, newest first.
    AuthorDate,
    /// Topological order (children before parents).
    Topo,
    /// Reverse of the selected order.
    Reverse,
}

/// A bounded, lazy commit walker.
///
/// Commits are pulled from the object database on demand through a priority queue; the walker
/// never materializes the full history and never reads more pack data than the commits it
/// actually yields (plus their parent headers).
#[derive(Debug)]
pub struct RevWalk<'a> {
    odb: &'a Odb,
    order: Order,
    max_count: Option<usize>,
    first_parent: bool,
    pathspec: Option<Pathspec>,
    include: Vec<ObjectId>,
    exclude: Vec<ObjectId>,
}

impl<'a> RevWalk<'a> {
    /// Creates a walker over `odb`.
    pub fn new(odb: &'a Odb) -> Self {
        RevWalk {
            odb,
            order: Order::CommitDate,
            max_count: None,
            first_parent: false,
            pathspec: None,
            include: Vec::new(),
            exclude: Vec::new(),
        }
    }

    /// Object database the walker reads from.
    pub fn odb(&self) -> &Odb {
        self.odb
    }

    /// Adds a positive tip.
    pub fn push(&mut self, id: ObjectId) -> &mut Self {
        self.include.push(id);
        self
    }

    /// Adds a negative tip (boundary).
    pub fn hide(&mut self, id: ObjectId) -> &mut Self {
        self.exclude.push(id);
        self
    }

    /// Selects the output order.
    pub fn set_order(&mut self, order: Order) -> &mut Self {
        self.order = order;
        self
    }

    /// Current order.
    pub fn order(&self) -> Order {
        self.order
    }

    /// Limits the number of yielded commits (`-n`).
    pub fn set_max_count(&mut self, max: Option<usize>) -> &mut Self {
        self.max_count = max;
        self
    }

    /// Follow only first parents (`--first-parent`).
    pub fn set_first_parent(&mut self, on: bool) -> &mut Self {
        self.first_parent = on;
        self
    }

    /// Restricts and simplifies history by pathspec (`-- <path>`).
    pub fn set_pathspec(&mut self, pathspec: Option<Pathspec>) -> &mut Self {
        self.pathspec = pathspec;
        self
    }

    /// Resets all tips and options to the initial state.
    pub fn reset(&mut self) {
        self.include.clear();
        self.exclude.clear();
        self.max_count = None;
        self.first_parent = false;
        self.pathspec = None;
        self.order = Order::CommitDate;
    }

    /// Collects every commit reachable from the tips, honouring boundaries.
    ///
    /// Implementations should stream via [`RevWalk::next`] internally; this is a convenience
    /// for callers that genuinely need the whole set (e.g. `rev-list --count`).
    pub fn collect_all(&mut self) -> Result<Vec<ObjectId>> {
        let mut out = Vec::new();
        while let Some(id) = self.next()? {
            out.push(id);
        }
        Ok(out)
    }

    /// Yields the next commit, or `None` when the walk is exhausted.
    pub fn next(&mut self) -> Result<Option<ObjectId>> {
        let _ = (self.odb, self.order, self.max_count, self.first_parent);
        let _ = (&self.pathspec, &self.include, &self.exclude);
        Err(Error::Unimplemented("RevWalk::next"))
    }
}
