//! `git bisect` state machine (`.git/BISECT_*` files plus a bisection walk).
//!
//! Hidden invariants:
//! - Persisted state strictly mirrors upstream Git's on-disk format:
//!   - `.git/BISECT_START`: original branch name (short name without `refs/heads/`) or detached
//!     40-hex commit OID.
//!   - `.git/BISECT_TERMS`: two lines (`bad\ngood\n` by default).
//!   - `.git/BISECT_LOG`: append-only bisect replay log.
//!   - `.git/BISECT_NAMES`: optional pathspecs (newline-terminated).
//!   - `.git/BISECT_EXPECTED_REV`: currently checked-out candidate OID.
//!   - `.git/BISECT_ANCESTORS_OK`: marker created once good/bad ancestry is validated.
//!   - `refs/bisect/bad`, `refs/bisect/good-<oid>`, `refs/bisect/skip-<oid>` via [`RefStore`].
//! - Candidate selection uses balanced-weight bisection over the commit DAG `bad ^good...`,
//!   minimizing `max(weight(c), total - weight(c))` (equivalently maximizing
//!   `min(weight(c), total - weight(c))`), skipping any commit marked `skip`, and identifying the
//!   unique first bad commit (or reporting skipped ambiguity when only skipped commits remain).

use crate::error::{Error, Result};
use crate::mergebase::is_ancestor;
use crate::revparse::peel;
use rgit_object::{Commit, ObjectId, ObjectKind};
use rgit_odb_pack::Odb;
use rgit_refs_config::{Head, RefName, RefStore, RefValue, RepoPaths};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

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

/// Outcome of inspecting the remaining bisect graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BisectStep {
    /// Need both at least one bad and one good commit before bisecting can pick a candidate.
    WaitingForBounds,
    /// Next commit to test, along with remaining revisions to test after it and estimated steps.
    Test {
        /// Candidate commit to test next.
        commit: ObjectId,
        /// Number of untested non-skipped revisions in the bisect range (excluding the good base).
        revisions_left: usize,
        /// Approximate remaining steps (`floor(log2(revisions_left))`).
        steps: usize,
    },
    /// Bisection converged on the unique first bad commit.
    FoundFirstBad(ObjectId),
    /// Only skipped commits remain as possible first bad commits.
    OnlySkippedLeft(Vec<ObjectId>),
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

    fn bisect_start_path(&self) -> PathBuf {
        self.repo.git_dir().join("BISECT_START")
    }

    fn bisect_terms_path(&self) -> PathBuf {
        self.repo.git_dir().join("BISECT_TERMS")
    }

    fn bisect_log_path(&self) -> PathBuf {
        self.repo.git_dir().join("BISECT_LOG")
    }

    fn bisect_names_path(&self) -> PathBuf {
        self.repo.git_dir().join("BISECT_NAMES")
    }

    fn bisect_expected_rev_path(&self) -> PathBuf {
        self.repo.git_dir().join("BISECT_EXPECTED_REV")
    }

    fn bisect_ancestors_ok_path(&self) -> PathBuf {
        self.repo.git_dir().join("BISECT_ANCESTORS_OK")
    }

    fn bisect_head_path(&self) -> PathBuf {
        self.repo.git_dir().join("BISECT_HEAD")
    }

    fn bisect_run_path(&self) -> PathBuf {
        self.repo.git_dir().join("BISECT_RUN")
    }

    fn read_terms(&self) -> Result<(String, String)> {
        match fs::read_to_string(self.bisect_terms_path()) {
            Ok(text) => {
                let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
                let bad_term = lines.next().unwrap_or("bad").to_string();
                let good_term = lines.next().unwrap_or("good").to_string();
                Ok((bad_term, good_term))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                Ok(("bad".to_string(), "good".to_string()))
            }
            Err(e) => Err(Error::Io(e)),
        }
    }

    fn append_log(&self, line: &str) -> Result<()> {
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.bisect_log_path())?;
        f.write_all(line.as_bytes())?;
        if !line.ends_with('\n') {
            f.write_all(b"\n")?;
        }
        Ok(())
    }

    fn commit_subject(&self, oid: &ObjectId) -> String {
        if let Ok(Some(obj)) = self.odb.read(oid) {
            if obj.kind() == ObjectKind::Commit {
                if let Ok(c) = Commit::parse(obj.data()) {
                    return c.subject();
                }
            }
        }
        String::new()
    }

    /// Reads the persisted state (`None` when no session is in progress).
    pub fn state(&self) -> Result<Option<BisectState>> {
        let start_text = match fs::read_to_string(self.bisect_start_path()) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::Io(e)),
        };
        let start_val = start_text.trim();
        let (start_branch, start_head) = if start_val.is_empty() {
            (None, None)
        } else if let Ok(oid) = ObjectId::from_hex(start_val) {
            // Detached start HEAD stored as 40-hex OID.
            (None, Some(oid))
        } else {
            let full_ref = if start_val.starts_with("refs/") {
                start_val.to_string()
            } else {
                format!("refs/heads/{}", start_val)
            };
            let head_oid = self.refs.resolve(&full_ref)?;
            (Some(start_val.to_string()), head_oid)
        };

        let (bad_term, good_term) = self.read_terms()?;
        let bad_ref = format!("refs/bisect/{}", bad_term);
        let good_prefix = format!("refs/bisect/{}-", good_term);
        let skip_prefix = "refs/bisect/skip-";

        let mut bad = Vec::new();
        let mut good = Vec::new();
        let mut skip = Vec::new();

        for entry in self.refs.list("refs/bisect/")? {
            let name = entry.name().as_str();
            let oid = match entry.value() {
                RefValue::Direct(id) => *id,
                RefValue::Symbolic(target) => match self.refs.resolve(target)? {
                    Some(id) => id,
                    None => continue,
                },
            };
            if name == bad_ref {
                bad.push(oid);
            } else if name.starts_with(&good_prefix) {
                good.push(oid);
            } else if name.starts_with(skip_prefix) {
                skip.push(oid);
            }
        }

        let current = match fs::read_to_string(self.bisect_expected_rev_path()) {
            Ok(s) => {
                let t = s.trim();
                if t.is_empty() {
                    self.refs.resolve("HEAD")?
                } else {
                    ObjectId::from_hex(t).ok().or(self.refs.resolve("HEAD")?)
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => self.refs.resolve("HEAD")?,
            Err(e) => return Err(Error::Io(e)),
        };

        Ok(Some(BisectState {
            start_head,
            start_branch,
            good,
            bad,
            skip,
            current,
        }))
    }

    /// Starts a session.
    ///
    /// Records `.git/BISECT_START`, `.git/BISECT_TERMS`, `.git/BISECT_NAMES`, and
    /// `.git/BISECT_LOG`. If `bad` and/or `good` commits are provided, records their
    /// `refs/bisect/{bad,good-*}` refs and detaches `HEAD` to the first candidate if both bounds
    /// are available.
    pub fn start(
        &self,
        bad: Option<ObjectId>,
        good: &[ObjectId],
        branch: Option<&str>,
    ) -> Result<()> {
        // Clean any previous bisect state cleanly before starting fresh.
        self.clean_state_files()?;

        let start_val = if let Some(b) = branch {
            let short = b.strip_prefix("refs/heads/").unwrap_or(b);
            short.to_string()
        } else {
            match self.refs.read_head()? {
                Head::Attached { refname, .. } => refname
                    .strip_prefix("refs/heads/")
                    .unwrap_or(&refname)
                    .to_string(),
                Head::Detached { id } => id.to_hex(),
                Head::Unborn { refname } => refname
                    .strip_prefix("refs/heads/")
                    .unwrap_or(&refname)
                    .to_string(),
            }
        };

        fs::write(self.bisect_start_path(), format!("{}\n", start_val))?;
        fs::write(self.bisect_terms_path(), "bad\ngood\n")?;
        fs::write(self.bisect_names_path(), "\n")?;
        fs::write(self.bisect_log_path(), "")?;

        let mut start_cmd = String::from("git bisect start");
        if let Some(bad_id) = bad {
            let peeled = self.peel_commit(&bad_id)?;
            self.write_bisect_ref("refs/bisect/bad", &peeled)?;
            let subj = self.commit_subject(&peeled);
            self.append_log(&format!("# bad: [{}] {}", peeled.to_hex(), subj))?;
            start_cmd.push_str(&format!(" '{}'", peeled.to_hex()));
        }
        for good_id in good {
            let peeled = self.peel_commit(good_id)?;
            let rname = format!("refs/bisect/good-{}", peeled.to_hex());
            self.write_bisect_ref(&rname, &peeled)?;
            let subj = self.commit_subject(&peeled);
            self.append_log(&format!("# good: [{}] {}", peeled.to_hex(), subj))?;
            start_cmd.push_str(&format!(" '{}'", peeled.to_hex()));
        }
        self.append_log(&start_cmd)?;

        // If both bounds were provided, validate ancestry and advance HEAD to the candidate.
        if bad.is_some() && !good.is_empty() {
            self.validate_ancestry()?;
            if let Some(cand) = self.next_candidate()? {
                self.checkout_candidate(&cand)?;
            }
        }

        Ok(())
    }

    /// Records a `good`, `bad`, or `skip` verdict for `commit` (defaults to current `HEAD`).
    pub fn mark(&self, verdict: &str, commit: Option<ObjectId>) -> Result<()> {
        if !self.bisect_start_path().exists() {
            return Err(Error::BadInput(
                "You need to start by \"git bisect start\"".to_string(),
            ));
        }

        let target = match commit {
            Some(id) => self.peel_commit(&id)?,
            None => {
                let head_id = self
                    .refs
                    .resolve("HEAD")?
                    .ok_or_else(|| Error::BadRevision("HEAD does not resolve to a commit".into()))?;
                self.peel_commit(&head_id)?
            }
        };

        let (bad_term, good_term) = self.read_terms()?;
        let normalized = verdict.trim();
        let kind = if normalized == bad_term || normalized == "bad" || normalized == "new" {
            "bad"
        } else if normalized == good_term || normalized == "good" || normalized == "old" {
            "good"
        } else if normalized == "skip" {
            "skip"
        } else {
            return Err(Error::BadInput(format!(
                "invalid bisect verdict '{}'; expected '{}', '{}', or 'skip'",
                verdict, bad_term, good_term
            )));
        };

        match kind {
            "bad" => {
                let ref_name = format!("refs/bisect/{}", bad_term);
                self.write_bisect_ref(&ref_name, &target)?;
                // If this commit was previously marked skip, drop the skip marker.
                let skip_ref = format!("refs/bisect/skip-{}", target.to_hex());
                self.delete_ref_if_exists(&skip_ref)?;
            }
            "good" => {
                let ref_name = format!("refs/bisect/{}-{}", good_term, target.to_hex());
                self.write_bisect_ref(&ref_name, &target)?;
                let skip_ref = format!("refs/bisect/skip-{}", target.to_hex());
                self.delete_ref_if_exists(&skip_ref)?;
            }
            "skip" => {
                let ref_name = format!("refs/bisect/skip-{}", target.to_hex());
                self.write_bisect_ref(&ref_name, &target)?;
            }
            _ => unreachable!(),
        }

        let subj = self.commit_subject(&target);
        self.append_log(&format!("# {}: [{}] {}", kind, target.to_hex(), subj))?;
        self.append_log(&format!("git bisect {} {}", kind, target.to_hex()))?;

        // Validate ancestry once both bad and good exist, and update BISECT_EXPECTED_REV/HEAD
        // when another candidate remains.
        if let Some(st) = self.state()? {
            if !st.bad.is_empty() && !st.good.is_empty() {
                self.validate_ancestry()?;
                match self.evaluate()? {
                    BisectStep::Test { commit: cand, .. } => {
                        self.checkout_candidate(&cand)?;
                    }
                    BisectStep::FoundFirstBad(first_bad) => {
                        let subj = self.commit_subject(&first_bad);
                        self.append_log(&format!(
                            "# first bad commit: [{}] {}",
                            first_bad.to_hex(),
                            subj
                        ))?;
                        fs::write(
                            self.bisect_expected_rev_path(),
                            format!("{}\n", first_bad.to_hex()),
                        )?;
                    }
                    BisectStep::OnlySkippedLeft(_) | BisectStep::WaitingForBounds => {}
                }
            }
        }

        Ok(())
    }

    /// Evaluates the current bisect graph and returns a rich [`BisectStep`] describing
    /// whether more bounds are needed, which commit to test next, whether the unique first
    /// bad commit has been found, or whether only skipped commits remain.
    pub fn evaluate(&self) -> Result<BisectStep> {
        let Some(state) = self.state()? else {
            return Err(Error::BadInput("no bisect session in progress".to_string()));
        };

        if state.bad.is_empty() || state.good.is_empty() {
            return Ok(BisectStep::WaitingForBounds);
        }

        let bad_id = state.bad[0];
        let good_set: HashSet<ObjectId> = state.good.iter().copied().collect();
        let skip_set: HashSet<ObjectId> = state.skip.iter().copied().collect();

        // Collect all commits excluded by any `good` commit (i.e. all ancestors of good commits,
        // including the good commits themselves).
        let excluded = self.collect_ancestors(&state.good)?;

        if excluded.contains(&bad_id) {
            return Err(Error::BadInput(format!(
                "bad commit {} is an ancestor of a good commit",
                bad_id
            )));
        }

        // Collect the active bisect subgraph: all commits reachable from `bad_id` that are NOT
        // in `excluded`.
        let mut parents_map: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
        let mut children_map: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
        let mut nodes: Vec<ObjectId> = Vec::new();
        let mut visited: HashSet<ObjectId> = HashSet::new();
        let mut queue: VecDeque<ObjectId> = VecDeque::new();

        visited.insert(bad_id);
        queue.push_back(bad_id);

        while let Some(cid) = queue.pop_front() {
            nodes.push(cid);
            let parents = self.commit_parents(&cid)?;
            let mut active_parents = Vec::new();
            for p in parents {
                if !excluded.contains(&p) {
                    active_parents.push(p);
                    children_map.entry(p).or_default().push(cid);
                    if visited.insert(p) {
                        queue.push_back(p);
                    }
                }
            }
            parents_map.insert(cid, active_parents);
        }

        let _ = good_set;
        let total = nodes.len();
        if total == 0 {
            return Ok(BisectStep::WaitingForBounds);
        }

        // If `bad_id` is the ONLY commit in `bad ^good...` (all of its parents are good/excluded),
        // then `bad_id` is the first bad commit!
        if total == 1 && nodes[0] == bad_id {
            return Ok(BisectStep::FoundFirstBad(bad_id));
        }

        // Compute exact ancestor-set sizes (weight = number of commits in the active subgraph
        // reachable from `c`, including `c` itself) for every node in `nodes`.
        // Since the active subgraph is a DAG, for each commit we compute its reachable bitset
        // or exact ancestor count in topological order (parents before children).
        let weights = compute_dag_weights(&nodes, &parents_map);

        // Candidates are all commits in the active subgraph other than `bad_id` itself
        // (since `bad_id` is already known bad).
        let mut testable: Vec<(ObjectId, usize)> = Vec::new();
        let mut skipped_remaining: Vec<ObjectId> = Vec::new();

        for &cid in &nodes {
            if cid == bad_id {
                continue;
            }
            if skip_set.contains(&cid) {
                skipped_remaining.push(cid);
                continue;
            }
            let w = *weights.get(&cid).unwrap_or(&1);
            // Distance from ideal half: `min(w, total - w)` is the guaranteed elimination count
            // (matches Git's `distance_direction` / `best_bisection`).
            let score = w.min(total.saturating_sub(w));
            testable.push((cid, score));
        }

        if testable.is_empty() {
            // Only skipped commits (plus `bad_id`) remain.
            let mut possible = skipped_remaining;
            possible.push(bad_id);
            possible.sort();
            return Ok(BisectStep::OnlySkippedLeft(possible));
        }

        // Pick the commit maximizing `min(weight, total - weight)`.
        // Deterministic tie-breaker: prefer higher weight (closer to halfway on the upper side),
        // then topological BFS order / OID.
        testable.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| {
                    let wa = weights.get(&a.0).copied().unwrap_or(0);
                    let wb = weights.get(&b.0).copied().unwrap_or(0);
                    wa.cmp(&wb)
                })
                .then_with(|| a.0.cmp(&b.0))
        });

        let best = testable[0].0;
        let revisions_left = testable.len();
        let steps = estimate_steps(revisions_left);

        Ok(BisectStep::Test {
            commit: best,
            revisions_left,
            steps,
        })
    }

    /// Computes the next candidate commit to test.
    ///
    /// Returns:
    /// - `Ok(Some(candidate))` when there is a commit to test next, or when bisection has
    ///   converged on the unique first bad commit (note: callers wanting to distinguish "keep
    ///   testing" from "found first bad" can call [`Bisect::evaluate`] or [`Bisect::first_bad`]).
    ///   Wait — specifically: returns `Ok(Some(cand))` while testing continues, and `Ok(None)`
    ///   once converged (or when bounds are incomplete / only skipped commits remain).
    ///   Let's check: when converged to first bad, [`Bisect::first_bad`] returns `Ok(Some(bad))`
    ///   while `next_candidate()` returns `Ok(None)` because there is no further commit to test!
    pub fn next_candidate(&self) -> Result<Option<ObjectId>> {
        match self.evaluate()? {
            BisectStep::Test { commit, .. } => Ok(Some(commit)),
            BisectStep::FoundFirstBad(_)
            | BisectStep::OnlySkippedLeft(_)
            | BisectStep::WaitingForBounds => Ok(None),
        }
    }

    /// Returns `Ok(Some(oid))` if bisection has converged on the unique first bad commit.
    pub fn first_bad(&self) -> Result<Option<ObjectId>> {
        match self.evaluate()? {
            BisectStep::FoundFirstBad(oid) => Ok(Some(oid)),
            _ => Ok(None),
        }
    }

    /// Ends the session, restoring the original `HEAD` and cleaning `.git/BISECT_*` and
    /// `refs/bisect/*`.
    pub fn reset(&self) -> Result<()> {
        let start_text = match fs::read_to_string(self.bisect_start_path()) {
            Ok(s) => Some(s),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(Error::Io(e)),
        };

        if let Some(text) = start_text {
            let start_val = text.trim();
            if !start_val.is_empty() {
                let head_ref = RefName::from_raw("HEAD");
                if let Ok(oid) = ObjectId::from_hex(start_val) {
                    self.refs
                        .update_no_deref(&head_ref, &oid, None, Some("bisect: reset"))?;
                } else {
                    let full_ref = if start_val.starts_with("refs/") {
                        start_val.to_string()
                    } else {
                        format!("refs/heads/{}", start_val)
                    };
                    self.refs
                        .set_symbolic(&head_ref, &full_ref, Some("bisect: reset"))?;
                }
            }
        }

        self.clean_state_files()?;
        Ok(())
    }

    fn clean_state_files(&self) -> Result<()> {
        for path in [
            self.bisect_start_path(),
            self.bisect_terms_path(),
            self.bisect_log_path(),
            self.bisect_names_path(),
            self.bisect_expected_rev_path(),
            self.bisect_ancestors_ok_path(),
            self.bisect_head_path(),
            self.bisect_run_path(),
        ] {
            match fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(Error::Io(e)),
            }
        }

        // Remove all `refs/bisect/*` references.
        for entry in self.refs.list("refs/bisect/")? {
            let _ = self.refs.delete(entry.name(), None);
        }

        // Prune empty `refs/bisect` directory if left behind.
        let bisect_refs_dir = self.repo.git_dir().join("refs").join("bisect");
        if bisect_refs_dir.is_dir() {
            let _ = fs::remove_dir(&bisect_refs_dir);
        }

        Ok(())
    }

    fn write_bisect_ref(&self, name: &str, oid: &ObjectId) -> Result<()> {
        let rname = RefName::new(name)?;
        self.refs.update_no_deref(&rname, oid, None, None)?;
        Ok(())
    }

    fn delete_ref_if_exists(&self, name: &str) -> Result<()> {
        let rname = RefName::new(name)?;
        if self.refs.read(name)?.is_some() {
            self.refs.delete(&rname, None)?;
        }
        Ok(())
    }

    fn checkout_candidate(&self, cand: &ObjectId) -> Result<()> {
        fs::write(
            self.bisect_expected_rev_path(),
            format!("{}\n", cand.to_hex()),
        )?;
        let head_ref = RefName::from_raw("HEAD");
        self.refs
            .update_no_deref(&head_ref, cand, None, Some("bisect: moving HEAD"))?;
        Ok(())
    }

    fn validate_ancestry(&self) -> Result<()> {
        if self.bisect_ancestors_ok_path().exists() {
            return Ok(());
        }
        if let Some(st) = self.state()? {
            if let Some(&bad_id) = st.bad.first() {
                for &good_id in &st.good {
                    if is_ancestor(self.odb, &bad_id, &good_id)? {
                        return Err(Error::BadInput(format!(
                            "bad commit {} is an ancestor of good commit {}",
                            bad_id, good_id
                        )));
                    }
                }
                // Check if at least one good commit is an ancestor of bad; if so, mark
                // BISECT_ANCESTORS_OK (matching Git).
                for &good_id in &st.good {
                    if is_ancestor(self.odb, &good_id, &bad_id)? {
                        fs::write(self.bisect_ancestors_ok_path(), "")?;
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    fn peel_commit(&self, id: &ObjectId) -> Result<ObjectId> {
        peel(self.odb, id, ObjectKind::Commit)?
            .ok_or_else(|| Error::BadRevision(format!("object {} is not a commit", id)))
    }

    fn commit_parents(&self, id: &ObjectId) -> Result<Vec<ObjectId>> {
        let obj = self
            .odb
            .read(id)?
            .ok_or_else(|| Error::BadRevision(format!("commit {} not found", id)))?;
        if obj.kind() != ObjectKind::Commit {
            return Err(Error::BadRevision(format!(
                "object {} is {}, expected commit",
                id,
                obj.kind()
            )));
        }
        let commit = Commit::parse(obj.data())?;
        Ok(commit.parents().to_vec())
    }

    fn collect_ancestors(&self, roots: &[ObjectId]) -> Result<HashSet<ObjectId>> {
        let mut seen = HashSet::new();
        let mut queue = VecDeque::new();
        for &r in roots {
            if seen.insert(r) {
                queue.push_back(r);
            }
        }
        while let Some(cid) = queue.pop_front() {
            for p in self.commit_parents(&cid)? {
                if seen.insert(p) {
                    queue.push_back(p);
                }
            }
        }
        Ok(seen)
    }
}

/// Computes exact ancestor-set sizes within the active DAG (`nodes`, `parents_map`) using
/// topological processing with compact bitsets (`Vec<u64>`).
fn compute_dag_weights(
    nodes: &[ObjectId],
    parents_map: &HashMap<ObjectId, Vec<ObjectId>>,
) -> HashMap<ObjectId, usize> {
    let n = nodes.len();
    let idx_of: HashMap<ObjectId, usize> =
        nodes.iter().enumerate().map(|(i, &id)| (id, i)).collect();

    // Build in-degree (number of active parents) and child adjacency for Kahn's topo sort
    // from oldest (0 active parents) to newest (`bad_id`).
    let mut in_deg = vec![0usize; n];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, id) in nodes.iter().enumerate() {
        if let Some(ps) = parents_map.get(id) {
            for p in ps {
                if let Some(&pi) = idx_of.get(p) {
                    in_deg[i] += 1;
                    children[pi].push(i);
                }
            }
        }
    }

    let words = n.div_ceil(64);
    let mut reach: Vec<Vec<u64>> = vec![vec![0u64; words]; n];
    let mut queue = VecDeque::new();
    for (i, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            queue.push_back(i);
        }
    }

    while let Some(u) = queue.pop_front() {
        reach[u][u / 64] |= 1u64 << (u % 64);
        for &v in &children[u] {
            for w in 0..words {
                reach[v][w] |= reach[u][w];
            }
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push_back(v);
            }
        }
    }

    let mut weights = HashMap::with_capacity(n);
    for (i, &id) in nodes.iter().enumerate() {
        let count: usize = reach[i].iter().map(|w| w.count_ones() as usize).sum();
        weights.insert(id, count);
    }
    weights
}

fn estimate_steps(revisions_left: usize) -> usize {
    if revisions_left <= 1 {
        0
    } else {
        (usize::BITS - 1 - revisions_left.leading_zeros()) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgit_object::{Signature, Timestamp, Tree};
    use rgit_refs_config::RepoOverrides;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_repo() -> (PathBuf, RepoPaths, Odb, RefStore) {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rgit_bisect_test_{}_{}",
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        let git_dir = dir.join(".git");
        fs::create_dir_all(git_dir.join("objects")).unwrap();
        fs::create_dir_all(git_dir.join("refs/heads")).unwrap();
        fs::write(git_dir.join("HEAD"), "ref: refs/heads/main\n").unwrap();

        let repo = RepoPaths::discover(&dir, &RepoOverrides::default()).unwrap();
        let odb = Odb::open_repo(&repo).unwrap();
        let refs = RefStore::open(&repo).unwrap();
        (dir, repo, odb, refs)
    }

    fn make_commit(odb: &Odb, parents: Vec<ObjectId>, msg: &str, ts: i64) -> ObjectId {
        let tree_id = odb.write(ObjectKind::Tree, &Tree::new().serialize()).unwrap();
        let sig = Signature::new("Test", "test@example.com", Timestamp::new(ts, 0));
        let commit = Commit::new(tree_id, parents, sig.clone(), sig, vec![], format!("{}\n", msg));
        odb.write(ObjectKind::Commit, &commit.serialize()).unwrap()
    }

    #[test]
    fn bisect_only_skipped_left_reports_ambiguous_candidates() {
        let (dir, repo, odb, refs) = temp_repo();
        let c0 = make_commit(&odb, vec![], "c0", 1_700_000_000);
        let c1 = make_commit(&odb, vec![c0], "c1", 1_700_000_060);
        let c2 = make_commit(&odb, vec![c1], "c2", 1_700_000_120);
        let main_ref = RefName::new("refs/heads/main").unwrap();
        refs.update(&main_ref, &c2, None, None).unwrap();

        let bisect = Bisect::open(&repo, &odb, &refs);
        bisect.start(Some(c2), &[c0], None).unwrap();
        assert_eq!(bisect.next_candidate().unwrap(), Some(c1));
        bisect.mark("skip", Some(c1)).unwrap();

        assert_eq!(bisect.next_candidate().unwrap(), None);
        assert_eq!(bisect.first_bad().unwrap(), None);
        match bisect.evaluate().unwrap() {
            BisectStep::OnlySkippedLeft(mut possible) => {
                possible.sort();
                let mut expected = vec![c1, c2];
                expected.sort();
                assert_eq!(possible, expected);
            }
            other => panic!("expected OnlySkippedLeft, got {:?}", other),
        }

        // Now marking c1 good resolves the ambiguity and converges to c2.
        bisect.mark("good", Some(c1)).unwrap();
        assert_eq!(bisect.first_bad().unwrap(), Some(c2));

        bisect.reset().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bisect_linear_history_converges_and_resets_cleanly() {
        let (dir, repo, odb, refs) = temp_repo();

        // Build linear history c0 -> c1 -> c2 -> ... -> c9 (10 commits).
        // Bug introduced in c6 (so c0..=c5 good, c6..=c9 bad).
        let mut commits = Vec::new();
        for i in 0..10 {
            let parents = if i == 0 { vec![] } else { vec![commits[i - 1]] };
            let cid = make_commit(&odb, parents, &format!("c{}", i), 1_700_000_000 + i as i64 * 60);
            commits.push(cid);
        }
        let main_ref = RefName::new("refs/heads/main").unwrap();
        refs.update(&main_ref, &commits[9], None, None).unwrap();

        let bisect = Bisect::open(&repo, &odb, &refs);
        assert!(bisect.state().unwrap().is_none());

        // Start bisect with bad = c9, good = c0.
        bisect.start(Some(commits[9]), &[commits[0]], None).unwrap();

        // Verify persisted files and refs.
        assert_eq!(
            fs::read_to_string(repo.git_dir().join("BISECT_START")).unwrap().trim(),
            "main"
        );
        assert!(repo.git_dir().join("BISECT_TERMS").is_file());
        assert!(repo.git_dir().join("BISECT_LOG").is_file());
        assert!(repo.git_dir().join("BISECT_ANCESTORS_OK").is_file());
        assert_eq!(
            refs.resolve("refs/bisect/bad").unwrap(),
            Some(commits[9])
        );
        assert_eq!(
            refs.resolve(&format!("refs/bisect/good-{}", commits[0].to_hex())).unwrap(),
            Some(commits[0])
        );

        let st = bisect.state().unwrap().unwrap();
        assert_eq!(st.start_branch.as_deref(), Some("main"));
        assert_eq!(st.start_head, Some(commits[9]));
        assert_eq!(st.bad, vec![commits[9]]);
        assert_eq!(st.good, vec![commits[0]]);

        // Drive the bisection loop using `mark(verdict, None)` (defaulting to current HEAD)
        // to verify HEAD-defaulting behavior matches `git bisect good`/`git bisect bad`.
        let mut steps = 0;
        let first_bad_idx = 6usize;
        while let Some(cand) = bisect.next_candidate().unwrap() {
            steps += 1;
            assert!(steps <= 5, "binary search over 9 commits should take <= 4 steps");
            assert_eq!(refs.resolve("HEAD").unwrap(), Some(cand));
            let idx = commits.iter().position(|c| c == &cand).unwrap();
            let verdict = if idx >= first_bad_idx { "bad" } else { "good" };
            bisect.mark(verdict, None).unwrap();
        }

        assert_eq!(bisect.first_bad().unwrap(), Some(commits[first_bad_idx]));
        assert_eq!(
            bisect.evaluate().unwrap(),
            BisectStep::FoundFirstBad(commits[first_bad_idx])
        );

        // Reset restores HEAD to refs/heads/main and removes all BISECT_* files and refs/bisect/*.
        bisect.reset().unwrap();
        assert!(bisect.state().unwrap().is_none());
        assert!(!repo.git_dir().join("BISECT_START").exists());
        assert!(!repo.git_dir().join("BISECT_LOG").exists());
        assert!(!repo.git_dir().join("BISECT_EXPECTED_REV").exists());
        assert!(refs.list("refs/bisect/").unwrap().is_empty());
        assert_eq!(
            refs.read_head().unwrap(),
            Head::Attached {
                refname: "refs/heads/main".to_string(),
                id: commits[9],
            }
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bisect_handles_skip_and_merge_dag() {
        let (dir, repo, odb, refs) = temp_repo();

        // Build a diamond + linear tail:
        // c0 -> c1 -> c2 -> c4 (merge of c2 and c3) -> c5
        //        \-> c3 ---/
        // Bug introduced at c3.
        let c0 = make_commit(&odb, vec![], "c0", 1_700_000_000);
        let c1 = make_commit(&odb, vec![c0], "c1", 1_700_000_060);
        let c2 = make_commit(&odb, vec![c1], "c2", 1_700_000_120);
        let c3 = make_commit(&odb, vec![c1], "c3", 1_700_000_180);
        let c4 = make_commit(&odb, vec![c2, c3], "c4", 1_700_000_240);
        let c5 = make_commit(&odb, vec![c4], "c5", 1_700_000_300);

        // Start from detached HEAD at c5.
        let head_ref = RefName::from_raw("HEAD");
        refs.update_no_deref(&head_ref, &c5, None, None).unwrap();

        let bisect = Bisect::open(&repo, &odb, &refs);
        bisect.start(None, &[], None).unwrap();
        bisect.mark("bad", Some(c5)).unwrap();
        bisect.mark("good", Some(c0)).unwrap();

        // Skip the first chosen candidate, verify skip ref is persisted and another candidate is offered.
        let first_cand = bisect.next_candidate().unwrap().unwrap();
        bisect.mark("skip", Some(first_cand)).unwrap();
        let st = bisect.state().unwrap().unwrap();
        assert_eq!(st.skip, vec![first_cand]);

        let second_cand = bisect.next_candidate().unwrap().unwrap();
        assert_ne!(second_cand, first_cand);

        // Complete the bisection where bad commits are {c3, c4, c5}.
        let bad_set: HashSet<ObjectId> = [c3, c4, c5].into_iter().collect();
        while let Some(cand) = bisect.next_candidate().unwrap() {
            let verdict = if bad_set.contains(&cand) { "bad" } else { "good" };
            bisect.mark(verdict, Some(cand)).unwrap();
        }

        match bisect.evaluate().unwrap() {
            BisectStep::FoundFirstBad(fb) => assert_eq!(fb, c3),
            BisectStep::OnlySkippedLeft(possible) => {
                // Only possible if c3 itself was the one we skipped.
                assert_eq!(first_cand, c3);
                assert!(possible.contains(&c3));
            }
            other => panic!("unexpected bisect step: {:?}", other),
        }

        // Reset restores detached HEAD to c5.
        bisect.reset().unwrap();
        assert_eq!(refs.read_head().unwrap(), Head::Detached { id: c5 });
        assert!(refs.list("refs/bisect/").unwrap().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bisect_rejects_bad_ancestor_of_good() {
        let (dir, repo, odb, refs) = temp_repo();
        let c0 = make_commit(&odb, vec![], "c0", 1_700_000_000);
        let c1 = make_commit(&odb, vec![c0], "c1", 1_700_000_060);
        let main_ref = RefName::new("refs/heads/main").unwrap();
        refs.update(&main_ref, &c1, None, None).unwrap();

        let bisect = Bisect::open(&repo, &odb, &refs);
        let err = bisect.start(Some(c0), &[c1], None);
        assert!(err.is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
