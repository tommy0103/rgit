//! Repository aggregate: opens every subsystem the CLI needs for one invocation.
//!
//! The CLI is the only place that knows about all crates; each library crate only sees the
//! pieces it needs. Nothing in this module holds global state.

use crate::global::GlobalOpts;
use rgit_index_worktree::Index;
use rgit_odb_pack::Odb;
use rgit_refs_config::{Config, RefStore, RepoOverrides, RepoPaths};
use std::path::{Path, PathBuf};

/// A discovered repository plus its lazily opened subsystems.
#[derive(Debug)]
pub struct Repo {
    paths: RepoPaths,
    config: Config,
    odb: Odb,
    refs: RefStore,
}

impl Repo {
    /// Applies `-C <dir>` occurrences to the process working directory, in order.
    pub fn apply_chdirs(opts: &GlobalOpts) -> Result<(), String> {
        for dir in &opts.chdirs {
            std::env::set_current_dir(dir)
                .map_err(|e| format!("cannot change to '{}': {}", dir.display(), e))?;
        }
        Ok(())
    }

    /// Builds the discovery overrides from CLI flags and the environment.
    pub fn overrides(opts: &GlobalOpts) -> RepoOverrides {
        let git_dir = opts.git_dir.clone().or_else(|| {
            std::env::var_os("GIT_DIR").map(PathBuf::from)
        });
        let work_tree = opts.work_tree.clone().or_else(|| {
            std::env::var_os("GIT_WORK_TREE").map(PathBuf::from)
        });
        let ceiling_dirs = std::env::var("GIT_CEILING_DIRECTORIES")
            .map(|v| {
                v.split(':')
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        RepoOverrides {
            git_dir,
            work_tree,
            bare: opts.bare,
            ceiling_dirs,
        }
    }

    /// Discovers the repository from the current directory and opens every subsystem.
    pub fn open(opts: &GlobalOpts) -> Result<Repo, String> {
        Self::apply_chdirs(opts)?;
        let overrides = Self::overrides(opts);
        let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
        let paths = RepoPaths::discover(&cwd, &overrides).map_err(|e| e.to_string())?;
        let mut config = Config::load(paths.common_dir()).map_err(|e| e.to_string())?;
        for (key, value) in &opts.config_overrides {
            config.add_command_override(key, value.as_deref());
        }
        let odb = Odb::open_repo(&paths).map_err(|e| e.to_string())?;
        let refs = RefStore::open(&paths).map_err(|e| e.to_string())?;
        Ok(Repo {
            paths,
            config,
            odb,
            refs,
        })
    }

    /// Repository layout.
    pub fn paths(&self) -> &RepoPaths {
        &self.paths
    }

    /// Layered configuration with command-line overrides applied.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Mutable configuration (for `config --set` style commands).
    pub fn config_mut(&mut self) -> &mut Config {
        &mut self.config
    }

    /// Object database.
    pub fn odb(&self) -> &Odb {
        &self.odb
    }

    /// Mutable object database (for `refresh` after receiving a pack).
    pub fn odb_mut(&mut self) -> &mut Odb {
        &mut self.odb
    }

    /// Reference store.
    pub fn refs(&self) -> &RefStore {
        &self.refs
    }

    /// Reads the index for this worktree.
    pub fn index(&self) -> Result<Index, String> {
        Index::read(&self.paths.index_path()).map_err(|e| e.to_string())
    }

    /// Working tree root, or an error for a bare repository.
    pub fn work_tree(&self) -> Result<&Path, String> {
        self.paths
            .work_tree()
            .ok_or_else(|| "this operation must be run in a work tree".to_string())
    }
}
