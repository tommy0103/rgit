//! Conflict representation produced by the merge engine.

/// Why a path conflicted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConflictKind {
    /// Both sides changed the same region differently.
    Content,
    /// Both sides added the same path with different content.
    AddAdd,
    /// One side modified a path the other side deleted.
    ModifyDelete,
    /// Both sides renamed the same path differently.
    RenameRename,
    /// One side renamed a path the other side deleted.
    RenameDelete,
    /// A path became a directory on one side and a file on the other.
    DirectoryFile,
    /// Symlink/file or gitlink/file type change.
    TypeChange,
    /// Submodule gitlink changed on both sides.
    Submodule,
}

/// One conflicted path, ready to be written into the index as stages 1/2/3.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictPath {
    /// Repository-relative path.
    pub path: Vec<u8>,
    /// Why it conflicted.
    pub kind: ConflictKind,
    /// Base blob id (stage 1), when applicable.
    pub base: Option<rgit_object::ObjectId>,
    /// Ours blob id (stage 2), when applicable.
    pub ours: Option<rgit_object::ObjectId>,
    /// Theirs blob id (stage 3), when applicable.
    pub theirs: Option<rgit_object::ObjectId>,
    /// Base mode (stage 1).
    pub base_mode: Option<u32>,
    /// Ours mode (stage 2).
    pub ours_mode: Option<u32>,
    /// Theirs mode (stage 3).
    pub theirs_mode: Option<u32>,
    /// Human-readable description, as printed by upstream.
    pub message: String,
}
