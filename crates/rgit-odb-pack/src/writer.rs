//! Packfile v2 writing with sliding-window delta compression and `.idx` v2 generation.

use crate::error::{Error, Result};
use rgit_object::{ObjectId, ObjectKind};
use std::path::{Path, PathBuf};

/// Tunables for pack writing.
#[derive(Clone, Debug)]
pub struct PackWriterOptions {
    /// Number of candidate base objects kept in the sliding delta window.
    pub window: usize,
    /// Maximum delta chain depth.
    pub depth: usize,
    /// Minimum object size worth delta-compressing.
    pub min_delta_size: usize,
    /// zlib level used for object payloads.
    pub compression_level: rgit_hash_zlib::CompressionLevel,
    /// Emit `OFS_DELTA` (true) or `REF_DELTA` (false) entries.
    pub use_ofs_delta: bool,
}

impl Default for PackWriterOptions {
    fn default() -> Self {
        PackWriterOptions {
            window: 10,
            depth: 50,
            min_delta_size: 64,
            compression_level: rgit_hash_zlib::CompressionLevel::Default,
            use_ofs_delta: true,
        }
    }
}

/// Result of finishing a pack.
#[derive(Clone, Debug)]
pub struct PackWriteResult {
    /// Path of the generated `.pack`.
    pub pack_path: PathBuf,
    /// Path of the generated `.idx`.
    pub idx_path: PathBuf,
    /// Number of objects written.
    pub object_count: u32,
    /// Total `.pack` size in bytes.
    pub pack_bytes: u64,
}

/// Streaming packfile v2 writer.
#[derive(Debug)]
pub struct PackWriter {
    options: PackWriterOptions,
    out_dir: PathBuf,
}

impl PackWriter {
    /// Creates a writer that will place `<name>.pack` / `<name>.idx` inside `out_dir`.
    pub fn new(out_dir: impl Into<PathBuf>, options: PackWriterOptions) -> Self {
        PackWriter {
            options,
            out_dir: out_dir.into(),
        }
    }

    /// Writer options.
    pub fn options(&self) -> &PackWriterOptions {
        &self.options
    }

    /// Target directory.
    pub fn out_dir(&self) -> &Path {
        &self.out_dir
    }

    /// Stages one object; the writer decides later whether to delta it.
    pub fn add(&mut self, _kind: ObjectKind, _id: ObjectId, _payload: &[u8]) -> Result<()> {
        Err(Error::Unimplemented("PackWriter::add"))
    }

    /// Stages every object in an existing database (used by `repack`).
    pub fn add_from_odb(&mut self, _odb: &crate::odb::Odb, _ids: &[ObjectId]) -> Result<()> {
        Err(Error::Unimplemented("PackWriter::add_from_odb"))
    }

    /// Writes the pack + index atomically and returns the resulting paths.
    pub fn finish(self) -> Result<PackWriteResult> {
        Err(Error::Unimplemented("PackWriter::finish"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_options_are_bounded() {
        let o = PackWriterOptions::default();
        assert!(o.window > 0 && o.window <= 64);
        assert!(o.depth > 0 && o.depth <= 128);
        assert!(o.use_ofs_delta);
    }

    #[test]
    fn writer_reports_target_dir() {
        let w = PackWriter::new("/tmp/out", PackWriterOptions::default());
        assert_eq!(w.out_dir(), Path::new("/tmp/out"));
        assert_eq!(w.options().depth, PackWriterOptions::default().depth);
    }
}
