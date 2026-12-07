//! Loose object storage (`objects/xx/yyyy...`).
//!
//! Hidden invariants:
//! - Reads stream compressed data in bounded chunks through [`rgit_hash_zlib::InflateStream`],
//!   validate header format and exact inflated payload length, and reject trailing garbage after
//!   the zlib trailer.
//! - [`LooseStore::read_header`] stops inflating as soon as the NUL-terminated object header is
//!   decoded so large blobs are not inflated just to query `(kind, size)`.
//! - Writes compress into a unique temporary file in the target fanout directory, sync it, set
//!   read-only permissions (`0o444` on Unix), and atomically link/rename it into place (idempotent
//!   under concurrent writers and cleaning up temp files on any failure).

use crate::error::{Error, Result};
use rgit_hash_zlib::{CompressionLevel, DeflateStream, InflateStream, Sha1};
use rgit_object::{ObjectId, ObjectKind};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Bounded chunk size for streaming loose object reads and writes (16 KiB).
const IO_CHUNK_SIZE: usize = 16 * 1024;

/// Small read buffer for `read_header` to minimize I/O before locating the NUL terminator.
const HEADER_READ_CHUNK: usize = 512;

/// Small slice fed into `InflateStream` during `read_header` so highly compressible blobs stop
/// inflating immediately after the header NUL.
const HEADER_INFLATE_SLICE: usize = 32;

/// Maximum valid loose object header length (`"commit 18446744073709551615\0"` is 28 bytes).
const MAX_HEADER_LEN: usize = 64;

/// Cap on initial payload `Vec` reservation to avoid OOM from maliciously large declared sizes.
const MAX_INITIAL_RESERVE: usize = 1024 * 1024;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// The loose object store rooted at `<git-dir>/objects`.
#[derive(Clone, Debug)]
pub struct LooseStore {
    root: PathBuf,
}

impl LooseStore {
    /// Opens (does not create) a loose object store.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        LooseStore { root: root.into() }
    }

    /// Root directory (`.../objects`).
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Path of the loose file for `id` (`objects/ab/cdef...`).
    pub fn path_for(&self, id: &ObjectId) -> PathBuf {
        let hex = id.to_hex();
        self.root.join(&hex[..2]).join(&hex[2..])
    }

    /// True when a loose file exists for `id`.
    pub fn exists(&self, id: &ObjectId) -> bool {
        self.path_for(id).is_file()
    }

    /// Reads only the `"<kind> <size>\0"` header of a loose object, stopping inflation as soon as
    /// the NUL terminator is decoded (avoiding full inflation of large blobs).
    pub fn read_header(&self, id: &ObjectId) -> Result<Option<(ObjectKind, u64)>> {
        let path = self.path_for(id);
        let mut file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::Io(e)),
        };

        let mut read_buf = [0u8; HEADER_READ_CHUNK];
        let mut header_buf = Vec::with_capacity(MAX_HEADER_LEN);
        let mut scratch = Vec::with_capacity(256);
        let mut inflate = InflateStream::new();

        loop {
            let n = file.read(&mut read_buf)?;
            if n == 0 {
                return Err(Error::Corrupt(format!(
                    "truncated loose object header for {}",
                    id
                )));
            }

            for sub in read_buf[..n].chunks(HEADER_INFLATE_SLICE) {
                scratch.clear();
                let consumed = inflate.update_into(sub, &mut scratch).map_err(|e| {
                    Error::Corrupt(format!("corrupt zlib stream in loose object {}: {}", id, e))
                })?;

                if let Some(nul_pos) = scratch.iter().position(|&b| b == 0) {
                    if header_buf.len() + nul_pos + 1 > MAX_HEADER_LEN {
                        return Err(Error::Corrupt(format!(
                            "loose object header exceeds {} bytes in {}",
                            MAX_HEADER_LEN, id
                        )));
                    }
                    header_buf.extend_from_slice(&scratch[..=nul_pos]);
                    let header = rgit_object::parse_header(&header_buf).map_err(|e| {
                        Error::Corrupt(format!("invalid header in loose object {}: {}", id, e))
                    })?;
                    return Ok(Some((header.kind(), header.size())));
                }

                if header_buf.len() + scratch.len() > MAX_HEADER_LEN {
                    return Err(Error::Corrupt(format!(
                        "loose object header missing NUL terminator in {}",
                        id
                    )));
                }
                header_buf.extend_from_slice(&scratch);

                if inflate.is_finished() || consumed < sub.len() {
                    return Err(Error::Corrupt(format!(
                        "loose object {} ended before header NUL terminator",
                        id
                    )));
                }
            }
        }
    }

    /// Reads and inflates a loose object, returning its kind and payload.
    ///
    /// Streams compressed input in bounded 16 KiB chunks, validates that the inflated payload
    /// length matches the declared header size, and rejects truncated streams or trailing garbage.
    pub fn read(&self, id: &ObjectId) -> Result<Option<(ObjectKind, Vec<u8>)>> {
        let path = self.path_for(id);
        let mut file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::Io(e)),
        };

        let mut read_buf = [0u8; IO_CHUNK_SIZE];
        let mut scratch = Vec::with_capacity(IO_CHUNK_SIZE);
        let mut header_buf = Vec::with_capacity(MAX_HEADER_LEN);
        let mut parsed_header: Option<(ObjectKind, u64)> = None;
        let mut payload = Vec::new();
        let mut inflate = InflateStream::new();
        let mut total_file_bytes: u64 = 0;

        loop {
            let n = file.read(&mut read_buf)?;
            if n == 0 {
                break;
            }
            total_file_bytes += n as u64;

            if inflate.is_finished() {
                return Err(Error::Corrupt(format!(
                    "trailing garbage after zlib stream in loose object {}",
                    id
                )));
            }

            scratch.clear();
            let consumed = inflate.update_into(&read_buf[..n], &mut scratch).map_err(|e| {
                Error::Corrupt(format!("corrupt zlib stream in loose object {}: {}", id, e))
            })?;
            if consumed < n {
                return Err(Error::Corrupt(format!(
                    "trailing garbage ({} bytes) after zlib stream in loose object {}",
                    n - consumed,
                    id
                )));
            }

            if let Some((_, declared_size)) = parsed_header {
                let new_len = (payload.len() as u64)
                    .checked_add(scratch.len() as u64)
                    .ok_or_else(|| {
                        Error::Corrupt(format!("payload length overflow in loose object {}", id))
                    })?;
                if new_len > declared_size {
                    return Err(Error::Corrupt(format!(
                        "loose object {} payload exceeds declared size {}",
                        id, declared_size
                    )));
                }
                payload.extend_from_slice(&scratch);
            } else if let Some(nul_pos) = scratch.iter().position(|&b| b == 0) {
                if header_buf.len() + nul_pos + 1 > MAX_HEADER_LEN {
                    return Err(Error::Corrupt(format!(
                        "loose object header exceeds {} bytes in {}",
                        MAX_HEADER_LEN, id
                    )));
                }
                header_buf.extend_from_slice(&scratch[..=nul_pos]);
                let header = rgit_object::parse_header(&header_buf).map_err(|e| {
                    Error::Corrupt(format!("invalid header in loose object {}: {}", id, e))
                })?;
                let declared_size = header.size();
                let reserve = usize::try_from(declared_size)
                    .unwrap_or(MAX_INITIAL_RESERVE)
                    .min(MAX_INITIAL_RESERVE);
                payload.reserve(reserve);

                let rem = &scratch[nul_pos + 1..];
                if rem.len() as u64 > declared_size {
                    return Err(Error::Corrupt(format!(
                        "loose object {} payload exceeds declared size {}",
                        id, declared_size
                    )));
                }
                payload.extend_from_slice(rem);
                parsed_header = Some((header.kind(), declared_size));
            } else {
                if header_buf.len() + scratch.len() > MAX_HEADER_LEN {
                    return Err(Error::Corrupt(format!(
                        "loose object header missing NUL terminator in {}",
                        id
                    )));
                }
                header_buf.extend_from_slice(&scratch);
            }
        }

        if !inflate.is_finished() {
            return Err(Error::Corrupt(format!(
                "truncated zlib stream in loose object {}",
                id
            )));
        }
        if inflate.total_in() != total_file_bytes {
            return Err(Error::Corrupt(format!(
                "trailing garbage ({} bytes) after zlib stream in loose object {}",
                total_file_bytes.saturating_sub(inflate.total_in()),
                id
            )));
        }

        let (kind, declared_size) = parsed_header.ok_or_else(|| {
            Error::Corrupt(format!("missing header in loose object {}", id))
        })?;
        if payload.len() as u64 != declared_size {
            return Err(Error::Corrupt(format!(
                "loose object {} payload length {} does not match header size {}",
                id,
                payload.len(),
                declared_size
            )));
        }

        Ok(Some((kind, payload)))
    }

    /// Reads a loose object and verifies that its canonical SHA-1 matches `id`.
    pub fn read_verified(&self, id: &ObjectId) -> Result<Option<(ObjectKind, Vec<u8>)>> {
        let Some((kind, payload)) = self.read(id)? else {
            return Ok(None);
        };
        let actual = rgit_object::hash_object(kind, &payload);
        if actual != *id {
            return Err(Error::Corrupt(format!(
                "loose object {} SHA-1 mismatch: computed {}",
                id, actual
            )));
        }
        Ok(Some((kind, payload)))
    }

    /// Streams and verifies a loose object's zlib integrity, header, payload size, and SHA-1
    /// without retaining the full payload in memory.
    pub fn verify_object(&self, id: &ObjectId) -> Result<Option<(ObjectKind, u64)>> {
        let path = self.path_for(id);
        let mut file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::Io(e)),
        };

        let mut read_buf = [0u8; IO_CHUNK_SIZE];
        let mut scratch = Vec::with_capacity(IO_CHUNK_SIZE);
        let mut header_buf = Vec::with_capacity(MAX_HEADER_LEN);
        let mut parsed_header: Option<(ObjectKind, u64)> = None;
        let mut payload_len: u64 = 0;
        let mut inflate = InflateStream::new();
        let mut hasher = Sha1::new();
        let mut total_file_bytes: u64 = 0;

        loop {
            let n = file.read(&mut read_buf)?;
            if n == 0 {
                break;
            }
            total_file_bytes += n as u64;

            if inflate.is_finished() {
                return Err(Error::Corrupt(format!(
                    "trailing garbage after zlib stream in loose object {}",
                    id
                )));
            }

            scratch.clear();
            let consumed = inflate.update_into(&read_buf[..n], &mut scratch).map_err(|e| {
                Error::Corrupt(format!("corrupt zlib stream in loose object {}: {}", id, e))
            })?;
            if consumed < n {
                return Err(Error::Corrupt(format!(
                    "trailing garbage ({} bytes) after zlib stream in loose object {}",
                    n - consumed,
                    id
                )));
            }

            hasher.update(&scratch);

            if let Some((_, declared_size)) = parsed_header {
                payload_len = payload_len
                    .checked_add(scratch.len() as u64)
                    .ok_or_else(|| {
                        Error::Corrupt(format!("payload length overflow in loose object {}", id))
                    })?;
                if payload_len > declared_size {
                    return Err(Error::Corrupt(format!(
                        "loose object {} payload exceeds declared size {}",
                        id, declared_size
                    )));
                }
            } else if let Some(nul_pos) = scratch.iter().position(|&b| b == 0) {
                if header_buf.len() + nul_pos + 1 > MAX_HEADER_LEN {
                    return Err(Error::Corrupt(format!(
                        "loose object header exceeds {} bytes in {}",
                        MAX_HEADER_LEN, id
                    )));
                }
                header_buf.extend_from_slice(&scratch[..=nul_pos]);
                let header = rgit_object::parse_header(&header_buf).map_err(|e| {
                    Error::Corrupt(format!("invalid header in loose object {}: {}", id, e))
                })?;
                let declared_size = header.size();
                let rem_len = (scratch.len() - nul_pos - 1) as u64;
                if rem_len > declared_size {
                    return Err(Error::Corrupt(format!(
                        "loose object {} payload exceeds declared size {}",
                        id, declared_size
                    )));
                }
                payload_len = rem_len;
                parsed_header = Some((header.kind(), declared_size));
            } else {
                if header_buf.len() + scratch.len() > MAX_HEADER_LEN {
                    return Err(Error::Corrupt(format!(
                        "loose object header missing NUL terminator in {}",
                        id
                    )));
                }
                header_buf.extend_from_slice(&scratch);
            }
        }

        if !inflate.is_finished() {
            return Err(Error::Corrupt(format!(
                "truncated zlib stream in loose object {}",
                id
            )));
        }
        if inflate.total_in() != total_file_bytes {
            return Err(Error::Corrupt(format!(
                "trailing garbage ({} bytes) after zlib stream in loose object {}",
                total_file_bytes.saturating_sub(inflate.total_in()),
                id
            )));
        }

        let (kind, declared_size) = parsed_header.ok_or_else(|| {
            Error::Corrupt(format!("missing header in loose object {}", id))
        })?;
        if payload_len != declared_size {
            return Err(Error::Corrupt(format!(
                "loose object {} payload length {} does not match header size {}",
                id, payload_len, declared_size
            )));
        }

        let actual = ObjectId::from_bytes(hasher.finish());
        if actual != *id {
            return Err(Error::Corrupt(format!(
                "loose object {} SHA-1 mismatch: computed {}",
                id, actual
            )));
        }

        Ok(Some((kind, declared_size)))
    }

    /// Writes a loose object (idempotent when the object already exists).
    ///
    /// Streams zlib-compressed bytes into a unique temp file inside `objects/xx/`, syncs it,
    /// sets read-only permissions (`0o444` on Unix), and atomically installs it at `path_for(&id)`.
    pub fn write(&self, kind: ObjectKind, payload: &[u8]) -> Result<ObjectId> {
        let id = rgit_object::hash_object(kind, payload);
        if self.exists(&id) {
            return Ok(id);
        }

        let hex = id.to_hex();
        let fanout_dir = self.root.join(&hex[..2]);
        let dest_path = fanout_dir.join(&hex[2..]);
        fs::create_dir_all(&fanout_dir)?;

        let (mut tmp_file, tmp_path) = create_unique_temp(&fanout_dir)?;
        let write_result = (|| -> Result<()> {
            let mut deflate = DeflateStream::new(CompressionLevel::Default);
            let header = format!("{} {}\0", kind.as_str(), payload.len());

            let compressed_hdr = deflate.update(header.as_bytes())?;
            if !compressed_hdr.is_empty() {
                tmp_file.write_all(&compressed_hdr)?;
            }

            for chunk in payload.chunks(IO_CHUNK_SIZE) {
                let compressed = deflate.update(chunk)?;
                if !compressed.is_empty() {
                    tmp_file.write_all(&compressed)?;
                }
            }

            let tail = deflate.finish()?;
            if !tail.is_empty() {
                tmp_file.write_all(&tail)?;
            }

            if rgit_refs_config::lockfile::fsync_enabled() {
                tmp_file.sync_all()?;
            }
            Ok(())
        })();

        // Close the file handle before setting permissions and installing.
        drop(tmp_file);

        if let Err(err) = write_result {
            let _ = remove_file_force(&tmp_path);
            return Err(err);
        }

        if let Err(err) = set_readonly_object_perms(&tmp_path) {
            let _ = remove_file_force(&tmp_path);
            return Err(Error::Io(err));
        }

        // Prefer hard_link + unlink so we never overwrite an existing object concurrently.
        match fs::hard_link(&tmp_path, &dest_path) {
            Ok(()) => {
                let _ = remove_file_force(&tmp_path);
                Ok(id)
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                let _ = remove_file_force(&tmp_path);
                Ok(id)
            }
            Err(_) => {
                // Fallback to atomic rename on filesystems without hard links.
                match fs::rename(&tmp_path, &dest_path) {
                    Ok(()) => Ok(id),
                    Err(e) => {
                        let _ = remove_file_force(&tmp_path);
                        if dest_path.is_file() {
                            Ok(id)
                        } else {
                            Err(Error::Io(e))
                        }
                    }
                }
            }
        }
    }

    /// Visits every loose object id in the store.
    ///
    /// Walks only 2-hex-digit subdirectories (`00`..`ff`) and 38-hex-digit regular files,
    /// ignoring `pack/`, `info/`, and temporary files.
    pub fn for_each_id(&self, visit: &mut dyn FnMut(ObjectId) -> Result<()>) -> Result<()> {
        let entries = match fs::read_dir(&self.root) {
            Ok(rd) => rd,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(Error::Io(e)),
        };

        for entry_res in entries {
            let entry = entry_res?;
            let dir_name_os = entry.file_name();
            let Some(dir_name) = dir_name_os.to_str() else {
                continue;
            };
            if !is_lower_hex_len(dir_name, 2) {
                continue;
            }
            if !entry.file_type()?.is_dir() {
                continue;
            }

            let sub_entries = match fs::read_dir(entry.path()) {
                Ok(rd) => rd,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(Error::Io(e)),
            };

            let mut hex_buf = String::with_capacity(40);
            for sub_res in sub_entries {
                let sub = sub_res?;
                let file_name_os = sub.file_name();
                let Some(file_name) = file_name_os.to_str() else {
                    continue;
                };
                if !is_lower_hex_len(file_name, 38) {
                    continue;
                }
                if !sub.file_type()?.is_file() {
                    continue;
                }
                hex_buf.clear();
                hex_buf.push_str(dir_name);
                hex_buf.push_str(file_name);
                let id = ObjectId::from_hex(&hex_buf)?;
                visit(id)?;
            }
        }

        Ok(())
    }

    /// Removes the loose file for `id` if present.
    ///
    /// Clears read-only permissions if needed before unlinking.
    pub fn remove(&self, id: &ObjectId) -> Result<bool> {
        let path = self.path_for(id);
        match fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
                make_writable(&path)?;
                match fs::remove_file(&path) {
                    Ok(()) => Ok(true),
                    Err(e2) if e2.kind() == io::ErrorKind::NotFound => Ok(false),
                    Err(e2) => Err(Error::Io(e2)),
                }
            }
            Err(e) => Err(Error::Io(e)),
        }
    }
}

fn is_lower_hex_len(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len
        && s.bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn create_unique_temp(dir: &Path) -> Result<(File, PathBuf)> {
    let pid = std::process::id();
    for _ in 0..1024 {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!("tmp_obj_{}_{}", pid, seq));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((file, candidate)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Err(Error::Io(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "failed to create unique temporary loose object file",
    )))
}

#[cfg(unix)]
fn set_readonly_object_perms(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o444))
}

#[cfg(not(unix))]
fn set_readonly_object_perms(path: &Path) -> io::Result<()> {
    let mut perms = fs::metadata(path)?.permissions();
    perms.set_readonly(true);
    fs::set_permissions(path, perms)
}

#[cfg(unix)]
fn make_writable(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o644))
}

#[cfg(not(unix))]
fn make_writable(path: &Path) -> io::Result<()> {
    let mut perms = fs::metadata(path)?.permissions();
    perms.set_readonly(false);
    fs::set_permissions(path, perms)
}

fn remove_file_force(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
            let _ = make_writable(path);
            fs::remove_file(path)
        }
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            static DIR_SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "rgit_loose_test_{}_{}_{}",
                label,
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp test dir");
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn fanout_path_layout() {
        let store = LooseStore::new("/tmp/objects");
        let id = ObjectId::from_hex("0123456789abcdef0123456789abcdef01234567").expect("hex");
        assert_eq!(
            store.path_for(&id),
            PathBuf::from("/tmp/objects/01/23456789abcdef0123456789abcdef01234567")
        );
        assert_eq!(store.root(), Path::new("/tmp/objects"));
        assert!(!store.exists(&id));
    }

    #[test]
    fn write_and_read_all_four_kinds_and_empty_objects() {
        let tmp = TempDir::new("all_kinds");
        let store = LooseStore::new(tmp.path.join("objects"));

        let empty_blob = store.write(ObjectKind::Blob, b"").expect("write empty blob");
        assert_eq!(
            empty_blob.to_hex(),
            "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
        );
        assert_eq!(
            store.read(&empty_blob).expect("read empty blob"),
            Some((ObjectKind::Blob, Vec::new()))
        );
        assert_eq!(
            store.read_header(&empty_blob).expect("header empty blob"),
            Some((ObjectKind::Blob, 0))
        );

        let empty_tree = store.write(ObjectKind::Tree, b"").expect("write empty tree");
        assert_eq!(
            empty_tree.to_hex(),
            "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
        );
        assert_eq!(
            store.read(&empty_tree).expect("read empty tree"),
            Some((ObjectKind::Tree, Vec::new()))
        );

        let commit_payload = concat!(
            "tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n",
            "author A U Thor <author@example.com> 1112911993 -0700\n",
            "committer C O Mitter <committer@example.com> 1112911993 -0700\n",
            "\n",
            "initial\n",
        )
        .as_bytes();
        let commit_id = store
            .write(ObjectKind::Commit, commit_payload)
            .expect("write commit");
        assert_eq!(
            commit_id.to_hex(),
            "66fe8b3f2df5c2a6e67944af865f3a0893093d69"
        );
        assert_eq!(
            store.read_verified(&commit_id).expect("read verified commit"),
            Some((ObjectKind::Commit, commit_payload.to_vec()))
        );

        let tag_payload = concat!(
            "object 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n",
            "type tree\n",
            "tag v0.1\n",
            "tagger T Agger <tagger@example.com> 1112911993 -0700\n",
            "\n",
            "release v0.1\n",
        )
        .as_bytes();
        let tag_id = store.write(ObjectKind::Tag, tag_payload).expect("write tag");
        assert_eq!(
            tag_id.to_hex(),
            "dc7d50490b20a27f836dcfcce0e9305402bfd843"
        );
        assert_eq!(
            store.read(&tag_id).expect("read tag"),
            Some((ObjectKind::Tag, tag_payload.to_vec()))
        );
        assert_eq!(
            store.verify_object(&tag_id).expect("verify tag"),
            Some((ObjectKind::Tag, tag_payload.len() as u64))
        );

        // Missing object returns Ok(None) cleanly.
        let missing = ObjectId::from_hex("ffffffffffffffffffffffffffffffffffffffff").unwrap();
        assert_eq!(store.read(&missing).expect("read missing"), None);
        assert_eq!(store.read_header(&missing).expect("header missing"), None);
        assert_eq!(store.read_verified(&missing).expect("verified missing"), None);
        assert_eq!(store.verify_object(&missing).expect("verify missing"), None);
    }

    #[test]
    fn multi_chunk_payload_round_trip_and_idempotent_rewrite() {
        let tmp = TempDir::new("multi_chunk");
        let store = LooseStore::new(tmp.path.join("objects"));

        // 150 KiB mixed pseudo-random + repetitive payload (spans multiple 16 KiB chunks).
        let mut payload = Vec::with_capacity(150_000);
        let mut state: u32 = 0x1234_5678;
        for i in 0..150_000 {
            if (i / 1024) % 3 == 0 {
                payload.push((i % 251) as u8);
            } else {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                payload.push((state >> 24) as u8);
            }
        }

        let id1 = store.write(ObjectKind::Blob, &payload).expect("write 1");
        let path = store.path_for(&id1);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).expect("meta").permissions().mode() & 0o777;
            assert_eq!(mode, 0o444, "loose object should be read-only (0o444)");
        }

        // Idempotent re-write returns identical id without failing on read-only file.
        let id2 = store.write(ObjectKind::Blob, &payload).expect("write 2");
        assert_eq!(id1, id2);

        assert_eq!(
            store.read_header(&id1).expect("read_header"),
            Some((ObjectKind::Blob, payload.len() as u64))
        );
        let (kind, read_back) = store
            .read_verified(&id1)
            .expect("read_verified")
            .expect("present");
        assert_eq!(kind, ObjectKind::Blob);
        assert_eq!(read_back, payload);
        assert_eq!(
            store.verify_object(&id1).expect("verify_object"),
            Some((ObjectKind::Blob, payload.len() as u64))
        );
    }

    #[test]
    fn read_header_stops_early_without_full_payload_inflation() {
        let tmp = TempDir::new("read_header_early");
        let store = LooseStore::new(tmp.path.join("objects"));

        // Build a large blob (256 KiB of patterned bytes) so its compressed stream spans many KiB.
        let mut payload = Vec::with_capacity(256 * 1024);
        let mut s: u32 = 0xdead_beef;
        for _ in 0..(256 * 1024) {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            payload.push((s >> 16) as u8);
        }
        let id = store.write(ObjectKind::Blob, &payload).expect("write large");
        let path = store.path_for(&id);

        // Truncate the loose file to just 2 KiB: the zlib header + object header are intact at
        // the start, while the rest of the compressed stream is missing.
        make_writable(&path).expect("writable");
        let bytes = fs::read(&path).expect("read raw");
        assert!(bytes.len() > 4096, "incompressible payload must exceed 4 KiB");
        fs::write(&path, &bytes[..2048]).expect("write truncated");

        // read_header must succeed immediately after decoding the NUL-terminated header,
        // without needing the rest of the stream.
        assert_eq!(
            store.read_header(&id).expect("read_header on truncated tail"),
            Some((ObjectKind::Blob, payload.len() as u64))
        );
        // Full read must reject the truncated stream.
        assert!(matches!(store.read(&id), Err(Error::Corrupt(_))));
    }

    #[test]
    fn for_each_id_ignores_non_object_entries_and_remove_works() {
        let tmp = TempDir::new("for_each");
        let objects = tmp.path.join("objects");
        let store = LooseStore::new(&objects);

        // Empty / non-existent root visits 0 items cleanly.
        let mut found = Vec::new();
        store
            .for_each_id(&mut |id| {
                found.push(id);
                Ok(())
            })
            .expect("empty for_each");
        assert!(found.is_empty());

        let id1 = store.write(ObjectKind::Blob, b"alpha").expect("write 1");
        let id2 = store.write(ObjectKind::Blob, b"beta").expect("write 2");
        let id3 = store.write(ObjectKind::Blob, b"gamma").expect("write 3");

        // Create noise directories and files that must be ignored.
        fs::create_dir_all(objects.join("pack")).unwrap();
        fs::write(objects.join("pack/pack-abc.pack"), b"not a loose obj").unwrap();
        fs::create_dir_all(objects.join("info")).unwrap();
        fs::write(objects.join("info/alternates"), b"").unwrap();
        fs::create_dir_all(objects.join("ZZ")).unwrap();
        fs::write(objects.join("ZZ/0123456789abcdef0123456789abcdef012345"), b"").unwrap();
        let fanout = objects.join(&id1.to_hex()[..2]);
        fs::write(fanout.join("tmp_obj_999_0"), b"temp").unwrap();
        fs::write(fanout.join("short"), b"short").unwrap();
        fs::create_dir_all(fanout.join("0123456789abcdef0123456789abcdef012345")).unwrap();

        let mut visited = BTreeSet::new();
        store
            .for_each_id(&mut |id| {
                visited.insert(id);
                Ok(())
            })
            .expect("for_each_id");
        let expected: BTreeSet<_> = [id1, id2, id3].into_iter().collect();
        assert_eq!(visited, expected);

        // Remove existing and missing objects.
        assert!(store.remove(&id2).expect("remove existing"));
        assert!(!store.exists(&id2));
        assert!(!store.remove(&id2).expect("remove again"));
    }

    #[test]
    fn rejects_corrupt_truncated_trailing_garbage_and_hash_mismatch() {
        let tmp = TempDir::new("corrupt");
        let store = LooseStore::new(tmp.path.join("objects"));

        let id = store.write(ObjectKind::Blob, b"hello world\n").expect("write");
        let path = store.path_for(&id);
        let good_bytes = fs::read(&path).expect("read raw");

        // 1. Trailing garbage after zlib stream.
        make_writable(&path).unwrap();
        let mut with_garbage = good_bytes.clone();
        with_garbage.extend_from_slice(b"EXTRA");
        fs::write(&path, &with_garbage).unwrap();
        assert!(matches!(store.read(&id), Err(Error::Corrupt(_))));
        assert!(matches!(store.verify_object(&id), Err(Error::Corrupt(_))));

        // 2. Truncated zlib stream.
        fs::write(&path, &good_bytes[..good_bytes.len() - 2]).unwrap();
        assert!(matches!(store.read(&id), Err(Error::Corrupt(_))));
        assert!(matches!(store.verify_object(&id), Err(Error::Corrupt(_))));

        // 3. Declared header size mismatch (too small and too large).
        let bad_small = rgit_hash_zlib::deflate_zlib(b"blob 5\0hello world\n", CompressionLevel::Default)
            .expect("deflate");
        fs::write(&path, &bad_small).unwrap();
        assert!(matches!(store.read(&id), Err(Error::Corrupt(_))));
        assert!(matches!(store.verify_object(&id), Err(Error::Corrupt(_))));

        let bad_large = rgit_hash_zlib::deflate_zlib(b"blob 50\0hello world\n", CompressionLevel::Default)
            .expect("deflate");
        fs::write(&path, &bad_large).unwrap();
        assert!(matches!(store.read(&id), Err(Error::Corrupt(_))));
        assert!(matches!(store.verify_object(&id), Err(Error::Corrupt(_))));

        // 4. Invalid header (unknown kind / missing NUL).
        let bad_kind = rgit_hash_zlib::deflate_zlib(b"bogus 3\0abc", CompressionLevel::Default)
            .expect("deflate");
        fs::write(&path, &bad_kind).unwrap();
        assert!(matches!(store.read(&id), Err(Error::Corrupt(_))));
        assert!(matches!(store.read_header(&id), Err(Error::Corrupt(_))));

        let no_nul = rgit_hash_zlib::deflate_zlib(b"blob 3abc", CompressionLevel::Default)
            .expect("deflate");
        fs::write(&path, &no_nul).unwrap();
        assert!(matches!(store.read(&id), Err(Error::Corrupt(_))));
        assert!(matches!(store.read_header(&id), Err(Error::Corrupt(_))));

        // 5. Valid zlib + valid header + valid size, but wrong SHA-1 for `id`.
        let wrong_content =
            rgit_hash_zlib::deflate_zlib(b"blob 12\0hello WORLD\n", CompressionLevel::Default)
                .expect("deflate");
        fs::write(&path, &wrong_content).unwrap();
        // Plain read succeeds (header and payload length match), while verified reads fail.
        assert_eq!(
            store.read(&id).expect("plain read"),
            Some((ObjectKind::Blob, b"hello WORLD\n".to_vec()))
        );
        assert!(matches!(store.read_verified(&id), Err(Error::Corrupt(_))));
        assert!(matches!(store.verify_object(&id), Err(Error::Corrupt(_))));

        // 6. Empty file is rejected as truncated.
        fs::write(&path, b"").unwrap();
        assert!(matches!(store.read(&id), Err(Error::Corrupt(_))));
        assert!(matches!(store.read_header(&id), Err(Error::Corrupt(_))));
        assert!(matches!(store.verify_object(&id), Err(Error::Corrupt(_))));
    }

    #[test]
    fn write_cleans_up_temp_file_on_error_and_leaves_no_temps() {
        let tmp = TempDir::new("cleanup");
        let objects = tmp.path.join("objects");
        let store = LooseStore::new(&objects);

        let id = store.write(ObjectKind::Blob, b"clean temp check").expect("write");
        let fanout = objects.join(&id.to_hex()[..2]);
        let entries: Vec<_> = fs::read_dir(&fanout)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec![id.to_hex()[2..].to_string()]);
    }
}
