//! Transport backends: local paths, `file://`, Smart HTTP (v1/v2) and SSH.

use crate::error::{Error, Result};
use crate::pktline::{PktLineReader, PktLineWriter};
use crate::url::Url;
use rgit_object::ObjectId;
use rgit_refs_config::RefStore;
use std::io::{BufRead, Write};

/// One advertised reference on a remote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteRef {
    /// Fully-qualified ref name.
    pub name: String,
    /// Object id.
    pub id: ObjectId,
    /// Peeled id for annotated tags.
    pub peeled: Option<ObjectId>,
    /// Symref target advertised in protocol v2 (`unborn HEAD symref-target=...`).
    pub symref_target: Option<String>,
}

/// A connected remote endpoint speaking the Git wire protocol.
pub trait Transport {
    /// Advertised references (also performs the initial handshake).
    fn refs(&mut self) -> Result<Vec<RemoteRef>>;

    /// Negotiates and receives a pack containing `wants` (empty for a full fetch).
    fn fetch_pack(&mut self, _wants: &[ObjectId], _haves: &[ObjectId]) -> Result<Vec<u8>>;

    /// Sends a pack for `updates` (`(refname, old, new)` triples) and returns per-ref status.
    fn push_pack(&mut self, _updates: &[(String, ObjectId, ObjectId)], _pack: &[u8]) -> Result<Vec<(String, String)>>;

    /// Protocol version in use.
    fn protocol_version(&self) -> crate::protocol::ProtocolVersion;
}

/// Local path / `file://` transport: runs the server side in-process.
#[derive(Debug)]
pub struct LocalTransport {
    url: Url,
}

impl LocalTransport {
    /// Connects to a local repository path.
    pub fn connect(_url: &Url) -> Result<Self> {
        Err(Error::Unimplemented("LocalTransport::connect"))
    }
}

impl Transport for LocalTransport {
    fn refs(&mut self) -> Result<Vec<RemoteRef>> {
        let _ = &self.url;
        Err(Error::Unimplemented("LocalTransport::refs"))
    }

    fn fetch_pack(&mut self, _wants: &[ObjectId], _haves: &[ObjectId]) -> Result<Vec<u8>> {
        Err(Error::Unimplemented("LocalTransport::fetch_pack"))
    }

    fn push_pack(&mut self, _updates: &[(String, ObjectId, ObjectId)], _pack: &[u8]) -> Result<Vec<(String, String)>> {
        Err(Error::Unimplemented("LocalTransport::push_pack"))
    }

    fn protocol_version(&self) -> crate::protocol::ProtocolVersion {
        crate::protocol::ProtocolVersion::V1
    }
}

/// Smart HTTP transport (dumb HTTP is out of scope).
#[derive(Debug)]
pub struct HttpTransport {
    url: String,
}

impl HttpTransport {
    /// Connects to an `http(s)://` URL, optionally advertising protocol v2.
    pub fn connect(_url: &str, _protocol: crate::protocol::ProtocolVersion) -> Result<Self> {
        Err(Error::Unimplemented("HttpTransport::connect"))
    }
}

impl Transport for HttpTransport {
    fn refs(&mut self) -> Result<Vec<RemoteRef>> {
        let _ = &self.url;
        Err(Error::Unimplemented("HttpTransport::refs"))
    }

    fn fetch_pack(&mut self, _wants: &[ObjectId], _haves: &[ObjectId]) -> Result<Vec<u8>> {
        Err(Error::Unimplemented("HttpTransport::fetch_pack"))
    }

    fn push_pack(&mut self, _updates: &[(String, ObjectId, ObjectId)], _pack: &[u8]) -> Result<Vec<(String, String)>> {
        Err(Error::Unimplemented("HttpTransport::push_pack"))
    }

    fn protocol_version(&self) -> crate::protocol::ProtocolVersion {
        crate::protocol::ProtocolVersion::V1
    }
}

/// Reads a pkt-line stream from an SSH/local pipe.
pub type RemoteReader<R> = PktLineReader<R>;
/// Writes a pkt-line stream to an SSH/local pipe.
pub type RemoteWriter<W> = PktLineWriter<W>;

/// Opens the transport for `url`.
pub fn connect(_url: &Url, _refs: Option<&RefStore>) -> Result<Box<dyn Transport>> {
    Err(Error::Unimplemented("connect"))
}

/// Convenience: reads a packet from a buffered reader.
pub fn read_packet<R: BufRead>(reader: &mut PktLineReader<R>) -> Result<crate::pktline::Packet> {
    reader.read_packet()
}

/// Convenience: writes a data packet.
pub fn write_packet<W: Write>(writer: &mut PktLineWriter<W>, data: &[u8]) -> Result<()> {
    writer.write_packet(data)
}
