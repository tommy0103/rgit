//! pkt-line framing and sideband multiplexing.

use crate::error::{Error, Result};
use std::io::{BufRead, Write};

/// One decoded pkt-line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Packet {
    /// A data packet (payload excludes the 4 length bytes).
    Data(Vec<u8>),
    /// `0000` flush packet.
    Flush,
    /// `0001` delimiter packet (protocol v2).
    Delim,
    /// `0002` response-end packet (protocol v2).
    ResponseEnd,
}

/// Maximum payload of a single pkt-line (upstream limit).
pub const MAX_PKT_DATA: usize = 65516;

/// Reads pkt-lines from a buffered stream.
#[derive(Debug)]
pub struct PktLineReader<R: BufRead> {
    inner: R,
}

impl<R: BufRead> PktLineReader<R> {
    /// Wraps a reader.
    pub fn new(inner: R) -> Self {
        PktLineReader { inner }
    }

    /// Borrows the underlying reader.
    pub fn get_ref(&self) -> &R {
        &self.inner
    }

    /// Consumes the wrapper and returns the reader.
    pub fn into_inner(self) -> R {
        self.inner
    }

    /// Reads the next packet.
    pub fn read_packet(&mut self) -> Result<Packet> {
        let mut len_buf = [0u8; 4];
        self.inner.read_exact(&mut len_buf)?;
        let len = std::str::from_utf8(&len_buf)
            .ok()
            .and_then(|s| u32::from_str_radix(s, 16).ok())
            .ok_or_else(|| Error::Protocol(format!("bad pkt-line length {:?}", len_buf)))?;
        match len {
            0 => Ok(Packet::Flush),
            1 => Ok(Packet::Delim),
            2 => Ok(Packet::ResponseEnd),
            3 => Err(Error::Protocol("pkt-line length 3 is invalid".into())),
            n => {
                let payload_len = (n as usize) - 4;
                if payload_len > MAX_PKT_DATA {
                    return Err(Error::Protocol(format!("pkt-line too long: {}", n)));
                }
                let mut buf = vec![0u8; payload_len];
                self.inner.read_exact(&mut buf)?;
                Ok(Packet::Data(buf))
            }
        }
    }

    /// Reads packets until a flush packet, collecting data payloads.
    pub fn read_until_flush(&mut self) -> Result<Vec<Vec<u8>>> {
        let mut out = Vec::new();
        loop {
            match self.read_packet()? {
                Packet::Data(d) => out.push(d),
                Packet::Flush => return Ok(out),
                Packet::Delim | Packet::ResponseEnd => {
                    return Err(Error::Protocol("unexpected delim/response-end".into()))
                }
            }
        }
    }
}

/// Writes pkt-lines to a stream.
#[derive(Debug)]
pub struct PktLineWriter<W: Write> {
    inner: W,
}

impl<W: Write> PktLineWriter<W> {
    /// Wraps a writer.
    pub fn new(inner: W) -> Self {
        PktLineWriter { inner }
    }

    /// Writes a data packet.
    pub fn write_packet(&mut self, data: &[u8]) -> Result<()> {
        if data.len() > MAX_PKT_DATA {
            return Err(Error::Protocol(format!("pkt-line payload too large: {}", data.len())));
        }
        write!(self.inner, "{:04x}", data.len() + 4)?;
        self.inner.write_all(data)?;
        Ok(())
    }

    /// Writes a data packet with a trailing newline.
    pub fn write_line(&mut self, data: &[u8]) -> Result<()> {
        let mut buf = Vec::with_capacity(data.len() + 1);
        buf.extend_from_slice(data);
        buf.push(b'\n');
        self.write_packet(&buf)
    }

    /// Writes a flush packet (`0000`).
    pub fn write_flush(&mut self) -> Result<()> {
        self.inner.write_all(b"0000")?;
        Ok(())
    }

    /// Writes a delimiter packet (`0001`).
    pub fn write_delim(&mut self) -> Result<()> {
        self.inner.write_all(b"0001")?;
        Ok(())
    }

    /// Writes a response-end packet (`0002`).
    pub fn write_response_end(&mut self) -> Result<()> {
        self.inner.write_all(b"0002")?;
        Ok(())
    }

    /// Flushes the underlying writer.
    pub fn flush(&mut self) -> Result<()> {
        self.inner.flush()?;
        Ok(())
    }

    /// Consumes the wrapper and returns the writer.
    pub fn into_inner(self) -> W {
        self.inner
    }
}

/// Band used for pack data.
pub const BAND_DATA: u8 = 1;
/// Band used for progress messages.
pub const BAND_PROGRESS: u8 = 2;
/// Band used for fatal errors.
pub const BAND_ERROR: u8 = 3;

/// Demultiplexes a sideband stream into data / progress / error callbacks.
#[derive(Debug)]
pub struct SidebandReader<R: BufRead> {
    inner: PktLineReader<R>,
}

impl<R: BufRead> SidebandReader<R> {
    /// Wraps a pkt-line reader.
    pub fn new(inner: PktLineReader<R>) -> Self {
        SidebandReader { inner }
    }

    /// Reads the next sideband packet, returning `(band, payload)`.
    pub fn read_band(&mut self) -> Result<Option<(u8, Vec<u8>)>> {
        match self.inner.read_packet()? {
            Packet::Data(mut d) => {
                if d.is_empty() {
                    return Err(Error::Protocol("empty sideband packet".into()));
                }
                let band = d.remove(0);
                Ok(Some((band, d)))
            }
            Packet::Flush => Ok(None),
            Packet::Delim | Packet::ResponseEnd => {
                Err(Error::Protocol("unexpected delim/response-end in sideband".into()))
            }
        }
    }
}

/// Multiplexes payloads onto sideband channels.
#[derive(Debug)]
pub struct SidebandWriter<W: Write> {
    inner: PktLineWriter<W>,
}

impl<W: Write> SidebandWriter<W> {
    /// Wraps a pkt-line writer.
    pub fn new(inner: PktLineWriter<W>) -> Self {
        SidebandWriter { inner }
    }

    /// Writes `payload` on `band`, splitting oversized payloads across packets.
    pub fn write_band(&mut self, band: u8, payload: &[u8]) -> Result<()> {
        for chunk in payload.chunks(MAX_PKT_DATA - 1) {
            let mut buf = Vec::with_capacity(chunk.len() + 1);
            buf.push(band);
            buf.extend_from_slice(chunk);
            self.inner.write_packet(&buf)?;
        }
        Ok(())
    }

    /// Writes a flush packet.
    pub fn write_flush(&mut self) -> Result<()> {
        self.inner.write_flush()
    }

    /// Flushes the underlying writer.
    pub fn flush(&mut self) -> Result<()> {
        self.inner.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn round_trip_data_flush_delim() {
        let mut out = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut out);
            w.write_line(b"want abc").expect("write");
            w.write_flush().expect("flush");
            w.write_delim().expect("delim");
            w.write_response_end().expect("end");
        }
        let mut r = PktLineReader::new(Cursor::new(out));
        assert_eq!(
            r.read_packet().expect("pkt"),
            Packet::Data(b"want abc\n".to_vec())
        );
        assert_eq!(r.read_packet().expect("pkt"), Packet::Flush);
        assert_eq!(r.read_packet().expect("pkt"), Packet::Delim);
        assert_eq!(r.read_packet().expect("pkt"), Packet::ResponseEnd);
    }

    #[test]
    fn rejects_oversized_packet() {
        let mut out = Vec::new();
        let mut w = PktLineWriter::new(&mut out);
        let big = vec![b'x'; MAX_PKT_DATA + 1];
        assert!(w.write_packet(&big).is_err());
    }

    #[test]
    fn sideband_round_trip() {
        let mut out = Vec::new();
        {
            let mut w = SidebandWriter::new(PktLineWriter::new(&mut out));
            w.write_band(BAND_DATA, b"packdata").expect("band");
            w.write_band(BAND_PROGRESS, b"counting").expect("band");
            w.write_flush().expect("flush");
        }
        let mut r = SidebandReader::new(PktLineReader::new(Cursor::new(out)));
        assert_eq!(
            r.read_band().expect("band"),
            Some((BAND_DATA, b"packdata".to_vec()))
        );
        assert_eq!(
            r.read_band().expect("band"),
            Some((BAND_PROGRESS, b"counting".to_vec()))
        );
        assert_eq!(r.read_band().expect("band"), None);
    }
}
