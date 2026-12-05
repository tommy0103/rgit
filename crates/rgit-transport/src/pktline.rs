//! pkt-line framing and sideband multiplexing.

use crate::error::{Error, Result};
use std::io::{self, BufRead, Write};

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

/// Maximum total length of a single pkt-line including its 4-byte hex length prefix.
pub const MAX_PKT_LEN: usize = 65520;

/// Maximum payload of a single pkt-line (upstream limit: `65520 - 4`).
pub const MAX_PKT_DATA: usize = 65516;

/// Maximum packet size (including 4-byte length prefix) for classic `side-band` (non-64k).
pub const SIDEBAND_SMALL_MAX_LEN: usize = 1000;

/// Strips a single trailing LF (`\n`) from a pkt-line payload, if present.
pub fn strip_pkt_lf(data: &[u8]) -> &[u8] {
    data.strip_suffix(b"\n").unwrap_or(data)
}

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

    /// Mutably borrows the underlying reader.
    pub fn get_mut(&mut self) -> &mut R {
        &mut self.inner
    }

    /// Consumes the wrapper and returns the reader.
    pub fn into_inner(self) -> R {
        self.inner
    }

    /// Reads the next packet, returning `Ok(None)` on clean EOF at a packet boundary.
    ///
    /// A truncated 4-byte length prefix or truncated payload returns an `UnexpectedEof` error.
    pub fn read_packet_opt(&mut self) -> Result<Option<Packet>> {
        let mut len_buf = [0u8; 4];
        let mut filled = 0usize;
        while filled < 4 {
            match self.inner.read(&mut len_buf[filled..]) {
                Ok(0) => {
                    if filled == 0 {
                        return Ok(None);
                    }
                    return Err(Error::Io(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated pkt-line length prefix",
                    )));
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(Error::Io(e)),
            }
        }

        if !len_buf.iter().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::Protocol(format!(
                "bad pkt-line length {:?}",
                len_buf
            )));
        }

        let len = std::str::from_utf8(&len_buf)
            .ok()
            .and_then(|s| usize::from_str_radix(s, 16).ok())
            .ok_or_else(|| Error::Protocol(format!("bad pkt-line length {:?}", len_buf)))?;

        match len {
            0 => Ok(Some(Packet::Flush)),
            1 => Ok(Some(Packet::Delim)),
            2 => Ok(Some(Packet::ResponseEnd)),
            3 => Err(Error::Protocol("pkt-line length 3 is invalid".into())),
            n if n > MAX_PKT_LEN => Err(Error::Protocol(format!(
                "pkt-line too long: {} (max {})",
                n, MAX_PKT_LEN
            ))),
            n => {
                let payload_len = n - 4;
                if payload_len == 0 {
                    return Ok(Some(Packet::Data(Vec::new())));
                }
                let mut buf = vec![0u8; payload_len];
                self.inner.read_exact(&mut buf)?;
                Ok(Some(Packet::Data(buf)))
            }
        }
    }

    /// Reads the next packet, returning an `UnexpectedEof` error on EOF.
    pub fn read_packet(&mut self) -> Result<Packet> {
        self.read_packet_opt()?.ok_or_else(|| {
            Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading pkt-line",
            ))
        })
    }

    /// Reads packets until a flush packet, collecting data payloads.
    pub fn read_until_flush(&mut self) -> Result<Vec<Vec<u8>>> {
        let mut out = Vec::new();
        loop {
            match self.read_packet()? {
                Packet::Data(d) => out.push(d),
                Packet::Flush => return Ok(out),
                Packet::Delim | Packet::ResponseEnd => {
                    return Err(Error::Protocol("unexpected delim/response-end".into()));
                }
            }
        }
    }

    /// Reads data packets until either a delimiter (`0001`) or flush (`0000`) packet.
    ///
    /// Returns `(payloads, terminator)` where `terminator` is `Packet::Delim` or `Packet::Flush`.
    pub fn read_until_delim_or_flush(&mut self) -> Result<(Vec<Vec<u8>>, Packet)> {
        let mut out = Vec::new();
        loop {
            match self.read_packet()? {
                Packet::Data(d) => out.push(d),
                Packet::Delim => return Ok((out, Packet::Delim)),
                Packet::Flush => return Ok((out, Packet::Flush)),
                Packet::ResponseEnd => {
                    return Err(Error::Protocol(
                        "unexpected response-end while expecting delim or flush".into(),
                    ));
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

    /// Borrows the underlying writer.
    pub fn get_ref(&self) -> &W {
        &self.inner
    }

    /// Mutably borrows the underlying writer.
    pub fn get_mut(&mut self) -> &mut W {
        &mut self.inner
    }

    /// Writes a data packet (`0004` for empty payload, up to `MAX_PKT_DATA` bytes).
    pub fn write_packet(&mut self, data: &[u8]) -> Result<()> {
        if data.len() > MAX_PKT_DATA {
            return Err(Error::Protocol(format!(
                "pkt-line payload too large: {} (max {})",
                data.len(),
                MAX_PKT_DATA
            )));
        }
        write!(self.inner, "{:04x}", data.len() + 4)?;
        self.inner.write_all(data)?;
        Ok(())
    }

    /// Writes a data packet with a trailing newline (`\n`).
    pub fn write_line(&mut self, data: &[u8]) -> Result<()> {
        if data.len() >= MAX_PKT_DATA {
            return Err(Error::Protocol(format!(
                "pkt-line payload too large with newline: {} (max {})",
                data.len() + 1,
                MAX_PKT_DATA
            )));
        }
        let mut buf = Vec::with_capacity(data.len() + 1);
        buf.extend_from_slice(data);
        buf.push(b'\n');
        self.write_packet(&buf)
    }

    /// Writes a UTF-8 line with a trailing newline (`\n`).
    pub fn write_text(&mut self, line: &str) -> Result<()> {
        self.write_line(line.as_bytes())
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

/// Demultiplexes a sideband stream into data / progress / error channels.
#[derive(Debug)]
pub struct SidebandReader<R: BufRead> {
    inner: PktLineReader<R>,
}

impl<R: BufRead> SidebandReader<R> {
    /// Wraps a pkt-line reader.
    pub fn new(inner: PktLineReader<R>) -> Self {
        SidebandReader { inner }
    }

    /// Mutably borrows the underlying pkt-line reader.
    pub fn get_mut(&mut self) -> &mut PktLineReader<R> {
        &mut self.inner
    }

    /// Consumes the wrapper and returns the pkt-line reader.
    pub fn into_inner(self) -> PktLineReader<R> {
        self.inner
    }

    /// Reads the next sideband packet, returning `Ok(Some((band, payload)))` or `Ok(None)` on flush.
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
            Packet::Delim | Packet::ResponseEnd => Err(Error::Protocol(
                "unexpected delim/response-end in sideband".into(),
            )),
        }
    }

    /// Demultiplexes the sideband stream until flush:
    /// - Band 1 (`BAND_DATA`) is written to `data_out`.
    /// - Band 2 (`BAND_PROGRESS`) is written to `progress_out`.
    /// - Band 3 (`BAND_ERROR`) immediately returns `Err(Error::Rejected(message))`.
    /// - Any other band returns `Err(Error::Protocol(...))`.
    pub fn demux_to<W1: Write, W2: Write>(
        &mut self,
        data_out: &mut W1,
        progress_out: &mut W2,
    ) -> Result<()> {
        while let Some((band, payload)) = self.read_band()? {
            match band {
                BAND_DATA => data_out.write_all(&payload)?,
                BAND_PROGRESS => progress_out.write_all(&payload)?,
                BAND_ERROR => {
                    let msg = String::from_utf8_lossy(&payload)
                        .trim_end_matches(['\r', '\n'])
                        .to_string();
                    return Err(Error::Rejected(msg));
                }
                other => {
                    return Err(Error::Protocol(format!(
                        "invalid sideband channel {}",
                        other
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Multiplexes payloads onto sideband channels with configurable max packet size.
#[derive(Debug)]
pub struct SidebandWriter<W: Write> {
    inner: PktLineWriter<W>,
    max_packet_size: usize,
}

impl<W: Write> SidebandWriter<W> {
    /// Wraps a pkt-line writer using the `side-band-64k` packet limit (`65520` bytes).
    pub fn new(inner: PktLineWriter<W>) -> Self {
        SidebandWriter {
            inner,
            max_packet_size: MAX_PKT_LEN,
        }
    }

    /// Wraps a pkt-line writer with an explicit maximum pkt-line length (including the
    /// 4-byte length header and 1-byte band prefix).
    ///
    /// Use `SIDEBAND_SMALL_MAX_LEN` (1000) for `side-band` and `MAX_PKT_LEN` (65520) for
    /// `side-band-64k`.
    pub fn with_max_packet_size(
        inner: PktLineWriter<W>,
        max_packet_size: usize,
    ) -> Result<Self> {
        if !(6..=MAX_PKT_LEN).contains(&max_packet_size) {
            return Err(Error::Protocol(format!(
                "invalid sideband max packet size: {} (must be 6..={})",
                max_packet_size, MAX_PKT_LEN
            )));
        }
        Ok(SidebandWriter {
            inner,
            max_packet_size,
        })
    }

    /// Configured maximum pkt-line length (including header and band byte).
    pub fn max_packet_size(&self) -> usize {
        self.max_packet_size
    }

    /// Maximum payload bytes carried in a single sideband packet (`max_packet_size - 5`).
    pub fn max_payload_size(&self) -> usize {
        self.max_packet_size - 5
    }

    /// Writes `payload` on `band`, splitting oversized payloads across packets.
    pub fn write_band(&mut self, band: u8, payload: &[u8]) -> Result<()> {
        let chunk_size = self.max_payload_size();
        for chunk in payload.chunks(chunk_size) {
            let mut buf = Vec::with_capacity(chunk.len() + 1);
            buf.push(band);
            buf.extend_from_slice(chunk);
            self.inner.write_packet(&buf)?;
        }
        Ok(())
    }

    /// Writes pack/primary payload on band 1 (`BAND_DATA`).
    pub fn write_data(&mut self, payload: &[u8]) -> Result<()> {
        self.write_band(BAND_DATA, payload)
    }

    /// Writes progress text on band 2 (`BAND_PROGRESS`).
    pub fn write_progress(&mut self, msg: &[u8]) -> Result<()> {
        self.write_band(BAND_PROGRESS, msg)
    }

    /// Writes a fatal error message on band 3 (`BAND_ERROR`).
    pub fn write_error(&mut self, msg: &[u8]) -> Result<()> {
        self.write_band(BAND_ERROR, msg)
    }

    /// Writes a flush packet.
    pub fn write_flush(&mut self) -> Result<()> {
        self.inner.write_flush()
    }

    /// Flushes the underlying writer.
    pub fn flush(&mut self) -> Result<()> {
        self.inner.flush()
    }

    /// Consumes the wrapper and returns the pkt-line writer.
    pub fn into_inner(self) -> PktLineWriter<W> {
        self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn round_trip_data_flush_delim_response_end_and_empty_0004() {
        let mut out = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut out);
            w.write_line(b"want abc").expect("write");
            w.write_packet(b"").expect("empty 0004");
            w.write_flush().expect("flush");
            w.write_delim().expect("delim");
            w.write_response_end().expect("end");
        }
        assert!(out.starts_with(b"000dwant abc\n0004000000010002"));

        let mut r = PktLineReader::new(Cursor::new(out));
        assert_eq!(
            r.read_packet_opt().expect("pkt"),
            Some(Packet::Data(b"want abc\n".to_vec()))
        );
        assert_eq!(r.read_packet_opt().expect("pkt"), Some(Packet::Data(vec![])));
        assert_eq!(r.read_packet_opt().expect("pkt"), Some(Packet::Flush));
        assert_eq!(r.read_packet_opt().expect("pkt"), Some(Packet::Delim));
        assert_eq!(
            r.read_packet_opt().expect("pkt"),
            Some(Packet::ResponseEnd)
        );
        // Clean EOF returns Ok(None) for read_packet_opt and UnexpectedEof for read_packet
        assert_eq!(r.read_packet_opt().expect("eof"), None);
        assert!(r.read_packet().unwrap_err().is_unexpected_eof());
    }

    #[test]
    fn rejects_invalid_lengths_and_oversized_packets_on_read_and_write() {
        // Write rejection > 65516
        let mut out = Vec::new();
        let mut w = PktLineWriter::new(&mut out);
        let max_ok = vec![b'a'; MAX_PKT_DATA];
        w.write_packet(&max_ok).expect("max size succeeds");
        let too_big = vec![b'x'; MAX_PKT_DATA + 1];
        assert!(w.write_packet(&too_big).is_err());
        assert!(w.write_line(&max_ok).is_err());

        // Verify the max-size packet (fff0 = 65520) reads back cleanly
        let mut r_ok = PktLineReader::new(Cursor::new(out));
        assert_eq!(r_ok.read_packet().unwrap(), Packet::Data(max_ok));

        // Read rejection of 0003
        let mut r3 = PktLineReader::new(Cursor::new(b"0003"));
        assert!(matches!(r3.read_packet(), Err(Error::Protocol(_))));

        // Read rejection of fff1 (65521 > 65520) and ffff (65535)
        let mut r_big = PktLineReader::new(Cursor::new(b"fff1"));
        assert!(matches!(r_big.read_packet(), Err(Error::Protocol(_))));
        let mut r_ffff = PktLineReader::new(Cursor::new(b"ffff"));
        assert!(matches!(r_ffff.read_packet(), Err(Error::Protocol(_))));

        // Read rejection of non-hex and signed prefix `+004`
        let mut r_bad = PktLineReader::new(Cursor::new(b"zzzz"));
        assert!(matches!(r_bad.read_packet(), Err(Error::Protocol(_))));
        let mut r_plus = PktLineReader::new(Cursor::new(b"+004"));
        assert!(matches!(r_plus.read_packet(), Err(Error::Protocol(_))));

        // Truncated header and truncated payload return UnexpectedEof
        let mut r_trunc_hdr = PktLineReader::new(Cursor::new(b"00"));
        assert!(r_trunc_hdr.read_packet_opt().unwrap_err().is_unexpected_eof());
        let mut r_trunc_body = PktLineReader::new(Cursor::new(b"0008ab"));
        assert!(r_trunc_body.read_packet().unwrap_err().is_unexpected_eof());
    }

    #[test]
    fn read_until_delim_or_flush_works() {
        let mut out = Vec::new();
        {
            let mut w = PktLineWriter::new(&mut out);
            w.write_text("command=ls-refs").unwrap();
            w.write_delim().unwrap();
            w.write_text("peel").unwrap();
            w.write_text("symrefs").unwrap();
            w.write_flush().unwrap();
        }
        let mut r = PktLineReader::new(Cursor::new(out));
        let (hdr, term1) = r.read_until_delim_or_flush().unwrap();
        assert_eq!(term1, Packet::Delim);
        assert_eq!(hdr, vec![b"command=ls-refs\n".to_vec()]);
        let (args, term2) = r.read_until_delim_or_flush().unwrap();
        assert_eq!(term2, Packet::Flush);
        assert_eq!(args, vec![b"peel\n".to_vec(), b"symrefs\n".to_vec()]);
    }

    #[test]
    fn sideband_round_trip_and_demux_to() {
        let mut out = Vec::new();
        {
            let mut w = SidebandWriter::new(PktLineWriter::new(&mut out));
            w.write_data(b"PACK").unwrap();
            w.write_progress(b"Enumerating objects\n").unwrap();
            w.write_data(b"1234").unwrap();
            w.write_flush().unwrap();
        }

        let mut data_out = Vec::new();
        let mut progress_out = Vec::new();
        let mut r = SidebandReader::new(PktLineReader::new(Cursor::new(out)));
        r.demux_to(&mut data_out, &mut progress_out).unwrap();
        assert_eq!(data_out, b"PACK1234");
        assert_eq!(progress_out, b"Enumerating objects\n");
    }

    #[test]
    fn sideband_band3_fatal_error_and_unknown_band() {
        let mut err_stream = Vec::new();
        {
            let mut w = SidebandWriter::new(PktLineWriter::new(&mut err_stream));
            w.write_data(b"partial").unwrap();
            w.write_error(b"fatal: repository not found\n").unwrap();
            w.write_flush().unwrap();
        }
        let mut data = Vec::new();
        let mut prog = Vec::new();
        let mut r = SidebandReader::new(PktLineReader::new(Cursor::new(err_stream)));
        match r.demux_to(&mut data, &mut prog) {
            Err(Error::Rejected(msg)) => assert_eq!(msg, "fatal: repository not found"),
            other => panic!("expected Rejected error, got {:?}", other),
        }

        // Unknown band 9
        let mut bad_stream = Vec::new();
        {
            let mut w = SidebandWriter::new(PktLineWriter::new(&mut bad_stream));
            w.write_band(9, b"mystery").unwrap();
            w.write_flush().unwrap();
        }
        let mut r2 = SidebandReader::new(PktLineReader::new(Cursor::new(bad_stream)));
        assert!(matches!(
            r2.demux_to(&mut Vec::new(), &mut Vec::new()),
            Err(Error::Protocol(_))
        ));
    }

    #[test]
    fn sideband_chunking_small_1000_vs_64k() {
        let payload = vec![0xab; 2500];

        // 1000-byte side-band => max 995 payload bytes per packet => 3 packets (995 + 995 + 510)
        let mut small_wire = Vec::new();
        {
            let mut w = SidebandWriter::with_max_packet_size(
                PktLineWriter::new(&mut small_wire),
                SIDEBAND_SMALL_MAX_LEN,
            )
            .unwrap();
            assert_eq!(w.max_packet_size(), 1000);
            assert_eq!(w.max_payload_size(), 995);
            w.write_data(&payload).unwrap();
            w.write_flush().unwrap();
        }
        let mut r_small = SidebandReader::new(PktLineReader::new(Cursor::new(&small_wire)));
        let mut chunk_lens = Vec::new();
        let mut reassembled = Vec::new();
        while let Some((band, data)) = r_small.read_band().unwrap() {
            assert_eq!(band, BAND_DATA);
            chunk_lens.push(data.len());
            reassembled.extend_from_slice(&data);
        }
        assert_eq!(chunk_lens, vec![995, 995, 510]);
        assert_eq!(reassembled, payload);

        // 64k side-band => 70000 bytes splits into 65515 + 4485
        let large_payload = vec![0xcd; 70_000];
        let mut large_wire = Vec::new();
        {
            let mut w = SidebandWriter::new(PktLineWriter::new(&mut large_wire));
            assert_eq!(w.max_packet_size(), MAX_PKT_LEN);
            assert_eq!(w.max_payload_size(), 65515);
            w.write_data(&large_payload).unwrap();
            w.write_flush().unwrap();
        }
        let mut r_large = SidebandReader::new(PktLineReader::new(Cursor::new(&large_wire)));
        let mut large_lens = Vec::new();
        let mut large_reassembled = Vec::new();
        while let Some((band, data)) = r_large.read_band().unwrap() {
            assert_eq!(band, BAND_DATA);
            large_lens.push(data.len());
            large_reassembled.extend_from_slice(&data);
        }
        assert_eq!(large_lens, vec![65515, 4485]);
        assert_eq!(large_reassembled, large_payload);

        // Reject invalid max_packet_size
        let mut sink = Vec::new();
        assert!(SidebandWriter::with_max_packet_size(PktLineWriter::new(&mut sink), 5).is_err());
        assert!(SidebandWriter::with_max_packet_size(
            PktLineWriter::new(&mut sink),
            MAX_PKT_LEN + 1
        )
        .is_err());
    }
}
