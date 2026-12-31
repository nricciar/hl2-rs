//! KISS TNC wire framing (TAPR KISS protocol, Chepponis & Karn 1987).
//!
//! Used by the server's KISS-over-TCP TNC (`api/src/kiss_tnc.rs`) to stream
//! decoded AX.25 frames to standard amateur packet / APRS applications
//! (`YAAC`, `Xastir`, `aprx`, `LinBPQ`, `Pat`, `kissutil`, etc.) and to parse
//! inbound KISS command/data frames from those clients.

/// Frame End delimiter.
pub const FEND: u8 = 0xC0;
/// Frame Escape byte.
pub const FESC: u8 = 0xDB;
/// Transposed Frame End (`FESC TFEND` encodes a literal `FEND`).
pub const TFEND: u8 = 0xDC;
/// Transposed Frame Escape (`FESC TFESC` encodes a literal `FESC`).
pub const TFESC: u8 = 0xDD;

/// Decoded KISS command nibble (low 4 bits of the type byte; high 4 bits are
/// the TNC port number `0..=15`, except `0xFF` which is `Return`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KissCmd {
    /// `0x00` — raw AX.25 data frame.
    Data,
    /// `0x01` — transmitter keyup delay (10 ms units).
    TxDelay,
    /// `0x02` — CSMA persistence parameter `p` (0..=255).
    Persistence,
    /// `0x03` — CSMA slot time (10 ms units).
    SlotTime,
    /// `0x04` — TX tail time (10 ms units, obsolete).
    TxTail,
    /// `0x05` — full duplex (`0` = half, non-zero = full).
    FullDuplex,
    /// `0x06` — vendor-specific hardware command.
    SetHardware,
    /// `0xFF` — exit KISS mode.
    Return,
    /// Any other command nibble (`0x07..=0x0E`).
    Unknown(u8),
}

/// One decoded KISS frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KissFrame {
    pub port: u8,
    pub cmd: KissCmd,
    pub data: Vec<u8>,
}

/// Encode a KISS frame (`[FEND, (port << 4) | cmd, escaped_payload..., FEND]`).
///
/// For received AX.25 frames, pass `port = 0`, `cmd = KissCmd::Data`, and the
/// verified raw AX.25 bytes (without HDLC flags or FCS).
pub fn kiss_encode(port: u8, cmd: KissCmd, payload: &[u8]) -> Vec<u8> {
    let type_byte = match cmd {
        KissCmd::Data => (port & 0x0F) << 4,
        KissCmd::TxDelay => ((port & 0x0F) << 4) | 0x01,
        KissCmd::Persistence => ((port & 0x0F) << 4) | 0x02,
        KissCmd::SlotTime => ((port & 0x0F) << 4) | 0x03,
        KissCmd::TxTail => ((port & 0x0F) << 4) | 0x04,
        KissCmd::FullDuplex => ((port & 0x0F) << 4) | 0x05,
        KissCmd::SetHardware => ((port & 0x0F) << 4) | 0x06,
        KissCmd::Return => 0xFF,
        KissCmd::Unknown(n) => ((port & 0x0F) << 4) | (n & 0x0F),
    };
    let mut out = Vec::with_capacity(payload.len() + 8);
    out.push(FEND);
    push_escaped(&mut out, type_byte);
    for &b in payload {
        push_escaped(&mut out, b);
    }
    out.push(FEND);
    out
}

#[inline]
fn push_escaped(out: &mut Vec<u8>, b: u8) {
    match b {
        FEND => {
            out.push(FESC);
            out.push(TFEND);
        }
        FESC => {
            out.push(FESC);
            out.push(TFESC);
        }
        _ => out.push(b),
    }
}

/// Streaming KISS byte decoder (handles arbitrary TCP chunking and back-to-back
/// `FEND` delimiters).
#[derive(Debug, Default)]
pub struct KissDecoder {
    in_frame: bool,
    escaped: bool,
    buf: Vec<u8>,
}

/// Maximum buffered KISS frame size (guards against unbounded memory from a
/// misbehaving TCP peer).
const MAX_KISS_BUF: usize = 2048;

impl KissDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a slice of raw bytes from a TCP stream and collect all complete
    /// [`KissFrame`]s.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<KissFrame> {
        let mut out = Vec::new();
        for &b in bytes {
            if b == FEND {
                if self.in_frame && !self.buf.is_empty() {
                    if let Some(frame) = decode_kiss_buf(&self.buf) {
                        out.push(frame);
                    }
                }
                self.in_frame = true;
                self.escaped = false;
                self.buf.clear();
                continue;
            }
            if !self.in_frame {
                continue;
            }
            let val = if self.escaped {
                self.escaped = false;
                match b {
                    TFEND => FEND,
                    TFESC => FESC,
                    other => other,
                }
            } else if b == FESC {
                self.escaped = true;
                continue;
            } else {
                b
            };
            if self.buf.len() < MAX_KISS_BUF {
                self.buf.push(val);
            } else {
                // Oversized frame: drop until next FEND.
                self.in_frame = false;
                self.escaped = false;
                self.buf.clear();
            }
        }
        out
    }
}

fn decode_kiss_buf(buf: &[u8]) -> Option<KissFrame> {
    let type_byte = *buf.first()?;
    let (port, cmd) = if type_byte == 0xFF {
        (0, KissCmd::Return)
    } else {
        let port = (type_byte >> 4) & 0x0F;
        let cmd = match type_byte & 0x0F {
            0x00 => KissCmd::Data,
            0x01 => KissCmd::TxDelay,
            0x02 => KissCmd::Persistence,
            0x03 => KissCmd::SlotTime,
            0x04 => KissCmd::TxTail,
            0x05 => KissCmd::FullDuplex,
            0x06 => KissCmd::SetHardware,
            n => KissCmd::Unknown(n),
        };
        (port, cmd)
    };
    Some(KissFrame {
        port,
        cmd,
        data: buf[1..].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kiss_encode_decode_roundtrip_with_escapes() {
        let payload = vec![0x01, FEND, 0x02, FESC, TFEND, TFESC, 0xFF];
        let encoded = kiss_encode(2, KissCmd::Data, &payload);
        assert_eq!(*encoded.first().unwrap(), FEND);
        assert_eq!(*encoded.last().unwrap(), FEND);
        // No unescaped FEND inside body.
        assert!(!encoded[1..encoded.len() - 1].contains(&FEND));

        // Feed byte-by-byte to test streaming chunking.
        let mut dec = KissDecoder::new();
        let mut got = Vec::new();
        for b in encoded {
            got.extend(dec.push(&[b]));
        }
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].port, 2);
        assert_eq!(got[0].cmd, KissCmd::Data);
        assert_eq!(got[0].data, payload);
    }

    #[test]
    fn kiss_handles_back_to_back_frames_and_params() {
        let mut wire = Vec::new();
        wire.extend_from_slice(&kiss_encode(0, KissCmd::TxDelay, &[30]));
        wire.extend_from_slice(&kiss_encode(0, KissCmd::Data, b"HELLO"));
        wire.extend_from_slice(&kiss_encode(0, KissCmd::Return, &[]));

        let mut dec = KissDecoder::new();
        let frames = dec.push(&wire);
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[0].cmd, KissCmd::TxDelay);
        assert_eq!(frames[0].data, vec![30]);
        assert_eq!(frames[1].cmd, KissCmd::Data);
        assert_eq!(frames[1].data, b"HELLO");
        assert_eq!(frames[2].cmd, KissCmd::Return);
    }
}
