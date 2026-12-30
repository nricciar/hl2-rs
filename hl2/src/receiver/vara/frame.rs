//! VARA HF data-frame, header-frame, and CQ-frame packing and parsing.
//!
//! Reference: SPEEDBIRD VARA HF Protocol Specification §PHY "Data-frame layout"
//! and §Ctrl "Header frame" / "CQ frames".

use super::call::{CqPayload, pack_call, term_marker, unpack_call, unpack_cq_frame};
use super::crc::{crc16_genibus, verify_frame_crc};
use super::params::Bandwidth;

/// Control-frame format (F0 = most robust, F2 = fastest).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CtrlFormat {
    F0 = 0,
    F1 = 1,
    F2 = 2,
}

impl CtrlFormat {
    pub const fn from_bits(v: u8) -> Self {
        match v & 0x03 {
            0 => CtrlFormat::F0,
            1 => CtrlFormat::F1,
            _ => CtrlFormat::F2,
        }
    }
}

/// Decoded control byte (`frame[F - 3]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlByte {
    /// Control format the receiver should use for its reply (bits 7..6).
    pub reply: CtrlFormat,
    /// Payload uses negotiated link compression (bit 5).
    pub compressed: bool,
    /// Sender queue hint `0..=6` (bits 4..2).
    pub hint: u8,
    /// Last frame of this turn; next-level byte present at `F - 4` (bit 1).
    pub last: bool,
    /// Payload fills the entire field with no `0x14` terminator (bit 0).
    pub full: bool,
}

impl ControlByte {
    pub const fn to_byte(self) -> u8 {
        ((self.reply as u8) << 6)
            | ((self.compressed as u8) << 5)
            | ((self.hint & 0x07) << 2)
            | ((self.last as u8) << 1)
            | (self.full as u8)
    }

    pub const fn from_byte(b: u8) -> Self {
        Self {
            reply: CtrlFormat::from_bits(b >> 6),
            compressed: (b & 0x20) != 0,
            hint: (b >> 2) & 0x07,
            last: (b & 0x02) != 0,
            full: (b & 0x01) != 0,
        }
    }
}

/// Compression mode advertised in the session header frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionMode {
    Off,
    Text,
    Files,
    Unknown(u8),
}

impl CompressionMode {
    pub const fn from_bits(v: u8) -> Self {
        match v & 0x03 {
            0 => Self::Off,
            1 => Self::Text,
            2 => Self::Files,
            x => Self::Unknown(x),
        }
    }

    pub const fn to_bits(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Text => 1,
            Self::Files => 2,
            Self::Unknown(x) => x & 0x03,
        }
    }
}

/// Parsed caller identification header frame (first data frame of a session).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeaderFrame {
    pub callsign: String,
    pub valid: bool,
    pub compression: CompressionMode,
    pub registered: bool,
    pub offer_level: u8,
    pub reply_format: CtrlFormat,
    pub hint: u8,
}

impl HeaderFrame {
    /// Pack a header frame into `frame_len` bytes (including next-level, control byte, and CRC).
    pub fn pack(&self, frame_len: usize) -> Vec<u8> {
        let mut payload = [0u8; 8];
        payload[..6].copy_from_slice(&pack_call(&self.callsign));
        payload[6] = 0x00;
        payload[7] =
            ((self.valid as u8) << 7) | (self.compression.to_bits() << 1) | (self.registered as u8);
        let marker = term_marker(&self.callsign);
        pack_data_frame(
            frame_len,
            &payload,
            self.reply_format,
            false,
            self.hint,
            Some(self.offer_level),
            marker,
        )
    }

    /// Try to parse a verified data frame as a session Header frame.
    ///
    /// Follows `Header.parse` in spec §Ctrl: CRC valid, len >= 11, `last == 1`,
    /// `compressed == 0`, byte 6 == `0x00`, and non-empty valid callsign.
    pub fn parse(frame: &[u8]) -> Option<Self> {
        if frame.len() < 11 || !verify_frame_crc(frame) {
            return None;
        }
        let ctrl = ControlByte::from_byte(frame[frame.len() - 3]);
        if !ctrl.last || ctrl.compressed {
            return None;
        }
        if frame[6] != 0x00 {
            return None;
        }
        let flags = frame[7];
        // Reserved bits 6..3 must be zero in valid headers (reduces false header detection on data frames).
        if (flags & 0x78) != 0 {
            return None;
        }
        // Check short-payload terminator if frame has room beyond the 8 header bytes.
        let room = frame.len() - 4;
        if room > 8 {
            if ctrl.full || frame[8] != 0x14 {
                return None;
            }
            if room > 9 && !frame[10..room].iter().all(|&b| b == 0) {
                return None;
            }
        }
        let packed_call: [u8; 6] = frame[..6].try_into().ok()?;
        let callsign = unpack_call(&packed_call);
        if callsign.len() < 3 {
            return None;
        }
        // Check terminator marker consistency when present
        if room > 9 {
            let expected_marker = term_marker(&callsign);
            if frame[9] != expected_marker && frame[9] != 0x00 {
                return None;
            }
        }
        let offer_level = frame[frame.len() - 4];
        if !(1..=17).contains(&offer_level) {
            return None;
        }
        Some(Self {
            callsign,
            valid: (flags & 0x80) != 0,
            compression: CompressionMode::from_bits(flags >> 1),
            registered: (flags & 0x01) != 0,
            offer_level,
            reply_format: ctrl.reply,
            hint: ctrl.hint,
        })
    }
}

/// Pack a data frame into `frame_len` bytes (including optional next-level, control byte, and CRC).
pub fn pack_data_frame(
    frame_len: usize,
    payload: &[u8],
    reply: CtrlFormat,
    compressed: bool,
    hint: u8,
    next_level: Option<u8>,
    marker: u8,
) -> Vec<u8> {
    let last = next_level.is_some();
    let room = frame_len - 3 - (last as usize);
    assert!(
        payload.len() <= room,
        "payload {} exceeds room {}",
        payload.len(),
        room
    );
    let full = payload.len() == room;
    let mut out = vec![0u8; frame_len];
    out[..payload.len()].copy_from_slice(payload);
    if !full {
        out[payload.len()] = 0x14;
        if payload.len() + 1 < room {
            out[payload.len() + 1] = marker;
        }
    }
    if let Some(nl) = next_level {
        out[frame_len - 4] = nl;
    }
    let ctrl = ControlByte {
        reply,
        compressed,
        hint,
        last,
        full,
    };
    out[frame_len - 3] = ctrl.to_byte();
    let crc = crc16_genibus(&out[..frame_len - 2]).to_be_bytes();
    out[frame_len - 2] = crc[0];
    out[frame_len - 1] = crc[1];
    out
}

/// Parsed generic data frame (after CRC verification).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedDataFrame {
    pub control: ControlByte,
    pub next_level: Option<u8>,
    /// Extracted payload bytes (with short-frame `0x14` terminator + padding stripped).
    pub payload: Vec<u8>,
    /// Observed terminator marker byte (if short frame with room for marker).
    pub marker: Option<u8>,
}

/// Parse a CRC-verified data frame.
///
/// If `expected_marker` is `Some(m)`, accepts the last `0x14` only if followed
/// by `m`, `0x00`, or end-of-field. In passive RX (`None`), accepts the last
/// `0x14` whose trailing bytes (after the optional marker byte) are all `0x00`.
pub fn parse_data_frame(frame: &[u8], expected_marker: Option<u8>) -> Option<ParsedDataFrame> {
    if frame.len() < 4 || !verify_frame_crc(frame) {
        return None;
    }
    let control = ControlByte::from_byte(frame[frame.len() - 3]);
    let next_level = if control.last {
        if frame.len() < 5 {
            return None;
        }
        Some(frame[frame.len() - 4])
    } else {
        None
    };
    let room = frame.len() - 3 - (control.last as usize);
    let field = &frame[..room];

    let (payload, marker) = if control.full {
        (field.to_vec(), None)
    } else if let Some(pos) = field.iter().rposition(|&b| b == 0x14) {
        let next_b = field.get(pos + 1).copied();
        let marker_ok = match expected_marker {
            Some(m) => next_b.is_none() || next_b == Some(m) || next_b == Some(0x00),
            None => {
                // Passive mode: trailing bytes after marker must be zero
                pos + 2 >= field.len() || field[pos + 2..].iter().all(|&b| b == 0x00)
            }
        };
        if marker_ok {
            (field[..pos].to_vec(), next_b)
        } else {
            (field.to_vec(), None)
        }
    } else {
        (field.to_vec(), None)
    };

    Some(ParsedDataFrame {
        control,
        next_level,
        payload,
        marker,
    })
}

/// High-level interpretation of any decoded VARA HF frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodedVaraFrame {
    /// 500 Hz record-15 CQ broadcast frame.
    Cq(CqPayload),
    /// Session-start caller identification header frame.
    Header(HeaderFrame),
    /// Regular ARQ or unproto KISS data frame.
    Data(ParsedDataFrame),
}

/// Classify a CRC-verified raw frame from `(bw, level)` into CQ / Header / Data.
pub fn classify_frame(
    bw: Bandwidth,
    level: u8,
    raw: &[u8],
    expected_marker: Option<u8>,
) -> Option<DecodedVaraFrame> {
    if bw == Bandwidth::Bw500 && level == 15 {
        let arr: [u8; 8] = raw.try_into().ok()?;
        return unpack_cq_frame(&arr).map(DecodedVaraFrame::Cq);
    }
    if let Some(hdr) = HeaderFrame::parse(raw) {
        return Some(DecodedVaraFrame::Header(hdr));
    }
    parse_data_frame(raw, expected_marker).map(DecodedVaraFrame::Data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_short_payload_example() {
        // F = 12, data "HI", reply = 1, hint = 3, last = 0, marker 0x5A
        // -> 48 49 14 5A 00 00 00 00 00 4C 19 DA
        let packed = pack_data_frame(12, b"HI", CtrlFormat::F1, false, 3, None, 0x5A);
        assert_eq!(
            packed,
            vec![
                0x48, 0x49, 0x14, 0x5A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x4C, 0x19, 0xDA
            ]
        );
        let parsed = parse_data_frame(&packed, Some(0x5A)).expect("parse short payload");
        assert_eq!(parsed.payload, b"HI");
        assert_eq!(parsed.marker, Some(0x5A));
        assert_eq!(parsed.control.reply, CtrlFormat::F1);
        assert_eq!(parsed.control.hint, 3);
        assert!(!parsed.control.last);
        assert!(!parsed.control.full);
    }

    #[test]
    fn spec_header_example() {
        // N0CALL-1, unregistered, offer 4, at 2300 level 4 (92 bytes):
        // 39 B0 C1 30 C0 01 | 00 | 80 | 14 FF | 00 * 80 | 04 | 02 | DD 27
        let hdr = HeaderFrame {
            callsign: "N0CALL-1".to_string(),
            valid: true,
            compression: CompressionMode::Off,
            registered: false,
            offer_level: 4,
            reply_format: CtrlFormat::F0,
            hint: 0,
        };
        let packed = hdr.pack(92);
        assert_eq!(packed.len(), 92);
        assert_eq!(
            &packed[0..10],
            &[0x39, 0xB0, 0xC1, 0x30, 0xC0, 0x01, 0x00, 0x80, 0x14, 0xFF]
        );
        assert!(packed[10..88].iter().all(|&b| b == 0));
        assert_eq!(&packed[88..92], &[0x04, 0x02, 0xDD, 0x27]);

        let parsed = HeaderFrame::parse(&packed).expect("parse header");
        assert_eq!(parsed, hdr);
    }
}
