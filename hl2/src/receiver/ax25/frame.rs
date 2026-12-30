//! AX.25 v2.2 frame parsing, HDLC bit framing (NRZI + bit-stuffing), and
//! CRC-16-CCITT (FCS).
//!
//! Reference: TAPR AX.25 Link Access Protocol for Amateur Packet Radio v2.2.

use core::fmt;

/// HDLC flag octet (`0b0111_1110`).
pub const HDLC_FLAG: u8 = 0x7E;

/// Minimum valid AX.25 frame length (excluding flags and 2-byte FCS):
/// 7-byte destination + 7-byte source + 1-byte control = 15 bytes.
pub const MIN_AX25_LEN: usize = 15;

/// Maximum AX.25 frame length accepted (excluding flags and FCS).
/// Standard max: 14 (dest+src) + 8*7 (digis) + 2 (ctrl+pid) + 256 (info) = 328;
/// allow a small margin for non-standard info lengths.
pub const MAX_AX25_LEN: usize = 512;

/// Compute the AX.25 / HDLC CRC-16-CCITT (FCS).
///
/// Polynomial `x^16 + x^12 + x^5 + 1`, bit-reversed `0x8408`, initialized to
/// `0xFFFF`, final bitwise invert (`^ 0xFFFF`). Transmitted LSB-first
/// (`[fcs as u8, (fcs >> 8) as u8]`).
pub fn crc16_ccitt(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &byte in data {
        crc ^= byte as u16;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0x8408;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Verify an AX.25 frame buffer that still includes its trailing 2-byte FCS.
/// Returns `Some(payload_without_fcs)` when valid.
pub fn verify_fcs(frame_with_fcs: &[u8]) -> Option<&[u8]> {
    if frame_with_fcs.len() < MIN_AX25_LEN + 2 || frame_with_fcs.len() > MAX_AX25_LEN + 2 {
        return None;
    }
    let payload_len = frame_with_fcs.len() - 2;
    let payload = &frame_with_fcs[..payload_len];
    let rx_fcs = u16::from_le_bytes([frame_with_fcs[payload_len], frame_with_fcs[payload_len + 1]]);
    if crc16_ccitt(payload) == rx_fcs {
        Some(payload)
    } else {
        None
    }
}

/// Streaming HDLC deframer: NRZI decode → flag (`0x7E`) sync → zero-bit
/// destuffing → octet assembly → CRC-16 FCS check.
#[derive(Debug, Clone)]
pub struct HdlcDeframer {
    /// Previous raw line tone state (`true` = mark, `false` = space) for NRZI.
    prev_tone: bool,
    /// Rolling 8-bit shift register (MSB = most recently received bit).
    shift: u8,
    /// True once we've seen a flag and are accumulating frame octets.
    in_frame: bool,
    /// Consecutive `1` bits seen since the last `0` (for bit-destuffing & abort).
    ones: u8,
    /// Current octet being assembled (LSB-first).
    cur_byte: u8,
    /// Number of data bits currently accumulated in `cur_byte` (0..8).
    bit_count: u8,
    /// Accumulated frame bytes (including trailing 2-byte FCS before check).
    buf: Vec<u8>,
}

impl Default for HdlcDeframer {
    fn default() -> Self {
        Self::new()
    }
}

impl HdlcDeframer {
    pub fn new() -> Self {
        Self {
            prev_tone: false,
            shift: 0,
            in_frame: false,
            ones: 0,
            cur_byte: 0,
            bit_count: 0,
            buf: Vec::with_capacity(128),
        }
    }

    /// Reset frame accumulation state (e.g. on carrier loss).
    pub fn reset(&mut self) {
        self.in_frame = false;
        self.ones = 0;
        self.cur_byte = 0;
        self.bit_count = 0;
        self.buf.clear();
    }

    /// Feed one demodulated line tone (`true` = mark, `false` = space).
    ///
    /// NRZI convention: **no transition** = `1`, **transition** = `0`.
    /// Returns `Some(raw_ax25_payload_without_fcs)` when a valid frame closes.
    pub fn push_tone(&mut self, tone: bool) -> Option<Vec<u8>> {
        let bit = tone == self.prev_tone;
        self.prev_tone = tone;
        self.push_nrzi_bit(bit)
    }

    /// Feed one already-NRZI-decoded bit (`true` = 1, `false` = 0).
    pub fn push_nrzi_bit(&mut self, bit: bool) -> Option<Vec<u8>> {
        self.shift = (self.shift >> 1) | if bit { 0x80 } else { 0 };

        // Check for HDLC flag (`01111110`): 6 ones bounded by zeros.
        if self.shift == HDLC_FLAG {
            let mut out = None;
            if self.in_frame && self.bit_count == 7 {
                // The leading `0` of this flag wasn't buffered yet, and the 6
                // `1`s + final `0` of the flag shifted 7 extra bits into
                // `cur_byte` (the leading `0` of `0x7E` was bit 0, then 6 ones
                // = 7 bits before the closing `0`). So an octet-aligned frame
                // ends with `bit_count == 7`!
                if let Some(payload) = verify_fcs(&self.buf) {
                    out = Some(payload.to_vec());
                }
            }
            self.in_frame = true;
            self.ones = 0;
            self.cur_byte = 0;
            self.bit_count = 0;
            self.buf.clear();
            return out;
        }

        if !self.in_frame {
            return None;
        }

        if bit {
            self.ones += 1;
            if self.ones >= 7 {
                // Abort sequence (`1111111`) — discard current frame.
                self.reset();
                return None;
            }
            self.cur_byte = (self.cur_byte >> 1) | 0x80;
            self.bit_count += 1;
        } else {
            if self.ones == 5 {
                // Stuffed zero bit right after five consecutive ones: drop it!
                self.ones = 0;
                return None;
            }
            self.ones = 0;
            self.cur_byte >>= 1;
            self.bit_count += 1;
        }

        if self.bit_count == 8 {
            if self.buf.len() < MAX_AX25_LEN + 2 {
                self.buf.push(self.cur_byte);
            } else {
                // Oversized frame — abort.
                self.reset();
                return None;
            }
            self.cur_byte = 0;
            self.bit_count = 0;
        }

        None
    }
}

/// Encode a raw AX.25 payload (without FCS or flags) into a sequence of
/// NRZI-encoded line tones (`true` = mark, `false` = space), prefixed with
/// `preamble_flags` and suffixed with `tail_flags` HDLC `0x7E` flags.
///
/// Used both for synthetic end-to-end tests and future TX AFSK modulation.
pub fn hdlc_encode_tones(payload: &[u8], preamble_flags: usize, tail_flags: usize) -> Vec<bool> {
    let fcs = crc16_ccitt(payload);
    let mut nrzi_bits = Vec::with_capacity((preamble_flags + payload.len() + 2 + tail_flags) * 9);

    let push_flag = |bits: &mut Vec<bool>| {
        for i in 0..8 {
            bits.push((HDLC_FLAG >> i) & 1 != 0);
        }
    };

    for _ in 0..preamble_flags {
        push_flag(&mut nrzi_bits);
    }

    let mut ones = 0u8;
    for &byte in payload.iter().chain(&fcs.to_le_bytes()) {
        for i in 0..8 {
            let b = (byte >> i) & 1 != 0;
            nrzi_bits.push(b);
            if b {
                ones += 1;
                if ones == 5 {
                    nrzi_bits.push(false); // stuff a 0 after five 1s
                    ones = 0;
                }
            } else {
                ones = 0;
            }
        }
    }

    for _ in 0..tail_flags {
        push_flag(&mut nrzi_bits);
    }

    // NRZI encode: `1` = keep tone, `0` = toggle tone.
    let mut tone = true;
    let mut tones = Vec::with_capacity(nrzi_bits.len());
    for bit in nrzi_bits {
        if !bit {
            tone = !tone;
        }
        tones.push(tone);
    }
    tones
}

/// One AX.25 callsign + SSID address field (7 bytes on wire).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ax25Call {
    /// Trimmed uppercase ASCII callsign (1..=6 chars).
    pub call: String,
    /// Secondary Station Identifier (`0..=15`).
    pub ssid: u8,
    /// Has-been-repeated (`H`) bit (or Command/Response bit on dest/src).
    pub repeated: bool,
    /// Raw 7th octet (SSID byte) preserved for Mic-E / C/R inspection.
    pub raw_ssid_byte: u8,
    /// Raw unshifted 6 ASCII callsign bytes (needed verbatim for APRS Mic-E).
    pub raw_call: [u8; 6],
}

impl Ax25Call {
    /// Decode one 7-byte AX.25 address field. Returns `(call, is_last_address)`.
    pub fn decode(bytes: &[u8; 7]) -> Option<(Self, bool)> {
        let mut raw_call = [0u8; 6];
        for (i, &b) in bytes[..6].iter().enumerate() {
            // AX.25 shifts each 7-bit ASCII char left by 1 bit.
            let ch = b >> 1;
            if !(0x20..=0x7E).contains(&ch) {
                return None;
            }
            raw_call[i] = ch;
        }
        let call = core::str::from_utf8(&raw_call)
            .ok()?
            .trim_end()
            .to_ascii_uppercase();
        if call.is_empty() {
            return None;
        }
        let raw_ssid_byte = bytes[6];
        let ssid = (raw_ssid_byte >> 1) & 0x0F;
        let repeated = (raw_ssid_byte & 0x80) != 0;
        let is_last = (raw_ssid_byte & 0x01) != 0;
        Some((
            Self {
                call,
                ssid,
                repeated,
                raw_ssid_byte,
                raw_call,
            },
            is_last,
        ))
    }

    /// Encode this callsign into 7 AX.25 wire bytes.
    pub fn encode(&self, is_last: bool) -> [u8; 7] {
        let mut out = [b' ' << 1; 7];
        for (i, b) in self.call.bytes().take(6).enumerate() {
            out[i] = (b.to_ascii_uppercase() & 0x7F) << 1;
        }
        let mut ssid_byte = 0x60 | ((self.ssid & 0x0F) << 1);
        if self.repeated {
            ssid_byte |= 0x80;
        }
        if is_last {
            ssid_byte |= 0x01;
        }
        out[6] = ssid_byte;
        out
    }

    /// Format as `"CALL"` (when SSID == 0) or `"CALL-N"` (when SSID > 0).
    pub fn display_no_star(&self) -> String {
        if self.ssid == 0 {
            self.call.clone()
        } else {
            format!("{}-{}", self.call, self.ssid)
        }
    }
}

impl fmt::Display for Ax25Call {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display_no_star())
    }
}

/// A parsed AX.25 frame (verified FCS already stripped).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ax25Frame {
    /// Exact raw AX.25 bytes (no flags, no FCS) — suitable for KISS output.
    pub raw: Vec<u8>,
    pub dest: Ax25Call,
    pub src: Ax25Call,
    pub digis: Vec<Ax25Call>,
    pub control: u8,
    pub pid: Option<u8>,
    pub info: Vec<u8>,
}

impl Ax25Frame {
    /// Parse a verified AX.25 frame payload (without HDLC flags or 2-byte FCS).
    pub fn parse(raw: &[u8]) -> Option<Self> {
        if raw.len() < MIN_AX25_LEN {
            return None;
        }
        let (dest, dest_last) = Ax25Call::decode(raw[0..7].try_into().ok()?)?;
        if dest_last {
            return None; // Must have at least dest + src.
        }
        let (src, mut last) = Ax25Call::decode(raw[7..14].try_into().ok()?)?;
        let mut pos = 14usize;
        let mut digis = Vec::new();
        while !last {
            if pos + 7 > raw.len() || digis.len() >= 8 {
                return None;
            }
            let (digi, is_last) = Ax25Call::decode(raw[pos..pos + 7].try_into().ok()?)?;
            digis.push(digi);
            last = is_last;
            pos += 7;
        }
        if pos >= raw.len() {
            return None; // Missing control field.
        }
        let control = raw[pos];
        pos += 1;

        // PID is present for I-frames (bit 0 == 0) and UI-frames (`control & 0xEF == 0x03`).
        let has_pid = (control & 0x01) == 0 || (control & 0xEF) == 0x03;
        let pid = if has_pid && pos < raw.len() {
            let p = raw[pos];
            pos += 1;
            Some(p)
        } else {
            None
        };
        let info = raw[pos..].to_vec();

        Some(Self {
            raw: raw.to_vec(),
            dest,
            src,
            digis,
            control,
            pid,
            info,
        })
    }

    /// Build a UI (`control = 0x03`, `pid = 0xF0`) AX.25 frame (useful for
    /// APRS synthesis, tests, and future TX).
    pub fn build_ui(src: &str, dest: &str, digis: &[&str], info: &[u8]) -> Option<Self> {
        let parse_call = |s: &str| -> Option<Ax25Call> {
            let (s, repeated) = match s.strip_suffix('*') {
                Some(stripped) => (stripped, true),
                None => (s, false),
            };
            let (call, ssid) = match s.split_once('-') {
                Some((c, n)) => (c.trim(), n.trim().parse::<u8>().ok()?),
                None => (s.trim(), 0),
            };
            if call.is_empty() || call.len() > 6 || ssid > 15 {
                return None;
            }
            let mut raw_call = [b' '; 6];
            for (i, b) in call.bytes().enumerate() {
                raw_call[i] = b.to_ascii_uppercase();
            }
            Some(Ax25Call {
                call: call.to_ascii_uppercase(),
                ssid,
                repeated,
                raw_ssid_byte: 0x60 | ((ssid & 0x0F) << 1) | if repeated { 0x80 } else { 0 },
                raw_call,
            })
        };

        let dest_c = parse_call(dest)?;
        let src_c = parse_call(src)?;
        let mut digi_cs = Vec::with_capacity(digis.len());
        for d in digis {
            digi_cs.push(parse_call(d)?);
        }

        let mut raw = Vec::with_capacity(16 + digi_cs.len() * 7 + info.len());
        raw.extend_from_slice(&dest_c.encode(false));
        raw.extend_from_slice(&src_c.encode(digi_cs.is_empty()));
        for (i, d) in digi_cs.iter().enumerate() {
            raw.extend_from_slice(&d.encode(i + 1 == digi_cs.len()));
        }
        raw.push(0x03); // UI
        raw.push(0xF0); // No layer 3
        raw.extend_from_slice(info);
        Self::parse(&raw)
    }

    /// True if this is an Unnumbered Information (`UI`) frame carrying no-L3
    /// payload (`PID = 0xF0`) — the standard APRS frame type.
    pub fn is_aprs_ui(&self) -> bool {
        (self.control & 0xEF) == 0x03 && self.pid == Some(0xF0)
    }

    /// True if at least one digipeater in the path has its `H` (repeated) bit
    /// set — meaning we received this frame via a digipeater, not direct RF.
    pub fn was_digipeated(&self) -> bool {
        self.digis.iter().any(|d| d.repeated)
    }

    /// Comma-separated digipeater path string (`"WIDE1-1*,WIDE2-1"`).
    pub fn path_string(&self) -> String {
        self.digis
            .iter()
            .map(|d| {
                if d.repeated {
                    format!("{}*", d.display_no_star())
                } else {
                    d.display_no_star()
                }
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Standard TNC2 monitor string: `SRC>DEST[,DIGI1*,DIGI2]:info`.
    pub fn to_tnc2(&self) -> String {
        let mut s = format!(
            "{}>{}",
            self.src.display_no_star(),
            self.dest.display_no_star()
        );
        for d in &self.digis {
            s.push(',');
            s.push_str(&d.display_no_star());
            if d.repeated {
                s.push('*');
            }
        }
        s.push(':');
        for &b in &self.info {
            if (0x20..=0x7E).contains(&b) {
                s.push(b as char);
            } else if b == b'\r' || b == b'\n' {
                // Trim trailing CR/LF from monitor text.
            } else {
                s.push_str(&format!("<0x{b:02X}>"));
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc16_matches_known_vector() {
        // Standard CRC-16/X-25 ("123456789") = 0x906E.
        assert_eq!(crc16_ccitt(b"123456789"), 0x906E);
    }

    #[test]
    fn hdlc_roundtrip_with_bit_stuffing_and_ax25_parse() {
        // Include 0xFF and 0x7E inside the info field to exercise bit stuffing.
        let frame = Ax25Frame::build_ui(
            "N1ABC-9",
            "APRS",
            &["WIDE1-1*", "WIDE2-1"],
            b"!4221.60N/07103.53W>Test \xFF\x7E packet",
        )
        .unwrap();
        let tones = hdlc_encode_tones(&frame.raw, 6, 3);
        let mut deframer = HdlcDeframer::new();
        let mut decoded = Vec::new();
        for t in tones {
            if let Some(raw) = deframer.push_tone(t) {
                decoded.push(raw);
            }
        }
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0], frame.raw);

        let parsed = Ax25Frame::parse(&decoded[0]).unwrap();
        assert_eq!(parsed.src.display_no_star(), "N1ABC-9");
        assert_eq!(parsed.dest.display_no_star(), "APRS");
        assert_eq!(parsed.path_string(), "WIDE1-1*,WIDE2-1");
        assert!(parsed.is_aprs_ui());
        assert!(parsed.was_digipeated());
    }

    #[test]
    fn corrupted_bit_fails_fcs() {
        let frame = Ax25Frame::build_ui("W1AW", "APRS", &[], b">Status text").unwrap();
        let mut tones = hdlc_encode_tones(&frame.raw, 4, 2);
        let mid = tones.len() / 2;
        tones[mid] = !tones[mid];
        let mut deframer = HdlcDeframer::new();
        let mut hits = 0;
        for t in tones {
            if deframer.push_tone(t).is_some() {
                hits += 1;
            }
        }
        assert_eq!(hits, 0);
    }
}
