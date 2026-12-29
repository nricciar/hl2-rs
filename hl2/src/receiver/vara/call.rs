//! VARA HF callsign hashing, 6-byte packed encoding, CQ frame packing, and
//! terminator marker calculation.
//!
//! Reference: SPEEDBIRD VARA HF Protocol Specification §Ctrl "Over-the-air
//! callsign encoding" and "CQ frames and unproto announcements".

use super::crc::{crc16_genibus, verify_frame_crc};
use super::params::Bandwidth;

/// 24-bit station callsign hash used to seed VARA HF control-frame codebooks.
///
/// Computed over the exact ASCII text (including `"-SSID"`).
pub fn call_hash(call: &str) -> u32 {
    if call.is_empty() {
        return 0;
    }
    let bytes = call.as_bytes();
    let c1 = crc16_genibus(bytes) as u32;
    let tail = if bytes.len() > 3 {
        &bytes[bytes.len() - 3..]
    } else {
        bytes
    };
    let c2 = crc16_genibus(tail) as u32;
    ((c2 >> 8) << 16) | c1
}

/// Session terminator marker byte placed after `0x14` in short data frames.
///
/// `CRC16_GENIBUS(call) >> 8`, replaced with `0x01` if `0x00` or `0x14`.
pub fn term_marker(call: &str) -> u8 {
    let m = (crc16_genibus(call.as_bytes()) >> 8) as u8;
    if m == 0x00 || m == 0x14 { 0x01 } else { m }
}

fn encode_char6(c: u8) -> u8 {
    match c {
        b'A'..=b'Z' => (c - b'A') + 1,
        b'0'..=b'9' => (c - b'0') + 27,
        _ => 0,
    }
}

fn decode_char6(code: u8) -> char {
    match code {
        1..=26 => (b'A' + (code - 1)) as char,
        27..=36 => (b'0' + (code - 27)) as char,
        _ => ' ',
    }
}

fn pack_eight_6bit(fields: [u8; 8]) -> [u8; 6] {
    let mut acc: u64 = 0;
    for &f in &fields {
        acc = (acc << 6) | ((f & 0x3F) as u64);
    }
    let b = acc.to_be_bytes();
    [b[2], b[3], b[4], b[5], b[6], b[7]]
}

fn unpack_eight_6bit(bytes: &[u8; 6]) -> [u8; 8] {
    let acc = u64::from_be_bytes([
        0, 0, bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5],
    ]);
    let mut out = [0u8; 8];
    for i in 0..8 {
        out[i] = ((acc >> (42 - 6 * i)) & 0x3F) as u8;
    }
    out
}

/// Pack a callsign (e.g. `"N0CALL"` or `"N0CALL-1"`) into the 6-byte header format.
pub fn pack_call(call: &str) -> [u8; 6] {
    let (base, ssid_str) = match call.split_once('-') {
        Some((b, s)) => (b, Some(s)),
        None => (call, None),
    };
    let mut fields = [0u8; 8];
    for (i, b) in base.bytes().take(8).enumerate() {
        fields[i] = encode_char6(b);
    }
    if base.len() <= 7 {
        fields[7] = match ssid_str {
            None => 0,
            Some("T") => 0x10,
            Some("R") => 0x11,
            Some("X") => 0x12,
            Some("L") => 0x13,
            Some(s) => match s.parse::<u8>() {
                Ok(n @ 1..=19) => n,
                _ => 0,
            },
        };
    }
    pack_eight_6bit(fields)
}

/// Unpack a 6-byte packed header callsign.
pub fn unpack_call(bytes: &[u8; 6]) -> String {
    let fields = unpack_eight_6bit(bytes);
    let mut base = String::with_capacity(7);
    for &f in &fields[..7] {
        base.push(decode_char6(f));
    }
    let trimmed = base.trim_end().to_string();
    let ssid = fields[7] & 0x1F;
    match ssid {
        0 => trimmed,
        0x10 => format!("{trimmed}-T"),
        0x11 => format!("{trimmed}-R"),
        0x12 => format!("{trimmed}-X"),
        0x13 => format!("{trimmed}-L"),
        n => format!("{trimmed}-{n}"),
    }
}

/// Pack an 8-byte CQ frame (500 Hz record 15): 6-byte call+bw+ssid + 2-byte CRC.
pub fn pack_cq_frame(call: &str, bw: Bandwidth) -> [u8; 8] {
    let (base, ssid_str) = match call.split_once('-') {
        Some((b, s)) => (b, Some(s)),
        None => (call, None),
    };
    let mut fields = [0u8; 8];
    for (i, b) in base.bytes().take(7).enumerate() {
        fields[i] = encode_char6(b);
    }
    let ssid: u8 = ssid_str
        .and_then(|s| s.parse::<u8>().ok())
        .filter(|&n| n <= 15)
        .unwrap_or(0);
    let bw_code: u8 = match bw {
        Bandwidth::Bw500 => 1,
        Bandwidth::Bw2300 => 2,
        Bandwidth::Bw2750 => 3,
    };
    fields[7] = (bw_code << 4) | (ssid & 0x0F);
    let packed = pack_eight_6bit(fields);
    let crc = crc16_genibus(&packed).to_be_bytes();
    [
        packed[0], packed[1], packed[2], packed[3], packed[4], packed[5], crc[0], crc[1],
    ]
}

/// Decoded CQ frame payload (500 Hz record 15).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CqPayload {
    pub callsign: String,
    /// `None` if `bw_code == 0` (unknown).
    pub bandwidth: Option<Bandwidth>,
}

/// Unpack and CRC-verify an 8-byte CQ frame (500 Hz record 15).
pub fn unpack_cq_frame(frame: &[u8; 8]) -> Option<CqPayload> {
    if !verify_frame_crc(frame) {
        return None;
    }
    let packed: [u8; 6] = frame[..6].try_into().ok()?;
    let fields = unpack_eight_6bit(&packed);
    let mut base = String::with_capacity(7);
    for &f in &fields[..7] {
        base.push(decode_char6(f));
    }
    let trimmed = base.trim_end().to_string();
    if trimmed.is_empty() {
        return None;
    }
    let bw_code = (fields[7] >> 4) & 0x03;
    let ssid = fields[7] & 0x0F;
    let callsign = if ssid == 0 {
        trimmed
    } else {
        format!("{trimmed}-{ssid}")
    };
    let bandwidth = match bw_code {
        1 => Some(Bandwidth::Bw500),
        2 => Some(Bandwidth::Bw2300),
        3 => Some(Bandwidth::Bw2750),
        _ => None,
    };
    Some(CqPayload {
        callsign,
        bandwidth,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_call_hash_vectors() {
        assert_eq!(call_hash("N0CALL"), 0xD80986);
        assert_eq!(call_hash("N0CALL-1"), 0x0DFFEE);
        assert_eq!(call_hash(""), 0);
    }

    #[test]
    fn spec_pack_unpack_call_vectors() {
        assert_eq!(pack_call("N0CALL"), [0x39, 0xB0, 0xC1, 0x30, 0xC0, 0x00]);
        assert_eq!(pack_call("N0CALL-1"), [0x39, 0xB0, 0xC1, 0x30, 0xC0, 0x01]);
        assert_eq!(unpack_call(&[0x39, 0xB0, 0xC1, 0x30, 0xC0, 0x00]), "N0CALL");
        assert_eq!(
            unpack_call(&[0x39, 0xB0, 0xC1, 0x30, 0xC0, 0x01]),
            "N0CALL-1"
        );
        assert_eq!(unpack_call(&pack_call("K1ABC-R")), "K1ABC-R");
    }

    #[test]
    fn spec_term_marker_vectors() {
        assert_eq!(term_marker("N0CALL"), 0x09);
        assert_eq!(term_marker("N0CALL-1"), 0xFF);
    }

    #[test]
    fn spec_cq_frame_vector() {
        let frame = pack_cq_frame("N0CALL-1", Bandwidth::Bw2300);
        assert_eq!(frame, [0x39, 0xB0, 0xC1, 0x30, 0xC0, 0x21, 0x9A, 0x1D]);
        let decoded = unpack_cq_frame(&frame).expect("valid CQ frame");
        assert_eq!(decoded.callsign, "N0CALL-1");
        assert_eq!(decoded.bandwidth, Some(Bandwidth::Bw2300));
    }
}
