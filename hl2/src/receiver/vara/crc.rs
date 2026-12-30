//! CRC-16/GENIBUS used across VARA HF data frames, CQ frames, and callsign hashes.
//!
//! Parameters: width 16, polynomial `0x1021`, init `0xFFFF`, not reflected,
//! xorout `0xFFFF`. Check value for `"123456789"` is `0xD64E`.

/// Compute CRC-16/GENIBUS over `data`.
pub fn crc16_genibus(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &byte in data {
        crc ^= (byte as u16) << 8;
        for _ in 0..8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
        }
    }
    crc ^ 0xFFFF
}

/// Verify a frame whose last two bytes are a big-endian CRC-16/GENIBUS over the prefix.
pub fn verify_frame_crc(frame: &[u8]) -> bool {
    if frame.len() < 2 {
        return false;
    }
    let body = &frame[..frame.len() - 2];
    let expected = u16::from_be_bytes([frame[frame.len() - 2], frame[frame.len() - 1]]);
    crc16_genibus(body) == expected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_check_value() {
        assert_eq!(crc16_genibus(b"123456789"), 0xD64E);
    }

    #[test]
    fn verify_crc_roundtrip() {
        let mut buf = b"hello vara".to_vec();
        let c = crc16_genibus(&buf);
        buf.extend_from_slice(&c.to_be_bytes());
        assert!(verify_frame_crc(&buf));
        buf[0] ^= 0x01;
        assert!(!verify_frame_crc(&buf));
    }
}
