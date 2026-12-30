//! HL2 Metis Discovery protocol implementation.

use crate::protocol::{DISCOVERY_REQUEST_SIZE, DISCOVERY_RESPONSE_SIZE, METIS_MARKER};

/// Parsed state of the discovery response.
#[derive(Debug, Clone)]
pub struct DiscoveryInfo {
    /// HL2 MAC address.
    pub mac: [u8; 6],
    /// Gateware major version.
    pub gateware_major: u8,
    /// Gateware minor version / patch.
    pub gateware_minor: u8,
    /// Board ID (0x06 = HL2).
    pub board_id: u8,
    /// Number of hardware receivers.
    pub rx_count: u8,
    /// Whether the HL2 is currently sending data.
    pub is_sending: bool,
    /// Sample format: true = 16-bit, false = 12-bit.
    pub sample_16bit: bool,
    /// HL2 IP address (from EEPROM config bytes).
    pub ip: [u8; 4],
}

/// Every per-receiver DDC rate the protocol has a C1 SPEED code for (Hz).
pub const ALL_SPEEDS_HZ: &[u32] = &[48_000, 96_000, 192_000, 384_000];

/// The per-receiver DDC rates (Hz, ascending) a gateware build implements.
///
/// The radio does not report this, and it does not refuse a rate it lacks: it
/// streams another one, and everything downstream is then mis-scaled. So the
/// builds known to be limited are listed here (PROTOCOL.md §12.1) and any
/// other build is taken to support every rate.
pub fn supported_speeds_hz(major: u8, minor: u8, rx_count: u8) -> &'static [u32] {
    match (major, minor, rx_count) {
        // cicfir12_tx: 12 RX + TX. SPEED `11` streams 192k.
        (75, 22..=24, 12) => &[48_000, 96_000, 192_000],
        // cicrx / cicfir, 12 RX.
        (75, 12 | 13, 12) => &[192_000],
        // The stock 10-RX cicrx variant.
        (..=74, _, 10) => &[192_000],
        _ => ALL_SPEEDS_HZ,
    }
}

/// The rate to run when `want_hz` is asked for: the fastest of `speeds` that
/// is no faster, else the slowest there is.
pub fn pick_speed_hz(speeds: &[u32], want_hz: u32) -> u32 {
    let under = speeds.iter().copied().filter(|&s| s <= want_hz).max();
    under
        .or_else(|| speeds.iter().copied().min())
        .unwrap_or(want_hz)
}

impl DiscoveryInfo {
    /// See [`supported_speeds_hz`].
    pub fn supported_speeds_hz(&self) -> &'static [u32] {
        supported_speeds_hz(self.gateware_major, self.gateware_minor, self.rx_count)
    }
}

/// Build the 63-byte discovery request packet.
///
/// Format: `[METIS_MARKER][0x02][60 bytes of 0x00]`
pub fn discovery_request() -> [u8; DISCOVERY_REQUEST_SIZE] {
    let mut buf = [0u8; DISCOVERY_REQUEST_SIZE];
    buf[0..2].copy_from_slice(&METIS_MARKER);
    buf[2] = 0x02;
    buf
}

/// Parse a 60-byte discovery response.
///
/// Returns `None` if the packet doesn't contain a valid HL2 response.
pub fn parse_discovery_response(buf: &[u8; DISCOVERY_RESPONSE_SIZE]) -> Option<DiscoveryInfo> {
    // Validate marker
    if buf[0] != 0xEF || buf[1] != 0xFE {
        return None;
    }

    let is_sending = buf[2] == 0x03;
    let is_16bit = (buf[0x14] >> 6) & 0x03 == 0x01;

    Some(DiscoveryInfo {
        mac: [
            buf[0x03], buf[0x04], buf[0x05], buf[0x06], buf[0x07], buf[0x08],
        ],
        gateware_major: buf[0x09],
        board_id: buf[0x0A],
        rx_count: buf[0x13],
        is_sending,
        sample_16bit: is_16bit,
        gateware_minor: buf[0x15],
        ip: buf[0x0D..=0x10].try_into().unwrap_or([0, 0, 0, 0]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_request_size() {
        let pkt = discovery_request();
        assert_eq!(pkt.len(), DISCOVERY_REQUEST_SIZE);
        assert_eq!(&pkt[0..2], &METIS_MARKER);
        assert_eq!(pkt[2], 0x02);
        assert_eq!(&pkt[3..], &[0u8; 60]);
    }

    #[test]
    fn parse_valid_12bit_response() {
        let mut buf = [0u8; DISCOVERY_RESPONSE_SIZE];
        buf[0] = 0xEF;
        buf[1] = 0xFE;
        buf[2] = 0x02; // not sending
        buf[3..9].copy_from_slice(&[0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC]);
        buf[0x09] = 0x06; // gateware major
        buf[0x0A] = 0x06; // HL2 board ID
        buf[0x13] = 0x04; // 7 hardware receivers
        buf[0x14] = 0x00; // bits [7:6] = 00 → 12-bit
        buf[0x15] = 0x01; // gateware minor

        let info = parse_discovery_response(&buf).unwrap();
        assert_eq!(info.mac, [0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC]);
        assert_eq!(info.gateware_major, 6);
        assert_eq!(info.gateware_minor, 1);
        assert_eq!(info.board_id, 0x06);
        assert_eq!(info.rx_count, 4);
        assert!(!info.is_sending);
        assert!(!info.sample_16bit);
    }

    #[test]
    fn parse_valid_16bit_response() {
        let mut buf = [0u8; DISCOVERY_RESPONSE_SIZE];
        buf[0] = 0xEF;
        buf[1] = 0xFE;
        buf[2] = 0x03; // sending
        buf[0x0A] = 0x06;
        buf[0x14] = 0x40; // bits [7:6] = 01 → 16-bit

        let info = parse_discovery_response(&buf).unwrap();
        assert!(info.is_sending);
        assert!(info.sample_16bit);
    }

    #[test]
    fn limited_gateware_speeds() {
        // 12 RX + TX: no 384k.
        let s = supported_speeds_hz(75, 24, 12);
        assert_eq!(s, &[48_000, 96_000, 192_000]);
        assert_eq!(pick_speed_hz(s, 384_000), 192_000);
        assert_eq!(pick_speed_hz(s, 96_000), 96_000);
        // 192k only: slower requests go up to it.
        let s = supported_speeds_hz(74, 2, 10);
        assert_eq!(pick_speed_hz(s, 384_000), 192_000);
        assert_eq!(pick_speed_hz(s, 48_000), 192_000);
        // Stock 4 RX, and the RX-only 12 RX builds that do have 384k.
        for (major, minor, rx) in [(74, 2, 4), (75, 43, 12), (75, 50, 12), (75, 60, 10)] {
            assert_eq!(supported_speeds_hz(major, minor, rx), ALL_SPEEDS_HZ);
        }
    }

    #[test]
    fn parse_invalid_marker_returns_none() {
        let buf = [0u8; DISCOVERY_RESPONSE_SIZE];
        assert!(parse_discovery_response(&buf).is_none());
    }
}
