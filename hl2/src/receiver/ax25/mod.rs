//! AX.25 packet radio & APRS decoder (300-baud Bell 103 HF USB + 1200-baud
//! Bell 202 NFM) plus KISS TNC wire framing.

pub mod afsk;
pub mod aprs;
pub mod decoder;
pub mod frame;
pub mod kiss;

pub use afsk::{AX25_SAMPLE_RATE_HZ, AfskDemod, AfskProfile, DemodFrame, modulate_afsk};
pub use aprs::{AprsKind, AprsPacket, AprsPosition, format_summary, latlon_to_grid, parse_aprs};
pub use decoder::{
    Ax25Decoder, Ax25Message, Ax25SharedDecoder, Ax25Tap, ax25_step, shared_fm, shared_hf,
};
pub use frame::{
    Ax25Call, Ax25Frame, HDLC_FLAG, HdlcDeframer, crc16_ccitt, hdlc_encode_tones, verify_fcs,
};
pub use kiss::{FEND, FESC, KissCmd, KissDecoder, KissFrame, TFEND, TFESC, kiss_encode};

/// Standard amateur HF APRS USB dial frequencies (Hz, 300-baud Bell 103
/// nominal 1600/1800 Hz tones).
pub const KNOWN_FREQS_HF: &[u32] = &[
    10_147_600, // 30 m HF APRS (USB dial, 1600/1800 Hz → 10.1493 MHz centre)
];

/// Standard amateur VHF / 10 m FM APRS frequencies (Hz, 1200-baud Bell 202
/// NFM). Reachable on the HL2 via a transverter (e.g. 2 m @ +116 MHz LO) or
/// directly on 10 m FM.
pub const KNOWN_FREQS_FM: &[u32] = &[
    29_250_000,  // 10 m FM APRS / packet
    144_390_000, // 2 m APRS North America
    144_800_000, // 2 m APRS Europe / Africa
];
