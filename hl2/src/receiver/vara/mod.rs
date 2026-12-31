//! VARA HF physical layer, control frames, and passive RX monitor.
//!
//! Clean-room Rust implementation built from the public SPEEDBIRD VARA HF
//! Protocol Specification (v1.0). Designed so the protocol core (PRNG, CRC,
//! speed-level tables, interleavers, Turbo FEC, constellations, waveforms,
//! control codebooks, and frame packing) is shared between the current RX-only
//! monitor and a future TX/ARQ TNC.

pub mod call;
pub mod constellation;
pub mod control;
pub mod crc;
pub mod decoder;
pub mod fec;
pub mod frame;
pub mod frontend;
pub mod fsk;
pub mod ofdm;
pub mod params;
pub mod payload;
pub mod psk;
pub mod rnd;
pub mod tables;
pub mod tnc;

pub use decoder::{
    KNOWN_FREQS, VARA_SAMPLE_RATE_HZ, VaraConfig, VaraDecoder, VaraEvent, VaraMessage,
    VaraSharedDecoder, VaraTap, shared, vara_step,
};
pub use tnc::{
    TncCommandOutcome, VARA_TNC_VERSION, VaraCompression, VaraListenMode, VaraSessionMode,
    VaraTncCommand, VaraTncState, fmt_tnc_line, parse_tnc_command,
};
