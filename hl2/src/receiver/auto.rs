//! Auto-decode: a data registry of "digital modes that know which RF
//! frequencies to listen for", so the API layer can spawn a headless
//! decoder per (slot, in-window frequency) for each registered mode
//! without the mode list living in the server.
//!
//! The registry lives in the `hl2` crate (not `hl2-common`) because the
//! frequency tables live next to the decoders they describe
//! ([`super::ft8::KNOWN_FREQS`] / [`super::js8::decoder::KNOWN_FREQS`]).
//! The API (`hl2-api`) maps [`AutoMode`] to `hl2_common::VrxMode` and to
//! a concrete shared decoder + tap + decode-spawner in `spawn_auto` — the
//! same single `match` site `spawn_vrx` already has for
//! `hl2_common::VrxMode`.
//!
//! Adding a new digital mode (FT4, Q65, CONTEST-C…) is:
//!
//! 1. add a variant of [`AutoMode`] + a `known_freqs` entry pointing at
//!    the new decoder module's table,
//! 2. one more arm in the API's `spawn_auto` `match`,
//! 3. (if not already a variant) a new `hl2_common::VrxMode` variant so
//!    the `auto_monitors` wire entry can name it.

/// A digital mode that participates in auto-decode.
///
/// One entry here corresponds to one `hl2_common::VrxMode` variant on the
/// wire (lowercase in `wire()`), and to one
/// decoder/tap/spawner triple in the API layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoMode {
    /// FT8, the 15-second-slot WSJT-family mode
    /// ([`super::Ft8Message`] / [`super::Ft8Decoder`]).
    #[cfg(feature = "ft8")]
    Ft8,
    /// JS8Call, the multi-speed continuous mode
    /// ([`super::Js8Message`] / [`super::js8::Js8Decoder`]).
    #[cfg(feature = "js8")]
    Js8,
    /// FT4, the 7.5-second-slot WSJT-family mode
    /// ([`super::Ft4Message`] / [`super::ft4::Ft4Decoder`]).
    #[cfg(feature = "ft4")]
    Ft4,
    /// WSPR-2, the 120-second propagation beacon mode
    /// ([`super::wspr::WsprDecoded`] / [`super::wspr::WsprDecoder`]).
    #[cfg(feature = "wspr")]
    Wspr,
    /// FST4-60A, the 60-second LF/MF/HF weak-signal mode
    /// ([`super::fst4::Fst4Message`] / [`super::fst4::Fst4Decoder`]).
    #[cfg(feature = "fst4")]
    Fst4,
    /// Q65-30A, the 30-second scatter / weak-signal mode
    /// ([`super::q65::Q65Decoded`] / [`super::q65::Q65Decoder`]).
    #[cfg(feature = "q65")]
    Q65,
    /// JTTY, the non-slotted 4-GFSK keyboard/contest mode
    /// ([`super::jtty::JttyMessage`] / [`super::jtty::JttyDecoder`]).
    #[cfg(feature = "jtty")]
    Jtty,
    /// VARA HF passive monitor (control frames, CQ, FSK/PSK/OFDM)
    /// ([`super::vara::VaraMessage`] / [`super::vara::VaraDecoder`]).
    #[cfg(feature = "vara")]
    Vara,
    /// HF AX.25 / APRS (300-baud Bell 103 AFSK over USB)
    /// ([`super::ax25::Ax25Message`] / [`super::ax25::Ax25Decoder`]).
    #[cfg(feature = "ax25")]
    AprsHf,
    /// FM AX.25 / APRS (1200-baud Bell 202 AFSK over NFM)
    /// ([`super::ax25::Ax25Message`] / [`super::ax25::Ax25Decoder`]).
    #[cfg(feature = "ax25")]
    AprsFm,
}

impl AutoMode {
    /// The wire name, matching `hl2_common::VrxMode`'s lowercase serde
    /// rename — the UI renders it in the "Auto Decode" readout.
    pub const fn wire(&self) -> &'static str {
        match self {
            #[cfg(feature = "ft8")]
            Self::Ft8 => "ft8",
            #[cfg(feature = "js8")]
            Self::Js8 => "js8",
            #[cfg(feature = "ft4")]
            Self::Ft4 => "ft4",
            #[cfg(feature = "wspr")]
            Self::Wspr => "wspr",
            #[cfg(feature = "fst4")]
            Self::Fst4 => "fst4",
            #[cfg(feature = "q65")]
            Self::Q65 => "q65",
            #[cfg(feature = "jtty")]
            Self::Jtty => "jtty",
            #[cfg(feature = "vara")]
            Self::Vara => "vara",
            #[cfg(feature = "ax25")]
            Self::AprsHf => "aprshf",
            #[cfg(feature = "ax25")]
            Self::AprsFm => "aprsfm",
        }
    }

    /// The operator-known frequencies (Hz) this mode listens on. The API
    /// intersects this with the slot's NCO (± EP6 half-span) to decide
    /// which (slot, freq) pairs a decodable target is reachable from.
    /// Adding a band is a one-line change in the decoder module's table.
    pub fn known_freqs(&self) -> &'static [u32] {
        match self {
            #[cfg(feature = "ft8")]
            Self::Ft8 => super::ft8::KNOWN_FREQS,
            #[cfg(feature = "js8")]
            Self::Js8 => super::js8::decoder::KNOWN_FREQS,
            #[cfg(feature = "ft4")]
            Self::Ft4 => super::ft4::KNOWN_FREQS,
            #[cfg(feature = "wspr")]
            Self::Wspr => super::wspr::KNOWN_FREQS,
            #[cfg(feature = "fst4")]
            Self::Fst4 => super::fst4::KNOWN_FREQS,
            #[cfg(feature = "q65")]
            Self::Q65 => super::q65::KNOWN_FREQS,
            #[cfg(feature = "jtty")]
            Self::Jtty => super::jtty::KNOWN_FREQS,
            #[cfg(feature = "vara")]
            Self::Vara => super::vara::KNOWN_FREQS,
            #[cfg(feature = "ax25")]
            Self::AprsHf => super::ax25::KNOWN_FREQS_HF,
            #[cfg(feature = "ax25")]
            Self::AprsFm => super::ax25::KNOWN_FREQS_FM,
        }
    }

    /// True if this mode uses an FM discriminator (`FmCore`) rather than the
    /// shared 12 kHz USB `FftChannelizer`.
    pub const fn is_fm(&self) -> bool {
        match self {
            #[cfg(feature = "ax25")]
            Self::AprsFm => true,
            _ => false,
        }
    }

    /// Occupied audio passband `(lo_offset_hz, hi_offset_hz)` above each USB
    /// dial frequency in [`Self::known_freqs`]. Used by the CW skimmer to
    /// notch out overlapping digital sub-bands (e.g. 160m/80m FT8, 40m FT4/WSPR)
    /// so digital tones are never chased as CW tracks.
    pub const fn passband_offset_hz(&self) -> (u32, u32) {
        match self {
            #[cfg(feature = "wspr")]
            Self::Wspr => (1_350, 1_650), // 200 Hz WSPR band centred at 1500 Hz + margin
            _ => (100, 3_600), // standard 3.4 kHz USB digital passband + skirt
        }
    }
}

/// The full registry. Order is the UI render order and the order the API
/// iterates when building a slot's auto-decoder set. Each entry is present
/// only for an enabled digital mode.
pub const AUTO_MODES: &[AutoMode] = &[
    #[cfg(feature = "ft8")]
    AutoMode::Ft8,
    #[cfg(feature = "js8")]
    AutoMode::Js8,
    #[cfg(feature = "ft4")]
    AutoMode::Ft4,
    #[cfg(feature = "wspr")]
    AutoMode::Wspr,
    #[cfg(feature = "fst4")]
    AutoMode::Fst4,
    #[cfg(feature = "q65")]
    AutoMode::Q65,
    #[cfg(feature = "jtty")]
    AutoMode::Jtty,
    #[cfg(feature = "vara")]
    AutoMode::Vara,
    #[cfg(feature = "ax25")]
    AutoMode::AprsHf,
    #[cfg(feature = "ax25")]
    AutoMode::AprsFm,
];
