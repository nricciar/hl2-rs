//! # Skimmers
//!
//! A skimmer watches a whole stretch of band and reads every station in it at
//! once, unlike the slotted digital modes, which listen on known dials. There
//! are two per RX slot:
//!
//! * [`digi`] — RTTY and PSK. Machine-timed modes, so ordinary demodulators
//!   read them. GPL, and part of the default `digital` feature.
//! * [`crate::receiver::cw`] — Morse, read by the AGPL DeepCW model behind the
//!   opt-in `cw` feature.
//!
//! What they share lives here: the per-region [`noisefloor`] and the
//! [`callsign`] evidence that names a station and decides whether it is safe
//! to spot.

pub mod callsign;
pub mod digi;
pub mod noisefloor;

/// Track ids come from one process-wide counter, so they are unique across
/// every slot's skimmers and across rebuilds (retune, rate change, Auto Decode
/// toggled). A late CW model result for a track from before a reset can never
/// land on a current one, and a client can key a station's row on
/// `(slot, id)` without two skimmer lifetimes colliding.
pub(crate) fn next_track_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Extra per-spot detail for the server's shadow log; not on the wire.
#[derive(Debug, Clone, PartialEq)]
pub struct SpotInfo {
    /// Clean, independent sightings of the call.
    pub sightings: usize,
    /// One-sigma spread of the carrier frequency estimate (Hz); -1 if unknown.
    pub freq_std_hz: f32,
    /// Why the spot is not spottable (empty when it is).
    pub reason: &'static str,
}
