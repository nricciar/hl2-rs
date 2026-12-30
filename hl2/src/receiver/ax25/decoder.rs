//! Streaming AX.25 / APRS decoder (`Ax25Decoder`), `RawSampleTap` bridge
//! (`Ax25Tap`), and `DecodedMessage` implementation (`Ax25Message`).

use std::sync::{Arc, Mutex};

use hl2_common::spot::{base_callsign, callsign_is_valid, grid_is_square};
use hl2_common::{DecodedMessage, SpotFields, SpotStation};

use super::afsk::{AX25_SAMPLE_RATE_HZ, AfskDemod, AfskProfile};
use super::aprs::{AprsPacket, format_summary, parse_aprs};
use super::frame::Ax25Frame;
use crate::receiver::demod::RawSampleTap;

/// Cap on un-drained pending 12 kHz samples (15 s).
const PENDING_CAP: usize = 15 * AX25_SAMPLE_RATE_HZ as usize;

/// One decoded AX.25 / APRS packet.
#[derive(Debug, Clone)]
pub struct Ax25Message {
    /// Verified raw AX.25 bytes (no flags, no FCS) — ready for KISS output.
    pub raw: Vec<u8>,
    /// Parsed AX.25 addresses / control / PID / info.
    pub frame: Ax25Frame,
    /// Optional parsed APRS payload (position, Mic-E, message, status, etc.).
    pub aprs: Option<AprsPacket>,
    /// Human-readable summary for the UI decode log.
    pub text: String,
    /// Standard TNC2 monitor representation (`SRC>DEST,PATH:info`).
    pub tnc2: String,
    /// Symbol rate (`300` for HF Bell 103, `1200` for FM Bell 202).
    pub baud: u32,
    /// Offset added to dial RF frequency when spotting/logging:
    /// tone centre (~1700 Hz) for USB (`AprsHf`), `0.0` for FM (`AprsFm`) so
    /// spots report the exact FM channel frequency.
    pub freq_hz: f32,
    /// Rough SNR estimate in dB.
    pub snr_db: f32,
    /// Wall-clock timestamp (ms since Unix epoch).
    pub slot_ms: u64,
}

impl DecodedMessage for Ax25Message {
    fn freq_hz(&self) -> f32 {
        self.freq_hz
    }

    fn dt_sec(&self) -> f32 {
        0.0
    }

    fn snr_db(&self) -> f32 {
        self.snr_db
    }

    fn slot_ms(&self) -> u64 {
        self.slot_ms
    }

    fn mode(&self) -> &'static str {
        "PKT"
    }

    fn display(&self) -> &str {
        &self.text
    }

    fn spot_fields(&self, st: &SpotStation) -> Option<SpotFields> {
        // Only spot direct RF receptions (never multi-hop digipeated packets).
        if self.frame.was_digipeated() {
            return None;
        }
        let raw_call = &self.frame.src.call;
        if !callsign_is_valid(raw_call) {
            return None;
        }
        let caller = base_callsign(raw_call).to_string();
        let my_base = base_callsign(&st.callsign);
        if !my_base.is_empty() && caller.eq_ignore_ascii_case(my_base) {
            return None;
        }
        let locator = self
            .aprs
            .as_ref()
            .and_then(|p| p.position.as_ref())
            .map(|p| p.grid.clone())
            .filter(|g| g.len() >= 4 && grid_is_square(&g[..4]))
            .unwrap_or_default();
        Some(SpotFields { caller, locator })
    }
}

/// Thread-safe streaming AX.25 / APRS decoder handle.
///
/// Splits the pending sample queue from the AFSK demodulator so the demod
/// thread (`Ax25Tap`) only takes a brief queue lock and never blocks on DSP.
pub struct Ax25Decoder {
    profile: AfskProfile,
    pending: Mutex<Vec<f32>>,
    demod: Mutex<AfskDemod>,
}

/// Shared handle matching `VaraSharedDecoder` / `JttySharedDecoder`.
pub type Ax25SharedDecoder = Arc<Ax25Decoder>;

impl Ax25Decoder {
    pub fn new(profile: AfskProfile) -> Self {
        Self {
            profile,
            pending: Mutex::new(Vec::with_capacity(4096)),
            demod: Mutex::new(AfskDemod::new(profile)),
        }
    }

    pub fn profile(&self) -> AfskProfile {
        self.profile
    }

    /// Append 12 kHz mono `f32` audio samples into the pending queue.
    pub fn push_samples(&self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let mut q = self.pending.lock().unwrap();
        if q.len() + samples.len() > PENDING_CAP {
            let drop_n = (q.len() + samples.len()).saturating_sub(PENDING_CAP);
            let drain_n = drop_n.min(q.len());
            q.drain(..drain_n);
        }
        q.extend_from_slice(samples);
    }

    /// Drain pending samples and run AFSK + HDLC + AX.25 + APRS decoding.
    pub fn step(&self, now_ms: u64) -> Vec<Ax25Message> {
        let chunk = {
            let mut q = self.pending.lock().unwrap();
            if q.is_empty() {
                return Vec::new();
            }
            std::mem::take(&mut *q)
        };
        let hits = self.demod.lock().unwrap().process(&chunk);
        let baud = self.profile.baud();
        let is_fm = self.profile == AfskProfile::Bell202Fm;

        let mut msgs = Vec::with_capacity(hits.len());
        for hit in hits {
            let Some(frame) = Ax25Frame::parse(&hit.raw) else {
                continue;
            };
            let aprs = parse_aprs(&frame);
            let text = format_summary(&frame, aprs.as_ref());
            let tnc2 = frame.to_tnc2();
            msgs.push(Ax25Message {
                raw: hit.raw,
                frame,
                aprs,
                text,
                tnc2,
                baud,
                freq_hz: if is_fm { 0.0 } else { hit.center_hz },
                snr_db: hit.snr_db,
                slot_ms: now_ms,
            });
        }
        msgs
    }
}

/// Allocate a fresh shared 300-baud HF (Bell 103 USB) AX.25 / APRS decoder.
pub fn shared_hf() -> Ax25SharedDecoder {
    Arc::new(Ax25Decoder::new(AfskProfile::Bell103Hf))
}

/// Allocate a fresh shared 1200-baud FM (Bell 202 NFM) AX.25 / APRS decoder.
pub fn shared_fm() -> Ax25SharedDecoder {
    Arc::new(Ax25Decoder::new(AfskProfile::Bell202Fm))
}

/// Drain pending audio on `shared` and return all newly decoded packets.
pub fn ax25_step(shared: &Ax25SharedDecoder, now_ms: u64) -> Vec<Ax25Message> {
    shared.step(now_ms)
}

/// [`RawSampleTap`] bridging a 12 kHz demodulator (`DigitalCore` for HF USB or
/// `FmCore` for VHF/10m NFM) into a shared [`Ax25Decoder`].
pub struct Ax25Tap {
    shared: Ax25SharedDecoder,
}

impl core::fmt::Debug for Ax25Tap {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Ax25Tap")
            .field("profile", &self.shared.profile())
            .finish()
    }
}

impl Ax25Tap {
    pub fn from_shared(shared: Ax25SharedDecoder) -> Self {
        Self { shared }
    }
}

impl RawSampleTap for Ax25Tap {
    fn append(&self, samples: &[f32]) {
        self.shared.push_samples(samples);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::ax25::afsk::modulate_afsk;

    #[test]
    fn decoder_spots_direct_aprs_with_grid_and_skips_digipeated() {
        let direct = Ax25Frame::build_ui(
            "W1AW-9",
            "APRS",
            &["WIDE1-1"], // H-bit clear → heard directly!
            b"!4142.88N/07243.63W>Direct mobile",
        )
        .unwrap();
        let digipeated = Ax25Frame::build_ui(
            "K1XYZ-7",
            "APRS",
            &["WIDE1-1*"], // H-bit set → digipeated!
            b"!4142.88N/07243.63W>Via digi",
        )
        .unwrap();

        let dec = shared_fm();
        let mut audio = modulate_afsk(&direct.raw, 1_200.0, 2_200.0, 1_200.0, 12, 4);
        audio.extend_from_slice(&modulate_afsk(
            &digipeated.raw,
            1_200.0,
            2_200.0,
            1_200.0,
            12,
            4,
        ));
        dec.push_samples(&audio);
        let msgs = ax25_step(&dec, 1_700_000_000_000);
        assert_eq!(msgs.len(), 2);

        let station = SpotStation::new("N0CALL", "FN42");
        let s0 = msgs[0]
            .spot_fields(&station)
            .expect("direct packet should spot");
        assert_eq!(s0.caller, "W1AW");
        assert_eq!(s0.locator, "FN31pr");
        assert_eq!(msgs[0].freq_hz(), 0.0); // FM channel reports 0 audio offset

        assert!(
            msgs[1].spot_fields(&station).is_none(),
            "digipeated packet must not spot as direct RF"
        );
    }
}
