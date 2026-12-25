//! Wall-clock-aligned WSPR-2 (2-minute slot) decoder backed by `mfsk-core`.
//!
//! WSPR transmits 162 4-FSK symbols (~110.6 s) inside each even-minute 120 s
//! UTC slot (starting at `:00`, `:02`, `:04`, … with nominal TX start at +1 s).
//! Uses `mfsk-core`'s multi-pass subtraction + session-persistent
//! `WsprCallsignTable` OSD decoder over a 12 kHz `f32` window.

use std::sync::{Arc, Mutex};

use mfsk_core::msg::WsprMessage as CoreWsprMsg;
use mfsk_core::wspr::decode::{WsprCallsignTable, decode_scan_with_table};
use mfsk_core::wspr::search::SearchParams;

use hl2_common::{DecodedMessage, SpotFields, SpotStation};

use super::audio_scale::{SlotClockRing, robust_normalize};
use super::demod::RawSampleTap;

/// Fixed WSPR-2 slot duration (ms): 120 s (even UTC minutes).
pub const WSPR_SLOT_MS: u64 = 120_000;
/// 12 kHz input audio rate.
pub const WSPR_SAMPLE_RATE_HZ: u32 = 12_000;
/// Samples in one 120 s WSPR-2 slot (1,440,000 samples ≈ 5.76 MB as `f32`).
pub const WSPR_SLOT_WINDOW_SAMPLES: usize = 120 * 12_000;
/// Rolling buffer cap: 130 s (one full 120 s slot + 10 s alignment headroom).
const WSPR_BUFFER_CAP: usize = 130 * 12_000;

/// Standard amateur WSPR-2 USB dial frequencies (Hz). Audio passband sits
/// around 1400–1600 Hz above dial (nominal 1500 Hz).
pub const KNOWN_FREQS: &[u32] = &[
    136_000,    // 2200 m
    474_200,    // 630 m
    1_836_600,  // 160 m
    3_568_600,  // 80 m
    5_287_200,  // 60 m
    7_038_600,  // 40 m
    10_138_700, // 30 m
    14_095_600, // 20 m
    18_104_600, // 17 m
    21_094_600, // 15 m
    24_924_600, // 12 m
    28_124_600, // 10 m
    50_293_000, // 6 m
];

/// One decoded WSPR-2 beacon message.
#[derive(Debug, Clone, PartialEq)]
pub struct WsprDecoded {
    pub text: String,
    pub callsign: Option<String>,
    pub grid: Option<String>,
    pub power_dbm: i32,
    pub freq_hz: f32,
    pub dt_sec: f32,
    pub drift_hz: f32,
    pub snr_db: f32,
    pub slot_ms: u64,
}

impl DecodedMessage for WsprDecoded {
    fn freq_hz(&self) -> f32 {
        self.freq_hz
    }
    fn dt_sec(&self) -> f32 {
        self.dt_sec
    }
    fn snr_db(&self) -> f32 {
        self.snr_db
    }
    fn slot_ms(&self) -> u64 {
        self.slot_ms
    }
    fn mode(&self) -> &'static str {
        "WSPR"
    }
    fn display(&self) -> &str {
        &self.text
    }
    fn spot_fields(&self, st: &SpotStation) -> Option<SpotFields> {
        let call = self.callsign.as_deref()?.trim();
        // Type-3 messages carry a hashed `<CALL>`; `<...>` is unresolved.
        let call = call
            .strip_prefix('<')
            .and_then(|c| c.strip_suffix('>'))
            .unwrap_or(call);
        if !hl2_common::spot::callsign_is_valid(call) {
            return None;
        }
        let my_base = hl2_common::spot::base_callsign(&st.callsign);
        if !my_base.is_empty() && call.eq_ignore_ascii_case(my_base) {
            return None;
        }
        Some(SpotFields {
            caller: call.to_ascii_uppercase(),
            locator: self
                .grid
                .as_deref()
                .map(|g| g.trim().to_ascii_uppercase())
                .unwrap_or_default(),
        })
    }
}

/// Stateful WSPR-2 slot accumulator and persistent OSD callsign table.
#[derive(Debug)]
pub struct WsprDecoder {
    ring: SlotClockRing,
    last_decoded_slot: u64,
    /// Session-persistent table of Fano-confirmed callsigns used to validate
    /// pass-2 OSD recoveries (mirrors wsprd's `hashtab` structural gate).
    confirmed: WsprCallsignTable,
}

impl WsprDecoder {
    pub fn new() -> Self {
        Self {
            ring: SlotClockRing::new(WSPR_BUFFER_CAP, WSPR_SAMPLE_RATE_HZ),
            last_decoded_slot: 0,
            confirmed: WsprCallsignTable::new(),
        }
    }

    pub fn set_group_delay_samples(&mut self, delay_samples: f64) {
        self.ring.set_group_delay_samples(delay_samples);
    }

    pub fn buffered_samples(&self) -> usize {
        self.ring.len()
    }

    pub fn add_samples(&mut self, samples: &[f32]) {
        self.ring.push(samples);
    }

    fn snapshot_for_slot(&mut self, slot_ms: u64) -> Option<(Vec<f32>, WsprCallsignTable)> {
        if self.last_decoded_slot == slot_ms {
            return None;
        }
        let window = self.ring.snapshot_slot(slot_ms, WSPR_SLOT_WINDOW_SAMPLES)?;
        self.last_decoded_slot = slot_ms;
        Some((window, self.confirmed.clone()))
    }
}

impl Default for WsprDecoder {
    fn default() -> Self {
        Self::new()
    }
}

pub type SharedDecoder = Arc<Mutex<WsprDecoder>>;

pub fn shared() -> SharedDecoder {
    Arc::new(Mutex::new(WsprDecoder::new()))
}

#[derive(Debug, Clone)]
pub struct WsprTap {
    inner: SharedDecoder,
}

impl WsprTap {
    pub fn from_shared(inner: SharedDecoder) -> Self {
        Self { inner }
    }
    pub fn shared(&self) -> SharedDecoder {
        self.inner.clone()
    }
}

impl Default for WsprTap {
    fn default() -> Self {
        Self { inner: shared() }
    }
}

impl RawSampleTap for WsprTap {
    fn append(&self, samples: &[f32]) {
        let mut g = self.inner.lock().expect("WsprDecoder poisoned");
        g.add_samples(samples);
    }
}

/// Most-recently-closed 120 s WSPR-2 UTC slot boundary (multiple of 120,000 ms).
pub fn closed_slot_for(now_ms: u64) -> u64 {
    (now_ms / WSPR_SLOT_MS) * WSPR_SLOT_MS
}

/// Decode the UTC-aligned 120 s WSPR-2 window ending at `slot_ms` off-lock.
pub fn decode_closed_slot(
    decoder: &SharedDecoder,
    slot_ms: u64,
) -> Result<Vec<WsprDecoded>, Box<dyn std::error::Error + Send + Sync>> {
    if !slot_ms.is_multiple_of(WSPR_SLOT_MS) {
        return Err(format!("slot_ms={slot_ms} is not a multiple of {WSPR_SLOT_MS}").into());
    }
    let (window, mut confirmed) = {
        let mut g = decoder.lock().expect("WsprDecoder poisoned");
        match g.snapshot_for_slot(slot_ms) {
            Some(wc) => wc,
            None => return Ok(Vec::new()),
        }
    };
    let rows = decode_window(&window, slot_ms, &mut confirmed);
    {
        let mut g = decoder.lock().expect("WsprDecoder poisoned");
        g.confirmed = confirmed;
    }
    Ok(rows)
}

fn decode_window(
    window: &[f32],
    slot_ms: u64,
    confirmed: &mut WsprCallsignTable,
) -> Vec<WsprDecoded> {
    let mut audio = window.to_vec();
    if robust_normalize(&mut audio) == 0.0 {
        return Vec::new();
    }
    // Nominal WSPR TX start is +1.0 s = 12,000 samples into the 120 s slot.
    let results = decode_scan_with_table(
        &audio,
        WSPR_SAMPLE_RATE_HZ,
        WSPR_SAMPLE_RATE_HZ as usize,
        &SearchParams::default(),
        confirmed,
    );
    results
        .into_iter()
        .map(|r| {
            let text = r.message.to_string();
            let (callsign, grid, power_dbm) = match r.message {
                CoreWsprMsg::Type1 {
                    callsign,
                    grid,
                    power_dbm,
                } => (Some(callsign), Some(grid), power_dbm),
                CoreWsprMsg::Type2 {
                    callsign,
                    power_dbm,
                } => (Some(callsign), None, power_dbm),
                CoreWsprMsg::Type3 {
                    grid6, power_dbm, ..
                } => (None, Some(grid6), power_dbm),
            };
            WsprDecoded {
                text,
                callsign,
                grid,
                power_dbm,
                freq_hz: r.freq_hz,
                dt_sec: r.dt_sec,
                drift_hz: r.drift_hz,
                snr_db: r.snr_db,
                slot_ms,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_synthesised_wspr_type1_decodes() {
        let wave = mfsk_core::wspr::synthesize_type1(
            "K1ABC",
            "FN42",
            37,
            WSPR_SAMPLE_RATE_HZ,
            1_500.0,
            0.5,
        )
        .expect("synthesize_type1");

        let mut window = vec![0.0f32; WSPR_SLOT_WINDOW_SAMPLES];
        let start = WSPR_SAMPLE_RATE_HZ as usize; // +1.0 s nominal anchor
        let n = wave.len().min(window.len() - start);
        window[start..start + n].copy_from_slice(&wave[..n]);

        let dec = shared();
        dec.lock().unwrap().add_samples(&window);
        let msgs = decode_closed_slot(&dec, WSPR_SLOT_MS).expect("wspr decode");
        assert!(
            msgs.iter().any(
                |m| m.callsign.as_deref() == Some("K1ABC") && m.grid.as_deref() == Some("FN42")
            ),
            "expected K1ABC FN42 in {msgs:?}"
        );
    }
}
