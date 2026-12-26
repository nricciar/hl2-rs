//! Wall-clock-aligned Q65 (15/30/60 s slot) decoder backed by `mfsk-core`.
//!
//! Q65 uses 65-tone FSK over a GF(64) QRA-LDPC code (`qra15_65_64_irr_e23`)
//! with the shared 77-bit WSJT message layer — designed for weak-signal VHF/HF
//! ionoscatter, meteor scatter, and EME paths. Default sub-mode is **Q65-30A**
//! (30 s slot), with Q65-15A and Q65-60A selectable via [`Q65Period`].

use std::sync::{Arc, Mutex};

use mfsk_core::msg::ap::ApHint;
use mfsk_core::q65::{DecodeRequest, Q65a15, Q65a30, Q65a60, SearchParams};

use hl2_common::{DecodedMessage, SpotFields, SpotStation};

use super::audio_scale::{SlotClockRing, robust_normalize};
use super::demod::RawSampleTap;

/// 12 kHz input audio rate.
pub const Q65_SAMPLE_RATE_HZ: u32 = 12_000;
/// Default Q65-30A slot duration (ms).
pub const Q65_DEFAULT_SLOT_MS: u64 = 30_000;

/// Supported Q65 sub-mode T/R periods (tone spacing A).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q65Period {
    S15,
    S30,
    S60,
}

impl Q65Period {
    pub const fn slot_ms(self) -> u64 {
        match self {
            Self::S15 => 15_000,
            Self::S30 => 30_000,
            Self::S60 => 60_000,
        }
    }

    pub const fn window_samples(self) -> usize {
        (self.slot_ms() as usize / 1000) * Q65_SAMPLE_RATE_HZ as usize
    }

    /// Nominal TX start offset in samples (+0.5 s for Q65-15, +1.0 s for 30/60).
    pub const fn nominal_start_sample(self) -> usize {
        match self {
            Self::S15 => 6_000,
            Self::S30 | Self::S60 => 12_000,
        }
    }

    pub const fn mode_label(self) -> &'static str {
        match self {
            Self::S15 => "Q65-15A",
            Self::S30 => "Q65-30A",
            Self::S60 => "Q65-60A",
        }
    }
}

/// Standard amateur Q65 USB dial frequencies (Hz).
pub const KNOWN_FREQS: &[u32] = &[
    14_090_000,  // 20 m
    21_090_000,  // 15 m
    28_090_000,  // 10 m
    50_275_000,  // 6 m
    144_116_000, // 2 m
];

/// One decoded Q65 message.
#[derive(Debug, Clone, PartialEq)]
pub struct Q65Decoded {
    pub text: String,
    pub freq_hz: f32,
    pub dt_sec: f32,
    pub snr_db: f32,
    pub slot_ms: u64,
    pub period: Q65Period,
}

impl DecodedMessage for Q65Decoded {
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
        "Q65"
    }
    fn display(&self) -> &str {
        &self.text
    }
    fn spot_fields(&self, st: &SpotStation) -> Option<SpotFields> {
        super::spot::wsjt_spot_fields(&self.text, st)
    }
}

#[derive(Debug)]
pub struct Q65Decoder {
    period: Q65Period,
    ring: SlotClockRing,
    last_decoded_slot: u64,
    ap_hint: Option<ApHint>,
}

impl Q65Decoder {
    pub fn new(period: Q65Period) -> Self {
        let cap = period.window_samples() + 10 * Q65_SAMPLE_RATE_HZ as usize;
        Self {
            period,
            ring: SlotClockRing::new(cap, Q65_SAMPLE_RATE_HZ),
            last_decoded_slot: 0,
            ap_hint: None,
        }
    }

    pub fn period(&self) -> Q65Period {
        self.period
    }

    pub fn set_group_delay_samples(&mut self, delay_samples: f64) {
        self.ring.set_group_delay_samples(delay_samples);
    }

    pub fn set_ap_hint(&mut self, hint: Option<ApHint>) {
        self.ap_hint = hint;
    }

    pub fn buffered_samples(&self) -> usize {
        self.ring.len()
    }

    pub fn add_samples(&mut self, samples: &[f32]) {
        self.ring.push(samples);
    }

    fn snapshot_for_slot(&mut self, slot_ms: u64) -> Option<(Vec<f32>, Q65Period, Option<ApHint>)> {
        if self.last_decoded_slot == slot_ms {
            return None;
        }
        let window = self
            .ring
            .snapshot_slot(slot_ms, self.period.window_samples())?;
        self.last_decoded_slot = slot_ms;
        Some((window, self.period, self.ap_hint.clone()))
    }
}

impl Default for Q65Decoder {
    fn default() -> Self {
        Self::new(Q65Period::S30)
    }
}

pub type SharedDecoder = Arc<Mutex<Q65Decoder>>;

pub fn shared() -> SharedDecoder {
    shared_with_period(Q65Period::S30)
}

pub fn shared_with_period(period: Q65Period) -> SharedDecoder {
    Arc::new(Mutex::new(Q65Decoder::new(period)))
}

#[derive(Debug, Clone)]
pub struct Q65Tap {
    inner: SharedDecoder,
}

impl Q65Tap {
    pub fn from_shared(inner: SharedDecoder) -> Self {
        Self { inner }
    }
    pub fn shared(&self) -> SharedDecoder {
        self.inner.clone()
    }
}

impl RawSampleTap for Q65Tap {
    fn append(&self, samples: &[f32]) {
        let mut g = self.inner.lock().expect("Q65Decoder poisoned");
        g.add_samples(samples);
    }
}

pub fn closed_slot_for(now_ms: u64, period: Q65Period) -> u64 {
    let slot = period.slot_ms();
    (now_ms / slot) * slot
}

pub fn decode_closed_slot(
    decoder: &SharedDecoder,
    slot_ms: u64,
) -> Result<Vec<Q65Decoded>, Box<dyn std::error::Error + Send + Sync>> {
    let (window, period, ap_hint) = {
        let mut g = decoder.lock().expect("Q65Decoder poisoned");
        let slot = g.period().slot_ms();
        if !slot_ms.is_multiple_of(slot) {
            return Err(format!("slot_ms={slot_ms} is not a multiple of {slot}").into());
        }
        match g.snapshot_for_slot(slot_ms) {
            Some(wp) => wp,
            None => return Ok(Vec::new()),
        }
    };
    Ok(decode_window(&window, slot_ms, period, ap_hint.as_ref()))
}

fn decode_window(
    window: &[f32],
    slot_ms: u64,
    period: Q65Period,
    ap_hint: Option<&ApHint>,
) -> Vec<Q65Decoded> {
    let mut audio = window.to_vec();
    if robust_normalize(&mut audio) == 0.0 {
        return Vec::new();
    }
    let nominal = period.nominal_start_sample();
    let params = SearchParams::default();

    let results = match period {
        Q65Period::S15 => {
            let mut req = DecodeRequest::<Q65a15>::new(&audio, Q65_SAMPLE_RATE_HZ, nominal, params);
            if let Some(ap) = ap_hint {
                req = req.ap_hint(ap);
            }
            req.decode()
        }
        Q65Period::S30 => {
            let mut req = DecodeRequest::<Q65a30>::new(&audio, Q65_SAMPLE_RATE_HZ, nominal, params);
            if let Some(ap) = ap_hint {
                req = req.ap_hint(ap);
            }
            req.decode()
        }
        Q65Period::S60 => {
            let mut req = DecodeRequest::<Q65a60>::new(&audio, Q65_SAMPLE_RATE_HZ, nominal, params);
            if let Some(ap) = ap_hint {
                req = req.ap_hint(ap);
            }
            req.decode()
        }
    };

    results
        .into_iter()
        .map(|r| {
            let dt_sec = (r.start_sample as f32 - nominal as f32) / Q65_SAMPLE_RATE_HZ as f32;
            Q65Decoded {
                text: r.message,
                freq_hz: r.freq_hz,
                dt_sec,
                snr_db: r.snr_db,
                slot_ms,
                period,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_synthesised_q65_15a_decodes() {
        let wave = mfsk_core::q65::synthesize_standard_for::<Q65a15>(
            "CQ",
            "W1AW",
            "FN31",
            Q65_SAMPLE_RATE_HZ,
            1_200.0,
            0.5,
        )
        .expect("synthesize_standard_for");

        let mut window = vec![0.0f32; Q65Period::S15.window_samples()];
        let start = Q65Period::S15.nominal_start_sample();
        let n = wave.len().min(window.len() - start);
        window[start..start + n].copy_from_slice(&wave[..n]);

        let dec = shared_with_period(Q65Period::S15);
        dec.lock().unwrap().add_samples(&window);
        let msgs = decode_closed_slot(&dec, 15_000).expect("q65 decode");
        assert!(
            msgs.iter().any(|m| m.text.contains("W1AW")),
            "expected W1AW in {msgs:?}"
        );
    }
}
