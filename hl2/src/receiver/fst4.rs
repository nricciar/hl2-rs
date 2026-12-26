//! Wall-clock-aligned FST4 (15/30/60/120 s slot) decoder backed by `mfsk-core`.
//!
//! FST4 uses 4-GFSK (BT=2.0), LDPC(240, 101) + CRC-24, and the shared 77-bit
//! WSJT message layer. Default sub-mode is **FST4-60A** (60 s slot, ~−28 dB
//! threshold on MF/LF/HF), with FST4-15/30/120 selectable via [`Fst4Period`].

use std::sync::{Arc, Mutex};

use mfsk_core::engine::protocol::ProtocolId;
use mfsk_core::fst4::{Fst4s15, Fst4s30, Fst4s60, Fst4s120};
use mfsk_core::msg::decode_request::DecodeRequest;

use hl2_common::{DecodedMessage, SpotFields, SpotStation};

use super::audio_scale::{SlotClockRing, robust_normalize};
use super::demod::RawSampleTap;

/// 12 kHz input audio rate.
pub const FST4_SAMPLE_RATE_HZ: u32 = 12_000;
/// Default FST4-60A slot duration (ms).
pub const FST4_DEFAULT_SLOT_MS: u64 = 60_000;

/// Supported FST4 T/R period sub-modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fst4Period {
    S15,
    S30,
    S60,
    S120,
}

impl Fst4Period {
    pub const fn slot_ms(self) -> u64 {
        match self {
            Self::S15 => 15_000,
            Self::S30 => 30_000,
            Self::S60 => 60_000,
            Self::S120 => 120_000,
        }
    }

    pub const fn window_samples(self) -> usize {
        (self.slot_ms() as usize / 1000) * FST4_SAMPLE_RATE_HZ as usize
    }

    pub const fn mode_label(self) -> &'static str {
        match self {
            Self::S15 => "FST4-15",
            Self::S30 => "FST4-30",
            Self::S60 => "FST4-60",
            Self::S120 => "FST4-120",
        }
    }
}

/// Standard amateur FST4 USB dial frequencies (Hz).
pub const KNOWN_FREQS: &[u32] = &[
    136_130,    // 2200 m
    474_200,    // 630 m
    1_839_000,  // 160 m
    3_568_000,  // 80 m
    7_047_500,  // 40 m
    10_132_000, // 30 m
    14_071_000, // 20 m
];

/// One decoded FST4 message.
#[derive(Debug, Clone, PartialEq)]
pub struct Fst4Message {
    pub text: String,
    pub freq_hz: f32,
    pub dt_sec: f32,
    pub snr_db: f32,
    pub slot_ms: u64,
    pub period: Fst4Period,
}

impl DecodedMessage for Fst4Message {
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
        "FST4"
    }
    fn display(&self) -> &str {
        &self.text
    }
    fn spot_fields(&self, st: &SpotStation) -> Option<SpotFields> {
        super::spot::wsjt_spot_fields(&self.text, st)
    }
}

#[derive(Debug)]
pub struct Fst4Decoder {
    period: Fst4Period,
    ring: SlotClockRing,
    last_decoded_slot: u64,
}

impl Fst4Decoder {
    pub fn new(period: Fst4Period) -> Self {
        let cap = period.window_samples() + 10 * FST4_SAMPLE_RATE_HZ as usize;
        Self {
            period,
            ring: SlotClockRing::new(cap, FST4_SAMPLE_RATE_HZ),
            last_decoded_slot: 0,
        }
    }

    pub fn period(&self) -> Fst4Period {
        self.period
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

    fn snapshot_for_slot(&mut self, slot_ms: u64) -> Option<(Vec<f32>, Fst4Period)> {
        if self.last_decoded_slot == slot_ms {
            return None;
        }
        let window = self
            .ring
            .snapshot_slot(slot_ms, self.period.window_samples())?;
        self.last_decoded_slot = slot_ms;
        Some((window, self.period))
    }
}

impl Default for Fst4Decoder {
    fn default() -> Self {
        Self::new(Fst4Period::S60)
    }
}

pub type SharedDecoder = Arc<Mutex<Fst4Decoder>>;

pub fn shared() -> SharedDecoder {
    shared_with_period(Fst4Period::S60)
}

pub fn shared_with_period(period: Fst4Period) -> SharedDecoder {
    Arc::new(Mutex::new(Fst4Decoder::new(period)))
}

#[derive(Debug, Clone)]
pub struct Fst4Tap {
    inner: SharedDecoder,
}

impl Fst4Tap {
    pub fn from_shared(inner: SharedDecoder) -> Self {
        Self { inner }
    }
    pub fn shared(&self) -> SharedDecoder {
        self.inner.clone()
    }
}

impl RawSampleTap for Fst4Tap {
    fn append(&self, samples: &[f32]) {
        let mut g = self.inner.lock().expect("Fst4Decoder poisoned");
        g.add_samples(samples);
    }
}

pub fn closed_slot_for(now_ms: u64, period: Fst4Period) -> u64 {
    let slot = period.slot_ms();
    (now_ms / slot) * slot
}

pub fn decode_closed_slot(
    decoder: &SharedDecoder,
    slot_ms: u64,
) -> Result<Vec<Fst4Message>, Box<dyn std::error::Error + Send + Sync>> {
    let (window, period) = {
        let mut g = decoder.lock().expect("Fst4Decoder poisoned");
        let slot = g.period().slot_ms();
        if !slot_ms.is_multiple_of(slot) {
            return Err(format!("slot_ms={slot_ms} is not a multiple of {slot}").into());
        }
        match g.snapshot_for_slot(slot_ms) {
            Some(wp) => wp,
            None => return Ok(Vec::new()),
        }
    };
    Ok(decode_window(&window, slot_ms, period))
}

fn decode_window(window: &[f32], slot_ms: u64, period: Fst4Period) -> Vec<Fst4Message> {
    let mut audio = window.to_vec();
    if robust_normalize(&mut audio) == 0.0 {
        return Vec::new();
    }
    let samples: Vec<i16> = audio
        .iter()
        .map(|v| (v.clamp(-1.0, 1.0) * 32_767.0) as i16)
        .collect();

    let results = match period {
        Fst4Period::S15 => {
            DecodeRequest::<Fst4s15>::new(&samples, 100.0, 3_400.0, 0.8, 100)
                .decode()
                .results
        }
        Fst4Period::S30 => {
            DecodeRequest::<Fst4s30>::new(&samples, 100.0, 3_400.0, 0.8, 100)
                .decode()
                .results
        }
        Fst4Period::S60 => {
            DecodeRequest::<Fst4s60>::new(&samples, 100.0, 3_400.0, 0.8, 100)
                .decode()
                .results
        }
        Fst4Period::S120 => {
            DecodeRequest::<Fst4s120>::new(&samples, 100.0, 3_400.0, 0.8, 100)
                .decode()
                .results
        }
    };

    let mut msgs = Vec::with_capacity(results.len());
    for r in &results {
        if let Some(d) = r.to_decoded(ProtocolId::Fst4, None) {
            msgs.push(Fst4Message {
                text: d.text,
                freq_hz: d.freq_hz,
                dt_sec: d.dt_sec,
                snr_db: d.snr_db,
                slot_ms,
                period,
            });
        }
    }
    msgs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_synthesised_fst4_15_decodes() {
        use mfsk_core::fst4::encode::{FST4_15_GFSK, message_to_tones, tones_to_f32_with_gfsk};
        use mfsk_core::msg::wsjt77::pack77;

        let msg77 = pack77("CQ", "W1AW", "FN31").expect("pack77");
        let tones = message_to_tones(&msg77);
        let wave = tones_to_f32_with_gfsk(&tones, 1_500.0, 0.5, &FST4_15_GFSK);

        let mut window = vec![0.0f32; Fst4Period::S15.window_samples()];
        let start = 6_000usize; // +0.5 s nominal start for FST4-15
        let n = wave.len().min(window.len() - start);
        window[start..start + n].copy_from_slice(&wave[..n]);

        let dec = shared_with_period(Fst4Period::S15);
        dec.lock().unwrap().add_samples(&window);
        let msgs = decode_closed_slot(&dec, 15_000).expect("fst4 decode");
        assert!(
            msgs.iter().any(|m| m.text.contains("W1AW")),
            "expected W1AW in {msgs:?}"
        );
    }
}
