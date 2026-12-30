//! Pure-Rust AFSK demodulator (and continuous-phase modulator) at 12 kHz for:
//!
//! * **Bell 202 (1200 baud, 1200/2200 Hz)** — 2 m / 10 m NFM packet & APRS
//!   (`10` samples/bit at 12 kHz). Uses a 5-slicer de-emphasis/twist bank
//!   (`−6, −3, 0, +3, +6 dB`) feeding parallel [`HdlcDeframer`]s so real-world
//!   FM radios with varying pre-emphasis/twist decode reliably.
//! * **Bell 103 (300 baud, 200 Hz shift)** — 30 m / 20 m HF USB packet & APRS
//!   (`40` samples/bit at 12 kHz). Uses a multi-center frequency bank spanning
//!   `1400–2200 Hz` mark/space pairs (nominal `1600/1800 Hz` on 30 m USB plus
//!   ±200 Hz tuning tolerance and `2100/2300 Hz`) so mistuned HF SSB stations
//!   copy automatically without pinpoint VFO tuning.

use core::f32::consts::TAU;
use std::collections::VecDeque;

use super::frame::{HdlcDeframer, hdlc_encode_tones};

/// Fixed 12 kHz audio sample rate shared with every other digital decoder in
/// `hl2::receiver` (`12000 / 1200 = 10` exact, `12000 / 300 = 40` exact).
pub const AX25_SAMPLE_RATE_HZ: u32 = 12_000;

/// AFSK waveform profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AfskProfile {
    /// 300-baud Bell 103 (200 Hz shift, HF USB — nominal 1600/1800 Hz).
    Bell103Hf,
    /// 1200-baud Bell 202 (1200/2200 Hz, 2 m / 10 m NFM).
    Bell202Fm,
}

impl AfskProfile {
    pub const fn baud(self) -> u32 {
        match self {
            Self::Bell103Hf => 300,
            Self::Bell202Fm => 1_200,
        }
    }

    pub const fn nominal_center_hz(self) -> f32 {
        match self {
            Self::Bell103Hf => 1_700.0,
            Self::Bell202Fm => 1_700.0,
        }
    }
}

/// One decoded AX.25 frame emitted by [`AfskDemod`].
#[derive(Debug, Clone)]
pub struct DemodFrame {
    /// Verified raw AX.25 payload (without HDLC flags or 2-byte FCS).
    pub raw: Vec<u8>,
    /// Centre audio frequency (Hz) of the channel that decoded this frame.
    pub center_hz: f32,
    /// Rough SNR estimate in dB from the winning slicer's eye opening.
    pub snr_db: f32,
    /// Sample index (at 12 kHz) where the closing flag completed.
    pub sample_idx: u64,
}

/// One sliding-window quadrature matched-filter correlator at a fixed tone
/// frequency `f_hz` with window length `win` samples (= 1 symbol period).
#[derive(Debug, Clone)]
struct ToneCorrelator {
    cos_step: f32,
    sin_step: f32,
    osc_re: f32,
    osc_im: f32,
    ring_re: Vec<f32>,
    ring_im: Vec<f32>,
    idx: usize,
    sum_re: f32,
    sum_im: f32,
    renorm_ctr: u32,
}

impl ToneCorrelator {
    fn new(freq_hz: f32, sample_rate_hz: f32, win: usize) -> Self {
        let w = TAU * freq_hz / sample_rate_hz;
        Self {
            cos_step: w.cos(),
            sin_step: w.sin(),
            osc_re: 1.0,
            osc_im: 0.0,
            ring_re: vec![0.0; win],
            ring_im: vec![0.0; win],
            idx: 0,
            sum_re: 0.0,
            sum_im: 0.0,
            renorm_ctr: 0,
        }
    }

    /// Push one audio sample and return the squared magnitude `I² + Q²` over
    /// the trailing 1-symbol window.
    #[inline]
    fn step_mag_sq(&mut self, x: f32) -> f32 {
        let re = x * self.osc_re;
        let im = x * self.osc_im;

        self.sum_re += re - self.ring_re[self.idx];
        self.sum_im += im - self.ring_im[self.idx];
        self.ring_re[self.idx] = re;
        self.ring_im[self.idx] = im;
        self.idx += 1;
        if self.idx == self.ring_re.len() {
            self.idx = 0;
        }

        // Advance complex unit phasor.
        let next_re = self.osc_re * self.cos_step - self.osc_im * self.sin_step;
        let next_im = self.osc_re * self.sin_step + self.osc_im * self.cos_step;
        self.osc_re = next_re;
        self.osc_im = next_im;

        self.renorm_ctr += 1;
        if self.renorm_ctr >= 256 {
            self.renorm_ctr = 0;
            let inv = (self.osc_re * self.osc_re + self.osc_im * self.osc_im)
                .sqrt()
                .recip();
            if inv.is_finite() {
                self.osc_re *= inv;
                self.osc_im *= inv;
            }
            // Re-sum sliding window periodically to eliminate floating-point drift.
            self.sum_re = self.ring_re.iter().sum();
            self.sum_im = self.ring_im.iter().sum();
        }

        self.sum_re * self.sum_re + self.sum_im * self.sum_im
    }
}

/// One symbol-clock DPLL + [`HdlcDeframer`] slicer driven by a signed
/// discriminator value (`> 0` = mark, `< 0` = space).
#[derive(Debug, Clone)]
struct BitSlicer {
    /// Gain applied to the space tone envelope before subtraction (compensates
    /// FM pre-emphasis/de-emphasis twist).
    space_gain: f32,
    /// Samples per bit (10.0 for 1200 baud, 40.0 for 300 baud).
    spb: f32,
    /// DPLL phase counter in `[-0.5, +0.5)` bit periods; sample when it wraps.
    phase: f32,
    /// Previous raw sign of discriminator for edge detection.
    prev_sign: bool,
    /// Smoothed signal + noise envelope for a rough SNR readout.
    ema_sig: f32,
    ema_noise: f32,
    deframer: HdlcDeframer,
}

impl BitSlicer {
    fn new(spb: f32, space_gain: f32) -> Self {
        Self {
            space_gain,
            spb,
            phase: 0.0,
            prev_sign: false,
            ema_sig: 0.0,
            ema_noise: 1e-6,
            deframer: HdlcDeframer::new(),
        }
    }

    #[inline]
    fn step(&mut self, mark_env: f32, space_env: f32) -> Option<(Vec<u8>, f32)> {
        let diff = mark_env - self.space_gain * space_env;
        let sign = diff >= 0.0;

        // Track eye magnitude vs. weaker-tone leakage for an approximate SNR.
        let hi = mark_env.max(self.space_gain * space_env);
        let lo = mark_env.min(self.space_gain * space_env);
        self.ema_sig = 0.99 * self.ema_sig + 0.01 * hi;
        self.ema_noise = 0.99 * self.ema_noise + 0.01 * lo.max(1e-6);

        // Transition-locked DPLL (Direwolf-style): nudge phase toward 0 on
        // every mark↔space zero crossing so the sampling point stays centred
        // in the eye (`phase` wraps from `+0.5` → `-0.5` at the bit centre).
        if sign != self.prev_sign {
            self.prev_sign = sign;
            // Ideal transition happens at `phase == 0.0` (half a bit away from
            // the sampling instant at `±0.5`). Nudge `phase` back toward 0.
            let gain = if self.deframer_in_frame() { 0.35 } else { 0.50 };
            self.phase *= 1.0 - gain;
        }

        self.phase += 1.0 / self.spb;
        if self.phase >= 0.5 {
            self.phase -= 1.0;
            if let Some(raw) = self.deframer.push_tone(sign) {
                let ratio = (self.ema_sig / self.ema_noise.max(1e-6)).max(1.0);
                let snr_db = (20.0 * ratio.log10()).clamp(-5.0, 40.0);
                return Some((raw, snr_db));
            }
        }
        None
    }

    fn deframer_in_frame(&self) -> bool {
        // Use a slightly gentler loop bandwidth once locked on a frame.
        true
    }
}

/// One `(mark_hz, space_hz)` channel carrying a pair of tone correlators and
/// one or more twist slicers.
#[derive(Debug, Clone)]
struct AfskChannel {
    center_hz: f32,
    mark: ToneCorrelator,
    space: ToneCorrelator,
    /// Short post-detector smoothing (moving average over `win/4` samples) to
    /// suppress double-frequency correlator ripple.
    lpf_m: f32,
    lpf_s: f32,
    lpf_alpha: f32,
    slicers: Vec<BitSlicer>,
}

impl AfskChannel {
    fn new(mark_hz: f32, space_hz: f32, sample_rate_hz: f32, baud: f32, twist_db: &[f32]) -> Self {
        let spb = sample_rate_hz / baud;
        let win = spb.round().max(4.0) as usize;
        // 1-pole post-detector LPF with cutoff ~0.75 × baud.
        let lpf_alpha = (TAU * (0.75 * baud) / sample_rate_hz).clamp(0.05, 0.9);
        let slicers = twist_db
            .iter()
            .map(|&db| BitSlicer::new(spb, 10.0f32.powf(db / 20.0)))
            .collect();
        Self {
            center_hz: 0.5 * (mark_hz + space_hz),
            mark: ToneCorrelator::new(mark_hz, sample_rate_hz, win),
            space: ToneCorrelator::new(space_hz, sample_rate_hz, win),
            lpf_m: 0.0,
            lpf_s: 0.0,
            lpf_alpha,
            slicers,
        }
    }

    fn push_sample(&mut self, x: f32, sample_idx: u64, out: &mut Vec<DemodFrame>) {
        let m_env = self.mark.step_mag_sq(x).sqrt();
        let s_env = self.space.step_mag_sq(x).sqrt();
        self.lpf_m += self.lpf_alpha * (m_env - self.lpf_m);
        self.lpf_s += self.lpf_alpha * (s_env - self.lpf_s);

        for slicer in &mut self.slicers {
            if let Some((raw, snr_db)) = slicer.step(self.lpf_m, self.lpf_s) {
                out.push(DemodFrame {
                    raw,
                    center_hz: self.center_hz,
                    snr_db,
                    sample_idx,
                });
            }
        }
    }
}

/// Streaming multi-slicer / multi-channel AFSK demodulator at 12 kHz.
pub struct AfskDemod {
    profile: AfskProfile,
    channels: Vec<AfskChannel>,
    /// Simple 1-pole DC blocker before the correlators.
    dc_prev_x: f32,
    dc_prev_y: f32,
    sample_idx: u64,
    /// Recent `(sample_idx, raw)` ring for deduplicating identical packets
    /// decoded simultaneously by neighbouring slicers or frequency channels.
    recent: VecDeque<(u64, Vec<u8>)>,
}

impl AfskDemod {
    pub fn new(profile: AfskProfile) -> Self {
        let fs = AX25_SAMPLE_RATE_HZ as f32;
        let channels = match profile {
            AfskProfile::Bell202Fm => {
                // 1200/2200 Hz with 5 de-emphasis/twist slicers (−6..+6 dB).
                let twists = [-6.0, -3.0, 0.0, 3.0, 6.0];
                vec![AfskChannel::new(1_200.0, 2_200.0, fs, 1_200.0, &twists)]
            }
            AfskProfile::Bell103Hf => {
                // 300-baud 200 Hz shift bank spanning 1400..2300 Hz so both
                // 30 m HF APRS (1600/1800 Hz ±200 Hz CFO) and 2100/2300 Hz
                // packet channels decode simultaneously.
                let pairs: &[(f32, f32)] = &[
                    (1_400.0, 1_600.0),
                    (1_460.0, 1_660.0),
                    (1_530.0, 1_730.0),
                    (1_600.0, 1_800.0),
                    (1_670.0, 1_870.0),
                    (1_740.0, 1_940.0),
                    (1_810.0, 2_010.0),
                    (2_050.0, 2_250.0),
                    (2_100.0, 2_300.0),
                ];
                let twists = [-2.5, 0.0, 2.5];
                pairs
                    .iter()
                    .map(|&(m, s)| AfskChannel::new(m, s, fs, 300.0, &twists))
                    .collect()
            }
        };
        Self {
            profile,
            channels,
            dc_prev_x: 0.0,
            dc_prev_y: 0.0,
            sample_idx: 0,
            recent: VecDeque::with_capacity(32),
        }
    }

    pub fn profile(&self) -> AfskProfile {
        self.profile
    }

    /// Process a chunk of 12 kHz mono `f32` audio samples and return all newly
    /// decoded (deduplicated) AX.25 frames.
    pub fn process(&mut self, samples: &[f32]) -> Vec<DemodFrame> {
        let mut raw_hits = Vec::new();
        for &s in samples {
            // Gentle DC block (`fc ≈ 25 Hz` at 12 kHz).
            let y = s - self.dc_prev_x + 0.987 * self.dc_prev_y;
            self.dc_prev_x = s;
            self.dc_prev_y = y;

            for ch in &mut self.channels {
                ch.push_sample(y, self.sample_idx, &mut raw_hits);
            }
            self.sample_idx = self.sample_idx.wrapping_add(1);
        }

        // Deduplicate frames decoded by multiple slicers/channels within 250 ms
        // (`3000` samples at 12 kHz), keeping the highest-SNR copy.
        const DEDUP_WINDOW_SAMPLES: u64 = 3_000;
        let mut out: Vec<DemodFrame> = Vec::new();
        for hit in raw_hits {
            while let Some(&(ts, _)) = self.recent.front() {
                if hit.sample_idx.saturating_sub(ts) > DEDUP_WINDOW_SAMPLES {
                    self.recent.pop_front();
                } else {
                    break;
                }
            }
            if let Some(existing) = out.iter_mut().find(|f| f.raw == hit.raw) {
                if hit.snr_db > existing.snr_db {
                    *existing = hit;
                }
                continue;
            }
            if self.recent.iter().any(|(_, r)| r == &hit.raw) {
                continue;
            }
            self.recent.push_back((hit.sample_idx, hit.raw.clone()));
            out.push(hit);
        }
        out
    }
}

/// Synthesize a continuous-phase AFSK audio waveform (at 12 kHz) for a raw
/// AX.25 payload. Used for unit/integration tests and as the foundation for
/// future TX support.
pub fn modulate_afsk(
    payload: &[u8],
    mark_hz: f32,
    space_hz: f32,
    baud: f32,
    preamble_flags: usize,
    tail_flags: usize,
) -> Vec<f32> {
    let fs = AX25_SAMPLE_RATE_HZ as f32;
    let spb = fs / baud;
    let tones = hdlc_encode_tones(payload, preamble_flags, tail_flags);
    let total = (tones.len() as f32 * spb).round() as usize;
    let mut out = Vec::with_capacity(total + 120);
    // Small leading silence.
    out.resize(60, 0.0);
    let mut phase = 0.0f32;
    for (bit_idx, &is_mark) in tones.iter().enumerate() {
        let start = (bit_idx as f32 * spb).round() as usize;
        let end = ((bit_idx + 1) as f32 * spb).round() as usize;
        let f = if is_mark { mark_hz } else { space_hz };
        let step = TAU * f / fs;
        for _ in start..end {
            out.push(phase.sin());
            phase = (phase + step).rem_euclid(TAU);
        }
    }
    // Small trailing silence.
    out.resize(out.len() + 60, 0.0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::ax25::frame::Ax25Frame;

    #[test]
    fn bell202_1200baud_roundtrip_and_twist_tolerance() {
        let frame = Ax25Frame::build_ui(
            "N1ABC-9",
            "APRS",
            &["WIDE1-1", "WIDE2-1"],
            b"!4221.60N/07103.53W>1200 baud test",
        )
        .unwrap();
        let clean = modulate_afsk(&frame.raw, 1_200.0, 2_200.0, 1_200.0, 12, 4);

        // Clean decode.
        let mut demod = AfskDemod::new(AfskProfile::Bell202Fm);
        let hits = demod.process(&clean);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].raw, frame.raw);

        // Simulate severe FM twist (+5 dB emphasis on 2200 Hz) + deterministic noise.
        let mut rng = 0x1234_5678u32;
        let mut noisy = Vec::with_capacity(clean.len());
        let mut prev = 0.0f32;
        for &s in &clean {
            // 1st-order differentiator approximates FM pre-emphasis (+6 dB/oct).
            let emphasized = s - 0.65 * prev;
            prev = s;
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = ((rng >> 9) as f32 / (1u32 << 23) as f32 - 0.5) * 0.25;
            noisy.push(emphasized + n);
        }
        let mut demod2 = AfskDemod::new(AfskProfile::Bell202Fm);
        let hits2 = demod2.process(&noisy);
        assert_eq!(hits2.len(), 1, "twist + noise Bell 202 should decode");
        assert_eq!(hits2[0].raw, frame.raw);
    }

    #[test]
    fn bell103_300baud_roundtrip_and_cfo_tolerance() {
        let frame = Ax25Frame::build_ui(
            "W1AW-4",
            "APRS",
            &["WIDE2-2"],
            b"!4142.88N/07243.63W-30m HF APRS beacon",
        )
        .unwrap();

        // Test nominal 1600/1800 Hz AND mistuned (+90 Hz CFO → 1690/1890 Hz) AND 2100/2300 Hz.
        for &(m, s) in &[(1_600.0, 1_800.0), (1_690.0, 1_890.0), (2_100.0, 2_300.0)] {
            let wav = modulate_afsk(&frame.raw, m, s, 300.0, 10, 4);
            let mut demod = AfskDemod::new(AfskProfile::Bell103Hf);
            let hits = demod.process(&wav);
            assert_eq!(hits.len(), 1, "Bell 103 ({m}/{s} Hz) should decode cleanly");
            assert_eq!(hits[0].raw, frame.raw);
        }
    }
}
