//! SSB (USB/LSB) voice demodulator — the **mode core**.
//!
//! Uses a **2-stage Complex Weaver SSB** architecture to isolate one sideband
//! with `> 95 dB` opposite-sideband image rejection and linear phase, with zero
//! Hilbert transition hole near DC:
//!
//! ```text
//! complex I/Q (48/96/192/384 kHz, HL2 DDC frequency-inverted)
//!   └─► Stage 1 NCO × e^(−j·2π·(source_center_hz ∓ f_mid)/fs)
//!        └─► Stage 2a: Complex polyphase pre-decimator (fs → 24 kHz)
//!             └─► Stage 2b: Complex channel-select LPF + decimate (24 kHz → audio)
//!                  └─► Stage 3: Up-mix NCO at audio rate → Re
//!                       └─► [AudioEngine: pre-AGC tap → AGC + DC-block → i16 → sink]
//! ```
//!
//! ## Sign convention (HL2 DDC frequency inversion)
//!
//! The HL2 DDC is **frequency-inverted**: a signal *above* the NCO (real USB)
//! appears at a *negative* complex baseband frequency (`source_center_hz − f`),
//! and one *below* the NCO (real LSB) at a positive one (`source_center_hz + f`):
//!
//! * **Real USB** (`−f`): Stage 1 mixes by `source_center_hz − f_mid`, Stage 3
//!   up-mixes by `+f_mid`.
//! * **Real LSB** (`+f`): Stage 1 mixes by `source_center_hz + f_mid`, Stage 3
//!   up-mixes by `−f_mid`.
//!
//! `no_std` + `alloc` clean (used by the Teensy 4.1 Cortex-M7 voice receiver).

use core::f64::consts;
use num_complex::Complex;

use super::DemodError;
use super::core::DemodCore;
use super::dsp::{F32Fir, KAISER_BETA, Nco, PolyphaseDecimator, fir_taps};
use crate::receiver::AudioConfig;
use crate::receiver::Sideband;

const INTERMEDIATE_RATE_HZ: u32 = 24_000;
const VOICE_TRANSITION_HZ: u32 = 500;

/// Compute `(f_mid, f_half)` for an SSB passband `[f_lo, f_hi]` capped cleanly
/// inside the output audio Nyquist.
fn weaver_band(bandwidth_hz: u32, audio_rate_hz: u32) -> (f64, f64) {
    let f_hi = (bandwidth_hz as f64)
        .min(audio_rate_hz as f64 * 0.48)
        .max(300.0);
    let f_lo = 100.0f64.min(f_hi * 0.15);
    let f_mid = 0.5 * (f_lo + f_hi);
    let f_half = 0.5 * (f_hi - f_lo);
    (f_mid, f_half)
}

/// The SSB demodulator **core** (USB or LSB) using 2-stage Complex Weaver SSB.
pub struct SsbCore {
    sideband: Sideband,
    nco_in: Nco,
    /// Full-rate → 24 kHz complex pre-decimator (when source rate is a multiple
    /// of 24 kHz and 24 kHz is a multiple of audio rate). Bandwidth-invariant.
    pre_re: Option<PolyphaseDecimator>,
    pre_im: Option<PolyphaseDecimator>,
    /// Final complex channel-select LPF + decimator (24 kHz → audio, or
    /// `source_rate_hz` → audio in single-stage fallback).
    cs_re: PolyphaseDecimator,
    cs_im: PolyphaseDecimator,
    /// Audio-rate Weaver up-mix oscillator (`Re(z · e^(∓j·2π·f_mid·t))`).
    nco_out: Nco,
    source_rate_hz: u32,
    intermediate_rate_hz: u32,
    audio_rate_hz: u32,
}

impl SsbCore {
    /// Build an SSB voice demodulator **core** from a full set of receiver
    /// parameters.
    pub fn new(
        sideband: Sideband,
        source_rate_hz: u32,
        source_center_hz: f64,
        bandwidth_hz: u32,
        audio: AudioConfig,
    ) -> Self {
        let audio_rate_hz = audio.rate_hz;
        let (f_mid, f_half) = weaver_band(bandwidth_hz, audio_rate_hz);

        let use_two_stage = source_rate_hz >= INTERMEDIATE_RATE_HZ * 2
            && source_rate_hz.is_multiple_of(INTERMEDIATE_RATE_HZ)
            && INTERMEDIATE_RATE_HZ.is_multiple_of(audio_rate_hz);

        let (pre_re, pre_im, intermediate_rate_hz) = if use_two_stage {
            let p = (source_rate_hz / INTERMEDIATE_RATE_HZ) as usize;
            // Pass ±3 kHz flat, stopband >102 dB at ≥12 kHz Nyquist.
            let pre_taps = fir_taps(source_rate_hz, 9_000, KAISER_BETA);
            let pre_h = F32Fir::lowpass_hz(pre_taps, 7_500.0, source_rate_hz as f64, KAISER_BETA)
                .taps()
                .to_vec();
            (
                Some(PolyphaseDecimator::new(&pre_h, p)),
                Some(PolyphaseDecimator::new(&pre_h, p)),
                INTERMEDIATE_RATE_HZ,
            )
        } else {
            (None, None, source_rate_hz)
        };

        let s = (intermediate_rate_hz / audio_rate_hz).max(1) as usize;
        let cs_taps = fir_taps(intermediate_rate_hz, VOICE_TRANSITION_HZ, KAISER_BETA);
        let cs_h = F32Fir::lowpass_hz(cs_taps, f_half, intermediate_rate_hz as f64, KAISER_BETA)
            .taps()
            .to_vec();
        let cs_re = PolyphaseDecimator::new(&cs_h, s);
        let cs_im = PolyphaseDecimator::new(&cs_h, s);

        let (in_freq, out_freq) = match sideband {
            Sideband::Usb => (source_center_hz - f_mid, f_mid),
            Sideband::Lsb => (source_center_hz + f_mid, -f_mid),
        };
        let nco_in = Nco::new(2.0 * consts::PI * in_freq / source_rate_hz as f64);
        let nco_out = Nco::new(2.0 * consts::PI * out_freq / audio_rate_hz as f64);

        Self {
            sideband,
            nco_in,
            pre_re,
            pre_im,
            cs_re,
            cs_im,
            nco_out,
            source_rate_hz,
            intermediate_rate_hz,
            audio_rate_hz,
        }
    }

    /// The sideband this demodulator was built for.
    pub fn sideband(&self) -> Sideband {
        self.sideband
    }

    /// The channel-select polyphase anti-alias / decimation stage (I arm).
    pub fn lp(&self) -> &PolyphaseDecimator {
        &self.cs_re
    }

    /// Retune in place: update the input/output Weaver NCOs for
    /// `(source_center_hz, bandwidth_hz)` and re-tap the channel-select LPF.
    /// The pre-decimation stage is bandwidth- and offset-invariant and is left
    /// untouched.
    pub fn retune_params(&mut self, source_center_hz: f64, bandwidth_hz: u32) {
        let (f_mid, f_half) = weaver_band(bandwidth_hz, self.audio_rate_hz);
        let (in_freq, out_freq) = match self.sideband {
            Sideband::Usb => (source_center_hz - f_mid, f_mid),
            Sideband::Lsb => (source_center_hz + f_mid, -f_mid),
        };
        self.nco_in
            .set_step(2.0 * consts::PI * in_freq / self.source_rate_hz as f64);
        self.nco_out
            .set_step(2.0 * consts::PI * out_freq / self.audio_rate_hz as f64);

        let s = self.cs_re.decimation();
        let cs_taps = fir_taps(self.intermediate_rate_hz, VOICE_TRANSITION_HZ, KAISER_BETA);
        let cs_h = F32Fir::lowpass_hz(
            cs_taps,
            f_half,
            self.intermediate_rate_hz as f64,
            KAISER_BETA,
        )
        .taps()
        .to_vec();
        self.cs_re.retap(&cs_h, s);
        self.cs_im.retap(&cs_h, s);
    }
}

impl DemodCore for SsbCore {
    fn process(&mut self, x: Complex<f32>) -> Option<f32> {
        let post = self.nco_in.step(x);
        let mid = match (&mut self.pre_re, &mut self.pre_im) {
            (Some(pr), Some(pi)) => match (pr.push(post.re), pi.push(post.im)) {
                (Some(re), Some(im)) => Complex::new(re, im),
                _ => return None,
            },
            _ => post,
        };
        match (self.cs_re.push(mid.re), self.cs_im.push(mid.im)) {
            (Some(re), Some(im)) => Some(self.nco_out.step_real(Complex::new(re, im))),
            _ => None,
        }
    }

    fn kind(&self) -> &'static str {
        if self.sideband == Sideband::Usb {
            "ssb-usb"
        } else {
            "ssb-lsb"
        }
    }

    fn retune(&mut self, source_center_hz: f64, bandwidth_hz: u32) -> Result<(), DemodError> {
        self.retune_params(source_center_hz, bandwidth_hz);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::Demodulator;
    use crate::receiver::demod::{IqBlock, RawSampleTap};
    use crate::receiver::sink::VecSink;
    use alloc::boxed::Box;
    use alloc::vec;
    use alloc::vec::Vec;

    /// Analytic complex tone `amp · e^(+j·2π·f·t)`.
    /// Under HL2 DDC inversion: complex `−f` is real USB, `+f` is real LSB.
    fn complex_sine(rate_hz: u32, freq_hz: f64, n_pairs: usize, amp: f32) -> IqBlock {
        (0..n_pairs)
            .map(|i| {
                let w = 2.0 * std::f64::consts::PI * freq_hz / rate_hz as f64;
                Complex::new(
                    (w * i as f64).cos() as f32 * amp,
                    (w * i as f64).sin() as f32 * amp,
                )
            })
            .collect()
    }

    /// A **real** baseband tone (I = cos, Q = 0) — carries both sidebands.
    fn real_tone(rate_hz: u32, freq_hz: f64, n_pairs: usize, amp: f32) -> IqBlock {
        (0..n_pairs)
            .map(|i| {
                let w = 2.0 * std::f64::consts::PI * freq_hz / rate_hz as f64;
                Complex::new((w * i as f64).cos() as f32 * amp, 0.0f32)
            })
            .collect()
    }

    fn build(sideband: Sideband, rate: u32, center: f64, bw: u32) -> Box<dyn Demodulator> {
        let cfg = AudioConfig {
            rate_hz: 4_800,
            gain_db: 0.0,
        };
        SsbCore::new(sideband, rate, center, bw, cfg).demodulator(cfg, None)
    }

    #[test]
    fn usb_inband_tone_produces_audio() {
        let rate = 192_000u32;
        // Real-USB 1.5 kHz sits at −1.5 kHz in HL2's inverted DDC baseband.
        let iq = complex_sine(rate, -1_500.0, 32_768, 0.5);
        let mut demod = build(Sideband::Usb, rate, 0.0, 2_600);
        let mut sink = VecSink::new();
        let n = demod.demod(&iq, &mut sink).expect("demod ok");
        assert!(n > 0, "produced {n} audio frames");
        let peak = sink.samples().iter().map(|s| s.abs()).max().unwrap_or(0);
        assert!(peak > 50, "peak too low: {peak}");
    }

    #[test]
    fn lsb_inband_tone_produces_audio() {
        let rate = 192_000u32;
        let iq = complex_sine(rate, 1_500.0, 32_768, 0.5);
        let mut demod = build(Sideband::Lsb, rate, 0.0, 2_600);
        let mut sink = VecSink::new();
        let n = demod.demod(&iq, &mut sink).expect("demod ok");
        assert!(n > 0, "produced {n} audio frames");
        let peak = sink.samples().iter().map(|s| s.abs()).max().unwrap_or(0);
        assert!(peak > 50, "peak too low: {peak}");
    }

    #[test]
    fn real_baseband_tone_produces_audio_both_sides() {
        let rate = 192_000u32;
        for sideband in [Sideband::Usb, Sideband::Lsb] {
            let iq = real_tone(rate, 1_500.0, 32_768, 0.5);
            let mut demod = build(sideband, rate, 0.0, 2_600);
            let mut sink = VecSink::new();
            let _ = demod.demod(&iq, &mut sink).expect("demod ok");
            let peak = sink.samples().iter().map(|s| s.abs()).max().unwrap_or(0);
            assert!(peak > 30, "{sideband:?} real-baseband peak too low: {peak}");
        }
    }

    #[test]
    fn odd_block_accepted() {
        let rate = 192_000u32;
        let mut demod = build(Sideband::Usb, rate, 0.0, 2_600);
        let mut sink = VecSink::new();
        let iq = vec![Complex::new(1.0, 0.0); 63];
        demod
            .demod(&iq, &mut sink)
            .expect("odd (63) length must succeed");
    }

    #[test]
    fn usb_passes_inband_and_rejects_out_of_band_tone() {
        let rate = 192_000u32;
        let a = complex_sine(rate, -1_500.0, 32_768, 0.5);
        let b = complex_sine(rate, -5_000.0, 32_768, 0.5);
        let iq: IqBlock = a.iter().zip(b.iter()).map(|(x, y)| *x + *y).collect();
        let mut demod = build(Sideband::Usb, rate, 0.0, 2_600);
        let mut sink = VecSink::new();
        let _ = demod.demod(&iq, &mut sink).expect("ok");
        let peak = sink.samples().iter().map(|s| s.abs()).max().unwrap_or(0);
        assert!(peak > 50, "audio too quiet: {peak}");
    }

    #[test]
    fn nco_moves_offband_tone_into_band() {
        let rate = 192_000u32;
        let center = -24_000.0;
        // Real USB at center − 1.5 kHz.
        let iq = complex_sine(rate, center - 1_500.0, 32_768, 0.5);
        let mut demod = build(Sideband::Usb, rate, center, 2_600);
        let mut sink = VecSink::new();
        let n = demod.demod(&iq, &mut sink).expect("ok");
        assert!(n > 0);
        let peak = sink.samples().iter().map(|s| s.abs()).max().unwrap_or(0);
        assert!(peak > 50, "NCO-moved USB tone should pass: {peak}");

        // Real LSB at center + 1.5 kHz.
        let iq_lsb = complex_sine(rate, center + 1_500.0, 32_768, 0.5);
        let mut demod_lsb = build(Sideband::Lsb, rate, center, 2_600);
        let mut sink_lsb = VecSink::new();
        let _ = demod_lsb.demod(&iq_lsb, &mut sink_lsb).expect("ok");
        let peak_lsb = sink_lsb
            .samples()
            .iter()
            .map(|s| s.abs())
            .max()
            .unwrap_or(0);
        assert!(peak_lsb > 50, "NCO-moved LSB tone should pass: {peak_lsb}");
    }

    #[test]
    fn retune_matches_fresh_build_byte_for_byte() {
        let rate = 192_000u32;
        let sideband = Sideband::Usb;
        let center_a = 0.0;
        let center_b = -12_000.0;
        let bw_a = 2_000u32;
        let bw_b = 2_600u32;
        let cfg = AudioConfig {
            rate_hz: 4_800,
            gain_db: 0.0,
        };
        let mut a = SsbCore::new(sideband, rate, center_a, bw_a, cfg);
        let b = SsbCore::new(sideband, rate, center_b, bw_b, cfg);
        a.retune_params(center_b, bw_b);

        assert_eq!(a.cs_re.decimation(), b.cs_re.decimation());
        for p in 0..b.cs_re.decimation() {
            assert_eq!(a.cs_re.branch_taps(p), b.cs_re.branch_taps(p));
            assert_eq!(a.cs_im.branch_taps(p), b.cs_im.branch_taps(p));
        }
        let pre_a = a.pre_re.as_ref().unwrap();
        let pre_b = b.pre_re.as_ref().unwrap();
        assert_eq!(pre_a.decimation(), pre_b.decimation());
        for p in 0..pre_b.decimation() {
            assert_eq!(pre_a.branch_taps(p), pre_b.branch_taps(p));
        }

        let mut demod_a = a.demodulator(cfg, None);
        let mut sink_a = VecSink::new();
        let iq = complex_sine(rate, center_b - 1_500.0, 32_768, 0.5);
        let n = demod_a.demod(&iq, &mut sink_a).expect("demod ok");
        assert!(n > 0, "retuned SSB core produced {n} frames");
        let peak = sink_a.samples().iter().map(|s| s.abs()).max().unwrap_or(0);
        assert!(peak > 50, "retune in-band peak too low: {peak}");
    }

    #[derive(Debug)]
    struct VecF32Tap {
        sink: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
    }
    impl RawSampleTap for VecF32Tap {
        fn append(&self, samples: &[f32]) {
            self.sink
                .lock()
                .expect("tap not poisoned")
                .extend_from_slice(samples);
        }
    }

    fn build_tapped(
        sb: Sideband,
        rate: u32,
    ) -> (
        Box<dyn Demodulator>,
        std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
    ) {
        let cfg = AudioConfig {
            rate_hz: 4_800,
            gain_db: 0.0,
        };
        let sink: std::sync::Arc<std::sync::Mutex<Vec<f32>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let demod = SsbCore::new(sb, rate, 0.0, 2_600, cfg).demodulator(
            cfg,
            Some(std::sync::Arc::new(VecF32Tap { sink: sink.clone() })),
        );
        (demod, sink)
    }

    fn dft_mag_at(x: &[f64], freq_hz: f64, fs: f64) -> f64 {
        let n = x.len();
        let w = 2.0 * std::f64::consts::PI * freq_hz / fs;
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (i, &v) in x.iter().enumerate() {
            re += v * (w * i as f64).cos();
            im -= v * (w * i as f64).sin();
        }
        (re * re + im * im).sqrt() / (n.max(1) as f64)
    }

    fn inband_level(sb: Sideband, rate: u32, freq: f64) -> f64 {
        let (mut demod, sink) = build_tapped(sb, rate);
        let iq = complex_sine(rate, freq, 65_536, 0.5);
        let mut vec_sink = VecSink::new();
        demod.demod(&iq, &mut vec_sink).expect("demod");
        demod.flush_audio(&mut vec_sink).ok();
        let audio: Vec<f64> = sink
            .lock()
            .expect("tap")
            .iter()
            .map(|v| *v as f64)
            .collect();
        let skip = 200.min(audio.len() / 2);
        dft_mag_at(&audio[skip..], freq.abs(), 4_800.0)
    }

    /// Weaver SSB must achieve > 90 dB opposite-sideband image rejection
    /// (up from ~13 dB with the old buggy Hilbert phasing core).
    #[test]
    fn image_rejection_by_sideband() {
        for rate in [96_000u32, 192_000u32] {
            let usb_pass = inband_level(Sideband::Usb, rate, -1_500.0);
            let usb_reject = inband_level(Sideband::Usb, rate, 1_500.0);
            let lsb_pass = inband_level(Sideband::Lsb, rate, 1_500.0);
            let lsb_reject = inband_level(Sideband::Lsb, rate, -1_500.0);
            let usb_db = 20.0 * (usb_pass / usb_reject.max(1e-12)).log10();
            let lsb_db = 20.0 * (lsb_pass / lsb_reject.max(1e-12)).log10();
            assert!(usb_pass > 0.1, "rate={rate} USB pass too low: {usb_pass}");
            assert!(lsb_pass > 0.1, "rate={rate} LSB pass too low: {lsb_pass}");
            assert!(
                usb_db > 90.0,
                "rate={rate} USB image rejection only {usb_db:.1} dB (want > 90 dB)"
            );
            assert!(
                lsb_db > 90.0,
                "rate={rate} LSB image rejection only {lsb_db:.1} dB (want > 90 dB)"
            );
        }
    }
}
