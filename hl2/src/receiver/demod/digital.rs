//! FT8 / JS8 / FT4 12 kHz digital-mode demodulator — the **mode core**.
//!
//! Uses a **2-stage Complex Weaver USB** demodulator to isolate the upper
//! sideband (`[100, 3400] Hz`) with `> 100 dB` LSB image rejection and linear
//! phase — eliminating both adjacent-channel LSB interference (e.g. 40 m FT8
//! folding into JS8) and the 3.01 dB noise-floor penalty of a single-arm real
//! low-pass filter:
//!
//! ```text
//! complex I/Q (48/96/192/384 kHz, HL2 DDC frequency-inverted: real USB = −f)
//!   └─► Stage 1 NCO × e^(−j·2π·(source_center_hz − f_mid)/fs)
//!        └─► Stage 2a: Complex polyphase pre-decimator (fs → 24 kHz)
//!             └─► Stage 2b: Complex brick-wall channel LPF + decimate (24 → 12 kHz)
//!                  └─► Stage 3: Up-mix NCO at 12 kHz (× e^(−j·2π·f_mid/12k)) → Re
//!                       └─► [AudioEngine: pre-AGC tap → AGC + DC-block → i16 → sink]
//! ```
//!
//! ## Sign convention (HL2 DDC frequency inversion)
//!
//! Matches [`super::ssb::SsbCore`] and `api/src/hub.rs`: the HL2 DDC places an
//! above-NCO (real USB) RF tone at a **negative** complex baseband frequency
//! (`source_center_hz − f_audio`) and a below-NCO (real LSB) tone at a
//! **positive** one (`source_center_hz + f_audio`).

use core::f64::consts;
use num_complex::Complex;

use super::DemodError;
use super::blanker::{BLANKER_DELAY_SAMPLES, ImpulseBlanker};
use super::core::DemodCore;
use super::dsp::{F32Fir, KAISER_BETA, Nco, PolyphaseDecimator, fir_taps};
use crate::receiver::AudioConfig;

/// Centre of the digital USB passband (Hz). With [`DIGITAL_HALF_BW_HZ`] = 1800
/// and a 300 Hz transition at 24 kHz, `[100, 3400] Hz` is flat to `< 0.1 dB`
/// while LSB images (`f_audio ≥ 200 Hz`) and upper out-of-band signals
/// (`≥ 3700 Hz`) are attenuated by `> 100 dB`.
const DIGITAL_MID_HZ: f64 = 1_750.0;
const DIGITAL_CUTOFF_HZ: f64 = 1_800.0;
const DIGITAL_TRANSITION_HZ: u32 = 300;
const INTERMEDIATE_RATE_HZ: u32 = 24_000;

/// The FT8/JS8/FT4 demodulator **core**: 2-stage Complex Weaver USB at a
/// 12 kHz output rate (the `mfsk-core` / JS8 decoder's fixed-window rate).
pub struct DigitalCore {
    /// Pre-filter wideband impulse noise blanker (runs at full DDC rate before
    /// the narrowband channel FIR can stretch lightning spikes into multi-symbol
    /// ringing).
    blanker: ImpulseBlanker,
    nco_in: Nco,
    /// Optional full-rate → 24 kHz complex pre-decimator (`None` only if the
    /// source rate isn't an even multiple of 24 kHz, in which case `cs_re`/
    /// `cs_im` decimate in one stage).
    pre_re: Option<PolyphaseDecimator>,
    pre_im: Option<PolyphaseDecimator>,
    /// Final complex channel-select LPF + decimator (24 kHz → 12 kHz, or
    /// `source_rate_hz` → 12 kHz in single-stage fallback).
    cs_re: PolyphaseDecimator,
    cs_im: PolyphaseDecimator,
    /// 12 kHz up-mix oscillator (`Re(z · e^(−j·2π·f_mid·t))`).
    nco_out: Nco,
    /// The mode this core was built for (`ft8` / `js8` / `ft4`), for debug logs.
    mode_label: &'static str,
    /// Full-rate complex source sample rate (Hz), stored for in-place retune.
    source_rate_hz: u32,
    /// Exact linear-phase filter group delay in output (12 kHz) samples.
    group_delay_out_samples: f64,
}

impl DigitalCore {
    /// Build a digital-mode **core** from `source_rate_hz` Hz complex I/Q
    /// down to the 12 kHz output. `source_rate_hz` must be an integer
    /// multiple of 12 kHz of at least 4×.
    pub fn new(
        source_rate_hz: u32,
        source_center_hz: f64,
        audio: AudioConfig,
        mode_label: &'static str,
    ) -> Self {
        let out_rate = audio.rate_hz;
        let use_two_stage = source_rate_hz >= INTERMEDIATE_RATE_HZ * 2
            && source_rate_hz.is_multiple_of(INTERMEDIATE_RATE_HZ)
            && INTERMEDIATE_RATE_HZ.is_multiple_of(out_rate);

        let (pre_re, pre_im, cs_re, cs_im, group_delay_out_samples) = if use_two_stage {
            let p = (source_rate_hz / INTERMEDIATE_RATE_HZ) as usize;
            let s = (INTERMEDIATE_RATE_HZ / out_rate) as usize;
            // Stage 2a: pass ±2.5 kHz flat, stopband >102 dB at ≥12 kHz Nyquist.
            let pre_taps = fir_taps(source_rate_hz, 9_500, KAISER_BETA);
            let pre_h = F32Fir::lowpass_hz(pre_taps, 7_250.0, source_rate_hz as f64, KAISER_BETA)
                .taps()
                .to_vec();
            // Stage 2b: brick-wall channel select at 24 kHz → 12 kHz.
            let cs_taps = fir_taps(INTERMEDIATE_RATE_HZ, DIGITAL_TRANSITION_HZ, KAISER_BETA);
            let cs_h = F32Fir::lowpass_hz(
                cs_taps,
                DIGITAL_CUTOFF_HZ,
                INTERMEDIATE_RATE_HZ as f64,
                KAISER_BETA,
            )
            .taps()
            .to_vec();
            let delay = (pre_h.len() - 1) as f64 / (2.0 * (p * s) as f64)
                + (cs_h.len() - 1) as f64 / (2.0 * s as f64);
            (
                Some(PolyphaseDecimator::new(&pre_h, p)),
                Some(PolyphaseDecimator::new(&pre_h, p)),
                PolyphaseDecimator::new(&cs_h, s),
                PolyphaseDecimator::new(&cs_h, s),
                delay,
            )
        } else {
            let m = (source_rate_hz / out_rate).max(1) as usize;
            let cs_taps = fir_taps(source_rate_hz, 600, KAISER_BETA);
            let cs_h = F32Fir::lowpass_hz(
                cs_taps,
                DIGITAL_CUTOFF_HZ,
                source_rate_hz as f64,
                KAISER_BETA,
            )
            .taps()
            .to_vec();
            let delay = (cs_h.len() - 1) as f64 / (2.0 * m as f64);
            (
                None,
                None,
                PolyphaseDecimator::new(&cs_h, m),
                PolyphaseDecimator::new(&cs_h, m),
                delay,
            )
        };

        // HL2 DDC inverted: real USB at (source_center_hz − f_audio).
        // Shifting by (source_center_hz − DIGITAL_MID_HZ) centres USB around DC.
        let nco_in = Nco::new(
            2.0 * consts::PI * (source_center_hz - DIGITAL_MID_HZ) / source_rate_hz as f64,
        );
        // Up-mix back to DIGITAL_MID_HZ at the output rate.
        let nco_out = Nco::new(2.0 * consts::PI * DIGITAL_MID_HZ / out_rate as f64);

        let total_decim = (source_rate_hz / out_rate).max(1) as f64;
        let group_delay_out_samples =
            group_delay_out_samples + BLANKER_DELAY_SAMPLES as f64 / total_decim;

        Self {
            blanker: ImpulseBlanker::new(),
            nco_in,
            pre_re,
            pre_im,
            cs_re,
            cs_im,
            nco_out,
            mode_label,
            source_rate_hz,
            group_delay_out_samples,
        }
    }

    /// Linear-phase filter + blanker group delay in output (12 kHz) samples.
    pub fn group_delay_samples(&self) -> f64 {
        self.group_delay_out_samples
    }
}

impl DemodCore for DigitalCore {
    fn process(&mut self, x: Complex<f32>) -> Option<f32> {
        let clean = self.blanker.process_sample(x);
        let post = self.nco_in.step(clean);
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

    fn retune(&mut self, source_center_hz: f64, _bandwidth_hz: u32) -> Result<(), DemodError> {
        self.blanker.reset();
        self.nco_in.set_step(
            2.0 * consts::PI * (source_center_hz - DIGITAL_MID_HZ) / self.source_rate_hz as f64,
        );
        Ok(())
    }

    fn kind(&self) -> &'static str {
        self.mode_label
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::Demodulator;
    use crate::receiver::demod::{IqBlock, RawSampleTap};
    use crate::receiver::sink::VecSink;

    /// A proper **analytic** complex tone (`e^(+j·2π·f·t)`).
    /// Under HL2 DDC inversion, real USB tone `+f_audio` sits at `-f_audio`,
    /// and real LSB image sits at `+f_audio`.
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

    /// Exact single-frequency DFT magnitude at `freq_hz` (no integer-bin
    /// scalloping loss).
    fn dft_mag_at(x: &[f32], freq_hz: f64, fs: f64) -> f64 {
        let w = 2.0 * std::f64::consts::PI * freq_hz / fs;
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (t, &v) in x.iter().enumerate() {
            let v = v as f64;
            re += v * (w * t as f64).cos();
            im -= v * (w * t as f64).sin();
        }
        (re * re + im * im).sqrt()
    }

    /// A [`RawSampleTap`] that appends every `f32` slice to an
    /// `Arc<Mutex<Vec<f32>>>`.
    #[derive(Debug)]
    struct VecF32Tap {
        sink: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
    }

    impl VecF32Tap {
        fn new(sink: std::sync::Arc<std::sync::Mutex<Vec<f32>>>) -> Self {
            Self { sink }
        }
    }

    impl RawSampleTap for VecF32Tap {
        fn append(&self, samples: &[f32]) {
            self.sink
                .lock()
                .expect("tap not poisoned")
                .extend_from_slice(samples);
        }
    }

    fn build(
        rate: u32,
        nco_hz: f64,
        label: &'static str,
        tap: Option<std::sync::Arc<dyn RawSampleTap>>,
    ) -> Box<dyn Demodulator> {
        let cfg = AudioConfig {
            rate_hz: 12_000,
            gain_db: 0.0,
        };
        DigitalCore::new(rate, nco_hz, cfg, label).demodulator(cfg, tap)
    }

    fn steady_amp(rate: u32, nco_hz: f64, f_in_complex: f64, expect_audio_hz: f64) -> f64 {
        let n = 65_536;
        let tap_sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::<f32>::new()));
        let tap = std::sync::Arc::new(VecF32Tap::new(tap_sink.clone()));
        let mut demod = build(rate, nco_hz, "ft8", Some(tap));
        let iq = complex_sine(rate, f_in_complex, n, 0.5);
        let mut vec_sink = VecSink::new();
        let _ = demod.demod(&iq, &mut vec_sink).expect("demod");
        demod.flush_audio(&mut vec_sink).ok();
        let audio: Vec<f32> = tap_sink.lock().expect("tap not poisoned").clone();
        // Skip filter onset transient (~600 output samples).
        let skip = 600.min(audio.len() / 2);
        let steady = &audio[skip..];
        dft_mag_at(steady, expect_audio_hz, 12_000.0)
    }

    #[test]
    fn ft8_demod_tone_produces_12k_audio() {
        let rate = 192_000u32;
        // Real-USB 1.5 kHz tone sits at −1.5 kHz in HL2's inverted complex baseband.
        let iq = complex_sine(rate, -1_500.0, 16384, 0.5);
        let mut demod = build(rate, 0.0, "ft8", None);
        assert_eq!(demod.audio_format().rate_hz, 12_000);
        let mut sink = VecSink::new();
        let _ = demod.demod(&iq, &mut sink).expect("demod ok");
        let samples = sink.samples().to_vec();
        let peak = samples.iter().map(|s| s.abs()).max().unwrap_or(0);
        assert!(peak > 30, "FT8 monitor audio too quiet: {peak}");
        assert_eq!(samples.len(), 1024, "got {} samples", samples.len());
    }

    /// Passband flatness across the ENTIRE 200–3400 Hz digital subband:
    /// previously the factor-of-2 LPF cutoff bug put −6 dB at 1500 Hz and
    /// crushed everything above 2 kHz.
    #[test]
    fn digital_passband_is_flat_from_200_to_3400_hz() {
        let rate = 192_000u32;
        let ref_amp = steady_amp(rate, 0.0, -1_500.0, 1_500.0);
        assert!(ref_amp > 1.0, "ref tone too weak: {ref_amp}");
        for f_usb in [200.0, 500.0, 1_000.0, 2_000.0, 2_500.0, 3_000.0, 3_400.0] {
            let amp = steady_amp(rate, 0.0, -f_usb, f_usb);
            let db = 20.0 * (amp / ref_amp).log10();
            assert!(
                db.abs() < 0.5,
                "USB {f_usb} Hz deviated by {db:+.2} dB from 1.5 kHz ref"
            );
        }
    }

    /// LSB image rejection must exceed 90 dB across the passband (was 0 dB!).
    #[test]
    fn digital_rejects_lsb_image_by_at_least_90_db() {
        let rate = 192_000u32;
        for f in [300.0, 1_000.0, 1_500.0, 2_500.0, 3_000.0] {
            let usb_amp = steady_amp(rate, 0.0, -f, f);
            let lsb_img = steady_amp(rate, 0.0, f, f);
            let rej_db = 20.0 * (usb_amp / lsb_img.max(1e-12)).log10();
            assert!(
                rej_db > 90.0,
                "f={f} Hz: USB {usb_amp:.3e} vs LSB image {lsb_img:.3e} → only {rej_db:.1} dB"
            );
        }
    }

    /// Out-of-passband rejection above 4 kHz must exceed 90 dB.
    #[test]
    fn ft8_js8_path_rejects_out_of_passband_signal_by_at_least_80_db() {
        let rate = 192_000u32;
        let in_amp = steady_amp(rate, 0.0, -1_300.0, 1_300.0);
        assert!(in_amp > 1.0, "in-band tone not audible: {in_amp:.3e}");
        for offset in [4_000.0, 5_000.0, 8_000.0] {
            let out_amp = steady_amp(rate, 0.0, -offset, offset.min(5_900.0));
            let rej_db = 20.0 * f64::log10(in_amp / out_amp.max(1e-12));
            assert!(
                rej_db > 90.0,
                "offset {offset} Hz: in-band(1.3 kHz) {in_amp:.2e} vs \
                 out-of-band {out_amp:.2e} → rejection only {rej_db:.1} dB"
            );
        }
    }

    /// Non-zero NCO offset: USB tone at `nco_hz − 1500` passes cleanly at 1.5 kHz
    /// while `nco_hz − 5000` (out-of-band) and `nco_hz + 1500` (LSB image) are rejected.
    #[test]
    fn ft8_path_passes_signal_at_nonzero_nco_offset() {
        let rate = 192_000u32;
        let nco_hz = -24_000.0;

        let in_amp = steady_amp(rate, nco_hz, nco_hz - 1_500.0, 1_500.0);
        let img_amp = steady_amp(rate, nco_hz, nco_hz + 1_500.0, 1_500.0);
        let out_amp = steady_amp(rate, nco_hz, nco_hz - 5_000.0, 5_000.0);
        let dc_amp = steady_amp(rate, 0.0, -1_500.0, 1_500.0);

        assert!(
            (20.0 * (in_amp / dc_amp).log10()).abs() < 0.5,
            "NCO offset changed gain: in {in_amp:.3e} vs dc {dc_amp:.3e}"
        );
        assert!(
            20.0 * (in_amp / img_amp.max(1e-12)).log10() > 90.0,
            "LSB image leaked at non-zero NCO: in {in_amp:.3e} vs img {img_amp:.3e}"
        );
        assert!(
            20.0 * (in_amp / out_amp.max(1e-12)).log10() > 90.0,
            "out-of-band leaked at non-zero NCO: in {in_amp:.3e} vs out {out_amp:.3e}"
        );
    }
}
