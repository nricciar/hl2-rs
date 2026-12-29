//! Receiver front-end: real USB audio (48 kHz or 12 kHz) → 3 kHz complex baseband.
//!
//! Matches SPEEDBIRD VARA HF Specification §PHY "Receiver guidance" & §Ctrl
//! "Detection":
//! - Mix real input by `exp(-j 2π · 1500 · n / Fs)` (−1500 Hz).
//! - Decimate to 3 000 Hz complex with Kaiser-windowed low-pass FIR filters.
//! - Scale by 2 and multiply by `(-1)^m`.
//!
//! In the resulting 3 kHz complex stream, an input audio tone at `f` Hz appears
//! at complex frequency `f mod 3000` Hz, so bin `k` of an `N`-point FFT maps
//! directly to audio frequency `k * 3000 / N` Hz (e.g., 1500 Hz sits at bin `N/2`).

use std::f64::consts::PI;

use num_complex::Complex32;

/// Modified Bessel function of the first kind, order 0 (`I0(x)`), for Kaiser windows.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x = 0.5 * x;
    for k in 1..=30 {
        let ratio = half_x / (k as f64);
        term *= ratio * ratio;
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }
    sum
}

/// Design a real linear-phase Kaiser-windowed low-pass FIR filter.
///
/// `num_taps` should be odd, `cutoff_norm = fc / fs` (in `(0, 0.5)`).
pub fn kaiser_lowpass(num_taps: usize, cutoff_norm: f64, beta: f64) -> Vec<f32> {
    let mid = (num_taps - 1) as f64 / 2.0;
    let i0_beta = bessel_i0(beta);
    let mut taps = Vec::with_capacity(num_taps);
    let mut sum = 0.0_f64;
    for i in 0..num_taps {
        let n = (i as f64) - mid;
        let sinc = if n.abs() < 1e-12 {
            2.0 * cutoff_norm
        } else {
            (2.0 * PI * cutoff_norm * n).sin() / (PI * n)
        };
        let r = n / mid;
        let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0_beta;
        let v = sinc * w;
        taps.push(v);
        sum += v;
    }
    taps.into_iter().map(|v| (v / sum) as f32).collect()
}

/// Streaming complex decimating FIR stage (decimation factor `D`).
#[derive(Debug, Clone)]
struct ComplexDecimator {
    taps: Vec<f32>,
    buf: Vec<Complex32>,
    pos: usize,
    phase: usize,
    factor: usize,
}

impl ComplexDecimator {
    fn new(taps: Vec<f32>, factor: usize) -> Self {
        let len = taps.len();
        Self {
            taps,
            buf: vec![Complex32::new(0.0, 0.0); len],
            pos: 0,
            phase: 0,
            factor,
        }
    }

    #[inline]
    fn push(&mut self, x: Complex32) -> Option<Complex32> {
        let len = self.taps.len();
        self.buf[self.pos] = x;
        self.pos += 1;
        if self.pos == len {
            self.pos = 0;
        }
        self.phase += 1;
        if self.phase < self.factor {
            return None;
        }
        self.phase = 0;
        let mut re = 0.0_f32;
        let mut im = 0.0_f32;
        // Convolve: taps[0] multiplies newest sample (pos - 1), etc.
        let mut idx = self.pos;
        for &h in &self.taps {
            if idx == 0 {
                idx = len - 1;
            } else {
                idx -= 1;
            }
            let s = self.buf[idx];
            re += h * s.re;
            im += h * s.im;
        }
        Some(Complex32::new(re, im))
    }

    fn reset(&mut self) {
        self.buf.fill(Complex32::new(0.0, 0.0));
        self.pos = 0;
        self.phase = 0;
    }
}

/// Supported input audio sample rates for the VARA HF receiver front end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputRate {
    /// 48 000 Hz real USB audio (standard WAV / soundcard / TX modulator grid).
    Hz48000,
    /// 12 000 Hz real USB audio (`hl2-rs` `DigitalCore` / `FftChannelizer` output).
    Hz12000,
}

/// Streaming front-end converting real 48 kHz or 12 kHz USB audio to the
/// VARA HF 3 kHz complex baseband.
#[derive(Debug, Clone)]
pub struct VaraFrontend {
    rate: InputRate,
    mix_phase: usize,
    mix_period: usize,
    mix_lut: Vec<Complex32>,
    stage1: Option<ComplexDecimator>,
    stage2: ComplexDecimator,
    out_sign: f32,
}

impl VaraFrontend {
    /// Create a front-end for either 48 kHz (decimate 4× then 4×) or 12 kHz (decimate 4×).
    pub fn new(rate: InputRate) -> Self {
        let (mix_period, stage1) = match rate {
            InputRate::Hz48000 => {
                // 1500 / 48000 = 1/32 cycle per sample -> period 32
                let taps1 = kaiser_lowpass(33, 6_000.0 / 48_000.0, 5.65);
                (32, Some(ComplexDecimator::new(taps1, 4)))
            }
            InputRate::Hz12000 => {
                // 1500 / 12000 = 1/8 cycle per sample -> period 8
                (8, None)
            }
        };
        let mix_lut: Vec<Complex32> = (0..mix_period)
            .map(|n| {
                let angle = -2.0 * PI * (n as f64) / (mix_period as f64);
                Complex32::new(angle.cos() as f32, angle.sin() as f32)
            })
            .collect();
        // Stage 2: 12 kHz -> 3 kHz (cut-off 1520 Hz, 273 taps, β = 5.65, matching spec)
        let taps2 = kaiser_lowpass(273, 1_520.0 / 12_000.0, 5.65);
        let stage2 = ComplexDecimator::new(taps2, 4);

        Self {
            rate,
            mix_phase: 0,
            mix_period,
            mix_lut,
            stage1,
            stage2,
            out_sign: 1.0,
        }
    }

    pub const fn input_rate(&self) -> InputRate {
        self.rate
    }

    /// Group delay of the front-end in 3 kHz output samples.
    pub fn group_delay_3k(&self) -> usize {
        // Stage 2: 273 taps at 12 kHz -> delay 136 / 4 = 34 samples at 3 kHz.
        // Stage 1 (48 kHz): 33 taps at 48 kHz -> delay 16 / 16 = 1 sample at 3 kHz.
        match self.rate {
            InputRate::Hz48000 => 35,
            InputRate::Hz12000 => 34,
        }
    }

    pub fn reset(&mut self) {
        self.mix_phase = 0;
        if let Some(ref mut s1) = self.stage1 {
            s1.reset();
        }
        self.stage2.reset();
        self.out_sign = 1.0;
    }

    /// Process a chunk of real audio samples, appending 3 kHz complex output samples to `out`.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<Complex32>) {
        for &x in input {
            let mixed = self.mix_lut[self.mix_phase] * x;
            self.mix_phase += 1;
            if self.mix_phase == self.mix_period {
                self.mix_phase = 0;
            }
            let s12 = match self.stage1 {
                Some(ref mut s1) => match s1.push(mixed) {
                    Some(v) => v,
                    None => continue,
                },
                None => mixed,
            };
            if let Some(y) = self.stage2.push(s12) {
                // Scale by 2 (analytic signal restoration) and flip sign (-1)^m
                out.push(y * (2.0 * self.out_sign));
                self.out_sign = -self.out_sign;
            }
        }
    }

    /// Convenience helper: convert an entire audio buffer to 3 kHz complex baseband
    /// with trailing zero flush to compensate for filter group delay.
    pub fn convert_all(&mut self, input: &[f32]) -> Vec<Complex32> {
        let decim = match self.rate {
            InputRate::Hz48000 => 16,
            InputRate::Hz12000 => 4,
        };
        let gd = self.group_delay_3k();
        let mut out = Vec::with_capacity(input.len() / decim + gd + 4);
        self.process(input, &mut out);
        let pad = vec![0.0_f32; (gd + 2) * decim];
        self.process(&pad, &mut out);
        if out.len() > gd {
            out.drain(..gd);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustfft::FftPlanner;

    fn peak_bin_128(baseband: &[Complex32]) -> (usize, f32) {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(128);
        let mut buf: Vec<Complex32> = baseband[64..192].to_vec();
        fft.process(&mut buf);
        let mut best_k = 0;
        let mut best_p = 0.0_f32;
        for (k, c) in buf.iter().enumerate() {
            let p = c.norm_sqr();
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }
        (best_k, best_p.sqrt() / 128.0)
    }

    #[test]
    fn tone_bins_match_at_48k_and_12k() {
        // Test bins 32 (750 Hz), 64 (1500 Hz), and 96 (2250 Hz) on the 23.4375 Hz grid.
        for &(bin, freq_hz) in &[(32usize, 750.0_f64), (64, 1500.0), (96, 2250.0)] {
            // 48 kHz
            let sig48: Vec<f32> = (0..4096)
                .map(|n| (2.0 * PI * freq_hz * (n as f64) / 48_000.0).sin() as f32)
                .collect();
            let mut fe48 = VaraFrontend::new(InputRate::Hz48000);
            let bb48 = fe48.convert_all(&sig48);
            let (k48, amp48) = peak_bin_128(&bb48);
            assert_eq!(k48, bin, "48kHz tone {freq_hz} Hz");
            assert!((amp48 - 1.0).abs() < 0.05, "48kHz amp {amp48}");

            // 12 kHz
            let sig12: Vec<f32> = (0..1024)
                .map(|n| (2.0 * PI * freq_hz * (n as f64) / 12_000.0).sin() as f32)
                .collect();
            let mut fe12 = VaraFrontend::new(InputRate::Hz12000);
            let bb12 = fe12.convert_all(&sig12);
            let (k12, amp12) = peak_bin_128(&bb12);
            assert_eq!(k12, bin, "12kHz tone {freq_hz} Hz");
            assert!((amp12 - 1.0).abs() < 0.05, "12kHz amp {amp12}");
        }
    }
}
