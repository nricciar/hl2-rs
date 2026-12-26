//! Pre-filter wideband complex impulse noise blanker (QRN / power-line arc
//! suppression).
//!
//! Lightning static crashes, electric-fence pulses, and switching-supply arcs
//! are extremely short (tens of microseconds — typically 1–12 samples at
//! 96–384 kHz) before narrowband channel filtering, yet after a 3 kHz FIR
//! decimator they ring out over 10–30 ms and wipe out multiple FT8/FT4/JS8/CW
//! symbols.
//!
//! [`ImpulseBlanker`] runs at the full DDC baseband rate *before* decimation:
//!
//! 1. **Outlier-immune scale tracking**: a Robbins-Monro multiplicative quantile
//!    estimator tracks the ~75th percentile of `|z[n]|` in O(1) time with zero
//!    sorting or heap allocation, so huge spikes cannot pull the threshold up.
//! 2. **Duration-gated lookahead (`LOOKAHEAD = 20` samples)**: samples pass
//!    through a tiny fixed circular delay line. Whenever `|z|` exceeds
//!    `THRESH_MULT * scale`, we measure the burst length:
//!    - If the burst returns below threshold within `MAX_IMPULSE_LEN = 12`
//!      samples (≤ 62 µs @ 192 kHz, ≤ 125 µs @ 96 kHz), the spike samples (plus
//!      1-sample shoulders) are smoothly replaced by linear complex interpolation
//!      between the clean pre-spike and post-spike samples — eliminating the
//!      impulse before the channel FIR can ring.
//!    - If the burst persists longer than `MAX_IMPULSE_LEN` samples (a strong
//!      pulsed CW station, SSB syllable, or AM carrier), the blanker passes all
//!      samples through **untouched** and fast-adapts `scale` upward so real
//!      signals are never distorted.
//!
//! Strictly `no_std` with zero heap allocations.

use num_complex::Complex;
#[cfg(not(feature = "std"))]
use num_traits::Float as _;

/// Maximum consecutive samples above threshold treated as an impulse rather
/// than a real narrowband signal (CW dit at 60 WPM is 20 ms = 1,920–7,680
/// samples; lightning / ignition arcs are 1–10 samples).
const MAX_IMPULSE_LEN: usize = 12;

/// Ring length: 1 pre-shoulder + `MAX_IMPULSE_LEN` + 1 post-shoulder + 2 margin.
const RING_LEN: usize = 16;

/// Delay introduced by the blanker in input complex samples.
pub const BLANKER_DELAY_SAMPLES: usize = MAX_IMPULSE_LEN + 2;

/// Impulse trigger ratio relative to the tracked ~75th-percentile magnitude.
/// For complex Gaussian noise (Rayleigh magnitude, Q75 ≈ 1.665·σ),
/// `6.0 * Q75 ≈ 10.0·σ`, giving a false-trigger rate < 10⁻¹⁰.
const THRESH_MULT: f32 = 6.0;

/// Fast-startup warmup samples before blanking activates, allowing `scale` to
/// settle to the band noise floor.
const WARMUP_SAMPLES: u32 = 256;

/// Pre-filter wideband complex impulse noise blanker.
#[derive(Debug, Clone)]
pub struct ImpulseBlanker {
    ring: [Complex<f32>; RING_LEN],
    /// Index of the oldest sample (next to be emitted).
    head: usize,
    /// Number of samples currently buffered (`0..=BLANKER_DELAY_SAMPLES`).
    filled: usize,
    /// Running ~75th-percentile magnitude estimate of `|z|`.
    scale: f32,
    /// Consecutive samples currently above threshold at the input end.
    run_len: usize,
    /// Total samples seen (for warmup).
    seen: u32,
    /// Diagnostic count of blanked impulses.
    blanked_impulses: u64,
    /// Diagnostic count of blanked samples.
    blanked_samples: u64,
}

impl Default for ImpulseBlanker {
    fn default() -> Self {
        Self::new()
    }
}

impl ImpulseBlanker {
    pub fn new() -> Self {
        Self {
            ring: [Complex::new(0.0, 0.0); RING_LEN],
            head: 0,
            filled: 0,
            scale: 0.0,
            run_len: 0,
            seen: 0,
            blanked_impulses: 0,
            blanked_samples: 0,
        }
    }

    /// Clear delay line and scale state (call on retune / stream discontinuity).
    pub fn reset(&mut self) {
        self.ring = [Complex::new(0.0, 0.0); RING_LEN];
        self.head = 0;
        self.filled = 0;
        self.scale = 0.0;
        self.run_len = 0;
        self.seen = 0;
    }

    /// Group delay introduced by the lookahead line, in input samples.
    #[inline]
    pub const fn delay_samples(&self) -> usize {
        BLANKER_DELAY_SAMPLES
    }

    /// Total number of discrete impulse bursts suppressed since creation.
    #[inline]
    pub fn blanked_impulses(&self) -> u64 {
        self.blanked_impulses
    }

    /// Total number of individual complex samples interpolated since creation.
    #[inline]
    pub fn blanked_samples(&self) -> u64 {
        self.blanked_samples
    }

    /// Process one complex sample, returning the delayed (and possibly
    /// impulse-repaired) sample.
    #[inline]
    pub fn process_sample(&mut self, z: Complex<f32>) -> Complex<f32> {
        let mag = (z.re * z.re + z.im * z.im).sqrt();
        self.seen = self.seen.saturating_add(1);

        // Initialize or update the ~75th-percentile magnitude tracker.
        // Using multiplicative up/down steps (3:1 ratio => converges to Q75):
        //   P(mag > scale) * step_up == P(mag <= scale) * step_down
        //   0.25 * (3*eta) == 0.75 * eta.
        if self.scale <= 1e-12 {
            if mag > 1e-12 {
                self.scale = mag;
            }
        } else {
            let eta = if self.seen < WARMUP_SAMPLES {
                0.02
            } else {
                0.0015
            };
            if mag > self.scale {
                // Only adapt slowly during an active short spike so a 1000x
                // arc does not drag `scale` up.
                if self.run_len == 0 || self.run_len > MAX_IMPULSE_LEN {
                    self.scale *= 1.0 + 3.0 * eta;
                }
            } else {
                self.scale *= 1.0 - eta;
            }
        }

        // Write `z` into the ring at the tail.
        let write_idx = (self.head + self.filled) & (RING_LEN - 1);
        self.ring[write_idx] = z;

        let thresh = self.scale * THRESH_MULT;
        let is_high = self.seen >= WARMUP_SAMPLES && thresh > 1e-11 && mag > thresh;

        if is_high {
            self.run_len = self.run_len.saturating_add(1);
            if self.run_len == MAX_IMPULSE_LEN + 1 {
                // Persistent strong signal (CW dit / SSB voice / carrier), NOT
                // an impulse: fast-adapt `scale` upward so we stop flagging it.
                self.scale = self.scale.max(mag * 0.5);
            }
        } else if self.run_len > 0 {
            if self.run_len <= MAX_IMPULSE_LEN && self.filled >= self.run_len + 1 {
                // Short impulse ended cleanly at `write_idx` (which holds the
                // first clean post-spike sample). Interpolate linearly across
                // the `run_len` spike samples between the pre-spike anchor and
                // this post-spike anchor.
                let span = self.run_len;
                let pre_idx = (write_idx + RING_LEN - span - 1) & (RING_LEN - 1);
                let pre = self.ring[pre_idx];
                let post = z;
                let inv = 1.0 / (span + 1) as f32;
                for k in 1..=span {
                    let t = k as f32 * inv;
                    let idx = (pre_idx + k) & (RING_LEN - 1);
                    self.ring[idx] = Complex::new(
                        pre.re + (post.re - pre.re) * t,
                        pre.im + (post.im - pre.im) * t,
                    );
                }
                self.blanked_impulses = self.blanked_impulses.saturating_add(1);
                self.blanked_samples = self.blanked_samples.saturating_add(span as u64);
            }
            self.run_len = 0;
        }

        if self.filled < BLANKER_DELAY_SAMPLES {
            self.filled += 1;
            Complex::new(0.0, 0.0)
        } else {
            let out = self.ring[self.head];
            self.head = (self.head + 1) & (RING_LEN - 1);
            out
        }
    }

    /// Process a slice of complex samples in place.
    pub fn process_in_place(&mut self, samples: &mut [Complex<f32>]) {
        for z in samples.iter_mut() {
            *z = self.process_sample(*z);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use core::f32::consts::TAU;

    fn lcg_noise(n: usize, sigma: f32, seed: u64) -> Vec<Complex<f32>> {
        let mut s = seed;
        let mut next_u = || -> f32 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Map to [-1, 1] and sum 3 uniforms (approx Gaussian, std = 1)
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        };
        (0..n)
            .map(|_| {
                let re = (next_u() + next_u() + next_u()) * sigma;
                let im = (next_u() + next_u() + next_u()) * sigma;
                Complex::new(re, im)
            })
            .collect()
    }

    #[test]
    fn suppresses_short_lightning_impulses_by_over_25_db() {
        let mut blk = ImpulseBlanker::new();
        let n = 4096;
        let clean = lcg_noise(n, 0.01, 0xA1B2_C3D4);
        let mut corrupted = clean.clone();

        // Inject 8 huge lightning spikes (50x noise, 1..6 samples wide).
        let spike_positions = [500, 900, 1400, 1900, 2400, 2900, 3400, 3800];
        for (idx, &pos) in spike_positions.iter().enumerate() {
            let width = (idx % 5) + 1;
            for w in 0..width {
                corrupted[pos + w] += Complex::new(0.8, -0.6);
            }
        }

        let mut out = corrupted.clone();
        blk.process_in_place(&mut out);

        assert_eq!(blk.blanked_impulses(), spike_positions.len() as u64);

        let d = blk.delay_samples();
        let err_before: f32 = (400..n - d)
            .map(|i| (corrupted[i] - clean[i]).norm_sqr())
            .sum();
        let err_after: f32 = (400..n - d)
            .map(|i| (out[i + d] - clean[i]).norm_sqr())
            .sum();
        let reduction_db = 10.0 * (err_before / err_after.max(1e-12)).log10();
        assert!(
            reduction_db > 25.0,
            "expected >25 dB impulse suppression, got {reduction_db:.1} dB"
        );
    }

    #[test]
    fn does_not_distort_pulsed_cw_carrier() {
        // A strong +40 dB CW dit (2000 samples = ~10 ms at 192 kHz) after
        // silence must pass through completely untouched (0 samples blanked).
        let mut blk = ImpulseBlanker::new();
        let n = 6000;
        let mut iq = lcg_noise(n, 0.001, 0x1234_5678);
        for (i, z) in iq.iter_mut().enumerate().take(4000).skip(2000) {
            let ph = TAU * 1200.0 * i as f32 / 192_000.0;
            *z += Complex::new(ph.cos(), ph.sin()) * 0.5;
        }
        let orig = iq.clone();
        blk.process_in_place(&mut iq);

        assert_eq!(
            blk.blanked_impulses(),
            0,
            "pulsed CW carrier must never be falsely blanked"
        );
        let d = blk.delay_samples();
        for i in 0..n - d {
            let diff = (iq[i + d] - orig[i]).norm();
            assert!(diff < 1e-6, "sample {i} altered by {diff}");
        }
    }

    #[test]
    fn clean_gaussian_noise_has_zero_false_triggers() {
        let mut blk = ImpulseBlanker::new();
        let mut iq = lcg_noise(20_000, 0.02, 0xDEAD_BEEF);
        blk.process_in_place(&mut iq);
        assert_eq!(blk.blanked_impulses(), 0);
    }
}
