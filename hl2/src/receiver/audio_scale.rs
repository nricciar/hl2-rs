//! Per-decode-window peak normalisation for the digital-mode decoders
//! (FT8, JS8).
//!
//! WSJT-X and js8call were tuned against "green" audio levels — the
//! operator guidance is "keep the signal in the green, just under the
//! red mark" (i.e. a peak in the top of the safe band, roughly
//! −1…−6 dBFS). Most of the decoders' ratio-based machinery
//! (percentile-normalised sync scores, relative baseline fits, LLR
//! mean/std) is invariant to a uniform scale, but a number of
//! **absolute** gates were calibrated for that input level: JS8's
//! `sync < 2.0` hard gate ([`super::js8::decode`]) and mfsk-core's
//! fixed-point auto-shift headroom cap are two that bite at very low
//! input level.
//!
//! The HL2 EP6 baseband produces a very quiet natural-units stream
//! (in-band voice/RMS is typically ~1e-5, ≈ −100 dBFS relative to
//! full-scale), far below the reference decoders' assumed operating
//! point. Without normalisation the decoders see signals near the
//! floor of their assumptions: absolute gates that were "just under
//! threshold on a quiet signal" are now "deeply under threshold", and
//! the marginal-SNR regime the reference was tuned for shifts down.
//!
//! This module rescales **every decode window** to [`PEAK_TARGET`]
//! (the top of the green band) in a single pass, off the demod hot
//! loop, before the decoders consume it. It is *not* an AGC — there is
//! no running state, no attack/release coupling to the monitor-audio
//! path, and no feedback from block to block. One `f32` scan + one
//! multiply pass is the whole price; that is a tiny fraction of any
//! decode it precedes (FFT + sync + FEC).
//!
//! The SSB voice path's own AGC (`demod::normalize_to_i16_with_agc`)
//! is a separate concern for human listening (RMS-targeted, with
//! asymmetric attack/release to minimise pumping on voice gaps) and is
//! untouched by this module.

/// The "green, just under red" level every reference decoder is tuned
/// against, as a fraction of full-scale (1.0 = 0 dBFS). 0.85 ≈
/// −1.4 dBFS, i.e. the upper boundary of the green zone in WSJT-X's
/// level meter and the "just under red" mark in the operator guidance.
///
/// Any value in [0.5, 0.95] is defensible; 0.85 maximises signal level
/// (hence SNR in the decoders) while leaving visible headroom in the
/// meter the operator is told to watch.
pub const PEAK_TARGET: f32 = 0.85;

/// A practical silence floor. Windows whose absolute peak is below
/// this are treated as silence and left untouched: the decoders see a
/// numerically-zero window either way, and amplifying a residue-only
/// window (e.g. `peak = 1e-30`) by an enormous factor produces
/// sub-normals in the fixed-point back-ends the decoders exercise.
const PEAK_FLOOR: f32 = 1e-9;

/// Scan `window` for its absolute peak and, if the peak is at or above
/// [`PEAK_FLOOR`], rescale the whole window to [`PEAK_TARGET`] in
/// place.
///
/// Returns the linear gain that was applied:
///
/// * `0.0` — the window was silent (peak < `PEAKFLOOR`) and was left
///   untouched; treat as "no signal, no adjustment".
/// * `PEAK_TARGET / peak` — otherwise. This was multiplied uniformly
///   into every sample, so the resulting window is exactly
///   [`PEAK_TARGET`] at its peak and unchanged in shape / relative
///   amplitudes / noise floor (up to the reference decoders' ratios).
///
/// The operation is **idempotent only up to the floor**: calling it
/// again on an already normalised window is a no-op (peak =
/// `PEAK_TARGET`, `g = 1`). Calling it on a *louder-than-target* input
/// (peak > `PEAK_TARGET`) brings it down to target — the reference
/// decoders do not like over-full input either (mfsk-core's
/// fixed-point auto-shift caps at +8 bits).
pub fn peak_normalize(window: &mut [f32]) -> f32 {
    if window.is_empty() {
        return 0.0;
    }
    let mut peak: f32 = 0.0;
    for v in window.iter() {
        let a = v.abs();
        if a > peak {
            peak = a;
        }
    }
    if peak < PEAK_FLOOR {
        return 0.0;
    }
    let g = PEAK_TARGET / peak;
    for v in window.iter_mut() {
        *v *= g;
    }
    g
}

/// Target for the 98th-percentile sample magnitude in [`robust_normalize`].
///
/// For Gaussian band noise (`p98 ≈ 2.33 σ`), `0.35` places the RMS around
/// `0.15` (≈ −16.5 dBFS, matching WSJT-X's optimal mid-green meter) while
/// leaving `+6 dB` of completely linear headroom before [`SOFT_KNEE`].
pub const ROBUST_P98_TARGET: f32 = 0.35;

/// Above this scaled amplitude, [`robust_normalize`] smoothly soft-limits
/// residual QRN/impulse spikes toward [`SOFT_CEIL`] with a `tanh` knee.
/// All samples with `|x| <= SOFT_KNEE` undergo strictly linear scaling.
const SOFT_KNEE: f32 = 0.70;
const SOFT_CEIL: f32 = 0.95;

/// Impulse-resistant window normalisation for digital-mode decoders.
///
/// Unlike [`peak_normalize`], a single stray QRN/lightning spike cannot
/// collapse the gain of the entire 7.5–120 s decode window:
///
/// 1. Estimates the **98th percentile** of `|x|` from up to 4,096 evenly
///    spaced samples (O(1) time, immune to spikes affecting <2% of samples).
/// 2. Scales the window linearly so `p98` lands on [`ROBUST_P98_TARGET`].
/// 3. Smoothly `tanh`-limits any outlier samples exceeding [`SOFT_KNEE`] into
///    `[SOFT_KNEE, SOFT_CEIL]`, preventing `i16` overflow and harsh clipping
///    harmonics while keeping 100% of normal signal + noise strictly linear.
///
/// Returns the linear gain applied, or `0.0` if the window is silent.
pub fn robust_normalize(window: &mut [f32]) -> f32 {
    if window.is_empty() {
        return 0.0;
    }
    const MAX_PROBES: usize = 4096;
    let step = (window.len() / MAX_PROBES).max(1);
    let mut mags: Vec<f32> = window
        .iter()
        .step_by(step)
        .map(|v| {
            let a = v.abs();
            if a.is_finite() { a } else { 0.0 }
        })
        .collect();
    if mags.is_empty() {
        return 0.0;
    }
    let idx = ((mags.len() as f32 * 0.98) as usize).min(mags.len() - 1);
    let (_, &mut p98, _) = mags.select_nth_unstable_by(idx, f32::total_cmp);

    // Fall back to true peak if >98% of the window is silence (e.g. a very
    // short test burst inside a long silent buffer).
    let ref_level = if p98 >= PEAK_FLOOR {
        p98
    } else {
        let peak = window.iter().fold(
            0.0f32,
            |acc, v| if v.is_finite() { acc.max(v.abs()) } else { acc },
        );
        if peak < PEAK_FLOOR {
            return 0.0;
        }
        peak
    };

    let g = ROBUST_P98_TARGET / ref_level;
    let span = SOFT_CEIL - SOFT_KNEE;
    let inv_span = 1.0 / span;
    for v in window.iter_mut() {
        let s = if v.is_finite() { *v * g } else { 0.0 };
        let a = s.abs();
        *v = if a <= SOFT_KNEE {
            s
        } else {
            let limited = SOFT_KNEE + span * ((a - SOFT_KNEE) * inv_span).tanh();
            limited.copysign(s)
        };
    }
    g
}

/// Sample-clock-anchored rolling audio buffer for UTC-slotted digital modes
/// (FT8, FT4, WSPR, FST4, Q65).
///
/// Tracks the mapping between the monotonic output sample index and UTC epoch
/// time (smoothed against UDP/OS scheduling jitter and compensated for
/// upstream FIR/blanker group delay). Calling [`Self::snapshot_slot`] slices
/// `[slot_end_ms - window .. slot_end_ms]` to within a few milliseconds even if
/// the decode task wakes up hundreds of milliseconds late.
///
/// For offline/synthetic tests whose `slot_end_ms` is far from the wall-clock
/// anchor (e.g. `15_000`), [`Self::snapshot_slot`] falls back to the trailing
/// `window_len` samples.
#[derive(Debug)]
pub struct SlotClockRing {
    buf: Vec<f32>,
    cap: usize,
    sample_rate_hz: f64,
    total_samples: u64,
    group_delay_samples: f64,
    utc_origin_ms: Option<f64>,
}

impl SlotClockRing {
    pub fn new(cap: usize, sample_rate_hz: u32) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            cap,
            sample_rate_hz: sample_rate_hz as f64,
            total_samples: 0,
            group_delay_samples: 0.0,
            utc_origin_ms: None,
        }
    }

    /// Set the upstream demodulator + blanker group delay in output samples so
    /// the UTC timebase reflects true antenna arrival time.
    pub fn set_group_delay_samples(&mut self, delay_samples: f64) {
        self.group_delay_samples = delay_samples.max(0.0);
    }

    /// Number of samples currently retained in the rolling buffer.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Trailing `n` samples (or fewer if less buffered).
    pub fn trailing(&self, n: usize) -> Vec<f32> {
        let start = self.buf.len().saturating_sub(n);
        self.buf[start..].to_vec()
    }

    /// Append samples arriving at the current wall-clock UTC time.
    pub fn push(&mut self, samples: &[f32]) {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        self.push_at_utc_ms(samples, now_ms);
    }

    /// Append samples whose final sample arrived at `end_utc_ms` (epoch ms).
    pub fn push_at_utc_ms(&mut self, samples: &[f32], end_utc_ms: f64) {
        if samples.is_empty() {
            return;
        }
        self.buf.extend_from_slice(samples);
        self.total_samples = self.total_samples.saturating_add(samples.len() as u64);
        if self.buf.len() > self.cap {
            let drop = self.buf.len() - self.cap;
            self.buf.drain(..drop);
        }
        if end_utc_ms > 0.0 {
            let effective_samples = (self.total_samples as f64 - self.group_delay_samples).max(0.0);
            let est_origin = end_utc_ms - effective_samples * 1000.0 / self.sample_rate_hz;
            self.utc_origin_ms = Some(match self.utc_origin_ms {
                Some(prev) if (est_origin - prev).abs() <= 500.0 => {
                    prev + 0.05 * (est_origin - prev)
                }
                _ => est_origin,
            });
        }
    }

    /// Slice `window_len` samples ending at `slot_end_ms` using the anchored
    /// sample clock when `slot_end_ms` falls within the buffered UTC span, or
    /// the trailing `window_len` samples otherwise (offline/synthetic callers).
    pub fn snapshot_slot(&self, slot_end_ms: u64, window_len: usize) -> Option<Vec<f32>> {
        if self.buf.len() < window_len {
            return None;
        }
        if let Some(origin) = self.utc_origin_ms {
            let end_sample_f = (slot_end_ms as f64 - origin) * (self.sample_rate_hz / 1000.0);
            let buf_start = self.total_samples - self.buf.len() as u64;
            let min_end = (buf_start + window_len as u64) as f64;
            let max_end = self.total_samples as f64 + self.sample_rate_hz * 0.5;
            if end_sample_f >= min_end && end_sample_f <= max_end {
                let end_abs = (end_sample_f.round() as u64).min(self.total_samples);
                let end_rel = (end_abs - buf_start) as usize;
                if end_rel >= window_len {
                    return Some(self.buf[end_rel - window_len..end_rel].to_vec());
                }
            }
        }
        let start = self.buf.len() - window_len;
        Some(self.buf[start..].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_window_is_silence() {
        let mut w: Vec<f32> = Vec::new();
        let g = peak_normalize(&mut w);
        assert_eq!(g, 0.0);
    }

    #[test]
    fn silence_is_left_alone() {
        let mut w = vec![0.0f32; 1024];
        let g = peak_normalize(&mut w);
        assert_eq!(g, 0.0);
        assert!(w.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn sub_floor_residue_is_left_alone() {
        let mut w = vec![1e-12f32; 1024];
        let g = peak_normalize(&mut w);
        assert_eq!(g, 0.0);
        assert!(w.iter().all(|&v| v == 1e-12f32));
    }

    #[test]
    fn quiet_signal_is_brought_to_target() {
        let mut w = vec![1e-5f32, -1e-5, 5e-6, -5e-6];
        let g = peak_normalize(&mut w);
        assert!((g - PEAK_TARGET / 1e-5).abs() < 1e-7, "g={g}");
        let mut peak: f32 = 0.0;
        for v in w.iter() {
            let a = v.abs();
            if a > peak {
                peak = a;
            }
        }
        assert!((peak - PEAK_TARGET).abs() < 1e-6, "peak={peak}");
        // Shape preserved: the ratio of max to a smaller sample is the
        // same as the input ratio (1e-5 : 5e-6 = 2:1 → 0.85 : 0.425).
        assert!((w[0].abs() / w[2].abs() - 2.0).abs() < 1e-3);
    }

    #[test]
    fn loud_signal_is_brought_down_to_target() {
        let mut w = vec![2.0f32, -2.0, 1.5, -1.5];
        let g = peak_normalize(&mut w);
        assert!((g - PEAK_TARGET / 2.0).abs() < 1e-6, "g={g}");
        assert!((w[0].abs() - PEAK_TARGET).abs() < 1e-6);
    }

    #[test]
    fn already_at_target_is_a_noop() {
        let mut w = vec![0.85f32, -0.85, 0.4, -0.4];
        let g = peak_normalize(&mut w);
        assert!((g - 1.0).abs() < 1e-6, "g={g}");
        assert!((w[0].abs() - PEAK_TARGET).abs() < 1e-6);
    }

    /// Normalising a known sine at amplitude `A` produces a window at
    /// peak `PEAK_TARGET` regardless of `A` (as long as `A` clears the
    /// silence floor). This is the property the decoders depend on:
    /// absolute gating thresholds see the same input level every time.
    #[test]
    fn sine_at_any_amplitude_landson_target() {
        for a in [1e-4f32, 1e-3, 1e-2, 0.1, 0.5, 1.0, 3.0] {
            let n = 12_000; // 1 s at 12 kHz
            let mut w = (0..n)
                .map(|i| a * (2.0 * std::f32::consts::PI * 1_500.0 * i as f32 / n as f32).sin())
                .collect::<Vec<_>>();
            let _ = peak_normalize(&mut w);
            let mut peak: f32 = 0.0;
            for v in w.iter() {
                let x = v.abs();
                if x > peak {
                    peak = x;
                }
            }
            assert!((peak - PEAK_TARGET).abs() < 1e-3, "a={a} peak={peak}");
        }
    }

    #[test]
    fn robust_normalize_ignores_massive_qrn_spike_and_soft_limits_it() {
        let n = 12_000;
        let base: Vec<f32> = (0..n)
            .map(|i| 1e-4 * (2.0 * std::f32::consts::PI * 1_500.0 * i as f32 / n as f32).sin())
            .collect();

        let mut clean = base.clone();
        let g_clean = robust_normalize(&mut clean);

        let mut spiked = base;
        // Inject 10 huge lightning spikes (100x the signal amplitude).
        for k in 0..10 {
            spiked[1000 + k * 900] = 0.01 * if k % 2 == 0 { 1.0 } else { -1.0 };
        }
        let g_spiked = robust_normalize(&mut spiked);

        assert!(
            (g_spiked - g_clean).abs() / g_clean < 0.05,
            "QRN spikes collapsed gain: g_clean={g_clean}, g_spiked={g_spiked}"
        );
        // Spikes are smoothly soft-limited below SOFT_CEIL (never wrap i16).
        let max_abs = spiked.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        assert!(max_abs <= SOFT_CEIL + 1e-5, "max_abs={max_abs}");
        assert!(max_abs > SOFT_KNEE, "spike should enter soft-limit knee");
        // Non-spike signal samples stayed strictly identical (<1% diff).
        assert!((spiked[500] - clean[500]).abs() < 0.01);
    }

    #[test]
    fn slot_clock_ring_slices_exact_utc_window_despite_late_wakeup() {
        let fs = 12_000u32;
        let window_len = 180_000usize; // 15 s
        let mut ring = SlotClockRing::new(20 * fs as usize, fs);
        let base_utc = 1_700_000_010_000u64; // arbitrary slot start
        let slot_end = base_utc + 15_000;

        // Feed 15.8 s of uniquely-indexed samples in 100 ms blocks (so 800 ms
        // of the NEXT slot has already arrived before snapshot_slot fires).
        let chunk = 1_200usize; // 100 ms
        for c in 0..158usize {
            let block: Vec<f32> = (0..chunk).map(|i| (c * chunk + i) as f32).collect();
            let end_ms = base_utc as f64 + (c + 1) as f64 * 100.0;
            ring.push_at_utc_ms(&block, end_ms);
        }

        let snap = ring
            .snapshot_slot(slot_end, window_len)
            .expect("full slot buffered");
        assert_eq!(snap.len(), window_len);
        // First sample must be sample #0 (slot start), NOT sample #9600 (+800 ms)!
        assert!(
            (snap[0] - 0.0).abs() <= 2.0,
            "expected sample ~0, got {}",
            snap[0]
        );
        assert!(
            (snap[window_len - 1] - (window_len - 1) as f32).abs() <= 2.0,
            "expected sample ~{}, got {}",
            window_len - 1,
            snap[window_len - 1]
        );
    }
}
