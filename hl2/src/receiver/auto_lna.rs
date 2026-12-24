//! Opt-in automatic AD9866 LNA gain controller.
//!
//! Keeps the HL2 front-end operating right below the ADC clip knee across
//! diurnal HF band-condition swings (quiet daytime vs. roaring evening 40/80 m
//! broadcast carriers):
//!
//! - **Fast attack** on RF ADC overload (`RadioStatus.adc_overload` or new
//!   `adc_overload_events`): immediately steps LNA gain down by `STEP_DOWN_DB`
//!   (4 dB) with a short cooldown (`DOWN_COOLDOWN_MS = 1_500` ms) so clipping
//!   intermodulation products disappear rapidly.
//! - **Slow recovery** when headroom is plentiful: only after `UP_HOLD_MS`
//!   (15 s) with zero overload events AND the smoothed wideband ADC peak
//!   staying below `UP_HEADROOM_DBFS` (−18 dBFS), steps LNA gain up gently by
//!   `STEP_UP_DB` (2 dB) every `UP_STEP_MS` (5 s), capped at `max_db` (default
//!   +36 dB, where the AD9866 noise figure has already bottomed out).
//!
//! Strictly `no_std` with zero heap allocations.

#[cfg(not(feature = "std"))]
use num_traits::Float as _;

use crate::protocol::data::SampleFormat;
use crate::protocol::status::RadioStatus;

/// Default lower LNA bound (AD9866 minimum is −12 dB).
pub const DEFAULT_MIN_LNA_DB: i8 = -12;
/// Default upper LNA bound (+36 dB: AD9866 MDS plateaus around +32…+36 dB
/// while IMD3 degrades steeply above +36 dB).
pub const DEFAULT_MAX_LNA_DB: i8 = 36;

const STEP_DOWN_DB: i8 = 4;
const STEP_UP_DB: i8 = 2;
const DOWN_COOLDOWN_MS: u64 = 1_500;
const UP_HOLD_MS: u64 = 15_000;
const UP_STEP_MS: u64 = 5_000;
/// Only raise LNA gain when the wideband ADC peak is comfortably below this
/// level (leaving ~16+ dB headroom for QRN and short peaks after a +2 dB step).
const UP_HEADROOM_DBFS: f32 = -18.0;

/// Compute the peak amplitude (dBFS) of an EP4 wideband sample block.
pub fn wideband_peak_dbfs(samples: &[i16], fmt: SampleFormat) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let full_scale: f32 = match fmt {
        SampleFormat::Sample12 => 2_048.0,
        SampleFormat::Sample16 => 32_768.0,
    };
    let mut peak: i32 = 0;
    for &s in samples {
        let a = (s as i32).abs();
        if a > peak {
            peak = a;
        }
    }
    if peak == 0 {
        return -120.0;
    }
    20.0 * (peak as f32 / full_scale).log10()
}

/// Stateful automatic LNA gain controller.
#[derive(Debug, Clone)]
pub struct AutoLna {
    min_db: i8,
    max_db: i8,
    last_overload_events: Option<u32>,
    last_overload_ms: u64,
    last_step_ms: u64,
    /// Peak-hold / slow-decay wideband ADC peak (dBFS).
    peak_dbfs: Option<f32>,
}

impl Default for AutoLna {
    fn default() -> Self {
        Self::new(DEFAULT_MIN_LNA_DB, DEFAULT_MAX_LNA_DB)
    }
}

impl AutoLna {
    pub fn new(min_db: i8, max_db: i8) -> Self {
        let lo = min_db.clamp(-12, 48);
        let hi = max_db.clamp(lo, 48);
        Self {
            min_db: lo,
            max_db: hi,
            last_overload_events: None,
            last_overload_ms: 0,
            last_step_ms: 0,
            peak_dbfs: None,
        }
    }

    /// Reset internal timers and peak tracker (e.g. on band change or manual
    /// LNA override).
    pub fn reset(&mut self, now_ms: u64, status: &RadioStatus) {
        self.last_overload_events = Some(status.adc_overload_events);
        self.last_overload_ms = now_ms;
        self.last_step_ms = now_ms;
        self.peak_dbfs = None;
    }

    /// Fold one EP4 wideband block's peak level (dBFS) into the fast-attack,
    /// slow-decay envelope tracker.
    pub fn observe_wideband_peak(&mut self, peak_dbfs: f32) {
        if !peak_dbfs.is_finite() {
            return;
        }
        self.peak_dbfs = Some(match self.peak_dbfs {
            Some(prev) if peak_dbfs > prev => peak_dbfs, // instant attack on peaks
            Some(prev) => prev + 0.10 * (peak_dbfs - prev),
            None => peak_dbfs,
        });
    }

    /// Evaluate the current radio status and wideband peak headroom at
    /// `now_ms`. Returns `Some(new_lna_db)` when the controller recommends
    /// changing the programmed LNA gain, or `None` when no change is needed.
    pub fn step(&mut self, now_ms: u64, current_lna_db: i8, status: &RadioStatus) -> Option<i8> {
        let overloaded = match self.last_overload_events {
            None => {
                self.last_overload_events = Some(status.adc_overload_events);
                self.last_overload_ms = now_ms;
                status.adc_overload
            }
            Some(prev) => {
                let new_ev = status.adc_overload_events != prev;
                self.last_overload_events = Some(status.adc_overload_events);
                new_ev || status.adc_overload
            }
        };

        if overloaded {
            self.last_overload_ms = now_ms;
            if now_ms.saturating_sub(self.last_step_ms) >= DOWN_COOLDOWN_MS
                && current_lna_db > self.min_db
            {
                let next = current_lna_db.saturating_sub(STEP_DOWN_DB).max(self.min_db);
                self.last_step_ms = now_ms;
                // Reset peak estimate after gain change so recovery waits for fresh readings.
                self.peak_dbfs = None;
                return Some(next);
            }
            return None;
        }

        // Slow recovery only when overload-free for UP_HOLD_MS and wideband
        // headroom is confirmed below UP_HEADROOM_DBFS.
        if current_lna_db < self.max_db
            && now_ms.saturating_sub(self.last_overload_ms) >= UP_HOLD_MS
            && now_ms.saturating_sub(self.last_step_ms) >= UP_STEP_MS
        {
            if let Some(pk) = self.peak_dbfs {
                if pk < UP_HEADROOM_DBFS {
                    let next = current_lna_db.saturating_add(STEP_UP_DB).min(self.max_db);
                    self.last_step_ms = now_ms;
                    self.peak_dbfs = None;
                    return Some(next);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_attack_on_adc_overload_and_slow_recovery_when_quiet() {
        let mut ctrl = AutoLna::default();
        let mut lna = 20i8;
        let mut st = RadioStatus::default();

        // Prime at t=0.
        assert_eq!(ctrl.step(0, lna, &st), None);

        // Overload at t=2000 -> steps down by 4 dB immediately.
        st.adc_overload_events = 1;
        st.adc_overload = true;
        let next = ctrl.step(2_000, lna, &st).expect("should step down");
        assert_eq!(next, 16);
        lna = next;

        // Another overload within cooldown (t=2500) -> suppressed.
        st.adc_overload_events = 2;
        assert_eq!(ctrl.step(2_500, lna, &st), None);

        // Clear overload; feed quiet wideband peaks (-30 dBFS).
        st.adc_overload = false;
        ctrl.observe_wideband_peak(-30.0);

        // Before UP_HOLD_MS (15s after last overload at 2500 -> 17500) -> no step up.
        assert_eq!(ctrl.step(10_000, lna, &st), None);
        assert_eq!(ctrl.step(17_000, lna, &st), None);

        // After 15s overload-free with -30 dBFS peak -> steps up by +2 dB.
        ctrl.observe_wideband_peak(-30.0);
        let next = ctrl.step(18_000, lna, &st).expect("should step up");
        assert_eq!(next, 18);
        lna = next;

        // If wideband peak is hot (-10 dBFS, <18 dB headroom), do NOT raise LNA.
        ctrl.observe_wideband_peak(-10.0);
        assert_eq!(ctrl.step(25_000, lna, &st), None);
    }

    #[test]
    fn wideband_peak_dbfs_matches_sample_format() {
        let s12 = [0i16, 1024, -512]; // 1024 / 2048 = -6.02 dBFS
        let db12 = wideband_peak_dbfs(&s12, SampleFormat::Sample12);
        assert!((db12 - (-6.02)).abs() < 0.1, "db12={db12}");

        let s16 = [0i16, 16_384, -8192]; // 16384 / 32768 = -6.02 dBFS
        let db16 = wideband_peak_dbfs(&s16, SampleFormat::Sample16);
        assert!((db16 - (-6.02)).abs() < 0.1, "db16={db16}");
    }
}
