//! Narrowband taps out of one shared FFT.
//!
//! Every station the RTTY/PSK skimmer reads needs its own narrow, decimated
//! stream. Mixing and filtering the full-rate baseband once per station would
//! make the cost grow with the band's activity, so the wide part is done once:
//! an overlap-save forward FFT with 46.875 Hz bins at every DDC rate. A
//! station's stream is then 32 of those bins, times a filter, through a
//! 32-point inverse FFT: 1500 Hz complex, exactly the linear convolution (the
//! same scheme as [`crate::receiver::channelizer`], which is fixed at 12 kHz
//! audio).
//!
//! The last few seconds of spectra are kept, for the bins that can matter. A
//! station is only noticed once it has been sending for a while, and a contest
//! exchange lasts a few seconds in all, so a new track first replays what the
//! band already heard.

use std::sync::Arc;

use num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::receiver::demod::dsp::{F32Fir, Nco};

type C32 = Complex<f32>;

/// Sample rate of a tap (Hz).
pub const TAP_RATE: f64 = 1_500.0;
/// Samples a tap yields per frame.
pub const HOP_OUT: usize = N_OUT / 2;
/// Milliseconds per frame (10.67).
pub const FRAME_MS: f64 = HOP_OUT as f64 / TAP_RATE * 1000.0;
/// Inverse-FFT length per tap.
const N_OUT: usize = 32;
const BIN_HZ: f64 = TAP_RATE / N_OUT as f64;
/// Filter length, in output samples: the most a 50 % overlap allows.
const PROTO_TAPS: usize = HOP_OUT + 1;
/// Filter cut-off (−6 dB). Wide enough for a 75-baud, 170 Hz RTTY pair or
/// PSK125, and gone by the 750 Hz the 1500 Hz rate folds at. Neighbours inside
/// it are the demodulator's own filter's job.
const CUTOFF_HZ: f64 = 400.0;
const PROTO_BETA: f64 = 8.0;
/// Seconds of spectra kept for replay.
const HISTORY_S: f64 = 2.7;
const HISTORY: usize = (HISTORY_S * 1000.0 / FRAME_MS) as usize;

/// The shared forward transform and its recent past.
pub struct Bank {
    n_fft: usize,
    hop_in: usize,
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
    /// The filter's response over the 32 bins, DC first.
    proto: Vec<C32>,
    inbuf: Vec<C32>,
    read_pos: usize,
    fft_buf: Vec<C32>,
    scratch: Vec<C32>,
    /// Where each transform bin sits in a history row, or `u32::MAX`.
    slot: Vec<u32>,
    kept: Vec<u32>,
    /// Ring of [`HISTORY`] rows of the kept bins.
    hist: Vec<C32>,
    /// Frames transformed so far; the next frame's index.
    head: u64,
}

/// One station's place in the bank.
pub struct Tap {
    k0: i64,
    fine: Nco,
}

impl Tap {
    /// A tap centred `off_hz` from the NCO.
    pub fn new(off_hz: f64) -> Self {
        let k0 = (off_hz / BIN_HZ).round();
        Tap {
            k0: k0 as i64,
            fine: Nco::new(std::f64::consts::TAU * (off_hz - k0 * BIN_HZ) / TAP_RATE),
        }
    }
}

impl Bank {
    /// A bank for baseband at `rate` Hz (a multiple of 1500 Hz) whose taps
    /// will be centred where `wanted(offset_hz)` holds.
    pub fn new(rate: f64, wanted: impl Fn(f64) -> bool) -> Self {
        let decim = (rate / TAP_RATE).round().max(1.0) as usize;
        let n_fft = N_OUT * decim;
        let mut planner = FftPlanner::<f32>::new();
        let lp = F32Fir::lowpass_hz(PROTO_TAPS, CUTOFF_HZ, TAP_RATE, PROTO_BETA);
        let mut proto = vec![C32::default(); N_OUT];
        for (p, &h) in proto.iter_mut().zip(lp.taps()) {
            *p = C32::new(h / n_fft as f32, 0.0);
        }
        planner.plan_fft_forward(N_OUT).process(&mut proto);

        // A tap reaches half its width either side of its centre bin.
        let half = N_OUT as i64 / 2;
        let n = n_fft as i64;
        let mut keep = vec![false; n_fft];
        for k in -n / 2..n / 2 {
            if wanted(k as f64 * BIN_HZ) {
                for d in -half - 1..=half + 1 {
                    keep[(k + d).rem_euclid(n) as usize] = true;
                }
            }
        }
        let kept: Vec<u32> = (0..n_fft as u32).filter(|&k| keep[k as usize]).collect();
        let mut slot = vec![u32::MAX; n_fft];
        for (i, &k) in kept.iter().enumerate() {
            slot[k as usize] = i as u32;
        }
        Bank {
            n_fft,
            hop_in: n_fft / 2,
            fwd: planner.plan_fft_forward(n_fft),
            inv: planner.plan_fft_inverse(N_OUT),
            proto,
            // Half a transform of silence, so the first hop comes out at once.
            inbuf: vec![C32::default(); n_fft / 2],
            read_pos: 0,
            fft_buf: vec![C32::default(); n_fft],
            scratch: vec![C32::default(); N_OUT],
            hist: vec![C32::default(); kept.len() * HISTORY],
            slot,
            kept,
            head: 0,
        }
    }

    /// Transform a block of baseband (true orientation) into the history.
    pub fn push(&mut self, iq: &[C32]) {
        self.inbuf.extend_from_slice(iq);
        while self.read_pos + self.n_fft <= self.inbuf.len() {
            self.fft_buf
                .copy_from_slice(&self.inbuf[self.read_pos..self.read_pos + self.n_fft]);
            self.fwd.process(&mut self.fft_buf);
            let w = self.kept.len();
            let row = (self.head % HISTORY as u64) as usize * w;
            for (d, &k) in self.hist[row..row + w].iter_mut().zip(&self.kept) {
                *d = self.fft_buf[k as usize];
            }
            self.head += 1;
            self.read_pos += self.hop_in;
        }
        if self.read_pos >= self.n_fft {
            self.inbuf.drain(..self.read_pos);
            self.read_pos = 0;
        }
    }

    /// Index of the next frame to be transformed.
    pub fn head(&self) -> u64 {
        self.head
    }

    /// Index of the oldest frame still kept.
    pub fn oldest(&self) -> u64 {
        self.head.saturating_sub(HISTORY as u64)
    }

    /// Append frame `frame`'s [`HOP_OUT`] samples of `tap` to `out`. Frames
    /// have to be read in order, one tap at a time; `frame` must be in
    /// `oldest()..head()`.
    pub fn read(&mut self, tap: &mut Tap, frame: u64, out: &mut Vec<C32>) {
        debug_assert!(frame >= self.oldest() && frame < self.head);
        let w = self.kept.len();
        let row = (frame % HISTORY as u64) as usize * w;
        // A half-transform hop turns bin k by kπ.
        let sign = if frame & 1 == 1 && tap.k0 & 1 == 1 {
            -1.0f32
        } else {
            1.0
        };
        let half = N_OUT as i64 / 2;
        for d in -half..half {
            let k = (tap.k0 + d).rem_euclid(self.n_fft as i64) as usize;
            let b = d.rem_euclid(N_OUT as i64) as usize;
            self.scratch[b] = match self.slot[k] {
                u32::MAX => C32::default(),
                s => self.hist[row + s as usize] * self.proto[b] * sign,
            };
        }
        self.inv.process(&mut self.scratch);
        out.extend(self.scratch[HOP_OUT..].iter().map(|&z| tap.fine.step(z)));
    }
}

/// A linear-phase low-pass over a complex stream.
pub struct ComplexFir {
    taps: Vec<f32>,
    /// The last `taps.len()` samples, stored twice so a window is contiguous.
    ring: Vec<C32>,
    pos: usize,
}

impl ComplexFir {
    pub fn lowpass(taps: usize, cutoff_hz: f64, rate: f64, beta: f64) -> Self {
        let fir = F32Fir::lowpass_hz(taps, cutoff_hz, rate, beta);
        ComplexFir {
            taps: fir.taps().to_vec(),
            ring: vec![C32::default(); 2 * fir.len()],
            pos: 0,
        }
    }

    pub fn push(&mut self, z: C32) -> C32 {
        let n = self.taps.len();
        self.ring[self.pos] = z;
        self.ring[self.pos + n] = z;
        self.pos = (self.pos + 1) % n;
        // Symmetric taps, so oldest-first is as good as newest-first.
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for (x, &h) in self.ring[self.pos..self.pos + n].iter().zip(&self.taps) {
            re += x.re * h;
            im += x.im * h;
        }
        C32::new(re, im)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tone lands at DC of its tap with unit gain and steady phase, at every
    /// DDC rate, on and off the bin grid; one 1 kHz away is gone.
    #[test]
    fn a_tap_is_a_clean_down_converter() {
        for rate in [48_000.0, 96_000.0, 192_000.0, 384_000.0] {
            for off in [-7_777.0, 46.875 * 21.0, 12_345.6] {
                let tone = |f: f64, n: usize| -> Vec<C32> {
                    (0..n)
                        .map(|i| {
                            let ph = std::f64::consts::TAU * f * i as f64 / rate;
                            C32::new(ph.cos() as f32, ph.sin() as f32)
                        })
                        .collect()
                };
                let run = |f: f64| {
                    let mut bank = Bank::new(rate, |o| (o - off).abs() < 100.0);
                    let mut out = Vec::new();
                    let mut tap = Tap::new(off);
                    let mut next = 0;
                    for block in tone(f, rate as usize / 2).chunks(1000) {
                        bank.push(block);
                        while next < bank.head() {
                            bank.read(&mut tap, next, &mut out);
                            next += 1;
                        }
                    }
                    out.split_off(64)
                };
                let z = run(off);
                assert!(z.len() > 600);
                let first = z[0];
                for s in &z {
                    assert!((s - first).norm() < 0.01, "{rate} {off}: {s} vs {first}");
                    assert!((s.norm() - 1.0).abs() < 0.01);
                }
                let far = run(off + 1_000.0);
                let worst = far.iter().map(|s| s.norm()).fold(0.0, f32::max);
                assert!(worst < 1e-3, "{rate} {off}: leaks {worst}");
            }
        }
    }
}
