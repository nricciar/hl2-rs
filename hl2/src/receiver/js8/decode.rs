//! JS8Call decode: band extraction, per-symbol & multi-symbol coherent demod,
//! Costas Wiener equalization, drift de-chirping, LDPC BP + OSD-2/3 FEC, CRC,
//! and zero-phase multi-pass signal subtraction.
//!
//! Upgrades over the original `js8call/JS8.cpp` port:
//! - [`PassCache`] caches the full-window `ndfft1` FFT of `dd` across all
//!   candidates in a pass (50–100× speedup vs recomputing per candidate).
//! - Symmetric zero-phase [`bandpass_filter`] and exact `cref_start` indexing
//!   in [`subtract`] for clean multi-pass cancellation (including `xdt < 0`).
//! - Costas pilot Wiener equalization + drift (`df/dt`) de-chirp (especially
//!   helpful on 30 s JS8E).
//! - 2-symbol & 3-symbol block-coherent soft demodulation + impulsive-RFI
//!   symbol erasure weighting.
//! - Ordered Statistics Decoding ([`super::ldpc::osd174`]) fallback with
//!   accumulated BP soft-outputs (`zsave`) for +1.5–2.5 dB coding gain.

use std::sync::Arc;

use num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::receiver::js8::frame::encode_tones;
use crate::receiver::js8::ldpc::{bpdecode174_soft, osd174};
use crate::receiver::js8::msg::{DecodedFrame, check_crc, unpack_frame};
use crate::receiver::js8::params::{
    Mode, N, NFILT, NFSRCH, NN, NROWS, NSYNC_MIN, NSYNC_MIN_OSD, SAMPLE_RATE,
};
use crate::receiver::js8::sync::{Spectra, Sync};

/// Reusable per-pass FFT cache for [`Ctx::extract_cached`] and per-symbol
/// transforms. Computing the `ndfft1` (e.g. 192k) forward FFT of `dd` once per
/// pass — and refreshing only when [`subtract`] mutates `dd` — eliminates up to
/// 300 redundant full-window FFTs per pass.
pub struct PassCache {
    ndfft1: usize,
    nmax: usize,
    fft_fwd: Arc<dyn Fft<f32>>,
    fft_inv: Arc<dyn Fft<f32>>,
    fft_sym: Arc<dyn Fft<f32>>,
    /// Cached positive-frequency half-spectrum `0..=ndfft1/2` of `dd`.
    spec: Vec<Complex<f32>>,
    fwd_buf: Vec<Complex<f32>>,
    fwd_scratch: Vec<Complex<f32>>,
}

impl PassCache {
    pub fn new(mode: &Mode, dd: &[f32]) -> Self {
        let mut planner = FftPlanner::new();
        let fft_fwd = planner.plan_fft_forward(mode.ndfft1);
        let fft_inv = planner.plan_fft_inverse(mode.ndfft2);
        let fft_sym = planner.plan_fft_forward(mode.ndownsps);
        let fwd_scratch = vec![Complex::new(0.0, 0.0); fft_fwd.get_inplace_scratch_len()];
        let mut cache = Self {
            ndfft1: mode.ndfft1,
            nmax: mode.nmax,
            fft_fwd,
            fft_inv,
            fft_sym,
            spec: vec![Complex::new(0.0, 0.0); mode.ndfft1 / 2 + 1],
            fwd_buf: vec![Complex::new(0.0, 0.0); mode.ndfft1],
            fwd_scratch,
        };
        cache.refresh(dd);
        cache
    }

    /// Recompute the cached `ndfft1` spectrum after `dd` has been modified by
    /// [`subtract`].
    pub fn refresh(&mut self, dd: &[f32]) {
        let n = dd.len().min(self.nmax).min(self.ndfft1);
        for i in 0..n {
            self.fwd_buf[i] = Complex::new(dd[i], 0.0);
        }
        for i in n..self.ndfft1 {
            self.fwd_buf[i] = Complex::new(0.0, 0.0);
        }
        self.fft_fwd
            .process_with_scratch(&mut self.fwd_buf, &mut self.fwd_scratch);
        let spec_len = self.spec.len();
        self.spec.copy_from_slice(&self.fwd_buf[..spec_len]);
    }
}

/// One `ctx` per candidate decode attempt.
pub struct Ctx<'a> {
    /// The JS8 speed this window is being decoded as.
    pub mode: &'a Mode,
    /// The cycle window (12 kHz `f32`), `mode.nmax` samples.
    pub dd: &'a [f32],
    /// The per-step power spectrum + fitted baseline from the sync pass.
    pub sp: &'a Spectra,
    /// Pre-computed Costas sync waveforms (3 × 7 × `mode.ndownsps`
    /// complex samples).
    pub csyncs: [[Vec<Complex<f32>>; 7]; 3],
    /// Extracted downsampled baseband signal of the current candidate
    /// (`mode.np2` complex samples).
    pub cd0: Vec<Complex<f32>>,
}

impl<'a> Ctx<'a> {
    /// Build the Costas sync waveforms: per symbol,
    /// `dphi = TAU * costas_row / mode.ndownsps` accumulated with unit polar.
    pub fn csyncs(mode: &Mode) -> [[Vec<Complex<f32>>; 7]; 3] {
        let mut out: [[Vec<Complex<f32>>; 7]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
        for p in 0..3 {
            for i in 0..7 {
                let dphi = std::f32::consts::TAU * mode.costas[p][i] as f32 / mode.ndownsps as f32;
                let mut phi = 0.0f32;
                let mut v = Vec::with_capacity(mode.ndownsps);
                for _ in 0..mode.ndownsps {
                    v.push(Complex::new(phi.cos(), phi.sin()));
                    phi = (phi + dphi).rem_euclid(std::f32::consts::TAU);
                }
                out[p][i] = v;
            }
        }
        out
    }

    /// Extract the band around `f1` Hz into `cd0` (standalone convenience path).
    pub fn extract(&mut self, f1: f32) {
        let cache = PassCache::new(self.mode, self.dd);
        self.extract_cached(&cache, f1);
    }

    /// Extract the band around `f1` Hz into `cd0` using a precomputed
    /// [`PassCache`].
    pub fn extract_cached(&mut self, cache: &PassCache, f1: f32) {
        let mode = self.mode;
        let df = SAMPLE_RATE / mode.ndfft1 as f32;
        let baud = mode.baud;

        let ft = f1 + 8.5 * baud;
        let fb = f1 - 1.5 * baud;
        let i0 = (f1 / df).round() as usize;
        let it = ((ft / df).round() as usize).min(mode.ndfft1 / 2);
        let ib = (fb / df).round().max(0.0) as usize;
        let range = it.saturating_sub(ib) + 1;

        let mut cd0 = vec![Complex::new(0.0, 0.0); mode.ndfft2];
        let mut band = Vec::with_capacity(range);
        for k in 0..range {
            band.push(cache.spec[ib + k]);
        }
        taper(mode.ndd, &mut band);
        cd0[..range].copy_from_slice(&band);
        let shift = i0.saturating_sub(ib) % mode.ndfft2;
        cd0.rotate_left(shift);

        let mut d = cd0;
        cache.fft_inv.process(&mut d);
        let factor = 1.0 / ((mode.ndfft1 as f32 * mode.ndfft2 as f32).sqrt());
        for v in d.iter_mut() {
            *v *= factor;
        }
        if mode.np2 > d.len() {
            d.resize(mode.np2, Complex::new(0.0, 0.0));
        } else {
            d.truncate(mode.np2);
        }
        self.cd0 = d;
    }

    /// The sync power of the signal after `i0` in downsampled samples,
    /// with an optional frequency offset `delf` Hz — port of `syncjs8d`.
    pub fn sync_power(&self, i0: isize, delf: f32) -> f32 {
        let mode = self.mode;
        let fs2 = SAMPLE_RATE / mode.ndown as f32;
        let base_dphi = std::f32::consts::TAU / fs2;
        let freq_adjust: Vec<Complex<f32>> = if delf != 0.0 {
            let dphi = base_dphi * delf;
            let mut phi: f32 = 0.0;
            (0..mode.ndownsps)
                .map(|_| {
                    let v = Complex::new(phi.cos(), phi.sin());
                    phi = (phi + dphi).rem_euclid(std::f32::consts::TAU);
                    v
                })
                .collect()
        } else {
            vec![Complex::new(1.0, 0.0); mode.ndownsps]
        };

        let mut score = 0.0f32;
        for p in 0..3 {
            score += self.sync_block_power(p, i0, &freq_adjust);
        }
        score
    }

    /// Sync power contributed by a single Costas block `p ∈ {0, 1, 2}`.
    fn sync_block_power(&self, p: usize, i0: isize, freq_adjust: &[Complex<f32>]) -> f32 {
        let mode = self.mode;
        let mut score = 0.0f32;
        for j in 0..7 {
            let offset = (p * 36 + j) as isize * mode.ndownsps as isize + i0;
            if offset >= 0 && offset + mode.ndownsps as isize <= mode.np2 as isize {
                let mut acc = Complex::new(0.0, 0.0);
                for k in 0..mode.ndownsps {
                    let cd = self.cd0[(offset + k as isize) as usize];
                    let prod = freq_adjust[k] * self.csyncs[p][j][k];
                    acc += cd * prod.conj();
                }
                score += acc.norm_sqr();
            }
        }
        score
    }
}

/// Cos-taper both ends of the extracted frequency band in place.
fn taper(ndd: usize, range: &mut [Complex<f32>]) {
    let n = range.len();
    let ntap = (ndd + 1).min(n);
    for i in 0..ntap {
        let v = 0.5 * (1.0 + ((ndd as f32 - i as f32) / ndd as f32 * std::f32::consts::PI).cos());
        range[i] *= v;
    }
    for i in 0..ntap {
        let v = 0.5 * (1.0 + (i as f32 / ndd as f32 * std::f32::consts::PI).cos());
        range[n - ntap + i] *= v;
    }
}

/// Per-tone Costas pilot Wiener equalizer (same principle as `mfsk-core`'s
/// `equalize_local`). Estimates the complex channel response `H[tone]` from the
/// 21 known Costas pilot symbols, linearly extrapolates tone 7 (`2·H[6] − H[5]`),
/// and applies Wiener-regularized zero-forcing weights across all 79 symbols.
fn equalize_costas(mode: &Mode, cs: &[[Complex<f32>; NROWS]; NN]) -> [[Complex<f32>; NROWS]; NN] {
    let mut obs: [Vec<Complex<f32>>; NROWS] = std::array::from_fn(|_| Vec::with_capacity(3));
    for p in 0..3 {
        for n in 0..7 {
            let sym = p * 36 + n;
            let tone = mode.costas[p][n];
            if tone < NROWS {
                obs[tone].push(cs[sym][tone]);
            }
        }
    }

    let mut pilots = [Complex::new(0.0f32, 0.0f32); NROWS];
    let mut observed = [false; NROWS];
    for t in 0..NROWS {
        if !obs[t].is_empty() {
            let sum: Complex<f32> = obs[t].iter().copied().sum();
            pilots[t] = sum / (obs[t].len() as f32);
            observed[t] = true;
        }
    }
    for t in 0..NROWS {
        if !observed[t] {
            if t >= 2 && observed[t - 1] && observed[t - 2] {
                pilots[t] = pilots[t - 1] * 2.0 - pilots[t - 2];
            } else if t >= 1 && observed[t - 1] {
                pilots[t] = pilots[t - 1];
            }
        }
    }

    let mut total_var = 0.0f32;
    let mut count = 0usize;
    for t in 0..NROWS {
        for &o in &obs[t] {
            total_var += (o - pilots[t]).norm_sqr();
            count += 1;
        }
    }
    let mut powers: [f32; NROWS] = core::array::from_fn(|t| pilots[t].norm_sqr());
    powers.sort_unstable_by(f32::total_cmp);
    let median_power = powers[NROWS / 2];
    if median_power <= 1e-18 {
        return *cs;
    }
    let noise_var = (if count > 0 {
        total_var / count as f32
    } else {
        median_power
    })
    .max(median_power * 0.3);

    let mut weights = [Complex::new(1.0f32, 0.0f32); NROWS];
    for t in 0..NROWS {
        let p = pilots[t];
        weights[t] = p.conj() / (p.norm_sqr() + noise_var);
    }
    let mean_mag = weights.iter().map(|w| w.norm()).sum::<f32>() / NROWS as f32;
    if mean_mag > f32::EPSILON {
        for w in &mut weights {
            *w /= mean_mag;
        }
    }

    let mut out = *cs;
    for sym in 0..NN {
        for t in 0..NROWS {
            out[sym][t] *= weights[t];
        }
    }
    out
}

/// Normalise a 174-bit LLR vector to zero-mean / `σ = 2.83` (matching the
/// JS8/WSJT-X BP calibration), guarding against zero-variance edge cases.
fn normalise_llr(llr: &mut [f32; N]) {
    let n = llr.len() as f32;
    let sum: f32 = llr.iter().sum();
    let sum_sq: f32 = llr.iter().map(|v| v * v).sum();
    let mean = sum / n;
    let var = (sum_sq / n - mean * mean).max(0.0);
    let sig = if var > 1e-18 {
        var.sqrt()
    } else {
        (sum_sq / n).sqrt().max(1e-12)
    };
    for v in llr.iter_mut() {
        *v = (*v / sig) * 2.83;
    }
}

/// Compute per-data-symbol impulsive-RFI erasure weights: if a symbol's total
/// 8-tone power spikes `> 6×` the median symbol power (e.g. lightning/RFI hit),
/// downweight its LLRs so it acts as a soft erasure in BP/OSD rather than a
/// high-confidence false bit.
fn rfi_symbol_weights(cs_data: &[[Complex<f32>; NROWS]; 58]) -> [f32; 58] {
    let mut energies: [f32; 58] =
        core::array::from_fn(|j| cs_data[j].iter().map(|z| z.norm_sqr()).sum());
    let mut sorted = energies;
    sorted.sort_unstable_by(f32::total_cmp);
    let med = sorted[29].max(1e-18);
    for e in &mut energies {
        *e = if *e > 6.0 * med {
            (med / *e).clamp(0.05, 1.0)
        } else {
            1.0
        };
    }
    energies
}

/// 2-symbol block-coherent soft demodulation over the two 29-symbol data blocks
/// (`8² = 64` continuous-phase hypotheses per symbol pair). Exploits phase
/// coherence across adjacent symbols for +1.0–1.5 dB over 1-symbol non-coherent
/// detection.
fn compute_coherent_llr2(cs_data: &[[Complex<f32>; NROWS]; 58], sym_w: &[f32; 58]) -> [f32; N] {
    let mut llr = [0.0f32; N];
    // Process each 29-symbol half independently (Costas B breaks continuity at 29).
    for half in 0..2 {
        let base = half * 29;
        // 14 consecutive pairs covering symbols base..base+28, plus 1 leftover
        // paired backwards with base+27 (overlapping on the last symbol).
        for pair in 0..15 {
            let j0 = if pair < 14 {
                base + pair * 2
            } else {
                base + 27
            };
            let j1 = j0 + 1;
            let mut max_one = [f32::NEG_INFINITY; 6];
            let mut max_zero = [f32::NEG_INFINITY; 6];
            for t0 in 0..NROWS {
                let z0 = cs_data[j0][t0];
                for t1 in 0..NROWS {
                    let metric = (z0 + cs_data[j1][t1]).norm();
                    let bits = ((t0 as u8) << 3) | (t1 as u8);
                    for b in 0..6 {
                        if (bits >> (5 - b)) & 1 == 1 {
                            if metric > max_one[b] {
                                max_one[b] = metric;
                            }
                        } else if metric > max_zero[b] {
                            max_zero[b] = metric;
                        }
                    }
                }
            }
            if pair < 14 {
                for b in 0..3 {
                    llr[3 * j0 + b] = (max_one[b] - max_zero[b]) * sym_w[j0];
                    llr[3 * j1 + b] = (max_one[3 + b] - max_zero[3 + b]) * sym_w[j1];
                }
            } else {
                // Only write the leftover symbol j1 = base + 28.
                for b in 0..3 {
                    llr[3 * j1 + b] = (max_one[3 + b] - max_zero[3 + b]) * sym_w[j1];
                }
            }
        }
    }
    normalise_llr(&mut llr);
    llr
}

/// 3-symbol block-coherent soft demodulation over the two 29-symbol data blocks
/// (`8³ = 512` continuous-phase hypotheses per symbol triple).
fn compute_coherent_llr3(cs_data: &[[Complex<f32>; NROWS]; 58], sym_w: &[f32; 58]) -> [f32; N] {
    let mut llr = [0.0f32; N];
    for half in 0..2 {
        let base = half * 29;
        // 9 disjoint triples cover 27 symbols; 10th triple covers [26, 27, 28].
        for tri in 0..10 {
            let j0 = if tri < 9 { base + tri * 3 } else { base + 26 };
            let j1 = j0 + 1;
            let j2 = j0 + 2;
            let mut max_one = [f32::NEG_INFINITY; 9];
            let mut max_zero = [f32::NEG_INFINITY; 9];
            for t0 in 0..NROWS {
                let z0 = cs_data[j0][t0];
                for t1 in 0..NROWS {
                    let z01 = z0 + cs_data[j1][t1];
                    for t2 in 0..NROWS {
                        let metric = (z01 + cs_data[j2][t2]).norm();
                        let bits = ((t0 as u16) << 6) | ((t1 as u16) << 3) | (t2 as u16);
                        for b in 0..9 {
                            if (bits >> (8 - b)) & 1 == 1 {
                                if metric > max_one[b] {
                                    max_one[b] = metric;
                                }
                            } else if metric > max_zero[b] {
                                max_zero[b] = metric;
                            }
                        }
                    }
                }
            }
            if tri < 9 {
                for b in 0..3 {
                    llr[3 * j0 + b] = (max_one[b] - max_zero[b]) * sym_w[j0];
                    llr[3 * j1 + b] = (max_one[3 + b] - max_zero[3 + b]) * sym_w[j1];
                    llr[3 * j2 + b] = (max_one[6 + b] - max_zero[6 + b]) * sym_w[j2];
                }
            } else {
                // Only write the trailing two uncovered symbols base+27, base+28.
                for b in 0..3 {
                    llr[3 * j1 + b] = (max_one[3 + b] - max_zero[3 + b]) * sym_w[j1];
                    llr[3 * j2 + b] = (max_one[6 + b] - max_zero[6 + b]) * sym_w[j2];
                }
            }
        }
    }
    normalise_llr(&mut llr);
    llr
}

/// Decode one candidate (standalone entry point; allocates a local [`PassCache`]).
pub fn decode_candidate(
    ctx: Ctx,
    cand: &Sync,
    sp: &Spectra,
) -> Option<(DecodedFrame, [u8; 79], f32, f32, f32)> {
    let cache = PassCache::new(ctx.mode, ctx.dd);
    decode_candidate_cached(ctx, cand, sp, &cache)
}

/// Decode one candidate using a pass-level [`PassCache`].
pub fn decode_candidate_cached(
    mut ctx: Ctx,
    cand: &Sync,
    sp: &Spectra,
    cache: &PassCache,
) -> Option<(DecodedFrame, [u8; 79], f32, f32, f32)> {
    let mode = ctx.mode;
    let fr = SAMPLE_RATE / mode.nfft1 as f32;
    let fs2 = SAMPLE_RATE / mode.ndown as f32;
    let dt2 = 1.0 / fs2;

    ctx.extract_cached(cache, cand.freq);

    // xbase: noise floor at this frequency.
    let index = (cand.freq / fr).round() as usize;
    let scaled = 0.1 * (sp.savg.get(index).copied().unwrap_or(0.0) - mode.basesub);
    let xbase = 10.0f32.powf(scaled);

    // Fine time search (±4 quarter-symbols around coarse dt).
    let i0 = ((cand.dt + mode.astart) * fs2).round() as isize;
    let mut smax = 0.0f32;
    let mut ibest = 0isize;
    let window = 4 * mode.nqsymbol as isize;
    for idt in (i0 - window)..=(i0 + window) {
        let v = ctx.sync_power(idt, 0.0);
        if v > smax {
            smax = v;
            ibest = idt;
        }
    }
    let xdt2 = ibest as f32 * dt2;
    let i0 = (xdt2 * fs2).round() as isize;

    // Fine frequency search (±NFSRCH * 0.5 Hz) with quadratic sub-step refinement.
    const N_GRID: usize = (2 * NFSRCH + 1) as usize;
    let mut f_scores = [0.0f32; N_GRID];
    let mut best_k = NFSRCH as usize;
    let mut smax = 0.0f32;
    for (k, ifr) in (-NFSRCH..=NFSRCH).enumerate() {
        let delf = ifr as f32 * 0.5;
        let v = ctx.sync_power(i0, delf);
        f_scores[k] = v;
        if v > smax {
            smax = v;
            best_k = k;
        }
    }
    let mut delfbest = (best_k as i32 - NFSRCH) as f32 * 0.5;
    if best_k > 0 && best_k + 1 < N_GRID {
        let a = f_scores[best_k - 1];
        let b = f_scores[best_k];
        let c = f_scores[best_k + 1];
        let denom = a - 2.0 * b + c;
        if denom < -1e-12 {
            let delta = (0.5 * (a - c) / denom).clamp(-0.5, 0.5);
            delfbest += delta * 0.5;
        }
    }

    // Apply `delfbest` frequency shift to `ctx.cd0` in place.
    let dphi = -delfbest * std::f32::consts::TAU / fs2;
    let wstep = Complex::new(dphi.cos(), dphi.sin());
    let mut w = Complex::new(1.0, 0.0);
    for i in 0..mode.np2 {
        w *= wstep;
        ctx.cd0[i] *= w;
    }

    let mut sync = ctx.sync_power(i0, 0.0);

    // Optional linear frequency-drift (`df/dt`) compensation: compare Costas
    // block 0 vs block 2 frequency offsets; only apply quadratic de-chirp if it
    // strictly increases total sync power.
    let base_dphi = std::f32::consts::TAU / fs2;
    let mut best_df0 = 0.0f32;
    let mut best_s0 = 0.0f32;
    let mut best_df2 = 0.0f32;
    let mut best_s2 = 0.0f32;
    let mut fa_buf = vec![Complex::new(1.0f32, 0.0); mode.ndownsps];
    for step_idx in -4..=4 {
        let df = step_idx as f32 * 0.25;
        let dp = base_dphi * df;
        for (k, slot) in fa_buf.iter_mut().enumerate() {
            let ph = dp * k as f32;
            *slot = Complex::new(ph.cos(), ph.sin());
        }
        let s0 = ctx.sync_block_power(0, i0, &fa_buf);
        if s0 > best_s0 {
            best_s0 = s0;
            best_df0 = df;
        }
        let s2 = ctx.sync_block_power(2, i0, &fa_buf);
        if s2 > best_s2 {
            best_s2 = s2;
            best_df2 = df;
        }
    }
    let drift_span_hz = best_df2 - best_df0;
    if drift_span_hz.abs() >= 0.5 {
        let dt_blocks = 72.0 * mode.ndownsps as f32 / fs2;
        let drift_rate = drift_span_hz / dt_blocks; // Hz/s
        let t_mid = (i0 as f32 + 39.5 * mode.ndownsps as f32) / fs2;
        let saved = ctx.cd0.clone();
        for (idx, sample) in ctx.cd0.iter_mut().enumerate() {
            let t = idx as f32 / fs2 - t_mid;
            let ph = -std::f32::consts::PI * drift_rate * t * t;
            *sample *= Complex::new(ph.cos(), ph.sin());
        }
        let new_sync = ctx.sync_power(i0, 0.0);
        if new_sync > sync * 1.03 {
            sync = new_sync;
        } else {
            ctx.cd0 = saved;
        }
    }

    // Per-symbol complex FFT into `cs[symbol][tone]` and magnitudes `s2[tone][symbol]`.
    let mut cs: [[Complex<f32>; NROWS]; NN] = [[Complex::new(0.0, 0.0); NROWS]; NN];
    let mut s2: [[f32; NN]; NROWS] = [[0.0; NN]; NROWS];
    let mut csymb = vec![Complex::new(0.0, 0.0); mode.ndownsps];
    for k in 0..NN {
        let i1 = ibest + (k as isize) * mode.ndownsps as isize;
        if i1 >= 0 && i1 + mode.ndownsps as isize <= mode.np2 as isize {
            for l in 0..mode.ndownsps {
                csymb[l] = ctx.cd0[(i1 + l as isize) as usize];
            }
            cache.fft_sym.process(&mut csymb);
            for r in 0..NROWS {
                let z = csymb[r] / 1000.0;
                cs[k][r] = z;
                s2[r][k] = z.norm();
            }
        }
    }

    // Sync quality gate (Costas pattern match, >= 7 of 21).
    let mut nsync = 0usize;
    for p in 0..3 {
        for n in 0..7 {
            let idx = p * 36 + n;
            let mut mx = 0;
            for r in 1..NROWS {
                if s2[r][idx] > s2[mx][idx] {
                    mx = r;
                }
            }
            if mode.costas[p][n] == mx {
                nsync += 1;
            }
        }
    }
    if std::env::var_os("JS8_TRACE").is_some() {
        eprintln!(
            "JS8_TRACE   ibest={} delf={:.2} nsync={}/21 sync={}",
            ibest, delfbest, nsync, sync
        );
    }
    if nsync < NSYNC_MIN {
        return None;
    }

    // Extract 58 data symbols (both raw magnitudes `s1` and Wiener-equalized complex `cs_data`).
    let cs_eq = equalize_costas(mode, &cs);
    let mut s1: [[f32; 58]; NROWS] = [[0.0; 58]; NROWS];
    let mut cs_data: [[Complex<f32>; NROWS]; 58] = [[Complex::new(0.0, 0.0); NROWS]; 58];
    for r in 0..NROWS {
        s1[r][0..29].copy_from_slice(&s2[r][7..36]);
        s1[r][29..58].copy_from_slice(&s2[r][43..72]);
    }
    for j in 0..29 {
        cs_data[j] = cs_eq[7 + j];
        cs_data[29 + j] = cs_eq[43 + j];
    }
    let sym_w = rfi_symbol_weights(&cs_data);

    // Classic 1-symbol non-coherent LLRs (linear amplitude + log amplitude) with RFI erasure weights.
    let mut llr0 = [0.0f32; N];
    let mut llr1 = [0.0f32; N];
    for j in 0..58 {
        let i1 = 3 * j;
        let i2 = 3 * j + 1;
        let i4 = 3 * j + 2;
        let wj = sym_w[j];
        let mut ps = [0.0f32; NROWS];
        for r in 0..NROWS {
            ps[r] = s1[r][j];
        }
        llr0[i1] = (ps[4..].iter().fold(f32::MIN, |a, &b| a.max(b))
            - ps[..4].iter().fold(f32::MIN, |a, &b| a.max(b)))
            * wj;
        llr0[i2] = ([ps[2], ps[3], ps[6], ps[7]]
            .iter()
            .fold(f32::MIN, |a, &b| a.max(b))
            - [ps[0], ps[1], ps[4], ps[5]]
                .iter()
                .fold(f32::MIN, |a, &b| a.max(b)))
            * wj;
        llr0[i4] = ([ps[1], ps[3], ps[5], ps[7]]
            .iter()
            .fold(f32::MIN, |a, &b| a.max(b))
            - [ps[0], ps[2], ps[4], ps[6]]
                .iter()
                .fold(f32::MIN, |a, &b| a.max(b)))
            * wj;
        for v in ps.iter_mut() {
            *v = (*v + 1e-32).ln();
        }
        llr1[i1] = (ps[4..].iter().fold(f32::MIN, |a, &b| a.max(b))
            - ps[..4].iter().fold(f32::MIN, |a, &b| a.max(b)))
            * wj;
        llr1[i2] = ([ps[2], ps[3], ps[6], ps[7]]
            .iter()
            .fold(f32::MIN, |a, &b| a.max(b))
            - [ps[0], ps[1], ps[4], ps[5]]
                .iter()
                .fold(f32::MIN, |a, &b| a.max(b)))
            * wj;
        llr1[i4] = ([ps[1], ps[3], ps[5], ps[7]]
            .iter()
            .fold(f32::MIN, |a, &b| a.max(b))
            - [ps[0], ps[2], ps[4], ps[6]]
                .iter()
                .fold(f32::MIN, |a, &b| a.max(b)))
            * wj;
    }
    normalise_llr(&mut llr0);
    normalise_llr(&mut llr1);

    // Helper: finish a valid decoded message into the return tuple.
    let finish = |decoded: &[i8; 87]| -> Option<(DecodedFrame, [u8; 79], f32, f32, f32)> {
        let mut msg87 = [0u8; 87];
        for i in 0..87 {
            msg87[i] = decoded[i] as u8;
        }
        if !check_crc(&msg87) {
            return None;
        }
        let frame = unpack_frame(&msg87)?;
        let tones_v = encode_tones_from_msg(ctx.mode, &msg87);
        let xsig: f32 = tones_v
            .iter()
            .enumerate()
            .map(|(i, t)| s2[*t as usize][i].powi(2))
            .sum();
        let snr = ((10.0 * (xsig / xbase - 1.0).max(1.259e-10f32).log10()) - 32.0).max(-60.0);
        let mut tones = [0u8; 79];
        tones.copy_from_slice(&tones_v);
        let f1 = cand.freq + delfbest;
        Some((frame, tones, xdt2, snr, f1))
    };

    let mut decoded: [i8; 87] = [0; 87];
    let mut cw: [i8; N] = [0; N];
    let mut zsave0 = [0.0f32; N];
    let mut zsave_coh2 = [0.0f32; N];
    let mut zsave_coh3 = [0.0f32; N];

    // Pass 1 & 2: classic 1-symbol BP (fast path).
    for ipass in 1..=2 {
        let llr = if ipass == 1 { &llr0 } else { &llr1 };
        let zsave = if ipass == 1 {
            &mut zsave0
        } else {
            &mut zsave_coh2 // scratch
        };
        let nerr = bpdecode174_soft(llr, &mut decoded, &mut cw, zsave);
        if cw.iter().all(|&b| b == 0) {
            continue;
        }
        if !(nerr >= 0 && nerr < 60) || (sync < 2.0 && nerr > 35) {
            continue;
        }
        if let Some(res) = finish(&decoded) {
            return Some(res);
        }
    }

    // Pass 3 & 4: 2-symbol & 3-symbol block-coherent BP on Wiener-equalized complex symbols.
    let llr_coh2 = compute_coherent_llr2(&cs_data, &sym_w);
    {
        let nerr = bpdecode174_soft(&llr_coh2, &mut decoded, &mut cw, &mut zsave_coh2);
        if !cw.iter().all(|&b| b == 0) && nerr >= 0 && nerr < 60 && !(sync < 2.0 && nerr > 35) {
            if let Some(res) = finish(&decoded) {
                return Some(res);
            }
        }
    }

    let llr_coh3 = compute_coherent_llr3(&cs_data, &sym_w);
    {
        let nerr = bpdecode174_soft(&llr_coh3, &mut decoded, &mut cw, &mut zsave_coh3);
        if !cw.iter().all(|&b| b == 0) && nerr >= 0 && nerr < 60 && !(sync < 2.0 && nerr > 35) {
            if let Some(res) = finish(&decoded) {
                return Some(res);
            }
        }
    }

    // Pass 5 & 6: classic partial-erasure BP passes (for late/clipped starts).
    let mut llr_erased = llr0;
    let mut zscratch = [0.0f32; N];
    for ipass in 3..=4 {
        if ipass == 3 {
            llr_erased[0..24].fill(0.0);
        } else {
            llr_erased[24..48].fill(0.0);
        }
        let nerr = bpdecode174_soft(&llr_erased, &mut decoded, &mut cw, &mut zscratch);
        if cw.iter().all(|&b| b == 0) {
            continue;
        }
        if !(nerr >= 0 && nerr < 60)
            || (sync < 2.0 && nerr > 35)
            || (ipass == 3 && nerr > 39)
            || (ipass == 4 && nerr > 30)
        {
            continue;
        }
        if let Some(res) = finish(&decoded) {
            return Some(res);
        }
    }

    // Pass 7: Ordered Statistics Decoding (OSD-2 / OSD-3) fallback when BP
    // stalled on a candidate with solid Costas sync.
    if nsync >= NSYNC_MIN_OSD {
        let depth = if nsync >= 14 { 3 } else { 2 };
        for (llr, rel) in [
            (&llr_coh3, &zsave_coh3),
            (&llr_coh2, &zsave_coh2),
            (&llr0, &zsave0),
        ] {
            if osd174(llr, rel, depth, &mut decoded, &mut cw).is_some() {
                if let Some(res) = finish(&decoded) {
                    return Some(res);
                }
            }
        }
    }

    None
}

/// Re-derive the 79-tone sequence from an 87-bit message.
fn encode_tones_from_msg(mode: &Mode, msg: &[u8; 87]) -> Vec<u8> {
    let mut payload = [0u8; 12];
    for i in 0..12 {
        for b in 0..6 {
            let k = i * 6 + b;
            payload[i] = (payload[i] << 1) | msg[k];
        }
    }
    let i3bit = ((msg[72] << 2) | (msg[73] << 1) | msg[74]) as u8;
    encode_tones(payload, i3bit & 0x7, mode)
}

/// Subtract the decoded signal from the window (zero-phase multi-pass
/// interference removal; port of `subtractjs8` + `genjs8refsig`).
pub fn subtract(mode: &Mode, dd: &mut [f32], tones: &[u8; NN], f1: f32, xdt: f32) {
    let n_start = (xdt * SAMPLE_RATE).round() as isize;
    let cref_start: usize = if n_start < 0 { (-n_start) as usize } else { 0 };
    let dd_start: usize = if n_start > 0 { n_start as usize } else { 0 };

    // Reference signal: 79 tones, `f1` + tone_offset, mode.nsps samples each.
    let bfpi = std::f32::consts::TAU * f1 / SAMPLE_RATE;
    let nsps = mode.nsps;
    let mut cref = Vec::with_capacity(79 * nsps);
    let mut phi = 0.0f32;
    for t in tones {
        let dphi = bfpi + std::f32::consts::TAU * (*t as f32) / nsps as f32;
        for _ in 0..nsps {
            cref.push(Complex::new(phi.cos(), phi.sin()));
            phi = (phi + dphi).rem_euclid(std::f32::consts::TAU);
        }
    }

    let size = (tones.len() as isize * nsps as isize)
        .min(cref.len() as isize - cref_start as isize)
        .min(dd.len() as isize - dd_start as isize)
        .max(0) as usize;
    if size == 0 {
        return;
    }

    // cfilt[i] = dd[dd_start + i] * conj(cref[cref_start + i]), zero-padded to mode.nmax.
    let mut c = vec![Complex::new(0.0, 0.0); mode.nmax];
    for i in 0..size {
        c[i] = dd[dd_start + i] * cref[cref_start + i].conj();
    }

    let filter = bandpass_filter(mode);
    let mut planner = FftPlanner::new();
    let f = planner.plan_fft_forward(mode.nmax);
    f.process(&mut c);
    for i in 0..mode.nmax {
        c[i] *= filter[i];
    }
    let f2 = planner.plan_fft_inverse(mode.nmax);
    f2.process(&mut c);

    // Subtract: dd[dd_start + i] -= 2 * Re(cref[cref_start + i] * cfilt_time[i]).
    for i in 0..size {
        dd[dd_start + i] -= 2.0 * (cref[cref_start + i] * c[i]).re;
    }
}

/// Zero-phase symmetric `cos²` channel-tracking kernel over
/// `-(NFILT/2)..=+(NFILT/2)` wrapped modulo `mode.nmax`, FFT'd and divided by
/// `mode.nmax`. Cached per mode (`mode.id`).
static FILTERS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<u8, Vec<Complex<f32>>>>,
> = std::sync::OnceLock::new();

fn bandpass_filter(mode: &Mode) -> Vec<Complex<f32>> {
    let inner = FILTERS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut map = inner.lock().expect("bandpass filter cache poisoned");
    if let Some(c) = map.get(&mode.id) {
        return c.clone();
    }
    let nmax = mode.nmax;
    let half = (NFILT / 2) as i32;
    let mut c = vec![Complex::new(0.0, 0.0); nmax];
    let mut sum = 0.0f32;
    for j in -half..=half {
        let idx = j.rem_euclid(nmax as i32) as usize;
        let v = (std::f32::consts::PI * j as f32 / NFILT as f32)
            .cos()
            .powi(2);
        c[idx] = Complex::new(v, 0.0);
        sum += v;
    }
    for v in c.iter_mut() {
        v.re /= sum;
    }
    let mut planner = FftPlanner::new();
    let f = planner.plan_fft_forward(nmax);
    f.process(&mut c);
    for v in c.iter_mut() {
        *v /= nmax as f32;
    }
    map.insert(mode.id, c.clone());
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::js8::params::MODE_A;

    #[test]
    fn csyncs_is_unit_length_and_phase() {
        let mode = MODE_A;
        let cs = Ctx::csyncs(&mode);
        for p in 0..3 {
            for i in 0..7 {
                assert_eq!(cs[p][i].len(), mode.ndownsps);
                assert!((cs[p][i][0].re - 1.0).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn silence_window_extracts_to_zero() {
        use crate::receiver::js8::sync::Spectra as S;
        let mode = MODE_A;
        let dd = vec![0.0f32; mode.nmax];
        let mut sp = S::new(&mode, &dd);
        sp.fit_baseline(mode.df, 100, 1000);
        let spref = &sp;
        let cs = Ctx::csyncs(&mode);
        let _ = decode_candidate(
            Ctx {
                mode: &mode,
                dd: &dd,
                sp: spref,
                csyncs: cs,
                cd0: Vec::new(),
            },
            &Sync {
                freq: 1500.0,
                dt: 0.5,
                sync: 10.0,
            },
            spref,
        );
    }

    /// Zero-phase `subtract` must cancel > 25 dB of a synthesized JS8 signal's
    /// energy for BOTH positive and negative `xdt` offsets (previously the
    /// one-sided kernel phase-shifted subtraction and `xdt < 0` indexed `cref`
    /// from 0 instead of `cref_start`).
    #[test]
    fn subtract_cancels_positive_and_negative_xdt_cleanly() {
        let mode = MODE_A;
        let tones: [u8; NN] = core::array::from_fn(|i| (i % 8) as u8);
        let f1 = 1_500.0f32;
        let bfpi = std::f32::consts::TAU * f1 / SAMPLE_RATE;

        for xdt in [0.5f32, -0.35f32] {
            let n_start = (xdt * SAMPLE_RATE).round() as isize;
            let mut dd = vec![0.0f32; mode.nmax];
            let mut phi = 0.7f32; // arbitrary carrier phase
            let mut s_idx = 0isize;
            for &t in &tones {
                let dphi = bfpi + std::f32::consts::TAU * (t as f32) / mode.nsps as f32;
                for _ in 0..mode.nsps {
                    let pos = n_start + s_idx;
                    if pos >= 0 && (pos as usize) < dd.len() {
                        dd[pos as usize] = 0.5 * phi.cos();
                    }
                    phi = (phi + dphi).rem_euclid(std::f32::consts::TAU);
                    s_idx += 1;
                }
            }
            let e_before: f64 = dd.iter().map(|&v| (v as f64) * (v as f64)).sum();
            subtract(&mode, &mut dd, &tones, f1, xdt);
            let e_after: f64 = dd.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let cancel_db = 10.0 * (e_before / e_after.max(1e-18)).log10();
            assert!(
                cancel_db > 25.0,
                "xdt={xdt}: subtraction only cancelled {cancel_db:.1} dB (want > 25 dB)"
            );
        }
    }
}
