//! VARA HF OFDM DPSK (DQPSK/D8PSK) and Coherent QAM (16QAM/32QAM) modulator
//! and 3 kHz baseband receiver.
//!
//! Covers:
//! - 500 Hz levels 7–13 (and extra 16–17)
//! - 2300 Hz levels 10–16 (and extra 17)
//! - 2750 Hz levels 11–17
//!
//! Reference: SPEEDBIRD VARA HF Protocol Specification §PHY "OFDM waveform"
//! and "Receiver guidance".

use std::f32::consts::TAU;

use num_complex::Complex32;
use rustfft::FftPlanner;

use super::constellation::{constellation, demap_max_log};
use super::fec::{DecodedRawFrame, decode_frame_llrs, encode_frame_bits};
use super::fsk::half_cosine_fall;
use super::params::{Bandwidth, LevelSpec, Waveform};
use super::tables::{WaveformTable, fixed_sequences, record_table};

const OFDM_FFT_48K: usize = 1024;
const OFDM_CP_48K: usize = 128;
const OFDM_SYM_48K: usize = OFDM_FFT_48K + OFDM_CP_48K; // 1152 = 24 ms

const OFDM_FFT_3K: usize = 64;
const OFDM_CP_3K: usize = 8;
const OFDM_SYM_3K: usize = OFDM_FFT_3K + OFDM_CP_3K; // 72 = 24 ms
const OFDM_TS_SEC: f32 = 72.0 / 3_000.0; // 0.024 s
const OFDM_AMBIG_HZ: f32 = 3_000.0 / 72.0; // 41.66667 Hz

#[inline]
fn ofdm_params(spec: &LevelSpec) -> (usize, usize, usize, bool) {
    match spec.waveform {
        Waveform::OfdmDpsk {
            first_bin,
            num_carriers,
            markers,
        } => (first_bin, num_carriers, markers, false),
        Waveform::OfdmQam {
            first_bin,
            num_carriers,
            markers,
        } => (first_bin, num_carriers, markers, true),
        _ => panic!("not an OFDM level: {:?}", spec.waveform),
    }
}

#[inline]
fn ofdm_markers(bw: Bandwidth, level: u8) -> &'static [Vec<usize>] {
    match &record_table(bw, level).waveform {
        WaveformTable::Markers(m) => m,
        _ => panic!("not an OFDM table: {bw:?} L{level}"),
    }
}

/// True if `(row, bin)` is a scattered pilot in a coherent QAM OFDM frame.
#[inline]
fn is_qam_pilot(row: usize, bin: usize) -> bool {
    let s = row + 2;
    (bin % 2 == 0 && s % 8 == 2) || (bin % 2 == 1 && s % 8 == 3)
}

/// Modulate one or more OFDM (DPSK or coherent QAM) frames to 48 kHz real audio.
pub fn modulate_ofdm_48k(bw: Bandwidth, level: u8, frames: &[&[u8]]) -> Vec<f32> {
    let spec = bw.record(level);
    let (first_bin, nc, _markers, is_qam) = ofdm_params(spec);
    let marker_map = ofdm_markers(bw, level);
    let n_rows = spec.frame_symbols();
    let lead_in = spec.lead_in_symbols();
    let bps = spec.bps;
    let cst = constellation(bps);
    let po = &fixed_sequences().ofdm_phasor;
    let fall32 = half_cosine_fall(32);

    let total_rows = lead_in + frames.len() * n_rows;
    let mut rows_x: Vec<Vec<Complex32>> = vec![vec![Complex32::new(0.0, 0.0); nc]; total_rows];

    // Lead-in rows: arbitrary constellation points, no phasor scrambling
    for r in 0..lead_in {
        for c in 0..nc {
            rows_x[r][c] = cst[(r * 7 + c * 3) % cst.len()];
        }
    }

    // Frame rows (carrier-major bit order!)
    for (fi, frame) in frames.iter().enumerate() {
        let tx_bits = encode_frame_bits(bw, level, frame);
        let mut bit_pos = 0usize;
        let base_row = lead_in + fi * n_rows;

        for c in 0..nc {
            let b = first_bin + c;
            let mut is_marker_row = vec![false; n_rows];
            for &v in &marker_map[c] {
                if v >= 2 && v - 2 < n_rows {
                    is_marker_row[v - 2] = true;
                }
            }

            if !is_qam {
                // DPSK
                let mut cell = Complex32::new(1.0, 0.0);
                for r in 0..n_rows {
                    if r == 0 {
                        cell = Complex32::new(1.0, 0.0);
                    } else if !is_marker_row[r] {
                        let mut v = 0usize;
                        for _ in 0..bps {
                            v = (v << 1) | (tx_bits[bit_pos] as usize);
                            bit_pos += 1;
                        }
                        cell *= cst[v];
                    }
                    rows_x[base_row + r][c] = cell * po[b][r].conj();
                }
            } else {
                // Coherent QAM
                for r in 0..n_rows {
                    let cell = if is_qam_pilot(r, b) || is_marker_row[r] {
                        Complex32::new(1.0, 0.0)
                    } else {
                        let mut v = 0usize;
                        for _ in 0..bps {
                            v = (v << 1) | (tx_bits[bit_pos] as usize);
                            bit_pos += 1;
                        }
                        cst[v]
                    };
                    rows_x[base_row + r][c] = cell * po[b][r].conj();
                }
            }
        }
        debug_assert_eq!(bit_pos, tx_bits.len());
    }

    // Synthesize 1024-pt IFFT + 128-sample CP + 32-sample raised-cosine overlap
    let mut planner = FftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(OFDM_FFT_48K);
    let mut buf = vec![Complex32::new(0.0, 0.0); OFDM_FFT_48K];
    let mut prev_x = [0.0_f32; 32];
    let mut out = Vec::with_capacity(total_rows * OFDM_SYM_48K);
    let inv_norm = 1.0 / spec.norm;

    for row in &rows_x {
        buf.fill(Complex32::new(0.0, 0.0));
        for c in 0..nc {
            // Note: rustfft's inverse FFT computes sum X[b] * exp(+j 2π b n / N) (unnormalized),
            // which matches spec's `x[n] = 2 * Re(sum X[b] * exp(+j 2π b n / 1024))`!
            buf[first_bin + c] = row[c];
        }
        ifft.process(&mut buf);
        let x: Vec<f32> = buf.iter().map(|z| 2.0 * z.re * inv_norm).collect();

        // CP (x[896..1024]) with 32-sample cross-fade at start
        for k in 0..32 {
            let s = fall32[31 - k] * x[896 + k] + fall32[k] * prev_x[k];
            out.push(s);
        }
        out.extend_from_slice(&x[896 + 32..OFDM_FFT_48K]);
        out.extend_from_slice(&x[..OFDM_FFT_48K]);
        prev_x.copy_from_slice(&x[..32]);
    }

    // Tail fade: last 32 samples
    let tail_start = out.len().saturating_sub(32);
    for k in 0..32 {
        out[tail_start + k] *= fall32[k];
    }

    out
}

/// Decoded OFDM frame with timing, CFO, and SNR metadata.
#[derive(Debug, Clone)]
pub struct OfdmDecoded {
    pub bw: Bandwidth,
    pub level: u8,
    pub frame: DecodedRawFrame,
    pub start_sample_3k: usize,
    pub cfo_hz: f32,
    pub snr_db: f32,
}

/// Extract the `n_rows × nc` descrambled FFT matrix for a frame starting at
/// `start_t` in `bb_3k`, applying frequency correction `-cfo_hz`.
fn extract_ofdm_grid(
    bb_3k: &[Complex32],
    start_t: usize,
    cfo_hz: f32,
    first_bin: usize,
    nc: usize,
    n_rows: usize,
    fft: &std::sync::Arc<dyn rustfft::Fft<f32>>,
) -> Vec<Vec<Complex32>> {
    let po = &fixed_sequences().ofdm_phasor;
    let w = -TAU * cfo_hz / 3_000.0;
    let mut buf = vec![Complex32::new(0.0, 0.0); OFDM_FFT_3K];
    let mut grid = vec![vec![Complex32::new(0.0, 0.0); nc]; n_rows];

    for r in 0..n_rows {
        // Take the 64-sample body (skip 8-sample CP; body = start + 8..start + 72)
        let body_start = start_t + r * OFDM_SYM_3K + OFDM_CP_3K;
        for n in 0..OFDM_FFT_3K {
            let ph = w * ((body_start + n) as f32);
            buf[n] = bb_3k[body_start + n] * Complex32::new(ph.cos(), ph.sin());
        }
        fft.process(&mut buf);
        for c in 0..nc {
            let b = first_bin + c;
            // Descramble by multiplying by Po[b][r] (since TX multiplied by conj(Po[b][r]))
            grid[r][c] = buf[b] * po[b][r];
        }
    }

    grid
}

/// Attempt to decode an OFDM DPSK or QAM frame at `(start_t, coarse_cfo_hz)`,
/// resolving fine CFO from markers and testing `±41.67 Hz` ambiguity offsets.
fn try_decode_ofdm_at(
    bb_3k: &[Complex32],
    bw: Bandwidth,
    level: u8,
    start_t: usize,
    coarse_cfo_hz: f32,
    marker_list: &[(usize, usize)],
    is_marker_row: &[Vec<bool>],
    fft: &std::sync::Arc<dyn rustfft::Fft<f32>>,
) -> Option<OfdmDecoded> {
    let spec = bw.record(level);
    let (first_bin, nc, _markers, is_qam) = ofdm_params(spec);
    let n_rows = spec.frame_symbols();
    let bps = spec.bps;

    // 1. Coarse grid to estimate fine CFO modulo 41.667 Hz from lag-1 markers
    let grid0 = extract_ofdm_grid(bb_3k, start_t, coarse_cfo_hz, first_bin, nc, n_rows, fft);
    let mut m_sum = Complex32::new(0.0, 0.0);
    for &(c, r) in marker_list {
        m_sum += grid0[r][c] * grid0[r - 1][c].conj();
    }
    let df_fine = m_sum.im.atan2(m_sum.re) / (TAU * OFDM_TS_SEC);

    // 2. Rank the 0, -1, +1 cycles of the 41.667 Hz ambiguity by marker coherence
    //    so we only run Turbo decoding on plausible frequency hypotheses.
    let mut ambig_order: Vec<(f32, f32, Vec<Vec<Complex32>>)> = Vec::with_capacity(3);
    for ambig in [0i32, -1, 1] {
        let cfo_hz = coarse_cfo_hz + df_fine + (ambig as f32) * OFDM_AMBIG_HZ;
        let grid = extract_ofdm_grid(bb_3k, start_t, cfo_hz, first_bin, nc, n_rows, fft);
        let mut m1 = Complex32::new(0.0, 0.0);
        let mut p1 = 0.0_f32;
        for &(c, r) in marker_list {
            let a = grid[r][c];
            let b = grid[r - 1][c];
            m1 += a * b.conj();
            p1 += a.norm_sqr().sqrt() * b.norm_sqr().sqrt();
        }
        let coh = if p1 > 1e-12 { m1.norm() / p1 } else { 0.0 };
        if coh > 0.25 {
            ambig_order.push((coh, cfo_hz, grid));
        }
    }
    ambig_order.sort_by(|a, b| b.0.total_cmp(&a.0));

    for (_coh, cfo_hz, grid) in ambig_order.into_iter().take(2) {
        let (llrs, snr_db) = if !is_qam {
            // ── DPSK demodulation ──
            let mut m1 = Complex32::new(0.0, 0.0);
            let mut carrier_p = vec![0.0_f32; nc];
            for c in 0..nc {
                let mut acc = 0.0_f32;
                for r in 0..n_rows {
                    acc += grid[r][c].norm_sqr();
                }
                carrier_p[c] = (acc / (n_rows as f32)).max(1e-12);
            }
            for &(c, r) in marker_list {
                m1 += grid[r][c] * grid[r - 1][c].conj() / carrier_p[c];
            }
            let residual_theta = m1.im.atan2(m1.re);
            let derot = Complex32::new((-residual_theta).cos(), (-residual_theta).sin());

            let mut resid = 0.0_f32;
            for &(c, r) in marker_list {
                let d = grid[r][c] * grid[r - 1][c].conj() * derot / carrier_p[c];
                resid += (d - Complex32::new(1.0, 0.0)).norm_sqr();
            }
            let sigma2 = (resid / (marker_list.len().max(1) as f32)).clamp(0.015, 4.0);
            let inv_sigma2 = 1.0 / sigma2;

            let mut llrs = Vec::with_capacity(spec.n_coded_bits());
            for c in 0..nc {
                let inv_p = 1.0 / carrier_p[c];
                for r in 1..n_rows {
                    if is_marker_row[c][r] {
                        continue;
                    }
                    let d = grid[r][c] * grid[r - 1][c].conj() * derot * inv_p;
                    demap_max_log(d, bps, inv_sigma2, &mut llrs);
                }
            }
            let snr_sym = (2.0 / sigma2).max(1e-3);
            let bw_eff = (nc as f32) * 46.875;
            let snr_2500 = 10.0 * (snr_sym * bw_eff / 2_500.0).max(1e-6).log10();
            (llrs, snr_2500 - (9.4 - spec.papr_db()))
        } else {
            // ── Coherent QAM demodulation (pilot-aided per-bin linear time interpolation) ──
            let mut h_est = vec![vec![Complex32::new(1.0, 0.0); nc]; n_rows];
            let mut resid_e = 0.0_f32;
            let mut sig_e = 0.0_f32;
            let mut resid_cnt = 0usize;

            for c in 0..nc {
                let b = first_bin + c;
                let mut pilots: Vec<(usize, Complex32)> = Vec::new();
                for r in 0..n_rows {
                    if is_qam_pilot(r, b) {
                        pilots.push((r, grid[r][c]));
                    }
                }
                if pilots.is_empty() {
                    continue;
                }
                // Linearly interpolate H[r][c] across pilot rows (clamp at ends)
                let mut p_idx = 0usize;
                for r in 0..n_rows {
                    while p_idx + 1 < pilots.len() && pilots[p_idx + 1].0 < r {
                        p_idx += 1;
                    }
                    let h = if r <= pilots[0].0 {
                        pilots[0].1
                    } else if p_idx + 1 >= pilots.len() {
                        pilots[pilots.len() - 1].1
                    } else {
                        let (r0, h0) = pilots[p_idx];
                        let (r1, h1) = pilots[p_idx + 1];
                        let alpha = ((r - r0) as f32) / ((r1 - r0) as f32);
                        h0 * (1.0 - alpha) + h1 * alpha
                    };
                    h_est[r][c] = h;
                    if is_marker_row[c][r] {
                        // Markers have cell = 1, giving an independent noise measurement
                        resid_e += (grid[r][c] - h).norm_sqr();
                        sig_e += h.norm_sqr();
                        resid_cnt += 1;
                    }
                }
            }

            let mean_sig = (sig_e / (resid_cnt.max(1) as f32)).max(1e-12);
            let sigma2_abs =
                (resid_e / (resid_cnt.max(1) as f32)).clamp(mean_sig * 1e-4, mean_sig * 2.0);
            let inv_sigma2_abs = 1.0 / sigma2_abs;

            let mut llrs = Vec::with_capacity(spec.n_coded_bits());
            for c in 0..nc {
                let b = first_bin + c;
                for r in 0..n_rows {
                    if is_qam_pilot(r, b) || is_marker_row[c][r] {
                        continue;
                    }
                    let h = h_est[r][c];
                    let h2 = h.norm_sqr();
                    if h2 <= 1e-12 {
                        for _ in 0..bps {
                            llrs.push(0.0);
                        }
                        continue;
                    }
                    let z_eq = grid[r][c] * h.conj() / h2; // zero-forcing equalized
                    // Noise variance after ZF is sigma2_abs / |H|^2 -> inv_sigma2 = |H|^2 / sigma2_abs
                    demap_max_log(z_eq, bps, h2 * inv_sigma2_abs, &mut llrs);
                }
            }
            let snr_cell = (mean_sig / sigma2_abs).max(1e-3);
            let bw_eff = (nc as f32) * 46.875;
            let snr_2500 = 10.0 * (snr_cell * bw_eff / 2_500.0).max(1e-6).log10();
            (llrs, snr_2500 - (9.4 - spec.papr_db()))
        };

        if let Some(frame) = decode_frame_llrs(bw, level, &llrs, 10) {
            return Some(OfdmDecoded {
                bw,
                level,
                frame,
                start_sample_3k: start_t,
                cfo_hz,
                snr_db,
            });
        }
    }

    None
}

/// Precomputed 64-point FFT frames at stride 6 samples for the 3 coarse CFO
/// hypotheses (`0, -23.4375, +23.4375 Hz`). Shared across all OFDM levels in a
/// window so scanning multiple OFDM levels only computes FFTs once.
pub struct OfdmFftCache {
    step: usize,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    /// For each of the 3 coarse CFO hypotheses: `(coarse_cfo_hz, frames[pos][0..64])`.
    hyps: Vec<(f32, Vec<[Complex32; OFDM_FFT_3K]>)>,
}

impl OfdmFftCache {
    pub fn build(bb_3k: &[Complex32]) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(OFDM_FFT_3K);
        let step = 6usize;
        let mut hyps = Vec::with_capacity(3);
        if bb_3k.len() < OFDM_SYM_3K {
            return Self { step, fft, hyps };
        }
        let n_pos = (bb_3k.len() - OFDM_SYM_3K) / step + 1;
        let mut scratch = vec![Complex32::new(0.0, 0.0); OFDM_FFT_3K];

        for &coarse_cfo in &[0.0_f32, -23.4375_f32, 23.4375_f32] {
            let mut frames = Vec::with_capacity(n_pos);
            let w = -TAU * coarse_cfo / 3_000.0;
            for p in 0..n_pos {
                let body = p * step + OFDM_CP_3K;
                if coarse_cfo == 0.0 {
                    scratch.copy_from_slice(&bb_3k[body..body + OFDM_FFT_3K]);
                } else {
                    for n in 0..OFDM_FFT_3K {
                        let ph = w * ((body + n) as f32);
                        scratch[n] = bb_3k[body + n] * Complex32::new(ph.cos(), ph.sin());
                    }
                }
                fft.process(&mut scratch);
                let mut arr = [Complex32::new(0.0, 0.0); OFDM_FFT_3K];
                arr.copy_from_slice(&scratch);
                frames.push(arr);
            }
            hyps.push((coarse_cfo, frames));
        }

        Self { step, fft, hyps }
    }
}

/// Scan a 3 kHz complex baseband buffer for OFDM (DPSK or QAM) frames of `(bw, level)`.
///
/// Tests three coarse frequency hypotheses (`0, -23.4375, +23.4375 Hz`), sliding
/// in 6-sample steps (1/12 symbol), detecting via marker lag-1 correlation (plus
/// lag-8 pilot correlation for QAM), then resolving fine CFO & `±41.67 Hz` ambiguity.
pub fn scan_ofdm_level(bb_3k: &[Complex32], bw: Bandwidth, level: u8) -> Vec<OfdmDecoded> {
    let cache = OfdmFftCache::build(bb_3k);
    scan_ofdm_level_cached(bb_3k, &cache, bw, level)
}

/// Same as [`scan_ofdm_level`], reusing a precomputed [`OfdmFftCache`].
pub fn scan_ofdm_level_cached(
    bb_3k: &[Complex32],
    cache: &OfdmFftCache,
    bw: Bandwidth,
    level: u8,
) -> Vec<OfdmDecoded> {
    let spec = bw.record(level);
    let (first_bin, nc, _markers, is_qam) = ofdm_params(spec);
    let marker_map = ofdm_markers(bw, level);
    let n_rows = spec.frame_symbols();
    let frame_len_3k = n_rows * OFDM_SYM_3K;
    if bb_3k.len() < frame_len_3k + 4 || cache.hyps.is_empty() {
        return Vec::new();
    }

    let po = &fixed_sequences().ofdm_phasor;
    let mut is_marker_row = vec![vec![false; n_rows]; nc];
    let mut marker_list: Vec<(usize, usize)> = Vec::new();
    for c in 0..nc {
        for &v in &marker_map[c] {
            if v >= 2 && v - 2 < n_rows {
                let r = v - 2;
                is_marker_row[c][r] = true;
                marker_list.push((c, r));
            }
        }
    }

    // Precompute (abs_bin, r) -> Po[b][r] * conj(Po[b][r-1]) for fast acquisition
    let marker_refs: Vec<(usize, usize, Complex32)> = marker_list
        .iter()
        .map(|&(c, r)| {
            let b = first_bin + c;
            (b, r, po[b][r] * po[b][r - 1].conj())
        })
        .collect();
    let n_markers = marker_refs.len() as f32;

    let step = cache.step;
    let syms_stride = OFDM_SYM_3K / step; // = 12
    let max_start = bb_3k.len() - frame_len_3k;
    let max_p = max_start / step;

    let mut cands: Vec<(f32, usize, f32)> = Vec::new();

    for (coarse_cfo, fft_bins) in &cache.hyps {
        let n_pos = fft_bins.len();
        for p in 0..=max_p {
            if p + (n_rows - 1) * syms_stride >= n_pos {
                break;
            }
            let mut m_sum = Complex32::new(0.0, 0.0);
            let mut p_sum = 0.0_f32;
            for &(b, r, pref) in &marker_refs {
                let cur = fft_bins[p + r * syms_stride][b];
                let prev = fft_bins[p + (r - 1) * syms_stride][b];
                m_sum += cur * prev.conj() * pref;
                p_sum += cur.norm_sqr() * prev.norm_sqr();
            }
            let mut metric = if p_sum > 1e-18 {
                m_sum.norm_sqr() / (n_markers * p_sum.sqrt())
            } else {
                0.0
            };
            // Boost QAM detection with scattered lag-8 pilot correlation
            if is_qam && metric > 1.5 {
                let mut q_sum = Complex32::new(0.0, 0.0);
                let mut qp_sum = 0.0_f32;
                let mut q_cnt = 0usize;
                for c in (0..nc).step_by(2) {
                    let b = first_bin + c;
                    let r0 = if b % 2 == 0 { 0 } else { 1 };
                    let mut r = r0 + 8;
                    while r < n_rows {
                        let cur = fft_bins[p + r * syms_stride][b] * po[b][r];
                        let prev = fft_bins[p + (r - 8) * syms_stride][b] * po[b][r - 8];
                        q_sum += cur * prev.conj();
                        qp_sum += cur.norm_sqr() * prev.norm_sqr();
                        q_cnt += 1;
                        r += 8;
                    }
                }
                if qp_sum > 1e-18 && q_cnt > 0 {
                    metric += q_sum.norm_sqr() / ((q_cnt as f32) * qp_sum.sqrt());
                }
            }

            if metric > (0.14 * n_markers).max(3.5) {
                cands.push((metric, p * step, *coarse_cfo));
            }
        }
    }

    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    // Non-maximum suppression: keep at most 3 distinct peaks separated by >= frame_len_3k / 2
    let mut peaks: Vec<(usize, f32)> = Vec::new();
    for (_m, approx_t, coarse_cfo) in cands {
        if peaks
            .iter()
            .any(|&(pt, _)| approx_t.abs_diff(pt) < frame_len_3k / 2)
        {
            continue;
        }
        peaks.push((approx_t, coarse_cfo));
        if peaks.len() >= 3 {
            break;
        }
    }

    let mut decoded = Vec::new();
    let mut used_ranges: Vec<(usize, usize)> = Vec::new();

    for (approx_t, coarse_cfo) in peaks {
        if used_ranges
            .iter()
            .any(|&(s, e)| approx_t + frame_len_3k / 4 >= s && approx_t <= e)
        {
            continue;
        }
        // Try approx_t first (CP absorbs ±3 samples cleanly; fallback ±3 only if needed)
        let mut hit = None;
        for dt in [0i32, -3, 3] {
            let t = (approx_t as i32 + dt).clamp(0, max_start as i32) as usize;
            if let Some(d) = try_decode_ofdm_at(
                bb_3k,
                bw,
                level,
                t,
                coarse_cfo,
                &marker_list,
                &is_marker_row,
                &cache.fft,
            ) {
                hit = Some(d);
                break;
            }
        }
        if let Some(d) = hit {
            let s = d.start_sample_3k;
            used_ranges.push((s, s + frame_len_3k));
            decoded.push(d);
        }
    }

    decoded.sort_by_key(|d| d.start_sample_3k);
    decoded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::vara::frame::{CtrlFormat, pack_data_frame, parse_data_frame};
    use crate::receiver::vara::frontend::{InputRate, VaraFrontend};

    fn add_cfo_and_awgn(bb: &mut [Complex32], cfo_hz: f32, sigma: f32, seed: u64) {
        let mut rng = seed;
        let mut next_u = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) + 0.5) / 16_777_216.0
        };
        for (n, s) in bb.iter_mut().enumerate() {
            let ph = TAU * cfo_hz * (n as f32) / 3_000.0;
            let rot = Complex32::new(ph.cos(), ph.sin());
            let u1 = next_u().max(1e-7);
            let u2 = next_u();
            let r = (-2.0 * u1.ln()).sqrt() * sigma;
            let noise = Complex32::new(r * (TAU * u2).cos(), r * (TAU * u2).sin());
            *s = *s * rot + noise;
        }
    }

    #[test]
    fn roundtrip_ofdm_dpsk_and_qam_across_bandwidths() {
        let cases = [
            (Bandwidth::Bw500, 7u8, 0.25_f32, 18.0_f32), // DQPSK, 11 carriers
            (Bandwidth::Bw500, 10u8, 0.12_f32, -26.0_f32), // D8PSK, 11 carriers
            (Bandwidth::Bw500, 12u8, 0.08_f32, 14.0_f32), // 16QAM, 11 carriers
            (Bandwidth::Bw500, 13u8, 0.05_f32, -11.0_f32), // 32QAM, 11 carriers
            (Bandwidth::Bw2300, 10u8, 0.22_f32, 33.0_f32), // DQPSK, 49 carriers
            (Bandwidth::Bw2300, 13u8, 0.12_f32, -19.0_f32), // D8PSK, 49 carriers
            (Bandwidth::Bw2300, 15u8, 0.06_f32, 9.0_f32), // 16QAM, 49 carriers
            (Bandwidth::Bw2300, 16u8, 0.04_f32, -7.0_f32), // 32QAM, 49 carriers
            (Bandwidth::Bw2750, 11u8, 0.22_f32, 22.0_f32), // DQPSK, 59 carriers
            (Bandwidth::Bw2750, 17u8, 0.04_f32, 12.0_f32), // 32QAM, 59 carriers
        ];
        let payload = b"VARA HF OFDM + COHERENT QAM DECODED IN PURE RUST!";
        for (bw, lvl, sigma, cfo) in cases {
            let f = bw.record(lvl).frame_bytes();
            let raw = pack_data_frame(f, payload, CtrlFormat::F2, false, 4, None, 0x77);
            let mut audio = vec![0.0_f32; 2_400];
            audio.extend(modulate_ofdm_48k(bw, lvl, &[&raw]));
            audio.extend(vec![0.0_f32; 2_400]);

            let mut fe = VaraFrontend::new(InputRate::Hz48000);
            let mut bb = fe.convert_all(&audio);
            add_cfo_and_awgn(&mut bb, cfo, sigma, 0x9999_0000 + (lvl as u64));

            let hits = scan_ofdm_level(&bb, bw, lvl);
            assert_eq!(hits.len(), 1, "failed OFDM decode for {bw:?} L{lvl}");
            let parsed = parse_data_frame(&hits[0].frame.bytes, Some(0x77)).expect("parse data");
            assert_eq!(parsed.payload, payload);
            assert!(
                (hits[0].cfo_hz - cfo).abs() < 3.0,
                "{bw:?} L{lvl}: expected cfo {cfo}, got {}",
                hits[0].cfo_hz
            );
        }
    }
}
