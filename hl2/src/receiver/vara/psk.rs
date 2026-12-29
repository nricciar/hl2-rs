//! VARA HF parallel single-carrier DPSK ("PSK") modulator and 3 kHz baseband receiver.
//!
//! Covers:
//! - 500 Hz levels 4–6 (and extra 14)
//! - 2300 Hz levels 5–9
//! - 2750 Hz levels 5–10
//!
//! Reference: SPEEDBIRD VARA HF Protocol Specification §PHY "PSK waveform"
//! and "Receiver guidance".

use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};

use num_complex::Complex32;

use super::constellation::{constellation, demap_max_log};
use super::fec::{DecodedRawFrame, decode_frame_llrs, encode_frame_bits};
use super::frontend::kaiser_lowpass;
use super::params::{Bandwidth, LevelSpec, PskPulse, Waveform};
use super::tables::{WaveformTable, fixed_sequences, record_table};

const PSK_SYM_3K: usize = 32; // 93.75 Bd at 3 kHz
const PSK_TS_SEC: f32 = 32.0 / 3_000.0;

#[inline]
fn psk_params(spec: &LevelSpec) -> (&'static [u16], PskPulse, usize) {
    match spec.waveform {
        Waveform::Psk {
            carriers_hz,
            pulse,
            markers,
        } => (carriers_hz, pulse, markers),
        _ => panic!("not a PSK level: {:?}", spec.waveform),
    }
}

#[inline]
fn psk_markers(bw: Bandwidth, level: u8) -> &'static [Vec<usize>] {
    match &record_table(bw, level).waveform {
        WaveformTable::Markers(m) => m,
        _ => panic!("not a PSK table: {bw:?} L{level}"),
    }
}

/// Per-carrier timing offset ("stagger") in 3 kHz samples.
#[inline]
pub fn carrier_stagger(nc: usize, c: usize) -> usize {
    if nc == 3 {
        match c {
            0 => 0,
            1 => 11,
            _ => 21,
        }
    } else if c % 2 == 0 {
        0
    } else {
        16
    }
}

/// Build TX/RX pulse taps at 3 kHz per spec §PHY "PSK waveform".
pub fn build_psk_pulse(pulse: PskPulse, zero_last_tap: bool) -> Vec<f32> {
    let mut h = match pulse {
        PskPulse::Rc => {
            // T = 16, n = -16..=16 (33 taps)
            let mut v = Vec::with_capacity(33);
            for n in -16i32..=16 {
                let val = if n == 0 {
                    1.0_f32
                } else if n.abs() == 8 {
                    0.5_f32
                } else {
                    let x = (n as f32) / 16.0;
                    (PI * x).sin() * (PI * x).cos() / (PI * x * (1.0 - 4.0 * x * x))
                };
                v.push(val);
            }
            v
        }
        PskPulse::Rrc1 | PskPulse::Rrc2 => {
            let span = pulse.span_symbols() as i32;
            let half = 32 * span;
            let mut v = Vec::with_capacity((2 * half + 1) as usize);
            for n in -half..=half {
                let val = if n == 0 {
                    4.0 / PI
                } else if n.abs() == 8 {
                    FRAC_1_SQRT_2
                        * ((1.0 + 2.0 / PI) * (PI / 4.0).sin()
                            + (1.0 - 2.0 / PI) * (PI / 4.0).cos())
                } else {
                    let x = (n as f32) / 32.0;
                    4.0 * x * (TAU * x).cos() / (PI * x * (1.0 - 16.0 * x * x))
                };
                v.push(val);
            }
            v
        }
    };
    if zero_last_tap {
        if let Some(last) = h.last_mut() {
            *last = 0.0;
        }
    }
    h
}

/// 32-tap Hamming-windowed sinc ×16 interpolator (`fc = 125 Hz` at 48 kHz).
fn build_interp16_taps() -> [f32; 32] {
    let f2 = 125.0_f32 / 48_000.0;
    let mut g = [0.0_f32; 32];
    for i in 0..32 {
        let m = (i as i32) - 16;
        let sinc = if m == 0 {
            2.0 * f2
        } else {
            (TAU * f2 * (m as f32)).sin() / (PI * (m as f32))
        };
        let win = 0.54 - 0.46 * (TAU * (i as f32) / 32.0).cos();
        g[i] = sinc * win;
    }
    g
}

/// Modulate one or more parallel single-carrier DPSK frames to 48 kHz real audio.
pub fn modulate_psk_48k(bw: Bandwidth, level: u8, frames: &[&[u8]]) -> Vec<f32> {
    let spec = bw.record(level);
    let (carriers_hz, pulse, _markers) = psk_params(spec);
    let marker_map = psk_markers(bw, level);
    let nc = carriers_hz.len();
    let n_sym = spec.frame_symbols();
    let lead_in = spec.lead_in_symbols();
    let bps = spec.bps;
    let cst = constellation(bps);
    let phasors = &fixed_sequences().psk_phasor;

    let h = build_psk_pulse(pulse, true);
    let g = build_interp16_taps();

    let encoded_frames: Vec<Vec<u8>> = frames
        .iter()
        .map(|f| encode_frame_bits(bw, level, f))
        .collect();
    let mut bit_pos = vec![0usize; frames.len()];

    let total_syms = lead_in + frames.len() * n_sym + 1;
    let max_stagger = (0..nc).map(|c| carrier_stagger(nc, c)).max().unwrap_or(0);
    let len_3k = total_syms * PSK_SYM_3K + max_stagger + h.len();
    let len_48k = len_3k * 16 + g.len();
    let mut audio = vec![0.0_f32; len_48k];

    for (c, &fc_hz) in carriers_hz.iter().enumerate() {
        let p_row = &phasors[c];
        let mut syms: Vec<Complex32> = Vec::with_capacity(total_syms);
        // Lead-in (arbitrary points * conj(P[k]))
        for k in 0..lead_in {
            syms.push(cst[k % cst.len()] * p_row[k].conj());
        }
        // Frames (carrier-major bit order!)
        for (fi, tx_bits) in encoded_frames.iter().enumerate() {
            let mut d = Complex32::new(1.0, 0.0);
            syms.push(d * p_row[0].conj());
            let mut is_marker = vec![false; n_sym];
            for &m in &marker_map[c] {
                if m < n_sym {
                    is_marker[m] = true;
                }
            }
            for k in 1..n_sym {
                if !(k >= 2 && is_marker[k]) {
                    let mut v = 0usize;
                    for _ in 0..bps {
                        v = (v << 1) | (tx_bits[bit_pos[fi]] as usize);
                        bit_pos[fi] += 1;
                    }
                    d *= cst[v];
                }
                syms.push(d * p_row[k].conj());
            }
        }
        // Trailing zero symbol
        syms.push(Complex32::new(0.0, 0.0));

        // 3 kHz pulse shaping
        let stag = carrier_stagger(nc, c);
        let mut y3 = vec![Complex32::new(0.0, 0.0); len_3k];
        for (i, &s) in syms.iter().enumerate() {
            if s.norm_sqr() == 0.0 {
                continue;
            }
            let s_scaled = s * 178.0;
            let base = stag + i * PSK_SYM_3K;
            for (k, &hk) in h.iter().enumerate() {
                y3[base + k] += s_scaled * hk;
            }
        }

        // ×16 interpolation + up-conversion to fc_hz
        let step = TAU * (fc_hz as f32) / 48_000.0;
        let mut phi = step;
        let inv_norm = 1.0 / spec.norm;
        // Accumulate y48 via scatter from y3
        let mut y48 = vec![Complex32::new(0.0, 0.0); len_48k];
        for (n, &yn) in y3.iter().enumerate() {
            if yn.norm_sqr() == 0.0 {
                continue;
            }
            let base = 16 * n;
            for (k, &gk) in g.iter().enumerate() {
                y48[base + k] += yn * gk;
            }
        }
        for m in 0..len_48k {
            let rot = Complex32::new(phi.cos(), phi.sin());
            audio[m] += (y48[m] * rot).re * inv_norm;
            phi += step;
            if phi >= TAU {
                phi -= TAU;
            }
        }
    }

    audio
}

/// Decoded PSK frame with timing, CFO, and SNR metadata.
#[derive(Debug, Clone)]
pub struct PskDecoded {
    pub bw: Bandwidth,
    pub level: u8,
    pub frame: DecodedRawFrame,
    pub start_sample_3k: usize,
    pub cfo_hz: f32,
    pub snr_db: f32,
}

/// Matched filter for RX carrier isolation at 3 kHz.
fn rx_matched_filter(pulse: PskPulse, min_spacing_hz: u16) -> Vec<f32> {
    match pulse {
        PskPulse::Rc => {
            // TX used RC (33 taps, bandwidth ~187.5 Hz, spacing >= 300 Hz).
            // Use a linear-phase Kaiser LPF cutting off cleanly between signal and adjacent carrier.
            let fc = ((min_spacing_hz as f64) * 0.45).clamp(115.0, 160.0);
            kaiser_lowpass(33, fc / 3_000.0, 4.5)
        }
        PskPulse::Rrc1 | PskPulse::Rrc2 => {
            let mut h = build_psk_pulse(pulse, false);
            let e: f32 = h.iter().map(|&v| v * v).sum();
            let inv = 1.0 / e.sqrt().max(1e-9);
            for v in &mut h {
                *v *= inv;
            }
            h
        }
    }
}

/// Mix carrier `fc_hz` to DC in the 3 kHz complex stream and apply zero-phase-centered FIR `taps`.
fn extract_carrier_baseband(bb_3k: &[Complex32], fc_hz: f32, taps: &[f32]) -> Vec<Complex32> {
    let n = bb_3k.len();
    let half = taps.len() / 2;
    let w = -TAU * fc_hz / 3_000.0;
    let mut mixed = Vec::with_capacity(n);
    for (i, &s) in bb_3k.iter().enumerate() {
        let ph = w * (i as f32);
        mixed.push(s * Complex32::new(ph.cos(), ph.sin()));
    }
    let mut out = vec![Complex32::new(0.0, 0.0); n];
    for i in 0..n {
        let mut acc = Complex32::new(0.0, 0.0);
        for (k, &hk) in taps.iter().enumerate() {
            let idx = (i + k).wrapping_sub(half);
            if idx < n {
                acc += mixed[idx] * hk;
            }
        }
        out[i] = acc;
    }
    out
}

/// Scan a 3 kHz complex baseband buffer for parallel single-carrier DPSK frames of `(bw, level)`.
///
/// Works reliably for CFO up to `±40 Hz` (or pass wider CFO via coarse shift).
pub fn scan_psk_level(bb_3k: &[Complex32], bw: Bandwidth, level: u8) -> Vec<PskDecoded> {
    let spec = bw.record(level);
    let (carriers_hz, pulse, _markers) = psk_params(spec);
    let marker_map = psk_markers(bw, level);
    let nc = carriers_hz.len();
    let n_sym = spec.frame_symbols();
    let frame_len_3k = n_sym * PSK_SYM_3K;
    let max_stagger = (0..nc).map(|c| carrier_stagger(nc, c)).max().unwrap_or(0);
    if bb_3k.len() < frame_len_3k + max_stagger + 4 {
        return Vec::new();
    }

    let min_spacing = carriers_hz
        .windows(2)
        .map(|w| w[1].saturating_sub(w[0]))
        .min()
        .unwrap_or(300);
    let rx_taps = rx_matched_filter(pulse, min_spacing);
    let phasors = &fixed_sequences().psk_phasor;

    // Filter each carrier once
    let carriers_bb: Vec<Vec<Complex32>> = carriers_hz
        .iter()
        .map(|&fc| extract_carrier_baseband(bb_3k, fc as f32, &rx_taps))
        .collect();

    // Build marker lookup & list of (carrier, marker_k)
    let mut is_marker = vec![vec![false; n_sym]; nc];
    let mut marker_list: Vec<(usize, usize)> = Vec::new();
    for c in 0..nc {
        for &m in &marker_map[c] {
            if m >= 2 && m < n_sym {
                is_marker[c][m] = true;
                marker_list.push((c, m));
            }
        }
    }
    let n_markers = marker_list.len() as f32;

    // Precompute marker expected differential phasor: P[c][k] * conj(P[c][k-1])
    let marker_ref: Vec<(usize, usize, Complex32)> = marker_list
        .iter()
        .map(|&(c, k)| (c, k, phasors[c][k] * phasors[c][k - 1].conj()))
        .collect();

    // Coarse scan every 4 samples (1/8 symbol) over all valid frame start positions
    let max_start = bb_3k.len() - frame_len_3k - max_stagger;
    let step = 4usize;
    let mut cands: Vec<(f32, usize)> = Vec::new();

    for t in (0..=max_start).step_by(step) {
        let mut m_sum = Complex32::new(0.0, 0.0);
        let mut p_sum = 0.0_f32;
        for &(c, k, pref) in &marker_ref {
            let stag = carrier_stagger(nc, c);
            let idx = t + stag + k * PSK_SYM_3K;
            let z_cur = carriers_bb[c][idx];
            let z_prev = carriers_bb[c][idx - PSK_SYM_3K];
            let d = z_cur * z_prev.conj() * pref;
            m_sum += d;
            p_sum += z_cur.norm_sqr() * z_prev.norm_sqr();
        }
        let metric = if p_sum > 1e-18 {
            m_sum.norm_sqr() / (n_markers * p_sum.sqrt())
        } else {
            0.0
        };
        // Normalized coherent marker metric ranges from ~1/N_m (noise) up to N_m (clean signal).
        // Threshold ~ 0.12 * N_m catches signals well below 0 dB while rejecting noise.
        if metric > (0.12 * n_markers).max(3.0) {
            cands.push((metric, t));
        }
    }

    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    // Non-maximum suppression: keep at most 4 distinct peaks separated by >= frame_len_3k / 2
    let mut peaks: Vec<usize> = Vec::new();
    for (_m, coarse_t) in cands {
        if peaks
            .iter()
            .any(|&pt| coarse_t.abs_diff(pt) < frame_len_3k / 2)
        {
            continue;
        }
        peaks.push(coarse_t);
        if peaks.len() >= 4 {
            break;
        }
    }

    let mut decoded = Vec::new();
    let mut used_ranges: Vec<(usize, usize)> = Vec::new();

    for coarse_t in peaks {
        if used_ranges
            .iter()
            .any(|&(s, e)| coarse_t + frame_len_3k / 4 >= s && coarse_t <= e)
        {
            continue;
        }
        // Fine timing refinement (±3 samples around coarse_t)
        let t_lo = coarse_t.saturating_sub(3);
        let t_hi = (coarse_t + 3).min(max_start);
        let mut best_t = coarse_t;
        let mut best_val = -1.0_f32;
        for t in t_lo..=t_hi {
            let mut m_sum = Complex32::new(0.0, 0.0);
            for &(c, k, pref) in &marker_ref {
                let stag = carrier_stagger(nc, c);
                let idx = t + stag + k * PSK_SYM_3K;
                m_sum += carriers_bb[c][idx] * carriers_bb[c][idx - PSK_SYM_3K].conj() * pref;
            }
            let val = m_sum.norm_sqr();
            if val > best_val {
                best_val = val;
                best_t = t;
            }
        }

        if let Some(hit) =
            try_decode_psk_at(&carriers_bb, bw, level, best_t, &is_marker, &marker_ref)
        {
            let s = hit.start_sample_3k;
            used_ranges.push((s, s + frame_len_3k));
            decoded.push(hit);
        }
    }

    decoded.sort_by_key(|d| d.start_sample_3k);
    decoded
}

fn try_decode_psk_at(
    carriers_bb: &[Vec<Complex32>],
    bw: Bandwidth,
    level: u8,
    start_t: usize,
    is_marker: &[Vec<bool>],
    marker_ref: &[(usize, usize, Complex32)],
) -> Option<PskDecoded> {
    let spec = bw.record(level);
    let nc = carriers_bb.len();
    let n_sym = spec.frame_symbols();
    let bps = spec.bps;
    let phasors = &fixed_sequences().psk_phasor;

    // 1. Estimate common CFO phase rotation per symbol from markers
    let mut m_sum = Complex32::new(0.0, 0.0);
    for &(c, k, pref) in marker_ref {
        let stag = carrier_stagger(nc, c);
        let idx = start_t + stag + k * PSK_SYM_3K;
        m_sum += carriers_bb[c][idx] * carriers_bb[c][idx - PSK_SYM_3K].conj() * pref;
    }
    let theta = m_sum.im.atan2(m_sum.re);
    let cfo_hz = theta / (TAU * PSK_TS_SEC);
    let derot = Complex32::new((-theta).cos(), (-theta).sin());

    // 2. Per-carrier amplitude normalization & marker residual noise variance
    let mut carrier_scale = vec![1.0_f32; nc];
    let mut resid_sum = 0.0_f32;
    let mut resid_cnt = 0usize;
    for c in 0..nc {
        let stag = carrier_stagger(nc, c);
        let mut p_acc = 0.0_f32;
        for k in 0..n_sym {
            p_acc += carriers_bb[c][start_t + stag + k * PSK_SYM_3K].norm_sqr();
        }
        let mean_p = (p_acc / (n_sym as f32)).max(1e-12);
        carrier_scale[c] = 1.0 / mean_p;
    }

    for &(c, k, pref) in marker_ref {
        let stag = carrier_stagger(nc, c);
        let idx = start_t + stag + k * PSK_SYM_3K;
        let d = carriers_bb[c][idx]
            * carriers_bb[c][idx - PSK_SYM_3K].conj()
            * pref
            * derot
            * carrier_scale[c];
        resid_sum += (d - Complex32::new(1.0, 0.0)).norm_sqr();
        resid_cnt += 1;
    }
    let sigma2 = (resid_sum / (resid_cnt.max(1) as f32)).clamp(0.02, 4.0);
    let inv_sigma2 = 1.0 / sigma2;

    // 3. Soft-demap data cells in carrier-major order
    let mut llrs = Vec::with_capacity(spec.n_coded_bits());
    for c in 0..nc {
        let stag = carrier_stagger(nc, c);
        let p_row = &phasors[c];
        let sc = carrier_scale[c];
        let mut prev = carriers_bb[c][start_t + stag] * p_row[0];
        for k in 1..n_sym {
            let cur = carriers_bb[c][start_t + stag + k * PSK_SYM_3K] * p_row[k];
            if !(k >= 2 && is_marker[c][k]) {
                let d = cur * prev.conj() * derot * sc;
                demap_max_log(d, bps, inv_sigma2, &mut llrs);
            }
            prev = cur;
        }
    }

    let frame = decode_frame_llrs(bw, level, &llrs, 10)?;

    // Approximate SNR from differential marker variance (for DPSK, var(d) ~ 2/SNR_sym)
    let snr_sym = (2.0 / sigma2).max(1e-3);
    let total_bw = (nc as f32) * 93.75;
    let snr_2500 = 10.0 * (snr_sym * total_bw / 2_500.0).max(1e-6).log10();
    let snr_db = snr_2500 - (9.4 - spec.papr_db());

    Some(PskDecoded {
        bw,
        level,
        frame,
        start_sample_3k: start_t,
        cfo_hz,
        snr_db,
    })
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
    fn roundtrip_psk_levels_across_bandwidths() {
        let cases = [
            (Bandwidth::Bw500, 4u8),   // DBPSK, 2 carriers, RC
            (Bandwidth::Bw500, 5u8),   // DQPSK, 2 carriers, RC
            (Bandwidth::Bw500, 6u8),   // DQPSK, 3 carriers (0,11,21 stagger), RRC2
            (Bandwidth::Bw2300, 5u8),  // DQPSK, 3 carriers, RC
            (Bandwidth::Bw2300, 7u8),  // DQPSK, 6 carriers, RRC2
            (Bandwidth::Bw2300, 9u8),  // DQPSK, 10 carriers, RRC1
            (Bandwidth::Bw2750, 10u8), // DQPSK, 13 carriers, RRC1
        ];
        let payload = b"HELLO VARA PSK FROM HL2-RS!";
        for (bw, lvl) in cases {
            let f = bw.record(lvl).frame_bytes();
            let raw = pack_data_frame(f, payload, CtrlFormat::F2, false, 1, None, 0x5A);
            let mut audio = vec![0.0_f32; 2_400];
            audio.extend(modulate_psk_48k(bw, lvl, &[&raw]));
            audio.extend(vec![0.0_f32; 2_400]);

            let mut fe = VaraFrontend::new(InputRate::Hz48000);
            let mut bb = fe.convert_all(&audio);
            add_cfo_and_awgn(&mut bb, 15.0, 0.25, 0x7777_0000 + (lvl as u64));

            let hits = scan_psk_level(&bb, bw, lvl);
            assert_eq!(hits.len(), 1, "failed PSK decode for {bw:?} L{lvl}");
            let parsed = parse_data_frame(&hits[0].frame.bytes, Some(0x5A)).expect("parse data");
            assert_eq!(parsed.payload, payload);
            assert!(
                (hits[0].cfo_hz - 15.0).abs() < 3.0,
                "cfo {}",
                hits[0].cfo_hz
            );
        }
    }
}
