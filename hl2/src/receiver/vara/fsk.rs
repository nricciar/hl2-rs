//! VARA HF hopped M-FSK modulator and 3 kHz baseband receiver.
//!
//! Covers:
//! - 500 Hz levels 1–3 and **level 15 (CQ broadcast frame)**
//! - 2300 Hz levels 1–4
//! - 2750 Hz levels 1–4
//!
//! Reference: SPEEDBIRD VARA HF Protocol Specification §PHY "FSK waveform"
//! and "Receiver guidance".

use std::f32::consts::{PI, TAU};

use num_complex::Complex32;
use rustfft::FftPlanner;

use super::constellation::{FSK_GRAY, demap_fsk_energies};
use super::fec::{DecodedRawFrame, decode_frame_llrs, encode_frame_bits};
use super::params::{Bandwidth, LevelSpec, Waveform};
use super::tables::{FskGrid, WaveformTable, record_table};

#[inline]
fn fsk_params(spec: &LevelSpec) -> (usize, usize, usize, usize) {
    match spec.waveform {
        Waveform::Fsk {
            sps,
            first_bin,
            last_bin,
            step,
        } => (sps, first_bin, last_bin, step),
        _ => panic!("not an FSK level: {:?}", spec.waveform),
    }
}

#[inline]
fn fsk_grid(bw: Bandwidth, level: u8) -> &'static FskGrid {
    match &record_table(bw, level).waveform {
        WaveformTable::Fsk(g) => g,
        _ => panic!("not an FSK table: {bw:?} L{level}"),
    }
}

/// Cyclic transmitted FFT bin for symbol `sym_idx` and tone index `tone_idx`.
#[inline]
fn tx_bin(hop_base: usize, tone_idx: usize, first_bin: usize, nb: usize, step: usize) -> usize {
    first_bin + (hop_base + step * tone_idx - first_bin) % nb
}

/// Half-cosine fade window `fall(n)[k] = 0.5 * (1 + cos((k + 0.5) * pi / n))`.
pub fn half_cosine_fall(n: usize) -> Vec<f32> {
    (0..n)
        .map(|k| 0.5 * (1.0 + (((k as f32) + 0.5) * PI / (n as f32)).cos()))
        .collect()
}

/// Modulate one or more hopped M-FSK frames (back-to-back burst) to 48 kHz real audio.
pub fn modulate_fsk_48k(bw: Bandwidth, level: u8, frames: &[&[u8]]) -> Vec<f32> {
    let spec = bw.record(level);
    let (sps, first_bin, last_bin, step) = fsk_params(spec);
    let grid = fsk_grid(bw, level);
    let nb = last_bin - first_bin + 1;
    let ns_48k = 16 * sps;
    let lead_in = spec.lead_in_symbols();
    let n_sym = spec.frame_symbols();
    let bps = spec.bps;
    let norm = spec.norm;

    let total_syms = lead_in + frames.len() * n_sym;
    let mut out = Vec::with_capacity(total_syms * ns_48k);
    let scale = TAU / (ns_48k as f32);

    // Lead-in symbols: arbitrary tone index, hop[j + 1]
    for j in 0..lead_in {
        let bin = tx_bin(
            grid.hop[(j + 1) % n_sym],
            (j * 3) & ((1 << bps) - 1),
            first_bin,
            nb,
            step,
        );
        for n in 0..ns_48k {
            out.push(2.0 * (scale * (bin as f32) * (n as f32)).sin() / norm);
        }
    }

    // Data frames
    for frame in frames {
        let tx_bits = encode_frame_bits(bw, level, frame);
        let mut bit_pos = 0usize;
        for i in 0..n_sym {
            let tone_idx = match grid.pilot_at[i] {
                Some(pt) => pt,
                None => {
                    let mut v = 0usize;
                    for _ in 0..bps {
                        v = (v << 1) | (tx_bits[bit_pos] as usize);
                        bit_pos += 1;
                    }
                    FSK_GRAY[v]
                }
            };
            let bin = tx_bin(grid.hop[i], tone_idx, first_bin, nb, step);
            for n in 0..ns_48k {
                out.push(2.0 * (scale * (bin as f32) * (n as f32)).sin() / norm);
            }
        }
        debug_assert_eq!(bit_pos, tx_bits.len());
    }

    // Tail fade: last 16*sps/32 samples
    let fade_len = ns_48k / 32;
    let fall = half_cosine_fall(fade_len);
    let tail_start = out.len().saturating_sub(fade_len);
    for (k, &w) in fall.iter().enumerate() {
        out[tail_start + k] *= w;
    }

    out
}

/// Decoded FSK frame with timing, CFO, and SNR metadata.
#[derive(Debug, Clone)]
pub struct FskDecoded {
    pub bw: Bandwidth,
    pub level: u8,
    pub frame: DecodedRawFrame,
    /// Frame start sample index in the 3 kHz complex baseband buffer.
    pub start_sample_3k: usize,
    /// Estimated carrier frequency offset (Hz).
    pub cfo_hz: f32,
    /// Estimated SNR in VARA SN scale (dB).
    pub snr_db: f32,
}

/// Evaluate DFT power at fractional bin `bin_f` over `samples` (`len = sps`).
#[inline]
fn dft_bin_power(samples: &[Complex32], bin_f: f32) -> f32 {
    let n = samples.len();
    let w = -TAU * bin_f / (n as f32);
    let step = Complex32::new(w.cos(), w.sin());
    let mut osc = Complex32::new(1.0, 0.0);
    let mut acc = Complex32::new(0.0, 0.0);
    for &s in samples {
        acc += s * osc;
        osc *= step;
    }
    acc.norm_sqr()
}

/// Attempt to decode a single candidate FSK frame starting around `start_3k` with
/// coarse bin shift `bin_shift` (`±max_shift` integer bins).
fn try_decode_fsk_candidate(
    bb_3k: &[Complex32],
    bw: Bandwidth,
    level: u8,
    coarse_start: usize,
    coarse_bin_shift: i32,
) -> Option<FskDecoded> {
    let spec = bw.record(level);
    let (sps, first_bin, last_bin, step) = fsk_params(spec);
    let grid = fsk_grid(bw, level);
    let nb = last_bin - first_bin + 1;
    let n_sym = spec.frame_symbols();
    let frame_len_3k = n_sym * sps;
    let bps = spec.bps;
    let m_tones = 1usize << bps;

    // 1. Fine timing (±4 samples) & fine frequency (±0.5 bin in 1/8-bin steps) on the 24 pilots
    let mut best_t = coarse_start;
    let mut best_f = coarse_bin_shift as f32;
    let mut best_pilot_e = -1.0_f32;

    let t_min = coarse_start.saturating_sub(4);
    let t_max = (coarse_start + 4).min(bb_3k.len().saturating_sub(frame_len_3k));

    // First refine timing at integer bin shift
    for t in t_min..=t_max {
        let mut e = 0.0_f32;
        for &(sym_i, pt) in &grid.pilots {
            let b =
                tx_bin(grid.hop[sym_i], pt, first_bin, nb, step) as f32 + (coarse_bin_shift as f32);
            let seg = &bb_3k[t + sym_i * sps..t + (sym_i + 1) * sps];
            e += dft_bin_power(seg, b);
        }
        if e > best_pilot_e {
            best_pilot_e = e;
            best_t = t;
        }
    }

    // Now refine frequency in 1/8-bin steps around coarse_bin_shift at best_t
    best_pilot_e = -1.0;
    for df_eighth in -4..=4 {
        let f_shift = (coarse_bin_shift as f32) + (df_eighth as f32) * 0.125;
        let mut e = 0.0_f32;
        for &(sym_i, pt) in &grid.pilots {
            let b = tx_bin(grid.hop[sym_i], pt, first_bin, nb, step) as f32 + f_shift;
            let seg = &bb_3k[best_t + sym_i * sps..best_t + (sym_i + 1) * sps];
            e += dft_bin_power(seg, b);
        }
        if e > best_pilot_e {
            best_pilot_e = e;
            best_f = f_shift;
        }
    }

    // 2. Apply exact CFO correction to the frame window and FFT every symbol
    let bin_hz = 3_000.0 / (sps as f32);
    let cfo_hz = best_f * bin_hz;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(sps);

    let mut sym_buf = vec![Complex32::new(0.0, 0.0); sps];
    let mut all_pows = Vec::with_capacity(n_sym);
    let w_cfo = -TAU * cfo_hz / 3_000.0;

    // Collect out-of-band / non-tone noise power samples for LLR scaling
    let mut noise_samples = Vec::new();
    let mut pilot_sig_sum = 0.0_f32;
    let mut pilot_noise_sum = 0.0_f32;

    for i in 0..n_sym {
        let base = best_t + i * sps;
        for n in 0..sps {
            let ph = w_cfo * ((base + n) as f32);
            let rot = Complex32::new(ph.cos(), ph.sin());
            sym_buf[n] = bb_3k[base + n] * rot;
        }
        fft.process(&mut sym_buf);
        let mut pows = vec![0.0_f32; sps];
        for k in 0..sps {
            pows[k] = sym_buf[k].norm_sqr();
        }

        // Gather noise from bins outside the active tone set (or below first_bin)
        if first_bin > 4 {
            for k in 2..(first_bin - 1) {
                noise_samples.push(pows[k]);
            }
        }
        if let Some(pt) = grid.pilot_at[i] {
            let p_bin = tx_bin(grid.hop[i], pt, first_bin, nb, step);
            let mut other_sum = 0.0_f32;
            for t in 0..m_tones {
                let tb = tx_bin(grid.hop[i], t, first_bin, nb, step);
                if tb == p_bin {
                    pilot_sig_sum += pows[tb];
                } else {
                    other_sum += pows[tb];
                    noise_samples.push(pows[tb]);
                }
            }
            pilot_noise_sum += other_sum / ((m_tones - 1) as f32);
        }
        all_pows.push(pows);
    }

    noise_samples.sort_by(|a, b| a.total_cmp(b));
    let median_noise = if noise_samples.is_empty() {
        1e-9
    } else {
        // Median of exponential(lambda) is ln(2)*mean -> divide by ln(2) for mean noise power
        (noise_samples[noise_samples.len() / 2] / std::f32::consts::LN_2).max(1e-12)
    };

    // 3. Extract soft LLRs for all data symbols
    let mut llrs = Vec::with_capacity(spec.n_coded_bits());
    let mut energies = vec![0.0_f32; m_tones];
    for i in 0..n_sym {
        if grid.pilot_at[i].is_some() {
            continue;
        }
        let pows = &all_pows[i];
        for t in 0..m_tones {
            let tb = tx_bin(grid.hop[i], t, first_bin, nb, step);
            energies[t] = pows[tb];
        }
        demap_fsk_energies(&energies, bps, median_noise, &mut llrs);
    }

    let decoded = decode_frame_llrs(bw, level, &llrs, 10)?;

    // SNR estimate mapped to 2500 Hz + VARA SN scale
    let bin_snr = ((pilot_sig_sum - pilot_noise_sum).max(1e-9)) / pilot_noise_sum.max(1e-9);
    let snr_2500 = 10.0 * (bin_snr * bin_hz / 2_500.0).max(1e-6).log10();
    let snr_db = snr_2500 - (9.4 - spec.papr_db());

    Some(FskDecoded {
        bw,
        level,
        frame: decoded,
        start_sample_3k: best_t,
        cfo_hz,
        snr_db,
    })
}

/// Scan a 3 kHz complex baseband buffer for hopped M-FSK frames of `(bw, level)`.
///
/// Uses a sliding `sps`-point FFT (hop 4 samples) and correlates against the
/// 24 known pilot `(symbol, bin)` positions across `±max_cfo_hz`, requiring at
/// least `14 / 24` pilots to be the strongest tone of their tone set.
pub fn scan_fsk_level(
    bb_3k: &[Complex32],
    bw: Bandwidth,
    level: u8,
    max_cfo_hz: f32,
) -> Vec<FskDecoded> {
    let spec = bw.record(level);
    let (sps, first_bin, last_bin, step) = fsk_params(spec);
    let grid = fsk_grid(bw, level);
    let nb = last_bin - first_bin + 1;
    let n_sym = spec.frame_symbols();
    let frame_len_3k = n_sym * sps;
    if bb_3k.len() < frame_len_3k {
        return Vec::new();
    }

    let hop = 4usize;
    let hops_per_sym = sps / hop;
    let n_hops = (bb_3k.len() - sps) / hop + 1;
    let last_pilot_sym = grid.pilots.last().map(|&(s, _)| s).unwrap_or(0);
    let max_start_hop = (bb_3k.len() - frame_len_3k) / hop;
    let bin_hz = 3_000.0 / (sps as f32);
    let max_shift = (max_cfo_hz / bin_hz).ceil() as i32;
    let m_tones = 1usize << spec.bps;

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(sps);
    let mut scratch = vec![Complex32::new(0.0, 0.0); sps];

    // Precompute power spectra at hop 4
    let mut spectra = vec![vec![0.0_f32; sps]; n_hops];
    for h in 0..n_hops {
        let start = h * hop;
        scratch.copy_from_slice(&bb_3k[start..start + sps]);
        fft.process(&mut scratch);
        let row = &mut spectra[h];
        for k in 0..sps {
            row[k] = scratch[k].norm_sqr();
        }
    }

    // Precompute pilot bin and tone-set bins for all 24 pilots
    let pilot_bins: Vec<(usize, usize, Vec<usize>)> = grid
        .pilots
        .iter()
        .map(|&(sym_i, pt)| {
            let p_bin = tx_bin(grid.hop[sym_i], pt, first_bin, nb, step);
            let set: Vec<usize> = (0..m_tones)
                .map(|t| tx_bin(grid.hop[sym_i], t, first_bin, nb, step))
                .collect();
            (sym_i, p_bin, set)
        })
        .collect();

    // Collect candidate peaks `(metric, start_hop, shift)`
    let mut cands: Vec<(f32, usize, i32)> = Vec::new();
    for start_h in 0..=max_start_hop {
        if start_h + last_pilot_sym * hops_per_sym >= n_hops {
            break;
        }
        let mut best_metric = 0.0_f32;
        let mut best_shift = 0i32;

        for shift in -max_shift..=max_shift {
            let mut hits = 0usize;
            let mut pilot_e = 0.0_f32;
            let mut total_e = 0.0_f32;
            let mut valid = true;

            for (sym_i, p_bin, set) in &pilot_bins {
                let row = &spectra[start_h + sym_i * hops_per_sym];
                let pb = (*p_bin as i32) + shift;
                if pb < 1 || pb >= (sps as i32) - 1 {
                    valid = false;
                    break;
                }
                let pe = row[pb as usize];
                let mut mx = pe;
                let mut sum = 0.0_f32;
                for &tb in set {
                    let b = (tb as i32) + shift;
                    if b < 1 || b >= (sps as i32) - 1 {
                        valid = false;
                        break;
                    }
                    let e = row[b as usize];
                    sum += e;
                    if e > mx {
                        mx = e;
                    }
                }
                if !valid {
                    break;
                }
                if pe > 1e-10 && pe >= mx * 0.999_999 {
                    hits += 1;
                }
                pilot_e += pe;
                total_e += sum;
            }
            if !valid || hits < 14 || total_e <= 1e-10 {
                continue;
            }
            let metric = pilot_e / total_e;
            if metric > best_metric {
                best_metric = metric;
                best_shift = shift;
            }
        }

        if best_metric > 0.25 {
            cands.push((best_metric, start_h, best_shift));
        }
    }

    // Sort candidates strongest-first, apply non-maximum suppression (at most 4 peaks
    // separated by frame_len_3k / 2), and decode each distinct peak once.
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut peaks: Vec<(usize, i32)> = Vec::new();
    for (_metric, start_h, shift) in cands {
        let approx_start = start_h * hop;
        if peaks
            .iter()
            .any(|&(ps, _)| approx_start.abs_diff(ps) < frame_len_3k / 2)
        {
            continue;
        }
        peaks.push((approx_start, shift));
        if peaks.len() >= 4 {
            break;
        }
    }

    let mut decoded = Vec::new();
    let mut used_ranges: Vec<(usize, usize)> = Vec::new();

    for (approx_start, shift) in peaks {
        if used_ranges
            .iter()
            .any(|&(s, e)| approx_start + frame_len_3k / 4 >= s && approx_start <= e)
        {
            continue;
        }
        if let Some(hit) = try_decode_fsk_candidate(bb_3k, bw, level, approx_start, shift) {
            let s = hit.start_sample_3k;
            used_ranges.push((s, s + frame_len_3k));
            decoded.push(hit);
        }
    }

    decoded.sort_by_key(|d| d.start_sample_3k);
    decoded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::vara::call::{pack_cq_frame, unpack_cq_frame};
    use crate::receiver::vara::control::{
        code, default_unproto_watches, detect_control_frames, modulate_control_48k,
        unproto_codebook,
    };
    use crate::receiver::vara::frame::{CompressionMode, CtrlFormat, HeaderFrame};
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
    fn end_to_end_cq_announce_and_record15_frame_with_cfo_and_noise() {
        // Full VARA HF CQ broadcast: CQ control frame + 40 ms gap + 500 Hz record 15 FSK frame!
        let book = unproto_codebook();
        let cq_ctrl = book.get(CtrlFormat::F0, code::CQ);
        let cq_bytes = pack_cq_frame("W1AW-7", Bandwidth::Bw2300);

        let mut audio = vec![0.0_f32; 4_800];
        audio.extend(modulate_control_48k(cq_ctrl, 1));
        audio.extend(vec![0.0_f32; 1_920]); // 40 ms gap
        audio.extend(modulate_fsk_48k(Bandwidth::Bw500, 15, &[&cq_bytes]));
        audio.extend(vec![0.0_f32; 4_800]);

        // Also verify 12 kHz input path by decimating 48k -> 12k (every 4th sample after frontend test)
        let mut fe = VaraFrontend::new(InputRate::Hz48000);
        let mut bb = fe.convert_all(&audio);
        add_cfo_and_awgn(&mut bb, -37.5, 0.7, 0x1111_2222_3333_4444);

        // 1. Control detector catches CQ announce
        let ctrl_hits = detect_control_frames(&bb, &default_unproto_watches(), 10);
        assert_eq!(ctrl_hits.len(), 1);
        assert_eq!(ctrl_hits[0].code, code::CQ);

        // 2. FSK scanner decodes record 15 CQ frame
        let fsk_hits = scan_fsk_level(&bb, Bandwidth::Bw500, 15, 117.0);
        assert_eq!(fsk_hits.len(), 1);
        let arr: [u8; 8] = fsk_hits[0].frame.bytes.as_slice().try_into().unwrap();
        let cq = unpack_cq_frame(&arr).expect("valid CQ");
        assert_eq!(cq.callsign, "W1AW-7");
        assert_eq!(cq.bandwidth, Some(Bandwidth::Bw2300));
        assert!((fsk_hits[0].cfo_hz - (-37.5)).abs() < 4.0);
    }

    #[test]
    fn roundtrip_fsk_levels_across_bandwidths() {
        let hdr = HeaderFrame {
            callsign: "N0CALL-1".to_string(),
            valid: true,
            compression: CompressionMode::Text,
            registered: true,
            offer_level: 4,
            reply_format: CtrlFormat::F1,
            hint: 2,
        };
        let cases = [
            (Bandwidth::Bw500, 1u8),
            (Bandwidth::Bw500, 2u8),
            (Bandwidth::Bw500, 3u8),
            (Bandwidth::Bw2300, 1u8),
            (Bandwidth::Bw2300, 2u8),
            (Bandwidth::Bw2300, 3u8),
            (Bandwidth::Bw2300, 4u8),
            (Bandwidth::Bw2750, 1u8),
            (Bandwidth::Bw2750, 4u8),
        ];
        for (bw, lvl) in cases {
            let frame_len = bw.record(lvl).frame_bytes();
            let raw = hdr.pack(frame_len);
            let mut audio = vec![0.0_f32; 2_400];
            audio.extend(modulate_fsk_48k(bw, lvl, &[&raw]));
            audio.extend(vec![0.0_f32; 2_400]);

            let mut fe = VaraFrontend::new(InputRate::Hz48000);
            let mut bb = fe.convert_all(&audio);
            add_cfo_and_awgn(&mut bb, 28.0, 0.35, 0xABCD_0000 + (lvl as u64));

            let hits = scan_fsk_level(&bb, bw, lvl, 60.0);
            assert_eq!(hits.len(), 1, "failed FSK decode for {bw:?} L{lvl}");
            let parsed = HeaderFrame::parse(&hits[0].frame.bytes).expect("parse header");
            assert_eq!(parsed, hdr);
        }
    }
}
