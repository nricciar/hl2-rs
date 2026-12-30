//! Lazily computed VARA HF fixed sequences (seed 292) and per-record tables (seed 43).
//!
//! Reference: SPEEDBIRD VARA HF Protocol Specification §PHY "Fixed sequences"
//! and "Per-record tables".

use std::f32::consts::TAU;
use std::sync::OnceLock;

use num_complex::Complex32;

use super::params::{Bandwidth, LevelSpec, Waveform};
use super::rnd::VbRnd;

/// Fixed sequences derived from `stream(292.0)` (whitening, PSK & OFDM phasors).
pub struct FixedSequences {
    /// 150,000 whitening bits (`0` or `1`).
    pub whitening: Vec<u8>,
    /// PSK phasor indices `Ip[c][k]` (`13 × 471`, values `0..=128`).
    pub psk_phasor_idx: Vec<[u8; 471]>,
    /// PSK complex phasors `P[c][k] = exp(j 2π Ip[c][k] / 128)`.
    pub psk_phasor: Vec<[Complex32; 471]>,
    /// OFDM phasor indices `Io[b][r]` (`128 × 469`, values `0..=128`).
    pub ofdm_phasor_idx: Vec<[u8; 469]>,
    /// OFDM complex phasors `Po[b][r] = exp(j 2π Io[b][r] / 128)`.
    pub ofdm_phasor: Vec<[Complex32; 469]>,
}

#[inline]
fn phasor_from_idx(idx: u8) -> Complex32 {
    let angle = TAU * ((idx & 0x7F) as f32) / 128.0;
    Complex32::new(angle.cos(), angle.sin())
}

impl FixedSequences {
    fn build() -> Self {
        // 1. Whitening w[0..150_000]
        let mut r = VbRnd::stream(292.0);
        let mut whitening = Vec::with_capacity(150_000);
        for _ in 0..150_000 {
            whitening.push(r.draw(2) as u8);
        }

        // 2. PSK phasor index Ip[0..13][0..471]
        let mut r = VbRnd::stream(292.0);
        let mut psk_phasor_idx = vec![[0u8; 471]; 13];
        for c in 0..13 {
            for k in 0..411 {
                psk_phasor_idx[c][k] = r.draw(129) as u8;
            }
        }
        for c in 0..13 {
            for k in 411..471 {
                psk_phasor_idx[c][k] = r.draw(129) as u8;
            }
        }
        let psk_phasor = psk_phasor_idx
            .iter()
            .map(|row| {
                let mut out = [Complex32::new(0.0, 0.0); 471];
                for (k, &idx) in row.iter().enumerate() {
                    out[k] = phasor_from_idx(idx);
                }
                out
            })
            .collect();

        // 3. OFDM phasor index Io[0..128][0..469]
        let mut r = VbRnd::stream(292.0);
        let mut ofdm_phasor_idx = vec![[0u8; 469]; 128];
        for b in 0..128 {
            for row in 0..409 {
                ofdm_phasor_idx[b][row] = r.draw(129) as u8;
            }
        }
        for b in 0..128 {
            for row in 409..469 {
                ofdm_phasor_idx[b][row] = r.draw(129) as u8;
            }
        }
        let ofdm_phasor = ofdm_phasor_idx
            .iter()
            .map(|row| {
                let mut out = [Complex32::new(0.0, 0.0); 469];
                for (i, &idx) in row.iter().enumerate() {
                    out[i] = phasor_from_idx(idx);
                }
                out
            })
            .collect();

        Self {
            whitening,
            psk_phasor_idx,
            psk_phasor,
            ofdm_phasor_idx,
            ofdm_phasor,
        }
    }
}

/// Global singleton for seed-292 fixed sequences.
pub fn fixed_sequences() -> &'static FixedSequences {
    static FIXED: OnceLock<FixedSequences> = OnceLock::new();
    FIXED.get_or_init(FixedSequences::build)
}

/// Hopped M-FSK per-record hop bases and 24 pilot positions.
#[derive(Debug, Clone)]
pub struct FskGrid {
    /// Hop base bin for each of the `S - 1` frame symbols.
    pub hop: Vec<usize>,
    /// 24 `(symbol_index, pilot_tone_index)` pairs in symbol order.
    pub pilots: Vec<(usize, usize)>,
    /// Lookup table: `pilot_at[sym] = Some(tone_idx)` if `sym` is a pilot symbol.
    pub pilot_at: Vec<Option<usize>>,
}

/// Waveform-specific per-record table.
#[derive(Debug, Clone)]
pub enum WaveformTable {
    Fsk(FskGrid),
    /// Marker positions per carrier (`v` values from spec; PSK uses `k = v`, OFDM uses `r = v - 2`).
    Markers(Vec<Vec<usize>>),
}

/// Per-record interleaver and waveform tables for one `(Bandwidth, level 1..=17)`.
#[derive(Debug, Clone)]
pub struct RecordTable {
    pub chan_perm: Vec<usize>,
    pub turbo_perm: Vec<usize>,
    pub waveform: WaveformTable,
}

fn perm(r: &mut VbRnd, n: usize) -> Vec<usize> {
    let mut seen = vec![false; n];
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let v = r.draw(n);
        if !seen[v] {
            seen[v] = true;
            out.push(v);
        }
    }
    out
}

fn build_record_table(r: &mut VbRnd, spec: &LevelSpec) -> RecordTable {
    let n = spec.n_coded_bits();
    let k = spec.k;
    let chan_perm = perm(r, n);
    let turbo_perm = perm(r, k);

    let waveform = match spec.waveform {
        Waveform::Fsk {
            first_bin,
            last_bin,
            step,
            ..
        } => {
            let n_sym = spec.s - 1;
            let nb = last_bin - first_bin + 1;
            let m = if step > 1 { nb / step + 1 } else { nb };
            let mut hop = Vec::with_capacity(n_sym);
            for i in 0..n_sym {
                let offset = if step > 1 && i % 2 == 0 { 1 } else { 0 };
                hop.push(first_bin + offset + step * r.draw(m));
            }
            let inc: f32 = ((spec.s - 2) as f32) / 24.0_f32;
            let mut acc: f32 = 1.0_f32;
            let mut rows = Vec::with_capacity(24);
            for _ in 0..24 {
                acc += inc;
                rows.push(acc as usize);
            }
            let scale = (1usize << spec.bps) / 8;
            let mut pilots = Vec::with_capacity(24);
            let mut pilot_at = vec![None; n_sym];
            for row in rows {
                let sym_idx = row - 2;
                let tone_idx = scale * r.draw(8);
                pilots.push((sym_idx, tone_idx));
                pilot_at[sym_idx] = Some(tone_idx);
            }
            WaveformTable::Fsk(FskGrid {
                hop,
                pilots,
                pilot_at,
            })
        }
        Waveform::Psk {
            carriers_hz,
            markers,
            ..
        } => {
            let nc = carriers_hz.len();
            let mut marker_pos = Vec::with_capacity(nc);
            for _ in 0..nc {
                let mut row = Vec::with_capacity(markers);
                while row.len() < markers {
                    let v = 5 + r.draw(spec.s - 8);
                    if !row.contains(&v) {
                        row.push(v);
                    }
                }
                marker_pos.push(row);
            }
            WaveformTable::Markers(marker_pos)
        }
        Waveform::OfdmDpsk {
            num_carriers,
            markers,
            ..
        } => {
            let mut marker_pos = Vec::with_capacity(num_carriers);
            for _ in 0..num_carriers {
                let mut row = Vec::with_capacity(markers);
                while row.len() < markers {
                    let v = 5 + r.draw(spec.s - 8);
                    if !row.contains(&v) {
                        row.push(v);
                    }
                }
                marker_pos.push(row);
            }
            WaveformTable::Markers(marker_pos)
        }
        Waveform::OfdmQam {
            first_bin,
            num_carriers,
            markers,
        } => {
            let m = (spec.s - 3) / 8;
            let mut marker_pos = Vec::with_capacity(num_carriers);
            for c in 0..num_carriers {
                let mut row = Vec::with_capacity(markers);
                while row.len() < markers {
                    let v = 3 + ((first_bin + c) % 2) + 8 * r.draw(m);
                    if !row.contains(&v) {
                        row.push(v);
                    }
                }
                marker_pos.push(row);
            }
            WaveformTable::Markers(marker_pos)
        }
    };

    RecordTable {
        chan_perm,
        turbo_perm,
        waveform,
    }
}

fn build_bandwidth_tables(bw: Bandwidth) -> Vec<RecordTable> {
    let mut r = VbRnd::stream(43.0);
    bw.records()
        .iter()
        .map(|spec| build_record_table(&mut r, spec))
        .collect()
}

/// Lazily initialized per-record tables for a bandwidth (17 entries, index `level - 1`).
pub fn bandwidth_tables(bw: Bandwidth) -> &'static [RecordTable] {
    static T500: OnceLock<Vec<RecordTable>> = OnceLock::new();
    static T2300: OnceLock<Vec<RecordTable>> = OnceLock::new();
    static T2750: OnceLock<Vec<RecordTable>> = OnceLock::new();
    match bw {
        Bandwidth::Bw500 => T500.get_or_init(|| build_bandwidth_tables(Bandwidth::Bw500)),
        Bandwidth::Bw2300 => T2300.get_or_init(|| build_bandwidth_tables(Bandwidth::Bw2300)),
        Bandwidth::Bw2750 => T2750.get_or_init(|| build_bandwidth_tables(Bandwidth::Bw2750)),
    }
}

/// Fetch the per-record table for `(bw, level 1..=17)`.
pub fn record_table(bw: Bandwidth, level: u8) -> &'static RecordTable {
    &bandwidth_tables(bw)[(level - 1) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_whitening_and_ofdm_phasor_vectors() {
        let fx = fixed_sequences();
        assert_eq!(fx.whitening.len(), 150_000);
        let ones: usize = fx.whitening.iter().map(|&b| b as usize).sum();
        assert_eq!(ones, 75_086);

        let first64: String = fx.whitening[..64]
            .iter()
            .map(|&b| if b != 0 { '1' } else { '0' })
            .collect();
        assert_eq!(
            first64,
            "1110101011111110000110000010111001011110001101100000111110101111"
        );

        assert_eq!(
            &fx.ofdm_phasor_idx[8][..16],
            &[
                75, 119, 91, 111, 11, 97, 51, 65, 35, 12, 124, 43, 59, 100, 55, 76
            ]
        );
    }

    #[test]
    fn spec_record1_perms_and_2300_pilots() {
        for bw in Bandwidth::ALL {
            let t1 = record_table(bw, 1);
            assert_eq!(
                &t1.chan_perm[..10],
                &[122, 33, 200, 280, 154, 22, 48, 158, 224, 172]
            );
            assert_eq!(
                &t1.turbo_perm[..10],
                &[49, 32, 35, 46, 43, 72, 66, 8, 22, 92]
            );
        }

        let t2300_1 = record_table(Bandwidth::Bw2300, 1);
        match &t2300_1.waveform {
            WaveformTable::Fsk(grid) => {
                assert_eq!(grid.pilots.len(), 24);
                assert_eq!(
                    &grid.pilots[..6],
                    &[(4, 0), (9, 4), (14, 4), (19, 4), (24, 0), (29, 5)]
                );
            }
            _ => panic!("expected FSK grid"),
        }
    }
}
