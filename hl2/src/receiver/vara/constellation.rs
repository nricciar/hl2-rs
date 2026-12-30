//! VARA HF constellations, Gray maps, and Max-Log soft LLR demappers.
//!
//! Reference: SPEEDBIRD VARA HF Protocol Specification §PHY "Bit-to-symbol
//! mapping and constellations".
//!
//! LLR convention throughout `vara`: positive LLR favors bit `0`, negative LLR
//! favors bit `1` (`LLR = ln(P(b=0) / P(b=1))`).

use std::f32::consts::FRAC_1_SQRT_2;

use num_complex::Complex32;

/// FSK Gray map: data value `v` (`0..16`) -> tone index `t` (`0..16`).
/// 8-FSK uses the first 8 entries.
pub const FSK_GRAY: [usize; 16] = [0, 1, 3, 2, 7, 6, 4, 5, 15, 14, 12, 13, 8, 9, 11, 10];

/// BPSK constellation (`bps = 1`): `0 -> +1`, `1 -> -1`.
pub const BPSK: [Complex32; 2] = [Complex32::new(1.0, 0.0), Complex32::new(-1.0, 0.0)];

/// QPSK constellation (`bps = 2`, Gray): `0 -> 1, 1 -> j, 2 -> -j, 3 -> -1`.
pub const QPSK: [Complex32; 4] = [
    Complex32::new(1.0, 0.0),
    Complex32::new(0.0, 1.0),
    Complex32::new(0.0, -1.0),
    Complex32::new(-1.0, 0.0),
];

/// 8PSK constellation (`bps = 3`, Gray): 0°, 45°, 135°, 90°, 315°, 270°, 180°, 225°.
pub const PSK8: [Complex32; 8] = [
    Complex32::new(1.0, 0.0),
    Complex32::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2),
    Complex32::new(-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
    Complex32::new(0.0, 1.0),
    Complex32::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
    Complex32::new(0.0, -1.0),
    Complex32::new(-1.0, 0.0),
    Complex32::new(-FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
];

const QAM16_AXIS: [f32; 4] = [-0.777_817_5, -0.259_272_5, 0.777_817_5, 0.259_272_5];

const fn build_qam16() -> [Complex32; 16] {
    let mut out = [Complex32::new(0.0, 0.0); 16];
    let mut v = 0usize;
    while v < 16 {
        out[v] = Complex32::new(QAM16_AXIS[v >> 2], QAM16_AXIS[v & 3]);
        v += 1;
    }
    out
}

/// 16QAM constellation (`bps = 4`, peak `|z| = 1.1`).
pub const QAM16: [Complex32; 16] = build_qam16();

const QAM32_B: [f32; 3] = [0.212_132_0, 0.636_396_1, 1.060_660_2];

const fn build_qam32() -> [Complex32; 32] {
    const Q1: [(usize, usize); 8] = [
        (0, 0),
        (1, 0),
        (1, 2),
        (2, 0),
        (0, 1),
        (1, 1),
        (0, 2),
        (2, 1),
    ];
    let mut out = [Complex32::new(0.0, 0.0); 32];
    let mut i = 0usize;
    while i < 8 {
        let re = QAM32_B[Q1[i].0];
        let im = QAM32_B[Q1[i].1];
        out[i] = Complex32::new(re, im);
        out[i + 8] = Complex32::new(re, -im);
        out[i + 16] = Complex32::new(-re, im);
        out[i + 24] = Complex32::new(-re, -im);
        i += 1;
    }
    out
}

/// 32QAM cross constellation (`bps = 5`).
pub const QAM32: [Complex32; 32] = build_qam32();

/// Return the constellation slice for `bps` (`1..=5`).
pub fn constellation(bps: usize) -> &'static [Complex32] {
    match bps {
        1 => &BPSK,
        2 => &QPSK,
        3 => &PSK8,
        4 => &QAM16,
        5 => &QAM32,
        _ => panic!("unsupported bps {bps}"),
    }
}

/// Generic Max-Log soft demapper for complex observation `z` with noise
/// variance `sigma2` (`E[|n|^2]`, i.e. 2*sigma_per_dim^2) and constellation `pts`.
///
/// Appends `bps` LLRs (MSB first, positive = bit 0) into `out`.
/// Uses `LLR_b = (min_{v: bit=1} |z - c_v|^2 - min_{v: bit=0} |z - c_v|^2) / sigma2`.
#[inline]
pub fn demap_max_log(z: Complex32, bps: usize, inv_sigma2: f32, out: &mut Vec<f32>) {
    let pts = constellation(bps);
    let mut d0 = [f32::INFINITY; 5];
    let mut d1 = [f32::INFINITY; 5];
    for (v, &c) in pts.iter().enumerate() {
        let dist2 = (z - c).norm_sqr();
        for bit_idx in 0..bps {
            let shift = bps - 1 - bit_idx;
            if ((v >> shift) & 1) == 0 {
                if dist2 < d0[bit_idx] {
                    d0[bit_idx] = dist2;
                }
            } else if dist2 < d1[bit_idx] {
                d1[bit_idx] = dist2;
            }
        }
    }
    for bit_idx in 0..bps {
        let llr = ((d1[bit_idx] - d0[bit_idx]) * inv_sigma2).clamp(-20.0, 20.0);
        out.push(llr);
    }
}

/// Soft Max-Log demapper for non-coherent M-FSK tone energies `energies[0..M]`
/// (indexed by tone index `t = 0..M`, normalized by noise power `noise_power`).
///
/// Uses `LLR_b = (max_{v: bit=0} E[GRAY[v]] - max_{v: bit=1} E[GRAY[v]]) / noise_power`
/// (with linear-in-energy or amplitude metric; normalized energy matches non-coherent
/// Rayleigh/Rician log-likelihood ratio well at low SNR).
#[inline]
pub fn demap_fsk_energies(energies: &[f32], bps: usize, noise_power: f32, out: &mut Vec<f32>) {
    let m = 1usize << bps;
    debug_assert_eq!(energies.len(), m);
    let inv_n = 1.0 / noise_power.max(1e-12);
    let mut max0 = [f32::NEG_INFINITY; 4];
    let mut max1 = [f32::NEG_INFINITY; 4];
    for v in 0..m {
        let e = energies[FSK_GRAY[v]];
        for bit_idx in 0..bps {
            let shift = bps - 1 - bit_idx;
            if ((v >> shift) & 1) == 0 {
                if e > max0[bit_idx] {
                    max0[bit_idx] = e;
                }
            } else if e > max1[bit_idx] {
                max1[bit_idx] = e;
            }
        }
    }
    for bit_idx in 0..bps {
        let llr = ((max0[bit_idx] - max1[bit_idx]) * inv_n).clamp(-20.0, 20.0);
        out.push(llr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demap_recovers_all_points_cleanly() {
        for bps in 1..=5 {
            let pts = constellation(bps);
            for (v, &pt) in pts.iter().enumerate() {
                let mut llrs = Vec::new();
                demap_max_log(pt, bps, 4.0, &mut llrs);
                assert_eq!(llrs.len(), bps);
                let mut got = 0usize;
                for &l in &llrs {
                    got = (got << 1) | if l < 0.0 { 1 } else { 0 };
                }
                assert_eq!(got, v, "bps={bps} point {v}");
            }
        }
    }
}
