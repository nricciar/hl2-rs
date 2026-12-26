//! LDPC(174,87) belief-propagation + Ordered Statistics Decoding (OSD) for JS8Call.
//!
//! Includes:
//! - [`bpdecode174`] / [`bpdecode174_soft`]: Sum-Product belief propagation over
//!   the Tanner graph (`MN` / `NM`), with `atanh` clamping against `±inf`/`NaN`
//!   saturation on strong signals and `zsave` soft-output accumulation across
//!   iterations.
//! - [`osd174`]: Bit-packed GF(2) Ordered Statistics Decoding (Order-0/1/2/3)
//!   using the 87×174 systematic generator matrix (`frame::generator_rows`),
//!   buying +1.5–2.5 dB of coding gain when BP fails to converge.
//!
//! On success the last 87 bits of the decoded 174-bit codeword are the
//! message (JS8 transmits parity first, message last).

use super::frame::generator_rows;
use super::ldpc_tables::{MN, NM};
use super::msg::check_crc;
use super::params::{BP_MAX_CHECKS, BP_MAX_ITERATIONS, K, M, N};

/// Belief-propagation decode a 174-bit LDPC codeword from float LLRs.
///
/// Writes the 87-bit message into `decoded` (as 0/1) and the hard
/// codeword (174 0/1 bits) into `cw`. Returns the number of hard errors
/// (bits where the hard decision disagrees with the LLR sign), or `-1`
/// if no valid codeword was found or the early-stopping criterion fired.
pub fn bpdecode174(llr: &[f32; N], decoded: &mut [i8; K], cw: &mut [i8; N]) -> i32 {
    let mut zsave = [0.0f32; N];
    bpdecode174_soft(llr, decoded, cw, &mut zsave)
}

/// Like [`bpdecode174`], and also writes the iteration-accumulated posterior
/// `zsave` (`Σ zn`) for downstream Ordered Statistics Decoding ([`osd174`]).
/// Oscillating trapping-set bits cancel toward zero while consistent bits
/// reinforce, yielding a cleaner bit-reliability ordering than raw channel LLRs.
pub fn bpdecode174_soft(
    llr: &[f32; N],
    decoded: &mut [i8; K],
    cw: &mut [i8; N],
    zsave: &mut [f32; N],
) -> i32 {
    const BP_MAX_ROWS: usize = 7;

    let mut tov: [[f32; BP_MAX_CHECKS]; N] = [[0.0; BP_MAX_CHECKS]; N];
    let mut toc: [[f32; BP_MAX_ROWS]; M] = [[0.0; BP_MAX_ROWS]; M];
    let mut tanhtoc: [[f32; BP_MAX_ROWS]; M] = [[0.0; BP_MAX_ROWS]; M];

    let mut zn = [0.0f32; N];
    zsave.fill(0.0);

    let mut ncnt: i32 = 0;
    let mut nclast: i32 = 0;

    // Initialize toc (messages from bits to checks).
    for i in 0..M {
        for j in 0..NM[i].valid {
            toc[i][j] = llr[NM[i].bits[j] as usize];
        }
    }

    for iter in 0..=BP_MAX_ITERATIONS {
        // Update bit log-likelihood ratios.
        for i in 0..N {
            let mut acc = llr[i];
            for k in 0..BP_MAX_CHECKS {
                acc += tov[i][k];
            }
            zn[i] = acc;
            zsave[i] += acc;
        }

        // Hard decision, syndrome.
        for i in 0..N {
            cw[i] = if zn[i] > 0.0 { 1 } else { 0 };
        }

        let mut ncheck: i32 = 0;
        for i in 0..M {
            let mut s: i32 = 0;
            for j in 0..NM[i].valid {
                s += cw[NM[i].bits[j] as usize] as i32;
            }
            if s % 2 != 0 {
                ncheck += 1;
            }
        }

        if ncheck == 0 {
            decoded.copy_from_slice(&cw[M..]);
            let mut nerr: i32 = 0;
            for i in 0..N {
                if (2 * cw[i] - 1) as f32 * llr[i] < 0.0 {
                    nerr += 1;
                }
            }
            return nerr;
        }

        // Early-stopping criterion.
        if iter > 0 {
            let nd = ncheck - nclast;
            if nd < 0 {
                ncnt = 0;
            } else {
                ncnt += 1;
            }
            if ncnt >= 5 && iter >= 10 && ncheck > 15 {
                return -1;
            }
        }
        nclast = ncheck;

        // Bit -> check messages.
        for i in 0..M {
            for j in 0..NM[i].valid {
                let ibj = NM[i].bits[j] as usize;
                let mut v = zn[ibj];
                for k in 0..BP_MAX_CHECKS {
                    if MN[ibj][k] as usize == i {
                        v -= tov[ibj][k];
                    }
                }
                toc[i][j] = v;
            }
        }

        // Check -> variable messages. Clamp `t` strictly inside (-1, +1) so
        // strong signals (|toc| > 19 where tanh rounds to ±1.0 in f32) never
        // produce ±inf/NaN through `atanh`.
        for i in 0..M {
            for j in 0..NM[i].valid {
                tanhtoc[i][j] = (-toc[i][j] / 2.0).tanh();
            }
        }

        for i in 0..N {
            for j in 0..BP_MAX_CHECKS {
                let ichk = MN[i][j] as usize;
                let mut t = 1.0f32;
                for k in 0..NM[ichk].valid {
                    if NM[ichk].bits[k] as usize != i {
                        t *= tanhtoc[ichk][k];
                    }
                }
                tov[i][j] = 2.0 * (-t).clamp(-0.999_999, 0.999_999).atanh();
            }
        }
    }

    -1
}

// ────────────────────────────────────────────────────────────────────────────
// Ordered Statistics Decoding (OSD) for LDPC(174, 87)

#[inline]
fn get_bit(words: &[u64; 3], col: usize) -> u8 {
    ((words[col / 64] >> (col % 64)) & 1) as u8
}

#[inline]
fn set_bit(words: &mut [u64; 3], col: usize) {
    words[col / 64] |= 1u64 << (col % 64);
}

#[inline]
fn xor_words(a: &[u64; 3], b: &[u64; 3]) -> [u64; 3] {
    [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2]]
}

#[inline]
fn is_zero_words(w: &[u64; 3]) -> bool {
    (w[0] | w[1] | w[2]) == 0
}

/// Weighted reliability distance of candidate codeword `cand` against the
/// channel hard decision `rx_hard` (bit-packed in permuted order) with
/// per-position weights `abs_llr`.
#[inline]
fn weighted_dist(cand: &[u64; 3], rx_hard: &[u64; 3], abs_llr: &[f32; N]) -> f32 {
    let diff = xor_words(cand, rx_hard);
    let mut d = 0.0f32;
    for (w_idx, &word) in diff.iter().enumerate() {
        let mut x = word;
        let base = w_idx * 64;
        while x != 0 {
            let tz = x.trailing_zeros() as usize;
            let pos = base + tz;
            if pos < N {
                d += abs_llr[pos];
            }
            x &= x - 1;
        }
    }
    d
}

/// Ordered Statistics Decoding (Order-0, Order-1, Order-2, and optional
/// pruned Order-3) for JS8's LDPC(174,87) code.
///
/// * `llr`: channel LLRs (used for distance scoring and hard-error count).
/// * `rel`: reliability vector used to rank bits into the Most Reliable Basis
///   (pass `zsave` from [`bpdecode174_soft`] or `llr`).
/// * `depth`: `1` (Order-1), `2` (Order-2, ~3,741 tests, <1 ms), or `3`
///   (Order-2 + pruned Order-3 over the 18 least-reliable MRB bits).
///
/// To keep the false-positive rate under CRC-12 negligible (`< 10^-6`), OSD
/// finds the **global minimum weighted-distance codeword** per order first and
/// checks CRC-12 + distance ratio (`d_min / sum(|llr|) < 0.28`) + hard-error
/// budget (`nerr <= 44`) only on the distance winners.
///
/// Returns `Some(nerr)` on a valid CRC-12-passing non-zero codeword, writing
/// `decoded` (87 message bits) and `cw` (174 codeword bits).
pub fn osd174(
    llr: &[f32; N],
    rel: &[f32; N],
    depth: u8,
    decoded: &mut [i8; K],
    cw: &mut [i8; N],
) -> Option<i32> {
    // 1. Sort column indices 0..174 by descending reliability |rel[i]|.
    let mut order: [usize; N] = core::array::from_fn(|i| i);
    order.sort_unstable_by(|&a, &b| rel[b].abs().total_cmp(&rel[a].abs()));

    // 2. Permute generator matrix G (87 × 174) into column order `order`.
    let gen_rows = generator_rows();
    let mut g: [[u64; 3]; K] = [[0u64; 3]; K];
    for r in 0..K {
        for (new_col, &orig_col) in order.iter().enumerate() {
            if get_bit(&gen_rows[r], orig_col) != 0 {
                set_bit(&mut g[r], new_col);
            }
        }
    }

    // 3. GF(2) Gauss-Jordan elimination to find the 87 Most Reliable
    //    linearly independent Basis (MRB) columns. If column `col` has no
    //    pivot in rows `col..K`, swap it with the next column to the right
    //    that does (preserving descending reliability within both MRB and
    //    non-MRB halves).
    let mut perm = order;
    for pivot_col in 0..K {
        let mut found_row = None;
        let mut src_col = pivot_col;
        while src_col < N {
            for r in pivot_col..K {
                if get_bit(&g[r], src_col) != 0 {
                    found_row = Some(r);
                    break;
                }
            }
            if found_row.is_some() {
                break;
            }
            src_col += 1;
        }
        let pivot_row = found_row?;
        if src_col != pivot_col {
            // Swap columns `pivot_col` and `src_col` across all K rows + perm.
            perm.swap(pivot_col, src_col);
            for row in &mut g {
                let b1 = get_bit(row, pivot_col);
                let b2 = get_bit(row, src_col);
                if b1 != b2 {
                    row[pivot_col / 64] ^= 1u64 << (pivot_col % 64);
                    row[src_col / 64] ^= 1u64 << (src_col % 64);
                }
            }
        }
        if pivot_row != pivot_col {
            g.swap(pivot_row, pivot_col);
        }
        let p_row = g[pivot_col];
        for r in 0..K {
            if r != pivot_col && get_bit(&g[r], pivot_col) != 0 {
                g[r] = xor_words(&g[r], &p_row);
            }
        }
    }

    // 4. Build permuted channel hard decision and |llr| weights.
    let mut rx_hard = [0u64; 3];
    let mut abs_llr = [0.0f32; N];
    let mut sum_abs_llr = 0.0f32;
    for (p, &orig) in perm.iter().enumerate() {
        let v = llr[orig];
        if v > 0.0 {
            set_bit(&mut rx_hard, p);
        }
        let a = v.abs();
        abs_llr[p] = a;
        sum_abs_llr += a;
    }
    if sum_abs_llr <= 1e-6 {
        return None;
    }

    // 5. Order-0 codeword: linear combination of g[r] for MRB bits where rx_hard[r] == 1.
    let mut cw0 = [0u64; 3];
    for r in 0..K {
        if get_bit(&rx_hard, r) != 0 {
            cw0 = xor_words(&cw0, &g[r]);
        }
    }

    // Helper: un-permute a candidate codeword and check non-zero + CRC-12 + hard errors.
    let verify_and_extract =
        |cand: &[u64; 3], dist: f32, decoded: &mut [i8; K], cw: &mut [i8; N]| -> Option<i32> {
            if is_zero_words(cand) || dist / sum_abs_llr >= 0.28 {
                return None;
            }
            let mut orig_cw = [0i8; N];
            for (p, &orig) in perm.iter().enumerate() {
                orig_cw[orig] = get_bit(cand, p) as i8;
            }
            let mut nerr = 0i32;
            for i in 0..N {
                if (2 * orig_cw[i] - 1) as f32 * llr[i] < 0.0 {
                    nerr += 1;
                }
            }
            if nerr > 44 {
                return None;
            }
            let mut msg87 = [0u8; K];
            for i in 0..K {
                msg87[i] = orig_cw[M + i] as u8;
            }
            if !check_crc(&msg87) {
                return None;
            }
            for i in 0..K {
                decoded[i] = msg87[i] as i8;
            }
            cw.copy_from_slice(&orig_cw);
            Some(nerr)
        };

    // Order-0 check.
    let d0 = weighted_dist(&cw0, &rx_hard, &abs_llr);
    if let Some(nerr) = verify_and_extract(&cw0, d0, decoded, cw) {
        return Some(nerr);
    }

    // Track the global minimum-distance codeword across Order-1, Order-2, Order-3
    // (checking CRC only on the single best distance winner per order to keep
    // false-positive probability < 10^-6).
    let mut best_cand = cw0;
    let mut best_d = d0;

    // Order-1: flip 1 MRB bit (87 trials).
    if depth >= 1 {
        let mut best1_cand = [0u64; 3];
        let mut best1_d = f32::INFINITY;
        for i in 0..K {
            let c1 = xor_words(&cw0, &g[i]);
            if is_zero_words(&c1) {
                continue;
            }
            let d = weighted_dist(&c1, &rx_hard, &abs_llr);
            if d < best1_d {
                best1_d = d;
                best1_cand = c1;
            }
        }
        if best1_d < best_d {
            best_d = best1_d;
            best_cand = best1_cand;
        }
        if let Some(nerr) = verify_and_extract(&best1_cand, best1_d, decoded, cw) {
            return Some(nerr);
        }
    }

    // Order-2: flip 2 MRB bits (3,741 trials).
    if depth >= 2 {
        let mut best2_cand = [0u64; 3];
        let mut best2_d = f32::INFINITY;
        for i in 0..K {
            let ci = xor_words(&cw0, &g[i]);
            for j in (i + 1)..K {
                let c2 = xor_words(&ci, &g[j]);
                if is_zero_words(&c2) {
                    continue;
                }
                let d = weighted_dist(&c2, &rx_hard, &abs_llr);
                if d < best2_d {
                    best2_d = d;
                    best2_cand = c2;
                }
            }
        }
        if best2_d < best_d {
            best_d = best2_d;
            best_cand = best2_cand;
        }
        if let Some(nerr) = verify_and_extract(&best2_cand, best2_d, decoded, cw) {
            return Some(nerr);
        }
    }

    // Pruned Order-3: flip 3 bits among the 18 least-reliable MRB positions
    // (C(18, 3) = 816 trials).
    if depth >= 3 {
        let start = K.saturating_sub(18);
        let mut best3_cand = [0u64; 3];
        let mut best3_d = f32::INFINITY;
        for i in start..K {
            let ci = xor_words(&cw0, &g[i]);
            for j in (i + 1)..K {
                let cij = xor_words(&ci, &g[j]);
                for l in (j + 1)..K {
                    let c3 = xor_words(&cij, &g[l]);
                    if is_zero_words(&c3) {
                        continue;
                    }
                    let d = weighted_dist(&c3, &rx_hard, &abs_llr);
                    if d < best3_d {
                        best3_d = d;
                        best3_cand = c3;
                    }
                }
            }
        }
        if best3_d < best_d {
            best_d = best3_d;
            best_cand = best3_cand;
        }
        if let Some(nerr) = verify_and_extract(&best3_cand, best3_d, decoded, cw) {
            return Some(nerr);
        }
    }

    verify_and_extract(&best_cand, best_d, decoded, cw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::js8::frame::{check_codeword, crc12, encode_parity};
    use crate::receiver::js8::msg::{FRAME_HEARTBEAT, pack_compound_frame, pack_grid};

    fn sample_codeword() -> ([u8; K], [u8; N]) {
        let grid = pack_grid("FN42");
        let words = pack_compound_frame("K1ABC", FRAME_HEARTBEAT, grid, 0).expect("pack");
        let mut bytes = [0u8; 11];
        for (i, &w) in words.iter().enumerate() {
            for b in (0..6usize).rev() {
                let t = i * 6 + (5 - b);
                if (w >> b) & 1 == 1 {
                    bytes[t / 8] |= 1 << (7 - (t % 8));
                }
            }
        }
        let crc = crc12(&bytes);
        let mut msg = [0u8; K];
        for i in 0..75 {
            msg[i] = (bytes[i / 8] >> (7 - (i % 8))) & 1;
        }
        for i in 0..12 {
            msg[75 + i] = ((crc >> (11 - i)) & 1) as u8;
        }
        assert!(check_crc(&msg), "constructed message must pass CRC-12");
        let parity = encode_parity(&msg);
        let mut cw = [0u8; N];
        cw[..M].copy_from_slice(&parity);
        cw[M..].copy_from_slice(&msg);
        assert!(check_codeword(&cw), "codeword must satisfy NM");
        (msg, cw)
    }

    #[test]
    fn generator_rows_are_valid_codewords() {
        let gen_rows = generator_rows();
        for (j, row) in gen_rows.iter().enumerate() {
            let mut cw = [0u8; N];
            for col in 0..N {
                cw[col] = get_bit(row, col);
            }
            assert!(check_codeword(&cw), "generator row {j} failed parity check");
            assert_eq!(cw[M + j], 1, "systematic bit {j} must be 1");
        }
    }

    #[test]
    fn bp_handles_very_strong_llrs_without_nan() {
        let (msg, cw) = sample_codeword();
        // |llr| = 25 → |toc / 2| = 12.5, where `tanh(12.5_f32) == 1.0_f32`;
        // without the clamp, `atanh(±1.0)` produces `±inf` / `NaN`.
        let mut llr = [0.0f32; N];
        for i in 0..N {
            llr[i] = if cw[i] == 1 { 25.0 } else { -25.0 };
        }
        // Flip 3 bits so BP must run check-node updates under saturated tanh.
        for &idx in &[5usize, 40, 120] {
            llr[idx] = -llr[idx];
        }
        let mut dec = [0i8; K];
        let mut out_cw = [0i8; N];
        let mut zsave = [0.0f32; N];
        let nerr = bpdecode174_soft(&llr, &mut dec, &mut out_cw, &mut zsave);
        assert!(zsave.iter().all(|v| v.is_finite()), "NaN/inf in BP zsave");
        assert_eq!(nerr, 3);
        for i in 0..K {
            assert_eq!(dec[i] as u8, msg[i]);
        }
    }

    #[test]
    fn osd174_recovers_heavy_noise_where_bp_fails() {
        let (msg, cw) = sample_codeword();
        // Deterministic LCG + Box-Muller AWGN at low SNR where BP frequently fails.
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next_norm = || -> f32 {
            let mut u = || -> f32 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 11) as f32 / (1u64 << 53) as f32).max(1e-7)
            };
            (-2.0 * u().ln()).sqrt() * (core::f32::consts::TAU * u()).cos()
        };

        let mut bp_ok = 0usize;
        let mut osd_rescued = 0usize;
        let sigma = 1.15f32; // Challenging low-SNR channel (~ -0.5 dB Es/N0)
        for _ in 0..40 {
            let mut llr = [0.0f32; N];
            for i in 0..N {
                let s = if cw[i] == 1 { 1.0f32 } else { -1.0f32 };
                llr[i] = 2.0 * (s + sigma * next_norm()) / (sigma * sigma);
            }
            let mut dec = [0i8; K];
            let mut out_cw = [0i8; N];
            let mut zsave = [0.0f32; N];
            let nerr = bpdecode174_soft(&llr, &mut dec, &mut out_cw, &mut zsave);
            if nerr >= 0 && dec.iter().zip(msg.iter()).all(|(&a, &b)| a as u8 == b) {
                bp_ok += 1;
            } else if let Some(_) = osd174(&llr, &zsave, 2, &mut dec, &mut out_cw) {
                if dec.iter().zip(msg.iter()).all(|(&a, &b)| a as u8 == b) {
                    osd_rescued += 1;
                }
            }
        }
        assert!(
            osd_rescued > 0,
            "expected OSD-2 to rescue BP failures (bp_ok={bp_ok}, osd_rescued={osd_rescued})"
        );
    }
}
