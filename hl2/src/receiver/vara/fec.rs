//! VARA HF forward error correction: 8-state RSC, punctured Turbo encoder,
//! Max-Log-MAP iterative Turbo decoder, whitening, and bit/byte framing.
//!
//! Reference: SPEEDBIRD VARA HF Protocol Specification §PHY "Transmit bit
//! pipeline", "Turbo code", "Puncturing and codeword assembly", and
//! "Receiver guidance".

use super::crc::verify_frame_crc;
use super::params::{Bandwidth, LevelSpec};
use super::tables::{fixed_sequences, record_table};

/// 8-state RSC constituent encoder (`g0 = 1 + D^2 + D^3`, `g1 = 1 + D + D^3`),
/// separately terminated with 3 tail steps back to state 0.
///
/// Returns `(systematic, parity)`, each of length `u.len() + 3`.
pub fn rsc_encode(u: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let n = u.len();
    let mut x = Vec::with_capacity(n + 3);
    let mut p = Vec::with_capacity(n + 3);
    let (mut r0, mut r1, mut r2) = (0u8, 0u8, 0u8);
    for t in 0..(n + 3) {
        let ut = if t < n { u[t] & 1 } else { r0 ^ r1 };
        let a = ut ^ r0 ^ r1;
        x.push(ut);
        p.push(a ^ r2 ^ r0);
        r0 = r1;
        r1 = r2;
        r2 = a;
    }
    debug_assert_eq!((r0, r1, r2), (0, 0, 0));
    (x, p)
}

/// Punctured turbo encode of `info` (`K` whitened bits) with interleaver `pi`
/// and puncturing period `p`.
///
/// Output length is `K + ceil(K/P) + n2 + 12` (unpadded).
pub fn turbo_encode(info: &[u8], pi: &[usize], p: usize) -> Vec<u8> {
    let k = info.len();
    debug_assert_eq!(pi.len(), k);
    let (x1, p1) = rsc_encode(info);
    let info2: Vec<u8> = pi.iter().map(|&idx| info[idx]).collect();
    let (x2, p2) = rsc_encode(&info2);

    let mut out = Vec::with_capacity(3 * k + 12);
    let half = p / 2;
    for t in 0..k {
        out.push(x1[t]);
        if p == 1 || t % p == 0 {
            out.push(p1[t]);
        }
        if p == 1 || t % p == half {
            out.push(p2[t]);
        }
    }
    for j in 0..3 {
        out.push(x1[k + j]);
        out.push(p1[k + j]);
        out.push(x2[k + j]);
        out.push(p2[k + j]);
    }
    out
}

/// Full transmit bit pipeline: frame bytes -> whitened `K` bits -> turbo encode
/// -> zero-pad to `N` -> channel interleave.
pub fn encode_frame_bits(bw: Bandwidth, level: u8, frame: &[u8]) -> Vec<u8> {
    let spec = bw.record(level);
    let tbl = record_table(bw, level);
    let w = &fixed_sequences().whitening;

    let f = spec.frame_bytes();
    assert_eq!(
        frame.len(),
        f,
        "frame byte length mismatch for {bw:?} L{level}"
    );
    let k = spec.k;
    let n = spec.n_coded_bits();

    let mut info = Vec::with_capacity(k);
    for &byte in frame {
        for bit in (0..8).rev() {
            info.push((byte >> bit) & 1);
        }
    }
    info.resize(k, 0);
    for i in 0..k {
        info[i] ^= w[i];
    }

    let mut coded = turbo_encode(&info, &tbl.turbo_perm, spec.p);
    debug_assert!(coded.len() <= n);
    coded.resize(n, 0);

    let mut tx = Vec::with_capacity(n);
    for &idx in &tbl.chan_perm {
        tx.push(coded[idx]);
    }
    tx
}

// ── 8-state Max-Log-MAP BCJR constituent SISO decoder ────────────────────────

/// Precomputed trellis transition for state `st = (r0 << 2) | (r1 << 1) | r2`.
#[derive(Clone, Copy)]
struct Trans {
    next_state: usize,
    parity: u8,
}

const fn build_trellis() -> [[Trans; 2]; 8] {
    let mut t = [[Trans {
        next_state: 0,
        parity: 0,
    }; 2]; 8];
    let mut st = 0usize;
    while st < 8 {
        let r0 = ((st >> 2) & 1) as u8;
        let r1 = ((st >> 1) & 1) as u8;
        let r2 = (st & 1) as u8;
        let mut u = 0u8;
        while u < 2 {
            let a = u ^ r0 ^ r1;
            let p = a ^ r2 ^ r0;
            let next_state = ((r1 as usize) << 2) | ((r2 as usize) << 1) | (a as usize);
            t[st][u as usize] = Trans {
                next_state,
                parity: p,
            };
            u += 1;
        }
        st += 1;
    }
    t
}

/// Tail input `u = r0 ^ r1` for each state `0..8`.
const fn build_tail_input() -> [usize; 8] {
    let mut out = [0usize; 8];
    let mut st = 0usize;
    while st < 8 {
        let r0 = (st >> 2) & 1;
        let r1 = (st >> 1) & 1;
        out[st] = r0 ^ r1;
        st += 1;
    }
    out
}

const TRELLIS: [[Trans; 2]; 8] = build_trellis();
const TAIL_U: [usize; 8] = build_tail_input();

/// Run Max-Log-MAP BCJR on one 8-state RSC constituent encoder.
///
/// LLR convention: positive = bit 0, negative = bit 1.
/// Writes extrinsic LLRs (`L_ext`) into `ext_out` (length `K`) and optionally
/// total posterior LLRs (`L_post = sys + apriori + ext`) into `post_out`.
fn siso_max_log_map(
    sys_llr: &[f32],
    par_llr: &[f32],
    tail_sys: [f32; 3],
    tail_par: [f32; 3],
    apriori: &[f32],
    ext_out: &mut [f32],
    mut post_out: Option<&mut [f32]>,
) {
    let k = sys_llr.len();
    let total = k + 3;
    let neg_inf = -1.0e30_f32;

    // Forward recursion: alpha[t][s] for t = 0..=total
    let mut alpha = vec![[neg_inf; 8]; total + 1];
    alpha[0][0] = 0.0;

    for t in 0..k {
        let lx = 0.5 * (sys_llr[t] + apriori[t]);
        let lp = 0.5 * par_llr[t];
        let mut next = [neg_inf; 8];
        for s in 0..8 {
            let a_s = alpha[t][s];
            if a_s <= neg_inf * 0.5 {
                continue;
            }
            for u in 0..2 {
                let tr = TRELLIS[s][u];
                let sx = if u == 0 { lx } else { -lx };
                let sp = if tr.parity == 0 { lp } else { -lp };
                let cand = a_s + sx + sp;
                if cand > next[tr.next_state] {
                    next[tr.next_state] = cand;
                }
            }
        }
        let norm = next[0];
        if norm > neg_inf * 0.5 {
            for v in &mut next {
                *v -= norm;
            }
        }
        alpha[t + 1] = next;
    }

    // Forward tail steps (forced input u = TAIL_U[s])
    for j in 0..3 {
        let t = k + j;
        let lx = 0.5 * tail_sys[j];
        let lp = 0.5 * tail_par[j];
        let mut next = [neg_inf; 8];
        for s in 0..8 {
            let a_s = alpha[t][s];
            if a_s <= neg_inf * 0.5 {
                continue;
            }
            let u = TAIL_U[s];
            let tr = TRELLIS[s][u];
            let sx = if u == 0 { lx } else { -lx };
            let sp = if tr.parity == 0 { lp } else { -lp };
            let cand = a_s + sx + sp;
            if cand > next[tr.next_state] {
                next[tr.next_state] = cand;
            }
        }
        alpha[t + 1] = next;
    }

    // Backward recursion: start at state 0 at t = total
    let mut beta = [neg_inf; 8];
    beta[0] = 0.0;

    // Backward tail steps
    for j in (0..3).rev() {
        let lx = 0.5 * tail_sys[j];
        let lp = 0.5 * tail_par[j];
        let mut prev = [neg_inf; 8];
        for s in 0..8 {
            let u = TAIL_U[s];
            let tr = TRELLIS[s][u];
            let b_ns = beta[tr.next_state];
            if b_ns <= neg_inf * 0.5 {
                continue;
            }
            let sx = if u == 0 { lx } else { -lx };
            let sp = if tr.parity == 0 { lp } else { -lp };
            prev[s] = b_ns + sx + sp;
        }
        beta = prev;
    }

    // Backward information steps + LLR extraction
    for t in (0..k).rev() {
        let lx = 0.5 * (sys_llr[t] + apriori[t]);
        let lp = 0.5 * par_llr[t];
        let mut max0 = neg_inf;
        let mut max1 = neg_inf;
        let mut prev = [neg_inf; 8];
        for s in 0..8 {
            let a_s = alpha[t][s];
            let mut best_prev = neg_inf;
            for u in 0..2 {
                let tr = TRELLIS[s][u];
                let sx = if u == 0 { lx } else { -lx };
                let sp = if tr.parity == 0 { lp } else { -lp };
                let gamma = sx + sp;
                let b_ns = beta[tr.next_state];
                let back = gamma + b_ns;
                if back > best_prev {
                    best_prev = back;
                }
                let total_m = a_s + back;
                if u == 0 {
                    if total_m > max0 {
                        max0 = total_m;
                    }
                } else if total_m > max1 {
                    max1 = total_m;
                }
            }
            prev[s] = best_prev;
        }
        let post = max0 - max1;
        ext_out[t] = post - sys_llr[t] - apriori[t];
        if let Some(ref mut p_out) = post_out {
            p_out[t] = post;
        }
        let norm = prev[0];
        if norm > neg_inf * 0.5 {
            for v in &mut prev {
                *v -= norm;
            }
        }
        beta = prev;
    }
}

/// Pack de-whitened hard-decision bits (`K` bits) into `F = K/8` bytes (MSB first).
fn unpack_whitened_bytes(post_llr: &[f32], f: usize) -> Vec<u8> {
    let w = &fixed_sequences().whitening;
    let mut bytes = vec![0u8; f];
    for i in 0..(f * 8) {
        let hard = if post_llr[i] < 0.0 { 1u8 } else { 0u8 };
        let bit = hard ^ w[i];
        bytes[i / 8] |= bit << (7 - (i % 8));
    }
    bytes
}

/// Result of a successful Turbo + CRC frame decode.
#[derive(Debug, Clone)]
pub struct DecodedRawFrame {
    /// Decoded `F` un-whitened frame bytes (including control byte and verified CRC).
    pub bytes: Vec<u8>,
    /// Number of turbo iterations used (1-based).
    pub iterations: usize,
}

/// Decode channel LLRs (length `N`, in transmitted order, positive = bit 0) for
/// `(bw, level)`.
///
/// Runs de-interleaving, depuncturing, Max-Log-MAP turbo decoding (up to
/// `max_iters`, default 10, extrinsic scale 0.7, early stop on CRC after >= 2
/// iterations), de-whitening, and CRC-16/GENIBUS verification.
pub fn decode_frame_llrs(
    bw: Bandwidth,
    level: u8,
    channel_llrs: &[f32],
    max_iters: usize,
) -> Option<DecodedRawFrame> {
    let spec: &LevelSpec = bw.record(level);
    let tbl = record_table(bw, level);
    let n = spec.n_coded_bits();
    let k = spec.k;
    let p = spec.p;
    let f = spec.frame_bytes();

    if channel_llrs.len() != n {
        return None;
    }

    // 1. Channel de-interleave: soft[chan[i]] = llr[i]
    let mut soft = vec![0.0_f32; n];
    for (i, &dst) in tbl.chan_perm.iter().enumerate() {
        soft[dst] = channel_llrs[i];
    }

    // 2. Depuncture into systematic + parity1 + parity2 + 12 tail LLRs
    let mut sys1 = vec![0.0_f32; k];
    let mut par1 = vec![0.0_f32; k];
    let mut par2 = vec![0.0_f32; k];
    let half = p / 2;
    let mut pos = 0usize;
    for t in 0..k {
        sys1[t] = soft[pos];
        pos += 1;
        if p == 1 || t % p == 0 {
            par1[t] = soft[pos];
            pos += 1;
        }
        if p == 1 || t % p == half {
            par2[t] = soft[pos];
            pos += 1;
        }
    }
    let mut tail_sys1 = [0.0_f32; 3];
    let mut tail_par1 = [0.0_f32; 3];
    let mut tail_sys2 = [0.0_f32; 3];
    let mut tail_par2 = [0.0_f32; 3];
    for j in 0..3 {
        tail_sys1[j] = soft[pos];
        tail_par1[j] = soft[pos + 1];
        tail_sys2[j] = soft[pos + 2];
        tail_par2[j] = soft[pos + 3];
        pos += 4;
    }
    debug_assert_eq!(pos, spec.punctured_len());

    let pi = &tbl.turbo_perm;
    let sys2: Vec<f32> = pi.iter().map(|&idx| sys1[idx]).collect();

    let mut apriori1 = vec![0.0_f32; k];
    let mut apriori2 = vec![0.0_f32; k];
    let mut ext1 = vec![0.0_f32; k];
    let mut ext2 = vec![0.0_f32; k];
    let mut post2 = vec![0.0_f32; k];
    let mut post_orig = vec![0.0_f32; k];

    const EXT_SCALE: f32 = 0.7;
    let iters = max_iters.max(2);

    for iter in 0..iters {
        siso_max_log_map(
            &sys1, &par1, tail_sys1, tail_par1, &apriori1, &mut ext1, None,
        );
        for i in 0..k {
            apriori2[i] = EXT_SCALE * ext1[pi[i]];
        }
        siso_max_log_map(
            &sys2,
            &par2,
            tail_sys2,
            tail_par2,
            &apriori2,
            &mut ext2,
            Some(&mut post2),
        );
        for i in 0..k {
            let orig = pi[i];
            apriori1[orig] = EXT_SCALE * ext2[i];
            post_orig[orig] = post2[i];
        }

        // Spec: early stop on CRC after at least 2 iterations.
        if iter >= 1 {
            let bytes = unpack_whitened_bytes(&post_orig, f);
            if verify_frame_crc(&bytes) {
                // Also check trailing zero fill bits (K - 8*F, 0..7 bits) match 0 after de-whitening
                // to reject stray CRC collisions.
                let w = &fixed_sequences().whitening;
                let fill_ok = (f * 8..k).all(|i| {
                    let hard = if post_orig[i] < 0.0 { 1u8 } else { 0u8 };
                    (hard ^ w[i]) == 0
                });
                if fill_ok {
                    return Some(DecodedRawFrame {
                        bytes,
                        iterations: iter + 1,
                    });
                }
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::vara::call::pack_cq_frame;
    use crate::receiver::vara::crc::crc16_genibus;

    fn make_valid_frame(f: usize, seed: u8) -> Vec<u8> {
        let mut buf: Vec<u8> = (0..(f - 2))
            .map(|i| seed.wrapping_add((i * 37) as u8))
            .collect();
        let c = crc16_genibus(&buf);
        buf.extend_from_slice(&c.to_be_bytes());
        buf
    }

    #[test]
    fn turbo_roundtrip_all_puncturing_rates() {
        // Test across P=1 (500 L1, L15 CQ), P=2 (2300 L3, 500 L4), P=4 (500 L8),
        // P=8 (500 L9, 2300 L12), P=10 (500 L12).
        let cases = [
            (Bandwidth::Bw500, 1u8),
            (Bandwidth::Bw500, 15u8),
            (Bandwidth::Bw500, 3u8), // K=297 not a multiple of 8!
            (Bandwidth::Bw500, 4u8),
            (Bandwidth::Bw500, 8u8),
            (Bandwidth::Bw500, 9u8),  // pad_bits = 1
            (Bandwidth::Bw500, 12u8), // P=10, K=4755
            (Bandwidth::Bw2300, 4u8),
            (Bandwidth::Bw2300, 10u8), // K=7197
        ];
        for (bw, lvl) in cases {
            let f = bw.record(lvl).frame_bytes();
            let frame = if bw == Bandwidth::Bw500 && lvl == 15 {
                pack_cq_frame("N0CALL-1", Bandwidth::Bw2300).to_vec()
            } else {
                make_valid_frame(f, lvl)
            };
            let bits = encode_frame_bits(bw, lvl, &frame);
            // Clean BPSK LLRs: 0 -> +4.0, 1 -> -4.0
            let llrs: Vec<f32> = bits
                .iter()
                .map(|&b| if b == 0 { 4.0 } else { -4.0 })
                .collect();
            let dec = decode_frame_llrs(bw, lvl, &llrs, 10)
                .unwrap_or_else(|| panic!("failed clean decode for {bw:?} L{lvl}"));
            assert_eq!(dec.bytes, frame, "mismatch for {bw:?} L{lvl}");
            assert_eq!(dec.iterations, 2);
        }
    }

    #[test]
    fn turbo_corrects_heavy_awgn_errors() {
        // BPSK over AWGN on 2300 Hz L4 (P=2, rate 1/2, K=736, N=1484)
        // at Eb/N0 ~ 1.5 dB (Es/N0 = -1.5 dB, sigma ~ 0.84 -> ~11% raw channel BER!)
        let bw = Bandwidth::Bw2300;
        let lvl = 4;
        let frame = make_valid_frame(bw.record(lvl).frame_bytes(), 0x5A);
        let bits = encode_frame_bits(bw, lvl, &frame);

        // Deterministic Box-Muller AWGN
        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_u = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) + 0.5) / 16_777_216.0
        };
        let sigma = 0.85_f32;
        let mut llrs = Vec::with_capacity(bits.len());
        let mut raw_errors = 0usize;
        for &b in &bits {
            let u1 = next_u().max(1e-7);
            let u2 = next_u();
            let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
            let sym = if b == 0 { 1.0 } else { -1.0 };
            let rx = sym + sigma * z;
            let llr = 2.0 * rx / (sigma * sigma);
            if (llr < 0.0) != (b == 1) {
                raw_errors += 1;
            }
            llrs.push(llr);
        }
        assert!(
            raw_errors > 100,
            "expected heavy channel errors, got {raw_errors}"
        );
        let dec = decode_frame_llrs(bw, lvl, &llrs, 10).expect("turbo should recover frame");
        assert_eq!(dec.bytes, frame);
    }
}
