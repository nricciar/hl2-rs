//! RADE V2's OFDM demodulator: 14 carriers 62.5 Hz apart around 1500 Hz, 20 ms
//! symbols with a 4 ms cyclic prefix, two per modem frame and no pilots.
//!
//! Port of `rade_v2_ofdm.c` in <https://github.com/freedv/rade_c>
//! (BSD-2-Clause, © 2025 David Rowe).

use num_complex::Complex32;

use crate::decoder::LATENT_DIM;

/// Modem sample rate (Hz).
pub const FS: f32 = 8000.0;
/// Carriers.
pub const NC: usize = 14;
/// Samples per symbol without its cyclic prefix.
pub const M: usize = 128;
/// Cyclic prefix samples.
pub const NCP: usize = 32;
/// Symbols per modem frame.
pub const NS: usize = 2;
/// Samples per symbol.
pub const SYM: usize = M + NCP;
/// The first carrier's multiple of `FS / M`: 1062.5 Hz.
const FIRST_CARRIER: usize = 17;

/// Where in the cyclic prefix the DFT window starts, and the sample offset
/// whose phase slope is then taken out again.
const WINDOW_START: usize = NCP - 16;
const PHASE_OFFSET: f32 = 8.0;

const BARKER13: [f32; 13] = [
    1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0,
];

pub struct Ofdm {
    /// Carrier frequencies (rad/sample).
    pub w: [f32; NC],
    fwd: Box<[[Complex32; M]; NC]>,
    inv: Box<[[Complex32; NC]; M]>,
    phase_corr: [Complex32; NC],
    /// The end-of-over symbol, per carrier.
    eoo: [f32; NC],
}

fn cexp(theta: f32) -> Complex32 {
    Complex32::new(theta.cos(), theta.sin())
}

fn dot(a: &[Complex32], b: &[Complex32]) -> Complex32 {
    a.iter()
        .zip(b)
        .fold(Complex32::default(), |s, (a, b)| s + a * b)
}

impl Ofdm {
    pub fn new() -> Self {
        let w: [f32; NC] =
            std::array::from_fn(|c| std::f32::consts::TAU * (FIRST_CARRIER + c) as f32 / M as f32);
        let mut fwd = Box::new([[Complex32::default(); M]; NC]);
        let mut inv = Box::new([[Complex32::default(); NC]; M]);
        for (c, &w) in w.iter().enumerate() {
            for n in 0..M {
                fwd[c][n] = cexp(-w * n as f32);
                inv[n][c] = cexp(w * n as f32) / M as f32;
            }
        }
        Ofdm {
            w,
            fwd,
            inv,
            phase_corr: w.map(|w| cexp(PHASE_OFFSET * w)),
            eoo: std::array::from_fn(|c| {
                let sign = if c % 2 == 1 { -1.0 } else { 1.0 };
                std::f32::consts::SQRT_2 * BARKER13[c % 13] * sign
            }),
        }
    }

    /// Demodulate the two symbols in `rx` into the decoder's latent vector.
    pub fn demod(&self, rx: &[Complex32; NS * SYM]) -> [f32; LATENT_DIM] {
        let mut z = [0.0; LATENT_DIM];
        for (sym, z) in rx.chunks_exact(SYM).zip(z.chunks_exact_mut(2 * NC)) {
            let window = &sym[WINDOW_START..WINDOW_START + M];
            for c in 0..NC {
                let v = dot(window, &self.fwd[c]) * self.phase_corr[c];
                z[2 * c] = v.re;
                z[2 * c + 1] = v.im;
            }
        }
        z
    }

    /// How much one symbol (prefix removed) looks like the end-of-over symbol:
    /// the share of the channel impulse response, estimated as if it were one,
    /// that lies within a cyclic prefix of zero delay.
    pub fn eoo_metric(&self, sym: &[Complex32]) -> f32 {
        let h: [Complex32; NC] = std::array::from_fn(|c| dot(sym, &self.fwd[c]) / self.eoo[c]);
        let (mut total, mut near) = (1e-12, 0.0);
        for (n, row) in self.inv.iter().enumerate() {
            let e = dot(&h, row).norm_sqr();
            total += e;
            if !(NCP..M - NCP).contains(&n) {
                near += e;
            }
        }
        near / total
    }
}
