//! The receiver's complex band-pass filter.
//!
//! Port of `rade_bpf.c` in <https://github.com/freedv/rade_c> (BSD-2-Clause,
//! © 2024 David Rowe). Being complex, it also removes the negative-frequency
//! image, so real-valued audio can be fed in with a zero imaginary part.

use num_complex::Complex32;

const NTAP: usize = 101;

pub struct Bpf {
    h: [f32; NTAP],
    /// The last `NTAP - 1` mixed-down samples, oldest first, then scratch.
    window: Vec<Complex32>,
    phases: Vec<Complex32>,
    phase: Complex32,
    step: Complex32,
}

impl Bpf {
    pub fn new(fs: f32, bandwidth: f32, centre: f32) -> Self {
        let b = bandwidth / fs;
        let alpha = std::f32::consts::TAU * centre / fs;
        Bpf {
            h: std::array::from_fn(|i| {
                let x = std::f32::consts::PI * (i as f32 - (NTAP / 2) as f32) * b;
                b * if x.abs() < 1e-10 { 1.0 } else { x.sin() / x }
            }),
            window: vec![Complex32::default(); NTAP - 1],
            phases: Vec::new(),
            phase: Complex32::new(1.0, 0.0),
            step: Complex32::new(alpha.cos(), -alpha.sin()),
        }
    }

    /// Filter `x` in place.
    pub fn process(&mut self, x: &mut [Complex32]) {
        self.phases.clear();
        for &v in x.iter() {
            self.phase *= self.step;
            self.phases.push(self.phase);
            self.window.push(v * self.phase);
        }
        for (i, (y, p)) in x.iter_mut().zip(&self.phases).enumerate() {
            // The taps are symmetric, so the window's order does not matter.
            let taps = self.h.iter().zip(&self.window[i..i + NTAP]);
            let bb = taps.fold(Complex32::default(), |s, (&h, &w)| s + w * h);
            *y = bb * p.conj();
        }
        self.window.drain(..x.len());
        self.phase /= self.phase.norm();
    }
}
