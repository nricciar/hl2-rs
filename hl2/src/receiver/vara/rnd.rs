//! VB6-compatible 24-bit linear congruential generator (`VbRnd`).
//!
//! All VARA HF fixed pseudo-random sequences (whitening, PSK/OFDM scrambling
//! phasors, turbo/channel interleavers, FSK hop/pilot grids, PSK/OFDM marker
//! maps, and control codebooks) are derived from this exact generator.
//!
//! Reference: SPEEDBIRD VARA HF Protocol Specification §PHY "Pseudo-random
//! generator (VbRnd)" and §Ctrl "Conventions".

/// 24-bit LCG modulus mask (`2^24 - 1`).
pub const MASK: u32 = 0x00FF_FFFF;

/// LCG multiplier (`1140671485 mod 2^24`).
pub const MUL: u64 = 0x00FD_43FD;

/// LCG increment (`12820163`).
pub const INC: u64 = 0x00C3_9EC3;

/// Initial power-on state of VB6 `Rnd`.
pub const START_STATE: u32 = 0x0005_0000;

/// Bit-exact clone of Visual Basic 6's `Rnd` / `Randomize` generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VbRnd {
    state: u32,
}

impl Default for VbRnd {
    fn default() -> Self {
        Self::new()
    }
}

impl VbRnd {
    /// Unseeded stream starting at `0x050000` (used for the shared control lead-in grid).
    pub const fn new() -> Self {
        Self { state: START_STATE }
    }

    /// Construct from an explicit 24-bit state.
    pub const fn from_state(state: u32) -> Self {
        Self {
            state: state & MASK,
        }
    }

    /// Current 24-bit LCG state.
    pub const fn state(&self) -> u32 {
        self.state
    }

    /// Advance the LCG by one step and return the new state.
    #[inline]
    pub fn advance(&mut self) -> u32 {
        self.state =
            (((self.state as u64).wrapping_mul(MUL).wrapping_add(INC)) & (MASK as u64)) as u32;
        self.state
    }

    /// `Rnd(-1.0)` followed by `Randomize(seed)`.
    pub fn stream(seed: f64) -> Self {
        let b = (-1.0f32).to_bits(); // 0xBF80_0000
        let mut r = Self {
            state: b.wrapping_add(b >> 24) & MASK,
        };
        r.advance(); // -> 0x395886
        let hi = (seed.to_bits() >> 32) as u32;
        let mid = ((hi & 0xFFFF) ^ (hi >> 16)) & 0xFFFF;
        r.state = (r.state & 0xFF00_00FF) | (mid << 8);
        r
    }

    /// `seed_rnd_wide(x)` used to seed control-frame codebooks.
    pub fn seed_rnd_wide(x: u64) -> Self {
        let mut r = Self::stream((x % 32_768) as f64);
        let steps = (x / 32_768) + 1;
        for _ in 0..steps {
            r.advance();
        }
        r
    }

    /// One LCG step, returning `floor(float32(state / 2^24) * float32(m))` in `0..m`.
    ///
    /// Reproduces VB6 single-precision rounding (IEEE-754 float32 RNE) before truncation.
    #[inline]
    pub fn draw(&mut self, m: usize) -> usize {
        debug_assert!(m > 0);
        let s = self.advance();
        let u = (s as f32) / 16_777_216.0_f32;
        let v = (u * (m as f32)).floor();
        v as usize
    }

    /// `rand_int(n) = draw(n + 1)` — integer in `0..=n`.
    #[inline]
    pub fn rand_int(&mut self, n: usize) -> usize {
        self.draw(n + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_stream_check_values() {
        assert_eq!(VbRnd::stream(292.0).state(), 0x00_7286);
        assert_eq!(VbRnd::stream(43.0).state(), 0xC0_4586);
    }

    #[test]
    fn spec_first_draws_292() {
        // Spec §PHY: first `rand_int(128)` (= `draw(129)`) values from `stream(292)`.
        let mut r = VbRnd::stream(292.0);
        let got: Vec<usize> = (0..8).map(|_| r.draw(129)).collect();
        assert_eq!(got, vec![78, 83, 81, 38, 79, 22, 91, 52]);
    }
}
