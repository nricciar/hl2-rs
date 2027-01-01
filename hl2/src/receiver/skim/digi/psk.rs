//! BPSK31/63/125: recognising the signal, and reading it.
//!
//! The demodulator ([`PskRx`]) and Varicode are ported from sdroxide's
//! `sdroxide-dsp/src/psk.rs` (GPL-3.0-or-later,
//! <https://github.com/dividebysandwich/sdroxide>): a Costas loop, a one-symbol
//! matched filter, Gardner timing and differential detection. The QPSK, 8PSK
//! and FEC modes are left out.
//!
//! [`classify`] is hl2-rs's own. PSK text has no framing to check, so the
//! signal has to be identified by its waveform before any of it is believed,
//! and the speed and carrier have to be known before the loops can lock.
//! Squaring does all three at once: it strips the ±1 modulation, leaving a
//! line at exactly twice the carrier, with one either side of it at exactly
//! the symbol rate (the envelope dips at every reversal, always on the symbol
//! clock). A carrier, Morse, FSK and noise have no such trio.

use std::collections::VecDeque;
use std::sync::Arc;

use num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use super::super::callsign::TimedChar;
use super::tap::{ComplexFir, TAP_RATE};

type C32 = Complex<f32>;

/// Speeds read (baud).
pub const BAUDS: [f64; 3] = [31.25, 62.5, 125.0];

/// Varicode by ASCII value from space, most significant bit first.
const VARICODE: [&str; 95] = [
    "1",
    "111111111",
    "101011111",
    "111110101",
    "111011011",
    "1011010101",
    "1010111011",
    "101111111",
    "11111011",
    "11110111",
    "101101111",
    "111011111",
    "1110101",
    "110101",
    "1010111",
    "110101111",
    "10110111",
    "10111101",
    "11101101",
    "11111111",
    "101110111",
    "101011011",
    "101101011",
    "110101101",
    "110101011",
    "110110111",
    "11110101",
    "110111101",
    "111101101",
    "1010101",
    "111010111",
    "1010101111",
    "1010111101",
    "1111101",
    "11101011",
    "10101101",
    "10110101",
    "1110111",
    "11011011",
    "11111101",
    "101010101",
    "1111111",
    "111111101",
    "101111101",
    "11010111",
    "10111011",
    "11011101",
    "10101011",
    "11010101",
    "111011101",
    "10101111",
    "1101111",
    "1101101",
    "101010111",
    "110110101",
    "101011101",
    "101110101",
    "101111011",
    "1010101101",
    "111110111",
    "111101111",
    "111111011",
    "1010111111",
    "101101101",
    "1011011111",
    "1011",
    "1011111",
    "101111",
    "101101",
    "11",
    "111101",
    "1011011",
    "101011",
    "1101",
    "111101011",
    "10111111",
    "11011",
    "111011",
    "1111",
    "111",
    "111111",
    "110111111",
    "10101",
    "10111",
    "101",
    "110111",
    "1111011",
    "1101011",
    "11011111",
    "1011101",
    "111010101",
    "1010110111",
    "110111011",
    "1010110101",
    "1011010111",
];
/// Carriage return and line feed, which the skimmer shows as a space.
const VARICODE_CR: &str = "11111";
const VARICODE_LF: &str = "11101";

/// Varicode bits (as an integer) → character.
fn varicode_map() -> Vec<(u16, char)> {
    let int = |s: &str| u16::from_str_radix(s, 2).unwrap_or(0);
    let mut m: Vec<(u16, char)> = VARICODE
        .iter()
        .zip(' '..='~')
        .map(|(code, ch)| (int(code), ch))
        .collect();
    m.push((int(VARICODE_CR), ' '));
    m.push((int(VARICODE_LF), ' '));
    m.sort_unstable();
    m
}

// ───────────────────────────── recognition ─────────────────────────────

/// Transform length for [`Classifier`]: up to 2.7 s of tap, 0.37 Hz bins.
const N: usize = 4096;
/// Samples needed before it is worth looking (~1 s).
pub const MIN_SAMPLES: usize = 1_500;
/// The symbol-rate lines must stand this far above the squared signal's
/// average level nearby, and the centre line this far.
const SIDE_RATIO: f32 = 10.0;
const CENTRE_RATIO: f32 = 25.0;
/// Most of the signal's power that may sit in a plain carrier line. BPSK text
/// and idle suppress the carrier; Morse and birdies are one.
const MAX_CARRIER: f32 = 0.22;

/// A recognised BPSK signal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Found {
    pub baud: f64,
    /// Carrier, relative to the tap's centre (Hz).
    pub off_hz: f64,
    /// How far the weaker symbol-rate line stood out.
    pub strength: f32,
}

impl Default for Classifier {
    fn default() -> Self {
        Self::new()
    }
}

/// Finds BPSK carriers near the middle of a tap.
pub struct Classifier {
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
    spec: Vec<C32>,
    work: Vec<C32>,
    power: Vec<f32>,
    sort: Vec<f32>,
}

impl Classifier {
    pub fn new() -> Self {
        let mut p = FftPlanner::<f32>::new();
        Classifier {
            fwd: p.plan_fft_forward(N),
            inv: p.plan_fft_inverse(N),
            spec: vec![C32::default(); N],
            work: vec![C32::default(); N],
            power: vec![0.0; N],
            sort: Vec::new(),
        }
    }

    /// What BPSK signal, if any, is in `z` (tap samples) within half a symbol
    /// rate of the tap's centre: a spectrum peak may be one of the two lines
    /// of an idling station rather than its middle.
    pub fn classify(&mut self, z: &[C32]) -> Option<Found> {
        let z = &z[z.len().saturating_sub(N)..];
        if z.len() < MIN_SAMPLES {
            return None;
        }
        self.spec.fill(C32::default());
        self.spec[..z.len()].copy_from_slice(z);
        self.fwd.process(&mut self.spec);
        BAUDS
            .iter()
            .filter_map(|&b| self.try_baud(b, z.len()))
            .max_by(|a, b| a.strength.total_cmp(&b.strength))
    }

    fn try_baud(&mut self, baud: f64, len: usize) -> Option<Found> {
        let bin = TAP_RATE / N as f64;
        let idx = |hz: f64| (hz / bin).round() as i64;
        let wrap = |k: i64| k.rem_euclid(N as i64) as usize;
        // Keep only what this speed could occupy, or the noise of the whole
        // tap is squared along with the signal.
        let keep = idx(1.4 * baud);
        self.work.fill(C32::default());
        for k in -keep..=keep {
            self.work[wrap(k)] = self.spec[wrap(k)];
        }
        self.inv.process(&mut self.work);
        let mut band_power = 0.0f32;
        for (i, w) in self.work.iter_mut().enumerate() {
            if i >= len {
                *w = C32::default();
                continue;
            }
            // Hann, so the strong centre line's skirt can't pass for a line.
            let h = (std::f32::consts::PI * (i as f32 + 0.5) / len as f32).sin();
            let v = *w / N as f32;
            band_power += v.norm_sqr();
            *w = v * v * h * h;
        }
        self.fwd.process(&mut self.work);
        for (p, w) in self.power.iter_mut().zip(&self.work) {
            *p = w.norm_sqr();
        }
        // The local level: what noise and the data's own randomness leave.
        let half = idx(2.4 * baud);
        self.sort.clear();
        self.sort
            .extend((-half..=half).map(|k| self.power[wrap(k)]));
        let mid = self.sort.len() / 2;
        self.sort.select_nth_unstable_by(mid, f32::total_cmp);
        let level = self.sort[mid] * std::f32::consts::LOG2_E;
        if level <= 0.0 {
            return None;
        }
        // The strongest trio (2f − baud, 2f, 2f + baud).
        let near = |p: &[f32], k: i64| (-1..=1).map(|d| p[wrap(k + d)]).fold(0.0, f32::max);
        let side = baud / bin;
        let reach = idx(baud + 6.0);
        let mut best: Option<(f32, i64)> = None;
        for k in -reach..=reach {
            let c = self.power[wrap(k)];
            if c < CENTRE_RATIO * level || c < near(&self.power, k) {
                continue;
            }
            let lo = near(&self.power, (k as f64 - side).round() as i64);
            let hi = near(&self.power, (k as f64 + side).round() as i64);
            let s = lo.min(hi) / level;
            // The middle line of an idling station is the strongest of its
            // three; its sidelines have nothing beyond them on one side.
            if s >= SIDE_RATIO && c > lo.max(hi) && best.is_none_or(|b| s > b.0) {
                best = Some((s, k));
            }
        }
        let (strength, k) = best?;
        let d = super::parabola(
            self.power[wrap(k - 1)],
            self.power[wrap(k)],
            self.power[wrap(k + 1)],
        );
        let off_hz = (k as f64 + d) * bin / 2.0;
        // Most of the power in one plain line is a carrier, keyed or not:
        // BPSK has none, except for the two of an idling station, half a
        // symbol rate either side.
        let idle = |f: f64| ((f - off_hz).abs() - baud / 2.0).abs() < 1.5;
        let line = (-keep..=keep)
            .filter(|&k| !idle(k as f64 * bin))
            .map(|k| self.spec[wrap(k)].norm_sqr())
            .fold(0.0, f32::max)
            / len as f32;
        if line > MAX_CARRIER * band_power {
            return None;
        }
        Some(Found {
            baud,
            off_hz,
            strength,
        })
    }
}

// ───────────────────────────── demodulation ─────────────────────────────

/// Costas loop bandwidth, per symbol, as a fraction of the symbol rate.
const LOOP_BW: f32 = 0.096;
/// Gardner timing gain, in symbols per unit of normalised error.
const TIMING_GAIN: f32 = 0.05 / 16.0;
const TIMING_MAX: f32 = 0.5 / 16.0;
/// Carrier coherence: |cos| of the differential phase, 1 when locked, 2/π in
/// noise. Text passes above the gate.
const COHERENCE_SMOOTH: f32 = 1.0 / 32.0;
const COHERENCE_GATE: f32 = 0.72;
/// The envelope's line at the symbol rate, as a share of its mean: ~0.1 for
/// clean text, 0.05 for barely readable, under 0.02 for a carrier or noise.
const CLOCK_SYMS: f32 = 32.0;
const CLOCK_OPEN: f32 = 0.03;
const CLOCK_CLOSE: f32 = 0.02;
/// How far the loop may wander from where the signal was found, in symbol
/// rates (6 Hz at PSK31).
const MAX_PULL: f32 = 0.2;
/// A character less likely than this to be right is not shown.
const MIN_CONF: f32 = 0.3;
/// Longest Varicode word, separator included.
const MAX_WORD: u32 = 14;

/// Reads one BPSK signal whose carrier is at the tap's centre.
pub struct PskRx {
    baud: f64,
    sps: f32,
    // Costas loop.
    ph: f32,
    freq: f32,
    good_freq: f32,
    alpha: f32,
    beta: f32,
    // Matched filter: Hann over one symbol.
    mf: Vec<f32>,
    /// Σ mf²: turns noise power per sample into noise in a decision.
    mf_noise: f32,
    buf: VecDeque<C32>,
    // Symbol timing.
    acc: f32,
    hist: VecDeque<C32>,
    prev_sym: C32,
    coherence: f32,
    // Symbol-clock line, measured on the signal's own bandwidth: the whole
    // tap's noise would bury it on a weak PSK31 station.
    clk_fir: ComplexFir,
    clk_ph: C32,
    clk_step: C32,
    clk_mean: f32,
    clk_acc: C32,
    clk_ok: bool,
    symbols: u32,
    // Varicode.
    map: Vec<(u16, char)>,
    word: u16,
    word_len: u32,
    word_conf: f32,
    word_ms: f64,
    heard_ms: f64,
}

impl PskRx {
    pub fn new(baud: f64) -> Self {
        let sps = (TAP_RATE / baud) as f32;
        let n = (sps.round() as usize).max(3);
        let mut mf: Vec<f32> = (0..n)
            .map(|i| {
                let x = std::f32::consts::TAU * (i + 1) as f32 / (n + 1) as f32;
                0.5 * (1.0 - x.cos())
            })
            .collect();
        let sum: f32 = mf.iter().sum();
        mf.iter_mut().for_each(|t| *t /= sum);
        // Second-order loop, 0.707 damping.
        let damp = std::f32::consts::FRAC_1_SQRT_2;
        let theta = LOOP_BW / sps / (damp + 0.25 / damp);
        let denom = 1.0 + 2.0 * damp * theta + theta * theta;
        let w = std::f32::consts::TAU / sps;
        PskRx {
            baud,
            sps,
            ph: 0.0,
            freq: 0.0,
            good_freq: 0.0,
            alpha: 4.0 * damp * theta / denom,
            beta: 4.0 * theta * theta / denom,
            mf_noise: mf.iter().map(|t| t * t).sum(),
            buf: std::iter::repeat_n(C32::default(), n).collect(),
            mf,
            acc: 0.0,
            hist: std::iter::repeat_n(C32::default(), sps as usize + 2).collect(),
            prev_sym: C32::new(1.0, 0.0),
            coherence: 1.0,
            clk_fir: ComplexFir::lowpass(3 * n, 1.1 * baud, TAP_RATE, 4.0),
            clk_ph: C32::new(1.0, 0.0),
            clk_step: C32::new(w.cos(), -w.sin()),
            clk_mean: 0.0,
            clk_acc: C32::default(),
            // [`Classifier`] has just seen the clock.
            clk_ok: true,
            symbols: 0,
            map: varicode_map(),
            word: 0,
            word_len: 0,
            word_conf: 1.0,
            word_ms: 0.0,
            heard_ms: f64::NEG_INFINITY,
        }
    }

    pub fn baud(&self) -> f64 {
        self.baud
    }

    /// Where the carrier is relative to the tap's centre (Hz).
    pub fn offset_hz(&self) -> f64 {
        self.good_freq as f64 * TAP_RATE / std::f64::consts::TAU
    }

    /// When the signal was last there (idling counts).
    pub fn heard_ms(&self) -> f64 {
        self.heard_ms
    }

    fn present(&self) -> bool {
        self.coherence >= COHERENCE_GATE && self.clk_ok
    }

    /// Feed one tap sample. `n0` is the noise power per Hz at the tap's scale.
    pub fn push(&mut self, z: C32, n0: f32, now_ms: f64, out: &mut Vec<TimedChar>) {
        let raw = z * C32::new(self.ph.cos(), -self.ph.sin());

        let mag = self.clk_fir.push(raw).norm();
        let a = 1.0 / (CLOCK_SYMS * self.sps);
        self.clk_mean += a * (mag - self.clk_mean);
        self.clk_acc += (self.clk_ph * (mag - self.clk_mean) - self.clk_acc) * a;
        self.clk_ph *= self.clk_step;

        self.buf.pop_front();
        self.buf.push_back(raw);
        let mut y = C32::default();
        for (x, &h) in self.buf.iter().zip(&self.mf) {
            y += x * h;
        }

        // Decision-directed phase error, normalised so the loop does not
        // depend on the level.
        let n = y.norm();
        let e = if n <= 1e-20 {
            0.0
        } else if y.re >= 0.0 {
            y.im / n
        } else {
            -y.im / n
        };
        let max = MAX_PULL * std::f32::consts::TAU / self.sps;
        self.freq = (self.freq + self.beta * e).clamp(-max, max);
        self.ph += self.freq + self.alpha * e;
        if self.ph.abs() > std::f32::consts::PI {
            self.ph -= std::f32::consts::TAU * self.ph.signum();
        }

        self.hist.pop_front();
        self.hist.push_back(y);
        self.acc += 1.0;
        if self.acc >= self.sps {
            self.acc -= self.sps;
            self.symbol(y, n0, now_ms, out);
        }
    }

    fn symbol(&mut self, y: C32, n0: f32, now_ms: f64, out: &mut Vec<TimedChar>) {
        self.symbols = self.symbols.saturating_add(1);
        self.clk_ph /= self.clk_ph.norm().max(1e-6);
        let line = self.clk_acc.norm() / self.clk_mean.max(1e-20);
        if line >= CLOCK_OPEN {
            self.clk_ok = true;
        } else if line < CLOCK_CLOSE && self.symbols as f32 > 2.0 * CLOCK_SYMS {
            self.clk_ok = false;
        }

        // Gardner: the sample half way between two symbols should be zero
        // whenever they differ.
        let mid = self.hist[self.hist.len() - 1 - self.sps as usize / 2];
        let prev = std::mem::replace(&mut self.prev_sym, y);
        let scale = mid.norm() * y.norm().max(prev.norm());
        if scale > 1e-20 {
            let et = (mid.conj() * (y - prev)).re / scale;
            self.acc += (TIMING_GAIN * et).clamp(-TIMING_MAX, TIMING_MAX) * self.sps;
        }

        let d = y * prev.conj();
        let dn = d.norm();
        if dn > 1e-20 {
            self.coherence += COHERENCE_SMOOTH * (d.re.abs() / dn - self.coherence);
        }
        if self.present() {
            self.heard_ms = now_ms;
            self.good_freq += 0.05 * (self.freq - self.good_freq);
        } else {
            // Nothing there to follow: drift back to where it was.
            self.freq += 0.05 * (self.good_freq - self.freq);
        }
        let noise = (n0 * TAP_RATE as f32 * self.mf_noise).max(1e-30);
        let p = 1.0 / (1.0 + (-(2.0 * d.re.abs() / noise).min(40.0)).exp());
        self.bit(d.re >= 0.0, p, now_ms, out);
    }

    /// One differential bit: a character ends at `00`.
    fn bit(&mut self, one: bool, p: f32, now_ms: f64, out: &mut Vec<TimedChar>) {
        // Every code starts with a 1; zeros before it are idle.
        if self.word_len == 0 {
            if !one {
                return;
            }
            self.word_conf = 1.0;
            self.word_ms = now_ms - 1000.0 / self.baud;
        }
        self.word = (self.word << 1) | u16::from(one);
        self.word_len += 1;
        self.word_conf *= p;
        if self.word & 3 == 0 {
            let code = self.word >> 2;
            if self.present() {
                if let Ok(i) = self.map.binary_search_by_key(&code, |m| m.0)
                    && self.word_conf >= MIN_CONF
                {
                    out.push(TimedChar {
                        ch: self.map[i].1,
                        start_ms: self.word_ms,
                        end_ms: now_ms,
                        conf: self.word_conf,
                    });
                } else if code != 0 && !out.last().is_some_and(|c| c.ch == '\u{FFFD}') {
                    out.push(TimedChar {
                        ch: '\u{FFFD}',
                        start_ms: self.word_ms,
                        end_ms: now_ms,
                        conf: 0.0,
                    });
                }
            }
        } else if self.word_len <= MAX_WORD {
            return;
        } else if self.present() && !out.last().is_some_and(|c| c.ch == '\u{FFFD}') {
            out.push(TimedChar {
                ch: '\u{FFFD}',
                start_ms: self.word_ms,
                end_ms: now_ms,
                conf: 0.0,
            });
        }
        self.word = 0;
        self.word_len = 0;
    }
}

/// Test transmitter.
#[cfg(test)]
pub mod tx {
    use super::*;

    /// `idle` reversals, `text`, `idle` reversals again: true = no reversal.
    pub fn keying(text: &str, idle: usize) -> Vec<bool> {
        let mut out = vec![false; idle];
        for ch in text.chars() {
            let code = VARICODE[ch as usize - ' ' as usize];
            out.extend(code.chars().map(|b| b == '1'));
            out.extend([false, false]);
        }
        out.extend(std::iter::repeat_n(false, idle));
        out
    }

    /// BPSK with raised-cosine reversals, `off_hz` from centre.
    pub fn render(bits: &[bool], off_hz: f64, baud: f64, rate: f64) -> Vec<C32> {
        let sps = rate / baud;
        let n = (bits.len() as f64 * sps) as usize;
        let mut phases = vec![1.0f64];
        for &steady in bits {
            let last = phases[phases.len() - 1];
            phases.push(if steady { last } else { -last });
        }
        (0..n)
            .map(|i| {
                let s = i as f64 / sps;
                let (k, x) = (s as usize, s.fract());
                let blend = 0.5 * (1.0 + (std::f64::consts::PI * x).cos());
                let a = phases[k] * blend + phases[k + 1] * (1.0 - blend);
                let ph = std::f64::consts::TAU * off_hz * i as f64 / rate;
                C32::new((a * ph.cos()) as f32, (a * ph.sin()) as f32)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "cq cq de K1ABC K1ABC pse k 599";

    fn rng(mut seed: u32) -> impl FnMut() -> f32 {
        move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        }
    }

    fn noisy(iq: &[C32], amp: f32, seed: u32) -> Vec<C32> {
        let mut r = rng(seed);
        iq.iter()
            .map(|z| z + C32::new(r() + r() + r(), r() + r() + r()) * amp)
            .collect()
    }

    #[test]
    fn varicode_is_unambiguous() {
        let m = varicode_map();
        assert!(m.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(VARICODE.iter().all(|c| !c.contains("00")));
    }

    #[test]
    fn identifies_speed_and_carrier() {
        let mut c = Classifier::new();
        for baud in BAUDS {
            for off in [-14.0, 0.0, 9.3] {
                for text in [TEXT, ""] {
                    let iq = tx::render(&tx::keying(text, 80), off, baud, TAP_RATE);
                    let iq = noisy(&iq[..iq.len().min(N)], 0.2, 7);
                    if iq.len() < MIN_SAMPLES {
                        continue;
                    }
                    let f = c
                        .classify(&iq)
                        .unwrap_or_else(|| panic!("{baud} {off} {text:?}"));
                    assert_eq!(f.baud, baud, "{off} {text:?} {f:?}");
                    assert!((f.off_hz - off).abs() < 0.5, "{off}: {f:?}");
                }
            }
        }
    }

    #[test]
    fn carriers_morse_and_noise_are_not_psk() {
        let mut c = Classifier::new();
        let t = |i: usize| i as f64 / TAP_RATE;
        let carrier: Vec<C32> = (0..N)
            .map(|i| C32::from_polar(1.0, (t(i) * 5.0 * std::f64::consts::TAU) as f32))
            .collect();
        for seed in 0..20 {
            assert_eq!(c.classify(&noisy(&carrier, 0.2, seed)), None);
            assert_eq!(
                c.classify(&noisy(&vec![C32::default(); N], 1.0, seed)),
                None
            );
            // Dits whose own rhythm is on PSK31's symbol rate: the worst case.
            for hz in [15.625, 31.25] {
                let dits: Vec<C32> = (0..N)
                    .map(|i| C32::new(f32::from((t(i) * hz).fract() < 0.5), 0.0))
                    .collect();
                assert_eq!(c.classify(&noisy(&dits, 0.2, seed)), None, "dits {hz}");
            }
        }
    }

    #[test]
    fn reads_every_speed() {
        for baud in BAUDS {
            for off in [-1.5, 0.0, 2.0] {
                let iq = tx::render(&tx::keying(TEXT, 40), off, baud, TAP_RATE);
                let iq = noisy(&iq, 0.2, 3);
                let mut rx = PskRx::new(baud);
                let mut out = Vec::new();
                // Var of noisy(): 2·3/12·amp², over the tap's rate.
                let n0 = 0.5 * 0.04 / TAP_RATE as f32;
                for (i, &z) in iq.iter().enumerate() {
                    rx.push(z, n0, i as f64, &mut out);
                }
                let got: String = out.iter().map(|c| c.ch).collect();
                assert!(got.contains(TEXT), "{baud} {off}: {got:?}");
                assert!(
                    (rx.offset_hz() - off).abs() < 0.5,
                    "{off} {}",
                    rx.offset_hz()
                );
                assert!(out.iter().filter(|c| c.conf > 0.9).count() >= TEXT.len());
            }
        }
    }
}
