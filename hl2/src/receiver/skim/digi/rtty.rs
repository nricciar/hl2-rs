//! RTTY receiver: non-coherent FSK, Baudot (ITA2), start/stop framing.
//!
//! Ported from sdroxide's `sdroxide-dsp/src/rtty.rs` (GPL-3.0-or-later,
//! <https://github.com/dividebysandwich/sdroxide>): one integrate-and-dump
//! matched filter per tone, automatic threshold correction so a selective fade
//! on one tone doesn't decide the bits, AFC, and output held back until the
//! start and stop bits have been right for a while.
//!
//! hl2-rs changes:
//!
//! * Takes the skimmer's 1500 Hz complex tap rather than audio.
//! * One front end feeds a normal and an inverted framer, so either polarity
//!   is found without the operator choosing one ([`RttyRx::choose`]).
//! * Characters are framed whole. sdroxide clocks the bits from the start
//!   bit's edge, and in noise that one edge is often a fifth of a bit off,
//!   which costs more than the noise on the bits themselves. Here the last
//!   character's worth of samples is kept, and each candidate start is slid
//!   to where start, data and stop bits together fit best ([`Framer`]).
//! * The stop bit must *last*: amateur RTTY sends 1.5, so a character whose
//!   stop is followed at once by space was not a character. That is what
//!   separates RTTY from unframed FSK, which passes a one-bit check half the
//!   time.
//! * Unshift on space, as contest software assumes: `599 K3LR` is sent without
//!   a LTRS after the space.
//! * Every character carries a confidence from its bits' likelihood ratios.

use num_complex::Complex;

use super::super::callsign::TimedChar;
use super::tap::{ComplexFir, TAP_RATE};
use crate::receiver::demod::dsp::Nco;

type C32 = Complex<f32>;

/// Tone spacing (Hz).
pub const SHIFT_HZ: f64 = 170.0;
/// Speeds tried.
pub const BAUDS: [f64; 2] = [45.45, 75.0];

const LTRS: u8 = 31;
const FIGS: u8 = 27;

/// ITA2 letters / US-TTY figures by 5-bit value; `\0` = nothing printable.
/// The skimmer shows one line, so CR and LF both become a space.
const LETTERS: [char; 32] = [
    '\0', 'E', ' ', 'A', ' ', 'S', 'I', 'U', ' ', 'D', 'R', 'J', 'N', 'F', 'C', 'K', 'T', 'Z', 'L',
    'W', 'H', 'Y', 'P', 'Q', 'O', 'B', 'G', '\0', 'M', 'X', 'V', '\0',
];
const FIGURES: [char; 32] = [
    '\0', '3', ' ', '-', ' ', '\0', '8', '7', ' ', '$', '4', '\'', ',', '!', ':', '(', '5', '"',
    ')', '2', '#', '6', '0', '1', '9', '?', '&', '\0', '.', '/', ';', '\0',
];
const SPACE: u8 = 4;

/// Tap samples of filter in front of the tone detectors (~43 ms).
const FIR_TAPS: usize = 65;
const FIR_BETA: f64 = 5.0;
/// AFC gain per sample, and how far it may go: the detector is within a few
/// Hz, and a contest neighbour is not far beyond this.
const AFC_GAIN: f32 = 1.6e-3;
const AFC_LIMIT_HZ: f32 = 40.0;
/// AFC runs only while one tone has clearly held for this much of a bit.
const AFC_SETTLE: f32 = 0.25;
const AFC_SEP_MIN: f32 = 0.2;
/// Automatic threshold correction: per-sample smoothing of each tone's own
/// level, how fast a tone unheard for [`ATC_IDLE_BITS`] is let back in, and
/// the largest correction (~16 dB).
const ATC_SMOOTH: f32 = 0.043;
const ATC_RELAX: f32 = ATC_SMOOTH / 4.0;
const ATC_IDLE_BITS: f32 = 12.0;
const ATC_MIN_RATIO: f32 = 0.15;

/// Character attempts the framing success rate looks back over, how many are
/// needed before it means anything, and the share that must have framed.
const RATE_WINDOW: u32 = 10;
const MIN_ATTEMPTS: u32 = 7;
const RATE_MIN: f32 = 0.8;
/// To be taken for RTTY at all, this many in a row, or all but one of
/// [`RATE_WINDOW`]. Unframed FSK passes a quarter of the time, and gets
/// thousands of tries a day.
const FIRST_RUN: u32 = 8;
/// …with characters at least this sure on average.
const FIRST_CONF: f32 = 0.5;
/// …and with exactly one tone present at each bit: ±1 is perfect. Two Morse
/// stations a shift apart are both on, or both off, half the time.
const FIRST_FIT: f32 = 0.75;
/// Below this share the held-back characters are noise.
const RATE_HOPELESS: f32 = 0.5;
/// Characters held back until the framing is trusted: the whole replay.
const PENDING_CAP: usize = 48;
/// A character less likely than this to be right is not shown. The bits of
/// pure noise multiply out to well under it.
const MIN_CONF: f32 = 0.2;
/// How far a character may be slid from its start edge to fit (bits).
const SLIDE: f32 = 0.4;
/// How long past the stop bit's own strobe the line must stay at mark, in
/// bits. The matched filter shows an edge half a bit late, so 0.72 catches a
/// one-bit stop (edge at 0.5) and passes the usual 1.42 or more (at 0.92).
const STOP_HOLD: f32 = 0.72;

/// Sliding integrate-and-dump over one bit.
struct Integrator {
    ring: Vec<C32>,
    pos: usize,
    // f64, so the running sum can't drift over an hours-long stream.
    sum: Complex<f64>,
}

impl Integrator {
    fn new(len: usize) -> Self {
        Integrator {
            ring: vec![C32::default(); len.max(1)],
            pos: 0,
            sum: Complex::new(0.0, 0.0),
        }
    }

    /// Push one sample; returns the window mean.
    fn push(&mut self, z: C32) -> C32 {
        let old = std::mem::replace(&mut self.ring[self.pos], z);
        self.pos = (self.pos + 1) % self.ring.len();
        self.sum += Complex::new((z.re - old.re) as f64, (z.im - old.im) as f64);
        let k = 1.0 / self.ring.len() as f64;
        C32::new((self.sum.re * k) as f32, (self.sum.im * k) as f32)
    }
}

/// ln I₀(x), near enough: quadratic at the origin, linear far out.
fn ln_i0(x: f32) -> f32 {
    (1.0 + x * x).sqrt() - 1.0
}

/// Tone detection for one baud rate.
struct Front {
    baud: f32,
    spb: f32,
    tune: Nco,
    lpf: ComplexFir,
    to_mark: Nco,
    to_space: Nco,
    mark: Integrator,
    space: Integrator,
    afc_hz: f32,
    prev_win: C32,
    prev_mark: bool,
    win_run: f32,
    ref_mark: f32,
    ref_space: f32,
    mark_idle: f32,
    space_idle: f32,
    /// Power in the tone that is *not* being sent, sampled at bit centres:
    /// noise plus whatever a neighbour puts there.
    other: f32,
}

/// What the front end makes of one sample.
#[derive(Clone, Copy, Default)]
struct Tone {
    /// Which tone is present: above zero for the upper one. Each tone is
    /// against its own level, so ±1 is a clean bit.
    d: f32,
    /// Probability that the sign of `d` is right.
    p: f32,
    /// Power in the weaker branch.
    loser: f32,
}

impl Front {
    fn new(baud: f64) -> Self {
        let step = std::f64::consts::TAU * (SHIFT_HZ / 2.0) / TAP_RATE;
        let spb = TAP_RATE / baud;
        let len = spb.round() as usize;
        Front {
            baud: baud as f32,
            spb: spb as f32,
            tune: Nco::new(0.0),
            // Both tones and their first sidebands, and as little of the next
            // station as that allows.
            lpf: ComplexFir::lowpass(FIR_TAPS, SHIFT_HZ / 2.0 + 1.2 * baud, TAP_RATE, FIR_BETA),
            to_mark: Nco::new(step),
            to_space: Nco::new(-step),
            mark: Integrator::new(len),
            space: Integrator::new(len),
            afc_hz: 0.0,
            prev_win: C32::default(),
            prev_mark: true,
            win_run: 0.0,
            ref_mark: 0.0,
            ref_space: 0.0,
            mark_idle: 0.0,
            space_idle: 0.0,
            other: 0.0,
        }
    }

    /// `n0` is the noise power per Hz.
    fn push(&mut self, z: C32, n0: f32) -> Tone {
        let z = self.lpf.push(self.tune.step(z));
        let m = self.mark.push(self.to_mark.step(z));
        let s = self.space.push(self.to_space.step(z));
        let (em, es) = (m.norm(), s.norm());
        let total = em + es;
        if self.ref_mark <= 0.0 && self.ref_space <= 0.0 && total > 1e-20 {
            self.ref_mark = total * 0.5;
            self.ref_space = total * 0.5;
        }
        let d = em / self.ref_mark.max(1e-20) - es / self.ref_space.max(1e-20);
        let upper = d > 0.0;

        // How sure: the likelihood ratio of the two tones, each expected at
        // its own recent level, in this much noise.
        let nb = (n0 * self.baud).max(self.other).max(1e-30);
        let like = |e: f32, r: f32| ln_i0(2.0 * r * e / nb) - r * r / nb;
        let llr = like(em, self.ref_mark) - like(es, self.ref_space);
        let llr = if upper { llr } else { -llr };
        let p = 1.0 / (1.0 + (-llr.clamp(0.0, 40.0)).exp());

        let idle_limit = ATC_IDLE_BITS * self.spb;
        if upper {
            self.ref_mark += ATC_SMOOTH * (em - self.ref_mark);
            self.space_idle += 1.0;
            self.mark_idle = 0.0;
            if self.space_idle > idle_limit {
                self.ref_space += ATC_RELAX * (self.ref_mark - self.ref_space);
            }
        } else {
            self.ref_space += ATC_SMOOTH * (es - self.ref_space);
            self.mark_idle += 1.0;
            self.space_idle = 0.0;
            if self.mark_idle > idle_limit {
                self.ref_mark += ATC_RELAX * (self.ref_space - self.ref_mark);
            }
        }
        let floor = self.ref_mark.max(self.ref_space) * ATC_MIN_RATIO;
        self.ref_mark = self.ref_mark.max(floor);
        self.ref_space = self.ref_space.max(floor);

        // AFC: the winning branch turns at exactly the tuning error, already
        // averaged over a bit.
        self.win_run = if upper == self.prev_mark {
            self.win_run + 1.0
        } else {
            0.0
        };
        let win = if upper { m } else { s };
        let sep = if total > 1e-20 {
            (em - es).abs() / total
        } else {
            0.0
        };
        if sep > AFC_SEP_MIN && self.win_run > AFC_SETTLE * self.spb {
            let d = win * self.prev_win.conj();
            let err = d.arg() * (TAP_RATE / std::f64::consts::TAU) as f32;
            let err = err.clamp(-AFC_LIMIT_HZ, AFC_LIMIT_HZ);
            self.afc_hz = (self.afc_hz + AFC_GAIN * err).clamp(-AFC_LIMIT_HZ, AFC_LIMIT_HZ);
            self.tune
                .set_step(std::f64::consts::TAU * self.afc_hz as f64 / TAP_RATE);
        }
        self.prev_win = win;
        self.prev_mark = upper;
        Tone {
            d,
            p,
            loser: em.min(es).powi(2),
        }
    }
}

/// Finds the characters for one polarity.
struct Framer {
    /// The lower tone is mark.
    reverse: bool,
    /// Samples (of the arm's own count) up to here have been dealt with.
    done: u64,
    figs: bool,
    /// The last character attempts, newest in bit 0: 1 = framed.
    history: u32,
    attempts: u32,
    /// Framed minus twice failed, over its life: which framer fits best.
    score: i32,
    /// Running mean of the framed characters' confidence.
    sure: f32,
    /// Running mean of how far apart the tones were at each bit.
    fit: f32,
    pending: Vec<TimedChar>,
    /// When a character last framed.
    framed_ms: f64,
}

/// The last couple of characters' worth of samples.
struct Recent {
    ring: Vec<Tone>,
    /// Samples pushed so far.
    head: u64,
}

impl Recent {
    const LEN: usize = 512;

    fn new() -> Self {
        Recent {
            ring: vec![Tone::default(); Self::LEN],
            head: 0,
        }
    }

    fn push(&mut self, t: Tone) {
        self.ring[(self.head % Self::LEN as u64) as usize] = t;
        self.head += 1;
    }

    fn at(&self, i: u64) -> Tone {
        self.ring[(i % Self::LEN as u64) as usize]
    }
}

impl Framer {
    fn new(reverse: bool) -> Self {
        Framer {
            reverse,
            done: 1,
            figs: false,
            history: 0,
            attempts: 0,
            score: 0,
            sure: 0.0,
            fit: 0.0,
            pending: Vec::new(),
            framed_ms: f64::NEG_INFINITY,
        }
    }

    fn rate(&self) -> f32 {
        let good = (self.history & ((1 << RATE_WINDOW) - 1)).count_ones();
        good as f32 / self.attempts.max(1) as f32
    }

    /// The framing has held long enough to trust the text.
    fn locked(&self) -> bool {
        self.attempts >= MIN_ATTEMPTS && self.rate() >= RATE_MIN
    }

    /// The framing is good enough to call the signal RTTY in the first place.
    fn convincing(&self) -> bool {
        let run = (self.history & ((1 << FIRST_RUN) - 1)).count_ones();
        let all = self.attempts >= FIRST_RUN && run == FIRST_RUN;
        let most = self.attempts >= RATE_WINDOW
            && self.rate() * RATE_WINDOW as f32 >= RATE_WINDOW as f32 - 1.5;
        (all || most) && self.sure >= FIRST_CONF && self.fit >= FIRST_FIT
    }

    fn note(&mut self, ok: bool) {
        self.history = (self.history << 1) | u32::from(ok);
        self.attempts = (self.attempts + 1).min(RATE_WINDOW);
        self.score += if ok { 1 } else { -2 };
        if self.rate() < RATE_HOPELESS {
            self.pending.clear();
        }
    }

    /// Look for a character in the samples not dealt with yet. Works a whole
    /// character behind the newest, so all of one is there to be judged.
    /// Returns the noise seen in the unused tone while one framed.
    fn step(&mut self, r: &Recent, spb: f32, now_ms: f64) -> Option<f32> {
        // Start edge → its strobe (half a bit: the matched filter shows edges
        // late) → six more bits → the stop bit's hold, slid as far as allowed.
        let span = ((0.5 + 6.0 + STOP_HOLD + SLIDE) * spb).ceil() as u64 + 1;
        if self.done + span >= r.head {
            return None;
        }
        let i = self.done;
        self.done += 1;
        let sign = if self.reverse { -1.0 } else { 1.0 };
        let level = |i: u64| r.at(i).d * sign;
        if !(level(i - 1) > 0.0 && level(i) <= 0.0) {
            return None;
        }
        // Slide it to the best fit: start low, stop high, data either but
        // firmly so.
        let strobe = |start: f32, bit: usize| (start + bit as f32 * spb).round() as u64;
        let slide = (SLIDE * spb) as i64;
        let mut best = (f32::NEG_INFINITY, 0.0f32);
        for d in -slide..=slide {
            let off = 0.5 * spb + d as f32;
            let v = |bit: usize| level(i + strobe(off, bit)).clamp(-1.0, 1.0);
            let fit = v(6) - v(0) + (1..6).map(|b| v(b).abs()).sum::<f32>();
            if fit > best.0 {
                best = (fit, off);
            }
        }
        let off = best.1;
        let at = |bit: usize| i + strobe(off, bit);
        if level(at(0)) > 0.0 {
            // Not a start bit at all, just a blip.
            return None;
        }
        let hold = at(6) + (STOP_HOLD * spb) as u64;
        let mut value = 0u8;
        for b in 0..5 {
            value |= u8::from(level(at(b + 1)) > 0.0) << b;
        }
        // Nobody sends the blank (all space); inverted diddles look like it.
        if level(at(6)) <= 0.0 || level(hold) <= 0.0 || value == 0 {
            self.note(false);
            if self.locked() {
                let end_ms = now_ms - (r.head - at(6)) as f64 / TAP_RATE * 1000.0;
                self.push_drop(spb, end_ms);
            }
            return None;
        }
        self.note(true);
        self.done = hold;
        let conf: f32 = (0..7).map(|b| r.at(at(b)).p).product();
        self.sure += 0.25 * (conf - self.sure);
        self.fit += 0.25 * (best.0 / 7.0 - self.fit);
        let end_ms = now_ms - (r.head - at(6)) as f64 / TAP_RATE * 1000.0;
        self.framed_ms = end_ms;
        self.character(value, conf, spb, end_ms);
        Some((0..7).map(|b| r.at(at(b)).loser).sum::<f32>() / 7.0)
    }

    /// Emit a dropped-character sentinel (`'\u{FFFD}'`) so callsign evidence
    /// marks any adjacent word as clipped (prevents `VE6AV` → `VE6A`).
    fn push_drop(&mut self, spb: f32, end_ms: f64) {
        if self.pending.last().is_some_and(|c| c.ch == '\u{FFFD}') {
            return;
        }
        if self.pending.len() >= PENDING_CAP {
            self.pending.remove(0);
        }
        let bit_ms = spb as f64 / TAP_RATE * 1000.0;
        self.pending.push(TimedChar {
            ch: '\u{FFFD}',
            start_ms: end_ms - 7.0 * bit_ms,
            end_ms,
            conf: 0.0,
        });
    }

    /// Turn the framed value into text.
    fn character(&mut self, value: u8, conf: f32, spb: f32, end_ms: f64) {
        match value {
            LTRS => self.figs = false,
            FIGS => self.figs = true,
            v => {
                let table = if self.figs { &FIGURES } else { &LETTERS };
                let ch = table[v as usize];
                if v == SPACE {
                    self.figs = false;
                }
                if ch == '\0' {
                    return;
                }
                if conf < MIN_CONF {
                    self.push_drop(spb, end_ms);
                    return;
                }
                if self.pending.len() >= PENDING_CAP {
                    self.pending.remove(0);
                }
                let bit_ms = spb as f64 / TAP_RATE * 1000.0;
                self.pending.push(TimedChar {
                    ch,
                    start_ms: end_ms - 7.0 * bit_ms,
                    end_ms,
                    conf,
                });
            }
        }
    }
}

/// RTTY on one tone pair whose middle is at the tap's centre. Starts out
/// trying every speed and polarity; [`Self::choose`] settles on one.
pub struct RttyRx {
    arms: Vec<Arm>,
    chosen: bool,
}

/// One speed being tried: its front end, and a framer per polarity.
struct Arm {
    front: Front,
    recent: Recent,
    framers: Vec<Framer>,
}

impl RttyRx {
    pub fn new() -> Self {
        RttyRx {
            arms: BAUDS
                .iter()
                .map(|&b| Arm {
                    front: Front::new(b),
                    recent: Recent::new(),
                    framers: vec![Framer::new(false), Framer::new(true)],
                })
                .collect(),
            chosen: false,
        }
    }

    /// Feed one tap sample. `n0` is the noise power per Hz at the tap's scale.
    pub fn push(&mut self, z: C32, n0: f32, now_ms: f64) {
        for a in &mut self.arms {
            a.recent.push(a.front.push(z, n0));
            for f in &mut a.framers {
                if let Some(loser) = f.step(&a.recent, a.front.spb, now_ms) {
                    a.front.other += 0.3 * (loser - a.front.other);
                }
            }
        }
    }

    /// Settle on the speed and polarity that frames, if one does by now.
    pub fn choose(&mut self) -> bool {
        if self.chosen {
            return true;
        }
        let best = self
            .arms
            .iter()
            .enumerate()
            .flat_map(|(a, arm)| {
                arm.framers
                    .iter()
                    .enumerate()
                    .map(move |(f, fr)| (a, f, fr))
            })
            .filter(|(_, _, f)| f.convincing())
            .max_by_key(|(_, _, f)| f.score)
            .map(|(a, f, _)| (a, f));
        let Some((a, f)) = best else { return false };
        self.arms.swap(0, a);
        self.arms.truncate(1);
        self.arms[0].framers.swap(0, f);
        self.arms[0].framers.truncate(1);
        self.chosen = true;
        true
    }

    /// Take the text decoded since the last call. Empty until a speed is
    /// chosen, and while the framing is not holding.
    pub fn take(&mut self, out: &mut Vec<TimedChar>) {
        let f = &mut self.arms[0].framers[0];
        if self.chosen && f.locked() {
            out.append(&mut f.pending);
        }
    }

    pub fn baud(&self) -> f64 {
        self.arms[0].front.baud as f64
    }

    /// Where the middle of the pair is, relative to the tap's centre (Hz).
    pub fn offset_hz(&self) -> f64 {
        self.arms[0].front.afc_hz as f64
    }

    /// Where mark is relative to the middle of the pair (Hz).
    pub fn mark_hz(&self) -> f64 {
        if self.arms[0].framers[0].reverse {
            -SHIFT_HZ / 2.0
        } else {
            SHIFT_HZ / 2.0
        }
    }

    /// When a character (a diddle counts) last framed, while trusted.
    pub fn heard_ms(&self) -> f64 {
        let f = &self.arms[0].framers[0];
        if f.locked() {
            f.framed_ms
        } else {
            f64::NEG_INFINITY
        }
    }
}

impl Default for RttyRx {
    fn default() -> Self {
        Self::new()
    }
}

/// Test transmitter.
#[cfg(test)]
pub mod tx {
    use super::*;

    /// `text` as tone decisions `(mark, seconds)`: 1.5 stop bits, shift codes
    /// as needed, unshift on space.
    pub fn keying(text: &str, baud: f64) -> Vec<(bool, f64)> {
        let bit = 1.0 / baud;
        let mut out = Vec::new();
        let mut send = |v: u8| {
            out.push((false, bit));
            for i in 0..5 {
                out.push(((v >> i) & 1 == 1, bit));
            }
            out.push((true, 1.5 * bit));
        };
        let mut figs = false;
        for ch in text.chars() {
            match ch {
                ' ' => {
                    send(SPACE);
                    figs = false;
                }
                // A diddle: what a station sends while it has nothing to say.
                '~' => {
                    send(LTRS);
                    figs = false;
                }
                _ => {
                    let find = |t: &[char; 32]| t.iter().position(|&c| c == ch).map(|v| v as u8);
                    let (v, want) = match find(&LETTERS) {
                        Some(v) => (v, false),
                        None => (find(&FIGURES).expect("sendable"), true),
                    };
                    if want != figs {
                        send(if want { FIGS } else { LTRS });
                        figs = want;
                    }
                    send(v);
                }
            }
        }
        out
    }

    /// Phase-continuous FSK centred on `off_hz` at `rate`, mark on the upper
    /// tone unless `reverse`.
    pub fn render(keys: &[(bool, f64)], off_hz: f64, reverse: bool, rate: f64) -> Vec<C32> {
        let mut out = Vec::new();
        let (mut ph, mut t_end) = (0.0f64, 0.0f64);
        for &(mark, dur) in keys {
            t_end += dur;
            let side = if mark != reverse { 0.5 } else { -0.5 };
            let step = std::f64::consts::TAU * (off_hz + side * SHIFT_HZ) / rate;
            while (out.len() as f64) < t_end * rate {
                out.push(C32::new(ph.cos() as f32, ph.sin() as f32));
                ph = (ph + step) % std::f64::consts::TAU;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn receive(iq: &[C32], n0: f32) -> (bool, String, RttyRx) {
        let mut rx = RttyRx::new();
        for (i, &z) in iq.iter().enumerate() {
            rx.push(z, n0, i as f64 / TAP_RATE * 1000.0);
        }
        // It works a character behind.
        for i in 0..350 {
            rx.push(
                C32::default(),
                n0,
                (iq.len() + i) as f64 / TAP_RATE * 1000.0,
            );
        }
        let ok = rx.choose();
        let mut out = Vec::new();
        rx.take(&mut out);
        (ok, out.iter().map(|c| c.ch).collect(), rx)
    }

    #[test]
    fn reads_both_speeds_and_polarities_off_frequency() {
        let text = "CQ TEST K3LR K3LR CQ 599 K3LR 73";
        for baud in BAUDS {
            for reverse in [false, true] {
                for off in [-15.0, 0.0, 12.0] {
                    let keys = tx::keying(&format!("~~~~{text} "), baud);
                    let iq = tx::render(&keys, off, reverse, TAP_RATE);
                    let (ok, got, rx) = receive(&iq, 1e-7);
                    assert!(ok, "{baud} {reverse} {off}");
                    assert_eq!(rx.mark_hz() < 0.0, reverse);
                    assert!((rx.baud() - baud).abs() < 0.1);
                    assert!(
                        (rx.offset_hz() - off).abs() < 3.0,
                        "{off}: {}",
                        rx.offset_hz()
                    );
                    // An off-frequency start may cost the first character.
                    assert!(got.contains(&text[1..]), "{baud} {reverse} {off}: {got:?}");
                }
            }
        }
    }

    /// Random FSK at the right shift and speed, with no start or stop bits.
    #[test]
    fn unframed_fsk_does_not_lock() {
        let mut seed = 0x1234_5678u32;
        let mut locks = 0;
        for _ in 0..40 {
            let keys: Vec<(bool, f64)> = (0..300)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 30 & 1 == 1, 1.0 / 45.45)
                })
                .collect();
            let iq = tx::render(&keys, 0.0, false, TAP_RATE);
            locks += usize::from(receive(&iq, 1e-7).0);
        }
        assert!(locks <= 1, "{locks} of 40 random FSK bursts read as RTTY");
    }
}
