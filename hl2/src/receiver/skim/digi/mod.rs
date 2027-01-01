//! # RTTY / PSK skimmer
//!
//! Finds and reads every RTTY and BPSK station in one RX slot's window that
//! sits in that mode's part of the band ([`hl2_common::SkimKind::segments`]).
//! The counterpart of [`crate::receiver::cw`] for the machine-timed modes: no
//! model, just demodulators, so it is cheap and always built.
//!
//! 1. **Detection.** A streaming STFT at ~12 Hz per bin, averaged for ~0.7 s,
//!    over a low-quantile regional noise floor
//!    ([`super::noisefloor::update_regions_low`]) that survives a contest
//!    filling most of the band. RTTY shows as two ridges 170 Hz apart, PSK as
//!    a narrow peak.
//! 2. **Trial.** A candidate gets a narrowband tap ([`tap`]), replays the last
//!    few seconds through it, and has to prove itself: RTTY by framing
//!    character after character ([`rtty`]), PSK by its squared spectrum
//!    ([`psk::Classifier`]). One that doesn't is dropped and left alone for a
//!    while, so birdies and other modes can't hold tracks.
//! 3. **Reading.** A proven track decodes until its station stops. Its two
//!    tones are claimed, so the false pairs neighbouring stations make between
//!    them are not tried.
//!
//! Callsigns are judged by the same [`CallEvidence`] as CW's.
//!
//! The front end is hl2-rs's own. sdroxide's skimmer demodulates straight from
//! the detector's FFT bins; their 21 ms window is longer than a PSK63 or
//! PSK125 symbol, so it reads PSK31 only.

pub mod psk;
pub mod rtty;
pub mod tap;

use std::sync::Arc;

use hl2_common::{SkimKind, SkimMode, SkimRange, SkimSpot, skim_coverage};
use num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use super::callsign::{CallEvidence, TimedChar};
use super::{SpotInfo, next_track_id, noisefloor};
use psk::{Classifier, PskRx};
use rtty::{RttyRx, SHIFT_HZ};
use tap::{Bank, FRAME_MS, HOP_OUT, Tap};

type C32 = Complex<f32>;

/// Fraction of the window, either side of the NCO, that is used. The rest is
/// DDC filter roll-off (the CW skimmer and auto decode use the same).
const EDGE_FRAC: f64 = 0.45;
/// Target detector bin width (Hz): 4096 points at 48 kHz, 32768 at 384 kHz.
const TARGET_BIN_HZ: f64 = 11.72;
/// Averaging of the detector's spectrum, per frame (~0.7 s at 43 ms).
const SMOOTH: f32 = 0.06;
/// Frames averaged before anything is looked for.
const WARMUP: u32 = 8;
/// Detector frames between looks for new stations (~170 ms).
const LOOK_EVERY: u32 = 4;
/// Bins per noise-floor region (~3 kHz).
const REGION_BINS: usize = 256;
/// Mean noise over the lowest-fifth quantile, at [`SMOOTH`]'s averaging
/// (measured by `the_low_quantile_floor_is_the_noise`).
const LOW_TO_MEAN: f32 = 1.19;
/// Either RTTY tone must hold this many times the noise in its ~60 Hz…
const TONE_RATIO: f32 = 2.0;
/// …be within this power ratio of the other (12 dB of selective fading)…
const TONE_BALANCE: f32 = 16.0;
/// …and both must stand this far over the dip between them.
const TONE_DIP: f32 = 1.6;
/// Half-width (bins) of the band a tone's power is summed over.
const TONE_HALF: i64 = 2;
/// A PSK peak's three bins must hold this many times the noise.
const PEAK_RATIO: f32 = 2.5;
/// How long an RTTY candidate gets once its replay is through (ms).
const TRIAL_MS: f64 = 4_000.0;
/// How long a failed candidate's frequency is left alone (ms), and how close
/// counts as the same frequency (Hz).
const RTTY_COOL: (f64, f64) = (5_000.0, 12.0);
const PSK_COOL: (f64, f64) = (1_500.0, 5.0);
/// A tone this close to a proven RTTY station's is that station's (Hz).
const CLAIM_HZ: f64 = 25.0;
/// Trials at once, tracks at once (trials included, so well over what a full
/// contest band holds), and PSK candidates per look.
const MAX_TRIALS: usize = 48;
const MAX_TRACKS: usize = 256;
const MAX_PSK_LOOKS: usize = 12;
/// A track is "active" this long after its signal was last there, its
/// transmission is over after this long, and it is dropped after this long.
const ACTIVE_MS: f64 = 1_500.0;
const OVER_MS: f64 = 2_500.0;
const PRUNE_MS: f64 = 8_000.0;
/// Characters of decoded text kept per track.
const MAX_TEXT: usize = 64;
/// Letters and digits a station without a callsign needs to be listed.
const MIN_MEATY: usize = 10;
/// Evidence within this of a track (Hz) is the same channel's: both sides of
/// a contact share it.
const RTTY_CHANNEL_HZ: f64 = 30.0;
const PSK_CHANNEL_HZ: f64 = 10.0;
/// The same call this close by is one station heard twice (Hz): an image, or
/// an over-driven transmitter's extra tones.
const SAME_CALL_HZ: f64 = 1_000.0;
/// Characters needed before the frequency spread means anything, and the
/// spread that is too much to post (Hz, one sigma).
const MIN_FREQ_CHARS: u32 = 8;
const MAX_FREQ_STD_HZ: f64 = 10.0;

/// Sub-bin offset of a peak from three adjacent bin powers, in
/// `[-0.5, 0.5]`: a parabola through the log powers.
pub(super) fn parabola(a: f32, b: f32, c: f32) -> f64 {
    let ln = |x: f32| x.max(1e-37).ln() as f64;
    let (a, b, c) = (ln(a), ln(b), ln(c));
    let denom = a - 2.0 * b + c;
    if denom < 0.0 {
        (0.5 * (a - c) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    }
}

enum Decoder {
    Rtty(RttyRx),
    Psk(Box<PskRx>),
}

struct Track {
    id: u64,
    /// Where the tap is centred, from the NCO (Hz): the middle of an RTTY
    /// pair, or a PSK carrier.
    centre: f64,
    tap: Tap,
    /// Next bank frame to read.
    cursor: u64,
    dec: Decoder,
    /// Shown to be what it is tried as. PSK tracks start out proven.
    proven: bool,
    /// When it was started (for a trial's time limit).
    born_ms: f64,
    /// When the signal was last there.
    heard_ms: f64,
    /// A transmission is under way in the channel's evidence.
    in_over: bool,
    channel: u64,
    text: String,
    snr_db: f32,
    /// Reported frequency over decoded characters: Welford.
    f_n: u32,
    f_mean: f64,
    f_m2: f64,
}

impl Track {
    fn kind(&self) -> SkimKind {
        match self.dec {
            Decoder::Rtty(_) => SkimKind::Rtty,
            Decoder::Psk(_) => SkimKind::Psk,
        }
    }

    fn mode(&self) -> SkimMode {
        match &self.dec {
            Decoder::Rtty(d) if d.baud() > 60.0 => SkimMode::Rtty75,
            Decoder::Rtty(_) => SkimMode::Rtty45,
            Decoder::Psk(d) if d.baud() > 100.0 => SkimMode::Psk125,
            Decoder::Psk(d) if d.baud() > 50.0 => SkimMode::Psk63,
            Decoder::Psk(_) => SkimMode::Psk31,
        }
    }

    /// The middle of the signal now, from the NCO (Hz).
    fn middle(&self) -> f64 {
        self.centre
            + match &self.dec {
                Decoder::Rtty(d) => d.offset_hz(),
                Decoder::Psk(d) => d.offset_hz(),
            }
    }

    /// The frequency to report, from the NCO (Hz): mark, or the carrier.
    fn reported(&self) -> f64 {
        self.middle()
            + match &self.dec {
                Decoder::Rtty(d) => d.mark_hz(),
                Decoder::Psk(_) => 0.0,
            }
    }

    /// Half the width the signal takes up (Hz).
    fn half_width(&self) -> f64 {
        match &self.dec {
            Decoder::Rtty(d) => SHIFT_HZ / 2.0 + d.baud(),
            Decoder::Psk(d) => d.baud(),
        }
    }

    fn freq_std(&self) -> f64 {
        if self.f_n < 2 {
            return f64::INFINITY;
        }
        (self.f_m2 / (self.f_n - 1) as f64).sqrt()
    }

    /// Take in freshly decoded characters.
    fn add_text(&mut self, chars: &[TimedChar]) {
        for c in chars {
            // Dropped-character markers inform callsign evidence only, not display text.
            if c.ch == '\u{FFFD}' {
                continue;
            }
            // One line, so runs of space and line breaks are one space.
            if !(c.ch == ' ' && (self.text.is_empty() || self.text.ends_with(' '))) {
                self.text.push(c.ch);
            }
            let f = self.reported();
            self.f_n = self.f_n.saturating_add(1);
            let d = f - self.f_mean;
            self.f_mean += d / self.f_n as f64;
            self.f_m2 += d * (f - self.f_mean);
        }
        let n = self.text.chars().count();
        if n > MAX_TEXT {
            self.text = self.text.chars().skip(n - MAX_TEXT).collect();
        }
    }
}

/// Call evidence for one frequency, kept apart from the tracks so it outlives
/// them: a station silent during the other side's turn comes back to it.
struct Channel {
    id: u64,
    kind: SkimKind,
    hz: f64,
    ev: CallEvidence,
}

/// The RTTY/PSK skimmer for one RX slot. Feed it the slot's raw EP6 baseband
/// with [`DigiSkimmer::process`]; read [`DigiSkimmer::spots_detailed`]
/// whenever.
pub struct DigiSkimmer {
    rate: f64,
    nco_hz: f64,
    /// Conjugate incoming IQ (HL2 DDC inversion).
    conj: Vec<C32>,
    any: bool,
    // Detector.
    n: usize,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    inbuf: Vec<C32>,
    read_pos: usize,
    scratch: Vec<C32>,
    /// Averaged power and noise floor by offset bin, lowest frequency first
    /// (`avg[i]` is bin `i - n/2`).
    avg: Vec<f32>,
    floor: Vec<f32>,
    /// Running sum of `avg`, for band powers.
    cum: Vec<f64>,
    sort: Vec<u32>,
    /// Which bins may hold an RTTY tone / a PSK carrier.
    rtty_ok: Vec<bool>,
    psk_ok: Vec<bool>,
    frames: u32,
    /// Detector power per bin → noise power per Hz at a tap's scale.
    n0_per_floor: f32,
    // Tracks.
    bank: Bank,
    classifier: Classifier,
    tracks: Vec<Track>,
    channels: Vec<Channel>,
    /// `(kind, hz, until_ms)`.
    cooling: Vec<(SkimKind, f64, f64)>,
    samples: Vec<C32>,
    chars: Vec<TimedChar>,
}

impl DigiSkimmer {
    /// A skimmer for a slot running at `rate_hz` with its NCO on `nco_hz`.
    pub fn new(rate_hz: u32, nco_hz: u32) -> Self {
        let rate = rate_hz as f64;
        let nco = nco_hz as f64;
        let n = ((rate / TARGET_BIN_HZ) as usize).next_power_of_two();
        let bin = rate / n as f64;
        let usable = |off: f64| off.abs() <= rate * EDGE_FRAC;
        let covers = |k: SkimKind, off: f64| usable(off) && k.covers(nco + off);
        let mask = |k: SkimKind| -> Vec<bool> {
            (0..n)
                .map(|i| covers(k, (i as f64 - (n / 2) as f64) * bin))
                .collect()
        };
        let (rtty_ok, psk_ok) = (mask(SkimKind::Rtty), mask(SkimKind::Psk));
        let window: Vec<f32> = (0..n)
            .map(|i| {
                (std::f32::consts::PI * (i as f32 + 0.5) / n as f32)
                    .sin()
                    .powi(2)
            })
            .collect();
        let sum_sq: f32 = window.iter().map(|w| w * w).sum();
        DigiSkimmer {
            rate,
            nco_hz: nco,
            conj: Vec::new(),
            any: rtty_ok.iter().chain(&psk_ok).any(|&b| b),
            n,
            fft: FftPlanner::<f32>::new().plan_fft_forward(n),
            window,
            inbuf: Vec::new(),
            read_pos: 0,
            scratch: vec![C32::default(); n],
            avg: vec![0.0; n],
            floor: vec![0.0; n],
            cum: vec![0.0; n + 1],
            sort: Vec::with_capacity(REGION_BINS),
            rtty_ok,
            psk_ok,
            frames: 0,
            n0_per_floor: 1.0 / (sum_sq * rate as f32),
            bank: Bank::new(rate, |off| {
                covers(SkimKind::Rtty, off) || covers(SkimKind::Psk, off)
            }),
            classifier: Classifier::new(),
            tracks: Vec::new(),
            channels: Vec::new(),
            cooling: Vec::new(),
            samples: Vec::new(),
            chars: Vec::new(),
        }
    }

    /// Follow a DDC rate change, starting from a clean band.
    pub fn set_rate(&mut self, rate_hz: u32) {
        if (rate_hz as f64 - self.rate).abs() >= 1.0 {
            *self = DigiSkimmer::new(rate_hz, self.nco_hz as u32);
        }
    }

    /// The stretches of band covered, by kind.
    pub fn coverage(&self) -> Vec<SkimRange> {
        let half = (self.rate * EDGE_FRAC) as u32;
        let mut v = skim_coverage(SkimKind::Rtty, self.nco_hz as u32, half);
        v.extend(skim_coverage(SkimKind::Psk, self.nco_hz as u32, half));
        v
    }

    /// Feed a block of the slot's raw EP6 complex baseband (as the HL2 sends
    /// it: frequency-inverted).
    pub fn process(&mut self, iq: &[C32]) {
        if !self.any || iq.is_empty() {
            return;
        }
        let mut block = std::mem::take(&mut self.conj);
        block.clear();
        block.extend(iq.iter().map(|c| c.conj()));
        self.bank.push(&block);
        self.inbuf.extend_from_slice(&block);
        self.conj = block;

        while self.read_pos + self.n <= self.inbuf.len() {
            for ((s, x), w) in self
                .scratch
                .iter_mut()
                .zip(&self.inbuf[self.read_pos..])
                .zip(&self.window)
            {
                *s = x * w;
            }
            self.fft.process(&mut self.scratch);
            self.on_spectrum();
            self.read_pos += self.n / 2;
        }
        if self.read_pos >= self.n {
            self.inbuf.drain(..self.read_pos);
            self.read_pos = 0;
        }
        self.run_tracks();
    }

    /// The tap clock now (ms).
    fn now_ms(&self) -> f64 {
        self.bank.head() as f64 * FRAME_MS
    }

    fn on_spectrum(&mut self) {
        let half = self.n / 2;
        // A plain mean until there is a full averaging time of it.
        let a = SMOOTH.max(1.0 / (self.frames + 1) as f32);
        for (i, avg) in self.avg.iter_mut().enumerate() {
            let p = self.scratch[(i + half) % self.n].norm_sqr();
            *avg += a * (p - *avg);
        }
        self.frames = self.frames.saturating_add(1);
        if self.frames < WARMUP || !self.frames.is_multiple_of(LOOK_EVERY) {
            return;
        }
        noisefloor::update_regions_low(
            &mut self.floor,
            &self.avg,
            &mut self.sort,
            REGION_BINS,
            LOW_TO_MEAN,
        );
        let mut sum = 0.0;
        for (c, &p) in self.cum[1..].iter_mut().zip(&self.avg) {
            sum += p as f64;
            *c = sum;
        }
        let now = self.now_ms();
        self.cooling.retain(|c| c.2 > now);
        self.look_for_rtty(now);
        self.look_for_psk(now);
        self.measure(now);
        for c in &mut self.channels {
            c.ev.expire(now);
        }
        let tracks = &self.tracks;
        self.channels
            .retain(|c| !c.ev.is_empty() || tracks.iter().any(|t| t.channel == c.id));
    }

    /// Averaged power in bins `lo..=hi` (indices into `avg`, clipped).
    fn band(&self, lo: i64, hi: i64) -> f32 {
        let n = self.n as i64;
        let (lo, hi) = (lo.clamp(0, n) as usize, (hi + 1).clamp(0, n) as usize);
        (self.cum[hi.max(lo)] - self.cum[lo]) as f32
    }

    fn bin_hz(&self) -> f64 {
        self.rate / self.n as f64
    }

    /// `avg` index (fractional) of an offset from the NCO, and back.
    fn index_of(&self, off_hz: f64) -> f64 {
        off_hz / self.bin_hz() + (self.n / 2) as f64
    }

    fn offset_of(&self, index: f64) -> f64 {
        (index - (self.n / 2) as f64) * self.bin_hz()
    }

    fn cooling(&self, kind: SkimKind, hz: f64, tol: f64) -> bool {
        self.cooling
            .iter()
            .any(|c| c.0 == kind && (c.1 - hz).abs() < tol)
    }

    /// Start a trial on every pair of ridges that could be an RTTY station.
    fn look_for_rtty(&mut self, now: f64) {
        let shift = SHIFT_HZ / self.bin_hz();
        let width = (2 * TONE_HALF + 1) as f32;
        let n = self.n;
        // Score every upper-tone bin.
        let mut score = vec![0.0f32; n];
        let mut any = false;
        for (i, out) in score[..n - 4]
            .iter_mut()
            .enumerate()
            .skip(shift as usize + 4)
        {
            let i_lo = (i as f64 - shift).round() as usize;
            if !self.rtty_ok[i] || !self.rtty_ok[i_lo] {
                continue;
            }
            let (hi, lo) = (i as i64, i_lo as i64);
            let noise = self.floor[i] * width;
            let up = self.band(hi - TONE_HALF, hi + TONE_HALF);
            let dn = self.band(lo - TONE_HALF, lo + TONE_HALF);
            let (weak, strong) = (up.min(dn), up.max(dn));
            if weak < TONE_RATIO * noise || strong > TONE_BALANCE * weak {
                continue;
            }
            let mid = (hi + lo) / 2;
            if weak < TONE_DIP * self.band(mid - TONE_HALF, mid + TONE_HALF) {
                continue;
            }
            *out = (up * dn).sqrt();
            any = true;
        }
        if !any {
            return;
        }
        // The best of each cluster, strongest first.
        let reach = 4usize;
        let mut peaks: Vec<(f32, usize)> = (reach..n - reach)
            .filter(|&i| {
                score[i] > 0.0
                    && score[i - reach..i].iter().all(|&s| s < score[i])
                    && score[i + 1..=i + reach].iter().all(|&s| s <= score[i])
            })
            .map(|i| (score[i], i))
            .collect();
        peaks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        let mut trials = self.tracks.iter().filter(|t| !t.proven).count();
        for (_, i) in peaks {
            if trials >= MAX_TRIALS || self.tracks.len() >= MAX_TRACKS {
                break;
            }
            let hi = self.centroid(i as i64);
            let lo = self.centroid((i as f64 - shift).round() as i64);
            let centre = self.offset_of((hi + lo) / 2.0);
            let tones = [centre + SHIFT_HZ / 2.0, centre - SHIFT_HZ / 2.0];
            let taken = self.tracks.iter().any(|t| match (&t.dec, t.proven) {
                (Decoder::Rtty(_), true) => tones
                    .iter()
                    .any(|f| ((f - t.middle()).abs() - SHIFT_HZ / 2.0).abs() < CLAIM_HZ),
                (Decoder::Rtty(_), false) => (centre - t.centre).abs() < RTTY_COOL.1,
                (Decoder::Psk(_), _) => {
                    let near = |f: &f64| (f - t.middle()).abs() < t.half_width();
                    tones.iter().any(near)
                }
            });
            if taken || self.cooling(SkimKind::Rtty, centre, RTTY_COOL.1) {
                continue;
            }
            self.start(centre, Decoder::Rtty(RttyRx::new()), now);
            trials += 1;
        }
    }

    /// Power-weighted middle (fractional index) of the ridge near bin `i`.
    fn centroid(&self, i: i64) -> f64 {
        let (mut w, mut x) = (0.0f64, 0.0f64);
        for k in i - 3..=i + 3 {
            let k = k.clamp(0, self.n as i64 - 1) as usize;
            let p = (self.avg[k] - self.floor[k]).max(0.0) as f64;
            w += p;
            x += p * k as f64;
        }
        if w > 0.0 { x / w } else { i as f64 }
    }

    /// Look at every unexplained peak in the PSK sub-bands.
    fn look_for_psk(&mut self, now: f64) {
        let mut peaks: Vec<(f32, usize)> = (3..self.n - 3)
            .filter(|&i| {
                let p = |k: usize| self.avg[k - 1] + self.avg[k] + self.avg[k + 1];
                self.psk_ok[i]
                    && p(i) > PEAK_RATIO * 3.0 * self.floor[i]
                    && p(i) >= p(i - 1).max(p(i - 2))
                    && p(i) > p(i + 1).max(p(i + 2))
            })
            .map(|i| (self.avg[i], i))
            .collect();
        peaks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut looks = 0;
        for (_, i) in peaks {
            if looks >= MAX_PSK_LOOKS || self.tracks.len() >= MAX_TRACKS {
                break;
            }
            let at = i as f64 + parabola(self.avg[i - 1], self.avg[i], self.avg[i + 1]);
            let hz = self.offset_of(at);
            let near = |t: &Track| (t.middle() - hz).abs() < 0.9 * t.half_width();
            if self.tracks.iter().any(|t| t.proven && near(t))
                || self.cooling(SkimKind::Psk, hz, PSK_COOL.1)
            {
                continue;
            }
            looks += 1;
            // Its recent past, centred on the peak.
            let mut tap = Tap::new(hz);
            let mut z = std::mem::take(&mut self.samples);
            z.clear();
            for f in self.bank.oldest()..self.bank.head() {
                self.bank.read(&mut tap, f, &mut z);
            }
            let found = self.classifier.classify(&z);
            self.samples = z;
            let centre = found.map(|f| hz + f.off_hz);
            let known = |c: f64, baud: f64| {
                self.tracks.iter().any(|t| {
                    t.kind() == SkimKind::Psk && (t.middle() - c).abs() < 0.5 * baud.min(31.25)
                })
            };
            match (found, centre) {
                (Some(f), Some(c))
                    if SkimKind::Psk.covers(self.nco_hz + c) && !known(c, f.baud) =>
                {
                    self.start(c, Decoder::Psk(Box::new(PskRx::new(f.baud))), now);
                }
                _ => self.cooling.push((SkimKind::Psk, hz, now + PSK_COOL.0)),
            }
        }
    }

    /// Start a track `centre` Hz from the NCO, from the oldest thing heard.
    fn start(&mut self, centre: f64, dec: Decoder, now: f64) {
        let proven = matches!(dec, Decoder::Psk(_));
        self.tracks.push(Track {
            id: next_track_id(),
            centre,
            tap: Tap::new(centre),
            cursor: self.bank.oldest(),
            dec,
            proven,
            born_ms: now,
            heard_ms: now,
            in_over: false,
            channel: 0,
            text: String::new(),
            snr_db: 0.0,
            f_n: 0,
            f_mean: 0.0,
            f_m2: 0.0,
        });
    }

    /// Update each live track's signal-to-noise estimate.
    fn measure(&mut self, now: f64) {
        for i in 0..self.tracks.len() {
            let t = &self.tracks[i];
            if !t.proven || now - t.heard_ms > 300.0 {
                continue;
            }
            let mid = self.index_of(t.middle());
            let half = t.half_width() / self.bin_hz();
            let (lo, hi) = ((mid - half).round() as i64, (mid + half).round() as i64);
            let floor = self.floor[(mid as usize).min(self.n - 1)].max(1e-37);
            let noise = floor * (hi - lo + 1) as f32;
            let signal = (self.band(lo, hi) - noise).max(0.1 * floor);
            // Over the noise in 47 Hz: four of these bins, the CW skimmer's one.
            let snr = 10.0 * (signal / (4.0 * floor)).log10();
            let t = &mut self.tracks[i];
            // The average takes a while to fill after a station starts, so
            // rises are followed at once.
            let k = if t.snr_db == 0.0 || snr > t.snr_db {
                1.0
            } else {
                0.03
            };
            t.snr_db += k * (snr - t.snr_db);
        }
    }

    /// The evidence store for a `kind` signal at `hz`, made if there is none.
    fn channel_at(&mut self, kind: SkimKind, hz: f64) -> u64 {
        let tol = match kind {
            SkimKind::Rtty => RTTY_CHANNEL_HZ,
            _ => PSK_CHANNEL_HZ,
        };
        let near = self
            .channels
            .iter()
            .filter(|c| c.kind == kind && (c.hz - hz).abs() < tol)
            .min_by(|a, b| (a.hz - hz).abs().total_cmp(&(b.hz - hz).abs()));
        if let Some(c) = near {
            return c.id;
        }
        let id = next_track_id();
        self.channels.push(Channel {
            id,
            kind,
            hz,
            ev: CallEvidence::new(kind),
        });
        id
    }

    /// Bring every track up to date with the bank.
    fn run_tracks(&mut self) {
        let now = self.now_ms();
        let mut tracks = std::mem::take(&mut self.tracks);
        for t in &mut tracks {
            let at = (self.index_of(t.centre).max(0.0) as usize).min(self.n - 1);
            let n0 = self.floor[at] * self.n0_per_floor;
            t.cursor = t.cursor.max(self.bank.oldest());
            self.chars.clear();
            while t.cursor < self.bank.head() {
                self.samples.clear();
                self.bank.read(&mut t.tap, t.cursor, &mut self.samples);
                let start_ms = t.cursor as f64 * FRAME_MS;
                for (i, &z) in self.samples.iter().enumerate() {
                    let ms = start_ms + i as f64 * FRAME_MS / HOP_OUT as f64;
                    match &mut t.dec {
                        Decoder::Rtty(d) => d.push(z, n0, ms),
                        Decoder::Psk(d) => d.push(z, n0, ms, &mut self.chars),
                    }
                }
                t.cursor += 1;
            }
            let heard = match &mut t.dec {
                Decoder::Rtty(d) => {
                    t.proven = d.choose();
                    d.take(&mut self.chars);
                    d.heard_ms()
                }
                Decoder::Psk(d) => d.heard_ms(),
            };
            if !t.proven {
                continue;
            }
            t.heard_ms = t.heard_ms.max(heard);
            if t.channel == 0 {
                t.channel = self.channel_at(t.kind(), t.middle());
            }
            let Some(ch) = self.channels.iter_mut().find(|c| c.id == t.channel) else {
                continue;
            };
            if !self.chars.is_empty() {
                if !t.in_over {
                    ch.ev.begin_stream();
                    t.in_over = true;
                }
                for &c in &self.chars {
                    ch.ev.push_stream(c, now);
                }
                t.add_text(&self.chars);
            }
            if t.in_over && now - t.heard_ms > OVER_MS {
                ch.ev.end_stream(now);
                t.in_over = false;
                // The next station here starts a new sentence.
                if !t.text.is_empty() && !t.text.ends_with(' ') {
                    t.text.push(' ');
                }
            }
        }

        // A proven RTTY station's tones are its own: drop trials on them, and
        // a second track that has drifted onto it.
        let owned: Vec<(u64, f64, f32)> = tracks
            .iter()
            .filter(|t| t.proven && t.kind() == SkimKind::Rtty)
            .map(|t| (t.id, t.middle(), t.snr_db))
            .collect();
        let cooling = &mut self.cooling;
        tracks.retain(|t| {
            if t.proven {
                let doubled = t.kind() == SkimKind::Rtty
                    && owned
                        .iter()
                        .any(|o| o.0 < t.id && (o.1 - t.middle()).abs() < CLAIM_HZ);
                return !doubled && now - t.heard_ms < PRUNE_MS;
            }
            let on_owned = owned.iter().any(|o| {
                let d = (t.centre - o.1).abs();
                d < CLAIM_HZ || (d - SHIFT_HZ).abs() < CLAIM_HZ
            });
            if !on_owned && now - t.born_ms > TRIAL_MS {
                cooling.push((SkimKind::Rtty, t.centre, now + RTTY_COOL.0));
                return false;
            }
            !on_owned
        });
        self.tracks = tracks;
    }

    /// The stretches (`lo ..= hi`, absolute Hz) taken up by stations being
    /// read now, for [`crate::receiver::cw`]'s `set_vetoes`.
    pub fn occupied(&self) -> Vec<(f64, f64)> {
        let now = self.now_ms();
        self.tracks
            .iter()
            .filter(|t| t.proven && now - t.heard_ms < OVER_MS)
            .map(|t| {
                let f = self.nco_hz + t.middle();
                (f - t.half_width(), f + t.half_width())
            })
            .collect()
    }

    /// Snapshot the stations worth reporting, stamped with `slot`, with the
    /// detail behind each one's verdict for the server's shadow log.
    pub fn spots_detailed(&self, slot: u8) -> Vec<(SkimSpot, SpotInfo)> {
        let now = self.now_ms();
        let spots: Vec<(SkimSpot, SpotInfo)> = self
            .tracks
            .iter()
            .filter(|t| t.proven)
            .filter_map(|t| {
                let ev = self.channels.iter().find(|c| c.id == t.channel);
                let verdict = ev.and_then(|c| c.ev.verdict(now));
                let text = t.text.trim();
                let meaty = text.chars().filter(|c| c.is_ascii_alphanumeric()).count();
                if verdict.is_none() && meaty < MIN_MEATY || text.is_empty() {
                    return None;
                }
                let std = t.freq_std();
                let steady = t.f_n >= MIN_FREQ_CHARS && std <= MAX_FREQ_STD_HZ;
                let reason = match &verdict {
                    None => "no call",
                    Some(v) if !v.spottable => v.reason,
                    Some(_) if !steady => "unsteady frequency",
                    Some(_) => "",
                };
                let off = if t.f_n > 0 { t.f_mean } else { t.reported() };
                Some((
                    SkimSpot {
                        id: t.id,
                        slot,
                        mode: t.mode(),
                        freq_hz: (self.nco_hz + off).round().max(0.0) as u32,
                        callsign: verdict.as_ref().map(|v| v.call.clone()),
                        text: text.to_string(),
                        snr_db: t.snr_db.round().clamp(-30.0, 60.0) as i16,
                        wpm: 0,
                        active: now - t.heard_ms < ACTIVE_MS,
                        confidence: verdict.as_ref().map_or(0, |v| v.confidence),
                        spottable: reason.is_empty(),
                    },
                    SpotInfo {
                        sightings: verdict.as_ref().map_or(0, |v| v.sightings),
                        freq_std_hz: if std.is_finite() { std as f32 } else { -1.0 },
                        reason,
                    },
                ))
            })
            .collect();
        // The same call twice close by is one station: keep the stronger.
        let weaker_copy = |s: &SkimSpot| {
            s.callsign.is_some()
                && spots.iter().any(|(o, _)| {
                    o.id != s.id
                        && o.mode.kind() == s.mode.kind()
                        && o.callsign == s.callsign
                        && (o.freq_hz as f64 - s.freq_hz as f64).abs() < SAME_CALL_HZ
                        && (o.snr_db, std::cmp::Reverse(o.id)) > (s.snr_db, std::cmp::Reverse(s.id))
                })
        };
        spots
            .iter()
            .filter(|(s, _)| !weaker_copy(s))
            .cloned()
            .collect()
    }
}

#[cfg(test)]
mod tests;
