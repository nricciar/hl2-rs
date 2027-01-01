//! # CW skimmer
//!
//! A wideband, multi-signal CW decoder for one RX slot: it watches every part
//! of an amateur CW sub-band ([`hl2_common::CW_SEGMENTS`]) that falls inside the
//! slot's EP6 window, finds each keyed carrier, and reads it with the DeepCW
//! neural decoder ([`hl2_deepcw`]). The API runs one of these per slot that has
//! Auto Decode on (see `api/src/skim.rs`) and streams
//! [`hl2_common::SkimSpotBatch`]es to the UI.
//!
//! Ported from sdroxide's `sdroxide-skimmer` (GPL-3.0-or-later,
//! <https://github.com/dividebysandwich/sdroxide>, `cw.rs` / `deep.rs` /
//! `callsign.rs`). Finding the signals and reading them are two separate jobs:
//!
//! 1. **Detection** (this file): a streaming STFT over the slot's complex
//!    baseband at ~47 Hz/bin, a per-region median noise floor
//!    ([`super::skim::noisefloor`]), non-max-suppressed peaks, and fixed-bin tracks with
//!    hit / duty-cycle confirmation. It decides where the stations are, how
//!    strong they are and which frequency to report — from bin power alone.
//! 2. **Reading** ([`deep`]): a second STFT at the model's own 12.5 Hz / 80 ms
//!    grid; each confirmed track's 65 bins are lifted out of it into a rolling
//!    12 s spectrogram and handed to the process-wide DeepCW
//!    [`hl2_deepcw::Pool`] every few seconds. One transform serves every
//!    station, however many there are.
//!
//! hl2-rs changes relative to upstream:
//!
//! * **Neural only.** The envelope-timing fallback decoder, the PSK/RTTY/RSID
//!   skimmers and the waterfall-view narrowing are gone.
//! * **FFT size follows the rate.** Upstream fixes 4096 points at ~192 kHz.
//!   The HL2 runs 48–384 kHz, so the detector picks the power of two that
//!   keeps bins near 47 Hz ([`fft_size_for`]); every bin-count constant below
//!   then keeps its meaning in Hz, and the frame period stays ~5.3 ms.
//! * **HL2 inversion.** The HL2 DDC is frequency-inverted (above-NCO signals
//!   sit at *negative* complex baseband — PROTOCOL.md, SSB phasing combine).
//!   [`CwSkimmer::process`] conjugates each block so the rest of the skimmer
//!   works in true orientation: offset `+f` is `nco + f`.
//! * **Shared inference pool.** Up to four slots skim at once; they share one
//!   bounded set of model threads ([`hl2_deepcw::shared_pool`]) and each gets
//!   its results back on its own channel.
//! * **Edge guard.** The outer 5 % of each side of the window is ignored (DDC
//!   filter roll-off), so coverage is `nco ± 0.45·rate`.

mod deep;

use std::sync::Arc;

use crossbeam_channel::{Receiver, Sender, unbounded};
use hl2_common::{SkimKind, SkimMode, SkimRange, SkimSpot, skim_coverage};
use hl2_deepcw::{Decoded, Error, Pool};
use num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use super::skim::callsign::{CallEvidence, TimedChar};
use super::skim::{SpotInfo, next_track_id, noisefloor};
use deep::DeepFront;

type C32 = Complex<f32>;

/// Target detector bin width (Hz). Upstream's 4096 points at ~192 kHz: close
/// to a CW signal's own bandwidth, so the carrier lands in one bin with good
/// SNR, while the window (~21 ms) is still shorter than a dit at moderate
/// speeds.
const TARGET_BIN_HZ: f64 = 47.0;
/// Fraction of the window, either side of the NCO, the skimmer uses. The rest
/// is DDC filter roll-off.
const EDGE_FRAC: f64 = 0.45;
/// Frames of noise-floor priming before detection starts.
const WARMUP: u32 = 40;
/// Detection threshold above the per-bin noise floor (power ratio; ~10 dB) for
/// a single 21 ms STFT frame.
const ON_RATIO: f32 = 10.0;
/// Number of independent non-overlapping frames integrated by the matched-dit
/// CFAR detector. Because the STFT runs at 75 % overlap (`hop = N/4`), frames
/// spaced by `INT_STRIDE = 4` hops are non-overlapping (`4 × 21 ms ≈ 85 ms`),
/// giving a true Erlang-4 noise tail (`P(mean > 5.0) ≈ 3e-6`) with zero false
/// noise tracks while detecting weak −9…−11 dB CW carriers.
const INT_TAPS: usize = 4;
const INT_STRIDE: usize = 4;
const INT_HIST: usize = INT_TAPS * INT_STRIDE; // 16 hops ring buffer
/// Detection threshold on the 4-window independent average (~7.0 dB).
const INT_ON_RATIO: f32 = 5.0;
/// Bins per region for the median noise-floor estimate (~3 kHz).
const REGION_BINS: usize = 64;
/// Frames between noise-floor updates: one full window of fresh samples (at
/// 75 % overlap), with [`noisefloor::stride_alpha`] keeping the time constant.
const FLOOR_EVERY: u32 = 4;
/// A peak must be the strongest bin within ±this many bins (~±188 Hz): allows
/// adjacent contest CW stations 200+ Hz apart to track independently while
/// still rejecting a carrier's own Hann mainlobe (±2 bins).
const PEAK_SPACING: i64 = 4;
/// Bins within this of a track's centre are "the same signal".
const TRACK_TOL: i64 = 3;
/// Guard band around the DDC's DC spike (the NCO), in bins.
const DC_GUARD: i64 = 3;
/// Frames a track must be detected before it's reported.
const MIN_HITS: u32 = 8;
/// Fraction of its life a track must have spent keyed before the model is
/// asked to read it. Morse is ~40 % key-down; noise crossing the threshold on
/// fluctuation alone sits near zero.
const MIN_DUTY: f32 = 0.04;
/// Track pruning (ms): a blip goes quickly; a station that has keyed but not
/// decoded yet is kept long enough for the model's first read (≥ 5 s).
const PRUNE_EMPTY_MS: f64 = 1200.0;
const PRUNE_PENDING_MS: f64 = 9000.0;
const PRUNE_DECODED_MS: f64 = 8000.0;
/// A spot is "active" (currently keying) within this of its last mark.
const ACTIVE_MS: f64 = 1500.0;
/// How recently a track must have been keyed for [`deep`] to be told it is
/// still sending — just enough to bridge the gap inside one character.
const DEEP_ACTIVE_MS: f64 = 200.0;
/// Ghost suppression radius (bins, ~±940 Hz). A strong station's key clicks
/// put keyed sidebands a few hundred Hz either side that cross the detection
/// threshold and decode as garbage — or as a second copy of the same call.
const GHOST_BINS: i64 = 20;
/// A track this much (dB) weaker than a neighbour within [`GHOST_BINS`] is
/// treated as that neighbour's splatter: no model time, no spot.
const GHOST_DB: i16 = 25;
/// Bound on simultaneous tracks.
const MAX_TRACKS: usize = 256;
/// Rolling decoded text kept per track.
const MAX_TEXT: usize = 64;
/// Speed range a spot must fall in to be reported. Wide on purpose: the
/// model's speed is inferred from how fast text arrived and reads low for a
/// station that pauses.
const WPM_RANGE: std::ops::RangeInclusive<u16> = 5..=60;
/// Speed range a spot must fall in to be *posted* ([`SkimSpot::spottable`]).
/// Tighter than [`WPM_RANGE`]: outside it the model's reads are shakier.
const SPOT_WPM: std::ops::RangeInclusive<u16> = 10..=50;
/// A carrier whose per-frame frequency estimates spread wider than this (Hz,
/// one standard deviation) is drifting, chirping or sharing its bin with a
/// second station: its frequency is not trustworthy enough to post.
const MAX_FREQ_STD_HZ: f32 = 25.0;
/// Keyed frames needed before the frequency spread means anything.
const MIN_FREQ_FRAMES: u32 = 16;
/// Default number of tracks per slot that get model time.
pub const DEFAULT_MAX_DECODED: usize = 12;

/// Detector FFT size for a baseband rate: the power of two that keeps bins
/// near [`TARGET_BIN_HZ`] (48 k → 1024, 96 k → 2048, 192 k → 4096,
/// 384 k → 8192).
pub fn fft_size_for(rate_hz: f64) -> usize {
    ((rate_hz / TARGET_BIN_HZ) as usize)
        .next_power_of_two()
        .max(256)
}

/// Half-width (Hz) of the part of a `rate_hz` window the skimmer actually
/// watches, either side of the NCO.
pub fn usable_half_span_hz(rate_hz: u32) -> u32 {
    (rate_hz as f64 * EDGE_FRAC) as u32
}

/// How many tracks per slot get model time: `HL2_CW_SLOTS` if it parses as a
/// positive integer, else [`DEFAULT_MAX_DECODED`].
pub fn max_decoded_from_env() -> usize {
    std::env::var("HL2_CW_SLOTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_DECODED)
}

/// Sub-bin offset of a peak from three adjacent bin powers, in
/// `[-0.5, 0.5]`: a parabola through the *log* powers (Gaussian
/// interpolation), which for a Hann window is far less biased than one
/// through the powers themselves.
fn peak_offset(a: f32, b: f32, c: f32) -> f64 {
    let floor = 1e-30f32;
    let (a, b, c) = (
        a.max(floor).ln() as f64,
        b.max(floor).ln() as f64,
        c.max(floor).ln() as f64,
    );
    let denom = a - 2.0 * b + c;
    if denom < 0.0 {
        (0.5 * (a - c) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    }
}

/// Place a window's decoded characters in time: `start_ms` is when its first
/// frame was heard and `span_ms` how long it is.
fn timed_chars(d: &Decoded, start_ms: f64, span_ms: f64) -> Vec<TimedChar> {
    let ms_per_frame = if d.frames > 0 {
        span_ms / d.frames as f64
    } else {
        hl2_deepcw::FRAME_S * 1000.0
    };
    let at = |f: usize| start_ms + f as f64 * ms_per_frame;
    d.chars
        .iter()
        .map(|c| TimedChar {
            ch: c.ch,
            start_ms: at(c.start_frame),
            end_ms: at(c.end_frame + 1),
            conf: c.conf,
        })
        .collect()
}

struct Track {
    id: u64,
    /// Signed offset bin from DC (negative = below the NCO), true orientation.
    bin: i64,
    /// Whatever the model last made of this station, and the speed implied by
    /// how fast that text arrived. Replaced wholesale on each decode: the model
    /// re-reads its whole window every round and may revise itself.
    text: String,
    /// Where the window in flight sits on the detector clock: `(start_ms,
    /// span_ms)`, so its decoded characters can be placed in time.
    inflight: Option<(f64, f64)>,
    wpm: u16,
    last_on_ms: f64,
    /// Smoothed key-down SNR (fast attack, slow decay) so single key-up edge
    /// frames cannot crash a strong station's SNR and trigger false ghosting.
    snr_est: f32,
    snr_db: i16,
    /// Frames this track has been keyed.
    hits: u32,
    /// Frames since it was spawned ([`MIN_DUTY`]'s denominator).
    frames: u32,
    /// Latched once the track has looked like a keyed signal, so a marginal
    /// station's spectrogram buffer is not thrown away as its duty wanders.
    confirmed: bool,
    /// Carrier frequency (offset bins, sub-bin interpolated) over keyed
    /// frames: Welford running mean / sum of squared deviations. The mean is
    /// the reported frequency; the spread says whether to trust it.
    f_n: u32,
    f_mean: f64,
    f_m2: f64,
    /// Rolling 64-frame instantaneous key-down bitmask (`p > floor * ON_RATIO`,
    /// LSB = most recent frame). Used to distinguish true key-click splatter
    /// (which keys in lockstep with a stronger neighbor) from an independent
    /// station nearby.
    key_bits: u64,
    /// Instantaneous key-down frames evaluated against stronger neighbors.
    inst_hits: u32,
    /// Subset of `inst_hits` where no stronger neighbor within `GHOST_BINS`
    /// was keyed within ±2 frames (±10.6 ms). Zero for key-click splatter;
    /// ~40–60% for an independent contest station.
    solo_hits: u32,
}

/// Call evidence for one frequency, kept apart from the [`Track`] so it
/// outlives it: a station that pauses longer than the prune timeout (the
/// other side's turn in a QSO) comes back to the evidence it had.
struct Channel {
    bin: i64,
    ev: CallEvidence,
}

impl Track {
    /// Fold one keyed frame's interpolated carrier offset (bins) in.
    fn add_freq(&mut self, off_bins: f64) {
        self.f_n = self.f_n.saturating_add(1);
        let d = off_bins - self.f_mean;
        self.f_mean += d / self.f_n as f64;
        self.f_m2 += d * (off_bins - self.f_mean);
    }

    /// One-sigma spread of the frequency estimate, in bins.
    fn freq_std_bins(&self) -> f64 {
        if self.f_n < 2 {
            return f64::INFINITY;
        }
        (self.f_m2 / (self.f_n - 1) as f64).sqrt()
    }

    /// Best sub-bin carrier offset (in coarse detector bins) for centering
    /// [`DeepFront`]. Falls back to the integer bin until enough keyed frames
    /// have accumulated.
    fn freq_bins(&self) -> f64 {
        if self.f_n >= 4 {
            self.f_mean
        } else {
            self.bin as f64
        }
    }

    /// Whether `self` is probably `other`'s key-click splatter rather than a
    /// station of its own. Hann-mainlobe neighbors (`<= 3` bins) are always
    /// suppressed; farther neighbors (`4..=GHOST_BINS`) are suppressed unless
    /// `self` has repeatedly keyed while no stronger neighbor was keyed.
    fn ghost_of(&self, other: &Track) -> bool {
        if other.id == self.id
            || (other.bin - self.bin).abs() > GHOST_BINS
            || (other.snr_est - self.snr_est) < GHOST_DB as f32
        {
            return false;
        }
        if (other.bin - self.bin).abs() <= 3 {
            return true;
        }
        // Independent stations key on their own schedule (typically 20-50% solo
        // frames during a powerhouse neighbor's spaces), whereas key-click
        // splatter only fires while its parent carrier is keyed (~0% solo).
        let proven_independent =
            self.solo_hits >= 8 && self.solo_hits.saturating_mul(10) >= self.inst_hits;
        !proven_independent
    }

    fn keying(&self) -> bool {
        self.confirmed
            || (self.hits >= MIN_HITS && self.hits as f32 >= self.frames as f32 * MIN_DUTY)
    }
}

/// The wideband CW skimmer for one RX slot. Feed it the slot's raw EP6
/// baseband with [`CwSkimmer::process`]; read [`CwSkimmer::spots`] whenever.
pub struct CwSkimmer {
    rate: f64,
    nco_hz: f64,
    /// Conjugate incoming IQ (HL2 DDC inversion). Always `true` outside tests.
    invert: bool,
    max_decoded: usize,
    fft_size: usize,
    hop: usize,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    inbuf: Vec<C32>,
    read_pos: usize,
    scratch: Vec<C32>,
    conj: Vec<C32>,
    power: Vec<f32>,
    /// Ring buffer of the last [`INT_FRAMES`] power spectra (`[INT_FRAMES][fft_size]`).
    power_hist: Vec<f32>,
    /// Running mean power over the last [`INT_FRAMES`] frames (matched-dit CFAR).
    int_power: Vec<f32>,
    hist_pos: usize,
    noise: Vec<f32>,
    med_scratch: Vec<u32>,
    cands: Vec<(f32, i64)>,
    centers: Vec<i64>,
    prev_centers: Vec<i64>,
    frame_ms: f64,
    frames: u32,
    now_ms: f64,
    tracks: Vec<Track>,
    channels: Vec<Channel>,
    /// Which bins (transform index) are inside a CW sub-band and inside the
    /// usable part of the window.
    cw_bins: Vec<bool>,
    any_cw: bool,
    /// Offset-bin ranges another skimmer has identified as something else;
    /// see [`Self::set_vetoes`].
    vetoes: Vec<(i64, i64)>,
    deep: DeepFront,
    pool: Arc<Pool>,
    reply_tx: Sender<(u64, Result<Decoded, Error>)>,
    reply_rx: Receiver<(u64, Result<Decoded, Error>)>,
    /// Windows submitted whose results have not come back yet.
    outstanding: usize,
}

impl CwSkimmer {
    /// A skimmer for a slot running at `rate_hz` with its NCO on `nco_hz`,
    /// giving model time to at most `max_decoded` tracks at once. Loads the
    /// model and starts the shared pool on first use; fails only if that does.
    pub fn new(rate_hz: u32, nco_hz: u32, max_decoded: usize) -> Result<Self, Error> {
        let pool = hl2_deepcw::shared_pool()?;
        let (reply_tx, reply_rx) = unbounded();
        let rate = rate_hz as f64;
        let fft_size = fft_size_for(rate);
        let max_decoded = max_decoded.max(1);
        let mut sk = CwSkimmer {
            rate,
            nco_hz: nco_hz as f64,
            invert: true,
            max_decoded,
            fft_size,
            hop: fft_size / 4,
            fft: FftPlanner::<f32>::new().plan_fft_forward(fft_size),
            window: Vec::new(),
            inbuf: Vec::new(),
            read_pos: 0,
            scratch: Vec::new(),
            conj: Vec::new(),
            power: Vec::new(),
            power_hist: Vec::new(),
            int_power: Vec::new(),
            hist_pos: 0,
            noise: Vec::new(),
            med_scratch: Vec::with_capacity(REGION_BINS),
            cands: Vec::with_capacity(512),
            centers: Vec::with_capacity(256),
            prev_centers: Vec::new(),
            frame_ms: 0.0,
            frames: 0,
            now_ms: 0.0,
            tracks: Vec::new(),
            channels: Vec::new(),
            cw_bins: Vec::new(),
            any_cw: false,
            vetoes: Vec::new(),
            deep: DeepFront::new(rate, fft_size, max_decoded),
            pool,
            reply_tx,
            reply_rx,
            outstanding: 0,
        };
        sk.rebuild();
        Ok(sk)
    }

    /// (Re)build everything that depends on the rate or the NCO, and forget
    /// every track.
    fn rebuild(&mut self) {
        let n = fft_size_for(self.rate);
        self.fft_size = n;
        self.hop = n / 4;
        self.fft = FftPlanner::<f32>::new().plan_fft_forward(n);
        // Hann window (reduces leakage between adjacent CW signals).
        self.window = (0..n)
            .map(|i| {
                let x = std::f32::consts::PI * i as f32 / (n as f32 - 1.0);
                x.sin().powi(2)
            })
            .collect();
        self.scratch = vec![C32::default(); n];
        self.power = vec![0.0; n];
        self.power_hist = vec![0.0; n * INT_HIST];
        self.int_power = vec![0.0; n];
        self.hist_pos = 0;
        self.noise = vec![0.0; n];
        self.frame_ms = self.hop as f64 / self.rate * 1000.0;
        self.cw_bins = self.cw_bin_mask();
        self.any_cw = self.cw_bins.iter().any(|&b| b);
        self.deep = DeepFront::new(self.rate, n, self.max_decoded);
        self.reset();
    }

    /// Which bins of the window are in a CW sub-segment, not inside any known
    /// digital-mode passband (FT8/FT4/JS8/WSPR/FST4/Q65), and in the usable
    /// (non-roll-off) part of the window, indexed the way the transform is
    /// (bin 0 at DC, the top half negative). True orientation.
    fn cw_bin_mask(&self) -> Vec<bool> {
        let n = self.fft_size;
        let bin_hz = self.rate / n as f64;
        let edge = (n as f64 * EDGE_FRAC) as i64;
        (0..n)
            .map(|k| {
                let off = self.offset_bin(k);
                let freq = self.nco_hz + off as f64 * bin_hz;
                off.abs() <= edge && SkimKind::Cw.covers(freq) && !is_excluded_digital(freq)
            })
            .collect()
    }

    /// Forget every track and re-prime the noise floor.
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.channels.clear();
        self.vetoes.clear();
        self.prev_centers.clear();
        self.inbuf.clear();
        self.read_pos = 0;
        self.frames = 0;
        self.power_hist.fill(0.0);
        self.int_power.fill(0.0);
        self.hist_pos = 0;
        self.deep.reset();
    }

    /// Follow a DDC rate change: rebuild the transforms for `rate_hz` and start
    /// from a clean band.
    pub fn set_rate(&mut self, rate_hz: u32) {
        if (rate_hz as f64 - self.rate).abs() < 1.0 {
            return;
        }
        self.rate = rate_hz as f64;
        self.rebuild();
    }

    /// Don't read these stretches (`lo ..= hi`, absolute Hz): the RTTY/PSK
    /// skimmer has a station there. An RTTY mark tone keys much like Morse,
    /// and on 80 and 40 m contest RTTY sits inside the CW sub-band, where it
    /// would take model time from real CW. Replaces the previous set.
    ///
    /// Signals there are still tracked, because a weaker track beside one may
    /// be its splatter ([`Self::is_ghost`]).
    pub fn set_vetoes(&mut self, hz: &[(f64, f64)]) {
        let bin_hz = self.rate / self.fft_size as f64;
        let bin = |hz: f64| (hz - self.nco_hz) / bin_hz;
        self.vetoes.clear();
        self.vetoes.extend(
            hz.iter()
                .map(|&(lo, hi)| (bin(lo).floor() as i64, bin(hi).ceil() as i64)),
        );
    }

    /// Whether `t` is in a stretch another skimmer has claimed.
    fn is_vetoed(&self, t: &Track) -> bool {
        self.vetoes.iter().any(|v| (v.0..=v.1).contains(&t.bin))
    }

    /// The stretches of CW sub-band this skimmer covers.
    pub fn coverage(&self) -> Vec<SkimRange> {
        skim_coverage(
            SkimKind::Cw,
            self.nco_hz as u32,
            usable_half_span_hz(self.rate as u32),
        )
    }

    /// Whether any CW sub-band is inside the window at all. False = the
    /// skimmer does nothing.
    pub fn has_cw(&self) -> bool {
        self.any_cw
    }

    /// Whether model work is still owed: windows in flight, or due and not
    /// yet submitted.
    pub fn busy(&self) -> bool {
        self.outstanding > 0 || !self.deep.due().is_empty()
    }

    /// Feed a block of the slot's raw EP6 complex baseband (as the HL2 sends
    /// it — frequency-inverted). An empty block only collects finished decodes.
    pub fn process(&mut self, iq: &[C32]) {
        // No CW sub-band anywhere in the window: nothing to find, and nothing
        // to buffer (a backlog would come back as a burst on the next tune).
        if !self.any_cw {
            return;
        }
        let mut block = std::mem::take(&mut self.conj);
        block.clear();
        if self.invert {
            block.extend(iq.iter().map(|c| c.conj()));
        } else {
            block.extend_from_slice(iq);
        }

        self.inbuf.extend_from_slice(&block);
        let n = self.fft_size;
        while self.read_pos + n <= self.inbuf.len() {
            let base = self.read_pos;
            for i in 0..n {
                self.scratch[i] = self.inbuf[base + i] * self.window[i];
            }
            self.fft.process(&mut self.scratch);
            self.on_frame();
            self.read_pos += self.hop;
            self.frames = self.frames.saturating_add(1);
            self.now_ms += self.frame_ms;
        }
        // Compact only once the consumed prefix is large (amortised O(1)).
        if self.read_pos >= n {
            self.inbuf.drain(..self.read_pos);
            self.read_pos = 0;
        }
        self.run_deep(&block);
        self.conj = block;
    }

    /// Keep the model fed and collect whatever it has finished.
    fn run_deep(&mut self, iq: &[C32]) {
        // Only tracks actually being keyed, strongest first: when there are
        // more stations than slots, read the ones most likely to be readable.
        let now = self.now_ms;
        let mut live: Vec<(u64, f64, i16, bool)> = self
            .tracks
            .iter()
            .filter(|t| t.keying() && !self.is_vetoed(t) && !self.is_ghost(t))
            .map(|t| {
                (
                    t.id,
                    t.freq_bins(),
                    t.snr_db,
                    now - t.last_on_ms < DEEP_ACTIVE_MS,
                )
            })
            .collect();
        live.sort_unstable_by_key(|t| std::cmp::Reverse(t.2));
        let live: Vec<(u64, f64, bool)> = live
            .into_iter()
            .map(|(id, bin, _, active)| (id, bin, active))
            .collect();
        self.deep.sync(&live);
        self.deep.process(iq);

        for id in self.deep.due() {
            // Built one at a time, and only for a job the pool will take.
            let Some(built) = self.deep.window(id) else {
                continue;
            };
            // A refused job is left unmarked and comes back next round.
            if !self.pool.submit(id, built.window, &self.reply_tx) {
                break;
            }
            self.outstanding += 1;
            self.deep.mark_submitted(id);
            if let Some(t) = self.tracks.iter_mut().find(|t| t.id == id) {
                let end = now - built.trimmed_ms;
                t.inflight = Some((end - built.span_ms, built.span_ms));
            }
        }

        while let Ok((id, decoded)) = self.reply_rx.try_recv() {
            self.outstanding = self.outstanding.saturating_sub(1);
            self.deep.complete(id);
            let decoded = match decoded {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("[CW] DeepCW decode failed: {e}");
                    continue;
                }
            };
            let Some(track) = self.tracks.iter_mut().find(|t| t.id == id) else {
                continue;
            };
            let inflight = track.inflight.take();
            let text = decoded.normalized();
            if text.is_empty() {
                continue;
            }
            if let Some(wpm) = decoded.wpm() {
                track.wpm = wpm.round().clamp(0.0, 99.0) as u16;
            }
            let bin = track.bin;
            if let Some((start_ms, span_ms)) = inflight {
                let chars = timed_chars(&decoded, start_ms, span_ms);
                self.channel_mut(bin)
                    .add_window(&chars, start_ms, span_ms, now);
            }
            let Some(track) = self.tracks.iter_mut().find(|t| t.id == id) else {
                continue;
            };
            // Keep the tail: a spot is a rolling read-out, not a transcript.
            track.text = match text
                .char_indices()
                .nth(text.chars().count().saturating_sub(MAX_TEXT))
            {
                Some((cut, _)) => text[cut..].to_string(),
                None => text,
            };
        }
    }

    fn on_frame(&mut self) {
        let n = self.fft_size;
        let slot_base = self.hist_pos * n;
        for k in 0..n {
            let p = self.scratch[k].norm_sqr();
            self.power[k] = p;
            self.power_hist[slot_base + k] = p;
        }
        // Average `INT_TAPS` non-overlapping frames spaced by `INT_STRIDE` hops
        // (true Erlang-4 noise distribution for matched-dit CFAR).
        let inv_taps = 1.0f32 / INT_TAPS as f32;
        let s0 = self.hist_pos * n;
        let s1 = ((self.hist_pos + INT_HIST - INT_STRIDE) % INT_HIST) * n;
        let s2 = ((self.hist_pos + INT_HIST - 2 * INT_STRIDE) % INT_HIST) * n;
        let s3 = ((self.hist_pos + INT_HIST - 3 * INT_STRIDE) % INT_HIST) * n;
        for k in 0..n {
            self.int_power[k] = (self.power_hist[s0 + k]
                + self.power_hist[s1 + k]
                + self.power_hist[s2 + k]
                + self.power_hist[s3 + k])
                * inv_taps;
        }
        self.hist_pos = (self.hist_pos + 1) % INT_HIST;

        // Per-bin noise floor from a per-region median: CW signals are narrow
        // and sparse, so a region's median bin is a noise bin however strong
        // or persistent the signals in it are (no positive-feedback trap).
        if self.frames.is_multiple_of(FLOOR_EVERY) {
            let smooth = if self.frames < WARMUP { 0.3 } else { 0.05 };
            let mut med = std::mem::take(&mut self.med_scratch);
            noisefloor::update_regions(
                &mut self.noise,
                &self.power,
                &mut med,
                REGION_BINS,
                noisefloor::stride_alpha(smooth, FLOOR_EVERY),
                false,
            );
            self.med_scratch = med;
        }
        if self.frames < WARMUP {
            return; // priming only
        }

        // Signal centres via non-max suppression, strongest first.
        // Detect either a crisp single-frame peak (> +10 dB) or a matched-dit
        // 4-frame integrated peak (> +6.5 dB, recovering weak −9…−11 dB CW).
        let mut cands = std::mem::take(&mut self.cands);
        cands.clear();
        for k in 0..n {
            if !self.cw_bins[k] {
                continue;
            }
            let off = self.offset_bin(k);
            if off.abs() < DC_GUARD {
                continue;
            }
            let floor = self.noise[k];
            let p = self.power[k];
            let ip = self.int_power[k];
            if p > floor * ON_RATIO || ip > floor * INT_ON_RATIO {
                cands.push((p.max(ip), off));
            }
        }
        cands.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut centers = std::mem::take(&mut self.centers);
        centers.clear();
        for &(_, off) in cands.iter() {
            if centers.iter().all(|&c| (c - off).abs() > PEAK_SPACING) {
                centers.push(off);
            }
        }

        // Spawn a fixed-bin track for each centre with no track nearby that
        // persisted from the previous frame.
        for &off in &centers {
            let near = self
                .tracks
                .iter()
                .any(|t| (t.bin - off).abs() <= PEAK_SPACING);
            let persisted = self
                .prev_centers
                .iter()
                .any(|&c| (c - off).abs() <= TRACK_TOL);
            if !near && persisted && self.tracks.len() < MAX_TRACKS {
                let id = next_track_id();
                self.tracks.push(Track {
                    id,
                    bin: off,
                    text: String::new(),
                    inflight: None,
                    wpm: 0,
                    last_on_ms: self.now_ms,
                    snr_est: 0.0,
                    snr_db: 0,
                    hits: 0,
                    frames: 0,
                    confirmed: false,
                    f_n: 0,
                    f_mean: 0.0,
                    f_m2: 0.0,
                    key_bits: 0,
                    inst_hits: 0,
                    solo_hits: 0,
                });
            }
        }
        std::mem::swap(&mut self.prev_centers, &mut centers);
        self.centers = centers;
        self.cands = cands;

        // Advance every track's bookkeeping from single-frame or matched-dit CFAR.
        let now = self.now_ms;
        let ni = n as i64;
        for t in self.tracks.iter_mut() {
            let k = t.bin.rem_euclid(ni) as usize;
            let floor = self.noise[k].max(1e-12);
            let p = self.power[k];
            let ip = self.int_power[k];
            t.frames = t.frames.saturating_add(1);
            t.confirmed |= t.keying();
            let inst_keyed = p > floor * ON_RATIO;
            let keyed = inst_keyed || ip > floor * INT_ON_RATIO;
            t.key_bits = (t.key_bits << 1) | u64::from(inst_keyed);
            if keyed {
                t.hits = t.hits.saturating_add(1);
                t.last_on_ms = now;
                let km = (t.bin - 1).rem_euclid(ni) as usize;
                let kp = (t.bin + 1).rem_euclid(ni) as usize;
                if inst_keyed {
                    let inst_snr = (10.0 * (p / floor).log10()).clamp(-30.0, 100.0);
                    if t.snr_est == 0.0 {
                        t.snr_est = inst_snr;
                    } else if inst_snr > t.snr_est {
                        // Fast attack tracks key-down peak within ~2 frames.
                        t.snr_est += 0.5 * (inst_snr - t.snr_est);
                    } else {
                        // Slow decay prevents key-up edge frames from crashing SNR.
                        t.snr_est += 0.04 * (inst_snr - t.snr_est);
                    }
                    t.snr_db = t.snr_est.round().clamp(-30.0, 60.0) as i16;
                    t.add_freq(t.bin as f64 + peak_offset(self.power[km], p, self.power[kp]));
                } else {
                    // Weak matched-dit CFAR hit (or decaying key-up tail of a
                    // strong station): never let a key-up decay tail overwrite
                    // a strong station's key-down SNR.
                    let weak_snr = (10.0 * (ip / floor).log10()).clamp(-30.0, 100.0);
                    if t.snr_est == 0.0 || weak_snr > t.snr_est {
                        t.snr_est = weak_snr;
                        t.snr_db = t.snr_est.round().clamp(-30.0, 60.0) as i16;
                    }
                    if t.f_n < MIN_FREQ_FRAMES {
                        t.add_freq(
                            t.bin as f64 + peak_offset(self.int_power[km], ip, self.int_power[kp]),
                        );
                    }
                }
            }
        }

        // Update keying-independence counters using a symmetric ±1-frame window
        // centered 1 frame back (bit 1 of `key_bits` vs bits 0..=2 of neighbors).
        let n_tracks = self.tracks.len();
        for i in 0..n_tracks {
            if (self.tracks[i].key_bits & 0b010) == 0 {
                continue;
            }
            let (id_i, bin_i, snr_i) = (
                self.tracks[i].id,
                self.tracks[i].bin,
                self.tracks[i].snr_est,
            );
            let shadowed = self.tracks.iter().any(|o| {
                o.id != id_i
                    && (o.bin - bin_i).abs() <= GHOST_BINS
                    && o.snr_est > snr_i
                    && (o.key_bits & 0b111) != 0
            });
            self.tracks[i].inst_hits = self.tracks[i].inst_hits.saturating_add(1);
            if !shadowed {
                self.tracks[i].solo_hits = self.tracks[i].solo_hits.saturating_add(1);
            }
        }

        // Prune stale tracks.
        self.tracks.retain(|t| {
            let age = now - t.last_on_ms;
            let keep = match (t.text.is_empty(), t.hits >= MIN_HITS) {
                (false, _) => PRUNE_DECODED_MS,
                (true, true) => PRUNE_PENDING_MS,
                (true, false) => PRUNE_EMPTY_MS,
            };
            age < keep
        });
        // Forget evidence nobody has added to in a long while.
        if self.frames.is_multiple_of(256) {
            for c in &mut self.channels {
                c.ev.expire(now);
            }
            self.channels.retain(|c| !c.ev.is_empty());
        }
    }

    /// The evidence store for a track on `bin`, created if there is none.
    fn channel_mut(&mut self, bin: i64) -> &mut CallEvidence {
        let k = match self.channel_index(bin) {
            Some(k) => k,
            None => {
                self.channels.push(Channel {
                    bin,
                    ev: CallEvidence::new(SkimKind::Cw),
                });
                self.channels.len() - 1
            }
        };
        &mut self.channels[k].ev
    }

    /// The channel nearest `bin`, within [`TRACK_TOL`].
    fn channel_index(&self, bin: i64) -> Option<usize> {
        self.channels
            .iter()
            .enumerate()
            .filter(|(_, c)| (c.bin - bin).abs() <= TRACK_TOL)
            .min_by_key(|(_, c)| (c.bin - bin).abs())
            .map(|(k, _)| k)
    }

    /// Whether `t` sits beside a much stronger track (see [`GHOST_DB`]).
    fn is_ghost(&self, t: &Track) -> bool {
        self.tracks.iter().any(|o| t.ghost_of(o))
    }

    /// Snapshot the stations worth reporting, stamped with `slot`. A spot
    /// needs a confirmed track, a plausible speed, and text with real content
    /// (a callsign, or several non-trivial characters — noise mostly decodes
    /// to strings of E/I/T).
    pub fn spots(&self, slot: u8) -> Vec<SkimSpot> {
        self.spots_detailed(slot)
            .into_iter()
            .map(|(s, _)| s)
            .collect()
    }

    /// [`Self::spots`] with the detail behind each spot's verdict, for the
    /// server's shadow log.
    pub fn spots_detailed(&self, slot: u8) -> Vec<(SkimSpot, SpotInfo)> {
        let bin_hz = self.rate / self.fft_size as f64;
        let mut spots: Vec<(i64, SkimSpot, SpotInfo)> = self
            .tracks
            .iter()
            .filter_map(|t| {
                if t.hits < MIN_HITS || self.is_vetoed(t) || self.is_ghost(t) {
                    return None;
                }
                let text = t.text.trim_end();
                if !WPM_RANGE.contains(&t.wpm) || text.is_empty() {
                    return None;
                }
                let ev = self.channel_index(t.bin).map(|k| &self.channels[k].ev);
                let verdict = ev.and_then(|e| e.verdict(self.now_ms));
                let callsign = verdict.as_ref().map(|v| v.call.clone());
                let meaty = text
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() && !matches!(c, 'E' | 'I' | 'T'))
                    .count();
                if callsign.is_none() && meaty < 3 {
                    return None;
                }
                let off = if t.f_n > 0 { t.f_mean } else { t.bin as f64 };
                let freq = self.nco_hz + off * bin_hz;
                let freq_std_hz = (t.freq_std_bins() * bin_hz) as f32;
                let steady = t.f_n >= MIN_FREQ_FRAMES && freq_std_hz <= MAX_FREQ_STD_HZ;
                let reason = match &verdict {
                    None => "no call",
                    Some(v) if !v.spottable => v.reason,
                    Some(_) if !SPOT_WPM.contains(&t.wpm) => "speed",
                    Some(_) if !steady => "unsteady frequency",
                    Some(_) => "",
                };
                Some((
                    t.bin,
                    SkimSpot {
                        id: t.id,
                        slot,
                        mode: SkimMode::Cw,
                        freq_hz: freq.round().max(0.0) as u32,
                        callsign,
                        text: text.to_string(),
                        snr_db: t.snr_db,
                        wpm: t.wpm,
                        active: (self.now_ms - t.last_on_ms) < ACTIVE_MS,
                        confidence: verdict.as_ref().map_or(0, |v| v.confidence),
                        spottable: reason.is_empty(),
                    },
                    SpotInfo {
                        sightings: verdict.as_ref().map_or(0, |v| v.sightings),
                        freq_std_hz: if freq_std_hz.is_finite() {
                            freq_std_hz
                        } else {
                            -1.0
                        },
                        reason,
                    },
                ))
            })
            .collect();
        // The same call twice within the ghost radius is one station read
        // twice (once off its splatter): keep the stronger.
        let dup = |i: usize| {
            let (bin, s, _) = &spots[i];
            s.callsign.is_some()
                && spots.iter().enumerate().any(|(j, (b, o, _))| {
                    j != i
                        && (b - bin).abs() <= GHOST_BINS
                        && o.callsign == s.callsign
                        && (o.snr_db, std::cmp::Reverse(o.id)) > (s.snr_db, std::cmp::Reverse(s.id))
                })
        };
        let keep: Vec<bool> = (0..spots.len()).map(|i| !dup(i)).collect();
        let mut keep = keep.into_iter();
        spots.retain(|_| keep.next().unwrap_or(true));
        spots.into_iter().map(|(_, s, i)| (s, i)).collect()
    }

    /// Signed offset (bins) of transform bin `k` from DC.
    fn offset_bin(&self, k: usize) -> i64 {
        let n = self.fft_size as i64;
        let k = k as i64;
        if k <= n / 2 { k } else { k - n }
    }
}

/// True if `hz` lies inside any enabled digital mode's known RF passband
/// (`dial + passband_lo ..= dial + passband_hi`). Keeps the CW skimmer from
/// picking up FT8/FT4/JS8/WSPR/FST4/Q65 activity as CW noise where band
/// allocations overlap (e.g. 160 m FT8, 80 m FT8/FT4/JS8/WSPR/FST4, 40 m
/// WSPR/FT4/FST4).
fn is_excluded_digital(hz: f64) -> bool {
    #[cfg(any(
        feature = "ft8",
        feature = "ft4",
        feature = "js8",
        feature = "wspr",
        feature = "fst4",
        feature = "q65"
    ))]
    {
        for &m in crate::receiver::auto::AUTO_MODES {
            let (lo_off, hi_off) = m.passband_offset_hz();
            for &dial in m.known_freqs() {
                let lo = (dial + lo_off) as f64;
                let hi = (dial + hi_off) as f64;
                if hz >= lo && hz <= hi {
                    return true;
                }
            }
        }
    }
    #[cfg(not(any(
        feature = "ft8",
        feature = "ft4",
        feature = "js8",
        feature = "wspr",
        feature = "fst4",
        feature = "q65"
    )))]
    let _ = hz;
    false
}

#[cfg(test)]
mod tests;
