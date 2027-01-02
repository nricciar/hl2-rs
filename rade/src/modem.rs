//! RADE V2's receiver: 8 kHz IQ in, latent vectors decoded to vocoder features
//! out, with acquisition, tracking and end-of-over detection.
//!
//! Port of `rade_rx_v2.c` in <https://github.com/freedv/rade_c> (BSD-2-Clause,
//! © 2025 David Rowe). Constants, state-machine order and arithmetic follow the
//! reference; `tests/parity.rs` compares the two symbol by symbol.
//!
//! The waveform has no pilots. Timing and frequency come from the cyclic
//! prefix's autocorrelation; which of the two symbol alignments starts a frame
//! comes from a small classifier network; channel equalisation is learnt by
//! the decoder.

use num_complex::{Complex32, Complex64};

use crate::bpf::Bpf;
use crate::decoder::{DECODER_OUT, DecoderState, Model};
use crate::fargan::PITCH;
use crate::ofdm::{FS, M, NC, NCP, NS, Ofdm, SYM};

/// Smoothing of the prefix autocorrelation.
const ALPHA: f32 = 0.95;
/// Smoothing of the frequency offset and the frame-sync metrics.
const BETA: f32 = 0.999;
// Second-order timing loop.
const TIMING_KP: f32 = 0.002;
const TIMING_KI: f32 = 2e-6;
const TIMING_RATE_MAX_PPM: f32 = 250.0;
/// Signal present above this autocorrelation.
const T_SIGNAL: f32 = 0.38;
/// A peak/trough ratio below this is a steady tone, not OFDM.
const T_SINE: f32 = 4.0;
const T_EOO: f32 = 0.75;
const ALPHA_EOO: f32 = 0.70;
// Straight-line calibration of the SNR estimate.
const SNR_A: f32 = 1.243_925_6;
const SNR_B: f32 = 3.332_539_3;
/// Largest timing step: an extra or missing quarter symbol of input.
const SHIFT: usize = SYM / 4;
/// Symbols without signal before sync is dropped (1.5 s).
const HANGOVER: u32 = 75;
/// Consecutive symbols needed to acquire, or to jump to a new signal.
const CONFIRM: u32 = 5;

// Wrong-carrier detector: the prefix only resolves ±31.25 Hz, so a larger
// offset aliases onto the neighbouring carrier.
const WK_T: f32 = 0.08;
const WK_SYNC_ALPHA: f32 = 0.96;
const WK_SYNC_T: f32 = -0.05;
const WK_N: usize = 16;
const DIR_D: usize = 4;
const DIR_T: f32 = 1.0;
const DIR_NMIN: u32 = 50;
const DIR_TIMEOUT: i64 = 100;
/// The model's own slope with the carriers aligned (deg/sample).
const DIR_BIAS: f32 = 1.74;

const AGC_ALPHA: f32 = 0.998_75;

const RX_BUF: usize = 3 * SYM;
const WK_BUF: usize = (WK_N + 2) * SYM + DIR_D;

/// Most samples one [`Modem::process`] call can ask for.
pub const NIN_MAX: usize = SYM + SHIFT;

/// What one call to [`Modem::process`] produced.
#[derive(Default)]
pub struct Output {
    /// The decoder's output, when this symbol completed a modem frame.
    pub frame: Option<[f32; DECODER_OUT]>,
    /// The far end signalled the end of its over.
    pub end_of_over: bool,
}

pub struct Modem {
    ofdm: Ofdm,
    bpf: Bpf,
    decoder: DecoderState,

    synced: bool,
    count: u32,
    count1: u32,
    symbol: i64,
    nin: usize,

    agc_power: f32,
    /// Accept any input level, not just the reference's ±20 dB.
    wide_agc: bool,

    /// Tracked timing and its drift per symbol, and this symbol's raw timing.
    delta_hat: f32,
    delta_rate: f32,
    delta_g: usize,
    freq_offset: f32,
    snr_db: f32,
    snr_offset_db: f32,

    /// Frame-sync evidence for even and odd symbols.
    frame_sync: [f32; 2],
    eoo_smooth: f32,

    rho: f32,
    rho_sync: f32,
    dir_q: Complex32,
    dir_n: u32,
    dir_last: i64,
    mistune: i8,
    /// Centre of the carriers (Hz).
    fc: f64,

    wk_buf: Box<[Complex32; WK_BUF]>,
    rx_buf: [Complex32; RX_BUF],
    rx_i: [Complex32; NS * SYM],
    rx_phase: Complex32,
    ry_smooth: [Complex32; SYM],
}

/// The AGC's target RMS: unit peak less the waveform's ~3 dB PAPR.
fn agc_target() -> f32 {
    10f32.powf(-3.0 / 20.0)
}

/// Frequency offset (Hz) whose rotation over `M` samples is `ry`'s phase.
fn prefix_freq(ry: Complex32) -> f32 {
    -ry.im.atan2(ry.re) * FS / (std::f32::consts::TAU * M as f32)
}

/// `Σ a·conj(b)`, rotated by `theta`.
fn corr_rot(a: &[Complex32], b: &[Complex32], theta: f64) -> Complex64 {
    let (mut re, mut im) = (0.0f64, 0.0f64);
    for (a, b) in a.iter().zip(b) {
        let (ar, ai) = (f64::from(a.re), f64::from(a.im));
        let (br, bi) = (f64::from(b.re), f64::from(b.im));
        re += ar * br + ai * bi;
        im += ai * br - ar * bi;
    }
    Complex64::new(re, im) * Complex64::new(theta.cos(), theta.sin())
}

fn energy(x: &[Complex32]) -> f64 {
    x.iter()
        .map(|v| f64::from(v.re).powi(2) + f64::from(v.im).powi(2))
        .sum()
}

impl Modem {
    pub fn new() -> Self {
        let ofdm = Ofdm::new();
        let hz = FS / std::f32::consts::TAU;
        let bandwidth = 1.2 * (ofdm.w[NC - 1] - ofdm.w[0]) * hz;
        let centre = (ofdm.w[NC - 1] + ofdm.w[0]) * hz / 2.0;
        Modem {
            bpf: Bpf::new(FS, bandwidth, centre),
            decoder: DecoderState::default(),
            synced: false,
            count: 0,
            count1: 0,
            symbol: 0,
            nin: SYM,
            agc_power: agc_target() * agc_target(),
            wide_agc: false,
            delta_hat: 0.0,
            delta_rate: 0.0,
            delta_g: 0,
            freq_offset: 0.0,
            snr_db: 0.0,
            snr_offset_db: 10.0 * (3000.0 / bandwidth).log10(),
            frame_sync: [0.0; 2],
            eoo_smooth: 0.0,
            rho: 0.0,
            rho_sync: 0.0,
            dir_q: Complex32::default(),
            dir_n: 0,
            dir_last: -1_000_000,
            mistune: 0,
            fc: f64::from(centre),
            wk_buf: Box::new([Complex32::default(); WK_BUF]),
            rx_buf: [Complex32::default(); RX_BUF],
            rx_i: [Complex32::default(); NS * SYM],
            rx_phase: Complex32::new(1.0, 0.0),
            ry_smooth: [Complex32::default(); SYM],
            ofdm,
        }
    }

    /// Accept a signal of any level. The reference's AGC covers ±20 dB around
    /// unit level and expects its caller to get within that.
    pub fn with_wide_agc(mut self) -> Self {
        self.wide_agc = true;
        self
    }

    /// Samples the next [`process`](Self::process) call needs.
    pub fn nin(&self) -> usize {
        self.nin
    }
    pub fn synced(&self) -> bool {
        self.synced
    }
    /// SNR in a 3 kHz bandwidth (dB).
    pub fn snr_db(&self) -> f32 {
        self.snr_db
    }
    pub fn freq_offset_hz(&self) -> f32 {
        self.freq_offset
    }
    /// Tracked symbol timing (samples).
    pub fn timing(&self) -> f32 {
        self.delta_hat
    }
    /// The two stations' combined sample-clock error (ppm).
    pub fn clock_ppm(&self) -> f32 {
        self.delta_rate * 1e6 / SYM as f32
    }
    /// +1 while a signal is present but too high in audio frequency to sync
    /// to, −1 while too low, 0 otherwise.
    pub fn mistune(&self) -> i8 {
        self.mistune
    }

    /// Run one symbol. `x` must hold exactly [`nin`](Self::nin) samples; it is
    /// used as scratch.
    pub fn process(&mut self, model: &Model, x: &mut [Complex32]) -> Output {
        assert_eq!(x.len(), self.nin, "modem input length");
        // One NaN or Inf would stay in the filter and averages for good.
        if !x.iter().map(|v| v.norm_sqr()).sum::<f32>().is_finite() {
            x.fill(Complex32::default());
        }
        self.bpf.process(x);
        let gain = self.agc(x);
        x.iter_mut().for_each(|v| *v *= gain);

        let n = x.len();
        self.rx_buf.copy_within(n.., 0);
        self.rx_buf[RX_BUF - n..].copy_from_slice(x);
        self.wk_buf.copy_within(n.., 0);
        self.wk_buf[WK_BUF - n..].copy_from_slice(x);

        self.autocorrelate();
        let signal = self.detect();
        self.update_wrong_carrier();

        let mut out = Output::default();
        let next = if self.synced {
            self.track(model, signal, &mut out)
        } else {
            self.acquire(signal)
        };
        self.symbol += 1;
        self.synced = next;
        if !next {
            self.nin = SYM;
        }
        out
    }

    fn agc(&mut self, x: &[Complex32]) -> f32 {
        if self.wide_agc && !self.synced {
            // The average falls by only 43 dB/s, and detection ignores level:
            // coming from a louder signal, or from the initial guess, the
            // receiver would sync seconds before the decoder's input was up to
            // level. Rising is fast, and while synced this stays out of it.
            let block = x.iter().map(|v| v.norm_sqr()).sum::<f32>() / x.len() as f32;
            if block < 0.1 * self.agc_power {
                self.agc_power = block;
            }
        }
        for v in x {
            self.agc_power = AGC_ALPHA * self.agc_power + (1.0 - AGC_ALPHA) * v.norm_sqr();
        }
        let (min, max) = if self.wide_agc {
            (1e-6, 1e9)
        } else {
            (0.1, 10.0)
        };
        (agc_target() / self.agc_power.sqrt().max(1e-12)).clamp(min, max)
    }

    /// Correlate each candidate cyclic prefix with the symbol tail it copies.
    fn autocorrelate(&mut self) {
        for (g, smooth) in self.ry_smooth.iter_mut().enumerate() {
            let at = SYM + g - NCP;
            let (mut ry, mut d) = (Complex32::default(), 1e-12);
            for (a, b) in self.rx_buf[at..at + NCP].iter().zip(&self.rx_buf[at + M..]) {
                ry += a * b.conj();
                d += a.norm_sqr() + b.norm_sqr();
            }
            *smooth = *smooth * ALPHA + ry * (2.0 / d) * (1.0 - ALPHA);
        }
    }

    /// Find the best timing; true if it looks like an OFDM signal.
    fn detect(&mut self) -> bool {
        let (mut max, mut min) = (-1.0f32, 1e30f32);
        for (g, v) in self.ry_smooth.iter().enumerate() {
            let mag = v.norm_sqr().sqrt();
            if mag > max {
                max = mag;
                self.delta_g = g;
            }
            min = min.min(mag);
        }
        let rho = if max >= 1.0 {
            1.0 - 1e-6
        } else if max <= 0.0 {
            1e-6
        } else {
            max
        };
        let raw = 10.0 * (rho / (1.0 - rho)).log10() - self.snr_offset_db;
        self.snr_db = SNR_A * raw + SNR_B;
        max > T_SIGNAL && max / (min + 1e-12) >= T_SINE
    }

    /// Update the wrong-carrier evidence `rho` and the mistune direction.
    ///
    /// The encoder's output varies smoothly from frame to frame, so the signal
    /// correlates positively with itself one frame ago when the carriers are
    /// aligned, and negatively when they are one off. The phase slope across
    /// nearby lags says which way.
    fn update_wrong_carrier(&mut self) {
        let lag = NS * SYM;
        let n0 = WK_BUF - WK_N * SYM;
        let f = if self.synced {
            self.freq_offset
        } else {
            prefix_freq(self.ry_smooth[self.delta_g])
        };
        let (f, fs) = (f64::from(f), f64::from(FS));
        let a = &self.wk_buf[n0..];
        let b = &self.wk_buf[n0 - lag..WK_BUF - lag];
        let tau = std::f64::consts::TAU;
        let c = corr_rot(a, b, -tau * f * lag as f64 / fs);
        self.rho = (c.re / (0.5 * (energy(a) + energy(b)) + 1e-12)) as f32;

        if self.synced || self.symbol - self.dir_last > DIR_TIMEOUT {
            self.dir_q = Complex32::default();
            self.dir_n = 0;
            self.mistune = 0;
            return;
        }
        let at = |d: isize| {
            let shift = (lag as isize + d) as usize;
            let theta = -tau * (f * shift as f64 + self.fc * d as f64) / fs;
            corr_rot(a, &self.wk_buf[n0 - shift..WK_BUF - shift], theta)
        };
        let q = at(DIR_D as isize) * at(-(DIR_D as isize)).conj();
        self.dir_q += Complex32::new(q.re as f32, q.im as f32);
        self.dir_n += 1;
        let slope = self.dir_q.im.atan2(self.dir_q.re).to_degrees() / (2 * DIR_D) as f32 - DIR_BIAS;
        self.mistune = match slope {
            s if self.dir_n < DIR_NMIN || s.abs() <= DIR_T => 0,
            s if s > 0.0 => 1,
            _ => -1,
        };
    }

    /// Searching. Returns whether to be in sync from the next symbol.
    fn acquire(&mut self, signal: bool) -> bool {
        self.count = if signal { self.count + 1 } else { 0 };
        if self.count < CONFIRM {
            return false;
        }
        self.count = 0;
        if self.rho < WK_T {
            // A carrier off: build the evidence up again before another try.
            self.dir_last = self.symbol;
            self.ry_smooth.fill(Complex32::default());
            return false;
        }
        self.delta_hat = self.delta_g as f32;
        self.delta_rate = 0.0;
        self.freq_offset = prefix_freq(self.ry_smooth[self.delta_g]);
        self.count1 = 0;
        self.frame_sync = [0.0; 2];
        self.eoo_smooth = 0.0;
        self.rho_sync = self.rho;
        true
    }

    /// In sync. Returns whether to stay there.
    fn track(&mut self, model: &Model, signal: bool, out: &mut Output) -> bool {
        let mut stay = true;
        let freq_g = prefix_freq(self.ry_smooth[self.delta_g]);
        let err = self.delta_g as f32 - self.delta_hat;
        // The reference freezes the integrator on `sig_det` alone, not on the
        // sine check that `signal` also includes.
        if self.ry_smooth[self.delta_g].norm_sqr().sqrt() > T_SIGNAL {
            let max = TIMING_RATE_MAX_PPM * 1e-6 * SYM as f32;
            self.delta_rate = (self.delta_rate + TIMING_KI * err).clamp(-max, max);
        }
        self.delta_hat += self.delta_rate + TIMING_KP * err;
        self.freq_offset = BETA * self.freq_offset + (1.0 - BETA) * freq_g;

        self.count = if signal { 0 } else { self.count + 1 };
        if self.count == HANGOVER {
            stay = false;
            self.count = 0;
            self.count1 = 0;
        }

        // A different station, at another timing or frequency?
        let moved = (self.delta_g as f32 - self.delta_hat).abs() > NCP as f32
            || (freq_g - self.freq_offset).abs() > 5.0;
        let present = self.ry_smooth[self.delta_g].norm_sqr().sqrt() > T_SIGNAL;
        self.count1 = if present && moved { self.count1 + 1 } else { 0 };
        if self.count1 == CONFIRM {
            stay = false;
            self.count = 0;
            self.count1 = 0;
        }

        self.rho_sync = WK_SYNC_ALPHA * self.rho_sync + (1.0 - WK_SYNC_ALPHA) * self.rho;
        if self.rho_sync < WK_SYNC_T {
            stay = false;
            self.count = 0;
            self.count1 = 0;
            self.rho_sync = 0.0;
            self.dir_last = self.symbol;
            self.ry_smooth.fill(Complex32::default());
        }

        self.extract_symbol();
        let z = self.ofdm.demod(&self.rx_i);
        let eoo = self.ofdm.eoo_metric(&self.rx_i[SYM + NCP..]);
        self.eoo_smooth = ALPHA_EOO * self.eoo_smooth + (1.0 - ALPHA_EOO) * eoo;
        if self.eoo_smooth > T_EOO {
            self.count = 0;
            self.count1 = 0;
            self.eoo_smooth = 0.0;
            self.ry_smooth.fill(Complex32::default());
            out.end_of_over = true;
            stay = false;
        } else {
            let side = (self.symbol % 2) as usize;
            let metric = model.frame_sync(&z);
            self.frame_sync[side] = BETA * self.frame_sync[side] + (1.0 - BETA) * metric;
            if self.frame_sync[side] > self.frame_sync[1 - side] {
                let mut f = self.decoder.step(model, &z);
                for frame in f.chunks_exact_mut(crate::decoder::NUM_OUTPUTS) {
                    frame[PITCH] = frame[PITCH].max(-1.4);
                }
                out.frame = Some(f);
            }
        }
        self.adjust_timing();
        stay
    }

    /// Shift the next symbol, corrected in frequency, into `rx_i`.
    fn extract_symbol(&mut self) {
        self.rx_i.copy_within(SYM.., 0);
        let omega = std::f32::consts::TAU * self.freq_offset / FS;
        let step = Complex32::new(omega.cos(), -omega.sin());
        let start = (SYM as isize + self.delta_hat as isize - NCP as isize)
            .clamp(0, (RX_BUF - SYM) as isize) as usize;
        for (y, &x) in self.rx_i[SYM..].iter_mut().zip(&self.rx_buf[start..]) {
            self.rx_phase *= step;
            *y = self.rx_phase * x;
        }
        self.rx_phase /= self.rx_phase.norm_sqr().sqrt();
    }

    /// Keep the tracked timing away from the buffer's ends by asking for a
    /// quarter symbol more or less input.
    fn adjust_timing(&mut self) {
        self.nin = if self.delta_hat > (3 * SYM / 4) as f32 {
            self.delta_hat -= SHIFT as f32;
            self.ry_smooth.rotate_left(SHIFT);
            SYM + SHIFT
        } else if self.delta_hat < (SYM / 4) as f32 {
            self.delta_hat += SHIFT as f32;
            self.ry_smooth.rotate_right(SHIFT);
            SYM - SHIFT
        } else {
            SYM
        };
    }
}
