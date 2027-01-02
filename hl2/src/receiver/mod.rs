//! # Virtual receiver (audio channel demod)
//!
//! The software audio receiver for the HL2: takes the radio's per-slot
//! **complex I/Q baseband** and demodulates it to **audio** (`i16` mono).
//!
//! ## Pipeline
//!
//! ```text
//! BasebandSource            Demodulator                     AudioSink
//! (complex I/Q f32)  ──►   (bandpass + decimate)   ──►   (play / capture)
//!   e.g. VecSource            SsbDemodulator             VecSink | AlsaSink
//! ```
//!
//! The three ends are separate traits so each can be swapped independently:
//!
//! * `BasebandSource` — where the I/Q comes from (socket, file, synth).
//! * `Demodulator` — the mode DSP. New modes implement [`DemodCore`] and are
//!   added by extending [`Mode`] / [`make_demod`].
//! * `AudioSink` — where the audio goes. `VecSink` (capture) and
//!   `AlsaSink` (playback, `alsa` feature) are built-in.
//!
//! [`VirtualReceiver`] wires these together and runs the loop.
//!
//! ## Layering note
//!
//! This is DSP, not wire protocol: it may be used from `hl2-api` / `hl2-ui`
//! without touching the byte layout. The only seam that meets the wire is
//! the abstract (not socket-specific) `BasebandSource`.

/// Peak normalisation + sample-clock UTC slot ring for digital decoders.
#[cfg(any(
    feature = "ft8",
    feature = "ft4",
    feature = "js8",
    feature = "wspr",
    feature = "fst4",
    feature = "q65",
    feature = "jtty",
    feature = "vara"
))]
pub mod audio_scale;
/// Auto-decode registry: which digital modes are present + their known freqs.
#[cfg(any(
    feature = "ft8",
    feature = "ft4",
    feature = "js8",
    feature = "wspr",
    feature = "fst4",
    feature = "q65",
    feature = "jtty",
    feature = "vara",
    feature = "ax25"
))]
pub mod auto;
/// Opt-in automatic AD9866 LNA gain controller (`no_std`-compatible).
pub mod auto_lna;
/// AX.25 packet radio / APRS decoder (300-baud HF USB + 1200-baud NFM) and KISS framing.
#[cfg(feature = "ax25")]
pub mod ax25;
/// Bounded, drop-oldest complex I/Q ring the EP6 pump writes into (pump
/// plumbing). `no_std`-capable (only `alloc` + `num-complex`); the
/// multi-reader `Arc<Mutex<..>>` view is an additive `std`-only layer the
/// fan-out hands out.
#[cfg(feature = "dsp")]
pub mod baseband_ring;
/// Shared Overlap-Save FFT channelizer for multi-mode skimming.
#[cfg(all(
    feature = "std",
    any(
        feature = "ft8",
        feature = "ft4",
        feature = "js8",
        feature = "wspr",
        feature = "fst4",
        feature = "q65",
        feature = "jtty",
        feature = "vara",
        feature = "ax25"
    )
))]
pub mod channelizer;
/// Wideband CW skimmer (STFT detector + DeepCW neural decoder). `cw` feature
/// (opt-in; links the AGPL-3.0-only `hl2-deepcw`).
#[cfg(feature = "cw")]
pub mod cw;
pub mod demod;
/// Per-slot EP6 baseband fan-out. `no_std`-capable (owned core); the
/// `Arc<Mutex<..>>` multi-reader view is an additive `std`-only layer.
#[cfg(feature = "dsp")]
pub mod fanout;
/// FST4 slot decoder (`mfsk-core`). `fst4` feature.
#[cfg(feature = "fst4")]
pub mod fst4;
/// FT4 slot decoder (`mfsk-core`). `ft4` feature.
#[cfg(feature = "ft4")]
pub mod ft4;
/// FT8 slot decoder (`mfsk-core`). `ft8` feature.
#[cfg(feature = "ft8")]
pub mod ft8;
/// JS8Call decoder (`rustfft`). `js8` feature.
#[cfg(feature = "js8")]
pub mod js8;
/// Streaming JTTY decoder (`mfsk-core`). `jtty` feature.
#[cfg(feature = "jtty")]
pub mod jtty;
/// Q65 slot decoder (`mfsk-core`). `q65` feature.
#[cfg(feature = "q65")]
pub mod q65;
/// What a RADE V2 voice receiver reports (`hl2-rade`). `rade` feature.
#[cfg(feature = "rade")]
pub mod rade;
pub mod sink;
/// Wideband RTTY / PSK skimmer, and the callsign and noise-floor code it
/// shares with the CW one. `skim` feature (part of `digital`; GPL only).
#[cfg(feature = "skim")]
pub mod skim;
pub mod source;
/// WSJT-family spot (PSK Reporter) extraction — the shared FT8/FT4/FST4/Q65/JTTY
/// free-text grammar.
#[cfg(any(
    feature = "ft8",
    feature = "ft4",
    feature = "fst4",
    feature = "q65",
    feature = "jtty"
))]
pub mod spot;
/// VARA HF protocol core and passive RX monitor (`rustfft`). `vara` feature.
#[cfg(feature = "vara")]
pub mod vara;
/// WSPR-2 slot decoder (`mfsk-core`). `wspr` feature.
#[cfg(feature = "wspr")]
pub mod wspr;

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use core::sync::atomic::{AtomicUsize, Ordering};

/// Auto-decode registry + per-mode known-frequency tables (whichever modes are
/// enabled; the API iterates `AUTO_MODES` to build slot decoders).
#[cfg(any(
    feature = "ft8",
    feature = "ft4",
    feature = "js8",
    feature = "wspr",
    feature = "fst4",
    feature = "q65",
    feature = "jtty",
    feature = "vara",
    feature = "ax25"
))]
pub use auto::{AUTO_MODES, AutoMode};
pub use auto_lna::{AutoLna, wideband_peak_dbfs};
#[cfg(feature = "ax25")]
pub use ax25::{
    AX25_SAMPLE_RATE_HZ, AfskDemod, AfskProfile, AprsKind, AprsPacket, AprsPosition, Ax25Call,
    Ax25Decoder, Ax25Frame, Ax25Message, Ax25SharedDecoder, Ax25Tap, KissCmd, KissDecoder,
    KissFrame, ax25_step, kiss_encode, shared_fm as ax25_shared_fm, shared_hf as ax25_shared_hf,
};
#[cfg(feature = "dsp")]
pub use baseband_ring::{BASEBAND_RING_CAP, BasebandRing};
#[cfg(all(
    feature = "std",
    any(
        feature = "ft8",
        feature = "ft4",
        feature = "js8",
        feature = "wspr",
        feature = "fst4",
        feature = "q65",
        feature = "jtty",
        feature = "vara",
        feature = "ax25"
    )
))]
pub use channelizer::{CHAN_OUT_RATE_HZ, ChannelSpec, FftChannelizer};
pub use demod::AudioEngine;
pub use demod::{
    AmCore, AmDemodulator, DemodCore, Demodulator, F32Fir, F32FirState, ImpulseBlanker, IqBlock,
    Nco, PolyphaseDecimator, RawSampleTap, SsbCore, SsbDemodulator, StandardDemod, make_demod,
    make_demod_tap,
};
/// Digital-mode core (12 kHz Complex Weaver USB), present only when at least
/// one digital mode is enabled.
#[cfg(any(
    feature = "ft8",
    feature = "ft4",
    feature = "js8",
    feature = "wspr",
    feature = "fst4",
    feature = "q65",
    feature = "jtty",
    feature = "vara",
    feature = "ax25"
))]
pub use demod::{DigitalCore, DigitalDemodulator};
#[cfg(feature = "dsp")]
pub use fanout::BasebandFanout;
#[cfg(feature = "fst4")]
pub use fst4::{
    FST4_DEFAULT_SLOT_MS, FST4_SAMPLE_RATE_HZ, Fst4Decoder, Fst4Message, Fst4Period, Fst4Tap,
    SharedDecoder as Fst4SharedDecoder, closed_slot_for as fst4_closed_slot_for,
    decode_closed_slot as fst4_decode_closed_slot, shared as fst4_shared,
};
#[cfg(feature = "ft4")]
pub use ft4::{
    FT4_SAMPLE_RATE_HZ, FT4_SLOT_MS, FT4_SLOT_WINDOW_SAMPLES, Ft4Decoder, Ft4Message, Ft4Tap,
    closed_slot_for as ft4_closed_slot_for, decode_closed_slot as ft4_decode_closed_slot,
    shared as ft4_shared,
};
#[cfg(feature = "ft8")]
pub use ft8::{
    FT8_SAMPLE_RATE_HZ, FT8_SLOT_MS, FT8_SLOT_WINDOW_SAMPLES, Ft8Decoder, Ft8Message, Ft8Tap,
    SharedDecoder, closed_slot_for, decode_closed_slot, shared,
};
#[cfg(feature = "js8")]
pub use js8::decoder::{
    JS8_BUFFER_CAP, JS8_SAMPLE_RATE_HZ, JS8_SAMPLES_PER_SEC, Js8Decoder, Js8Message, Js8Tap,
    js8_step, shared as js8_shared,
};
#[cfg(feature = "jtty")]
pub use jtty::{
    JTTY_SAMPLE_RATE_HZ, JttyDecoder, JttyMessage, JttySharedDecoder, JttyTap, jtty_step,
    shared as jtty_shared,
};
#[cfg(feature = "q65")]
pub use q65::{
    Q65_DEFAULT_SLOT_MS, Q65_SAMPLE_RATE_HZ, Q65Decoded, Q65Decoder, Q65Period, Q65Tap,
    SharedDecoder as Q65SharedDecoder, closed_slot_for as q65_closed_slot_for,
    decode_closed_slot as q65_decode_closed_slot, shared as q65_shared,
};
#[cfg(feature = "rade")]
pub use rade::{RADE_AUDIO_RATE_HZ, RadeLog, RadeMessage, RadeMonitor};
#[cfg(feature = "vara")]
pub use vara::{
    TncCommandOutcome, VARA_SAMPLE_RATE_HZ, VARA_TNC_VERSION, VaraCompression, VaraConfig,
    VaraDecoder, VaraEvent, VaraListenMode, VaraMessage, VaraSessionMode, VaraSharedDecoder,
    VaraTap, VaraTncCommand, VaraTncState, fmt_tnc_line, parse_tnc_command, shared as vara_shared,
    vara_step,
};
#[cfg(feature = "wspr")]
pub use wspr::{
    SharedDecoder as WsprSharedDecoder, WSPR_SAMPLE_RATE_HZ, WSPR_SLOT_MS,
    WSPR_SLOT_WINDOW_SAMPLES, WsprDecoded, WsprDecoder, WsprTap,
    closed_slot_for as wspr_closed_slot_for, decode_closed_slot as wspr_decode_closed_slot,
    shared as wspr_shared,
};
/// Shared FT4 decoder handle ([`Arc<Mutex<Ft4Decoder>>`]), held by both the
/// demod tap and the API's decode task (cf. [`SharedDecoder`] for FT8).
#[cfg(feature = "ft4")]
pub type Ft4SharedDecoder = ft4::SharedDecoder;
/// Shared JS8 decoder handle ([`Arc<Mutex<Js8Decoder>>`]), held by both the
/// demod tap and the API's decode task (cf. [`SharedDecoder`] for FT8).
#[cfg(feature = "js8")]
pub type Js8SharedDecoder = js8::decoder::SharedDecoder;
#[cfg(feature = "alsa")]
pub use sink::AlsaSink;
pub use sink::{AudioSink, DropSink, SinkError, VecSink};
/// Thread-safe `BufSink` / `BufSinkHandle` (the shared buffer the pump +
/// demod + API share) live in the `std` world.
#[cfg(feature = "std")]
pub use sink::{BUF_SINK_DEFAULT_CAP, BufSink, BufSinkHandle};
pub use source::{BasebandSource, VecSource};

/// A receiver-mode-specific error.
pub type ReceiverError = Box<dyn core::error::Error + Send + Sync>;

/// SSB sideband.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sideband {
    /// Upper sideband — passband above the carrier.
    Usb,
    /// Lower sideband — passband below the carrier.
    Lsb,
}

/// The modulation / decode mode of a virtual receiver.
///
/// Adding a mode: extend this enum, add a [`Demodulator`] impl, and a branch
/// in [`make_demod`]. `Ssb`'s passband is set by its channel-select
/// `bandwidth_hz` override, so a wide SSB passband needs no dedicated mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// AM (DSB-FC, full-carrier) voice. Both sidebands pass; the carrier DC
    /// is removed by the AGC DC-block step. See [`am::AmDemodulator`].
    Am,
    /// FM (standard, ≈ 15 kHz channel) voice demod. Audio is recovered as
    /// the phase derivative of the (LPF'd) complex baseband — see
    /// [`FmCore`](crate::receiver::demod::FmCore). Distinct from
    /// [`Mode::FmNarrow`] only by the default channel-select bandwidth.
    Fm,
    /// NFM (narrow, ≈ 5 kHz channel) voice demod — the same phase-derivative
    /// DSP as [`Mode::Fm`] with a narrower channel-select bandwidth.
    /// Amateur-radio "NFM".
    FmNarrow,
    /// Single-sideband voice, with the selected sideband. The passband is
    /// the mode's `bandwidth_hz` (a wide passband is just a large override —
    /// no dedicated wide mode needed).
    Ssb(Sideband),
    /// FT8: USB SSB audio at 12 kHz, decoded externally in `hl2-api`
    /// ([`hl2::receiver::Ft8Decoder`]) on a wall-clock-aligned 15 s slot.
    /// Mode is SSB/USB at a 12 kHz output rate; the flag tells the API layer
    /// what rate to drive and when to decode. Slot details in PROTOCOL.md.
    /// Requires the `ft8` feature.
    #[cfg(feature = "ft8")]
    Ft8,
    /// JS8Call (Mode A): same USB/12 kHz pipeline as [`Mode::Ft8`], decoded
    /// in `hl2-api` ([`Js8Decoder`]) on a 15 s slot. Requires the `js8` feature.
    #[cfg(feature = "js8")]
    Js8,
    /// FT4: same USB/12 kHz pipeline as [`Mode::Ft8`], decoded in `hl2-api`
    /// ([`Ft4Decoder`]) on a 7.5 s slot. Requires the `ft4` feature.
    #[cfg(feature = "ft4")]
    Ft4,
    /// WSPR-2: USB/12 kHz pipeline decoded on a 120 s slot. Requires `wspr`.
    #[cfg(feature = "wspr")]
    Wspr,
    /// FST4: USB/12 kHz pipeline decoded on a 60 s slot. Requires `fst4`.
    #[cfg(feature = "fst4")]
    Fst4,
    /// Q65: USB/12 kHz pipeline decoded on a 30 s slot. Requires `q65`.
    #[cfg(feature = "q65")]
    Q65,
    /// JTTY: asynchronous USB/12 kHz 4-GFSK streaming decoder. Requires `jtty`.
    #[cfg(feature = "jtty")]
    Jtty,
    /// VARA HF: passive USB/12 kHz monitor (FSK, PSK, OFDM, control frames). Requires `vara`.
    #[cfg(feature = "vara")]
    Vara,
    /// HF AX.25 / APRS: 300-baud Bell 103 AFSK over 12 kHz USB. Requires `ax25`.
    #[cfg(feature = "ax25")]
    AprsHf,
    /// FM AX.25 / APRS: 1200-baud Bell 202 AFSK over 12 kHz NFM. Requires `ax25`.
    #[cfg(feature = "ax25")]
    AprsFm,
    /// FreeDV RADE V2 digital voice (USB on every band): decoded to 16 kHz
    /// speech by the demodulator itself ([`demod::rade`]). Requires `rade`.
    #[cfg(feature = "rade")]
    Rade,
}

impl Mode {
    /// The default channel-select bandwidth for this mode (`Hz`).
    ///
    /// SSB / voice / digital modes use typical voice bands (≈ 2.6–15 kHz); a
    /// wide passband is set by a `bandwidth_hz` override on
    /// [`ReceiverConfig`].
    pub fn default_bandwidth_hz(&self) -> u32 {
        match self {
            Mode::Am => 8_000,
            Mode::Fm => 15_000,
            Mode::FmNarrow => 5_000,
            Mode::Ssb(_) => 2_600,
            #[cfg(feature = "ft8")]
            Mode::Ft8 => 3_000,
            #[cfg(feature = "js8")]
            Mode::Js8 => 3_000,
            #[cfg(feature = "ft4")]
            Mode::Ft4 => 3_000,
            #[cfg(feature = "wspr")]
            Mode::Wspr => 3_000,
            #[cfg(feature = "fst4")]
            Mode::Fst4 => 3_000,
            #[cfg(feature = "q65")]
            Mode::Q65 => 3_000,
            #[cfg(feature = "jtty")]
            Mode::Jtty => 3_000,
            #[cfg(feature = "vara")]
            Mode::Vara => 3_000,
            #[cfg(feature = "ax25")]
            Mode::AprsHf => 3_000,
            #[cfg(feature = "ax25")]
            Mode::AprsFm => 5_000,
            #[cfg(feature = "rade")]
            Mode::Rade => 3_000,
        }
    }

    /// The sideband, if the mode is SSB. `Ft8` uses USB (its digital
    /// passband is in the upper sideband), so returns `Some(Usb)` for
    /// `Ft8`.
    pub fn sideband(&self) -> Option<Sideband> {
        match self {
            Mode::Am => None,
            Mode::Fm => None,
            Mode::FmNarrow => None,
            Mode::Ssb(s) => Some(*s),
            #[cfg(feature = "ft8")]
            Mode::Ft8 => Some(Sideband::Usb),
            #[cfg(feature = "js8")]
            Mode::Js8 => Some(Sideband::Usb),
            #[cfg(feature = "ft4")]
            Mode::Ft4 => Some(Sideband::Usb),
            #[cfg(feature = "wspr")]
            Mode::Wspr => Some(Sideband::Usb),
            #[cfg(feature = "fst4")]
            Mode::Fst4 => Some(Sideband::Usb),
            #[cfg(feature = "q65")]
            Mode::Q65 => Some(Sideband::Usb),
            #[cfg(feature = "jtty")]
            Mode::Jtty => Some(Sideband::Usb),
            #[cfg(feature = "vara")]
            Mode::Vara => Some(Sideband::Usb),
            #[cfg(feature = "ax25")]
            Mode::AprsHf => Some(Sideband::Usb),
            #[cfg(feature = "ax25")]
            Mode::AprsFm => None,
            #[cfg(feature = "rade")]
            Mode::Rade => Some(Sideband::Usb),
        }
    }
}

/// Audio output parameters (mono).
#[derive(Debug, Clone, Copy)]
pub struct AudioConfig {
    /// Decimated audio sample rate (Hz). Typically 4 800.
    pub rate_hz: u32,
    /// Playback gain, in dB (applied before normalisation).
    pub gain_db: f32,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            rate_hz: 4_800,
            gain_db: 0.0,
        }
    }
}

/// Configuration for a [`VirtualReceiver`].
#[derive(Debug, Clone)]
pub struct ReceiverConfig {
    /// The demod mode.
    pub mode: Mode,
    /// The complex baseband sample rate of the source (`Hz`). Must be at
    /// least 4× the audio rate (polyphase antialiasing sanity bound).
    pub source_rate_hz: u32,
    /// Offset of the signal carrier from the source centre, in `Hz`, before
    /// the channel filter is applied. `0.0` for a baseband source.
    pub source_center_hz: f64,
    /// Override for the channel-select bandwidth. `None` uses
    /// [`Mode::default_bandwidth_hz`].
    pub bandwidth_hz: Option<u32>,
    /// Audio output config.
    pub audio: AudioConfig,
    /// Optional pre-AGC raw-sample tap for FT8/JS8/FT4 decode (see
    /// [`RawSampleTap`]). `None` for plain SSB / AM / FM.
    pub tap: Option<Arc<dyn RawSampleTap>>,
    /// Where a [`Mode::Rade`] receiver reports what it hears. Other modes
    /// ignore it.
    #[cfg(feature = "rade")]
    pub rade: Option<RadeMonitor>,
}

impl Default for ReceiverConfig {
    fn default() -> Self {
        Self {
            mode: Mode::Ssb(Sideband::Usb),
            // Default complex I/Q wire rate: 96 kSps — the `SPEED_192K` option's
            // Nyquist rate (each complex pair carries two real samples). See
            // PROTOCOL.md §16.1: the DSP's source_rate_hz = C1 option / 2.
            source_rate_hz: 96_000,
            source_center_hz: 0.0,
            bandwidth_hz: None,
            audio: AudioConfig::default(),
            tap: None,
            #[cfg(feature = "rade")]
            rade: None,
        }
    }
}

impl ReceiverConfig {
    /// The receiver's effective channel bandwidth (`Hz`).
    ///
    /// `bandwidth_hz` wins if set, otherwise [`Mode::default_bandwidth_hz`].
    pub fn bandwidth(&self) -> u32 {
        self.bandwidth_hz
            .unwrap_or_else(|| self.mode.default_bandwidth_hz())
    }

    /// Build the demodulator this configuration describes.
    fn demodulator(&self) -> Result<Box<dyn Demodulator>, ReceiverError> {
        #[cfg(feature = "rade")]
        if self.mode == Mode::Rade {
            return Ok(Box::new(demod::rade::RadeDemod::new(
                self.source_rate_hz,
                self.source_center_hz,
                self.audio,
                self.rade.clone(),
            )?));
        }
        make_demod_tap(
            self.mode,
            self.source_rate_hz,
            self.source_center_hz,
            self.bandwidth(),
            self.audio,
            self.tap.clone(),
        )
    }
}

/// A virtual audio receiver: a configured demodulator + a sink.
///
/// Construct with a sink, then feed it I/Q either block-by-block
/// ([`process`]) or by streaming an entire [`BasebandSource`] (`run`).
pub struct VirtualReceiver {
    cfg: ReceiverConfig,
    demod: Box<dyn Demodulator>,
    sink: Box<dyn AudioSink>,
    frames: AtomicUsize,
}

impl VirtualReceiver {
    /// Create a receiver with the given config and sink.
    pub fn new(cfg: ReceiverConfig, sink: Box<dyn AudioSink>) -> Result<Self, ReceiverError> {
        let demod = cfg.demodulator()?;
        Ok(Self {
            cfg,
            demod,
            sink,
            frames: AtomicUsize::new(0),
        })
    }

    /// The receiver's configuration.
    pub fn config(&self) -> &ReceiverConfig {
        &self.cfg
    }

    /// The audio format the receiver produces.
    pub fn audio_format(&self) -> AudioConfig {
        self.demod.audio_format()
    }

    /// Demodulate one complex I/Q block into the receiver's sink.
    ///
    /// Returns the number of audio frames written.
    pub fn process(&mut self, iq: &IqBlock) -> Result<usize, ReceiverError> {
        let n = self.demod.demod(iq, &mut *self.sink)?;
        self.frames.fetch_add(n, Ordering::Relaxed);
        Ok(n)
    }

    /// Flush any buffered audio: the demodulator's residual partial block
    /// (its AGC/DC-block accumulator) and then the sink itself.
    pub fn flush(&mut self) -> Result<(), ReceiverError> {
        self.demod.flush(&mut *self.sink)?;
        self.sink.flush()
    }

    /// Stream an entire [`BasebandSource`] through the demodulator to the
    /// sink until the source is exhausted, returning total audio frames.
    ///
    /// The source's `rate_hz` must match `cfg.source_rate_hz` for the
    /// demodulation to be correct (it is not re-read here).
    pub fn run(&mut self, source: &mut dyn BasebandSource) -> Result<usize, ReceiverError> {
        // Allocate a buffer sized for a full decimation period + margin so a
        // source that yields one big block at a time (e.g. `VecSource` in
        // tests) is not truncated before the demod can emit a full
        // `AUDIO_EMIN` block. 16384 samples is ~85 ms at 192 kSps.
        let mut buf: IqBlock = vec![num_complex::Complex::new(0.0, 0.0); 16384];
        let mut total = 0usize;
        loop {
            let n = source.next_block(&mut buf);
            if n == 0 {
                break;
            }
            let iq = buf[..n].to_vec();
            total += self.process(&iq)?;
        }
        Ok(total)
    }

    /// Total audio frames produced by this receiver so far.
    pub fn frames_processed(&self) -> usize {
        self.frames.load(Ordering::Relaxed)
    }

    /// Change the playback gain (dB, applied on top of the AGC) **in place**
    /// — no thread restart, no audio gap. Takes effect on the next emitted
    /// block (the audio tail reads `gain_db` fresh on every emit).
    pub fn set_gain_db(&mut self, gain_db: f32) {
        self.cfg.audio.gain_db = gain_db;
        self.demod.set_gain_db(gain_db);
    }

    /// Rebuild the demodulator for `mode`, preserving source, audio, tap and sink.
    /// An explicit bandwidth override is retained; `None` uses each mode's default.
    /// Success discards old DSP state and buffered audio; errors leave it unchanged.
    pub fn set_mode(&mut self, mode: Mode) -> Result<(), ReceiverError> {
        let cfg = ReceiverConfig {
            mode,
            ..self.cfg.clone()
        };
        self.demod = cfg.demodulator()?;
        self.cfg = cfg;
        Ok(())
    }

    /// Rebuild the demodulator for a new source rate **in place**, keeping
    /// mode, offset, bandwidth, audio, tap and sink (the tap's decoder window
    /// is at the fixed audio rate, so it survives). For runtime C1 SPEED
    /// changes. No-op if unchanged; errors leave the receiver unchanged.
    pub fn set_source_rate(&mut self, source_rate_hz: u32) -> Result<(), ReceiverError> {
        if source_rate_hz == self.cfg.source_rate_hz {
            return Ok(());
        }
        let cfg = ReceiverConfig {
            source_rate_hz,
            ..self.cfg.clone()
        };
        self.demod = cfg.demodulator()?;
        self.cfg = cfg;
        Ok(())
    }

    /// Swap demodulators without allocation, returning the old one and keeping the sink.
    /// The caller must match the receiver's source, audio and tap configuration,
    /// and supply the incoming mode and bandwidth. The width becomes an explicit override.
    pub fn swap_demod(
        &mut self,
        incoming: Box<dyn Demodulator>,
        mode: Mode,
        bandwidth_hz: u32,
    ) -> Box<dyn Demodulator> {
        self.cfg.mode = mode;
        self.cfg.bandwidth_hz = Some(bandwidth_hz);
        core::mem::replace(&mut self.demod, incoming)
    }

    /// Retune the running receiver **in place** (no thread restart, no audio
    /// gap): change the channel-offset NCO to `source_center_hz` (Hz from the
    /// source centre) and re-tap the channel-select / quadrature DSP for
    /// `bandwidth_hz`.
    ///
    /// The mode, sideband and audio rate are unchanged (a mode change still
    /// requires a full rebuild by the caller). On success
    /// [`Self::config`] reports the new `source_center_hz` /
    /// `bandwidth_hz`. On error (the mode's core can't retune — see
    /// [`demod::RetuneUnsupported`]) the receiver is left running with its
    /// previous filters and the caller falls back to a rebuild.
    pub fn retune(
        &mut self,
        source_center_hz: f64,
        bandwidth_hz: u32,
    ) -> Result<(), ReceiverError> {
        self.demod.retune(source_center_hz, bandwidth_hz)?;
        self.cfg.source_center_hz = source_center_hz;
        self.cfg.bandwidth_hz = Some(bandwidth_hz.max(1));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex;

    fn tone(rate_hz: u32, freq_hz: f64, n_pairs: usize, amp: f32) -> IqBlock {
        (0..n_pairs)
            .map(|i| {
                let w = 2.0 * std::f64::consts::PI * freq_hz / rate_hz as f64;
                Complex::new(
                    (w * i as f64).cos() as f32 * amp,
                    (w * i as f64).sin() as f32 * amp,
                )
            })
            .collect()
    }

    #[test]
    fn virtual_receiver_usb_produces_audio_from_source() {
        let rate = 192_000u32;
        let mut source = VecSource::new(rate);
        // 1.5 kHz USB tone, a few ms worth.
        let iq = tone(rate, 1_500.0, 12000, 0.5);
        source.push(iq);

        let mut rx = VirtualReceiver::new(
            ReceiverConfig {
                source_rate_hz: rate,
                ..Default::default()
            },
            Box::new(VecSink::new()),
        )
        .expect("receiver build");

        let frames = rx.run(&mut source).expect("run");
        assert!(frames > 0, "expected audio frames, got {frames}");
        assert_eq!(rx.frames_processed(), frames);
        assert_eq!(source.queued_blocks(), 0, "source should be drained");
    }

    #[test]
    fn virtual_receiver_sidebands_and_modes_build() {
        let cfg = |m: Mode| ReceiverConfig {
            mode: m,
            source_rate_hz: 192_000,
            ..Default::default()
        };
        for m in [
            Mode::Ssb(Sideband::Usb),
            Mode::Ssb(Sideband::Lsb),
            Mode::Fm,
            Mode::FmNarrow,
        ] {
            VirtualReceiver::new(cfg(m), Box::new(VecSink::new())).expect("receiver build");
        }
    }

    #[test]
    fn set_source_rate_rebinds_in_place_and_keeps_config() {
        let mut rx = VirtualReceiver::new(
            ReceiverConfig {
                mode: Mode::Ssb(Sideband::Lsb),
                source_rate_hz: 192_000,
                source_center_hz: -1_000.0,
                bandwidth_hz: Some(2_700),
                ..Default::default()
            },
            Box::new(VecSink::new()),
        )
        .unwrap();
        for rate in [48_000u32, 96_000, 384_000, 192_000, 192_000] {
            rx.set_source_rate(rate).expect("rebind");
            let c = rx.config();
            assert_eq!(c.source_rate_hz, rate);
            assert_eq!(c.mode, Mode::Ssb(Sideband::Lsb));
            assert_eq!(c.source_center_hz, -1_000.0);
            assert_eq!(c.bandwidth_hz, Some(2_700));
            // The rebuilt demod actually runs at the new rate.
            let iq = tone(rate, 1_500.0, (rate / 10) as usize, 0.5);
            assert!(
                rx.process(&iq).expect("process") > 0,
                "no audio at {rate} Hz"
            );
        }
    }

    #[test]
    fn repeated_mode_switches_preserve_bandwidth_policy() {
        for bandwidth_hz in [None, Some(4_000)] {
            let mut rx = VirtualReceiver::new(
                ReceiverConfig {
                    bandwidth_hz,
                    ..Default::default()
                },
                Box::new(VecSink::new()),
            )
            .unwrap();
            for mode in [
                Mode::Am,
                Mode::Fm,
                Mode::FmNarrow,
                Mode::Ssb(Sideband::Usb),
                Mode::Am,
            ] {
                rx.set_mode(mode).unwrap();
                assert_eq!(rx.config().mode, mode);
                assert_eq!(rx.config().bandwidth_hz, bandwidth_hz);
                assert_eq!(
                    rx.config().bandwidth(),
                    bandwidth_hz.unwrap_or(mode.default_bandwidth_hz())
                );
            }
        }
    }

    #[test]
    fn mode_switches_preserve_raw_tap() {
        #[derive(Debug, Default)]
        struct Tap(AtomicUsize);
        impl RawSampleTap for Tap {
            fn append(&self, samples: &[f32]) {
                self.0.fetch_add(samples.len(), Ordering::Relaxed);
            }
        }

        let tap = Arc::new(Tap::default());
        let mut rx = VirtualReceiver::new(
            ReceiverConfig {
                tap: Some(tap.clone()),
                ..Default::default()
            },
            Box::new(VecSink::new()),
        )
        .unwrap();
        let iq = tone(rx.config().source_rate_hz, 1_500.0, 12_000, 0.5);
        for mode in [Mode::Am, Mode::Fm, Mode::Ssb(Sideband::Usb)] {
            rx.set_mode(mode).unwrap();
            let before = tap.0.load(Ordering::Relaxed);
            rx.process(&iq).unwrap();
            rx.flush().unwrap();
            assert!(tap.0.load(Ordering::Relaxed) > before);
        }
    }

    #[test]
    fn swaps_report_each_incoming_bandwidth() {
        for bandwidth_hz in [None, Some(4_000)] {
            let mut rx = VirtualReceiver::new(
                ReceiverConfig {
                    bandwidth_hz,
                    ..Default::default()
                },
                Box::new(VecSink::new()),
            )
            .unwrap();
            for (mode, width) in [
                (Mode::Am, 8_000),
                (Mode::Fm, 12_000),
                (Mode::FmNarrow, 5_000),
            ] {
                let cfg = rx.config();
                let incoming = make_demod_tap(
                    mode,
                    cfg.source_rate_hz,
                    cfg.source_center_hz,
                    width,
                    cfg.audio,
                    cfg.tap.clone(),
                )
                .unwrap();
                let _retired = rx.swap_demod(incoming, mode, width);
                assert_eq!(rx.config().mode, mode);
                assert_eq!(rx.config().bandwidth_hz, Some(width));
                assert_eq!(rx.config().bandwidth(), width);
            }
        }
    }

    /// [`VirtualReceiver::retune`] must update the receiver's reported config
    /// (`source_center_hz` / `bandwidth_hz`) and still pass audio — and
    /// [`VirtualReceiver::set_gain_db`] must propagate to the demod's audio
    /// format (read per-emit). These are the two same-mode in-place knobs the
    /// hub's retune mailbox drives without a thread restart.
    #[test]
    fn virtual_receiver_retune_updates_config_and_produces_audio() {
        let rate = 192_000u32;
        let center = 12_000.0;
        let bw = 2_600u32;
        let mut rx = VirtualReceiver::new(
            ReceiverConfig {
                mode: Mode::Ssb(Sideband::Usb),
                source_rate_hz: rate,
                source_center_hz: center,
                bandwidth_hz: Some(bw),
                ..Default::default()
            },
            Box::new(VecSink::new()),
        )
        .expect("receiver build");
        assert_eq!(rx.config().source_center_hz, center);
        assert_eq!(rx.config().bandwidth_hz, Some(bw));

        // In-place retune to a wider band + a different offset: config must
        // reflect the new values and the receiver must still demodulate.
        let new_center = 5_500.0;
        let new_bw = 4_000u32;
        rx.retune(new_center, new_bw).expect("retune ok");
        assert_eq!(rx.config().source_center_hz, new_center);
        assert_eq!(rx.config().bandwidth_hz, Some(new_bw));

        let iq = tone(rate, new_center + 1_500.0, 12_000, 0.5);
        let frames = rx.process(&iq).expect("process ok");
        assert!(frames > 0, "retuned receiver produced {frames} frames");

        // set_gain_db propagates to the demod's audio format (per-emit read).
        rx.set_gain_db(6.0);
        let fmt = rx.audio_format();
        assert!(
            (fmt.gain_db - 6.0).abs() < 1e-9,
            "gain not propagated: {}",
            fmt.gain_db
        );
        assert!((rx.config().audio.gain_db - 6.0).abs() < 1e-9);
    }

    #[test]
    fn virtual_receiver_preserves_sink_errors() {
        struct FailingSink;
        impl AudioSink for FailingSink {
            fn write(&mut self, _: &[i16]) -> Result<usize, SinkError> {
                Err(std::io::Error::other("write failed").into())
            }

            fn flush(&mut self) -> Result<(), SinkError> {
                Err(std::io::Error::other("flush failed").into())
            }
        }

        let mut rx = VirtualReceiver::new(ReceiverConfig::default(), Box::new(FailingSink))
            .expect("receiver build");
        let err = rx.flush().unwrap_err();
        assert!(err.downcast_ref::<std::io::Error>().is_some());
        assert_eq!(alloc::format!("{err}"), "flush failed");

        let iq = tone(rx.config().source_rate_hz, 1_500.0, 12000, 0.5);
        let err = rx.process(&iq).unwrap_err();
        assert!(err.downcast_ref::<std::io::Error>().is_some());
        assert_eq!(alloc::format!("{err}"), "write failed");
    }
}
