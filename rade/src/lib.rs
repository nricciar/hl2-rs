//! A pure-Rust receiver for **FreeDV RADE V2**, the neural digital-voice mode
//! FreeDV 3.0 sends.
//!
//! [`RadeReceiver`] takes 8 kHz audio (complex, or real with a zero imaginary
//! part) holding the signal around 1500 Hz, and produces 16 kHz speech plus
//! the callsign the far end streams beside it:
//!
//! ```text
//! 8 kHz IQ ─► modem (band-pass, AGC, sync, OFDM) ─► decoder network ─► features ─► FARGAN ─► speech
//!                                                                 └─► text symbol ─► LDPC ─► callsign
//! ```
//!
//! It is a port of <https://github.com/freedv/rade_c>; see `README.md` for
//! where each part comes from. RADE V1 is a different, incompatible waveform
//! and is not supported.

mod bpf;
mod decoder;
mod fargan;
mod modem;
mod nnet;
mod ofdm;
pub mod text;

use std::sync::{Arc, OnceLock};

pub use num_complex::Complex32;

/// Sample rate of the modem signal (Hz).
pub const MODEM_RATE_HZ: u32 = 8_000;
/// Sample rate of the decoded speech (Hz).
pub const SPEECH_RATE_HZ: u32 = 16_000;
/// Speech samples per modem frame: they arrive in blocks of 40 ms.
pub const SPEECH_BLOCK: usize = decoder::FRAMES_PER_STEP * fargan::FRAME;

struct Models {
    rade: decoder::Model,
    fargan: fargan::Model,
    /// Primed with silence, to start each over from.
    vocoder: fargan::Vocoder,
}

/// The built-in weights, unpacked once and shared by every receiver.
fn models() -> Arc<Models> {
    static MODELS: OnceLock<Arc<Models>> = OnceLock::new();
    MODELS
        .get_or_init(|| {
            let fargan = fargan::Model::load(include_bytes!("../assets/fargan.bin"))
                .expect("built-in FARGAN weights");
            Arc::new(Models {
                vocoder: fargan::Vocoder::new(&fargan),
                rade: decoder::Model::load(include_bytes!("../assets/rade_v2.bin"))
                    .expect("built-in RADE weights"),
                fargan,
            })
        })
        .clone()
}

/// Length of the fade that ends an over (5 ms).
const FADE: usize = 80;
/// Text symbols after sync during which a change of frame alignment starts the
/// text over (1 s). Later ones are the text decoder's to follow.
const TEXT_SETTLING: u32 = 25;

/// Something that happened in the received signal.
#[derive(Debug, Clone, PartialEq)]
pub enum RadeEvent {
    /// Locked onto a station: an over has started.
    Synced,
    /// The station's callsign (or other short text), again on every pass.
    Text(String),
    /// Sync ended, by the far end's end-of-over signal or by losing it.
    Ended { end_of_over: bool },
}

/// The receiver's condition after the last input.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RadeStatus {
    pub synced: bool,
    /// SNR in a 3 kHz bandwidth (dB). Meaningful while synced.
    pub snr_db: f32,
    /// Tuning error of the signal (Hz). Meaningful while synced.
    pub freq_offset_hz: f32,
    /// The two stations' combined sample-clock error (ppm); settles over ~30 s.
    pub clock_ppm: f32,
    /// Non-zero when a RADE signal is present but more than ~31 Hz off: +1 if
    /// it is too high in audio frequency (on USB, tune up), −1 if too low.
    pub mistune: i8,
}

/// A complete RADE V2 receiver for one signal.
pub struct RadeReceiver {
    models: Arc<Models>,
    modem: Box<modem::Modem>,
    vocoder: fargan::Vocoder,
    text: text::TextRx,
    pending: Vec<Complex32>,
    /// Modem symbols since the last frame, and frames since sync.
    since_frame: u32,
    frames: u32,
    /// The last speech sample, for the fade.
    last_sample: f32,
}

impl Default for RadeReceiver {
    fn default() -> Self {
        Self::new()
    }
}

impl RadeReceiver {
    pub fn new() -> Self {
        let models = models();
        RadeReceiver {
            vocoder: models.vocoder.clone(),
            modem: Box::new(modem::Modem::new().with_wide_agc()),
            text: text::TextRx::new(),
            pending: Vec::with_capacity(2 * modem::NIN_MAX),
            since_frame: 0,
            frames: 0,
            last_sample: 0.0,
            models,
        }
    }

    /// Forget the signal: as good as new, without unpacking the weights again.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn status(&self) -> RadeStatus {
        RadeStatus {
            synced: self.modem.synced(),
            snr_db: self.modem.snr_db(),
            freq_offset_hz: self.modem.freq_offset_hz(),
            clock_ppm: self.modem.clock_ppm(),
            mistune: self.modem.mistune(),
        }
    }

    /// Feed any number of samples. Decoded speech (nominally ±1) is appended to
    /// `speech` in [`SPEECH_BLOCK`]s, with a short fade when the over ends;
    /// nothing is appended while unsynced. The
    /// input can be at any level: an AGC follows the signal's own passband.
    pub fn push(&mut self, iq: &[Complex32], speech: &mut Vec<f32>) -> Vec<RadeEvent> {
        let mut events = Vec::new();
        self.pending.extend_from_slice(iq);
        let mut used = 0;
        while self.pending.len() - used >= self.modem.nin() {
            let n = self.modem.nin();
            let was_synced = self.modem.synced();
            let out = self
                .modem
                .process(&self.models.rade, &mut self.pending[used..used + n]);
            used += n;

            self.since_frame += 1;

            if let Some(frame) = out.frame {
                // Frames come every second symbol. One or three apart means
                // the modem has changed its mind about which symbol starts
                // one, which it may do soon after sync, and then the text
                // symbols so far were read from the wrong place.
                if self.since_frame != 2 && self.frames < TEXT_SETTLING {
                    self.text.reset();
                }
                self.since_frame = 0;
                self.frames += 1;
                for f in frame.chunks_exact(decoder::NUM_OUTPUTS) {
                    let f = f[..decoder::NUM_FEATURES].try_into().unwrap();
                    speech.extend_from_slice(&self.vocoder.synthesize(&self.models.fargan, f));
                }
                self.last_sample = speech.last().copied().unwrap_or(0.0);
                // The text symbol rides in the first vocoder frame.
                if let Some(t) = self.text.push(frame[decoder::NUM_FEATURES])
                    && !t.is_empty()
                {
                    events.push(RadeEvent::Text(t));
                }
            }
            match (was_synced, self.modem.synced()) {
                (false, true) => {
                    self.text.reset();
                    self.vocoder = self.models.vocoder.clone();
                    self.since_frame = 0;
                    self.frames = 0;
                    events.push(RadeEvent::Synced);
                }
                (true, false) => {
                    // The vocoder stops mid-waveform, which would click.
                    let last = std::mem::take(&mut self.last_sample);
                    if last != 0.0 {
                        let fade = (1..=FADE).map(|i| last * (1.0 - i as f32 / FADE as f32));
                        speech.extend(fade);
                    }
                    events.push(RadeEvent::Ended {
                        end_of_over: out.end_of_over,
                    });
                }
                _ => {}
            }
        }
        self.pending.drain(..used);
        events
    }
}

/// Internals the parity tests compare with the C reference.
#[doc(hidden)]
pub mod internals {
    pub use crate::decoder::{DecoderState, Model as RadeModel};
    pub use crate::fargan::{Model as FarganModel, Vocoder};
    pub use crate::modem::Modem;
    pub const RADE_WEIGHTS: &[u8] = include_bytes!("../assets/rade_v2.bin");
    pub const FARGAN_WEIGHTS: &[u8] = include_bytes!("../assets/fargan.bin");
}
