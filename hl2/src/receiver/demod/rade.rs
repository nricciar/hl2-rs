//! FreeDV **RADE V2** digital voice: I/Q in, decoded 16 kHz speech out.
//!
//! ```text
//! complex I/Q (HL2 DDC frequency-inverted: real USB = −f)
//!   └─► ImpulseBlanker ─► NCO (signal's 1500 Hz centre → DC)
//!        └─► complex polyphase decimator (fs → 8 kHz)
//!             └─► complex channel filter (±800 Hz)
//!                  └─► undo the inversion, DC → +1500 Hz
//!                       └─► RadeReceiver ─► 16 kHz speech ─► gain → i16 → sink
//! ```
//!
//! Unlike every other mode this is a [`Demodulator`] of its own rather than a
//! [`DemodCore`](super::DemodCore) behind the shared
//! [`AudioEngine`](super::AudioEngine): speech comes out in 40 ms blocks, and
//! at the level it was spoken at, which the engine's AGC would only pump. The
//! output is silent (no samples at all) until a signal is found.

use core::f64::consts::TAU;

use num_complex::Complex;

use hl2_rade::{MODEM_RATE_HZ, RadeReceiver};

use super::blanker::ImpulseBlanker;
use super::dsp::{F32Fir, F32FirState, KAISER_BETA, Nco, PolyphaseDecimator, fir_taps};
use super::{DemodError, Demodulator, IqBlock, RateTooClose};
use crate::receiver::AudioConfig;
use crate::receiver::rade::{RADE_AUDIO_RATE_HZ, RADE_CENTER_HZ, RadeMonitor};
use crate::receiver::sink::AudioSink;

/// Half-width of the channel filter (−6 dB, Hz). The signal is ±410 Hz wide and
/// may be ±94 Hz off and still be recognised as mistuned.
const CUTOFF_HZ: f64 = 800.0;
const TRANSITION_HZ: u32 = 400;

/// The source rate is not a multiple of the modem's 8 kHz, or the audio rate
/// asked for is not the decoder's 16 kHz.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedRate {
    pub src: u32,
    pub audio: u32,
}
impl core::fmt::Display for UnsupportedRate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "demod: RADE needs a multiple of {MODEM_RATE_HZ} Hz in and {RADE_AUDIO_RATE_HZ} Hz \
             out, not {} and {}",
            self.src, self.audio
        )
    }
}
impl core::error::Error for UnsupportedRate {}

pub struct RadeDemod {
    audio: AudioConfig,
    source_rate_hz: u32,
    blanker: ImpulseBlanker,
    nco_in: Nco,
    decim: [PolyphaseDecimator; 2],
    channel: [F32FirState; 2],
    nco_out: Nco,
    rx: RadeReceiver,
    monitor: Option<RadeMonitor>,
    /// Modem samples, decoded speech and output, reused between blocks.
    iq8: Vec<Complex<f32>>,
    speech: Vec<f32>,
    out: Vec<i16>,
}

fn nco_step(source_rate_hz: u32, source_center_hz: f64) -> f64 {
    TAU * (source_center_hz - f64::from(RADE_CENTER_HZ)) / f64::from(source_rate_hz)
}

impl RadeDemod {
    pub fn new(
        source_rate_hz: u32,
        source_center_hz: f64,
        audio: AudioConfig,
        monitor: Option<RadeMonitor>,
    ) -> Result<Self, DemodError> {
        if !source_rate_hz.is_multiple_of(MODEM_RATE_HZ) || audio.rate_hz != RADE_AUDIO_RATE_HZ {
            return Err(Box::new(UnsupportedRate {
                src: source_rate_hz,
                audio: audio.rate_hz,
            }));
        }
        let m = source_rate_hz / MODEM_RATE_HZ;
        if m < 4 {
            return Err(Box::new(RateTooClose {
                src: source_rate_hz,
                audio: MODEM_RATE_HZ,
            }));
        }
        // The decimator only has to keep aliases off the channel filter's
        // passband, so its own transition can be wide.
        let taps = fir_taps(source_rate_hz, MODEM_RATE_HZ - 2_000, KAISER_BETA);
        let fs = f64::from(source_rate_hz);
        let pre = F32Fir::lowpass_hz(taps, f64::from(MODEM_RATE_HZ) / 2.0, fs, KAISER_BETA);
        let taps = fir_taps(MODEM_RATE_HZ, TRANSITION_HZ, KAISER_BETA);
        let channel = F32Fir::lowpass_hz(taps, CUTOFF_HZ, f64::from(MODEM_RATE_HZ), KAISER_BETA);
        let decim = PolyphaseDecimator::new(pre.taps(), m as usize);
        let channel = F32FirState::new(&channel);
        Ok(Self {
            audio,
            source_rate_hz,
            blanker: ImpulseBlanker::new(),
            nco_in: Nco::new(nco_step(source_rate_hz, source_center_hz)),
            decim: [decim.clone(), decim],
            channel: [channel.clone(), channel],
            nco_out: Nco::new(TAU * f64::from(RADE_CENTER_HZ) / f64::from(MODEM_RATE_HZ)),
            rx: RadeReceiver::new(),
            monitor,
            iq8: Vec::with_capacity(256),
            speech: Vec::with_capacity(2 * hl2_rade::SPEECH_BLOCK),
            out: Vec::with_capacity(2 * hl2_rade::SPEECH_BLOCK),
        })
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

impl Demodulator for RadeDemod {
    fn demod(&mut self, iq: &IqBlock, sink: &mut dyn AudioSink) -> Result<usize, DemodError> {
        self.iq8.clear();
        for &x in iq {
            let x = self.nco_in.step(self.blanker.process_sample(x));
            let [re, im] = &mut self.decim;
            if let (Some(re), Some(im)) = (re.push(x.re), im.push(x.im)) {
                let [ch_re, ch_im] = &mut self.channel;
                let z = Complex::new(ch_re.convolve(re), ch_im.convolve(im));
                // conj(z·e^(−jωt)) = conj(z)·e^(+jωt).
                self.iq8.push(self.nco_out.step(z).conj());
            }
        }
        if self.iq8.is_empty() {
            return Ok(0);
        }
        self.speech.clear();
        let events = self.rx.push(&self.iq8, &mut self.speech);
        if let Some(m) = &self.monitor
            && let Ok(mut log) = m.lock()
        {
            log.update(now_ms(), self.rx.status(), &events);
        }
        if self.speech.is_empty() {
            return Ok(0);
        }
        let gain = 32_768.0 * 10f32.powf(self.audio.gain_db / 20.0);
        self.out.clear();
        // `as` saturates.
        self.out
            .extend(self.speech.iter().map(|s| (s * gain) as i16));
        Ok(sink.write(&self.out)?)
    }

    fn audio_format(&self) -> AudioConfig {
        self.audio
    }

    fn set_gain_db(&mut self, gain_db: f32) {
        self.audio.gain_db = gain_db;
    }

    /// The modem follows the signal to its new place by itself, so a small
    /// correction mid-over costs a moment of speech at most.
    fn retune(&mut self, source_center_hz: f64, _bandwidth_hz: u32) -> Result<(), DemodError> {
        self.blanker.reset();
        self.nco_in
            .set_step(nco_step(self.source_rate_hz, source_center_hz));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::rade::RadeLog;
    use crate::receiver::sink::VecSink;
    use std::sync::{Arc, Mutex};

    const AUDIO: AudioConfig = AudioConfig {
        rate_hz: RADE_AUDIO_RATE_HZ,
        gain_db: 0.0,
    };

    /// The `hl2-rade` test over (K1ABC, 9.8 s), as the HL2 would deliver it:
    /// at `rate`, `carrier_hz` from the centre of its inverted baseband, 80 dB
    /// down, with a strong station 3 kHz up the band and a noise floor 25 dB
    /// below the signal (in 3 kHz). Without one the receiver would turn its
    /// gain up until it decoded the filters' leakage.
    fn on_air(rate: u32, carrier_hz: f64) -> IqBlock {
        let audio: Vec<f32> = include_bytes!("../../../../rade/tests/data/signal.i16")
            .chunks_exact(2)
            .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32_768.0)
            .collect();
        let m = (rate / MODEM_RATE_HZ) as usize;
        // Interpolate the real 8 kHz audio, keeping only its upper sideband.
        let taps = fir_taps(rate, 1_000, KAISER_BETA);
        let lp = F32Fir::lowpass_hz(taps, 1_000.0, f64::from(rate), KAISER_BETA);
        let (mut re, mut im) = (F32FirState::new(&lp), F32FirState::new(&lp));
        let mut down = Nco::new(TAU * 1_500.0 / f64::from(rate));
        let mut up = Nco::new(TAU * (carrier_hz - 1_500.0) / f64::from(rate));
        let mut other = Nco::new(TAU * (carrier_hz - 4_500.0) / f64::from(rate));
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut noise = move || {
            // Uniform is enough: the channel filter makes it Gaussian.
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let power = audio.iter().map(|v| v * v).sum::<f32>() / audio.len() as f32;
        // Uniform ±½ has variance 1/12, per component.
        let sigma = (power * 10f32.powf(-2.5) * rate as f32 / 3_000.0 * 6.0).sqrt();
        (0..audio.len() * m)
            .map(|n| {
                let x = if n % m == 0 {
                    audio[n / m] * m as f32
                } else {
                    0.0
                };
                let z = down.step(Complex::new(x, 0.0));
                let z = Complex::new(re.convolve(z.re), im.convolve(z.im));
                // z·e^(−jωt) with ω < 0 is above DC; conj puts USB at −f.
                let wanted = up.step(z).conj();
                let strong = other.step(Complex::new(1.0, 0.0)).conj();
                let floor = Complex::new(noise(), noise()) * sigma;
                (wanted + strong + floor).unscale(1e4)
            })
            .collect()
    }

    fn run(demod: &mut RadeDemod, iq: &[Complex<f32>]) -> Vec<i16> {
        let mut sink = VecSink::new();
        for b in iq.chunks(1_024) {
            demod.demod(&b.to_vec(), &mut sink).unwrap();
        }
        sink.samples().to_vec()
    }

    #[test]
    fn decodes_an_over_at_every_ddc_rate() {
        for (rate, carrier) in [
            (48_000, 0.0),
            (96_000, -14_000.0),
            (192_000, 31_000.0),
            (384_000, -120_000.0),
        ] {
            let monitor: RadeMonitor = Arc::new(Mutex::new(RadeLog::default()));
            let mut d = RadeDemod::new(rate, carrier, AUDIO, Some(monitor.clone())).unwrap();
            let pcm = run(&mut d, &on_air(rate, carrier));
            let secs = pcm.len() as f32 / RADE_AUDIO_RATE_HZ as f32;
            assert!((9.0..10.5).contains(&secs), "{rate} Hz: {secs} s of speech");
            let rms =
                (pcm.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / pcm.len() as f64).sqrt();
            assert!(
                (500.0..8_000.0).contains(&rms),
                "{rate} Hz: speech level {rms}"
            );
            let rows = monitor.lock().unwrap().drain();
            assert_eq!(rows.len(), 1, "{rate} Hz: {rows:?}");
            assert_eq!(rows[0].callsign.as_deref(), Some("K1ABC"), "{rate} Hz");
            assert!(
                rows[0].text.ends_with(" s, over"),
                "{rate} Hz: {}",
                rows[0].text
            );
            assert!(
                rows[0].offset_hz.abs() < 1.0,
                "{rate} Hz: {} Hz off",
                rows[0].offset_hz
            );
        }
    }

    /// The same signal on the lower sideband is not what V2 stations send.
    #[test]
    fn the_wrong_sideband_is_not_decoded() {
        let iq: IqBlock = on_air(48_000, 0.0).iter().map(|z| z.conj()).collect();
        let mut d = RadeDemod::new(48_000, 0.0, AUDIO, None).unwrap();
        assert!(run(&mut d, &iq).is_empty());
    }

    #[test]
    fn follows_a_retune_while_running() {
        let (rate, before, after) = (48_000, 0.0, 9_000.0);
        let (first, second) = (on_air(rate, before), on_air(rate, after));
        let half = first.len() / 2;
        let mut d = RadeDemod::new(rate, before, AUDIO, None).unwrap();
        let a = run(&mut d, &first[..half]).len();
        d.retune(after, 3_000).unwrap();
        d.set_gain_db(-100.0);
        let pcm = run(&mut d, &second[half..]);
        let secs = |n: usize| n as f32 / RADE_AUDIO_RATE_HZ as f32;
        assert!(secs(a) > 4.0, "{} s before", secs(a));
        assert!(secs(pcm.len()) > 3.5, "{} s after", secs(pcm.len()));
        assert!(pcm.iter().all(|s| s.abs() < 4), "gain applies at once");
    }

    #[test]
    fn rejects_rates_it_cannot_run_at() {
        let build = |src, rate_hz| {
            RadeDemod::new(
                src,
                0.0,
                AudioConfig {
                    rate_hz,
                    gain_db: 0.0,
                },
                None,
            )
            .is_ok()
        };
        assert!(build(48_000, 16_000));
        assert!(!build(48_000, 12_000));
        assert!(!build(44_100, 16_000));
        assert!(!build(16_000, 16_000));
    }
}
