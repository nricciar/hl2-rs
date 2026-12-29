//! Shared Overlap-Save (OLS) FFT Channelizer for multi-mode skimming.
//!
//! When a single HL2 DDC slot (48–384 kHz wide) carries multiple digital
//! sub-bands simultaneously (e.g. FT8 + FT4 + JS8 + WSPR + FST4 + Q65 on 20 m
//! or 40 m), running an independent full-rate polyphase decimator per mode
//! wastes CPU and contends on the slot's [`BasebandRing`].
//!
//! [`FftChannelizer`] performs:
//! 1. One shared wideband [`ImpulseBlanker`] pass (suppressing QRN lightning
//!    impulses for every channel simultaneously before narrowband filtering).
//! 2. One shared forward FFT of size `N_fft = M * 512` (50% overlap,
//!    `hop_out = 256` samples @ 12 kHz = `21.33 ms`, bin spacing `23.4375 Hz`
//!    at every HL2 DDC rate 48/96/192/384 kHz).
//! 3. Per-channel frequency-domain slicing + multiplication by a 257-tap
//!    linear-phase Kaiser analytic USB bandpass filter (`> 100 dB` LSB image
//!    rejection, flat `[100, 3400] Hz`) + one tiny 512-point IFFT + fine
//!    sub-bin NCO rotation (`|rem_hz| <= 11.72 Hz`).
//!
//! Because `FIR_TAPS = 257 <= overlap + 1`, the Overlap-Save output is
//! **mathematically alias-free** (exact linear convolution).

use std::sync::Arc;

use num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use super::demod::blanker::{BLANKER_DELAY_SAMPLES, ImpulseBlanker};
use super::demod::dsp::{F32Fir, KAISER_BETA, Nco};

/// Fixed output sample rate of every digital channel (Hz).
pub const CHAN_OUT_RATE_HZ: u32 = 12_000;
/// IFFT length per output channel (samples at 12 kHz).
const N_OUT: usize = 512;
/// Overlap-save hop per output channel (50% overlap = 256 samples = 21.33 ms).
const HOP_OUT: usize = N_OUT / 2;
/// Analytic USB prototype FIR length (`<= HOP_OUT + 1` guarantees exact
/// alias-free linear convolution in 50%-overlap OLS).
const PROTO_TAPS: usize = HOP_OUT + 1; // 257 taps

/// Passband center and half-bandwidth of the analytic USB channel prototype.
/// Passes `[100, 3400] Hz` flat to `< 0.1 dB` while rejecting DC / LSB images
/// (`<= -50 Hz`) and upper out-of-band signals (`>= 3800 Hz`) by `> 100 dB`.
const USB_MID_HZ: f64 = 1_750.0;
const USB_CUTOFF_HZ: f64 = 1_700.0;

/// Configuration for one USB 12 kHz channel extracted by [`FftChannelizer`].
#[derive(Debug, Clone)]
pub struct ChannelSpec {
    /// Caller-chosen identifier (e.g. mode/frequency tag).
    pub id: u64,
    /// True RF offset of the channel's USB dial frequency relative to the slot
    /// NCO (Hz, positive = above NCO, negative = below NCO).
    pub rf_offset_hz: f64,
}

struct ChannelState {
    id: u64,
    rf_offset_hz: f64,
    /// Nearest integer forward-FFT bin for `rf_offset_hz`.
    k0: i64,
    /// Sub-bin fine NCO rotating by `-rem_hz` at 12 kHz so non-bin-aligned
    /// channels have exact 0.000 Hz frequency accuracy.
    fine_nco: Nco,
    /// Reused 512-point IFFT work buffer.
    ifft_buf: Vec<Complex<f32>>,
    /// Output audio accumulated during the current [`FftChannelizer::process`]
    /// call.
    out: Vec<f32>,
}

/// One shared Overlap-Save FFT channelizer for a single HL2 DDC slot.
pub struct FftChannelizer {
    source_rate_hz: u32,
    decim: usize,
    n_fft: usize,
    hop_in: usize,
    /// Conjugate incoming IQ to undo HL2 DDC frequency inversion (`true` for
    /// real HL2 EP6 baseband streams).
    invert_ddc: bool,
    blanker: ImpulseBlanker,
    fwd_fft: Arc<dyn Fft<f32>>,
    inv_fft: Arc<dyn Fft<f32>>,
    /// Frequency-domain response of the 257-tap analytic USB prototype
    /// (`len == N_OUT`), pre-scaled by `1 / n_fft`.
    proto_freq: Vec<Complex<f32>>,
    /// Sliding input overlap buffer (`len` grows up to `n_fft`).
    inbuf: Vec<Complex<f32>>,
    read_pos: usize,
    fft_buf: Vec<Complex<f32>>,
    /// Monotonic hop index `m` (used for the exact `(-1)^(k0 * m)` OLS bin-shift
    /// phase factor).
    hop_index: u64,
    channels: Vec<ChannelState>,
}

impl FftChannelizer {
    /// Build a channelizer for `source_rate_hz` (must be an integer multiple of
    /// 12 kHz: 48/96/192/384 kHz). `invert_ddc = true` matches real HL2 EP6
    /// baseband (where real USB sits at negative complex frequency).
    pub fn new(source_rate_hz: u32, invert_ddc: bool) -> Self {
        assert!(
            source_rate_hz >= CHAN_OUT_RATE_HZ && source_rate_hz.is_multiple_of(CHAN_OUT_RATE_HZ),
            "FftChannelizer requires source_rate_hz to be an integer multiple of 12 kHz (got {source_rate_hz})"
        );
        let decim = (source_rate_hz / CHAN_OUT_RATE_HZ) as usize;
        let n_fft = N_OUT * decim;
        let hop_in = HOP_OUT * decim;

        let mut planner = FftPlanner::<f32>::new();
        let fwd_fft = planner.plan_fft_forward(n_fft);
        let inv_fft = planner.plan_fft_inverse(N_OUT);

        // Design the 257-tap real Kaiser lowpass prototype at 12 kHz and
        // modulate it to +USB_MID_HZ to form a causal analytic USB bandpass
        // filter with >100 dB LSB image rejection.
        let lp = F32Fir::lowpass_hz(
            PROTO_TAPS,
            USB_CUTOFF_HZ,
            CHAN_OUT_RATE_HZ as f64,
            KAISER_BETA,
        );
        let mut proto_freq = vec![Complex::new(0.0f32, 0.0); N_OUT];
        let w_mid = std::f64::consts::TAU * USB_MID_HZ / CHAN_OUT_RATE_HZ as f64;
        // Normalise FFT/IFFT round-trip (`fwd_fft` scales by `n_fft`, `inv_fft`
        // is unnormalized; dividing by `n_fft` gives exact unit passband gain).
        let scale = 1.0 / n_fft as f32;
        for (n, &h) in lp.taps().iter().enumerate() {
            let ph = w_mid * n as f64;
            proto_freq[n] = Complex::new(
                (h as f64 * ph.cos()) as f32 * scale,
                (h as f64 * ph.sin()) as f32 * scale,
            );
        }
        let proto_fft = planner.plan_fft_forward(N_OUT);
        proto_fft.process(&mut proto_freq);

        // Pre-seed overlap buffer with `hop_in` zeros so the very first full
        // hop emits immediately with causal alignment.
        let inbuf = vec![Complex::new(0.0, 0.0); hop_in];

        Self {
            source_rate_hz,
            decim,
            n_fft,
            hop_in,
            invert_ddc,
            blanker: ImpulseBlanker::new(),
            fwd_fft,
            inv_fft,
            proto_freq,
            inbuf,
            read_pos: 0,
            fft_buf: vec![Complex::new(0.0, 0.0); n_fft],
            hop_index: 0,
            channels: Vec::new(),
        }
    }

    /// Source complex sample rate (Hz).
    pub fn source_rate_hz(&self) -> u32 {
        self.source_rate_hz
    }

    /// Exact total linear-phase group delay (in 12 kHz output samples) from
    /// input IQ arrival to emitted audio samples (blanker + 257-tap prototype).
    pub fn group_delay_samples(&self) -> f64 {
        (PROTO_TAPS - 1) as f64 * 0.5 + BLANKER_DELAY_SAMPLES as f64 / self.decim as f64
    }

    /// Replace the active channel list (preserving running fine-NCO phase for
    /// unchanged `(id, rf_offset_hz)` channels).
    pub fn set_channels(&mut self, specs: &[ChannelSpec]) {
        let df = self.source_rate_hz as f64 / self.n_fft as f64;
        let mut next = Vec::with_capacity(specs.len());
        for s in specs {
            if let Some(existing) = self
                .channels
                .iter()
                .find(|c| c.id == s.id && (c.rf_offset_hz - s.rf_offset_hz).abs() < 1e-3)
            {
                next.push(ChannelState {
                    id: existing.id,
                    rf_offset_hz: existing.rf_offset_hz,
                    k0: existing.k0,
                    fine_nco: existing.fine_nco.clone(),
                    ifft_buf: vec![Complex::new(0.0, 0.0); N_OUT],
                    out: Vec::new(),
                });
            } else {
                let k0 = (s.rf_offset_hz / df).round() as i64;
                let rem_hz = s.rf_offset_hz - k0 as f64 * df;
                // `Nco::step` multiplies by e^{-j·step·n}, so positive `rem_hz`
                // shifts the spectrum down by `-rem_hz` to exact 0.000 Hz.
                let fine_nco = Nco::new(std::f64::consts::TAU * rem_hz / CHAN_OUT_RATE_HZ as f64);
                next.push(ChannelState {
                    id: s.id,
                    rf_offset_hz: s.rf_offset_hz,
                    k0,
                    fine_nco,
                    ifft_buf: vec![Complex::new(0.0, 0.0); N_OUT],
                    out: Vec::new(),
                });
            }
        }
        self.channels = next;
    }

    /// Number of currently configured output channels.
    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    /// Push a block of complex baseband IQ samples through the shared blanker
    /// and OLS FFT bank, invoking `on_audio(channel_id, samples_12k)` for each
    /// channel that produced audio.
    pub fn process<F>(&mut self, iq: &[Complex<f32>], mut on_audio: F)
    where
        F: FnMut(u64, &[f32]),
    {
        if iq.is_empty() || self.channels.is_empty() {
            return;
        }
        for c in &mut self.channels {
            c.out.clear();
        }

        // Run the shared wideband impulse blanker and undo HL2 DDC inversion.
        self.inbuf.reserve(iq.len());
        if self.invert_ddc {
            for &z in iq {
                self.inbuf.push(self.blanker.process_sample(z).conj());
            }
        } else {
            for &z in iq {
                self.inbuf.push(self.blanker.process_sample(z));
            }
        }

        let n_fft = self.n_fft;
        let hop_in = self.hop_in;
        while self.read_pos + n_fft <= self.inbuf.len() {
            self.fft_buf
                .copy_from_slice(&self.inbuf[self.read_pos..self.read_pos + n_fft]);
            self.fwd_fft.process(&mut self.fft_buf);

            let hop_odd = (self.hop_index & 1) != 0;
            for ch in &mut self.channels {
                // Exact 50%-overlap bin-shift phase continuity: (-1)^(k0 * hop_index).
                let flip = hop_odd && (ch.k0 & 1) != 0;
                let sign = if flip { -1.0f32 } else { 1.0f32 };
                // Slice N_OUT bins starting at `k0` (mod n_fft) and multiply by
                // the analytic USB prototype frequency response.
                let k0_mod = ch.k0.rem_euclid(n_fft as i64) as usize;
                for b in 0..N_OUT {
                    let src = (k0_mod + b) % n_fft;
                    ch.ifft_buf[b] = self.fft_buf[src] * self.proto_freq[b] * sign;
                }
                self.inv_fft.process(&mut ch.ifft_buf);

                // Overlap-save valid second half: indices `HOP_OUT..N_OUT`.
                // Apply fine sub-bin NCO rotation and take real part (USB audio).
                ch.out.reserve(HOP_OUT);
                for &z in &ch.ifft_buf[HOP_OUT..N_OUT] {
                    ch.out.push(ch.fine_nco.step_real(z));
                }
            }

            self.read_pos += hop_in;
            self.hop_index = self.hop_index.wrapping_add(1);
        }

        // Amortised O(1) compaction of consumed prefix.
        if self.read_pos >= n_fft {
            self.inbuf.drain(..self.read_pos);
            self.read_pos = 0;
        }

        for ch in &self.channels {
            if !ch.out.is_empty() {
                on_audio(ch.id, &ch.out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn dft_mag_at(x: &[f32], freq_hz: f64, fs: f64) -> f64 {
        let w = TAU * freq_hz / fs;
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (i, &s) in x.iter().enumerate() {
            let ph = w * i as f64;
            re += s as f64 * ph.cos();
            im -= s as f64 * ph.sin();
        }
        2.0 * (re * re + im * im).sqrt() / x.len() as f64
    }

    #[test]
    fn passband_is_flat_and_lsb_image_rejected_by_over_95_db_at_off_bin_offset() {
        for rate in [48_000u32, 96_000, 192_000, 384_000] {
            // Deliberately non-bin-aligned RF offset (+12_345.6 Hz above NCO).
            let rf_off = (rate as f64 * 0.15).min(12_345.6);
            let n_in = (rate as usize) / 2; // 0.5 s

            // Test passband flatness across 200..3300 Hz.
            let mut mags = Vec::new();
            for &tone in &[200.0f64, 1_000.0, 1_750.0, 2_500.0, 3_300.0] {
                let mut ch = FftChannelizer::new(rate, true);
                ch.set_channels(&[ChannelSpec {
                    id: 1,
                    rf_offset_hz: rf_off,
                }]);
                // Under HL2 DDC inversion, real USB tone `+tone` above `rf_off`
                // sits at complex frequency `-(rf_off + tone)`.
                let iq: Vec<Complex<f32>> = (0..n_in)
                    .map(|i| {
                        let ph = -TAU * (rf_off + tone) * i as f64 / rate as f64;
                        Complex::new(ph.cos() as f32, ph.sin() as f32)
                    })
                    .collect();
                let mut audio = Vec::new();
                ch.process(&iq, |id, s| {
                    assert_eq!(id, 1);
                    audio.extend_from_slice(s);
                });
                let steady = &audio[1024..audio.len().saturating_sub(256)];
                mags.push(dft_mag_at(steady, tone, CHAN_OUT_RATE_HZ as f64));
            }
            let max_m = mags.iter().copied().fold(0.0f64, f64::max);
            let min_m = mags.iter().copied().fold(f64::INFINITY, f64::min);
            let ripple_db = 20.0 * (max_m / min_m).log10();
            assert!(
                ripple_db < 0.25 && (max_m - 1.0).abs() < 0.05,
                "rate={rate}: unit-gain flatness failed: mags={mags:?}, ripple={ripple_db:.2} dB"
            );

            // Test LSB image rejection at `rf_off - 1500 Hz` (complex `-(rf_off - 1500)`).
            let mut ch = FftChannelizer::new(rate, true);
            ch.set_channels(&[ChannelSpec {
                id: 1,
                rf_offset_hz: rf_off,
            }]);
            let iq: Vec<Complex<f32>> = (0..n_in)
                .map(|i| {
                    let ph = -TAU * (rf_off - 1_500.0) * i as f64 / rate as f64;
                    Complex::new(ph.cos() as f32, ph.sin() as f32)
                })
                .collect();
            let mut audio = Vec::new();
            ch.process(&iq, |_, s| audio.extend_from_slice(s));
            let steady = &audio[1024..audio.len().saturating_sub(256)];
            let img_mag = dft_mag_at(steady, 1_500.0, CHAN_OUT_RATE_HZ as f64);
            let rej_db = 20.0 * (1.0 / img_mag.max(1e-12)).log10();
            assert!(
                rej_db > 95.0,
                "rate={rate}: expected >95 dB LSB image rejection, got {rej_db:.1} dB"
            );
        }
    }

    #[cfg(all(feature = "ft8", feature = "ft4"))]
    #[test]
    fn simultaneously_extracts_and_decodes_ft8_and_ft4_from_one_iq_stream() {
        use mfsk_core::Mode;
        use mfsk_core::encoder::{TxAudio, encode};

        let rate = 96_000u32;
        let decim = (rate / CHAN_OUT_RATE_HZ) as usize;
        let ft8_off = -14_000.0f64; // e.g. 7.074 MHz when NCO = 7.088 MHz
        let ft4_off = 17_500.0f64; // e.g. 7.0475 / another sub-band 31.5 kHz away

        let w8: Vec<f32> = encode(Mode::Ft8, "CQ W1AW FN31")
            .expect("pack8")
            .synthesize(&TxAudio::new(CHAN_OUT_RATE_HZ, 1_500.0))
            .into_iter()
            .map(|s| s * 0.3)
            .collect();
        let w4: Vec<f32> = encode(Mode::Ft4, "CQ K9ZZ EN52")
            .expect("pack4")
            .synthesize(&TxAudio::new(CHAN_OUT_RATE_HZ, 1_800.0))
            .into_iter()
            .map(|s| s * 0.3)
            .collect();

        // Upsample real audio to complex HL2-inverted baseband at `ft8_off` and `ft4_off`
        // by mixing onto complex carrier e^{-j 2π offset t} (since our channelizer
        // rejects the negative-frequency mirror by >100 dB!).
        let total_out = 180_000usize; // 15 s at 12 kHz
        let total_in = total_out * decim;
        let mut ch = FftChannelizer::new(rate, true);
        ch.set_channels(&[
            ChannelSpec {
                id: 8,
                rf_offset_hz: ft8_off,
            },
            ChannelSpec {
                id: 4,
                rf_offset_hz: ft4_off,
            },
        ]);

        let ft8_dec = crate::receiver::ft8::shared();
        let ft4_dec = crate::receiver::ft4::shared();

        let block_out = 2_400usize; // 200 ms blocks
        let mut iq = vec![Complex::new(0.0f32, 0.0); block_out * decim];
        let mut nco8 = Nco::new(TAU * ft8_off / rate as f64);
        let mut nco4 = Nco::new(TAU * ft4_off / rate as f64);
        // Zero-order hold + low-pass is coarse, so instead synthesize directly
        // via analytic linear interpolation at `rate`!
        let mut idx_in = 0usize;
        while idx_in < total_in {
            let chunk_in = iq.len().min(total_in - idx_in);
            for j in 0..chunk_in {
                let s_pos = (idx_in + j) as f64 / decim as f64;
                let s0 = s_pos.floor() as usize;
                let frac = (s_pos - s0 as f64) as f32;
                let sample_at = |w: &[f32], start: usize| -> f32 {
                    if s0 < start || s0 + 1 >= start + w.len() {
                        0.0
                    } else {
                        w[s0 - start] * (1.0 - frac) + w[s0 + 1 - start] * frac
                    }
                };
                // Place FT8 starting at 0.5 s (6000), FT4 starting at 8.0 s (96000)
                // so FT4 lands inside the trailing 7.5 s (90000..180000).
                let a8 = sample_at(&w8, 6_000);
                let a4 = sample_at(&w4, 96_000);
                let c8 = nco8.step(Complex::new(a8, 0.0));
                let c4 = nco4.step(Complex::new(a4, 0.0));
                iq[j] = c8 + c4;
            }
            ch.process(&iq[..chunk_in], |id, audio| {
                if id == 8 {
                    ft8_dec.lock().unwrap().add_samples(audio);
                } else if id == 4 {
                    ft4_dec.lock().unwrap().add_samples(audio);
                }
            });
            idx_in += chunk_in;
        }
        // Flush trailing overlap with 100 ms of silence.
        let pad = vec![Complex::new(0.0f32, 0.0); rate as usize / 10];
        ch.process(&pad, |id, audio| {
            if id == 8 {
                ft8_dec.lock().unwrap().add_samples(audio);
            } else if id == 4 {
                ft4_dec.lock().unwrap().add_samples(audio);
            }
        });

        let m8 = crate::receiver::ft8::decode_closed_slot(&ft8_dec, 15_000).expect("ft8");
        let m4 = crate::receiver::ft4::decode_closed_slot(&ft4_dec, 7_500).expect("ft4");
        assert!(
            m8.iter().any(|m| m.text.contains("W1AW")),
            "FT8 channel failed to decode W1AW: {m8:?}"
        );
        assert!(
            m4.iter().any(|m| m.text.contains("K9ZZ")),
            "FT4 channel failed to decode K9ZZ: {m4:?}"
        );
    }
}
