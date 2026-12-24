//! Wall-clock-aligned FT8 decode.
//!
//! FT8 is a 15-second-slot mode: a WSJT-family 8-GFSK symbol stream, 79
//! symbols per slot (~160 ms each), occupying ~1.4-2.9 kHz of the USB SSB
//! audio passband. `mfsk-core` 0.9.1 does a **batch** decode of a fixed
//! 180 000-sample (15 s at 12 kHz) `i16` window — there is no streaming
//! `add_sample` API.
//!
//! This module bridges that batch model to the live HL2 receive loop:
//!
//! 1. The virtual-receiver demod (in `hl2-api`, in FT8 mode) is a USB
//!    [`super::demod::SsbDemodulator`] at 12 kHz output, with an
//!    [`Ft8Tap`] attached. The demod feeds the tap the raw pre-AGC
//!    decimated `f32` audio inline ([`Ft8Tap`'s `RawSampleTap::append`]);
//!    independently it emits the AGC'd `i16` to the `CH_AUDIO` sink — the
//!    operator hears the same audio that is being decoded.
//! 2. A tokio task in `hl2-api` polls the wall-clock on a 1 s tick. On each
//!    tick it computes the most-recently-closed 15 s slot boundary
//!    (`now_ms / 15_000 × 15_000`) and, if that slot has not already been
//!    decoded, calls [`decode_closed_slot`]: lock the shared buffer, clone
//!    out the trailing 180 000-sample window (15 s at 12 kHz), release the
//!    lock, then run the `mfsk-core` batch decode (1-3 s CPU) off-lock on
//!    the tokio task — so the demod hot loop only ever pays a short
//!    critical section to append samples.
//! 3. If the decode produces >= 1 CRC-passing row, the API task broadcasts
//!    an `hl2_common::Ft8Log` to every connected client.
//!
//! Concurrency: one writer thread (the demod)'s [`Ft8Tap`] and one reader
//! (the tokio decode task) share a single `Arc<Mutex<Ft8Decoder>>`. The
//! writer's critical section is a bounded `Vec` copy + cap trim (never a
//! decode); the reader snapshots the trailing window under the same lock
//! and decodes off-lock. A slot is decodable only *after* its wall-clock
//! boundary, so a decode that finishes in 1-3 s always lands in the
//! *current* 15 s slot — no cross-slot starvation.

use std::sync::{Arc, Mutex};

use mfsk_core::engine::protocol::ProtocolId;
use mfsk_core::ft8::Ft8;
use mfsk_core::msg::ap::ApHint;
use mfsk_core::msg::decode_request::DecodeRequest;

use hl2_common::{DecodedMessage, SpotFields, SpotStation};

use super::demod::RawSampleTap;

// ────────────────────────────────────────────────────────────────────────────
// Constants

/// Fixed FT8 slot duration (ms): the WSJT family's 15-second transmit
/// window. A signal runs from ~0.5 s into a slot to ~14.5 s into it; the
/// slot boundary (a clean multiple of 15 000) is the canonical decode
/// anchor (and the `slot_ms` [`Ft8Message`] is stamped with).
pub const FT8_SLOT_MS: u64 = 15_000;

/// Number of 12 kHz samples in one full 15 s FT8 slot (180 000). This is
/// the fixed input window `mfsk-core`'s FT8 decoder expects.
pub const FT8_SLOT_WINDOW_SAMPLES: usize = 180_000;

/// 12 kHz — the `mfsk-core` FT8 decoder's fixed input rate (`NSPS = 1920`
/// samples per 160 ms symbol). The HL2's demod must therefore emit audio at
/// 12 kHz when the virtual receiver is in FT8 mode. Kept here so the API
/// layer pulls the same constant.
pub const FT8_SAMPLE_RATE_HZ: u32 = 12_000;

/// Rolling-buffer cap (samples): 20 s at 12 kHz — one full 15 s slot of
/// decode margin plus 5 s of headroom before the slot boundary crosses.
/// `add_samples` trims the front past this cap (drop-oldest semantics —
/// matching `BasebandRing` / `BufSink` in this codebase).
const FT8_BUFFER_CAP: usize = 20 * 12_000;

/// Operator-known FT8 frequencies (Hz) across the amateur bands, used by
/// the auto-decoder to pick which in-window target frequencies to attach a
/// FT8 pipeline to. The table is static and band-agnostic — the API
/// layer intersects it with the slot's current NCO (± EP6 half-span) to
/// figure out which are reachable from that NCO. Adding a new known
/// frequency is a one-line change here.
pub const KNOWN_FREQS: &[u32] = &[
    1_810_000,   // 160 m (North America)
    3_573_000,   // 80 m
    7_074_000,   // 40 m (IARU-1 / US)
    10_136_000,  // 30 m
    14_074_000,  // 20 m
    18_100_000,  // 17 m
    21_074_000,  // 15 m
    24_916_000,  // 12 m
    28_074_000,  // 10 m
    50_313_000,  // 6 m
    53_313_000,  // 6 m (upper)
    144_145_000, // 2 m
    431_075_000, // 70 cm
];

// ────────────────────────────────────────────────────────────────────────────
// Decoded message

/// One decoded FT8 message, as produced by the slot decode.
///
/// `text` is the resolved 77-bit WSJT payload (e.g. `"CQ DE W1AW"`).
/// `freq_hz` is the decoded tone-0 offset in the audio passband — the same
/// number WSJT-X shows in its "freq" column (Hz). `dt_sec` is the
/// signal-start offset relative to the slot anchor, in signed seconds
/// (`+` = late). `snr_db` is the estimated SNR (WSJT-X 2.5 kHz reference
/// bandwidth convention). `slot_ms` is the 15-second wall-clock bucket
/// (a multiple of 15 000) this decode belongs to — the anchor the UI log
/// groups by.
#[derive(Debug, Clone, PartialEq)]
pub struct Ft8Message {
    pub text: String,
    pub freq_hz: f32,
    pub dt_sec: f32,
    pub snr_db: f32,
    pub slot_ms: u64,
}

impl DecodedMessage for Ft8Message {
    fn freq_hz(&self) -> f32 {
        self.freq_hz
    }
    fn dt_sec(&self) -> f32 {
        self.dt_sec
    }
    fn snr_db(&self) -> f32 {
        self.snr_db
    }
    fn slot_ms(&self) -> u64 {
        self.slot_ms
    }
    fn mode(&self) -> &'static str {
        "FT8"
    }
    fn display(&self) -> &str {
        &self.text
    }
    fn spot_fields(&self, st: &SpotStation) -> Option<SpotFields> {
        super::spot::wsjt_spot_fields(&self.text, st)
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Decoder (accumulator + decode)

/// Tunable search-range / detector parameters for one decode window.
#[derive(Debug, Clone, Copy)]
struct DecodeParams {
    /// Lower bound of the tone-0 search range (Hz), in the audio passband.
    freq_min: f32,
    /// Upper bound of the tone-0 search range (Hz).
    freq_max: f32,
    /// Minimum normalised sync score to accept a candidate.
    sync_min: f32,
    /// Maximum sync candidates to attempt full FEC decode on.
    ///
    /// A valid FT8 signal typically produces 1–3 strong sync candidates
    /// (the true tone-0 and any images). 20 is generous: it catches a
    /// signal with up to 5× the expected candidates while keeping the
    /// worst-case decode latency ≈ 20 full FEC attempts. Reducing from the
    /// original 200 cuts the upper bound on the expensive path by 10×
    /// without affecting single-signal decode.
    max_cand: usize,
}

impl Default for DecodeParams {
    fn default() -> Self {
        Self {
            freq_min: 100.0,
            freq_max: 3_400.0,
            sync_min: 1.0,
            max_cand: 200,
        }
    }
}

/// The FT8 slot decoder.
///
/// Accumulates raw decimated `f32` audio at 12 kHz in a bounded rolling
/// window (arrival order, oldest first, capped at 20 s) and, on demand,
/// slices the trailing 15 s and decodes it with `mfsk-core`.
///
/// Not itself thread-safe — share it behind a [`Mutex`] (see
/// [`Ft8Tap`] and [`shared`]). The critical sections are short (a copy into
/// / out of a bounded `Vec`) so the demod hot path never stalls on a decode.
#[derive(Debug)]
pub struct Ft8Decoder {
    ring: super::audio_scale::SlotClockRing,
    /// The most-recent 15 s slot anchor (a multiple of 15 000) already
    /// decoded. 0 means "never decoded". Prevents double-decoding the same
    /// slot (a duplicate boundary tick, a retry).
    last_decoded_slot: u64,
    params: DecodeParams,
    /// Optional A-Priori callsign/QSO hint passed to `mfsk-core` (+1–3 dB
    /// sensitivity for the hinted station/exchange).
    ap_hint: Option<ApHint>,
}

impl Ft8Decoder {
    /// Build an empty decoder over 12 kHz raw `f32` audio (the demod's
    /// pre-AGC output). The slot window is [`FT8_SLOT_WINDOW_SAMPLES`]
    /// samples (15 s), decodable once a full slot has been buffered.
    pub fn new() -> Self {
        Self {
            ring: super::audio_scale::SlotClockRing::new(FT8_BUFFER_CAP, FT8_SAMPLE_RATE_HZ),
            last_decoded_slot: 0,
            params: DecodeParams::default(),
            ap_hint: None,
        }
    }

    /// Configure upstream demodulator + blanker group delay (in 12 kHz output
    /// samples) for exact UTC slot alignment.
    pub fn set_group_delay_samples(&mut self, delay_samples: f64) {
        self.ring.set_group_delay_samples(delay_samples);
    }

    /// Install or clear an optional A-Priori (`ApHint`) hint for subsequent
    /// slot decodes.
    pub fn set_ap_hint(&mut self, hint: Option<ApHint>) {
        self.ap_hint = hint;
    }

    /// Number of samples currently buffered. For diagnostics / tests.
    pub fn buffered_samples(&self) -> usize {
        self.ring.len()
    }

    /// The trailing `n` samples (a copy), or fewer if the buffer is short.
    pub fn buf_trailing(&self, n: usize) -> Vec<f32> {
        self.ring.trailing(n)
    }

    /// Append a block of raw decimated `f32` audio (the demod's pre-AGC
    /// output), in arrival order. A `Vec` copy + cap trim. Never blocks on
    /// a decode.
    pub fn add_samples(&mut self, samples: &[f32]) {
        self.ring.push(samples);
    }

    /// Snapshot the UTC-aligned [`FT8_SLOT_WINDOW_SAMPLES`] samples ending at
    /// `slot_ms` (falling back to the trailing window for offline/synthetic
    /// callers) and mark `slot_ms` as decoded.
    fn snapshot_for_slot(
        &mut self,
        slot_ms: u64,
    ) -> Option<(Vec<f32>, DecodeParams, Option<ApHint>)> {
        if self.last_decoded_slot == slot_ms {
            return None;
        }
        let window = self.ring.snapshot_slot(slot_ms, FT8_SLOT_WINDOW_SAMPLES)?;
        self.last_decoded_slot = slot_ms;
        Some((window, self.params, self.ap_hint.clone()))
    }
}

impl Default for Ft8Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Shared handle to a [`Ft8Decoder`] behind a [`Mutex`] — the type both the
/// demod tap and the tokio decode task hold.
pub type SharedDecoder = Arc<Mutex<Ft8Decoder>>;

/// Build the shared [`Arc<Mutex<Ft8Decoder>>`] both halves of the pipeline
/// hold: the demod thread (via [`Ft8Tap`]) appends, the tokio task decodes
/// via [`decode_closed_slot`].
pub fn shared() -> SharedDecoder {
    Arc::new(Mutex::new(Ft8Decoder::new()))
}

// ────────────────────────────────────────────────────────────────────────────
// Demod-thread tap

/// The demod-thread half of the FT8 pipeline: adapts a
/// [`SharedDecoder`] to the [`RawSampleTap`] trait the
/// [`super::demod::SsbDemodulator`] calls while demodulating. `append` is
/// a short critical section (a bounded `Vec` copy + cap trim) and never
/// runs a decode.
///
/// `Send + Sync` (it only holds an `Arc<Mutex<_>>`), so it boxes cleanly
/// into the demod's `Option<Box<dyn RawSampleTap>>`.
#[derive(Debug, Clone)]
pub struct Ft8Tap {
    inner: SharedDecoder,
}

impl Ft8Tap {
    /// Wrap an existing [`SharedDecoder`] so the demod and a decode task
    /// share the same buffer.
    pub fn from_shared(inner: SharedDecoder) -> Self {
        Self { inner }
    }

    /// A clone of the shared decoder, for the tokio decode task to hand to
    /// [`decode_closed_slot`].
    pub fn shared(&self) -> SharedDecoder {
        self.inner.clone()
    }
}

impl Default for Ft8Tap {
    fn default() -> Self {
        Self { inner: shared() }
    }
}

impl RawSampleTap for Ft8Tap {
    fn append(&self, samples: &[f32]) {
        let mut g = self.inner.lock().expect("Ft8Decoder poisoned");
        g.add_samples(samples);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Decode

/// Compute the most-recently-closed FT8 slot boundary (a multiple of
/// [`FT8_SLOT_MS`]) for a wall-clock instant in ms — the slot whose window
/// is now fully in the past.
pub fn closed_slot_for(now_ms: u64) -> u64 {
    (now_ms / FT8_SLOT_MS) * FT8_SLOT_MS
}

/// Decode the trailing 15 s window of `decoder` for `slot_ms`, returning
/// the CRC-passing rows (empty if the slot was already decoded, the buffer
/// is short, or no message decoded). A `slot_ms` not a multiple of
/// [`FT8_SLOT_MS`] is a caller bug -> `Err`.
///
/// The `mfsk-core` decode (1-3 s CPU) runs *off* the buffer lock: the
/// trailing window is cloned out under the lock, the lock is released, and
/// the decode proceeds on the caller's thread (the tokio decode task — never
/// the demod hot loop).
pub fn decode_closed_slot(
    decoder: &SharedDecoder,
    slot_ms: u64,
) -> Result<Vec<Ft8Message>, Box<dyn std::error::Error + Send + Sync>> {
    if slot_ms % FT8_SLOT_MS != 0 {
        return Err(format!("slot_ms={slot_ms} is not a multiple of {FT8_SLOT_MS}").into());
    }
    // Benign cases (the slot was already decoded, or the buffer is still
    // short of a full 15 s window) yield empty rows, not an error — the
    // decode task just skips the broadcast.
    let (window, params, ap_hint) = {
        let mut g = decoder.lock().expect("Ft8Decoder poisoned");
        match g.snapshot_for_slot(slot_ms) {
            Some(wp) => wp,
            None => return Ok(Vec::new()),
        }
    };
    decode_window(&window, slot_ms, &params, ap_hint.as_ref())
}

/// Run the `mfsk-core` FT8 batch decode on one trailing 15 s window and
/// return the decoded rows (empty if the window held silence / no
/// CRC-passing hit). Free function so the decode can run off the decoder
/// lock — see [`decode_closed_slot`].
fn decode_window(
    window: &[f32],
    slot_ms: u64,
    params: &DecodeParams,
    ap_hint: Option<&ApHint>,
) -> Result<Vec<Ft8Message>, Box<dyn std::error::Error + Send + Sync>> {
    // `f32` (natural [-1, +1] units, the demod's pre-AGC output) -> `i16`
    // full-scale. The decoder estimates SNR from the *relative* amplitudes
    // of the 8-GFSK tones; a uniform full-scale clamp is exactly the
    // normalisation it expects, and the AGC's per-block RMS retargeting (a
    // cosmetic normalisation for human listening) would only perturb the
    // SNR a digital decoder should see.
    //
    // Before the `f32` -> `i16` conversion, rescale the window's absolute
    // peak to [`super::audio_scale::PEAK_TARGET`] (≈ −1.4 dBFS — "green,
    // just under red", the level the reference decoders were tuned
    // against). The EP6 baseband is typically ~10×-100× quieter than that
    // level, and mfsk-core's absolute-threshold gates and headroom
    // assumptions are calibrated for inputs near it. See
    // [`super::audio_scale`] for the rationale; the one pass over the
    // window is a tiny fraction of the decode cost that follows.
    let mut window = window.to_vec();
    let gain = crate::receiver::audio_scale::robust_normalize(&mut window);
    if std::env::var_os("HL2_DEBUG").is_some() {
        let db = if gain > 0.0 && gain.is_finite() {
            20.0 * gain.log10()
        } else {
            0.0
        };
        eprintln!(
            "[aud] ft8 slot={slot_ms} robustnorm={db:+.1} dB (p98→{:.3}, pre-AGC into decoder)",
            crate::receiver::audio_scale::ROBUST_P98_TARGET
        );
    }
    let samples: Vec<i16> = window
        .iter()
        .map(|v| (v.clamp(-1.0, 1.0) * 32_767.0) as i16)
        .collect();

    let mut req = DecodeRequest::<Ft8>::new(
        &samples,
        params.freq_min,
        params.freq_max,
        params.sync_min,
        params.max_cand,
    )
    .sic_early();
    if let Some(ap) = ap_hint {
        req = req.ap_hint(ap);
    }
    let out = req.decode();
    let mut msgs = Vec::with_capacity(out.results.len());
    for r in &out.results {
        if let Some(d) = r.to_decoded(ProtocolId::Ft8, None) {
            msgs.push(Ft8Message {
                text: d.text,
                freq_hz: d.freq_hz,
                dt_sec: d.dt_sec,
                snr_db: d.snr_db,
                slot_ms,
            });
        }
    }
    Ok(msgs)
}

// ────────────────────────────────────────────────────────────────────────────
// Tests

#[cfg(test)]
mod tests {
    use super::*;

    fn silence(n: usize) -> Vec<f32> {
        vec![0.0; n]
    }

    #[test]
    fn window_caps_at_20s() {
        let mut d = Ft8Decoder::new();
        d.add_samples(&silence(25 * 12_000)); // 25 s — over the 20 s cap
        assert_eq!(d.buffered_samples(), 20 * 12_000);
    }

    #[test]
    fn append_is_the_tap() {
        let d = shared();
        let tap = Ft8Tap::from_shared(d.clone());
        tap.append(&[0.1, -0.2, 0.3, -0.4, 0.5, -0.6]);
        tap.append(&[1.0]);
        let got = d.lock().unwrap().buf_trailing(16);
        assert_eq!(got, vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 1.0]);
    }

    /// A silence slot at 12 kHz should decode cleanly (0 rows) and exercise
    /// the `mfsk-core` path without panicking.
    #[test]
    fn silence_slot_roundtrip() {
        let d = shared();
        d.lock()
            .unwrap()
            .add_samples(&silence(FT8_SLOT_WINDOW_SAMPLES));
        let msgs = decode_closed_slot(&d, 45_000).unwrap();
        assert!(msgs.is_empty(), "silence should yield no rows");
    }

    #[test]
    fn non_multiple_of_slot_errors() {
        let d = shared();
        d.lock()
            .unwrap()
            .add_samples(&silence(FT8_SLOT_WINDOW_SAMPLES));
        assert!(decode_closed_slot(&d, 17_500).is_err());
    }

    /// Double-decoding the same slot is benign (returns empty, not an
    /// error) — a duplicate boundary tick or a retry on the tokio task must
    /// not surface as a failure.
    #[test]
    fn decode_same_slot_twice_is_benign() {
        let d = shared();
        d.lock()
            .unwrap()
            .add_samples(&silence(FT8_SLOT_WINDOW_SAMPLES));
        assert!(decode_closed_slot(&d, 30_000).unwrap().is_empty());
        assert!(decode_closed_slot(&d, 30_000).unwrap().is_empty());
    }

    /// A synthetic FT8-like burst: a full-slot 2.4 kHz sine. Exercises the
    /// `mfsk-core` decode path end-to-end (a bare sine will not decode to a
    /// real message — that is the live-radio test's job).
    #[test]
    fn tone_burst_roundtrip() {
        let d = shared();
        let n = FT8_SLOT_WINDOW_SAMPLES;
        let mut sig = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / 12_000.0;
            sig.push((2.0 * std::f32::consts::PI * 2_400.0 * t).sin() * 0.3);
        }
        d.lock().unwrap().add_samples(&sig);
        let _ = decode_closed_slot(&d, 45_000).unwrap();
    }

    /// A real self-synthesised FT8 signal (mfsk-core's own TX chain —
    /// `pack77` -> `message_to_tones` -> `tones_to_f32`) placed at the 0.5 s
    /// TX offset inside a 15 s slot must decode back to the original 77-bit
    /// message through our `decode_window` path.
    #[test]
    fn self_synthesised_ft8_decodes() {
        use mfsk_core::ft8::wave_gen::{message_to_tones, tones_to_f32};
        use mfsk_core::msg::wsjt77::pack77;

        let m77 = pack77("CQ", "K1ABC", "FN42").expect("pack77");
        let tone = message_to_tones(&m77);
        let pcm = tones_to_f32(&tone, 1_500.0, 0.5); // f32, peak 0.5

        let mut window = vec![0f32; FT8_SLOT_WINDOW_SAMPLES];
        // 0.5 s TX offset => 6 000 samples at 12 kHz. Same convention
        // mfsk-core's own decode tests use.
        let off = 6_000usize;
        let len = pcm.len().min(window.len() - off);
        window[off..off + len].copy_from_slice(&pcm[..len]);

        let msgs = decode_window(&window, 60_000, &DecodeParams::default(), None).expect("decode");
        assert!(
            !msgs.is_empty(),
            "expected >= 1 CRC-passing row from a clean self-synthesized FT8 signal"
        );
        let first = &msgs[0];
        assert_eq!(first.slot_ms, 60_000);
        assert!(
            first.text.contains("K1ABC"),
            "decoded text should contain the callsign, got {:?}",
            first.text
        );
        // The tone-0 search should land within a bin or two of 1.5 kHz.
        assert!(
            (first.freq_hz - 1_500.0).abs() < 2.0,
            "freq_hz {} should be ~1500 Hz",
            first.freq_hz
        );
    }

    /// Overlapping FT8 signals separated by only 10 Hz with a 15 dB amplitude
    /// difference must BOTH decode via staged successive interference
    /// cancellation (`.sic_early()`).
    #[test]
    fn overlapping_ft8_signals_both_decode_via_sic() {
        use mfsk_core::ft8::wave_gen::{message_to_tones, tones_to_f32};
        use mfsk_core::msg::wsjt77::pack77;

        let strong = tones_to_f32(
            &message_to_tones(&pack77("CQ", "W1AW", "FN31").expect("pack")),
            1_500.0,
            0.5,
        );
        let weak = tones_to_f32(
            &message_to_tones(&pack77("CQ", "K9XYZ", "EN52").expect("pack")),
            1_510.0,
            0.09, // ~15 dB weaker, inside strong signal's 50 Hz occupied BW
        );

        let mut window = vec![0f32; FT8_SLOT_WINDOW_SAMPLES];
        let off = 6_000usize;
        for (i, (&s, &w)) in strong.iter().zip(weak.iter()).enumerate() {
            if off + i < window.len() {
                window[off + i] = s + w;
            }
        }
        let msgs = decode_window(&window, 60_000, &DecodeParams::default(), None).expect("decode");
        assert!(
            msgs.iter().any(|m| m.text.contains("W1AW")),
            "missing strong signal in {msgs:?}"
        );
        assert!(
            msgs.iter().any(|m| m.text.contains("K9XYZ")),
            "SIC failed to recover weak overlapping signal in {msgs:?}"
        );
    }

    /// Huge short QRN/lightning spikes (100× the signal amplitude) inside a
    /// quiet HL2-level window must not collapse window gain and prevent decode.
    #[test]
    fn qrn_impulse_spikes_do_not_break_weak_ft8_decode() {
        use mfsk_core::ft8::wave_gen::{message_to_tones, tones_to_f32};
        use mfsk_core::msg::wsjt77::pack77;

        let sig = tones_to_f32(
            &message_to_tones(&pack77("CQ", "N1QRN", "EM10").expect("pack")),
            1_400.0,
            1e-4, // realistic quiet HL2 baseband level
        );
        let mut window = vec![0f32; FT8_SLOT_WINDOW_SAMPLES];
        let off = 6_000usize;
        for (i, &s) in sig.iter().enumerate() {
            if off + i < window.len() {
                window[off + i] = s;
            }
        }
        // Inject 20 lightning spikes 200× larger than the FT8 signal.
        for k in 0..20 {
            window[10_000 + k * 7_500] += 0.02 * if k % 2 == 0 { 1.0 } else { -1.0 };
        }
        let msgs = decode_window(&window, 75_000, &DecodeParams::default(), None).expect("decode");
        assert!(
            msgs.iter().any(|m| m.text.contains("N1QRN")),
            "QRN spikes broke FT8 decode: {msgs:?}"
        );
    }
}
