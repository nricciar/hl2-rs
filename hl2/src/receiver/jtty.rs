//! Streaming non-slotted JTTY (4-GFSK, 31.25 baud) decoder backed by `mfsk-core`.
//!
//! JTTY (introduced in WSJT-X 3.2/3.3) is an asynchronous, non-slotted
//! keyboard-to-keyboard and contest mode: transmissions may start at any time
//! and consist of 1–16 self-contained 1.888 s frames (13 sync tones + 46 data
//! tones at 31.25 baud, tail-biting convolutional code + CRC-12).
//!
//! Unlike the wall-clock-slotted WSJT modes (`ft8`, `ft4`, `fst4`, `q65`,
//! `wspr`), JTTY feeds 12 kHz mono audio incrementally into
//! [`mfsk_core::jtty::rx::Stream`], which steps every quarter frame (0.472 s),
//! runs multi-channel wideband sync + subtraction + retro re-sweep across
//! 200–2800 Hz, and emits cumulative [`MessageUpdate`]s as multi-frame
//! messages grow and complete.
//!
//! Concurrency matches the rest of `hl2::receiver`:
//!
//! * [`JttyTap`] (on the demod / channelizer thread) appends pre-AGC `f32`
//!   samples into a bounded pending buffer under a brief lock — never running
//!   a decode on the demod thread.
//! * [`jtty_step`] (on the API's decode thread, polled every ~500 ms) drains
//!   the pending buffer under that brief lock, releases it, scales `f32` to
//!   `i16` via a slow-tracking RMS gain normaliser, and drives the persistent
//!   [`mfsk_core::jtty::rx::Stream`] off-lock.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use mfsk_core::jtty::assemble::UpdateKind;
use mfsk_core::jtty::rx::{Params, Receiver, Stream};

use hl2_common::spot::{base_callsign, callsign_is_valid, grid_is_square};
use hl2_common::{DecodedMessage, SpotFields, SpotStation};

use super::demod::RawSampleTap;

/// 12 kHz — the `mfsk-core` JTTY decoder's fixed input rate (`NSPS = 384`,
/// 31.25 baud).
pub const JTTY_SAMPLE_RATE_HZ: u32 = 12_000;

/// Cap on un-drained pending `f32` samples (30 s at 12 kHz). Prevents
/// unbounded growth if a tap is fed without a reader polling [`jtty_step`].
const PENDING_CAP: usize = 30 * JTTY_SAMPLE_RATE_HZ as usize;

/// Target `i16` RMS for the slow-tracking streaming level normaliser
/// (matching `mfsk-core`'s `F32_TO_I16_RMS`: 24 dB below full scale leaves
/// headroom for strong signals while keeping quantisation noise 76 dB down).
const TARGET_I16_RMS: f32 = 2_000.0;

/// At or below this SNR a one-frame `CQ <call> CQ` is held until its call is
/// heard again (see [`JttyMessage::held`]). `mfsk-core` floors reported SNR at
/// −17 dB; false decodes of noise sit within about 1 dB of that floor.
const WEAK_SNR_DB: f32 = -15.5;

/// How close (Hz) two hearings of a call must be to count as the same station.
const REHEARD_HZ: f32 = 50.0;

/// How long (ms) a heard call can release a later weak one. A station calling
/// CQ is easily heard twice in this time.
const REHEARD_MS: u64 = 10 * 60 * 1_000;

/// One JTTY frame (ms). Two decodes starting closer than this are the same
/// transmission, not a second hearing.
const FRAME_MS: u64 = 1_888;

/// Cap on remembered call sightings per decoder (oldest dropped first).
const MAX_SIGHTINGS: usize = 512;

/// Standard amateur JTTY USB dial frequencies (Hz), from the WSJT-X 3.2/3.3
/// preliminary working-frequency table.
pub const KNOWN_FREQS: &[u32] = &[
    1_838_000,   // 160 m
    3_575_000,   // 80 m
    7_090_000,   // 40 m
    10_140_000,  // 30 m
    14_090_000,  // 20 m (primary meeting frequency)
    18_100_000,  // 17 m
    21_090_000,  // 15 m
    24_920_000,  // 12 m
    28_090_000,  // 10 m
    50_160_000,  // 6 m
    144_160_000, // 2 m
];

/// Process-wide shared JTTY receiver tables (`Arc<Receiver>` is immutable and
/// explicitly designed by `mfsk-core` to be shared across any number of
/// concurrent [`Stream`] instances).
fn shared_receiver() -> Arc<Receiver> {
    static RX: OnceLock<Arc<Receiver>> = OnceLock::new();
    RX.get_or_init(|| Arc::new(Receiver::new())).clone()
}

/// Monotonic per-decoder instance prefix so `message_id`s from different
/// [`JttyDecoder`] instances (e.g. multiple slots / auto-monitors / restarts)
/// never collide in the UI decode log.
static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// One decoded JTTY message update (growing or complete).
#[derive(Debug, Clone, PartialEq)]
pub struct JttyMessage {
    /// Cumulative decoded text so far (gaps rendered as ` ... `).
    pub text: String,
    /// Stable process-unique identifier for this message across growing and
    /// final updates (mirrors JS8's `message_id`).
    pub message_id: u64,
    /// Lowest tone frequency (`f1_hz`) in the audio passband (Hz).
    pub freq_hz: f32,
    /// Estimated SNR in a 2 500 Hz reference bandwidth (dB, floored at −17 dB).
    pub snr_db: f32,
    /// Wall-clock estimate of the message's first-frame start (ms since Unix
    /// epoch).
    pub slot_ms: u64,
    /// Whether the end-of-message (`EOM`) frame has arrived.
    pub complete: bool,
    /// Structured callsigns carried by `Atom::Call` frames in arrival order.
    pub calls: Vec<String>,
    /// A weak one-frame CQ whose call this decoder has not heard before:
    /// shown in the log, but not spotted.
    ///
    /// The whole of `CQ <call> CQ` is one 32-bit word behind a CRC-12, so
    /// noise that passes the CRC reads as a perfectly good CQ from a random
    /// call. The same random call does not come up twice.
    pub held: bool,
}

impl DecodedMessage for JttyMessage {
    fn freq_hz(&self) -> f32 {
        self.freq_hz
    }

    fn dt_sec(&self) -> f32 {
        0.0
    }

    fn snr_db(&self) -> f32 {
        self.snr_db
    }

    fn slot_ms(&self) -> u64 {
        self.slot_ms
    }

    fn mode(&self) -> &'static str {
        "JTTY"
    }

    fn display(&self) -> &str {
        &self.text
    }

    fn message_id(&self) -> Option<u64> {
        Some(self.message_id)
    }

    fn spot_fields(&self, st: &SpotStation) -> Option<SpotFields> {
        jtty_spot_fields(self, st)
    }
}

fn is_self_spot(caller: &str, text: &str, st: &SpotStation) -> bool {
    let my_base = base_callsign(&st.callsign);
    if my_base.is_empty() {
        return false;
    }
    if base_callsign(caller).eq_ignore_ascii_case(my_base) {
        return true;
    }
    let g4: String = st.grid.chars().take(4).collect();
    !g4.is_empty() && text.contains(my_base) && text.contains(g4.as_str())
}

fn is_cq_tag(w: &str) -> bool {
    let b = w.as_bytes();
    ((1..=4).contains(&b.len()) && b.iter().all(|c| c.is_ascii_uppercase()))
        || (b.len() == 3 && b.iter().all(|c| c.is_ascii_digit()))
}

/// The caller of a one-frame CQ: `CQ <call> CQ` or `TU <call> CQ`.
fn one_frame_cq_caller(words: &[&str]) -> Option<String> {
    match words {
        ["CQ" | "TU", call, "CQ"] if callsign_is_valid(call) => Some(call.to_string()),
        _ => None,
    }
}

/// One call read in one message.
#[derive(Debug)]
struct Sighting {
    call: String,
    message_id: u64,
    slot_ms: u64,
    freq_hz: f32,
}

/// The calls a decoder has read recently, for [`JttyMessage::held`].
#[derive(Debug, Default)]
struct HeardCalls {
    sightings: Vec<Sighting>,
}

impl HeardCalls {
    /// Remember every call in `msg`, and return whether `msg` must be held.
    fn observe(&mut self, msg: &JttyMessage) -> bool {
        self.sightings
            .retain(|s| msg.slot_ms.saturating_sub(s.slot_ms) <= REHEARD_MS);

        let upper = msg.text.to_ascii_uppercase();
        let words: Vec<&str> = upper.split_whitespace().collect();
        let held = msg.snr_db <= WEAK_SNR_DB
            && one_frame_cq_caller(&words).is_some_and(|call| {
                !self.sightings.iter().any(|s| {
                    s.call == call
                        && s.message_id != msg.message_id
                        && s.slot_ms.abs_diff(msg.slot_ms) >= FRAME_MS
                        && (s.freq_hz - msg.freq_hz).abs() <= REHEARD_HZ
                })
            });

        for call in words.into_iter().filter(|w| callsign_is_valid(w)) {
            // A growing message repeats its text: one sighting per message.
            let known = |s: &Sighting| s.message_id == msg.message_id && s.call == call;
            if !self.sightings.iter().any(known) {
                self.sightings.push(Sighting {
                    call: call.to_string(),
                    message_id: msg.message_id,
                    slot_ms: msg.slot_ms,
                    freq_hz: msg.freq_hz,
                });
            }
        }
        let excess = self.sightings.len().saturating_sub(MAX_SIGHTINGS);
        self.sightings.drain(..excess);
        held
    }
}

/// The grid that follows a caller, past any repeats of the call and `CQ`s
/// (`KD2TT KD2TT CQ FN20`); empty if the next word is anything else.
fn locator_after(rest: &[&str], caller: &str) -> String {
    rest.iter()
        .copied()
        .find(|&w| w != caller && w != "CQ")
        .filter(|w| grid_is_square(w))
        .map(str::to_string)
        .unwrap_or_default()
}

/// Extract PSK Reporter [`SpotFields`] from a completed JTTY message.
///
/// Only completed messages (`complete == true`) are spotted so multi-frame
/// CQs wait for any trailing grid locator and partial/corrupted fragments are
/// never posted. Addressee-only contest actions (`<call> TU`, `<call> AGN?`,
/// `TU NOW <call>`, `<call> 599 001`) return `None`, as do messages the decoder
/// [holds](JttyMessage::held).
pub fn jtty_spot_fields(msg: &JttyMessage, st: &SpotStation) -> Option<SpotFields> {
    if !msg.complete || msg.held {
        return None;
    }
    let upper = msg.text.to_ascii_uppercase();
    let words: Vec<&str> = upper.split_whitespace().collect();
    if words.len() < 2 {
        return None;
    }

    // Helper: pick the first valid grid square from a tail slice of tokens
    // (skipping repeated "CQ" / "R" filler words).
    let find_grid = |tail: &[&str]| -> String {
        tail.iter()
            .copied()
            .find(|&w| grid_is_square(w))
            .map(str::to_string)
            .unwrap_or_default()
    };

    // 1. `TU <call> CQ [grid ...]` (JTTY `CallAction::TuCq`)
    if words.len() >= 3 && words[0] == "TU" && words[2] == "CQ" && callsign_is_valid(words[1]) {
        let caller = words[1];
        if is_self_spot(caller, &upper, st) {
            return None;
        }
        return Some(SpotFields {
            caller: caller.to_string(),
            locator: find_grid(&words[3..]),
        });
    }

    // 2. `[<to>] DE <call> [<call> ...] [grid ...]` (classic RTTY/JTTY exchange)
    if let Some(de_pos) = words.iter().position(|&w| w == "DE") {
        if let Some(&caller) = words.get(de_pos + 1) {
            if callsign_is_valid(caller) {
                if is_self_spot(caller, &upper, st) {
                    return None;
                }
                return Some(SpotFields {
                    caller: caller.to_string(),
                    locator: locator_after(&words[de_pos + 2..], caller),
                });
            }
        }
    }

    // 3. `CQ [<tag>] [CQ ...] <call> [<call> ...] [CQ] [grid ...]` or
    //    `QRZ <call> [grid ...]`. Covers JTTY's `CallAction::Cq`
    //    (`CQ <call> CQ`), WSJT-style CQs, and RTTY-style runs of CQs with a
    //    repeated call. Each CQ may carry one tag (`CQ POTA CQ POTA <call>`).
    if matches!(words[0], "CQ" | "QRZ") {
        let mut i = 0;
        while i < words.len() && (i == 0 || words[i] == "CQ") {
            i += 1;
            if i + 1 < words.len()
                && words[i] != "CQ"
                && is_cq_tag(words[i])
                && !callsign_is_valid(words[i])
            {
                i += 1;
            }
        }
        if let Some(&caller) = words.get(i) {
            if callsign_is_valid(caller) {
                if is_self_spot(caller, &upper, st) {
                    return None;
                }
                let locator = locator_after(&words[i + 1..], caller);
                if !locator.is_empty() || words[0] == "CQ" {
                    return Some(SpotFields {
                        caller: caller.to_string(),
                        locator,
                    });
                }
            }
        }
    }

    // 4. `<call> [<call> ...] CQ [grid]`: the sender's call first. Nothing else
    //    may follow, since `<call> CQ ZONE?` is addressed *to* that call.
    let caller = words[0];
    if callsign_is_valid(caller) {
        let rest = &words[1..];
        let is_cq = rest.iter().find(|&&w| w != caller) == Some(&"CQ");
        let only_cq_words = rest
            .iter()
            .all(|&w| w == caller || matches!(w, "CQ" | "TEST" | "K") || grid_is_square(w));
        if is_cq && only_cq_words {
            if is_self_spot(caller, &upper, st) {
                return None;
            }
            return Some(SpotFields {
                caller: caller.to_string(),
                locator: locator_after(rest, caller),
            });
        }
    }

    // 5. Fallback to the shared WSJT-77 selector (`<to> <from> <grid>`).
    let f = super::spot::wsjt_spot_fields(&upper, st)?;
    if is_self_spot(&f.caller, &upper, st) {
        return None;
    }
    Some(f)
}

/// Slow-tracking streaming `f32` → `i16` level scaler.
///
/// The HL2 EP6 pre-AGC baseband is often 20–40 dB below full scale. Scaling
/// each chunk independently with a jump in gain would distort amplitude inside
/// a 1.888 s JTTY frame (hurting subtraction and coherent sync across windows);
/// instead we track a slowly-smoothed RMS (~10 s time constant at 0.5 s step
/// cadence) with instant cold-start seeding and per-chunk clip protection.
#[derive(Debug, Default)]
struct StreamingRmsScaler {
    smoothed_rms: f32,
}

impl StreamingRmsScaler {
    fn scale_into(&mut self, input: &[f32], out: &mut Vec<i16>) {
        out.clear();
        out.reserve(input.len());
        if input.is_empty() {
            return;
        }
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        for &s in input {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
            sum_sq += (s as f64) * (s as f64);
        }
        if peak == 0.0 || !peak.is_finite() {
            out.resize(input.len(), 0);
            return;
        }
        let rms = (sum_sq / input.len() as f64).sqrt() as f32;
        let rms = rms.max(1e-6);
        if self.smoothed_rms == 0.0 {
            self.smoothed_rms = rms;
        } else {
            // ~10 s time constant at ~0.5 s chunks; scales smoothly with chunk length.
            let dt = (input.len() as f32 / JTTY_SAMPLE_RATE_HZ as f32).clamp(0.05, 5.0);
            let alpha = 1.0 - (-dt / 10.0).exp();
            self.smoothed_rms += alpha * (rms - self.smoothed_rms);
        }
        // Keep RMS near TARGET_I16_RMS without ever clipping this chunk's peak.
        let gain = (TARGET_I16_RMS / self.smoothed_rms.max(1e-6)).min(30_000.0 / peak);
        for &s in input {
            out.push((s * gain).clamp(-32_767.0, 32_767.0) as i16);
        }
    }
}

/// Off-lock state owned by the decode thread via `Arc<Mutex<...>>`.
#[derive(Debug)]
struct JttyStreamState {
    stream: Stream,
    scaler: StreamingRmsScaler,
    pcm_scratch: Vec<i16>,
    heard: HeardCalls,
}

/// Stateful JTTY streaming decoder.
///
/// Share behind a `Mutex` via [`shared`] / [`JttyTap`]. The demod thread only
/// touches `pending` (a short `Vec` copy); [`jtty_step`] drains `pending` and
/// runs the `mfsk-core` JTTY receiver off-lock on the decode thread.
#[derive(Debug)]
pub struct JttyDecoder {
    pending: Vec<f32>,
    group_delay_samples: f64,
    id_prefix: u64,
    stream: Arc<Mutex<JttyStreamState>>,
}

impl JttyDecoder {
    /// Create a JTTY decoder with `mfsk-core`'s default wideband multi-channel
    /// parameters (channel 0 at 1500 ± 50 Hz + upstream side-channel tiles
    /// across 200–2800 Hz with subtraction and retro re-sweep).
    pub fn new() -> Self {
        Self::with_params(Params::default())
    }

    /// Create a JTTY decoder with custom `mfsk_core::jtty::rx::Params`.
    pub fn with_params(params: Params) -> Self {
        let inst = NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        let stream = Stream::new(shared_receiver(), params);
        Self {
            pending: Vec::new(),
            group_delay_samples: 0.0,
            id_prefix: inst << 32,
            stream: Arc::new(Mutex::new(JttyStreamState {
                stream,
                scaler: StreamingRmsScaler::default(),
                pcm_scratch: Vec::new(),
                heard: HeardCalls::default(),
            })),
        }
    }

    /// Configure upstream demodulator / channelizer group delay (in 12 kHz
    /// output samples) for accurate message start timestamps.
    pub fn set_group_delay_samples(&mut self, delay_samples: f64) {
        self.group_delay_samples = delay_samples.max(0.0);
    }

    /// Number of un-drained `f32` samples currently queued for [`jtty_step`].
    pub fn buffered_samples(&self) -> usize {
        self.pending.len()
    }

    /// Append a block of raw pre-AGC 12 kHz `f32` audio. Never blocks on a
    /// decode.
    pub fn add_samples(&mut self, samples: &[f32]) {
        self.pending.extend_from_slice(samples);
        if self.pending.len() > PENDING_CAP {
            let drop = self.pending.len() - PENDING_CAP;
            self.pending.drain(..drop);
        }
    }

    fn take_pending(&mut self) -> (Vec<f32>, f64, u64, Arc<Mutex<JttyStreamState>>) {
        let chunk = std::mem::take(&mut self.pending);
        (
            chunk,
            self.group_delay_samples,
            self.id_prefix,
            self.stream.clone(),
        )
    }
}

impl Default for JttyDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Shared JTTY decoder handle held by both [`JttyTap`] and the API's decode
/// thread.
pub type JttySharedDecoder = Arc<Mutex<JttyDecoder>>;
pub type SharedDecoder = JttySharedDecoder;

/// Construct a new shared JTTY decoder.
pub fn shared() -> SharedDecoder {
    Arc::new(Mutex::new(JttyDecoder::new()))
}

/// Pre-AGC [`RawSampleTap`] feeding a shared [`JttyDecoder`].
#[derive(Debug, Clone)]
pub struct JttyTap {
    inner: SharedDecoder,
}

impl JttyTap {
    pub fn from_shared(inner: SharedDecoder) -> Self {
        Self { inner }
    }

    pub fn shared(&self) -> SharedDecoder {
        self.inner.clone()
    }
}

impl Default for JttyTap {
    fn default() -> Self {
        Self { inner: shared() }
    }
}

impl RawSampleTap for JttyTap {
    fn append(&self, samples: &[f32]) {
        let mut g = self.inner.lock().expect("JttyDecoder poisoned");
        g.add_samples(samples);
    }
}

/// Drain newly arrived 12 kHz samples from `decoder` and advance the `mfsk-core`
/// JTTY streaming receiver off-lock.
///
/// Returns every growing or completed [`JttyMessage`] emitted by windows that
/// closed during this step. Expired/incomplete prune notifications are not
/// re-emitted (the message's latest text was already emitted on its last
/// `Growing` update).
pub fn jtty_step(
    decoder: &SharedDecoder,
    now_ms: u64,
) -> Result<Vec<JttyMessage>, Box<dyn std::error::Error + Send + Sync>> {
    let (chunk, group_delay_samples, id_prefix, stream_arc) = {
        let mut g = decoder.lock().expect("JttyDecoder poisoned");
        g.take_pending()
    };
    if chunk.is_empty() {
        return Ok(Vec::new());
    }

    let mut st = stream_arc.lock().expect("JttyStreamState poisoned");
    let JttyStreamState {
        stream,
        scaler,
        pcm_scratch,
        heard,
    } = &mut *st;
    scaler.scale_into(&chunk, pcm_scratch);

    let mut updates = Vec::new();
    stream.push(pcm_scratch, &mut |u| {
        if matches!(u.kind, UpdateKind::Growing | UpdateKind::Complete) {
            updates.push(u);
        }
    });

    if updates.is_empty() {
        return Ok(Vec::new());
    }

    let stream_now_s =
        (stream.samples_seen() as f64 - group_delay_samples) / JTTY_SAMPLE_RATE_HZ as f64;
    let msgs = updates
        .into_iter()
        .map(|u| {
            let age_ms = ((stream_now_s - u.start_s).max(0.0) * 1000.0).round() as u64;
            let slot_ms = now_ms.saturating_sub(age_ms);
            let mut msg = JttyMessage {
                text: u.text,
                message_id: id_prefix | (u.id & 0xFFFF_FFFF),
                freq_hz: u.f1_hz,
                snr_db: u.snr_db,
                slot_ms,
                complete: u.complete,
                calls: u.calls,
                held: false,
            };
            msg.held = heard.observe(&msg);
            msg
        })
        .collect();
    Ok(msgs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mfsk_core::jtty::pack::{self, ExchangeProfile};
    use mfsk_core::jtty::tx;

    /// Synthesize a 12 kHz `f32` JTTY transmission surrounded by lead-in and
    /// trailing silence so `Stream`'s sliding window sees the full frame(s).
    fn synth_jtty_f32(text: &str, freq_hz: f32, amp: f32, lead_s: f32, trail_s: f32) -> Vec<f32> {
        let atoms = pack::pack(text, ExchangeProfile::Unknown).expect("pack jtty");
        let tones = tx::tones(&atoms).expect("jtty tones");
        let wave = tx::synth_f32(&tones, freq_hz, amp);
        let lead = (lead_s * JTTY_SAMPLE_RATE_HZ as f32) as usize;
        let trail = (trail_s * JTTY_SAMPLE_RATE_HZ as f32) as usize;
        let mut out = vec![0.0f32; lead + wave.len() + trail];
        out[lead..lead + wave.len()].copy_from_slice(&wave);
        out
    }

    /// Feed `audio` through a `JttyTap` in 200 ms chunks and step the decoder.
    fn feed_and_collect(audio: &[f32]) -> Vec<JttyMessage> {
        let dec = shared();
        let tap = JttyTap::from_shared(dec.clone());
        let chunk_len = 2_400; // 200 ms @ 12 kHz
        let mut msgs = Vec::new();
        let mut now_ms = 1_700_000_000_000u64;
        for chunk in audio.chunks(chunk_len) {
            tap.append(chunk);
            now_ms += 200;
            msgs.extend(jtty_step(&dec, now_ms).expect("jtty_step"));
        }
        msgs
    }

    #[test]
    fn self_synthesised_single_frame_cq_decodes_and_spots() {
        let audio = synth_jtty_f32("CQ W1AW CQ", 1_500.0, 0.4, 0.6, 1.5);
        let msgs = feed_and_collect(&audio);
        let final_msg = msgs
            .iter()
            .find(|m| m.complete && m.text.contains("W1AW"))
            .unwrap_or_else(|| panic!("expected complete CQ W1AW CQ in {msgs:?}"));
        assert_eq!(final_msg.text, "CQ W1AW CQ");
        assert!((final_msg.freq_hz - 1_500.0).abs() < 3.0);
        assert_eq!(final_msg.mode(), "JTTY");
        assert!(final_msg.message_id().is_some());

        let st = SpotStation::new("K9ABC", "FN31");
        let spot = final_msg.spot_fields(&st).expect("CQ should spot");
        assert_eq!(spot.caller, "W1AW");
        assert_eq!(spot.locator, "");
    }

    #[test]
    fn multi_frame_message_grows_with_stable_id() {
        let audio = synth_jtty_f32("W1AW DE K1ABC FN42", 1_500.0, 0.4, 0.6, 1.5);
        let msgs = feed_and_collect(&audio);
        assert!(
            msgs.len() >= 2,
            "expected growing + complete updates for multi-frame message, got {msgs:?}"
        );
        let final_msg = msgs
            .iter()
            .find(|m| m.complete)
            .unwrap_or_else(|| panic!("expected complete update in {msgs:?}"));
        assert_eq!(final_msg.text, "W1AW DE K1ABC FN42");
        assert!(
            msgs.iter().all(|m| m.message_id == final_msg.message_id),
            "all updates of one message must share one message_id: {msgs:?}"
        );

        let st = SpotStation::new("K9ABC", "FN31");
        let spot = final_msg.spot_fields(&st).expect("DE call + grid spots");
        assert_eq!(spot.caller, "K1ABC");
        assert_eq!(spot.locator, "FN42");
    }

    #[test]
    fn side_channel_and_quiet_hl2_level_decode() {
        // Off-center frequency (2150 Hz → side channel) at realistic quiet
        // HL2 pre-AGC baseband amplitude (1e-4).
        let audio = synth_jtty_f32("CQ K1ABC CQ", 2_150.0, 1e-4, 0.6, 1.5);
        let msgs = feed_and_collect(&audio);
        let hit = msgs
            .iter()
            .find(|m| m.complete && m.text.contains("K1ABC"))
            .unwrap_or_else(|| panic!("expected quiet side-channel decode in {msgs:?}"));
        assert!((hit.freq_hz - 2_150.0).abs() < 4.0);
    }

    #[test]
    fn spot_fields_grammar_rules() {
        let st = SpotStation::new("K9ABC", "FN31");
        let mk = |text: &str, complete: bool| JttyMessage {
            text: text.into(),
            message_id: 1,
            freq_hz: 1_500.0,
            snr_db: 5.0,
            slot_ms: 1_700_000_000_000,
            complete,
            calls: Vec::new(),
            held: false,
        };

        // Incomplete messages never spot (wait for EOM + trailing grid).
        assert!(mk("CQ W1AW CQ", false).spot_fields(&st).is_none());

        // CQ + grid (both WSJT-style and JTTY `CQ <call> CQ <grid>`).
        let s = mk("CQ W1AW FN31", true).spot_fields(&st).unwrap();
        assert_eq!((s.caller.as_str(), s.locator.as_str()), ("W1AW", "FN31"));
        let s = mk("CQ W1AW CQ FN31", true).spot_fields(&st).unwrap();
        assert_eq!((s.caller.as_str(), s.locator.as_str()), ("W1AW", "FN31"));
        let s = mk("CQ TEST K1ABC", true).spot_fields(&st).unwrap();
        assert_eq!((s.caller.as_str(), s.locator.as_str()), ("K1ABC", ""));

        // `TU <call> CQ`
        let s = mk("TU JA1ABC CQ", true).spot_fields(&st).unwrap();
        assert_eq!((s.caller.as_str(), s.locator.as_str()), ("JA1ABC", ""));

        // `<to> DE <from>` with and without grid
        let s = mk("W1AW DE K1ABC 599 CT", true).spot_fields(&st).unwrap();
        assert_eq!((s.caller.as_str(), s.locator.as_str()), ("K1ABC", ""));
        let s = mk("W1AW DE K1ABC PM95", true).spot_fields(&st).unwrap();
        assert_eq!((s.caller.as_str(), s.locator.as_str()), ("K1ABC", "PM95"));

        // Addressee-only contest exchanges must NOT spot the addressee.
        assert!(mk("W1AW TU", true).spot_fields(&st).is_none());
        assert!(mk("W1AW AGN?", true).spot_fields(&st).is_none());
        assert!(mk("TU NOW W1AW", true).spot_fields(&st).is_none());
        assert!(mk("W1AW 599 001", true).spot_fields(&st).is_none());

        // CQs as sent on the air: runs of CQs, repeated calls, call first.
        for (text, caller, grid) in [
            ("CQ KD2TT CQ", "KD2TT", ""),
            ("CQ K4RWM EM71", "K4RWM", "EM71"),
            ("CQ CQ CQ DE KD2TT KD2TT K", "KD2TT", ""),
            ("CQ CQ CQ KD2TT", "KD2TT", ""),
            ("CQ CQ CQ CQ KD2TT KD2TT K", "KD2TT", ""),
            ("CQ CQ CQ KD2TT KD2TT FN20 K", "KD2TT", "FN20"),
            ("CQ CQ DE KD2TT KD2TT FN20", "KD2TT", "FN20"),
            ("CQ KD2TT KD2TT CQ FN20", "KD2TT", "FN20"),
            ("CQ POTA CQ POTA KD2TT", "KD2TT", ""),
            ("CQ DX KD2TT CQ", "KD2TT", ""),
            ("KD2TT CQ", "KD2TT", ""),
            ("KD2TT KD2TT CQ FN20", "KD2TT", "FN20"),
            ("KD2TT CQ TEST", "KD2TT", ""),
        ] {
            let s = mk(text, true).spot_fields(&st);
            let s = s.unwrap_or_else(|| panic!("{text:?} should spot"));
            assert_eq!(
                (s.caller.as_str(), s.locator.as_str()),
                (caller, grid),
                "{text:?}"
            );
        }

        // No sender, or a call that is being asked something.
        for text in [
            "CQ CQ CQ",
            "CQ CQ CQ TEST",
            "W1AW CQ ZONE?",
            "W1AW CQ ZONE 5",
        ] {
            assert!(mk(text, true).spot_fields(&st).is_none(), "{text:?}");
        }
        assert!(mk("K9ABC CQ", true).spot_fields(&st).is_none());
        assert!(mk("CQ CQ CQ K9ABC K", true).spot_fields(&st).is_none());

        // Self-spot suppression.
        assert!(mk("CQ K9ABC CQ", true).spot_fields(&st).is_none());
        assert!(mk("W1AW DE K9ABC 599 CT", true).spot_fields(&st).is_none());
    }

    /// A complete message as [`jtty_step`] would build it, run through `heard`.
    fn hear(
        heard: &mut HeardCalls,
        id: u64,
        at_s: u64,
        text: &str,
        snr_db: f32,
        freq_hz: f32,
    ) -> Option<String> {
        let mut m = JttyMessage {
            text: text.into(),
            message_id: id,
            freq_hz,
            snr_db,
            slot_ms: 1_700_000_000_000 + at_s * 1_000,
            complete: true,
            calls: Vec::new(),
            held: false,
        };
        m.held = heard.observe(&m);
        m.spot_fields(&SpotStation::new("K9ABC", "FN31"))
            .map(|f| f.caller)
    }

    #[test]
    fn a_weak_one_frame_cq_waits_for_a_second_hearing() {
        let h = &mut HeardCalls::default();
        // Two different calls at the floor vouch for neither.
        assert_eq!(hear(h, 1, 0, "CQ FE8IFP CQ", -17.0, 1_462.9), None);
        assert_eq!(hear(h, 2, 573, "CQ JY1VJD CQ", -17.0, 1_463.1), None);
        // The same transmission decoded twice is still one hearing.
        assert_eq!(hear(h, 3, 573, "CQ JY1VJD CQ", -17.0, 1_463.1), None);
        // Nor is another update of the same message (its start does not move).
        assert_eq!(hear(h, 2, 573, "CQ JY1VJD CQ", -17.0, 1_463.1), None);
        // Far away in frequency is another signal.
        assert_eq!(hear(h, 4, 600, "CQ FE8IFP CQ", -17.0, 2_000.0), None);
        // Heard again nearby: spotted.
        let again = hear(h, 5, 620, "CQ JY1VJD CQ", -17.0, 1_470.0);
        assert_eq!(again.as_deref(), Some("JY1VJD"));
        // `TU <call> CQ` is one frame too.
        assert_eq!(hear(h, 6, 700, "TU ED3QOJ CQ", -17.0, 1_500.0), None);
    }

    #[test]
    fn the_hold_leaves_strong_and_longer_messages_alone() {
        let h = &mut HeardCalls::default();
        for (id, text, snr, call) in [
            (1, "CQ KD2TT CQ", -7.6, "KD2TT"),
            (2, "CQ W1AW CQ", -13.8, "W1AW"),
            (3, "CQ K4RWM EM71", -17.0, "K4RWM"),
            (4, "CQ CQ CQ DE JA1ABC JA1ABC K", -17.0, "JA1ABC"),
        ] {
            let got = hear(h, id, id * 60, text, snr, 1_460.0);
            assert_eq!(got.as_deref(), Some(call), "{text:?}");
        }
        // A strong hearing releases a later weak one, until it expires.
        let weak = hear(h, 5, 600, "CQ KD2TT CQ", -17.0, 1_460.0);
        assert_eq!(weak.as_deref(), Some("KD2TT"));
        assert_eq!(hear(h, 6, 1_201, "CQ KD2TT CQ", -17.0, 1_460.0), None);
    }

    #[test]
    fn remembered_calls_stay_bounded() {
        let h = &mut HeardCalls::default();
        for i in 0..2 * MAX_SIGHTINGS as u64 {
            hear(h, i, i, "W1AW DE K1ABC", 0.0, 1_500.0);
        }
        assert_eq!(h.sightings.len(), MAX_SIGHTINGS);
    }
}
