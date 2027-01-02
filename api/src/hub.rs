//! The `RadioHub` is Rocket's shared `State`: the manager of every HL2 the
//! server knows about. Each radio is a [`Radio`] that owns its own HL2 session,
//! spectrum pipeline and receivers. Several radios can run at once. A
//! WebSocket connection *views* one radio (see `ClientCmd::Select`), and
//! switching which radio a connection views never stops anything: a started
//! radio keeps running until someone sends it `Stop`.
//!
//! `Hl2` is `Arc`-based inside, so a `Radio` is what lets many websocket
//! clients drive one physical radio.
//!
//! # Roles
//! * **Lazily start** the radio (ensure-running) on first `Start`.
//! * **Control path**: apply `ClientCmd`s and reply per-client via `mpsc`.
//! * **Fan-out**: consume the `Hl2` pump events in a background task, FFT
//!   the wideband blocks into 1024 linear bins, and broadcast to every
//!   connected websocket via `tokio::sync::broadcast`.
//! * **Virtual receiver** (audio): a `ClientCmd::SetVrx` request creates /
//!   tears down a [`hl2::receiver::VirtualReceiver`] that demods the radio's
//!   RX1 baseband stream (from the shared [`hl2::receiver::BasebandRing`])
//!   to `i16` mono at 4 800 Hz. A std demod thread feeds a shared
//!   [`hl2::receiver::BufSink`]; a coalescing tokio task drains it every
//!   ~24 ms and broadcasts `CH_AUDIO` frames to every connected websocket.

use std::collections::BTreeMap;
use std::net::IpAddr;

use rustfft::FftPlanner;
use tokio::sync::Mutex;
use tokio::sync::mpsc;

use crate::kiss_tnc::KissTnc;
use crate::skim::SkimTask;
use crate::spectrum::display_mags_into;
use crate::vara_tnc::VaraTnc;

use hl2::protocol::{ADC_CLOCK_HZ, IQ_PAIRS_PER_BLOCK};
use hl2::receiver::{
    AUTO_MODES, AudioConfig, AutoLna, AutoMode, Ax25SharedDecoder, Ax25Tap, BufSink, BufSinkHandle,
    ChannelSpec, DropSink, FftChannelizer, Fst4Period, Fst4Tap, Ft4Tap, Ft8Tap, Js8SharedDecoder,
    Js8Tap, JttySharedDecoder, JttyTap, Mode, Q65Period, Q65Tap, ReceiverConfig, Sideband,
    VaraSharedDecoder, VaraTap, VirtualReceiver, WsprTap, ax25_shared_fm, ax25_shared_hf,
    ax25_step, decode_closed_slot, fst4_decode_closed_slot, fst4_shared, ft4_decode_closed_slot,
    ft4_shared, js8_shared, js8_step, jtty_shared, jtty_step, q65_decode_closed_slot, q65_shared,
    shared, vara_shared, vara_step, wideband_peak_dbfs, wspr_decode_closed_slot, wspr_shared,
};
use hl2::{DEFAULT_LNA_GAIN_DB, Hl2, Hl2Event, discover};
use hl2_common::{
    AutoMonitor, Band, ClientCmd, DecodeLog, DiscoveryInfo, FilterBank, RadioConfig, SampleFormat,
    ServerResponse, SharedState, SpectrumSource, SpotSink, VrxCfg, VrxMode, VrxState,
};

/// Map `hl2::receiver::AutoMode` (the auto-decode registry in `hl2`) to
/// the wire `hl2_common::VrxMode`. Kept inline in `shared_state` instead
/// of as a `From` impl because both `AutoMode` and `VrxMode` come from
/// other crates (orphan-trait rule); the two enums are kept in lockstep
/// manually — both lowercase — so this is the single mapping site.
fn auto_to_vrx_mode(m: AutoMode) -> VrxMode {
    match m {
        AutoMode::Ft8 => VrxMode::Ft8,
        AutoMode::Js8 => VrxMode::Js8,
        AutoMode::Ft4 => VrxMode::Ft4,
        AutoMode::Wspr => VrxMode::Wspr,
        AutoMode::Fst4 => VrxMode::Fst4,
        AutoMode::Q65 => VrxMode::Q65,
        AutoMode::Jtty => VrxMode::Jtty,
        AutoMode::Vara => VrxMode::Vara,
        AutoMode::AprsHf => VrxMode::AprsHf,
        AutoMode::AprsFm => VrxMode::AprsFm,
    }
}

/// A user (one browser): the `?client=` id its connections present. All of
/// a user's tabs share its virtual receivers.
pub type ClientId = std::sync::Arc<str>;

/// Number of spectrum sources a radio can compute: index 0 = EP4 wideband,
/// 1..=12 = EP6 RX1..RX12 (see [`src_key`]).
pub const SPECTRUM_SOURCES: usize = 1 + hl2::protocol::MAX_RX as usize;

/// Index of a spectrum source in a radio's demand table / frame tags.
pub fn src_key(src: &SpectrumSource) -> usize {
    match src {
        SpectrumSource::Ep4 => 0,
        SpectrumSource::Ep6 { slot } => (*slot).clamp(1, (SPECTRUM_SOURCES - 1) as u8) as usize,
    }
}

/// One fan-out event as delivered to a single websocket subscriber.
#[derive(Debug, Clone)]
pub enum WsEvent {
    /// The radio's state changed: every connection viewing it re-renders its
    /// own (per-user) `SharedState` and sends it.
    Changed,
    /// A spectrum frame for source `src` (see [`src_key`]). Connections
    /// forward only frames for the source they display.
    Wideband {
        src: u8,
        mags: std::sync::Arc<Vec<u16>>,
    },
    /// A post-demod audio frame from one user's virtual receiver (server →
    /// client binary channel on `CH_AUDIO`). `samples` are `i16` mono at
    /// `rate_hz`, demodulated from RX slot `slot`. Forwarded only to the
    /// connections of `owner`.
    Audio {
        owner: ClientId,
        slot: u8,
        seq: u32,
        rate_hz: u16,
        samples: std::sync::Arc<Vec<i16>>,
    },
    /// A batch of decoded digital-mode messages (server → client JSON text
    /// frame `{"cmd":"log","data":[…]}`), for **any** digital mode (FT8 /
    /// FT4 / JS8 / …) — the mode is carried per-row in `vrx.mode`, so the
    /// client never branches on mode to receive a log batch. Sent at most
    /// once per wall-clock slot (FT8 15 s / FT4 7.5 s) or JS8 readiness
    /// tick, and only when the decoder produced ≥ 1 CRC-passing row.
    /// `owner: None` = a shared auto-decoder (everyone viewing the radio);
    /// `Some(user)` = that user's own digital-mode receiver (owner only).
    Log {
        owner: Option<ClientId>,
        log: DecodeLog,
    },
    /// One slot's skimmer spot snapshot (server → client JSON text frame
    /// `{"cmd":"skimspots","data":{"slot":…,"spots":[…]}}`), ~1/s per skimming
    /// slot. Shared like auto-decode rows: everyone viewing the radio gets it.
    SkimSpots { batch: hl2_common::SkimSpotBatch },
}

/// The hub → WebSocket fan-out, split into two broadcast lanes so bulk media
/// cannot crowd out state:
///
/// * **control** — [`WsEvent::Json`] responses / state snapshots and
///   [`WsEvent::Log`] decode batches. Low volume and deep, so a subscriber
///   practically never lags; if one does, `ws.rs` re-sends it a fresh state
///   snapshot rather than leaving its UI desynchronised.
/// * **stream** — [`WsEvent::Wideband`] and [`WsEvent::Audio`]. High volume
///   and lossy by design: a slow client skips frames.
///
/// [`Fanout::send`] routes by variant, so producers don't pick a lane.
#[derive(Debug)]
pub struct Fanout {
    control: tokio::sync::broadcast::Sender<WsEvent>,
    stream: tokio::sync::broadcast::Sender<WsEvent>,
}

/// One subscriber's receivers for both [`Fanout`] lanes.
pub struct Subscription {
    pub control: tokio::sync::broadcast::Receiver<WsEvent>,
    pub stream: tokio::sync::broadcast::Receiver<WsEvent>,
}

impl Fanout {
    const CONTROL_CAP: usize = 1024;
    const STREAM_CAP: usize = 256;

    pub fn new() -> Self {
        Self {
            control: tokio::sync::broadcast::channel(Self::CONTROL_CAP).0,
            stream: tokio::sync::broadcast::channel(Self::STREAM_CAP).0,
        }
    }

    /// Broadcast `ev` on its lane. Errors only when no one is subscribed.
    pub fn send(
        &self,
        ev: WsEvent,
    ) -> Result<usize, tokio::sync::broadcast::error::SendError<WsEvent>> {
        match ev {
            WsEvent::Changed | WsEvent::Log { .. } | WsEvent::SkimSpots { .. } => {
                self.control.send(ev)
            }
            WsEvent::Wideband { .. } | WsEvent::Audio { .. } => self.stream.send(ev),
        }
    }

    pub fn subscribe(&self) -> Subscription {
        Subscription {
            control: self.control.subscribe(),
            stream: self.stream.subscribe(),
        }
    }
}

impl Default for Fanout {
    fn default() -> Self {
        Self::new()
    }
}

/// Tunable knobs for the spectrum pipeline.
#[derive(Debug, Clone, Copy)]
pub struct HubConfig {
    /// Display bin count (1024 in the MVP).
    pub wideband_bins: usize,
    /// Number of 2048-sample blocks to accumulate per FFT. Must be power of 2.
    pub accumulate_blocks: usize,
}

impl Default for HubConfig {
    fn default() -> Self {
        Self {
            wideband_bins: 1024,
            accumulate_blocks: 8,
        }
    }
}

#[derive(Debug)]
struct Session {
    pub ctrl: Hl2,
    pub started: bool,
    pub rx_count: u8,
    pub sample_format: SampleFormat,
    pub tuning: BTreeMap<u8, u32>,
    pub lna_gain_db: i8,
    pub oc_bits: u8,
    /// The band row currently driving `oc_bits` (set by
    /// [`Radio::apply_filters`]).
    pub active_band: Option<Band>,
    pub device: DiscoveryInfo,
    /// Virtual receivers, one per (user, slot).
    vrx: std::collections::BTreeMap<(ClientId, u8), VrxTask>,
    /// Per-slot shared Overlap-Save FFT channelizer + digital auto-decoders.
    /// One [`SlotAutoBank`] per slot shares a single wideband `ImpulseBlanker`
    /// and forward FFT across every in-window digital target (FT8, FT4, JS8,
    /// WSPR, FST4, Q65).
    auto: std::collections::BTreeMap<u8, SlotAutoBank>,
    /// Per-slot skimmers (CW, RTTY, PSK) — part of auto decode: started
    /// alongside a slot's [`AutoTask`]s when its window overlaps a stretch
    /// of band they cover, torn down with them (see [`crate::skim`]). Unlike
    /// auto targets they never pin the NCO.
    skim: std::collections::BTreeMap<u8, SkimTask>,
}

/// A running virtual-receiver pipeline, demodulating one RX slot (optionally
/// at a non-zero NCO offset).
struct VrxTask {
    /// The currently active receiver configuration, echoed in
    pub state: VrxState,
    /// Live `offset_hz` (target − NCO), read by the decode threads so decode
    /// rows and PSK spots follow in-place offset moves.
    offset: std::sync::Arc<std::sync::atomic::AtomicI32>,
    pub buf: BufSinkHandle,
    /// Stop flag shared with the demod std thread. Set on stop/torn-down.
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Mute flag shared with the audio fan-out task. Set via
    /// `ClientCmd::SetVrxMute`; while true the fan-out drains + discards
    muted: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// The demod std thread — owns the `VirtualReceiver` and reads the
    /// shared `BasebandRing` it was spawned against. `JoinHandle` lets
    /// `stop` flush + join. The hub re-spawns this whole task whenever the
    /// slot's activation changes (see `rebind_vrx_on_activate`) — we do
    /// NOT need to track the captured ring here; the library's own
    /// `Hl2::is_slot_active` tells the hub whether the slot is currently
    /// activated, and that is the only activation state the idempotency
    /// checks need.
    demod: Option<std::thread::JoinHandle<()>>,
    /// A pending (offset / BW / gain) for the running vrx
    retune_req: std::sync::Arc<std::sync::Mutex<Option<RetuneReq>>>,
    /// The coalescing tokio fan-out task that drains `buf` and broadcasts
    /// `WsEvent::Audio` frames. Aborted on stop.
    fanout: Option<tokio::task::JoinHandle<()>>,
    /// Digital-mode decode thread (FT8 / JS8 / FT4 / WSPR / FST4 / Q65), if
    /// this VRX is in a digital mode.
    decode: Option<DecodeTask>,
}

/// A request to **modify a running [`VrxTask`] in place**
///
/// * `offset_hz` — vrx offset relative to NCO
/// * `bw_hz` — the channel-select bandwidth (Hz).
/// * `gain_db` — the playback gain on top of the AGC (dB).
#[derive(Debug, Clone, Copy, PartialEq)]
struct RetuneReq {
    offset_hz: i32,
    bw_hz: u32,
    gain_db: f32,
}

/// Stack size for a mode-decode thread (FT8/JS8): deep DSP frame chains
/// (FFT plans + multi-MB complex temporaries) have overflowed a Rocket
/// worker's default 8 MiB stack once, so the decode threads get their own
/// generous stack.
const MODE_DECODE_THREAD_STACK: usize = 32 * 1024 * 1024; // 32 MiB

/// A dedicated std-thread mode decoder (FT8/JS8 slot decode).
///
/// A mode decode burst runs the full window through many large FFTs + the
/// LDPC/BP stack (tens of MB of temporaries, several seconds of CPU on a
/// busy slot); running it inline on a Rocket worker thread starves the
/// fan-out / WS delivery paths that share that worker (spectrum + audio
/// lag in the UI), and large DSP frame chains have overflowed a worker's
/// stack before. The decode therefore lives on its own std thread with a
/// generous stack — exactly like the demod thread — and the thread is
/// parked (not joined) while it sleeps between 1 s ticks, so `stop` is a
/// flag + bounded `thread::join`.
struct DecodeTask {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// Per-slot NCO (Hz, `0` = untuned), mirrored from `Session::tuning` so the
/// decode threads can stamp spots without taking the session lock.
#[derive(Debug, Default)]
struct SlotNcos([std::sync::atomic::AtomicU32; 1 + hl2::protocol::MAX_RX as usize]);

impl SlotNcos {
    fn get(&self, slot: u8) -> u32 {
        self.0
            .get(slot as usize)
            .map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn set(&self, slot: u8, hz: u32) {
        if let Some(a) = self.0.get(slot as usize) {
            a.store(hz, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn clear(&self) {
        for a in &self.0 {
            a.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Where a decode thread's rows get their RF reference (the passband centre
/// they were decoded against; `0` = untuned, no spots).
#[derive(Debug, Clone)]
enum RfRef {
    /// A user receiver: the slot's live NCO plus the receiver's live offset
    /// (both move in place on a retune or a drag).
    Vrx {
        ncos: std::sync::Arc<SlotNcos>,
        slot: u8,
        offset: std::sync::Arc<std::sync::atomic::AtomicI32>,
    },
    /// An auto-decode channel: built for one dial and stopped before its slot
    /// is retuned, so every row it produces was received at that dial.
    Fixed { dial_hz: u32, offset_hz: i32 },
}

impl RfRef {
    /// Offset from the slot NCO, for the row's [`VrxState`].
    fn offset_hz(&self) -> i32 {
        match self {
            Self::Vrx { offset, .. } => offset.load(std::sync::atomic::Ordering::Relaxed),
            Self::Fixed { offset_hz, .. } => *offset_hz,
        }
    }

    fn rf_hz(&self) -> u32 {
        match self {
            Self::Vrx { ncos, slot, offset } => {
                let nco = ncos.get(*slot);
                if nco == 0 {
                    return 0;
                }
                let off = offset.load(std::sync::atomic::Ordering::Relaxed);
                (nco as i64 + off as i64).max(0) as u32
            }
            Self::Fixed { dial_hz, .. } => *dial_hz,
        }
    }
}

/// One digital-mode monitor inside a slot's shared [`SlotAutoBank`].
struct AutoEntry {
    pub mode: AutoMode,
    pub freq_hz: u32,
    decode: DecodeTask,
}

/// Shared Overlap-Save FFT channelizer + decode tasks for one auto-decoding RX
/// slot. Replaces N independent full-rate polyphase threads with ONE wideband
/// [`ImpulseBlanker`] + ONE forward FFT per slot, slicing 12 kHz USB channels
/// for every in-window digital target (FT8, FT4, JS8, WSPR, FST4, Q65).
struct SlotAutoBank {
    entries: Vec<AutoEntry>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    channelizer: Option<std::thread::JoinHandle<()>>,
    /// Dedicated NFM demod threads for FM auto-decode targets (e.g. 2 m APRS).
    fm_demods: Vec<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for SlotAutoBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotAutoBank")
            .field("entries", &self.entries.len())
            .finish_non_exhaustive()
    }
}

impl SlotAutoBank {
    /// Raise every stop flag (channelizer + FM demods + decoders) without
    /// joining, so nothing consumes baseband past this point; `retire` joins later.
    fn signal_stop(&self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for e in &self.entries {
            e.decode
                .stop
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn stop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for e in &mut self.entries {
            e.decode.stop();
        }
        if let Some(ch) = self.channelizer.take() {
            let _ = ch.join();
        }
        for th in self.fm_demods.drain(..) {
            let _ = th.join();
        }
    }
}

impl std::ops::Drop for SlotAutoBank {
    fn drop(&mut self) {
        self.stop();
    }
}

impl DecodeTask {
    fn stop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for DecodeTask {
    fn drop(&mut self) {
        self.stop();
    }
}

impl std::fmt::Debug for VrxTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VrxTask")
            .field("state", &self.state)
            .field("buf.len", &self.buf.len())
            .finish_non_exhaustive()
    }
}

impl VrxTask {
    fn stop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(t) = self.fanout.take() {
            t.abort();
        }
        if let Some(mut t) = self.decode.take() {
            t.stop();
        }
        if let Some(t) = self.demod.take() {
            let _ = t.join();
        }
    }
}

/// Tear pipelines down on the blocking pool, without awaiting.
///
/// Dropping an [`AutoTask`] / [`VrxTask`] stops it, which **joins** its
/// decode threads — up to several seconds if one is mid-burst (longer with
/// many decoders competing for CPU). Doing that inline in an `async` command
/// handler blocks a runtime worker and delays every later command, so
/// handlers hand the drained pipelines here instead. Each pipeline's demod
/// thread exits within one block once its stop flag is set, so a replacement
/// built immediately afterwards does not overlap it for long.
fn retire<T: Send + 'static>(pipelines: T) {
    tokio::task::spawn_blocking(move || drop(pipelines));
}

impl std::ops::Drop for VrxTask {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Session {
    /// What occupies `slot`'s window, as absolute frequency spans: every
    /// receiver (except `exclude`'s) and every running auto-decode target.
    /// Empty while the slot is untuned (nothing can be "kept" in a window
    /// that doesn't exist yet).
    fn slot_spans(&self, slot: u8, exclude: Option<&ClientId>) -> Vec<Span> {
        let Some(nco) = self.tuning.get(&slot).copied().filter(|n| *n != 0) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for ((owner, sl), v) in &self.vrx {
            if *sl == slot && exclude != Some(owner) {
                out.push(Span {
                    center: nco as i64 + v.state.offset_hz as i64,
                    half: v.state.bw_hz.max(1) as i64,
                });
            }
        }
        if let Some(bank) = self.auto.get(&slot) {
            for t in &bank.entries {
                out.push(Span {
                    center: t.freq_hz as i64,
                    half: AUTO_TARGET_HALF_HZ,
                });
            }
        }
        out
    }

    /// The state as seen by `client` (its own receivers in `vrx`, everyone
    /// else's in `other_vrx`) displaying `src`, with that connection's
    /// S-meter `level` = `(slot, level dB, floor dB)`. `client: None` puts
    /// every receiver in `other_vrx`.
    fn shared_state(
        &self,
        state_at: u64,
        src: &SpectrumSource,
        speed_hz: u32,
        client: Option<&ClientId>,
        level: Option<(u8, f64, f64)>,
    ) -> SharedState {
        let status = self.ctrl.status();
        let mut vrx_levels = std::collections::BTreeMap::new();
        let mut vrx_floors = std::collections::BTreeMap::new();
        if let Some((slot, lev, fl)) = level {
            vrx_levels.insert(slot, lev);
            vrx_floors.insert(slot, fl);
        }
        let mut vrx = BTreeMap::new();
        let mut other_vrx: BTreeMap<u8, Vec<VrxState>> = BTreeMap::new();
        for ((owner, slot), t) in &self.vrx {
            if client == Some(owner) {
                vrx.insert(*slot, t.state);
            } else {
                other_vrx.entry(*slot).or_default().push(t.state);
            }
        }
        SharedState {
            started: self.started,
            rx_count: self.rx_count,
            speeds_hz: self.ctrl.supported_speeds_hz().to_vec(),
            tuning: self.tuning.clone(),
            sample_format: self.sample_format,
            adc_sample_rate_hz: 76_800_000,
            speed_hz,
            lna_gain_db: self.lna_gain_db,
            oc_bits: self.oc_bits,
            filter_bank: FilterBank::default(), // filled by `Radio::state_view`
            active_band: self.active_band,
            transverter_offset_hz: 0, // filled by `Radio::state_view`
            spectrum_source: src.clone(),
            state_at,
            spectrum_center_hz: spectrum_center(&self.tuning, src),
            spectrum_span_hz: spectrum_span(src, speed_hz),
            vrx,
            other_vrx,
            vrx_levels,
            vrx_floors,
            temperature_c: status.temperature_c(),
            adc_overload_events: status.adc_overload_events,
            radio: None, // filled by `Radio::snapshot`
            auto_monitors: self
                .auto
                .iter()
                .map(|(&slot, bank)| {
                    (
                        slot,
                        bank.entries
                            .iter()
                            .map(|t| AutoMonitor {
                                slot,
                                mode: auto_to_vrx_mode(t.mode),
                                freq_hz: t.freq_hz,
                            })
                            .collect::<Vec<_>>(),
                    )
                })
                .collect(),
            skimmers: self
                .skim
                .iter()
                .filter_map(|(&slot, task)| {
                    let nco = self.tuning.get(&slot).copied()?;
                    let cov = task.coverage(nco, speed_hz);
                    (!cov.is_empty()).then_some((slot, cov))
                })
                .collect(),
        }
    }
}

/// Half-width (Hz) an auto-decode target needs inside its slot's window:
/// a digital sub-band is ~3 kHz above the dial, kept on both sides so a
/// window edge never clips it.
const AUTO_TARGET_HALF_HZ: i64 = 3_000;
/// Usable fraction of the EP6 window for an auto-decode channel. Past
/// ±0.45·fs the DDC filters roll off and the channelizer's circular FFT bins
/// wrap to the opposite edge, so a channel there decodes signals from the
/// other end of the window under this dial's label. Same guard as the
/// skimmers (`crate::skim`).
const AUTO_EDGE_FRAC: f64 = 0.45;
/// Audio an auto-decode channel carries above its dial (Hz): the
/// channelizer's analytic USB prototype passes ≈ 50–3450 Hz.
const AUTO_CHANNEL_TOP_HZ: i64 = 3_500;

/// Whether an auto-decode channel on `dial_hz` has its whole passband inside
/// the usable part of the ±`speed_hz`/2 window around `nco_hz`.
fn auto_target_fits(nco_hz: u32, speed_hz: u32, dial_hz: u32) -> bool {
    let usable = (speed_hz as f64 * AUTO_EDGE_FRAC) as i64;
    let lo = dial_hz as i64 - nco_hz as i64;
    lo >= -usable && lo + AUTO_CHANNEL_TOP_HZ <= usable
}

/// Every auto mode's known dials that [`auto_target_fits`] `nco_hz`'s window.
fn auto_targets(nco_hz: u32, speed_hz: u32) -> Vec<(AutoMode, u32)> {
    let mut out = Vec::new();
    for &m in AUTO_MODES {
        for &f in m.known_freqs() {
            if auto_target_fits(nco_hz, speed_hz, f) {
                out.push((m, f));
            }
        }
    }
    out
}
/// Half-width (Hz) assumed for my receiver when it does not exist yet.
const DEFAULT_RX_HALF_HZ: i64 = 3_000;

/// An absolute frequency span that must stay inside a slot's EP6 window:
/// `center ± half` Hz.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Span {
    center: i64,
    half: i64,
}

fn fits(nco: i64, half_window: i64, sp: &Span) -> bool {
    (sp.center - nco).abs() + sp.half <= half_window
}

/// The offset that puts a receiver (`half` Hz wide each side) on `freq_hz`
/// in the ±`half_window` window around `nco`; `None` when it doesn't fit. A
/// receiver tune never moves the NCO: that is what `ClientCmd::Tune` is for.
fn window_offset(nco: u32, half_window: i64, freq_hz: u32, half: i64) -> Option<i32> {
    let me = Span {
        center: freq_hz as i64,
        half,
    };
    fits(nco as i64, half_window, &me).then_some((me.center - nco as i64) as i32)
}

/// Move a running receiver's offset in place (no rebuild), keeping bw/gain.
fn set_vrx_offset(v: &mut VrxTask, offset_hz: i32) {
    if v.state.offset_hz == offset_hz {
        return;
    }
    v.state.offset_hz = offset_hz;
    v.offset
        .store(offset_hz, std::sync::atomic::Ordering::Relaxed);
    *v.retune_req.lock().unwrap() = Some(RetuneReq {
        offset_hz,
        bw_hz: v.state.bw_hz,
        gain_db: v.state.gain_db,
    });
}

fn slot_busy_msg(slot: u8, freq_hz: u32) -> String {
    format!(
        "RX{slot} is shared: {:.3} MHz would push another receiver or an auto-decoder out of its window",
        freq_hz as f64 / 1e6
    )
}

fn outside_window_msg(slot: u8, freq_hz: u32, nco: u32, half_window: i64) -> String {
    format!(
        "{:.3} MHz is outside RX{slot}'s window ({:.3}–{:.3} MHz); tune the NCO to move the window",
        freq_hz as f64 / 1e6,
        (nco as i64 - half_window) as f64 / 1e6,
        (nco as i64 + half_window) as f64 / 1e6,
    )
}

/// The highest tuned frequency (Hz): the largest non-zero slot NCO or any
/// `extra` absolute frequency (receivers, auto-decode targets). `None` when
/// nothing is tuned.
fn highest_tuned_hz(
    tuning: &BTreeMap<u8, u32>,
    extra: impl IntoIterator<Item = u32>,
) -> Option<u32> {
    tuning
        .values()
        .copied()
        .chain(extra)
        .filter(|&f| f != 0)
        .max()
}

/// The state of a radio with no session (stopped / never started).
fn idle_state(state_at: u64, src: &SpectrumSource, speed_hz: u32) -> SharedState {
    let mut st = SharedState::new(0);
    st.speed_hz = speed_hz;
    st.lna_gain_db = DEFAULT_LNA_GAIN_DB;
    st.spectrum_source = src.clone();
    st.state_at = state_at;
    st.spectrum_span_hz = spectrum_span(src, speed_hz);
    st
}

/// The NCO the currently-selected spectrum source is centred on, in Hz.
fn spectrum_center(tuning: &BTreeMap<u8, u32>, src: &SpectrumSource) -> Option<u32> {
    match src {
        SpectrumSource::Ep6 { slot } => tuning.get(slot).copied(),
        SpectrumSource::Ep4 => tuning.values().next().copied(),
    }
}

/// Total displayed baseband bandwidth (Hz) for the current source: the DDC
/// rate (`speed_hz`) for EP6, the ADC clock for EP4.
fn spectrum_span(src: &SpectrumSource, speed_hz: u32) -> u32 {
    match src {
        SpectrumSource::Ep6 { .. } => speed_hz,
        SpectrumSource::Ep4 => ADC_CLOCK_HZ,
    }
}

/// One physical HL2 the server manages: its session (when started), fan-out,
/// spectrum pipeline and receivers. Lives in [`RadioHub::radios`] from the
/// first time it is selected or started, and keeps running across client
/// selection changes.
#[derive(Clone)]
pub struct Radio {
    cfg: HubConfig,
    /// The radio's IP; `start_cmd` connects here.
    addr: IpAddr,
    session: std::sync::Arc<Mutex<Option<Session>>>,
    /// Last discovery result, shared with the [`RadioHub`] (start folds the
    /// in-service device identity back in).
    last_devices: std::sync::Arc<Mutex<Vec<DiscoveryInfo>>>,
    fanout: std::sync::Arc<Fanout>,
    task: std::sync::Arc<std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>>,
    /// Monotonic revision, bumped once per applied command. Shared by every
    /// radio so it stays monotonic when a client switches radios. Stamped into
    /// `SharedState::state_at` so UI clients can discard out-of-order
    /// snapshots (last-writer-wins without a lock).
    state_rev: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// How many connections display each spectrum source (indexed by
    /// [`src_key`]). `run_spectral` only computes sources with demand > 0.
    spectrum_demand: std::sync::Arc<std::sync::Mutex<[usize; SPECTRUM_SOURCES]>>,
    /// Open connections per user viewing this radio. When a user's count
    /// drops to 0 its virtual receivers are torn down (`drop_user`).
    viewers: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<ClientId, usize>>>,
    /// PSK Reporter sink (spot queue + station identity + send bookkeeping),
    /// shared with the `pskrep_hook` UDP send task. The hub appends
    /// spot-able FT8/JS8 decodes into it (see `spawn_ft8_decode` /
    /// `spawn_js8_decode`) and the
    /// send task drains + transmits; both live for the whole process.
    pskrep: crate::pskrep_hook::SharedPsk,
    /// Shared KISS-over-TCP TNC broadcast bus (no-op when `HL2_KISS_ADDR` unset).
    kiss_tnc: KissTnc,
    /// Shared VARA HF TCP TNC bus (no-op when `HL2_VARA_TNC_ADDR` unset).
    vara_tnc: VaraTnc,
    /// Per-receiver DDC rate in Hz (48k/96k/192k/384k) — the single source of
    /// truth for the radio's C1 SPEED, every demod's `source_rate_hz` (demod
    /// threads hold a clone and follow it, see `follow_speed`) and the EP6
    /// spectrum span. Settable while stopped; used at the next Start.
    speed_hz: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Lock-free mirror of each slot's NCO for the decode threads' spots.
    slot_ncos: std::sync::Arc<SlotNcos>,
    /// Band → RX relay table used by [`Radio::apply_filters`] to pick the
    /// open-collector mask from the highest tuned frequency. Survives Stop;
    /// seeded by `Start { config }`, replaced by `SetFilterBank`.
    filter_bank: std::sync::Arc<std::sync::Mutex<FilterBank>>,
    /// Additive transverter LO offset in Hz (`RF = IF + offset`). Survives
    /// Stop; seeded by `Start { config }`, replaced by `SetTransverterOffset`.
    transverter_offset_hz: std::sync::Arc<std::sync::atomic::AtomicU32>,
}

impl Radio {
    fn new(
        cfg: HubConfig,
        addr: IpAddr,
        last_devices: std::sync::Arc<Mutex<Vec<DiscoveryInfo>>>,
        state_rev: std::sync::Arc<std::sync::atomic::AtomicU64>,
        pskrep: crate::pskrep_hook::SharedPsk,
        kiss_tnc: KissTnc,
        vara_tnc: VaraTnc,
    ) -> Self {
        let fanout = Fanout::new();
        Self {
            cfg,
            addr,
            session: std::sync::Arc::new(Mutex::new(None)),
            last_devices,
            fanout: std::sync::Arc::new(fanout),
            task: std::sync::Arc::new(std::sync::Mutex::new(None)),
            state_rev,
            spectrum_demand: std::sync::Arc::new(std::sync::Mutex::new([0; SPECTRUM_SOURCES])),
            viewers: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            pskrep,
            kiss_tnc,
            vara_tnc,
            speed_hz: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(
                SharedState::DEFAULT_SPEED_HZ as u64,
            )),
            slot_ncos: std::sync::Arc::new(SlotNcos::default()),
            filter_bank: std::sync::Arc::new(std::sync::Mutex::new(FilterBank::default())),
            transverter_offset_hz: std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0)),
        }
    }

    pub fn subscribe(&self) -> Subscription {
        self.fanout.subscribe()
    }

    /// The radio's IP.
    pub fn addr(&self) -> IpAddr {
        self.addr
    }

    /// `true` while this radio has a started session.
    pub async fn is_started(&self) -> bool {
        self.session
            .lock()
            .await
            .as_ref()
            .is_some_and(|s| s.started)
    }

    /// A connection of `client` starts viewing this radio, displaying `src`.
    pub fn join(&self, client: &ClientId, src: &SpectrumSource) {
        *self
            .viewers
            .lock()
            .unwrap()
            .entry(client.clone())
            .or_insert(0) += 1;
        self.spectrum_demand.lock().unwrap()[src_key(src)] += 1;
    }

    /// A connection of `client` that displayed `src` stops viewing this
    /// radio. The user's receivers go when its last connection leaves.
    pub fn leave(&self, client: &ClientId, src: &SpectrumSource) {
        {
            let mut d = self.spectrum_demand.lock().unwrap();
            let k = src_key(src);
            d[k] = d[k].saturating_sub(1);
        }
        let gone = {
            let mut v = self.viewers.lock().unwrap();
            match v.get_mut(client) {
                Some(n) if *n > 1 => {
                    *n -= 1;
                    false
                }
                Some(_) => {
                    v.remove(client);
                    true
                }
                None => false,
            }
        };
        if gone {
            let me = self.clone();
            let client = client.clone();
            tokio::spawn(async move { me.drop_user(&client).await });
        }
    }

    /// A connection switches the spectrum source it displays.
    pub fn move_demand(&self, from: &SpectrumSource, to: &SpectrumSource) {
        let mut d = self.spectrum_demand.lock().unwrap();
        let (a, b) = (src_key(from), src_key(to));
        d[a] = d[a].saturating_sub(1);
        d[b] += 1;
    }

    /// Tear down every receiver of `client`, unless it came back meanwhile
    /// (a page reload reconnects before this runs).
    async fn drop_user(&self, client: &ClientId) {
        let drained: Vec<VrxTask> = {
            let mut guard = self.session.lock().await;
            if self.viewers.lock().unwrap().contains_key(client) {
                return;
            }
            match guard.as_mut() {
                Some(s) => {
                    let keys: Vec<(ClientId, u8)> =
                        s.vrx.keys().filter(|(c, _)| c == client).cloned().collect();
                    keys.into_iter().filter_map(|k| s.vrx.remove(&k)).collect()
                }
                None => Vec::new(),
            }
        };
        if drained.is_empty() {
            return;
        }
        if std::env::var("HL2_DEBUG").is_ok() {
            eprintln!(
                "[HUB] user {client} left {}: {} vrx torn down",
                self.addr,
                drained.len()
            );
        }
        retire(drained);
        self.apply_filters().await;
        self.state_rev
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _ = self.fanout.send(WsEvent::Changed);
    }

    /// The state as one connection sees it: `client`'s receivers, the
    /// `src` it displays and its S-meter `level`.
    pub async fn render(
        &self,
        client: &ClientId,
        src: &SpectrumSource,
        level: Option<(u8, f64, f64)>,
    ) -> SharedState {
        self.state_view(Some(client), src, level).await.0
    }

    async fn state_view(
        &self,
        client: Option<&ClientId>,
        src: &SpectrumSource,
        level: Option<(u8, f64, f64)>,
    ) -> (SharedState, Option<Hl2>) {
        let rev = self.state_rev.load(std::sync::atomic::Ordering::Relaxed);
        let speed_hz = self.speed_hz.load(std::sync::atomic::Ordering::Relaxed) as u32;
        let guard = self.session.lock().await;
        let (mut st, ctrl) = match guard.as_ref() {
            Some(s) => (
                s.shared_state(rev, src, speed_hz, client, level),
                Some(s.ctrl.clone()),
            ),
            None => (idle_state(rev, src, speed_hz), None),
        };
        drop(guard);
        if !st.started {
            // Not running: go by the latest discovery (the gateware may have
            // changed since the last session).
            let devs = self.last_devices.lock().await;
            if let Some(d) = devs.iter().find(|d| device_ip(d) == self.addr) {
                st.rx_count = d.rx_count.min(hl2::protocol::MAX_RX);
                st.speeds_hz = device_speeds_hz(d).to_vec();
            }
        }
        st.filter_bank = *self.filter_bank.lock().unwrap();
        st.transverter_offset_hz = self
            .transverter_offset_hz
            .load(std::sync::atomic::Ordering::Relaxed);
        st.radio = Some(self.addr.to_string());
        (st, ctrl)
    }

    /// Apply a command for `client` and return its response. Every
    /// connection viewing the radio is told to re-render (`Changed`); the
    /// caller sends the response (re-rendered for the requester) back.
    pub async fn handle_cmd(&self, id: u64, cmd: &ClientCmd, client: &ClientId) -> ServerResponse {
        if std::env::var("HL2_DEBUG").is_ok() {
            eprintln!("[HUB] cmd id={id} client={client} : {cmd:?}");
        }
        let _prev_rev = self
            .state_rev
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let t0 = std::time::Instant::now();
        let resp = match cmd {
            // Connection- / manager-level commands are handled in `ws.rs` /
            // `RadioHub::dispatch`; answer with the state rather than panic.
            ClientCmd::Discover
            | ClientCmd::Select { .. }
            | ClientCmd::SetSpectrumSource { .. } => self.state_cmd(id).await,
            ClientCmd::Start {
                initial_tuning,
                config,
            } => self.start_cmd(id, initial_tuning, config).await,
            ClientCmd::Stop => self.stop_cmd(id).await,
            ClientCmd::Tune { slot, freq_hz } => self.tune_cmd(id, *slot, *freq_hz, client).await,
            ClientCmd::TuneVrx { slot, freq_hz } => {
                self.tune_vrx_cmd(id, *slot, *freq_hz, client).await
            }
            ClientCmd::SetLnaGain { gain_db } => self.set_lna_gain_cmd(id, *gain_db).await,
            ClientCmd::SetFilterBank { bank } => self.set_filter_bank_cmd(id, bank).await,
            ClientCmd::SetTransverterOffset { offset_hz } => {
                self.set_transverter_offset_cmd(id, *offset_hz).await
            }
            ClientCmd::SetSpeed { speed_hz } => self.set_speed_cmd(id, *speed_hz).await,
            ClientCmd::SetVrx { cfg } => self.set_vrx_cmd(id, cfg, client).await,
            ClientCmd::SetVrxMute { slot, muted } => {
                self.set_vrx_mute_cmd(id, *slot, *muted, client).await
            }
            ClientCmd::SetVrxOff { slot } => self.set_vrx_off_cmd(id, *slot, client).await,
            ClientCmd::State => self.state_cmd(id).await,
            ClientCmd::AutoDecode { slot, enabled } => {
                self.auto_decode_cmd(id, *slot, *enabled).await
            }
        };
        let took = t0.elapsed();
        if took >= std::time::Duration::from_secs(1) {
            eprintln!(
                "[HUB] slow command id={id} ({:.1}s): {cmd:?}",
                took.as_secs_f32()
            );
        }
        // Anything that can move a tuned frequency (or the table itself)
        // re-derives the filter relays.
        if matches!(
            cmd,
            ClientCmd::Start { .. }
                | ClientCmd::Tune { .. }
                | ClientCmd::TuneVrx { .. }
                | ClientCmd::SetVrx { .. }
                | ClientCmd::SetVrxOff { .. }
                | ClientCmd::AutoDecode { .. }
                | ClientCmd::SetFilterBank { .. }
                | ClientCmd::SetTransverterOffset { .. }
        ) {
            self.apply_filters().await;
        }
        let _ = self.fanout.send(WsEvent::Changed);
        resp
    }

    /// Pick the RX open-collector relays from the filter table: the band of
    /// the **highest** tuned frequency (any slot NCO, receiver or
    /// auto-decode target) selects the row. Nothing tuned → all relays off.
    /// Runs under the session lock so concurrent lanes can't apply a stale
    /// mask after a newer one.
    async fn apply_filters(&self) {
        let bank = *self.filter_bank.lock().unwrap();
        let mut guard = self.session.lock().await;
        let Some(s) = guard.as_mut().filter(|s| s.started) else {
            return;
        };
        let extra = s
            .vrx
            .iter()
            .filter_map(|((_, slot), v)| {
                let nco = *s.tuning.get(slot)? as i64;
                u32::try_from(nco + v.state.offset_hz as i64).ok()
            })
            .chain(
                s.auto
                    .values()
                    .flat_map(|bank| bank.entries.iter().map(|t| t.freq_hz)),
            )
            .collect::<Vec<_>>();
        let band = highest_tuned_hz(&s.tuning, extra).map(Band::for_freq);
        let mask = band.map_or(0, |b| bank.rx_mask(b));
        s.active_band = band;
        if s.oc_bits != mask {
            if std::env::var("HL2_DEBUG").is_ok() {
                eprintln!(
                    "[HUB] oc bits → 0x{mask:02x} ({})",
                    band.map_or("none", Band::label)
                );
            }
            s.ctrl.set_oc_bits(mask).await;
            s.oc_bits = s.ctrl.oc_bits().await;
        }
    }

    /// Snapshot the shared radio state (no per-user view). Command handlers
    /// use it for their responses; `ws.rs` re-renders the state for the
    /// requesting connection before sending.
    async fn snapshot(&self) -> (SharedState, Option<Hl2>) {
        self.state_view(None, &SpectrumSource::Ep4, None).await
    }

    async fn start_cmd(
        &self,
        id: u64,
        initial_tuning: &Option<BTreeMap<u8, u32>>,
        config: &Option<RadioConfig>,
    ) -> ServerResponse {
        {
            let guard = self.session.lock().await;
            if let Some(s) = guard.as_ref() {
                if s.started {
                    drop(guard);
                    let (state, _) = self.snapshot().await;
                    return ServerResponse::ok(id, &state);
                }
            }
        }

        // The starting user's settings win: speed must be in place before
        // `start_with_speed`, the table before `apply_filters`.
        if let Some(cfg) = config {
            let bits = hl2::protocol::speed_bits_for_khz(cfg.speed_hz / 1000);
            self.speed_hz.store(
                hl2::protocol::hz_for_speed_bits(bits) as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            *self.filter_bank.lock().unwrap() = cfg.filter_bank;
            self.transverter_offset_hz.store(
                cfg.transverter_offset_hz,
                std::sync::atomic::Ordering::Relaxed,
            );
        }

        let (state0, _) = self.snapshot().await;
        let addr = self.addr;

        let speed_hz = self.speed_hz.load(std::sync::atomic::Ordering::Relaxed) as u32;
        match Hl2::start_with_speed(addr, speed_hz).await {
            Ok((ctrl, ev_rx, info)) => {
                // The gateware may lack the wanted rate; everything downstream
                // must follow the one actually streaming.
                self.speed_hz
                    .store(info.speed_hz as u64, std::sync::atomic::Ordering::Relaxed);
                let sample_format = match info.sample_format {
                    hl2::protocol::data::SampleFormat::Sample12 => SampleFormat::Sample12,
                    hl2::protocol::data::SampleFormat::Sample16 => SampleFormat::Sample16,
                };
                // Capture the in-service radio's identity now: it will NOT
                // respond to further discovery broadcasts while streaming
                let last_dev = self.last_devices.lock().await.clone();
                let device = session_device(
                    addr,
                    &last_dev,
                    info.rx_count,
                    sample_format == SampleFormat::Sample16,
                    info.gateware,
                );
                {
                    let mut lg = self.last_devices.lock().await;
                    let ip_bytes = device.ip;
                    if let Some(ex) = lg.iter_mut().find(|d| d.ip == ip_bytes) {
                        *ex = device.clone();
                    } else {
                        lg.push(device.clone());
                    }
                }
                if let Some(cfg) = config {
                    if let Err(e) = ctrl.set_lna_gain(cfg.lna_gain_db).await {
                        eprintln!("start: set LNA {} dB failed: {e}", cfg.lna_gain_db);
                    }
                }
                let mut session = Session {
                    ctrl: ctrl.clone(),
                    started: true,
                    rx_count: info.rx_count as u8,
                    sample_format,
                    tuning: BTreeMap::new(),
                    lna_gain_db: ctrl.lna_gain().await,
                    oc_bits: ctrl.oc_bits().await,
                    active_band: None,
                    device,
                    vrx: std::collections::BTreeMap::new(),
                    auto: std::collections::BTreeMap::new(),
                    skim: std::collections::BTreeMap::new(),
                };

                self.slot_ncos.clear();
                let offset = self
                    .transverter_offset_hz
                    .load(std::sync::atomic::Ordering::Relaxed);
                if let Some(t) = initial_tuning {
                    for (&slot, &freq) in t {
                        let Some(if_hz) = hl2_common::rf_to_if(freq, offset) else {
                            eprintln!(
                                "tune slot={slot} skipped: {freq} Hz below transverter offset {offset} Hz"
                            );
                            continue;
                        };
                        if let Err(e) = session.ctrl.tune(slot, if_hz).await {
                            eprintln!("tune slot={slot} failed: {e}");
                        } else {
                            session.tuning.insert(slot, freq);
                            self.slot_ncos.set(slot, freq);
                        }
                    }
                }

                *self.session.lock().await = Some(session);

                // (Re)spawn the spectrum pipeline task, aborting any prior one.
                if let Some(old) = self.task.lock().unwrap().take() {
                    old.abort();
                }
                let cfg = self.cfg;
                let fanout = self.fanout.clone();
                let demand = self.spectrum_demand.clone();
                let spec_ctrl = ctrl.clone();
                let spec_session = self.session.clone();
                let spec_fmt = info.sample_format;
                let handle = tokio::spawn(async move {
                    run_spectral(
                        cfg,
                        ev_rx,
                        fanout,
                        demand,
                        spec_ctrl,
                        spec_session,
                        spec_fmt,
                    )
                    .await
                });
                *self.task.lock().unwrap() = Some(handle);

                let (state, _) = self.snapshot().await;
                ServerResponse::ok(id, &state)
            }
            Err(e) => ServerResponse::err(id, &state0, e.to_string()),
        }
    }

    async fn stop_cmd(&self, id: u64) -> ServerResponse {
        // Copy out what we need then run.
        let ctrl = {
            let guard = self.session.lock().await;
            guard.as_ref().and_then(|s| {
                if s.started {
                    Some(s.ctrl.clone())
                } else {
                    None
                }
            })
        };

        if let Some(ctrl) = ctrl {
            if let Err(e) = ctrl.stop().await {
                eprintln!("stop failed: {e}");
            }
            // Phase 1 — under the session lock, mark stopped + extract the
            // vrx/auto pipelines out of the maps. Holding the lock while we
            // do this is the same as before, but we do NOT call `.stop()`
            // (which joins std threads — a decode thread mid-burst can be
            // 1-3 s) on this phase.
            //
            // Phase 2 — outside the lock, call `.stop()` on each extracted
            // pipeline. Between phases the session lock is released, so
            // other commands (tune, mute, start, another vrx stop) can make
            // progress while we join threads. `snapshot()` re-acquires it
            // once we're done.
            //
            // The extracted pipelines are dropped at the end of the
            // `if let Some(ctrl)` scope; the `Drop` impls for VrxTask /
            // AutoTask are a backstop (idempotent — they `take()` the
            // handles so a double-stop is harmless).
            let mut vrx_drained: Vec<VrxTask> = Vec::new();
            let mut auto_drained: Vec<SlotAutoBank> = Vec::new();
            let mut skim_drained: Vec<SkimTask> = Vec::new();
            {
                let mut guard = self.session.lock().await;
                if let Some(s) = guard.as_mut() {
                    s.started = false;
                    vrx_drained = std::mem::take(&mut s.vrx).into_values().collect();
                    auto_drained = std::mem::take(&mut s.auto).into_values().collect();
                    skim_drained = std::mem::take(&mut s.skim).into_values().collect();
                }
            }
            let vrx_torn = vrx_drained.len();
            let auto_torn = auto_drained.iter().map(|b| b.entries.len()).sum::<usize>();

            // Abort the spectrum task BEFORE phase 2 — it's the pump's
            // consumer; once the pump notices the channel is closed it
            // exits (see `hl2::Hl2::run_loop`), which stops the write-side
            // of every slot's `BasebandRing`. Demod threads see that as a
            // silent ring (0 peeks) and exit on the stop flag's next 500 µs
            // check. (Ordering doesn't matter here — the stop flags below
            // are independent of the pump — but aborting first lets the
            // ring's write side close out before we join the demods.)
            if let Some(t) = self.task.lock().unwrap().take() {
                t.abort();
            }

            // Phase 2 — outside the session lock. Stop each vrx pipeline
            // (each stops its decode threads + demod thread) and then each
            // auto pipeline. Order is vrx-first then auto — purely cosmetic,
            // each pipeline is independent.
            retire((vrx_drained, auto_drained, skim_drained));

            if vrx_torn > 0 && std::env::var("HL2_DEBUG").is_ok() {
                eprintln!("[HUB] {vrx_torn} vrx pipeline(s) torn down (Stop)");
            }
            if auto_torn > 0 && std::env::var("HL2_DEBUG").is_ok() {
                eprintln!("[HUB] {auto_torn} auto pipeline(s) torn down (Stop)");
            }
        }
        let (state, _) = self.snapshot().await;
        ServerResponse::ok(id, &state)
    }

    /// Tune `slot`'s NCO. `client`'s own receiver keeps its offset, so it
    /// moves along with the NCO; everyone else's keeps its absolute frequency.
    /// The NCO is shared: refused when another user's receiver or a running
    /// auto-decode target would leave the new window. Auto-decoders are
    /// rebuilt around it.
    async fn tune_cmd(&self, id: u64, slot: u8, freq_hz: u32, client: &ClientId) -> ServerResponse {
        let (state0, _) = self.snapshot().await;
        if !state0.started {
            return ServerResponse::err(id, &state0, "HL2 not started");
        }
        let half = (self.speed_hz.load(std::sync::atomic::Ordering::Relaxed) / 2) as i64;
        let blocked = {
            let guard = self.session.lock().await;
            guard.as_ref().is_some_and(|s| {
                s.slot_spans(slot, Some(client))
                    .iter()
                    .any(|sp| !fits(freq_hz as i64, half, sp))
            })
        };
        if blocked {
            return ServerResponse::err(id, &state0, slot_busy_msg(slot, freq_hz));
        }
        match self.retune_slot(slot, freq_hz, Some(client)).await {
            Ok(()) => {
                let (state, _) = self.snapshot().await;
                ServerResponse::ok(id, &state)
            }
            Err(e) => ServerResponse::err(id, &state0, e),
        }
    }

    /// Put `client`'s receiver on `slot` at `freq_hz` (absolute) by moving its
    /// offset only: refused when it would leave the slot's window. An untuned
    /// slot has no window yet, so there the NCO is tuned to `freq_hz`.
    async fn tune_vrx_cmd(
        &self,
        id: u64,
        slot: u8,
        freq_hz: u32,
        client: &ClientId,
    ) -> ServerResponse {
        let (state0, _) = self.snapshot().await;
        if !state0.started {
            return ServerResponse::err(id, &state0, "HL2 not started");
        }
        let half = (self.speed_hz.load(std::sync::atomic::Ordering::Relaxed) / 2) as i64;
        // `Err(None)` = untuned slot, `Err(Some(nco))` = outside its window.
        let placed: Result<(), Option<u32>> = {
            let mut guard = self.session.lock().await;
            match guard.as_mut() {
                None => return ServerResponse::err(id, &state0, "HL2 not started"),
                Some(s) => match s.tuning.get(&slot).copied().filter(|n| *n != 0) {
                    None => Err(None),
                    Some(nco) => {
                        let mine = s.vrx.get_mut(&(client.clone(), slot));
                        let my_half = mine
                            .as_ref()
                            .map_or(DEFAULT_RX_HALF_HZ, |v| v.state.bw_hz.max(1) as i64);
                        match window_offset(nco, half, freq_hz, my_half) {
                            Some(off) => {
                                if let Some(v) = mine {
                                    set_vrx_offset(v, off);
                                }
                                Ok(())
                            }
                            None => Err(Some(nco)),
                        }
                    }
                },
            }
        };
        match placed {
            Ok(()) => {}
            Err(Some(nco)) => {
                let msg = outside_window_msg(slot, freq_hz, nco, half);
                return ServerResponse::err(id, &state0, msg);
            }
            Err(None) => {
                if let Err(e) = self.retune_slot(slot, freq_hz, Some(client)).await {
                    return ServerResponse::err(id, &state0, e);
                }
            }
        }
        let (state, _) = self.snapshot().await;
        ServerResponse::ok(id, &state)
    }

    /// Move `slot`'s NCO to `nco_hz`: every receiver on the slot keeps its
    /// absolute frequency (offsets shift in place) except `keep_offset`'s,
    /// which keeps its offset and moves along with the NCO. A newly activated
    /// slot's receivers are re-bound to its dedicated ring, and the slot's
    /// auto-decoders (built NCO-relative) are rebuilt for the new window.
    async fn retune_slot(
        &self,
        slot: u8,
        nco_hz: u32,
        keep_offset: Option<&ClientId>,
    ) -> Result<(), String> {
        let (ctrl, old) = {
            let guard = self.session.lock().await;
            match guard.as_ref().filter(|s| s.started) {
                Some(s) => (s.ctrl.clone(), s.tuning.get(&slot).copied()),
                None => return Err("HL2 not started".into()),
            }
        };
        if old == Some(nco_hz) {
            return Ok(());
        }
        let offset = self
            .transverter_offset_hz
            .load(std::sync::atomic::Ordering::Relaxed);
        let if_hz = hl2_common::rf_to_if(nco_hz, offset).ok_or_else(|| {
            format!(
                "{:.6} MHz is below the {:.3} MHz transverter offset",
                nco_hz as f64 / 1e6,
                offset as f64 / 1e6
            )
        })?;
        // Stop the slot's auto-decoders and skimmers *before* the radio
        // moves: they were built for the old window, so baseband they took
        // after the tune would be decoded (and spotted) at the wrong dial.
        // Decodes already running on closed slots still finish — their audio
        // predates the move and they spot at their own fixed dial.
        let had_auto = {
            let mut guard = self.session.lock().await;
            let (bank, skim) = match guard.as_mut() {
                Some(s) => (s.auto.remove(&slot), s.skim.remove(&slot)),
                None => (None, None),
            };
            if let Some(b) = &bank {
                b.signal_stop();
            }
            if let Some(c) = &skim {
                c.signal_stop();
            }
            let had = bank.is_some() || skim.is_some();
            retire((bank, skim));
            had
        };
        // Captured before `tune` registers the slot (see `Hl2::is_slot_active`).
        let activates = !ctrl.is_slot_active(slot);
        if let Err(e) = ctrl.tune(slot, if_hz).await {
            if had_auto {
                // The radio did not move: bring the decoders back on the old NCO.
                let _ = self.auto_decode_cmd(0, slot, true).await;
            }
            return Err(e.to_string());
        }
        {
            let mut guard = self.session.lock().await;
            let Some(s) = guard.as_mut() else {
                return Ok(());
            };
            s.tuning.insert(slot, nco_hz);
            self.slot_ncos.set(slot, nco_hz);
            if let Some(old) = old.filter(|o| *o != 0) {
                for ((owner, sl), v) in s.vrx.iter_mut() {
                    if *sl == slot && keep_offset != Some(owner) {
                        let abs = old as i64 + v.state.offset_hz as i64;
                        set_vrx_offset(v, (abs - nco_hz as i64) as i32);
                    }
                }
            }
        }
        if activates {
            self.rebind_vrx_on_activate(slot).await;
        }
        if had_auto {
            // Rebuilds the slot's set around the new NCO (same command path
            // as the user toggling it on).
            let _ = self.auto_decode_cmd(0, slot, true).await;
        }
        Ok(())
    }

    async fn set_lna_gain_cmd(&self, id: u64, gain_db: i8) -> ServerResponse {
        let ctrl = {
            let guard = self.session.lock().await;
            guard.as_ref().and_then(|s| {
                if s.started {
                    Some(s.ctrl.clone())
                } else {
                    None
                }
            })
        };
        let (state0, _) = self.snapshot().await;

        match ctrl {
            Some(c) => match c.set_lna_gain(gain_db).await {
                Ok(()) => {
                    let active = c.lna_gain().await;
                    {
                        let mut guard = self.session.lock().await;
                        if let Some(s) = guard.as_mut() {
                            s.lna_gain_db = active;
                        }
                    }
                    let (state, _) = self.snapshot().await;
                    ServerResponse::ok(id, &state)
                }
                Err(e) => ServerResponse::err(id, &state0, e.to_string()),
            },
            None => ServerResponse::err(id, &state0, "HL2 not started"),
        }
    }

    async fn state_cmd(&self, id: u64) -> ServerResponse {
        let (st, _) = self.snapshot().await;
        ServerResponse::ok(id, &st)
    }

    /// Replace the band → relay table (accepted while stopped; kept for the
    /// next Start). `handle_cmd` re-applies the relays afterwards.
    async fn set_filter_bank_cmd(&self, id: u64, bank: &FilterBank) -> ServerResponse {
        *self.filter_bank.lock().unwrap() = *bank;
        let (state, _) = self.snapshot().await;
        ServerResponse::ok(id, &state)
    }

    /// Set the additive transverter LO offset in Hz (`RF = IF + offset_hz`).
    /// Accepted while stopped (kept for the next Start). While running, the
    /// hardware IF NCO stays put and every tuned slot's RF frequency shifts
    /// accordingly; any running auto-decoders/skimmers are rebuilt for the
    /// new RF band, and `handle_cmd` re-applies the filter-bank relays.
    async fn set_transverter_offset_cmd(&self, id: u64, offset_hz: u32) -> ServerResponse {
        let old_offset = self
            .transverter_offset_hz
            .swap(offset_hz, std::sync::atomic::Ordering::Relaxed);
        if old_offset != offset_hz {
            let mut auto_slots: Vec<u8> = Vec::new();
            {
                let mut guard = self.session.lock().await;
                if let Some(s) = guard.as_mut().filter(|s| s.started) {
                    for (&slot, rf) in s.tuning.iter_mut() {
                        if *rf != 0 {
                            let if_hz = rf.saturating_sub(old_offset);
                            let new_rf = if_hz.saturating_add(offset_hz);
                            *rf = new_rf;
                            self.slot_ncos.set(slot, new_rf);
                        }
                    }
                    let slots: Vec<u8> = s
                        .auto
                        .keys()
                        .chain(s.skim.keys())
                        .copied()
                        .collect::<std::collections::BTreeSet<_>>()
                        .into_iter()
                        .collect();
                    for slot in slots {
                        let bank = s.auto.remove(&slot);
                        let skim = s.skim.remove(&slot);
                        if let Some(b) = &bank {
                            b.signal_stop();
                        }
                        if let Some(c) = &skim {
                            c.signal_stop();
                        }
                        retire((bank, skim));
                        auto_slots.push(slot);
                    }
                }
            }
            for slot in auto_slots {
                let _ = self.auto_decode_cmd(0, slot, true).await;
            }
        }
        let (state, _) = self.snapshot().await;
        ServerResponse::ok(id, &state)
    }

    /// Create / update / destroy the virtual receiver for one RX slot.
    async fn set_vrx_cmd(
        &self,
        id: u64,
        cfg: &Option<VrxCfg>,
        client: &ClientId,
    ) -> ServerResponse {
        if std::env::var("HL2_DEBUG").is_ok() {
            eprintln!("[HUB] set vrx → {cfg:?}");
        }
        let (state0, _) = self.snapshot().await;
        let started = state0.started;

        match cfg.as_ref() {
            // "All my receivers off": tear down every slot's pipeline of
            // this user only.
            None => {
                // Phase 1 — extract all vrx pipelines under the lock. Phase 2
                // — stop (join threads) them outside the lock, so other
                // commands aren't blocked while we join decode/demod threads.
                let mut vrx_drained: Vec<VrxTask> = Vec::new();
                {
                    let mut guard = self.session.lock().await;
                    if let Some(s) = guard.as_mut() {
                        let mine: Vec<(ClientId, u8)> =
                            s.vrx.keys().filter(|(c, _)| c == client).cloned().collect();
                        vrx_drained = mine.into_iter().filter_map(|k| s.vrx.remove(&k)).collect();
                    }
                }
                let torn = vrx_drained.len();
                retire(vrx_drained);
                if std::env::var("HL2_DEBUG").is_ok() {
                    eprintln!("[HUB] vrx off — {torn} slot(s) torn down");
                }
                let (state, _) = self.snapshot().await;
                ServerResponse::ok(id, &state)
            }
            Some(c) => {
                if !started {
                    return ServerResponse::err(id, &state0, "HL2 not started");
                }
                // Idempotency / **in-place retune**: if this slot already has
                // an activated vrx with the **same mode** (so the demod core
                // type and audio rate don't change), any change to gain /
                // bandwidth / offset is applied **in-place** via the
                // [`RetuneReq`] mailbox — no thread restart, no audio gap, no
                // AGC reset beyond the tail's own re-seed. UI reconciliation
                // can (and does) re-send `setvrx` for the active tab on every
                // stale echo; when the config already matches we return the
                // current snapshot without touching the receiver at all.
                //
                // `None` (fall through to the rebuild path) covers:
                // * no session / slot not activated (the spawn below fetches
                //   a valid ring via `baseband_ring(slot)`),
                // * no existing vrx on this slot (fresh start), and
                // * a **mode change** (the demod core type and the audio
                //   sample rate both change — the rebuild tears down the
                //   decode thread, re-spawns the demod with the new rate,
                //   and rebinds the fan-out `rate_u16`).
                //
                // `muted` is deliberately NOT part of the equality check
                // (mute is a separate command; a stale `setvrx` must not
                // suppress the in-place retune just because the mute intent
                // changed, and it must not force a rebuild either).
                let in_place_done: Option<bool> = {
                    let mut guard = self.session.lock().await;
                    let mut result: Option<bool> = None;
                    if let Some(s) = guard.as_mut() {
                        if s.ctrl.is_slot_active(c.slot) {
                            if let Some(v) = s.vrx.get_mut(&(client.clone(), c.slot)) {
                                if v.state.mode == c.mode {
                                    let already = v.state.bw_hz == c.bw_hz
                                        && (v.state.gain_db - c.gain_db).abs() < 1e-6
                                        && v.state.offset_hz == c.offset_hz;
                                    if !already {
                                        *v.retune_req.lock().unwrap() = Some(RetuneReq {
                                            offset_hz: c.offset_hz,
                                            bw_hz: c.bw_hz,
                                            gain_db: c.gain_db,
                                        });
                                        v.state.offset_hz = c.offset_hz;
                                        v.offset.store(
                                            c.offset_hz,
                                            std::sync::atomic::Ordering::Relaxed,
                                        );
                                        v.state.bw_hz = c.bw_hz;
                                        v.state.gain_db = c.gain_db;
                                    }
                                    result = Some(already);
                                }
                            }
                        }
                    }
                    result
                };
                if let Some(already) = in_place_done {
                    if !already {
                        if std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!(
                                "[HUB] vrx retuned in-place (slot={} offset={} bw={} gain={:.1}dB)",
                                c.slot, c.offset_hz, c.bw_hz, c.gain_db
                            );
                        }
                    }
                    let (state, _) = self.snapshot().await;
                    return ServerResponse::ok(id, &state);
                }
                // Rebuild only *this* slot's pipeline (other slots keep
                // streaming). Extract-under-lock, stop-outside-lock (see
                // `VrxTask::stop` doc): the decode-thread join can block for
                // up to one burst, so keep the session lock free of it.
                let mut old_vrx: Option<VrxTask> = None;
                {
                    let mut guard = self.session.lock().await;
                    if let Some(s) = guard.as_mut() {
                        old_vrx = s.vrx.remove(&(client.clone(), c.slot));
                    }
                }
                if let Some(v) = old_vrx {
                    retire(v);
                }
                // Fetch the per-slot ring for the receiver we are about to
                // demodulate.
                let ring = {
                    let guard = self.session.lock().await;
                    guard.as_ref().map(|s| s.ctrl.baseband_ring(c.slot))
                };
                match ring {
                    Some(ring) => match spawn_vrx(
                        ring,
                        self.fanout.clone(),
                        client.clone(),
                        c,
                        self.pskrep.clone(),
                        self.kiss_tnc.clone(),
                        self.vara_tnc.clone(),
                        self.speed_hz.clone(),
                        self.slot_ncos.clone(),
                    )
                    .await
                    {
                        Ok(vrx) => {
                            {
                                let mut guard = self.session.lock().await;
                                if let Some(s) = guard.as_mut() {
                                    s.vrx.insert((client.clone(), c.slot), vrx);
                                }
                            }
                            if std::env::var("HL2_DEBUG").is_ok() {
                                eprintln!(
                                    "[HUB] vrx started (slot={} offset={})",
                                    c.slot, c.offset_hz
                                );
                            }
                            let (state, _) = self.snapshot().await;
                            ServerResponse::ok(id, &state)
                        }
                        Err(e) => {
                            eprintln!("[HUB] vrx spawn failed: {e}");
                            ServerResponse::err(id, &state0, e)
                        }
                    },
                    None => ServerResponse::err(id, &state0, "HL2 not started"),
                }
            }
        }
    }

    /// Mute / unmute the virtual receiver on one RX slot without rebuilding
    async fn set_vrx_mute_cmd(
        &self,
        id: u64,
        slot: u8,
        muted: bool,
        client: &ClientId,
    ) -> ServerResponse {
        if std::env::var("HL2_DEBUG").is_ok() {
            eprintln!("[HUB] set vrx mute → slot={slot} muted={muted}");
        }
        {
            let mut guard = self.session.lock().await;
            if let Some(s) = guard.as_mut() {
                if let Some(vrx) = s.vrx.get_mut(&(client.clone(), slot)) {
                    vrx.muted.store(muted, std::sync::atomic::Ordering::Relaxed);
                    vrx.state.muted = muted;
                }
            }
        }
        let (state, _) = self.snapshot().await;
        ServerResponse::ok(id, &state)
    }

    /// Tear down the virtual receiver on one RX slot
    async fn set_vrx_off_cmd(&self, id: u64, slot: u8, client: &ClientId) -> ServerResponse {
        if std::env::var("HL2_DEBUG").is_ok() {
            eprintln!("[HUB] set vrx off → slot={slot}");
        }
        let mut old_vrx: Option<VrxTask> = None;
        {
            let mut guard = self.session.lock().await;
            if let Some(s) = guard.as_mut() {
                old_vrx = s.vrx.remove(&(client.clone(), slot));
            }
        }
        if let Some(v) = old_vrx {
            retire(v);
            if std::env::var("HL2_DEBUG").is_ok() {
                eprintln!("[HUB] vrx {slot} torn down (off)");
            }
        }
        let (state, _) = self.snapshot().await;
        ServerResponse::ok(id, &state)
    }

    /// Re-bind the virtual receiver on `slot` to the slot's *current*
    /// baseband ring, preserving the operator's existing config (mode / bw /
    /// gain / offset).
    ///
    /// Why: a `VrxTask`'s demod thread binds to a specific `BasebandRing`
    /// `Arc` at spawn time (see `spawn_vrx`). `Hl2::baseband_ring(slot)`
    /// resolves to the slot's *dedicated* ring only once the slot has been
    /// registered in the `BasebandFanout` — which happens as a side effect
    /// of the first successful `tune(slot, f≠0)`. Before that, it falls
    /// back to the position-0 (RX1) ring. A vrx therefore spawned *before*
    /// its slot was tuned is demodulating the wrong ring: the UI's audio
    /// (and any decoders on it) track RX1, not this slot.
    ///
    /// The hub is the one that sends `tune`, so *it* can keep the vrx in
    /// sync: when a tune *activates* a slot (it wasn't active before), any
    /// vrx currently running on that slot is still bound to the fallback
    /// (RX1) ring. Re-resolve the ring and re-spawn the vrx against the
    /// newly-registered dedicated one. The "was it active?" predicate is
    /// the library's own — `Hl2::is_slot_active(slot)` — so the hub's
    /// decision is a contract with the library, not a re-derivation from
    /// hub-internal bookkeeping. `set_vrx_cmd` uses the same predicate (via
    /// `s.ctrl.is_slot_active`) in its idempotency gate, so the two paths
    /// agree.
    ///
    /// Only reachable when there is actually a vrx running on the slot and
    /// the tune just activated it. A plain *retune* of an already-active
    /// slot is not routed here: the fan-out retains the same `Arc` for the
    /// slot across `register_slot` calls (see
    /// `BasebandFanout::register_slot`), so the running demod's ring handle
    /// is still valid for the new NCO.
    ///
    /// Mirrors the extract-under-lock → stop-outside-lock → spawn → insert
    /// sequence in `set_vrx_cmd`: there is never a window with two vrx tasks
    /// on the same slot, and the session `tokio::sync::Mutex` is held only
    /// long enough to do the map operations (`VrxTask::stop` can block for
    /// up to one decoder burst, ~1-3 s, on the decode-thread join).
    async fn rebind_vrx_on_activate(&self, slot: u8) {
        // Extract every user's receiver on this slot under the lock, keeping
        // each one's config and mute intent for its replacement.
        let old: Vec<((ClientId, u8), VrxTask)> = {
            let mut guard = self.session.lock().await;
            match guard.as_mut() {
                Some(s) => {
                    let keys: Vec<(ClientId, u8)> = s
                        .vrx
                        .keys()
                        .filter(|(_, sl)| *sl == slot)
                        .cloned()
                        .collect();
                    keys.into_iter()
                        .filter_map(|k| s.vrx.remove(&k).map(|v| (k, v)))
                        .collect()
                }
                None => Vec::new(),
            }
        };
        if old.is_empty() {
            return;
        }
        let mut respawn: Vec<(ClientId, VrxCfg, bool)> = Vec::new();
        let mut retired: Vec<VrxTask> = Vec::new();
        for ((owner, _), v) in old {
            let kept_muted = v.muted.load(std::sync::atomic::Ordering::Relaxed);
            respawn.push((
                owner,
                VrxCfg {
                    slot: v.state.slot,
                    offset_hz: v.state.offset_hz,
                    mode: v.state.mode,
                    bw_hz: v.state.bw_hz,
                    gain_db: v.state.gain_db,
                },
                kept_muted,
            ));
            retired.push(v);
        }
        retire(retired);
        // Now that the tune has run (this is only called on activation),
        // `baseband_ring(slot)` is the slot's dedicated ring.
        let ring = {
            let guard = self.session.lock().await;
            guard.as_ref().map(|s| s.ctrl.baseband_ring(slot))
        };
        let Some(ring) = ring else {
            return;
        };
        for (owner, cfg, kept_muted) in respawn {
            match spawn_vrx(
                ring.clone(),
                self.fanout.clone(),
                owner.clone(),
                &cfg,
                self.pskrep.clone(),
                self.kiss_tnc.clone(),
                self.vara_tnc.clone(),
                self.speed_hz.clone(),
                self.slot_ncos.clone(),
            )
            .await
            {
                Ok(mut new_vrx) => {
                    new_vrx
                        .muted
                        .store(kept_muted, std::sync::atomic::Ordering::Relaxed);
                    new_vrx.state.muted = kept_muted;
                    let mut guard = self.session.lock().await;
                    if let Some(s) = guard.as_mut() {
                        s.vrx.insert((owner, slot), new_vrx);
                    }
                    if std::env::var("HL2_DEBUG").is_ok() {
                        eprintln!("[HUB] vrx re-bound for slot={slot} after tune (dedicated ring)");
                    }
                }
                Err(e) => eprintln!("[HUB] vrx rebind after tune slot={slot} failed: {e}"),
            }
        }
    }

    /// Enable / disable auto-decode on one RX slot.
    ///
    /// `enabled=true` computes the set of (mode, target-frequency) pairs
    /// registered in [`hl2::receiver::AutoMode::known_freqs`] that fall
    /// within the slot's EP6 baseband (± half-span) against the slot's
    /// current tune, tears down any existing slot auto, and spawns a
    /// headless `VirtualReceiver` + the mode's decoder pipeline for each
    /// in-window entry. `enabled=false` tears down the slot's pipeline.
    ///
    /// Decodes are pushed on the shared `WsEvent::Log` envelope
    /// the live vrx uses; the UI distinguishes auto rows by
    /// `Ft8Decode.vrx.muted == true` (or JS8's `Js8Decode.vrx.muted`),
    /// which `spawn_auto` sets via the synthetic `VrxState`.
    ///
    /// The UI is expected to lock the slot's NCO while auto is on (the
    /// stepper becomes read-only) so the (NCO, target) pair the decoders
    /// were built against doesn't silently drift. A `Tune` command on a
    /// slot that has auto on tears the slot's auto down (the UI re-enables
    /// after showing "Auto Decode" as off — this matches the "lock"
    /// mental model; we don't try to be clever about mid-tune rebuilds).
    async fn auto_decode_cmd(&self, id: u64, slot: u8, enabled: bool) -> ServerResponse {
        if std::env::var("HL2_DEBUG").is_ok() {
            eprintln!("[HUB] auto decode → slot={slot} enabled={enabled}");
        }

        if !enabled {
            let mut auto_drained: Option<SlotAutoBank> = None;
            let mut skim_drained: Option<SkimTask> = None;
            {
                let mut guard = self.session.lock().await;
                if let Some(s) = guard.as_mut() {
                    auto_drained = s.auto.remove(&slot);
                    skim_drained = s.skim.remove(&slot);
                }
            }
            let torn = auto_drained.as_ref().map_or(0, |b| b.entries.len())
                + usize::from(skim_drained.is_some());
            retire((auto_drained, skim_drained));
            if std::env::var("HL2_DEBUG").is_ok() {
                eprintln!("[HUB] auto slot={slot}: {torn} pipeline(s) torn down");
            }
            let (state, _) = self.snapshot().await;
            return ServerResponse::ok(id, &state);
        }

        let (state0, _) = self.snapshot().await;
        let Some(nco_hz) = state0.tuning.get(&slot).copied() else {
            return ServerResponse::err(id, &state0, &format!("slot {slot} is not tuned"));
        };
        if !state0.started {
            return ServerResponse::err(id, &state0, "HL2 not started");
        }

        let speed_hz = self.speed_hz.load(std::sync::atomic::Ordering::Relaxed) as u32;

        let mut auto_drained: Option<SlotAutoBank> = None;
        let mut skim_drained: Option<SkimTask> = None;
        {
            let mut guard = self.session.lock().await;
            if let Some(s) = guard.as_mut() {
                auto_drained = s.auto.remove(&slot);
                skim_drained = s.skim.remove(&slot);
            }
        }
        retire((auto_drained, skim_drained));

        let ring = {
            let guard = self.session.lock().await;
            guard.as_ref().map(|s| s.ctrl.baseband_ring(slot))
        };
        let Some(ring) = ring else {
            return ServerResponse::err(id, &state0, "HL2 not started");
        };

        let targets = auto_targets(nco_hz, speed_hz);
        if std::env::var("HL2_DEBUG").is_ok() {
            for (m, f) in &targets {
                eprintln!(
                    "[HUB] auto slot={slot} {} @ freq={} (nco={}, offset={:>8} Hz) [shared OLS FFT]",
                    m.wire(),
                    f,
                    nco_hz,
                    *f as i64 - nco_hz as i64
                );
            }
        }

        let bank = match spawn_slot_auto_bank(
            ring.clone(),
            self.fanout.clone(),
            slot,
            nco_hz,
            &targets,
            self.pskrep.clone(),
            self.kiss_tnc.clone(),
            self.vara_tnc.clone(),
            self.speed_hz.clone(),
        ) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("[HUB] auto slot={slot}: channelizer bank spawn failed: {e}");
                None
            }
        };

        // The skimmers cover whatever of their sub-bands the window holds
        // (none → no task; CW only with the `cw` feature).
        let skim = SkimTask::spawn(
            ring.clone(),
            self.fanout.clone(),
            slot,
            nco_hz,
            self.speed_hz.clone(),
            self.pskrep.clone(),
        );

        {
            let mut guard = self.session.lock().await;
            if let Some(s) = guard.as_mut() {
                if let Some(bank) = bank {
                    s.auto.insert(slot, bank);
                }
                if let Some(skim) = skim {
                    s.skim.insert(slot, skim);
                }
            }
        }
        let (state, _) = self.snapshot().await;
        ServerResponse::ok(id, &state)
    }

    /// Set the per-receiver DDC speed (C1 SPEED), snapped to a legal option.
    ///
    /// Running pipelines are not torn down: each demod thread notices the new
    /// value and rebuilds its own DSP in place (`follow_speed`). Only the
    /// auto-decode set is adjusted to the new window (`reconcile_auto_window`).
    /// While stopped the rate is just stored for the next Start.
    async fn set_speed_cmd(&self, id: u64, req_hz: u32) -> ServerResponse {
        let bits = hl2::protocol::speed_bits_for_khz(req_hz / 1000);
        let speed_hz = hl2::protocol::hz_for_speed_bits(bits);
        let (state0, _) = self.snapshot().await;
        if !state0.speeds_hz.contains(&speed_hz) {
            return ServerResponse::err(
                id,
                &state0,
                format!("this radio's gateware has no {} kHz mode", speed_hz / 1000),
            );
        }
        // A narrower window must still hold every receiver and auto target.
        let half = (speed_hz / 2) as i64;
        let blocked: Option<u8> = {
            let guard = self.session.lock().await;
            guard.as_ref().and_then(|s| {
                s.tuning.iter().find_map(|(&slot, &nco)| {
                    s.slot_spans(slot, None)
                        .iter()
                        .any(|sp| !fits(nco as i64, half, sp))
                        .then_some(slot)
                })
            })
        };
        if let Some(slot) = blocked {
            let (state, _) = self.snapshot().await;
            return ServerResponse::err(
                id,
                &state,
                format!(
                    "{} kHz is too narrow for the receivers on RX{slot}",
                    speed_hz / 1000
                ),
            );
        }
        if std::env::var("HL2_DEBUG").is_ok() {
            eprintln!("[HUB] set speed → requested {req_hz} Hz, canonical {speed_hz} Hz");
        }

        // Under the session lock so concurrent `setspeed`s can't leave the
        // atomic and the radio disagreeing. The radio picks the new C1 bits
        // up on its next (≤ 40 ms) keepalive.
        let prev = {
            let guard = self.session.lock().await;
            // A stopped session's radio may since have other gateware; the
            // rate is checked again at the next Start.
            if let Some(s) = guard.as_ref().filter(|s| s.started) {
                if let Err(e) = s.ctrl.set_speed(speed_hz).await {
                    drop(guard);
                    return ServerResponse::err(id, &state0, e.to_string());
                }
            }
            self.speed_hz
                .swap(speed_hz as u64, std::sync::atomic::Ordering::Relaxed) as u32
        };

        if prev != speed_hz {
            self.reconcile_auto_window(speed_hz).await;
        }

        let (state, _) = self.snapshot().await;
        ServerResponse::ok(id, &state)
    }

    /// After a speed change, make each auto-enabled slot's decoders exactly
    /// the known frequencies within ±speed/2 of its NCO: keep the ones still
    /// in window, stop the ones that fell out, spawn the ones that came in.
    ///
    /// Stops run on the blocking pool and aren't awaited — `AutoTask::stop`
    /// joins a decode thread that can be mid-burst for 1–3 s, and doing many
    /// of those on a runtime worker stalls the whole server.
    async fn reconcile_auto_window(&self, speed_hz: u32) {
        // Find every auto-enabled slot whose in-window target set changed.
        let mut rebuild: Vec<(u8, u32, Vec<(AutoMode, u32)>)> = Vec::new();
        {
            let guard = self.session.lock().await;
            let Some(s) = guard.as_ref() else { return };
            for (&slot, bank) in &s.auto {
                let Some(&nco) = s.tuning.get(&slot) else {
                    continue;
                };
                let want = auto_targets(nco, speed_hz);
                let cur: Vec<(AutoMode, u32)> =
                    bank.entries.iter().map(|e| (e.mode, e.freq_hz)).collect();
                if cur != want {
                    rebuild.push((slot, nco, want));
                }
            }
        }
        if rebuild.is_empty() {
            return;
        }

        let mut retired: Vec<SlotAutoBank> = Vec::new();
        for (slot, nco, targets) in rebuild {
            let ring = {
                let guard = self.session.lock().await;
                guard.as_ref().map(|s| s.ctrl.baseband_ring(slot))
            };
            let Some(ring) = ring else { continue };
            match spawn_slot_auto_bank(
                ring,
                self.fanout.clone(),
                slot,
                nco,
                &targets,
                self.pskrep.clone(),
                self.kiss_tnc.clone(),
                self.vara_tnc.clone(),
                self.speed_hz.clone(),
            ) {
                Ok(new_bank) => {
                    let mut guard = self.session.lock().await;
                    if let Some(s) = guard.as_mut() {
                        if s.tuning.get(&slot).copied() == Some(nco) && s.auto.contains_key(&slot) {
                            if let Some(old) = s.auto.insert(slot, new_bank) {
                                retired.push(old);
                            }
                        } else {
                            retired.push(new_bank);
                        }
                    } else {
                        retired.push(new_bank);
                    }
                }
                Err(e) => {
                    eprintln!("[HUB] set_speed: rebuild auto bank slot={slot} failed: {e}");
                }
            }
        }
        if !retired.is_empty() {
            retire(retired);
        }
    }
}

impl std::fmt::Debug for Radio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Radio")
            .field("cfg", &self.cfg)
            .field("addr", &self.addr)
            .finish_non_exhaustive()
    }
}

fn convert_devices(found: Vec<(std::net::SocketAddr, hl2::DiscoveryInfo)>) -> Vec<DiscoveryInfo> {
    found
        .into_iter()
        .map(|(addr, info)| DiscoveryInfo {
            mac: info.mac,
            gateware_major: info.gateware_major,
            gateware_minor: info.gateware_minor,
            board_id: info.board_id,
            rx_count: info.rx_count,
            is_sending: info.is_sending,
            sample_16bit: info.sample_16bit,
            ip: info.ip,
            addr: addr.to_string(),
            in_service: false,
        })
        .collect()
}

/// Build the `in_service: true` `DiscoveryInfo` the hub reports for the
/// currently-started radio.
fn session_device(
    addr: std::net::IpAddr,
    last: &[DiscoveryInfo],
    rx_count: usize,
    sample_16bit: bool,
    gateware: Option<(u8, u8)>,
) -> DiscoveryInfo {
    // Try to find the matching entry in the last discover result by IP.
    let ip_bytes = if let std::net::IpAddr::V4(v4) = addr {
        v4.octets()
    } else {
        [0u8; 4]
    };
    let addr_str = format!("{}:{}", addr, hl2::protocol::HL2_PORT);
    if let Some(existing) = last.iter().find(|d| d.ip == ip_bytes.as_slice()) {
        return DiscoveryInfo {
            mac: existing.mac,
            gateware_major: gateware.map_or(existing.gateware_major, |g| g.0),
            gateware_minor: gateware.map_or(existing.gateware_minor, |g| g.1),
            board_id: existing.board_id,
            rx_count: rx_count as u8,
            is_sending: true,
            sample_16bit,
            ip: ip_bytes,
            addr: addr_str,
            in_service: true,
        };
    }
    DiscoveryInfo {
        mac: [0u8; 6],
        gateware_major: gateware.map_or(0, |g| g.0),
        gateware_minor: gateware.map_or(0, |g| g.1),
        board_id: hl2::protocol::BOARD_ID_HL2,
        rx_count: rx_count as u8,
        is_sending: true,
        sample_16bit,
        ip: ip_bytes,
        addr: addr_str,
        in_service: true,
    }
}

/// Union of `discovered` and the in-service devices. Every entry's
/// `in_service` is recomputed: `true` exactly for the radios in `in_service`.
fn merge_devices(
    discovered: Vec<DiscoveryInfo>,
    in_service: Vec<DiscoveryInfo>,
) -> Vec<DiscoveryInfo> {
    let mut out = discovered;
    for d in &mut out {
        d.in_service = false;
    }
    for svc in in_service {
        if let Some(ex) = out.iter_mut().find(|d| d.ip == svc.ip) {
            ex.in_service = true;
            ex.is_sending = true;
        } else {
            out.push(svc);
        }
    }
    out
}

/// The in-service device snapshot of one radio (or `None` if it is not
/// started). Grabs a momentary read of the session lock.
async fn current_in_service(radio: &Radio) -> Option<DiscoveryInfo> {
    let guard = radio.session.lock().await;
    guard
        .as_ref()
        .and_then(|s| s.started.then(|| s.device.clone()))
}

/// The `RadioHub`: Rocket's shared state and the manager of every [`Radio`].
///
/// * Keeps the discovered device list and broadcasts it (with `in_service`
///   set for every started radio) to every connection, whichever radio it
///   is viewing.
/// * Creates a [`Radio`] the first time an IP is selected or started; the
///   entry (and anything running on it) outlives every client's selection.
/// * Routes each client command to the radio the client's connection has
///   selected (see `ws.rs`).
pub struct RadioHub {
    cfg: HubConfig,
    hint: Option<IpAddr>,
    radios: Mutex<BTreeMap<IpAddr, std::sync::Arc<Radio>>>,
    last_devices: std::sync::Arc<Mutex<Vec<DiscoveryInfo>>>,
    /// Hub-wide device-list lane. Each connection turns a list into its own
    /// `welcome` (its selected radio's state + the list).
    devices_tx: tokio::sync::broadcast::Sender<Vec<DiscoveryInfo>>,
    state_rev: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pskrep: crate::pskrep_hook::SharedPsk,
    /// Shared KISS-over-TCP TNC broadcast bus (no-op when `HL2_KISS_ADDR` unset).
    kiss_tnc: KissTnc,
    /// Shared VARA HF TCP TNC bus (no-op when `HL2_VARA_TNC_ADDR` unset).
    vara_tnc: VaraTnc,
}

impl RadioHub {
    pub fn new(
        cfg: HubConfig,
        hint: Option<IpAddr>,
        pskrep: crate::pskrep_hook::SharedPsk,
        kiss_tnc: KissTnc,
        vara_tnc: VaraTnc,
    ) -> Self {
        Self {
            cfg,
            hint,
            radios: Mutex::new(BTreeMap::new()),
            last_devices: std::sync::Arc::new(Mutex::new(Vec::new())),
            devices_tx: tokio::sync::broadcast::channel(16).0,
            state_rev: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            pskrep,
            kiss_tnc,
            vara_tnc,
        }
    }

    /// Subscribe to device-list updates.
    pub fn subscribe_devices(&self) -> tokio::sync::broadcast::Receiver<Vec<DiscoveryInfo>> {
        self.devices_tx.subscribe()
    }

    /// The radio at `ip`, created (stopped) on first use.
    pub async fn radio(&self, ip: IpAddr) -> std::sync::Arc<Radio> {
        let mut radios = self.radios.lock().await;
        radios
            .entry(ip)
            .or_insert_with(|| {
                std::sync::Arc::new(Radio::new(
                    self.cfg,
                    ip,
                    self.last_devices.clone(),
                    self.state_rev.clone(),
                    self.pskrep.clone(),
                    self.kiss_tnc.clone(),
                    self.vara_tnc.clone(),
                ))
            })
            .clone()
    }

    async fn all_radios(&self) -> Vec<std::sync::Arc<Radio>> {
        self.radios.lock().await.values().cloned().collect()
    }

    /// The radio a new connection views: the first started radio, else the
    /// `HL2_ADDR` hint, else the first discovered device, else none.
    pub async fn default_radio(&self) -> Option<std::sync::Arc<Radio>> {
        for r in self.all_radios().await {
            if r.is_started().await {
                return Some(r);
            }
        }
        if let Some(ip) = self.hint {
            return Some(self.radio(ip).await);
        }
        let first = self.last_devices.lock().await.first().map(device_ip);
        match first {
            Some(ip) => Some(self.radio(ip).await),
            None => None,
        }
    }

    /// The radio a `Start` with no selection goes to: the hint, else the
    /// first device of a fresh discovery, else the last known device.
    pub async fn start_target(&self) -> Option<std::sync::Arc<Radio>> {
        if let Some(ip) = self.hint {
            return Some(self.radio(ip).await);
        }
        let found = self.discover_devices().await;
        let first = found.first().map(device_ip);
        match first {
            Some(ip) => Some(self.radio(ip).await),
            None => None,
        }
    }

    /// The device list as clients see it: the last discovery plus every
    /// started radio (a streaming HL2 does not answer discovery).
    pub async fn devices(&self) -> Vec<DiscoveryInfo> {
        let discovered = self.last_devices.lock().await.clone();
        let mut svc = Vec::new();
        for r in self.all_radios().await {
            if let Some(d) = current_in_service(&r).await {
                svc.push(d);
            }
        }
        merge_devices(discovered, svc)
    }

    async fn discover_devices(&self) -> Vec<DiscoveryInfo> {
        let found = convert_devices(discover().await);
        *self.last_devices.lock().await = found;
        self.devices().await
    }

    fn broadcast_devices(&self, devices: Vec<DiscoveryInfo>) {
        let _ = self.devices_tx.send(devices);
    }

    /// The state a connection with no radio selected sees.
    pub fn idle_state(&self, src: &SpectrumSource) -> SharedState {
        idle_state(
            self.state_rev.load(std::sync::atomic::Ordering::Relaxed),
            src,
            SharedState::DEFAULT_SPEED_HZ,
        )
    }

    /// Apply one client command for `client` on the radio its connection
    /// views, and send the response to `reply` (the requesting connection,
    /// which re-renders the response's state for itself). Radio commands also
    /// make every connection viewing that radio re-render (`Changed`).
    /// `Select` / `SetSpectrumSource` are connection-local and handled by
    /// `ws.rs` itself.
    pub async fn dispatch(
        &self,
        radio: Option<std::sync::Arc<Radio>>,
        id: u64,
        cmd: &ClientCmd,
        client: &ClientId,
        reply: &mpsc::UnboundedSender<ServerResponse>,
    ) {
        let placeholder = || self.idle_state(&SpectrumSource::Ep4);
        match cmd {
            ClientCmd::Discover => {
                let devices = self.discover_devices().await;
                let _ = reply
                    .send(ServerResponse::ok(id, &placeholder()).with_devices(devices.clone()));
                self.broadcast_devices(devices);
            }
            _ => match radio {
                Some(r) => {
                    let resp = r.handle_cmd(id, cmd, client).await;
                    let _ = reply.send(resp);
                    if matches!(cmd, ClientCmd::Start { .. } | ClientCmd::Stop) {
                        self.broadcast_devices(self.devices().await);
                    }
                }
                None => {
                    let _ = reply.send(ServerResponse::err(
                        id,
                        &placeholder(),
                        "no HL2 selected (none discovered and no HL2_ADDR configured)",
                    ));
                }
            },
        }
    }
}

impl std::fmt::Debug for RadioHub {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RadioHub")
            .field("cfg", &self.cfg)
            .field("hint", &self.hint)
            .finish_non_exhaustive()
    }
}

/// The IP of a discovered device.
fn device_ip(d: &DiscoveryInfo) -> IpAddr {
    IpAddr::V4(std::net::Ipv4Addr::from(d.ip))
}

/// The per-receiver DDC rates a discovered device's gateware has.
fn device_speeds_hz(d: &DiscoveryInfo) -> &'static [u32] {
    hl2::protocol::discovery::supported_speeds_hz(d.gateware_major, d.gateware_minor, d.rx_count)
}

/// Audio sample rate (Hz) the virtual receiver outputs for SSB voice.
const VRX_AUDIO_RATE_HZ: u32 = 4_800;

/// `hl2::receiver`'s fixed FT8 input rate (12 kHz). Aliased here so
/// `spawn_vrx` can set `audio.rate_hz` *and* `VrxState.rate_hz` from the
/// same source.
const VRX_FT8_RATE_HZ: u32 = hl2::receiver::FT8_SAMPLE_RATE_HZ;

/// Build a [`VrxTask`] for the given [`VrxCfg`] by wiring a
/// [`hl2::receiver::VirtualReceiver`] (reading the shared [`hl2::receiver::BasebandRing`])
/// onto a fresh [`BufSink`]
async fn spawn_vrx(
    ring: std::sync::Arc<std::sync::Mutex<hl2::receiver::baseband_ring::BasebandRing>>,
    fanout: std::sync::Arc<Fanout>,
    owner: ClientId,
    cfg: &VrxCfg,
    pskrep: crate::pskrep_hook::SharedPsk,
    kiss_tnc: KissTnc,
    vara_tnc: VaraTnc,
    speed_hz: std::sync::Arc<std::sync::atomic::AtomicU64>,
    slot_ncos: std::sync::Arc<SlotNcos>,
) -> Result<VrxTask, String> {
    // Initial rate; the demod thread follows later changes (`follow_speed`).
    let source_rate_hz = speed_hz.load(std::sync::atomic::Ordering::Relaxed) as u32;
    let (mode, rate_hz) = match cfg.mode {
        VrxMode::Usb => (Mode::Ssb(Sideband::Usb), VRX_AUDIO_RATE_HZ),
        VrxMode::Lsb => (Mode::Ssb(Sideband::Lsb), VRX_AUDIO_RATE_HZ),
        VrxMode::Am => (Mode::Am, VRX_AUDIO_RATE_HZ),
        VrxMode::Fm => (Mode::Fm, VRX_AUDIO_RATE_HZ),
        VrxMode::FmNarrow => (Mode::FmNarrow, VRX_AUDIO_RATE_HZ),
        VrxMode::Ft8 => (Mode::Ft8, VRX_FT8_RATE_HZ),
        VrxMode::Js8 => (Mode::Js8, VRX_FT8_RATE_HZ),
        VrxMode::Ft4 => (Mode::Ft4, VRX_FT8_RATE_HZ),
        VrxMode::Wspr => (Mode::Wspr, VRX_FT8_RATE_HZ),
        VrxMode::Fst4 => (Mode::Fst4, VRX_FT8_RATE_HZ),
        VrxMode::Q65 => (Mode::Q65, VRX_FT8_RATE_HZ),
        VrxMode::Jtty => (Mode::Jtty, VRX_FT8_RATE_HZ),
        VrxMode::Vara => (Mode::Vara, VRX_FT8_RATE_HZ),
        VrxMode::AprsHf => (Mode::AprsHf, VRX_FT8_RATE_HZ),
        VrxMode::AprsFm => (Mode::AprsFm, VRX_FT8_RATE_HZ),
        VrxMode::Rade => (Mode::Rade, hl2::receiver::RADE_AUDIO_RATE_HZ),
    };
    let state = VrxState {
        slot: cfg.slot,
        offset_hz: cfg.offset_hz,
        mode: cfg.mode,
        bw_hz: cfg.bw_hz,
        gain_db: cfg.gain_db,
        rate_hz,
        muted: false,
    };
    let offset = std::sync::Arc::new(std::sync::atomic::AtomicI32::new(cfg.offset_hz));
    let vrx_rf = RfRef::Vrx {
        ncos: slot_ncos,
        slot: cfg.slot,
        offset: offset.clone(),
    };
    // RADE decodes in the demodulator itself, which reports through this.
    let rade = (cfg.mode == VrxMode::Rade).then(hl2::receiver::RadeMonitor::default);
    let (tap, decode_task): (
        Option<std::sync::Arc<dyn hl2::receiver::RawSampleTap>>,
        Option<DecodeTask>,
    ) = match cfg.mode {
        VrxMode::Ft8 => {
            let dec = shared();
            let tap = std::sync::Arc::new(Ft8Tap::from_shared(dec.clone()))
                as std::sync::Arc<dyn hl2::receiver::RawSampleTap>;
            let task = spawn_ft8_decode(
                dec,
                fanout.clone(),
                cfg.slot,
                state,
                Some(owner.clone()),
                vrx_rf.clone(),
                pskrep.clone(),
            );
            (Some(tap), Some(task))
        }
        VrxMode::Js8 => {
            let dec = js8_shared();
            let tap = std::sync::Arc::new(Js8Tap::from_shared(dec.clone()))
                as std::sync::Arc<dyn hl2::receiver::RawSampleTap>;
            let task = spawn_js8_decode(
                dec,
                fanout.clone(),
                cfg.slot,
                state,
                Some(owner.clone()),
                vrx_rf.clone(),
                pskrep.clone(),
            );
            (Some(tap), Some(task))
        }
        VrxMode::Ft4 => {
            let dec = ft4_shared();
            let tap = std::sync::Arc::new(Ft4Tap::from_shared(dec.clone()))
                as std::sync::Arc<dyn hl2::receiver::RawSampleTap>;
            let task = spawn_ft4_decode(
                dec,
                fanout.clone(),
                cfg.slot,
                state,
                Some(owner.clone()),
                vrx_rf.clone(),
                pskrep.clone(),
            );
            (Some(tap), Some(task))
        }
        VrxMode::Wspr => {
            let dec = wspr_shared();
            let tap = std::sync::Arc::new(WsprTap::from_shared(dec.clone()))
                as std::sync::Arc<dyn hl2::receiver::RawSampleTap>;
            let task = spawn_wspr_decode(
                dec,
                fanout.clone(),
                cfg.slot,
                state,
                Some(owner.clone()),
                vrx_rf.clone(),
                pskrep.clone(),
            );
            (Some(tap), Some(task))
        }
        VrxMode::Fst4 => {
            let dec = fst4_shared();
            let tap = std::sync::Arc::new(Fst4Tap::from_shared(dec.clone()))
                as std::sync::Arc<dyn hl2::receiver::RawSampleTap>;
            let task = spawn_fst4_decode(
                dec,
                fanout.clone(),
                cfg.slot,
                state,
                Some(owner.clone()),
                vrx_rf.clone(),
                pskrep.clone(),
            );
            (Some(tap), Some(task))
        }
        VrxMode::Q65 => {
            let dec = q65_shared();
            let tap = std::sync::Arc::new(Q65Tap::from_shared(dec.clone()))
                as std::sync::Arc<dyn hl2::receiver::RawSampleTap>;
            let task = spawn_q65_decode(
                dec,
                fanout.clone(),
                cfg.slot,
                state,
                Some(owner.clone()),
                vrx_rf.clone(),
                pskrep.clone(),
            );
            (Some(tap), Some(task))
        }
        VrxMode::Jtty => {
            let dec = jtty_shared();
            let tap = std::sync::Arc::new(JttyTap::from_shared(dec.clone()))
                as std::sync::Arc<dyn hl2::receiver::RawSampleTap>;
            let task = spawn_jtty_decode(
                dec,
                fanout.clone(),
                cfg.slot,
                state,
                Some(owner.clone()),
                vrx_rf.clone(),
                pskrep.clone(),
            );
            (Some(tap), Some(task))
        }
        VrxMode::Vara => {
            let dec = vara_shared();
            arm_vara_env_watches(&dec);
            let tap = std::sync::Arc::new(VaraTap::from_shared(dec.clone()))
                as std::sync::Arc<dyn hl2::receiver::RawSampleTap>;
            let task = spawn_vara_decode(
                dec,
                fanout.clone(),
                cfg.slot,
                state,
                Some(owner.clone()),
                vrx_rf.clone(),
                pskrep.clone(),
                vara_tnc.clone(),
            );
            (Some(tap), Some(task))
        }
        VrxMode::AprsHf => {
            let dec = ax25_shared_hf();
            let tap = std::sync::Arc::new(Ax25Tap::from_shared(dec.clone()))
                as std::sync::Arc<dyn hl2::receiver::RawSampleTap>;
            let task = spawn_ax25_decode(
                dec,
                fanout.clone(),
                cfg.slot,
                state,
                Some(owner.clone()),
                vrx_rf.clone(),
                pskrep.clone(),
                kiss_tnc.clone(),
            );
            (Some(tap), Some(task))
        }
        VrxMode::AprsFm => {
            let dec = ax25_shared_fm();
            let tap = std::sync::Arc::new(Ax25Tap::from_shared(dec.clone()))
                as std::sync::Arc<dyn hl2::receiver::RawSampleTap>;
            let task = spawn_ax25_decode(
                dec,
                fanout.clone(),
                cfg.slot,
                state,
                Some(owner.clone()),
                vrx_rf.clone(),
                pskrep.clone(),
                kiss_tnc.clone(),
            );
            (Some(tap), Some(task))
        }
        VrxMode::Rade => {
            let task = rade.clone().map(|monitor| {
                spawn_rade_log(
                    monitor,
                    fanout.clone(),
                    state,
                    owner.clone(),
                    vrx_rf.clone(),
                )
            });
            (None, task)
        }
        _ => (None, None),
    };
    let rx_cfg = ReceiverConfig {
        mode,
        source_rate_hz,
        // `cfg.offset_hz` is "target − NCO" (Hz), positive for an FT8 at 7.074
        // with NCO at 7.050. Pass the ***negated*** value as `source_center_hz`:
        // the demod's own unit test (`ft8_path_passes_signal_at_nonzero_nco_offset`)
        // fixes the DSP convention as "source_center_hz = the carrier's baseband
        // location", and the firmware's DDC puts an **above-NCO** target at a
        // *negative* baseband frequency (measured live via the `hl2 ft8 --probe`
        // diagnostic: NCO 7.060 / signal 7.074 → strongest complex-DFT bin at
        // −14 kHz, 9 dB above the +14 kHz bin; below-NCO is the mirror). So the
        // carrier's baseband location is `−(target − nco)`. This is the sign fix
        // for the non-zero-NCO FT8/JS8 bug: the old code passed `+offset_hz`.
        source_center_hz: -(cfg.offset_hz as f64),
        bandwidth_hz: Some(cfg.bw_hz.max(1)),
        audio: AudioConfig {
            rate_hz,
            gain_db: cfg.gain_db,
        },
        tap,
        rade,
    };
    // At least 250 ms: RADE speech comes in 640-sample blocks, two of which
    // would already overflow the default.
    let sink_cap = hl2::receiver::BUF_SINK_DEFAULT_CAP.max(rate_hz as usize / 4);
    let (sink, buf) = BufSink::pair(sink_cap);
    let rx = VirtualReceiver::new(rx_cfg, Box::new(sink))
        .map_err(|e| format!("vrx build failed: {e}"))?;

    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    let ring2 = ring.clone();
    // A live-retune mailbox the hub's in-place `setvrx` path pushes into and
    // the demod thread drains between I/Q blocks (see `RetuneReq`).
    let retune_req = std::sync::Arc::new(std::sync::Mutex::new(Option::<RetuneReq>::None));
    let retune2 = retune_req.clone();
    let demod = std::thread::Builder::new()
        .name("vrx-demod".into())
        .spawn(move || {
            let mut rx = rx;
            let mut iq_buf: Vec<num_complex::Complex<f32>> = Vec::with_capacity(1024);
            let mut cursor: u64 = 0; // (first peek sees base_seq=0 → reads from head)
            let mut bound_rate = source_rate_hz;
            loop {
                if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                    let _ = rx.flush();
                    return;
                }
                follow_speed(&mut rx, &speed_hz, &mut bound_rate, "vrx");
                // Drain any pending live retune (channel NCO / channel-select
                // BW / gain) before the next block, so the new DSP is applied
                // as early as possible without a thread restart. `None` in the
                // common case (no retune pending) — the lock is uncontended
                // and the take is a no-op. A same-mode `setvrx` is the only
                // writer; a failed retune (a mode the core can't retune) is
                // logged and the receiver keeps its previous filters.
                if let Some(r) = retune2.lock().unwrap().take() {
                    if let Err(e) = rx.retune(-(r.offset_hz as f64), r.bw_hz.max(1)) {
                        if std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[HUB] vrx retune failed: {e}");
                        }
                    }
                    let _ = rx.set_gain_db(r.gain_db);
                }
                // Peek non-destructively from our own reader cursor; the
                // buffer is shared with every other receiver on this slot
                // (auto-decode decoders etc.), so reading does not remove
                // samples from their view. On 0 we either caught up (idle)
                // or fell behind (resync: jump to the head and re-derive
                // the AGC/DC-block over one frame).
                let got = {
                    let mut g = ring2.lock().unwrap();
                    let base = g.base_seq();
                    if cursor < base {
                        cursor = base;
                        0
                    } else {
                        g.peek(cursor, &mut iq_buf, 1024)
                    }
                };
                if got == 0 {
                    std::thread::sleep(std::time::Duration::from_micros(500));
                    continue;
                }
                cursor += got as u64;
                if let Err(e) = rx.process(&iq_buf) {
                    eprintln!("[HUB] vrx demod err: {e}");
                }
            }
        })
        .map_err(|e| format!("spawn vrx demod thread: {e}"))?;

    let fanout2 = fanout.clone();
    let buf2 = buf.clone();
    let muted = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let muted2 = muted.clone();
    let slot = cfg.slot;
    let rate_u16 = state.rate_hz as u16;
    let audio_owner = owner.clone();
    // 40 ms per 24 ms tick, so a late tick can be caught up.
    let max_frame = (state.rate_hz as usize / 25).max(480);
    let fanout_task = tokio::spawn(async move {
        let mut tick = tokio::time::interval(tokio::time::Duration::from_millis(24));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut seq: u32 = 0;
        loop {
            let _ = tick.tick().await;
            let n = buf2.len();
            if n == 0 {
                continue;
            }
            if muted2.load(std::sync::atomic::Ordering::Relaxed) {
                let _ = buf2.drain(n);
                continue;
            }
            let max = n.min(max_frame);
            let samples = buf2.drain(max);
            if samples.is_empty() {
                continue;
            }
            let frame = WsEvent::Audio {
                owner: audio_owner.clone(),
                slot,
                seq,
                rate_hz: rate_u16,
                samples: std::sync::Arc::new(samples),
            };
            let _ = fanout2.send(frame);
            seq = seq.wrapping_add(1);
        }
    });

    Ok(VrxTask {
        state,
        offset,
        buf,
        stop,
        muted,
        demod: Some(demod),
        retune_req,
        fanout: Some(fanout_task),
        decode: decode_task,
    })
}

/// Build one shared [`SlotAutoBank`] for `slot` using a single Overlap-Save
/// [`FftChannelizer`] thread (one wideband `ImpulseBlanker` + one forward FFT
/// per slot) feeding all in-window digital mode decoders (FT8, FT4, JS8, WSPR,
/// FST4, Q65) at 12 kHz USB.
#[allow(clippy::too_many_arguments)]
fn spawn_slot_auto_bank(
    ring: std::sync::Arc<std::sync::Mutex<hl2::receiver::baseband_ring::BasebandRing>>,
    fanout: std::sync::Arc<Fanout>,
    slot: u8,
    nco_hz: u32,
    targets: &[(AutoMode, u32)],
    pskrep: crate::pskrep_hook::SharedPsk,
    kiss_tnc: KissTnc,
    vara_tnc: VaraTnc,
    speed_hz: std::sync::Arc<std::sync::atomic::AtomicU64>,
) -> Result<SlotAutoBank, String> {
    let source_rate_hz = speed_hz.load(std::sync::atomic::Ordering::Relaxed) as u32;
    let mut chan = FftChannelizer::new(source_rate_hz, true);
    let group_delay = chan.group_delay_samples();

    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut specs: Vec<ChannelSpec> = Vec::with_capacity(targets.len());
    let mut taps: Vec<std::sync::Arc<dyn hl2::receiver::RawSampleTap>> =
        Vec::with_capacity(targets.len());
    let mut entries: Vec<AutoEntry> = Vec::with_capacity(targets.len());
    let mut fm_demods: Vec<std::thread::JoinHandle<()>> = Vec::new();

    for &(auto_mode, freq_hz) in targets {
        let vrx_state = synthetic_vrx_state(slot, nco_hz, freq_hz, auto_mode);
        let rf = RfRef::Fixed {
            dial_hz: freq_hz,
            offset_hz: freq_hz as i32 - nco_hz as i32,
        };
        if auto_mode.is_fm() {
            let dec = ax25_shared_fm();
            let tap = std::sync::Arc::new(Ax25Tap::from_shared(dec.clone()))
                as std::sync::Arc<dyn hl2::receiver::RawSampleTap>;
            let decode = spawn_ax25_decode(
                dec,
                fanout.clone(),
                slot,
                vrx_state,
                None,
                rf,
                pskrep.clone(),
                kiss_tnc.clone(),
            );
            let rx_cfg = ReceiverConfig {
                mode: Mode::AprsFm,
                source_rate_hz,
                source_center_hz: -((freq_hz as i64 - nco_hz as i64) as f64),
                bandwidth_hz: Some(5_000),
                audio: AudioConfig {
                    rate_hz: VRX_FT8_RATE_HZ,
                    gain_db: 0.0,
                },
                tap: Some(tap),
                rade: None,
            };
            let mut rx = VirtualReceiver::new(rx_cfg, Box::new(DropSink))
                .map_err(|e| format!("auto fm build failed: {e}"))?;
            let ring_fm = ring.clone();
            let stop_fm = stop.clone();
            let speed_fm = speed_hz.clone();
            let th = std::thread::Builder::new()
                .name(format!("auto-fm-rx{slot}"))
                .spawn(move || {
                    let mut iq_buf: Vec<num_complex::Complex<f32>> = Vec::with_capacity(4096);
                    let mut cursor: u64 = 0;
                    let mut bound_rate = source_rate_hz;
                    let what = format!("auto fm rx{slot}");
                    loop {
                        if stop_fm.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        follow_speed(&mut rx, &speed_fm, &mut bound_rate, &what);
                        let got = {
                            let mut g = ring_fm.lock().unwrap();
                            let base = g.base_seq();
                            if cursor < base {
                                cursor = base;
                                0
                            } else {
                                g.peek(cursor, &mut iq_buf, 4096)
                            }
                        };
                        if got == 0 {
                            std::thread::sleep(std::time::Duration::from_micros(500));
                            continue;
                        }
                        cursor += got as u64;
                        let _ = rx.process(&iq_buf);
                    }
                })
                .map_err(|e| format!("spawn auto fm thread: {e}"))?;
            fm_demods.push(th);
            entries.push(AutoEntry {
                mode: auto_mode,
                freq_hz,
                decode,
            });
            continue;
        }
        let (tap, decode): (std::sync::Arc<dyn hl2::receiver::RawSampleTap>, DecodeTask) =
            match auto_mode {
                AutoMode::Ft8 => {
                    let dec = shared();
                    dec.lock().unwrap().set_group_delay_samples(group_delay);
                    let tap = std::sync::Arc::new(Ft8Tap::from_shared(dec.clone()));
                    let task = spawn_ft8_decode(
                        dec,
                        fanout.clone(),
                        slot,
                        vrx_state,
                        None,
                        rf.clone(),
                        pskrep.clone(),
                    );
                    (tap, task)
                }
                AutoMode::Js8 => {
                    let dec = js8_shared();
                    dec.lock().unwrap().set_group_delay_samples(group_delay);
                    let tap = std::sync::Arc::new(Js8Tap::from_shared(dec.clone()));
                    let task = spawn_js8_decode(
                        dec,
                        fanout.clone(),
                        slot,
                        vrx_state,
                        None,
                        rf.clone(),
                        pskrep.clone(),
                    );
                    (tap, task)
                }
                AutoMode::Ft4 => {
                    let dec = ft4_shared();
                    dec.lock().unwrap().set_group_delay_samples(group_delay);
                    let tap = std::sync::Arc::new(Ft4Tap::from_shared(dec.clone()));
                    let task = spawn_ft4_decode(
                        dec,
                        fanout.clone(),
                        slot,
                        vrx_state,
                        None,
                        rf.clone(),
                        pskrep.clone(),
                    );
                    (tap, task)
                }
                AutoMode::Wspr => {
                    let dec = wspr_shared();
                    dec.lock().unwrap().set_group_delay_samples(group_delay);
                    let tap = std::sync::Arc::new(WsprTap::from_shared(dec.clone()));
                    let task = spawn_wspr_decode(
                        dec,
                        fanout.clone(),
                        slot,
                        vrx_state,
                        None,
                        rf.clone(),
                        pskrep.clone(),
                    );
                    (tap, task)
                }
                AutoMode::Fst4 => {
                    let dec = fst4_shared();
                    dec.lock().unwrap().set_group_delay_samples(group_delay);
                    let tap = std::sync::Arc::new(Fst4Tap::from_shared(dec.clone()));
                    let task = spawn_fst4_decode(
                        dec,
                        fanout.clone(),
                        slot,
                        vrx_state,
                        None,
                        rf.clone(),
                        pskrep.clone(),
                    );
                    (tap, task)
                }
                AutoMode::Q65 => {
                    let dec = q65_shared();
                    dec.lock().unwrap().set_group_delay_samples(group_delay);
                    let tap = std::sync::Arc::new(Q65Tap::from_shared(dec.clone()));
                    let task = spawn_q65_decode(
                        dec,
                        fanout.clone(),
                        slot,
                        vrx_state,
                        None,
                        rf.clone(),
                        pskrep.clone(),
                    );
                    (tap, task)
                }
                AutoMode::Jtty => {
                    let dec = jtty_shared();
                    dec.lock().unwrap().set_group_delay_samples(group_delay);
                    let tap = std::sync::Arc::new(JttyTap::from_shared(dec.clone()));
                    let task = spawn_jtty_decode(
                        dec,
                        fanout.clone(),
                        slot,
                        vrx_state,
                        None,
                        rf.clone(),
                        pskrep.clone(),
                    );
                    (tap, task)
                }
                AutoMode::Vara => {
                    let dec = vara_shared();
                    dec.lock().unwrap().set_group_delay_samples(group_delay);
                    arm_vara_env_watches(&dec);
                    let tap = std::sync::Arc::new(VaraTap::from_shared(dec.clone()));
                    let task = spawn_vara_decode(
                        dec,
                        fanout.clone(),
                        slot,
                        vrx_state,
                        None,
                        rf.clone(),
                        pskrep.clone(),
                        vara_tnc.clone(),
                    );
                    (tap, task)
                }
                AutoMode::AprsHf => {
                    let dec = ax25_shared_hf();
                    let tap = std::sync::Arc::new(Ax25Tap::from_shared(dec.clone()));
                    let task = spawn_ax25_decode(
                        dec,
                        fanout.clone(),
                        slot,
                        vrx_state,
                        None,
                        rf.clone(),
                        pskrep.clone(),
                        kiss_tnc.clone(),
                    );
                    (tap, task)
                }
                AutoMode::AprsFm => unreachable!("handled above"),
            };
        let chan_id = taps.len() as u64;
        specs.push(ChannelSpec {
            id: chan_id,
            rf_offset_hz: (freq_hz as i64 - nco_hz as i64) as f64,
        });
        taps.push(tap);
        entries.push(AutoEntry {
            mode: auto_mode,
            freq_hz,
            decode,
        });
    }

    if specs.is_empty() {
        return Ok(SlotAutoBank {
            entries,
            stop,
            channelizer: None,
            fm_demods,
        });
    }

    chan.set_channels(&specs);
    let stop2 = stop.clone();
    let specs_clone = specs;
    let channelizer = std::thread::Builder::new()
        .name(format!("auto-chan-rx{slot}"))
        .spawn(move || {
            let mut chan = chan;
            let mut iq_buf: Vec<num_complex::Complex<f32>> = Vec::with_capacity(4096);
            let mut cursor: u64 = 0;
            let mut bound_rate = source_rate_hz;
            loop {
                if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let want_rate = speed_hz.load(std::sync::atomic::Ordering::Relaxed) as u32;
                if want_rate != bound_rate
                    && want_rate >= hl2::receiver::CHAN_OUT_RATE_HZ
                    && want_rate.is_multiple_of(hl2::receiver::CHAN_OUT_RATE_HZ)
                {
                    bound_rate = want_rate;
                    chan = FftChannelizer::new(want_rate, true);
                    chan.set_channels(&specs_clone);
                    if std::env::var("HL2_DEBUG").is_ok() {
                        eprintln!("[HUB] auto channelizer rx{slot} rebound to {want_rate} Hz");
                    }
                }
                let got = {
                    let mut g = ring.lock().unwrap();
                    let base = g.base_seq();
                    if cursor < base {
                        cursor = base;
                        0
                    } else {
                        g.peek(cursor, &mut iq_buf, 4096)
                    }
                };
                if got == 0 {
                    std::thread::sleep(std::time::Duration::from_micros(500));
                    continue;
                }
                cursor += got as u64;
                chan.process(&iq_buf, |id, audio| {
                    if let Some(tap) = taps.get(id as usize) {
                        tap.append(audio);
                    }
                });
            }
        })
        .map_err(|e| format!("spawn auto channelizer thread: {e}"))?;

    Ok(SlotAutoBank {
        entries,
        stop,
        channelizer: Some(channelizer),
        fm_demods,
    })
}

/// Run once per demod-loop iteration: if the hub's DDC rate changed, rebuild
/// this receiver's DSP in place for it (thread, sink and decoder survive).
/// `bound_rate` is updated even on failure so a bad rate is logged once.
fn follow_speed(
    rx: &mut VirtualReceiver,
    speed_hz: &std::sync::atomic::AtomicU64,
    bound_rate: &mut u32,
    what: &str,
) {
    let want = speed_hz.load(std::sync::atomic::Ordering::Relaxed) as u32;
    if want == *bound_rate {
        return;
    }
    *bound_rate = want;
    match rx.set_source_rate(want) {
        Ok(()) => {
            if std::env::var("HL2_DEBUG").is_ok() {
                eprintln!("[HUB] {what} demod rebound to {want} Hz");
            }
        }
        Err(e) => eprintln!("[HUB] {what} demod rebind to {want} Hz failed: {e}"),
    }
}

/// The synthetic [`VrxState`] stamped onto auto-decode rows (see
/// `spawn_auto` doc for why). `muted: true` is the UI's "this was an
/// auto row" flag; everything else mirrors `auto_to_vrx_mode`'s output.
fn synthetic_vrx_state(slot: u8, nco_hz: u32, freq_hz: u32, auto_mode: AutoMode) -> VrxState {
    VrxState {
        slot,
        offset_hz: (freq_hz as i64 - nco_hz as i64) as i32,
        mode: auto_to_vrx_mode(auto_mode),
        bw_hz: 3_000,
        gain_db: 0.0,
        rate_hz: VRX_FT8_RATE_HZ,
        muted: true,
    }
}

/// Park until the next UTC slot boundary of `period_ms` has closed plus
/// `margin_ms` (e.g. +180 ms so the trailing samples and channelizer group
/// delay have arrived), checking `stop` every ≤ 150 ms so teardown stays prompt.
/// Returns `Some(slot_ms)` (the closed slot anchor) or `None` if stopped.
fn wait_for_slot_close(
    period_ms: u64,
    margin_ms: u64,
    last_decoded_slot: u64,
    stop: &std::sync::atomic::AtomicBool,
) -> Option<u64> {
    loop {
        if stop.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let closed = (now_ms / period_ms) * period_ms;
        if closed > last_decoded_slot && now_ms >= closed.saturating_add(margin_ms) {
            return Some(closed);
        }
        let target_ms = if closed > last_decoded_slot {
            closed.saturating_add(margin_ms)
        } else {
            closed.saturating_add(period_ms).saturating_add(margin_ms)
        };
        let wait_ms = target_ms.saturating_sub(now_ms).clamp(10, 150);
        std::thread::sleep(std::time::Duration::from_millis(wait_ms));
    }
}

/// Shared wall-clock-anchored slot-decode thread spawner used by every
/// UTC-slotted digital mode (FT8, FT4, WSPR, FST4, Q65).
#[allow(clippy::too_many_arguments)]
fn spawn_slotted_decode<M, F>(
    label: &'static str,
    period_ms: u64,
    fanout: std::sync::Arc<Fanout>,
    vrx_slot: u8,
    vrx: VrxState,
    owner: Option<ClientId>,
    rf: RfRef,
    pskrep: crate::pskrep_hook::SharedPsk,
    mut decode_fn: F,
) -> DecodeTask
where
    M: hl2_common::DecodedMessage,
    F: FnMut(u64) -> Result<Vec<M>, Box<dyn std::error::Error + Send + Sync>> + Send + 'static,
{
    const SLOT_MARGIN_MS: u64 = 180;
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    let th = std::thread::Builder::new()
        .name(format!("vrx-{label}-decode-rx{vrx_slot}"))
        .stack_size(MODE_DECODE_THREAD_STACK)
        .spawn(move || {
            let mut last_decoded_slot = 0u64;
            while let Some(slot) =
                wait_for_slot_close(period_ms, SLOT_MARGIN_MS, last_decoded_slot, &stop2)
            {
                if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let res = decode_fn(slot);
                if res.is_ok() {
                    last_decoded_slot = slot;
                }
                match res {
                    Ok(msgs) if !msgs.is_empty() => {
                        let n = msgs.len();
                        if std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[HUB] {label} slot {slot} decoded {n} row(s)");
                        }
                        let mut vrx = vrx;
                        vrx.offset_hz = rf.offset_hz();
                        let rf_hz = rf.rf_hz();
                        let (log, spotted) = on_decodes(&msgs, vrx, rf_hz, &pskrep);
                        let _ = fanout.send(WsEvent::Log {
                            owner: owner.clone(),
                            log,
                        });
                        if spotted > 0 && std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[HUB] {label} slot {slot}: {spotted} spot(s) queued");
                        }
                    }
                    Ok(_) => {}
                    Err(e) => {
                        if std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[HUB] {label} decode err: {e}");
                        }
                    }
                }
            }
        })
        .expect("spawn slotted decode thread");
    DecodeTask {
        stop,
        thread: Some(th),
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_ft8_decode(
    shared: hl2::receiver::SharedDecoder,
    fanout: std::sync::Arc<Fanout>,
    vrx_slot: u8,
    vrx: VrxState,
    owner: Option<ClientId>,
    rf: RfRef,
    pskrep: crate::pskrep_hook::SharedPsk,
) -> DecodeTask {
    spawn_slotted_decode(
        "ft8",
        hl2::receiver::FT8_SLOT_MS,
        fanout,
        vrx_slot,
        vrx,
        owner,
        rf,
        pskrep,
        move |slot| decode_closed_slot(&shared, slot),
    )
}

#[allow(clippy::too_many_arguments)]
fn spawn_ft4_decode(
    shared: hl2::receiver::Ft4SharedDecoder,
    fanout: std::sync::Arc<Fanout>,
    vrx_slot: u8,
    vrx: VrxState,
    owner: Option<ClientId>,
    rf: RfRef,
    pskrep: crate::pskrep_hook::SharedPsk,
) -> DecodeTask {
    spawn_slotted_decode(
        "ft4",
        hl2::receiver::FT4_SLOT_MS,
        fanout,
        vrx_slot,
        vrx,
        owner,
        rf,
        pskrep,
        move |slot| ft4_decode_closed_slot(&shared, slot),
    )
}

#[allow(clippy::too_many_arguments)]
fn spawn_wspr_decode(
    shared: hl2::receiver::WsprSharedDecoder,
    fanout: std::sync::Arc<Fanout>,
    vrx_slot: u8,
    vrx: VrxState,
    owner: Option<ClientId>,
    rf: RfRef,
    pskrep: crate::pskrep_hook::SharedPsk,
) -> DecodeTask {
    spawn_slotted_decode(
        "wspr",
        hl2::receiver::WSPR_SLOT_MS,
        fanout,
        vrx_slot,
        vrx,
        owner,
        rf,
        pskrep,
        move |slot| wspr_decode_closed_slot(&shared, slot),
    )
}

#[allow(clippy::too_many_arguments)]
fn spawn_fst4_decode(
    shared: hl2::receiver::Fst4SharedDecoder,
    fanout: std::sync::Arc<Fanout>,
    vrx_slot: u8,
    vrx: VrxState,
    owner: Option<ClientId>,
    rf: RfRef,
    pskrep: crate::pskrep_hook::SharedPsk,
) -> DecodeTask {
    let period_ms = shared
        .lock()
        .map(|g| g.period().slot_ms())
        .unwrap_or(Fst4Period::S60.slot_ms());
    spawn_slotted_decode(
        "fst4",
        period_ms,
        fanout,
        vrx_slot,
        vrx,
        owner,
        rf,
        pskrep,
        move |slot| fst4_decode_closed_slot(&shared, slot),
    )
}

#[allow(clippy::too_many_arguments)]
fn spawn_q65_decode(
    shared: hl2::receiver::Q65SharedDecoder,
    fanout: std::sync::Arc<Fanout>,
    vrx_slot: u8,
    vrx: VrxState,
    owner: Option<ClientId>,
    rf: RfRef,
    pskrep: crate::pskrep_hook::SharedPsk,
) -> DecodeTask {
    let period_ms = shared
        .lock()
        .map(|g| g.period().slot_ms())
        .unwrap_or(Q65Period::S30.slot_ms());
    spawn_slotted_decode(
        "q65",
        period_ms,
        fanout,
        vrx_slot,
        vrx,
        owner,
        rf,
        pskrep,
        move |slot| q65_decode_closed_slot(&shared, slot),
    )
}

/// The shared decode tail (all digital modes): build the mode-agnostic
/// [`hl2_common::DecodeLog`] by reading each message through the
/// [`hl2_common::DecodedMessage`] trait, spot each qualifying message into
/// the PSK Reporter sink, and return the log (to broadcast) + the number of
/// spots queued.
///
/// Also monitors ensemble `dt_sec` across ≥ 4 simultaneous decodes to warn
/// (throttled) if the host system clock has drifted > 0.6 s from UTC.
fn on_decodes<T: hl2_common::DecodedMessage>(
    msgs: &[T],
    vrx: VrxState,
    rf_hz: u32,
    pskrep: &crate::pskrep_hook::SharedPsk,
) -> (hl2_common::DecodeLog, usize) {
    if msgs.len() >= 4 {
        let mut dts: Vec<f32> = msgs
            .iter()
            .map(|m| m.dt_sec())
            .filter(|d| d.is_finite())
            .collect();
        if dts.len() >= 4 {
            let mid = dts.len() / 2;
            let (_, &mut median_dt, _) = dts.select_nth_unstable_by(mid, f32::total_cmp);
            if median_dt.abs() > 0.6 {
                static LAST_WARN_SEC: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(0);
                let now_sec = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let prev = LAST_WARN_SEC.load(std::sync::atomic::Ordering::Relaxed);
                if now_sec.saturating_sub(prev) >= 300
                    && LAST_WARN_SEC
                        .compare_exchange(
                            prev,
                            now_sec,
                            std::sync::atomic::Ordering::Relaxed,
                            std::sync::atomic::Ordering::Relaxed,
                        )
                        .is_ok()
                {
                    eprintln!(
                        "[HUB] clock drift warning: {} median dt={median_dt:+.2}s across {} decodes (check NTP/chrony)",
                        msgs[0].mode(),
                        dts.len()
                    );
                }
            }
        }
    }
    let log = hl2_common::DecodeLog {
        decodes: msgs.iter().map(|m| decode_row(m, vrx)).collect(),
    };
    let mut spotted = 0usize;
    if rf_hz != 0 {
        let mut g = pskrep.lock().unwrap();
        for m in msgs {
            if g.spot(m, rf_hz) {
                spotted += 1;
            }
        }
    }
    (log, spotted)
}

/// Map one decoded message (any digital mode) to its wire
/// [`hl2_common::DecodeRow`], stamping the producing receiver's
/// [`VrxState`] (slot, NCO offset, mode, bandwidth, gain) onto the row so
/// the UI can attribute the decode to the exact receiver — not just the
/// slot. Reads everything through the [`hl2_common::DecodedMessage`] trait,
/// so a new mode needs no API-layer change here.
fn decode_row<T: hl2_common::DecodedMessage>(m: &T, vrx: VrxState) -> hl2_common::DecodeRow {
    hl2_common::DecodeRow {
        text: m.display().to_string(),
        freq_hz: m.freq_hz(),
        dt_sec: m.dt_sec(),
        snr_db: m.snr_db(),
        slot_ms: m.slot_ms(),
        vrx,
        id: m.message_id(),
    }
}

/// Spawn the continuous JS8 decode **thread**: every 500 ms it calls
/// [`js8_step`], which — per the js8call `decodeEnqueueReadyExperiment`
/// rules — snapshots and decodes any of the five JS8 speeds (A/B/C/E/I)
/// whose cycle data is (now or already) fully in the rolling buffer since
/// the last re-arm (~1.5 s). Re-decodes of the same transmission are
/// dropped by the decoder before we see them. Each frame of a multi-frame
/// message arrives with the text so far and the message's id, so the UI
/// keeps one row per message.
///
/// A dedicated std thread, not a tokio task: the decode burst is heavy
/// (FFT temporaries + multi-pass decode across up to five speeds) and
/// must not share a Rocket worker with the WS fan-out path — that is what
/// stalled the UI's spectrum/audio on a hot decode and overflowed a
/// worker's stack once. Same shape as the demod thread: `AtomicBool` stop
/// flag checked between ticks, `thread::join` on `VrxTask::stop`.
/// `broadcast::Sender::send` and the mutexes touched here are all std
/// (non-blocking / bounded), so no runtime is needed.
fn spawn_js8_decode(
    shared: Js8SharedDecoder,
    fanout: std::sync::Arc<Fanout>,
    vrx_slot: u8,
    vrx: VrxState,
    owner: Option<ClientId>,
    rf: RfRef,
    pskrep: crate::pskrep_hook::SharedPsk,
) -> DecodeTask {
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    let slot_name = vrx_slot;
    let th = std::thread::Builder::new()
        .name(format!("vrx-js8-decode-rx{slot_name}"))
        .stack_size(MODE_DECODE_THREAD_STACK)
        .spawn(move || {
            loop {
                if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                // Tick every 500 ms: the decoder re-arms each speed
                // independently every ~1.5 s, so sub-1 s ticks only add
                // CPU without adding decodes; 500 ms still lets `stop`
                // join quickly (we sleep in 100 ms slices).
                for _ in 0..5 {
                    if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }

                // Defensive: skip the burst if stop was set since the last
                // slice check — see the FT8/FT4 loops for the full
                // rationale. `js8_step` is lighter than the FT8/FT4 bursts
                // but can still take a few hundred ms for five speeds.
                if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0);
                match js8_step(&shared, now_ms) {
                    Ok(msgs) if !msgs.is_empty() => {
                        let n = msgs.len();
                        if std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[HUB] js8 step decoded {n} frame(s)");
                        }
                        let mut vrx = vrx;
                        vrx.offset_hz = rf.offset_hz();
                        let rf_hz = rf.rf_hz();
                        let (log, spotted) = on_decodes(&msgs, vrx, rf_hz, &pskrep);
                        if spotted > 0 && std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[HUB] js8: {spotted} spot(s) queued");
                        }
                        // Fire-and-forget broadcast: if all websockets are
                        // gone (or lagged) the send returns `Err`, and
                        // that's fine — dedup / re-arm is in the decoder,
                        // not in us, so no retry.
                        let _ = fanout.send(WsEvent::Log {
                            owner: owner.clone(),
                            log,
                        });
                    }
                    Ok(_) => {}
                    Err(e) => {
                        if std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[HUB] js8 decode err: {e}");
                        }
                    }
                }
            }
        })
        .expect("spawn js8 decode thread");
    DecodeTask {
        stop,
        thread: Some(th),
    }
}

fn spawn_jtty_decode(
    shared: JttySharedDecoder,
    fanout: std::sync::Arc<Fanout>,
    vrx_slot: u8,
    vrx: VrxState,
    owner: Option<ClientId>,
    rf: RfRef,
    pskrep: crate::pskrep_hook::SharedPsk,
) -> DecodeTask {
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    let slot_name = vrx_slot;
    let th = std::thread::Builder::new()
        .name(format!("vrx-jtty-decode-rx{slot_name}"))
        .stack_size(MODE_DECODE_THREAD_STACK)
        .spawn(move || {
            loop {
                if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                // JTTY steps every quarter frame (472 ms); poll at ~500 ms in
                // 100 ms slices so stop/retune joins promptly.
                for _ in 0..5 {
                    if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0);
                match jtty_step(&shared, now_ms) {
                    Ok(msgs) if !msgs.is_empty() => {
                        let mut vrx = vrx;
                        vrx.offset_hz = rf.offset_hz();
                        let rf_hz = rf.rf_hz();
                        let (log, spotted) = on_decodes(&msgs, vrx, rf_hz, &pskrep);
                        if spotted > 0 && std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[HUB] jtty: {spotted} spot(s) queued");
                        }
                        let _ = fanout.send(WsEvent::Log {
                            owner: owner.clone(),
                            log,
                        });
                    }
                    Ok(_) => {}
                    Err(e) => {
                        if std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[HUB] jtty decode err: {e}");
                        }
                    }
                }
            }
        })
        .expect("spawn jtty decode thread");
    DecodeTask {
        stop,
        thread: Some(th),
    }
}

fn arm_vara_env_watches(shared: &VaraSharedDecoder) {
    if let Ok(raw) = std::env::var("HL2_VARA_WATCH") {
        if let Ok(mut guard) = shared.lock() {
            for call in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                guard.watch_callsign(call);
            }
        }
    }
}

fn append_vara_log(rf_hz: u32, msgs: &[hl2::receiver::VaraMessage]) {
    let Ok(path) = std::env::var("HL2_VARA_LOG") else {
        return;
    };
    if path.is_empty() {
        return;
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        use std::io::Write;
        for m in msgs {
            let _ = writeln!(
                f,
                "{},{},{:.1},{:.1},{}",
                m.slot_ms, rf_hz, m.snr_db, m.cfo_hz, m.text
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_vara_decode(
    shared: VaraSharedDecoder,
    fanout: std::sync::Arc<Fanout>,
    vrx_slot: u8,
    vrx: VrxState,
    owner: Option<ClientId>,
    rf: RfRef,
    pskrep: crate::pskrep_hook::SharedPsk,
    vara_tnc: VaraTnc,
) -> DecodeTask {
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    let slot_name = vrx_slot;
    let th = std::thread::Builder::new()
        .name(format!("vrx-vara-decode-rx{slot_name}"))
        .stack_size(MODE_DECODE_THREAD_STACK)
        .spawn(move || {
            let mut synced_watch_rev = 0u64;
            let mut armed_tnc_calls: Vec<String> = Vec::new();
            loop {
                if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let rev = vara_tnc.watch_revision();
                if rev != synced_watch_rev {
                    synced_watch_rev = rev;
                    let calls = vara_tnc.watched_calls();
                    if let Ok(mut guard) = shared.lock() {
                        for c in calls {
                            if !armed_tnc_calls.contains(&c) {
                                guard.watch_callsign(&c);
                                armed_tnc_calls.push(c);
                            }
                        }
                    }
                }
                for _ in 0..5 {
                    if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0);
                match vara_step(&shared, now_ms) {
                    Ok(msgs) if !msgs.is_empty() => {
                        let mut vrx = vrx;
                        vrx.offset_hz = rf.offset_hz();
                        let rf_hz = rf.rf_hz();
                        for m in &msgs {
                            vara_tnc.publish_vara(m);
                            if std::env::var("HL2_DEBUG").is_ok() {
                                eprintln!(
                                    "[HUB] vara {} Hz ({:+.1} dB): {}",
                                    rf_hz, m.snr_db, m.text
                                );
                            }
                        }
                        append_vara_log(rf_hz, &msgs);
                        let (log, spotted) = on_decodes(&msgs, vrx, rf_hz, &pskrep);
                        if spotted > 0 && std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[HUB] vara: {spotted} spot(s) queued");
                        }
                        let _ = fanout.send(WsEvent::Log {
                            owner: owner.clone(),
                            log,
                        });
                    }
                    Ok(_) => {}
                    Err(e) => {
                        if std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[HUB] vara decode err: {e}");
                        }
                    }
                }
            }
        })
        .expect("spawn vara decode thread");
    DecodeTask {
        stop,
        thread: Some(th),
    }
}

/// Forward what a RADE receiver hears to the decode log: one row per over,
/// updated as it develops. The decoding itself happens on the demod thread.
///
/// Nothing here goes near PSK Reporter: RADE stations are only logged.
fn spawn_rade_log(
    monitor: hl2::receiver::RadeMonitor,
    fanout: std::sync::Arc<Fanout>,
    vrx: VrxState,
    owner: ClientId,
    rf: RfRef,
) -> DecodeTask {
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    let th = std::thread::Builder::new()
        .name(format!("vrx-rade-log-rx{}", vrx.slot))
        .spawn(move || {
            while !stop2.load(std::sync::atomic::Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(200));
                let msgs = match monitor.lock() {
                    Ok(mut log) => log.drain(),
                    Err(_) => return,
                };
                if msgs.is_empty() {
                    continue;
                }
                let mut vrx = vrx;
                vrx.offset_hz = rf.offset_hz();
                if std::env::var("HL2_DEBUG").is_ok() {
                    for m in &msgs {
                        eprintln!(
                            "[HUB] rade {} Hz ({:+.1} dB): {}",
                            rf.rf_hz(),
                            m.snr_db,
                            m.text
                        );
                    }
                }
                let _ = fanout.send(WsEvent::Log {
                    owner: Some(owner.clone()),
                    log: hl2_common::DecodeLog {
                        decodes: msgs.iter().map(|m| decode_row(m, vrx)).collect(),
                    },
                });
            }
        })
        .expect("spawn rade log thread");
    DecodeTask {
        stop,
        thread: Some(th),
    }
}

fn append_aprs_log(rf_hz: u32, msgs: &[hl2::receiver::Ax25Message]) {
    let Ok(path) = std::env::var("HL2_APRS_LOG") else {
        return;
    };
    if path.is_empty() {
        return;
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        use std::io::Write;
        for m in msgs {
            let grid = m
                .aprs
                .as_ref()
                .and_then(|p| p.position.as_ref())
                .map(|p| p.grid.as_str())
                .unwrap_or("");
            let _ = writeln!(
                f,
                "{},{},{},{:.1},{},{},{},{},{}",
                m.slot_ms,
                rf_hz,
                m.baud,
                m.snr_db,
                m.frame.src.display_no_star(),
                m.frame.dest.display_no_star(),
                m.frame.path_string(),
                grid,
                m.tnc2
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_ax25_decode(
    shared: Ax25SharedDecoder,
    fanout: std::sync::Arc<Fanout>,
    vrx_slot: u8,
    vrx: VrxState,
    owner: Option<ClientId>,
    rf: RfRef,
    pskrep: crate::pskrep_hook::SharedPsk,
    kiss_tnc: KissTnc,
) -> DecodeTask {
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    let slot_name = vrx_slot;
    let th = std::thread::Builder::new()
        .name(format!("vrx-ax25-decode-rx{slot_name}"))
        .stack_size(MODE_DECODE_THREAD_STACK)
        .spawn(move || {
            loop {
                if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
                if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0);
                let msgs = ax25_step(&shared, now_ms);
                if msgs.is_empty() {
                    continue;
                }
                let mut vrx = vrx;
                vrx.offset_hz = rf.offset_hz();
                let rf_hz = rf.rf_hz();
                for m in &msgs {
                    kiss_tnc.publish_ax25(0, &m.raw);
                    if std::env::var("HL2_DEBUG").is_ok() {
                        eprintln!(
                            "[HUB] ax25 ({}b) {} Hz ({:+.1} dB): {}",
                            m.baud, rf_hz, m.snr_db, m.text
                        );
                    }
                }
                append_aprs_log(rf_hz, &msgs);
                let (log, spotted) = on_decodes(&msgs, vrx, rf_hz, &pskrep);
                if spotted > 0 && std::env::var("HL2_DEBUG").is_ok() {
                    eprintln!("[HUB] ax25: {spotted} spot(s) queued");
                }
                let _ = fanout.send(WsEvent::Log {
                    owner: owner.clone(),
                    log,
                });
            }
        })
        .expect("spawn ax25 decode thread");
    DecodeTask {
        stop,
        thread: Some(th),
    }
}

/// The spectrum pipeline. Reads `Hl2Event`s from the Hl2 pump and, for
/// every spectrum source somebody is displaying (`demand[src_key] > 0`:
/// EP4 wideband and/or any of the EP6 RX slots), accumulates one FFT
/// window, computes the magnitude spectrum and max-pools it into
/// `cfg.wideband_bins` linear bins. Sources nobody displays cost nothing.
/// The most recent frame per source is broadcast at most once every
/// `BROADCAST_INTERVAL_MS`, tagged with its source; each connection forwards
/// only its own source's frames (and computes its own S-meter from them).
///
/// Exits when the pump's channel closes.
const BROADCAST_INTERVAL_MS: u64 = 33; // ~30 fps
async fn run_spectral(
    cfg: HubConfig,
    mut ev_rx: mpsc::UnboundedReceiver<Hl2Event>,
    fanout: std::sync::Arc<Fanout>,
    demand: std::sync::Arc<std::sync::Mutex<[usize; SPECTRUM_SOURCES]>>,
    ctrl: Hl2,
    session: std::sync::Arc<Mutex<Option<Session>>>,
    sample_fmt: hl2::protocol::data::SampleFormat,
) {
    use num_complex::Complex;
    let n_fft = cfg.accumulate_blocks * IQ_PAIRS_PER_BLOCK;

    // Optional automatic LNA gain controller (opt-in via `HL2_AUTO_LNA=1`).
    let mut auto_lna = std::env::var("HL2_AUTO_LNA")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .then(AutoLna::default);
    let mut lna_check = tokio::time::interval(tokio::time::Duration::from_millis(500));
    lna_check.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let started_at = std::time::Instant::now();

    // Hann window, applied as samples are accumulated.
    let window: Vec<f32> = (0..n_fft)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n_fft as f32).cos()))
        .collect();

    let mut acc: [Vec<Complex<f32>>; SPECTRUM_SOURCES] = Default::default();
    let mut latest: [Option<std::sync::Arc<Vec<u16>>>; SPECTRUM_SOURCES] = Default::default();
    let mut buf: Vec<Complex<f32>> = Vec::with_capacity(n_fft);

    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(n_fft);

    // Take one FFT window off the front of `acc`: remove DC, FFT, pool to
    // display bins.
    let mut frame = |acc: &mut Vec<Complex<f32>>| -> Vec<u16> {
        let n = n_fft.min(acc.len());
        buf.clear();
        buf.extend_from_slice(&acc[..n]);
        acc.drain(..n);
        if n > 0 {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for x in buf.iter() {
                re += x.re;
                im += x.im;
            }
            let (re, im) = (re / n as f32, im / n as f32);
            for x in buf.iter_mut() {
                x.re -= re;
                x.im -= im;
            }
        }
        fft.process(buf.as_mut_slice());
        let mut mags = Vec::with_capacity(cfg.wideband_bins);
        display_mags_into(&buf, cfg.wideband_bins, &mut mags);
        mags
    };
    let push = |acc: &mut Vec<Complex<f32>>, re: f32, im: f32| {
        let w = window[acc.len() % n_fft];
        acc.push(Complex::new(re * w, im * w));
    };

    let mut tick = tokio::time::interval(tokio::time::Duration::from_millis(BROADCAST_INTERVAL_MS));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        tokio::select! {
            biased; // Keep up with the pump first; broadcast is best-effort.

            res = ev_rx.recv() => {
                let Some(ev) = res else { break };
                let want = *demand.lock().unwrap();
                // A source nobody displays any more starts clean next time.
                for k in 0..SPECTRUM_SOURCES {
                    if want[k] == 0 && !acc[k].is_empty() {
                        acc[k].clear();
                        latest[k] = None;
                    }
                }
                match ev {
                    Hl2Event::Block(b) => {
                        if let Some(al) = auto_lna.as_mut() {
                            al.observe_wideband_peak(wideband_peak_dbfs(&b.samples, sample_fmt));
                        }
                        if want[0] > 0 {
                            for &v in &b.samples {
                                push(&mut acc[0], v as f32 / 32768.0, 0.0);
                            }
                            if acc[0].len() >= n_fft {
                                latest[0] = Some(std::sync::Arc::new(frame(&mut acc[0])));
                            }
                        }
                    }
                    Hl2Event::Baseband(bc) => {
                        for k in 1..SPECTRUM_SOURCES {
                            if want[k] == 0 {
                                continue;
                            }
                            let Some(iq) = bc.per_rx.get(k - 1) else { continue };
                            for &c in iq {
                                push(&mut acc[k], c.re, c.im);
                            }
                            if acc[k].len() >= n_fft {
                                latest[k] = Some(std::sync::Arc::new(frame(&mut acc[k])));
                            }
                        }
                    }
                    Hl2Event::CmdAck { raddr, data, .. } => {
                        if std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[HUB] EP6 ack raddr=0x{raddr:02x} data=0x{data:08x}");
                        }
                    }
                }
            }

            _ = lna_check.tick(), if auto_lna.is_some() => {
                if let Some(al) = auto_lna.as_mut() {
                    let now_ms = started_at.elapsed().as_millis() as u64;
                    let cur_lna = ctrl.lna_gain().await;
                    let status = ctrl.status();
                    if let Some(next_lna) = al.step(now_ms, cur_lna, &status) {
                        if let Err(e) = ctrl.set_lna_gain(next_lna).await {
                            eprintln!("[HUB] auto-lna set {next_lna} dB failed: {e}");
                        } else {
                            let mut guard = session.lock().await;
                            if let Some(s) = guard.as_mut() {
                                s.lna_gain_db = next_lna;
                            }
                            drop(guard);
                            let _ = fanout.send(WsEvent::Changed);
                            if std::env::var("HL2_DEBUG").is_ok() {
                                eprintln!(
                                    "[HUB] auto-lna {cur_lna:+} -> {next_lna:+} dB (overloads={})",
                                    status.adc_overload_events
                                );
                            }
                        }
                    }
                }
            }

            _ = tick.tick() => {
                for (k, slot) in latest.iter_mut().enumerate() {
                    if let Some(mags) = slot.take() {
                        let _ = fanout.send(WsEvent::Wideband { src: k as u8, mags });
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A RADE receiver end to end: the `hl2-rade` test over (callsign K1ABC) as
    /// slot baseband in, 16 kHz speech frames and one developing log row out.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn rade_receiver_streams_speech_and_logs_the_callsign() {
        use std::sync::{Arc, Mutex as StdMutex, atomic::AtomicU64};
        // Real audio has the signal on both sidebands; the receiver takes one.
        let audio: Vec<f32> = include_bytes!("../../rade/tests/data/signal.i16")
            .chunks_exact(2)
            .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32_768.0 * 1e-4)
            .collect();
        let iq: Vec<num_complex::Complex<f32>> = audio
            .windows(2)
            .flat_map(|w| (0..6).map(|k| w[0] + (w[1] - w[0]) * k as f32 / 6.0))
            .map(|re| num_complex::Complex::new(re, 0.0))
            .collect();

        let ring = Arc::new(StdMutex::new(
            hl2::receiver::baseband_ring::BasebandRing::new(65_536),
        ));
        let fanout = Arc::new(Fanout::new());
        let mut sub = fanout.subscribe();
        let cfg = VrxCfg {
            slot: 1,
            offset_hz: 0,
            mode: VrxMode::Rade,
            bw_hz: 3_000,
            gain_db: 0.0,
        };
        let task = spawn_vrx(
            ring.clone(),
            fanout.clone(),
            ClientId::default(),
            &cfg,
            Arc::new(StdMutex::new(crate::pskrep_hook::Pskrep::from_env())),
            KissTnc::disabled(),
            VaraTnc::disabled(),
            Arc::new(AtomicU64::new(48_000)),
            Default::default(),
        )
        .await
        .expect("spawn");
        assert_eq!(task.state.rate_hz, 16_000);

        // Ten times real time, so most audio is dropped; the log is not.
        for block in iq.chunks(4_800) {
            ring.lock().unwrap().push(block);
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        let wait = std::time::Duration::from_secs(20);
        let row = tokio::time::timeout(wait, async {
            loop {
                if let Ok(WsEvent::Log { log, .. }) = sub.control.recv().await
                    && let Some(r) = log.decodes.iter().find(|r| r.text.contains("K1ABC"))
                {
                    return r.clone();
                }
            }
        })
        .await
        .expect("callsign row");
        assert_eq!(row.vrx.mode, VrxMode::Rade);
        assert!(row.id.is_some(), "rows of one over replace each other");
        let (rate, loud) = tokio::time::timeout(wait, async {
            loop {
                if let Ok(WsEvent::Audio {
                    rate_hz, samples, ..
                }) = sub.stream.recv().await
                {
                    return (rate_hz, samples.iter().any(|s| *s != 0));
                }
            }
        })
        .await
        .expect("audio frame");
        assert_eq!((rate, loud), (16_000, true));
    }

    fn dev(last: u8, in_service: bool) -> DiscoveryInfo {
        DiscoveryInfo {
            mac: [0; 6],
            gateware_major: 0,
            gateware_minor: 0,
            board_id: 6,
            rx_count: 4,
            is_sending: false,
            sample_16bit: true,
            ip: [10, 0, 0, last],
            addr: format!("10.0.0.{last}:1024"),
            in_service,
        }
    }

    #[tokio::test]
    async fn stopped_radio_reports_its_receivers_and_rates() {
        let ip = IpAddr::from([10, 0, 0, 7]);
        let mut d = dev(7, false);
        (d.gateware_major, d.gateware_minor, d.rx_count) = (75, 24, 12);
        let radio = Radio::new(
            HubConfig::default(),
            ip,
            std::sync::Arc::new(Mutex::new(vec![d])),
            Default::default(),
            std::sync::Arc::new(std::sync::Mutex::new(crate::pskrep_hook::Pskrep::from_env())),
            KissTnc::disabled(),
            VaraTnc::disabled(),
        );
        let (st, _) = radio.snapshot().await;
        assert_eq!(st.rx_count, 12);
        assert_eq!(st.speeds_hz, [48_000, 96_000, 192_000]);

        // 384k is refused and leaves the rate alone; 96k is taken.
        let r = radio.set_speed_cmd(1, 384_000).await;
        assert!(r.error.is_some_and(|e| e.contains("384 kHz")));
        assert_eq!(r.state.speed_hz, SharedState::DEFAULT_SPEED_HZ);
        let r = radio.set_speed_cmd(2, 96_000).await;
        assert!(r.error.is_none());
        assert_eq!(r.state.speed_hz, 96_000);
    }

    #[tokio::test]
    async fn stopped_radio_stores_transverter_offset_and_2m_filters_off() {
        let ip = IpAddr::from([10, 0, 0, 8]);
        let radio = Radio::new(
            HubConfig::default(),
            ip,
            std::sync::Arc::new(Mutex::new(vec![dev(8, false)])),
            Default::default(),
            std::sync::Arc::new(std::sync::Mutex::new(crate::pskrep_hook::Pskrep::from_env())),
            KissTnc::disabled(),
            VaraTnc::disabled(),
        );
        let r = radio.set_transverter_offset_cmd(1, 116_000_000).await;
        assert!(r.ack);
        assert_eq!(r.state.transverter_offset_hz, 116_000_000);

        // Actual RF frequency in 2m (144.390 MHz) maps to Band::B2, whose
        // default filter-bank RX mask is 0 (filters off, since the transverter
        // provides its own filtering), unlike the 10m IF (28.390 MHz).
        let rf_band = Band::for_freq(144_390_000);
        assert_eq!(rf_band, Band::B2);
        assert_eq!(FilterBank::default().rx_mask(rf_band), 0);
        assert_eq!(Band::for_freq(28_390_000), Band::B10);
        assert_ne!(FilterBank::default().rx_mask(Band::B10), 0);
    }

    #[test]
    fn merge_marks_every_started_radio_in_service() {
        // .2 was started earlier (stale `in_service` in the discovery cache)
        // and has since been stopped; .3 and .4 are running now, .4 is not
        // answering discovery because it is streaming.
        let discovered = vec![dev(2, true), dev(3, false)];
        let out = merge_devices(discovered, vec![dev(3, true), dev(4, true)]);
        let by_ip = |n: u8| out.iter().find(|d| d.ip[3] == n).unwrap();
        assert_eq!(out.len(), 3);
        assert!(!by_ip(2).in_service);
        assert!(by_ip(3).in_service && by_ip(3).is_sending);
        assert!(by_ip(4).in_service);
    }
}

#[cfg(test)]
mod filter_tests {
    use super::*;

    #[test]
    fn highest_tuned_picks_max_nonzero() {
        let mut t = BTreeMap::new();
        assert_eq!(highest_tuned_hz(&t, []), None);
        t.insert(1, 7_074_000);
        t.insert(2, 0); // unset slot is ignored
        assert_eq!(highest_tuned_hz(&t, []), Some(7_074_000));
        t.insert(3, 14_074_000);
        assert_eq!(highest_tuned_hz(&t, [7_100_000]), Some(14_074_000));
        // A receiver offset above every NCO wins.
        assert_eq!(highest_tuned_hz(&t, [14_160_000]), Some(14_160_000));
        let band = highest_tuned_hz(&t, []).map(Band::for_freq);
        assert_eq!(band, Some(Band::B20));
        assert_eq!(FilterBank::default().rx_mask(band.unwrap()), 0x48);
    }
}

#[cfg(test)]
mod nco_tests {
    use super::*;

    const HW: i64 = 96_000; // 192 kHz DDC → ±96 kHz window

    #[test]
    fn receiver_tune_moves_only_the_offset() {
        assert_eq!(window_offset(7_074_000, HW, 7_150_000, 3_000), Some(76_000));
        assert_eq!(window_offset(7_074_000, HW, 7_074_000, 3_000), Some(0));
        assert_eq!(
            window_offset(7_074_000, HW, 7_000_000, 3_000),
            Some(-74_000)
        );
    }

    #[test]
    fn receiver_tune_outside_the_window_is_refused() {
        // The whole passband has to fit, not just the carrier.
        assert_eq!(window_offset(7_074_000, HW, 7_167_000, 3_000), Some(93_000));
        assert_eq!(window_offset(7_074_000, HW, 7_167_001, 3_000), None);
        assert_eq!(window_offset(7_074_000, HW, 14_074_000, 3_000), None);
        // Large jumps must not wrap the i32 offset into range.
        assert_eq!(window_offset(1, HW, u32::MAX, 3_000), None);
    }

    #[test]
    fn slot_ncos_hold_every_receiver() {
        // A slot without an entry reads 0 = untuned, and its decodes are then
        // never spotted.
        let ncos = SlotNcos::default();
        for slot in 1..=12u8 {
            ncos.set(slot, 1_000_000 * slot as u32);
        }
        for slot in 1..=12u8 {
            assert_eq!(ncos.get(slot), 1_000_000 * slot as u32, "RX{slot}");
        }
    }

    #[test]
    fn spectrum_source_keys() {
        assert_eq!(src_key(&SpectrumSource::Ep4), 0);
        assert_eq!(src_key(&SpectrumSource::Ep6 { slot: 1 }), 1);
        // Every receiver has a key of its own, all the way to RX12.
        for slot in 1..=12u8 {
            assert_eq!(src_key(&SpectrumSource::Ep6 { slot }), slot as usize);
        }
        // Out-of-range slots clamp instead of indexing out of bounds.
        assert_eq!(src_key(&SpectrumSource::Ep6 { slot: 13 }), 12);
        assert_eq!(src_key(&SpectrumSource::Ep6 { slot: 0 }), 1);
    }
}

#[cfg(test)]
mod auto_target_tests {
    use super::*;

    #[test]
    fn edge_channels_are_not_selected() {
        // NCO 14.000 @ 192k: WSPR 14.0956's passband (to 14.0991) is past
        // +0.45·fs = 86.4 kHz and would alias; FT8 14.074 / JS8 14.078 fit.
        let t = auto_targets(14_000_000, 192_000);
        assert!(t.contains(&(AutoMode::Ft8, 14_074_000)));
        assert!(t.contains(&(AutoMode::Js8, 14_078_000)));
        assert!(!t.iter().any(|&(_, f)| f == 14_095_600), "{t:?}");
        // At 384k the same dial is well inside the window.
        assert!(auto_targets(14_000_000, 384_000).contains(&(AutoMode::Wspr, 14_095_600)));
    }

    #[test]
    fn passband_must_clear_the_upper_edge() {
        let usable = (192_000.0 * AUTO_EDGE_FRAC) as u32; // 86.4 kHz
        let nco = 7_000_000;
        assert!(auto_target_fits(nco, 192_000, nco + usable - 3_500));
        assert!(!auto_target_fits(nco, 192_000, nco + usable - 3_499));
        assert!(auto_target_fits(nco, 192_000, nco - usable));
        assert!(!auto_target_fits(nco, 192_000, nco - usable - 1));
    }

    #[test]
    fn fixed_rf_ignores_later_retunes() {
        let ncos = std::sync::Arc::new(SlotNcos::default());
        ncos.set(2, 14_000_000);
        let auto = RfRef::Fixed {
            dial_hz: 14_074_000,
            offset_hz: 74_000,
        };
        let vrx = RfRef::Vrx {
            ncos: ncos.clone(),
            slot: 2,
            offset: std::sync::Arc::new(std::sync::atomic::AtomicI32::new(74_000)),
        };
        assert_eq!(auto.rf_hz(), 14_074_000);
        assert_eq!(vrx.rf_hz(), 14_074_000);
        ncos.set(2, 14_050_000); // slot retuned
        assert_eq!(auto.rf_hz(), 14_074_000);
        assert_eq!(vrx.rf_hz(), 14_124_000);
        ncos.clear();
        assert_eq!(vrx.rf_hz(), 0, "untuned slot posts no spots");
    }
}
