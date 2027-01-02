use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use wasm_bindgen::JsCast;
use wasm_bindgen::closure::Closure;
use web_sys::{HtmlInputElement, HtmlSelectElement};
use yew::prelude::*;

use crate::audio::Audio;
use crate::canvas;
use crate::client::{WsClient, parse_audio, parse_binary};
use hl2_common::{Band, CH_AUDIO, CH_WIDEBAND, FilterBank, RadioConfig};

/// The user's desired config for one RX slot's receiver.
///
/// Kept separately from [`hl2_common::VrxState`] — the server's *actual*
/// state — so we can remember per-slot settings across tab switches and
/// reconnects, and re-send `setvrx` when the two disagree. `muted` is the
/// user's intent; a muted non-active tab is torn down on the server
/// (`setvrxoff`), so the server will *not* echo it in its `SharedState.vrx`
/// map — `Shared::vrx_cfg` is the memory then, and the reconcile step in
/// [`Shared::reconcile_vrx`] re-spawns it on the next `tune`/`start`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct VrxSlotCfg {
    mode: VrxModeChoice,
    bw_hz: u32,
    gain_db: f32,
    muted: bool,
}

/// The 7 modes the virtual receiver can demodulate (mirrors the panel
/// dropdown). Kept as a small enum rather than `String` so
/// [`VrxSlotCfg`] stays `Copy`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum VrxModeChoice {
    Usb,
    Lsb,
    Am,
    Fm,
    FmNarrow,
    Ft8,
    Js8,
    Ft4,
    Wspr,
    Fst4,
    Q65,
    Jtty,
    Vara,
    AprsHf,
    AprsFm,
    Rade,
}

/// Each tick on the S-meter bar: `(label, position)` where `position` is
/// the bar fraction (0.0..=1.0) the tick marks.
///
/// Layout is **60/40**: S1 through S9 occupy the first 60 % of the bar
/// (S9 = 0.600), and the +20/+40/+60 overload region takes the final 40 %
/// spread evenly by dB (60 dB in 0.333 × 60 %).
///
/// Only odd S units (S1/S3/S5/S7/S9) and the overload ticks are labelled;
/// the even positions still draw their stub mark (CSS `::after`) but carry
/// an empty label to keep the scale legible in the narrow bar.
const SMETER_TICKS: [(&'static str, f32); 12] = [
    ("S1", 0.000),
    ("", 0.075),
    ("S3", 0.150),
    ("", 0.225),
    ("S5", 0.300),
    ("", 0.375),
    ("S7", 0.450),
    ("", 0.525),
    ("S9", 0.600),
    ("+20", 0.733),
    ("+40", 0.867),
    ("+60", 1.000),
];
/// Same shape for the SWR half: 1:1 → 4:1, log-ish spacing. 1.0 → 0.0,
/// 1.5 → 0.25, 2.0 → 0.5, 2.5 → 0.625, 3:1 → 0.75, 4:1 → 1.0. The red zone
/// starts above ~2.5:1 (a typical "your antenna needs work" boundary on
/// HF/VHF rigs).
const SWR_TICKS: [(&'static str, f32); 6] = [
    ("1:1", 0.000),
    ("1.5", 0.250),
    ("2:1", 0.500),
    ("2.5", 0.625),
    ("3:1", 0.750),
    ("4:1", 1.000),
];

/// Normalise a band-signal level against the band noise-floor estimate to a
/// 0..=100.0 S-meter bar position. `level_dbfs` is the S-meter *level* (the
/// passband **band-energy**, dB relative to full scale — see the server's
/// `compute_s_meter`, which measures RMS energy over the receiver's channel
/// passband); `floor_db` is the band noise floor (same reference).
/// `above_floor = level − floor` is therefore dB of **band signal energy
/// over the band noise floor** (a band SNR), not a single-bin peak.
/// Mirrors [`SMETER_TICKS`]: S1 = the floor, S9 = floor + 54 dB → 60 % bar
/// position (the S region is the first 60 % of the bar); past S9 the
/// +20/+40/+60 overload region (another 60 dB) compresses into the final
/// 40 %, so +60 dB above the floor pins the full 100 %.
fn smeter_pos(level_dbfs: f64, floor_db: f64) -> f64 {
    let above_floor = (level_dbfs - floor_db).max(0.0);
    if above_floor <= 48.0 {
        let v = (above_floor / 48.0) * 60.0;
        v.min(100.0).max(0.0)
    } else {
        let v = 60.0 + ((above_floor - 48.0) / 60.0) * 40.0;
        v.min(100.0).max(0.0)
    }
}

impl VrxModeChoice {
    fn as_str(self) -> &'static str {
        match self {
            VrxModeChoice::Usb => "usb",
            VrxModeChoice::Lsb => "lsb",
            VrxModeChoice::Am => "am",
            VrxModeChoice::Fm => "fm",
            VrxModeChoice::FmNarrow => "nfm",
            VrxModeChoice::Ft8 => "ft8",
            VrxModeChoice::Js8 => "js8",
            VrxModeChoice::Ft4 => "ft4",
            VrxModeChoice::Wspr => "wspr",
            VrxModeChoice::Fst4 => "fst4",
            VrxModeChoice::Q65 => "q65",
            VrxModeChoice::Jtty => "jtty",
            VrxModeChoice::Vara => "vara",
            VrxModeChoice::AprsHf => "aprshf",
            VrxModeChoice::AprsFm => "aprsfm",
            VrxModeChoice::Rade => "rade",
        }
    }
    fn parse(s: &str) -> Self {
        match s {
            "lsb" => VrxModeChoice::Lsb,
            "am" => VrxModeChoice::Am,
            "fm" => VrxModeChoice::Fm,
            // Both `"nfm"` (preferred operator spelling) and `"fm_narrow"`
            // (the `lowercase` serde wire name) map to the narrow mode.
            "nfm" | "fmnarrow" => VrxModeChoice::FmNarrow,
            "ft8" => VrxModeChoice::Ft8,
            "js8" => VrxModeChoice::Js8,
            "ft4" => VrxModeChoice::Ft4,
            "wspr" => VrxModeChoice::Wspr,
            "fst4" => VrxModeChoice::Fst4,
            "q65" => VrxModeChoice::Q65,
            "jtty" => VrxModeChoice::Jtty,
            "vara" => VrxModeChoice::Vara,
            "aprshf" | "aprs_hf" => VrxModeChoice::AprsHf,
            "aprsfm" | "aprs_fm" => VrxModeChoice::AprsFm,
            "rade" => VrxModeChoice::Rade,
            _ => VrxModeChoice::Usb,
        }
    }
    /// The default channel-select bandwidth (Hz) for this mode. Used to
    /// seed/auto-set the receiver's channel width when an FM/NFM mode is
    /// selected (the operator can still override via the BW field).
    fn default_bw_hz(self) -> u32 {
        match self {
            VrxModeChoice::Am => 8_000,
            VrxModeChoice::Fm => 15_000,
            VrxModeChoice::FmNarrow | VrxModeChoice::AprsFm => 5_000,
            VrxModeChoice::Ft8
            | VrxModeChoice::Js8
            | VrxModeChoice::Ft4
            | VrxModeChoice::Wspr
            | VrxModeChoice::Fst4
            | VrxModeChoice::Q65
            | VrxModeChoice::Jtty
            | VrxModeChoice::Vara
            | VrxModeChoice::AprsHf
            | VrxModeChoice::Rade => 3_000,
            VrxModeChoice::Usb | VrxModeChoice::Lsb => 2_600,
        }
    }
}

impl Default for VrxSlotCfg {
    fn default() -> Self {
        Self {
            mode: VrxModeChoice::Usb,
            bw_hz: 2_600,
            gain_db: 0.0,
            muted: true,
        }
    }
}

impl VrxSlotCfg {
    fn for_band(hz: u32) -> Self {
        let mode = if hz > 0 && hz < 10_000_000 {
            VrxModeChoice::Lsb
        } else {
            VrxModeChoice::Usb
        };
        Self {
            mode,
            ..Default::default()
        }
    }
}

/// The two VFOs of an RX slot: two offsets inside its window that the user
/// flips between. They share one receiver (one is *live*, the other parked)
/// and one mode / BW / gain; only the offset differs.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Vfo {
    #[default]
    A,
    B,
}

impl Vfo {
    fn other(self) -> Self {
        match self {
            Vfo::A => Vfo::B,
            Vfo::B => Vfo::A,
        }
    }
    fn letter(self) -> &'static str {
        match self {
            Vfo::A => "A",
            Vfo::B => "B",
        }
    }
    fn label(self) -> &'static str {
        match self {
            Vfo::A => "VFO A",
            Vfo::B => "VFO B",
        }
    }
}

/// Decode-log rows kept **per mode**, so a busy FT8 band cannot push out the
/// rows of a quieter mode somebody is filtering for. Also the most rows drawn.
const DECODE_LOG_CAP: usize = 200;

/// Modes that write to the decode log, in filter order.
const LOG_MODES: [hl2_common::VrxMode; 11] = [
    hl2_common::VrxMode::Ft8,
    hl2_common::VrxMode::Ft4,
    hl2_common::VrxMode::Js8,
    hl2_common::VrxMode::Wspr,
    hl2_common::VrxMode::Fst4,
    hl2_common::VrxMode::Q65,
    hl2_common::VrxMode::Jtty,
    hl2_common::VrxMode::Vara,
    hl2_common::VrxMode::AprsHf,
    hl2_common::VrxMode::AprsFm,
    hl2_common::VrxMode::Rade,
];

/// Add decoded rows to the log, latest activity last. A row continuing a
/// message already listed (same slot, mode, and `id`) replaces it and moves up
/// with the new rows, keeping the time the message started.
fn append_decodes(log: &mut Vec<hl2_common::DecodeRow>, rows: Vec<hl2_common::DecodeRow>) {
    for mut row in rows {
        let earlier = row.id.and_then(|id| {
            log.iter().rposition(|r| {
                r.id == Some(id) && r.vrx.slot == row.vrx.slot && r.vrx.mode == row.vrx.mode
            })
        });
        if let Some(i) = earlier {
            row.slot_ms = log.remove(i).slot_ms;
        }
        let mode = row.vrx.mode;
        log.push(row);
        if log.iter().filter(|r| r.vrx.mode == mode).count() > DECODE_LOG_CAP {
            if let Some(oldest) = log.iter().position(|r| r.vrx.mode == mode) {
                log.remove(oldest);
            }
        }
    }
}

/// Skimmer "heard" list: how long a station stays listed after it was
/// last in a spot snapshot, and how many rows are kept at most.
const SKIM_HEARD_TTL_MS: f64 = 15.0 * 60.0 * 1000.0;
const SKIM_HEARD_CAP: usize = 300;

/// One row of the skimmer table: the latest reading of a station, and
/// when it was last in a snapshot. The server's snapshots only carry stations
/// heard in the last few seconds; this keeps them listed (dimmed) for
/// [`SKIM_HEARD_TTL_MS`] so a station that finished its CQ doesn't vanish.
#[derive(Clone)]
struct SkimHeard {
    spot: hl2_common::SkimSpot,
    last_seen_ms: f64,
    /// In the slot's most recent snapshot.
    live: bool,
    /// The skimmer has judged this station spottable at some point: latched,
    /// so the mark doesn't flicker off as old sightings age.
    spotted: bool,
}

impl SkimHeard {
    /// The same skimmer track: its row updates in place even when the
    /// decoder's reading of the callsign changes (track ids are unique for
    /// the life of the server).
    fn same_track(&self, s: &hl2_common::SkimSpot) -> bool {
        self.spot.slot == s.slot && self.spot.id == s.id
    }

    /// The same station re-acquired as a new track (it paused long enough to
    /// be pruned): matched by callsign on the same slot and in the same mode.
    fn same_call(&self, s: &hl2_common::SkimSpot) -> bool {
        self.spot.slot == s.slot
            && self.spot.mode == s.mode
            && s.callsign.is_some()
            && self.spot.callsign == s.callsign
    }
}

/// CSS class carrying a skimmed kind's colour (matches the panadapter's).
fn skim_kind_class(k: hl2_common::SkimKind) -> &'static str {
    match k {
        hl2_common::SkimKind::Cw => "skim-cw",
        hl2_common::SkimKind::Rtty => "skim-rtty",
        hl2_common::SkimKind::Psk => "skim-psk",
    }
}

/// Where this program's source lives (offered to every user — see the
/// footer; required by AGPL §13 for builds with the CW skimmer).
const SOURCE_URL: &str = "https://github.com/nricciar/hl2-rs";

fn now_ms() -> f64 {
    js_sys::Date::now()
}

fn ws_url() -> String {
    let w = web_sys::window().unwrap();
    let l = w.location();
    let proto = if l
        .protocol()
        .as_deref()
        .unwrap_or("http://")
        .starts_with("https")
    {
        "wss"
    } else {
        "ws"
    };
    let host = l.host().unwrap_or_else(|_| "localhost:8080".into());
    format!("{proto}://{host}/api/ws?client={}", client_id())
}

/// This browser's user id: persisted in `localStorage` so every tab and
/// every reload is the same user (and gets the same virtual receivers back).
/// Falls back to a per-page id when storage is unavailable (private mode,
/// blocked site data).
fn client_id() -> String {
    thread_local! {
        static ID: String = load_client_id();
    }
    ID.with(|s| s.clone())
}

/// `localStorage` keys for the radio settings (`RadioConfig` JSON): one per
/// radio MAC, plus the last saved settings as the fallback for new radios.
const RADIO_CFG_PREFIX: &str = "hl2.radio.";
const RADIO_CFG_LAST: &str = "hl2.radio.last";

fn load_client_id() -> String {
    const KEY: &str = "hl2.client";
    let valid = |v: &str| {
        (8..=64).contains(&v.len()) && v.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
    };
    let storage = web_sys::window().and_then(|w| w.local_storage().ok().flatten());
    if let Some(st) = &storage {
        if let Ok(Some(v)) = st.get_item(KEY) {
            if valid(&v) {
                return v;
            }
        }
    }
    let id: String = (0..4)
        .map(|_| format!("{:08x}", (js_sys::Math::random() * u32::MAX as f64) as u32))
        .collect();
    if let Some(st) = storage {
        let _ = st.set_item(KEY, &id);
    }
    id
}

struct Shared {
    client: RefCell<Option<WsClient>>,
    status: RefCell<String>,
    started: RefCell<bool>,
    latest: RefCell<Vec<u16>>,
    history: RefCell<Vec<Vec<u16>>>,
    /// Currently set NCO frequency (Hz) per RX slot, mirrored from
    /// `SharedState.tuning`. A missing slot = not yet tuned.
    tuning: RefCell<std::collections::BTreeMap<u8, u32>>,
    lna: RefCell<i8>,
    /// Per-receiver DDC rate (Hz), mirrored from `SharedState.speed_hz`.
    speed_hz: RefCell<u32>,
    /// Receivers the viewed radio has (`SharedState.rx_count`, `0` = unknown)
    /// and the DDC rates its gateware can run at.
    rx_count: RefCell<u8>,
    speeds_hz: RefCell<Vec<u32>>,
    /// Board temperature (°C), mirrored from `SharedState`.
    temperature_c: RefCell<Option<f32>>,
    /// ADC overload events this radio session (`SharedState`), and the count
    /// at the start of the operator's current "clip hold" window. The badge
    /// shows `events − base`; clicking it or moving the LNA starts a new
    /// window (see `reset_clip_hold`).
    adc_overload_events: RefCell<u32>,
    clip_base: RefCell<u32>,
    /// RX open-collector filter-bank relay mask (LSB-first: bit 0 = relay/F1 …
    /// bit 6 = relay/F7).
    oc_bits: RefCell<u8>,
    /// The server's live band → relay table (`SharedState.filter_bank`).
    filter_bank: RefCell<FilterBank>,
    /// The band row currently driving the relays (`SharedState.active_band`).
    active_band: RefCell<Option<Band>>,
    /// Additive transverter LO offset in Hz (`SharedState.transverter_offset_hz`).
    transverter_offset_hz: RefCell<u32>,
    /// The Radio settings dialog is open.
    settings_open: RefCell<bool>,
    floor: RefCell<f64>,
    ceil: RefCell<f64>,
    /// `true` = the panadapter/waterfall dB scale is tracked automatically
    /// from the live spectrum (see [`Shared::update_auto_scale`]); the
    /// Floor/Ceil inputs are then read-only and show the current computed
    /// range.
    floor_auto: RefCell<bool>,
    auto_floor: RefCell<f64>,
    auto_ceil: RefCell<f64>,
    ceil_age: RefCell<u32>,
    auto_recenter: RefCell<bool>,
    force: RefCell<Option<UseForceUpdateHandle>>,
    timers: RefCell<Vec<Closure<dyn FnMut()>>>,
    rearming: RefCell<bool>,
    devices: RefCell<Vec<hl2_common::DiscoveryInfo>>,
    /// The radio (dotted-quad IP) this tab views. Mirrored from the server's
    /// `SharedState.radio`, or set locally by a device click (see
    /// [`Shared::select_radio`]).
    active_device: RefCell<Option<String>>,
    /// `true` between a local `select` and the first state for that radio:
    /// snapshots still in flight from the previous radio are ignored.
    pending_select: RefCell<bool>,
    last_state_at: RefCell<u64>,
    /// User's spectrum source. `None` means "EP4 — wideband". `Some(slot)`
    /// means "EP6 slot N".
    spectrum_source: RefCell<Option<u8>>,
    /// NCO the current spectrum source is centred on (Hz)
    spectrum_center_hz: RefCell<Option<u32>>,
    /// Displayed bandwidth (Hz) of the current spectrum source
    spectrum_span_hz: RefCell<u32>,
    /// The Web Audio playback engine for the virtual receiver (`CH_AUDIO`).
    /// The client enforces one-audible-at-a-time by muting the other slots
    /// on the server, so at most one slot's audio streams in at a time.
    audio: Audio,
    /// The RX slot (1-based) the virtual-receiver panel is currently targeting
    /// Defaults to RX1.
    vrx_slot: RefCell<u8>,
    /// This user's virtual receivers (server-side, mirrored).
    vrx: RefCell<std::collections::BTreeMap<u8, hl2_common::VrxState>>,
    /// Other users' receivers on this radio, by slot (they pin the NCO).
    other_vrx: RefCell<BTreeMap<u8, Vec<hl2_common::VrxState>>>,
    /// The absolute frequency (NCO + offset) of our **live** VFO per slot.
    my_freq: RefCell<BTreeMap<u8, u32>>,
    /// What the frequency control drives per slot: `true` = the NCO, `false`
    /// = the live VFO. A missing slot = no choice made yet (NCO).
    tune_nco: RefCell<BTreeMap<u8, bool>>,
    /// Which VFO our receiver on the slot is on (missing = A).
    live_vfo: RefCell<BTreeMap<u8, Vfo>>,
    /// The other VFO's offset (Hz) per slot; missing until VFO B is first
    /// used. Local to this tab: the server only knows the live one.
    parked: RefCell<BTreeMap<u8, i32>>,
    /// Why the last tuning step was refused, and on which slot: shown under
    /// that slot's digits until the next one.
    tune_note: RefCell<Option<(u8, String)>>,
    /// Auto-decode monitors (headless), keyed by RX slot, mirrored from
    /// `SharedState.auto_monitors`. Presence of a slot = auto decode is on
    /// for that slot; the `Vec` carries the (mode, target-frequency) readout.
    auto_monitors: RefCell<std::collections::BTreeMap<u8, Vec<hl2_common::AutoMonitor>>>,
    /// Per-slot desired receiver config (mode / bandwidth / gain / muted).
    /// The UI is the source of truth for what the user wants on each slot;
    /// `Shared::vrx` mirrors what is actually running on the server, and
    /// `Shared::reconcile_vrx` re-sends `setvrx`/`setvrxoff` until the two
    /// agree. Populating a slot's entry is what makes the server spawn it
    /// (see C2 `ensure_vrx`); muting a muted non-active slot removes it
    /// (see C2 `teardown_vrx`).
    vrx_cfg: RefCell<BTreeMap<u8, VrxSlotCfg>>,
    /// Per-slot signal level in dB FS (pre-AGC in-band RMS), mirrored from
    /// `SharedState.vrx_levels` in `on_text`.
    vrx_levels: RefCell<BTreeMap<u8, f64>>,
    /// Per-slot noise-floor estimate (dB FS) — a self-calibrating long-term
    /// minimum that the S-meter maps signal strength against (see
    /// [`Shared::track_floors`]). One entry per active RX slot so each slot's
    /// ambient level is tracked independently.
    vrx_floor_db: RefCell<BTreeMap<u8, f64>>,
    /// Decoded digital-mode rows (FT8 / FT4 / JS8), newest-first, capped
    /// (see [`DECODE_LOG_CAP`]). All modes share one buffer + one wire
    /// envelope; the mode of each row is read from its `vrx` snapshot.
    decode_log: RefCell<Vec<hl2_common::DecodeRow>>,
    /// Decode-log filters (`None` = every slot / every mode).
    log_filter: RefCell<Option<u8>>,
    log_mode: RefCell<Option<hl2_common::VrxMode>>,
    /// Skimmers running, by slot, and the stretches of band each covers and
    /// for what (`SharedState.skimmers`).
    skimmers: RefCell<BTreeMap<u8, Vec<hl2_common::SkimRange>>>,
    /// The latest spot snapshot per slot (`skimspots`), for the panadapter.
    skim_spots: RefCell<BTreeMap<u8, Vec<hl2_common::SkimSpot>>>,
    /// The skimmer table: live and recently heard stations.
    skim_heard: RefCell<Vec<SkimHeard>>,
    /// Skimmer table filters (`None` = every slot / every kind).
    skim_filter: RefCell<Option<u8>>,
    skim_kind: RefCell<Option<hl2_common::SkimKind>>,
    /// Global Web Audio master-vol slider (0..1). Not per-slot: only one
    /// slot's audio plays at a time (the unmuted one), so a single master
    /// gain covers all of them. See `Audio::set_gain`.
    vrx_play_gain: RefCell<f32>,
    started_prev: RefCell<bool>,
    started_local: RefCell<bool>,
}

impl Shared {
    fn new() -> Rc<Self> {
        Rc::new(Self {
            client: RefCell::new(None),
            status: RefCell::new("connecting…".into()),
            started: RefCell::new(false),
            started_prev: RefCell::new(false),
            started_local: RefCell::new(false),
            latest: RefCell::new(Vec::new()),
            history: RefCell::new(Vec::new()),
            tuning: RefCell::new(std::collections::BTreeMap::new()),
            lna: RefCell::new(6),
            speed_hz: RefCell::new(hl2_common::SharedState::DEFAULT_SPEED_HZ),
            rx_count: RefCell::new(0),
            speeds_hz: RefCell::new(hl2_common::SharedState::new(0).speeds_hz),
            temperature_c: RefCell::new(None),
            adc_overload_events: RefCell::new(0),
            clip_base: RefCell::new(0),
            oc_bits: RefCell::new(0),
            filter_bank: RefCell::new(FilterBank::default()),
            active_band: RefCell::new(None),
            transverter_offset_hz: RefCell::new(0),
            settings_open: RefCell::new(false),
            floor: RefCell::new(-85.0),
            ceil: RefCell::new(-15.0),
            floor_auto: RefCell::new(true),
            auto_floor: RefCell::new(-85.0),
            auto_ceil: RefCell::new(-15.0),
            ceil_age: RefCell::new(0),
            auto_recenter: RefCell::new(false),
            force: RefCell::new(None),
            timers: RefCell::new(Vec::new()),
            rearming: RefCell::new(false),
            devices: RefCell::new(Vec::new()),
            active_device: RefCell::new(None),
            pending_select: RefCell::new(false),
            last_state_at: RefCell::new(0),
            spectrum_source: RefCell::new(Some(1)),
            spectrum_center_hz: RefCell::new(None),
            spectrum_span_hz: RefCell::new(0),
            audio: Audio::new(),
            vrx_slot: RefCell::new(1),
            vrx: RefCell::new(std::collections::BTreeMap::new()),
            other_vrx: RefCell::new(BTreeMap::new()),
            my_freq: RefCell::new(BTreeMap::new()),
            tune_nco: RefCell::new(BTreeMap::new()),
            live_vfo: RefCell::new(BTreeMap::new()),
            parked: RefCell::new(BTreeMap::new()),
            tune_note: RefCell::new(None),
            auto_monitors: RefCell::new(std::collections::BTreeMap::new()),
            vrx_cfg: RefCell::new(std::collections::BTreeMap::new()),
            vrx_levels: RefCell::new(std::collections::BTreeMap::new()),
            vrx_floor_db: RefCell::new(std::collections::BTreeMap::new()),
            decode_log: RefCell::new(Vec::new()),
            log_filter: RefCell::new(None),
            log_mode: RefCell::new(None),
            skimmers: RefCell::new(BTreeMap::new()),
            skim_spots: RefCell::new(BTreeMap::new()),
            skim_heard: RefCell::new(Vec::new()),
            skim_filter: RefCell::new(None),
            skim_kind: RefCell::new(None),
            vrx_play_gain: RefCell::new(0.8),
        })
    }

    fn notify(&self) {
        if let Some(f) = self.force.borrow().as_ref() {
            f.force_update();
        }
    }

    fn on_text(sh: &Rc<Self>, json: &str) {
        // One slot's skimmer snapshot: `{"cmd":"skimspots","data":{…}}`.
        if json.contains("\"cmd\":\"skimspots\"") {
            #[derive(serde::Deserialize)]
            struct Envelope {
                data: hl2_common::SkimSpotBatch,
            }
            if let Ok(env) = serde_json::from_str::<Envelope>(json) {
                sh.on_skim_spots(env.data);
            }
            sh.notify();
            return;
        }

        // One shared decode-log envelope for every digital mode (FT8 / FT4 /
        // JS8): `{"cmd":"log","data":[{…}, …]}`. The mode of each row is
        // carried in its `vrx` snapshot, so the client never branches on
        // mode to receive a decode.
        if json.trim_start().contains("\"cmd\":\"log\"")
            || json.trim_start().contains("\"cmd\": \"log\"")
        {
            #[derive(serde::Deserialize)]
            struct Envelope {
                data: Vec<hl2_common::DecodeRow>,
            }
            if let Ok(env) = serde_json::from_str::<Envelope>(json) {
                append_decodes(&mut sh.decode_log.borrow_mut(), env.data);
            }
            sh.notify();
            return;
        }

        let resp: hl2_common::ServerResponse = match serde_json::from_str(json) {
            Ok(r) => r,
            Err(_) => return,
        };

        // Which radio does this snapshot describe? The server runs several;
        // this tab views one. A snapshot for another radio is either stale
        // (sent before our `select` took effect) or the server telling us
        // which radio we are on (connect / Start with nothing selected).
        let mut radio_changed = false;
        let mut other_radio = false;
        if let Some(r) = &resp.state.radio {
            let cur = sh.active_device.borrow().clone();
            if *sh.pending_select.borrow() {
                if cur.as_deref() == Some(r.as_str()) {
                    *sh.pending_select.borrow_mut() = false;
                    radio_changed = true;
                } else {
                    other_radio = true;
                }
            } else if cur.as_deref() != Some(r.as_str()) {
                sh.reset_for_radio_switch();
                *sh.active_device.borrow_mut() = Some(r.clone());
                radio_changed = true;
            }
        }

        // Apply the embedded state only if it isn't stale.
        let fresh = !other_radio && resp.state.state_at >= *sh.last_state_at.borrow();
        if fresh {
            *sh.last_state_at.borrow_mut() = resp.state.state_at;

            // Apply the default RX1 tune *only once* per user-initiated start:
            //
            // 1. The local user just toggled the On switch (so `started_local`
            //    is true — set in the checkbox handler). This excludes a
            //    passive connect where the radio is already running from
            //    another tab and its welcome would otherwise clobber the
            //    user's existing RX1 frequency.
            // 2. The `started` field just transitioned false→true (an edge,
            //    not a level). This excludes repeat acks and is only safe to
            //    `tune` in because the server has already installed the
            //    session and completed the START handshake. A mid-run
            //    reconnect also has `started_prev==true`, so it's a no-op —
            //    exactly the "if already in use we don't change it" rule.
            // 3. The server's authoritative tuning map does not yet have an
            //    RX1 entry. If the user had already picked an RX1 frequency
            //    before the last stop/restart cycle, we preserve it rather
            //    than stomping on it with the default.
            //
            // Once fired, `started_local` is cleared so subsequent fresh
            // starts of the same session (welcome, other commands) don't
            // re-issue it.
            let local_start = *sh.started_local.borrow();
            let prev_started = *sh.started_prev.borrow();
            let now_started = resp.state.started;
            let edge = !prev_started && now_started && local_start;
            *sh.started_prev.borrow_mut() = now_started;
            *sh.started.borrow_mut() = now_started;
            if edge {
                *sh.started_local.borrow_mut() = false;
                let already_set = resp.state.tuning.get(&1u8).copied().unwrap_or(0) != 0;
                if !already_set {
                    // Default start frequency: 14.074 MHz for direct HF, or
                    // `offset + 28.074 MHz` when a transverter is configured
                    // (e.g. 144.074 MHz for a 116 MHz 2 m transverter).
                    let start_hz =
                        hl2_common::default_start_freq_hz(resp.state.transverter_offset_hz);
                    sh.my_freq.borrow_mut().insert(1, start_hz);
                    Shared::send_tune(sh, 1, start_hz);
                }
            }

            *sh.lna.borrow_mut() = resp.state.lna_gain_db;
            *sh.speed_hz.borrow_mut() = resp.state.speed_hz;
            *sh.rx_count.borrow_mut() = resp.state.rx_count;
            *sh.speeds_hz.borrow_mut() = resp.state.speeds_hz.clone();
            *sh.temperature_c.borrow_mut() = resp.state.temperature_c;
            let events = resp.state.adc_overload_events;
            if events < *sh.clip_base.borrow() {
                // The count restarted (new radio session) — so does the window.
                *sh.clip_base.borrow_mut() = 0;
            }
            *sh.adc_overload_events.borrow_mut() = events;
            *sh.oc_bits.borrow_mut() = resp.state.oc_bits;
            *sh.filter_bank.borrow_mut() = resp.state.filter_bank;
            *sh.active_band.borrow_mut() = resp.state.active_band;
            let prev_xvtr = *sh.transverter_offset_hz.borrow();
            let next_xvtr = resp.state.transverter_offset_hz;
            *sh.transverter_offset_hz.borrow_mut() = next_xvtr;
            if prev_xvtr != next_xvtr && !radio_changed {
                // Shift any cached VFO frequencies for slots without a live
                // server VRX so they follow the radio's new RF offset.
                let mut mf = sh.my_freq.borrow_mut();
                for f in mf.values_mut() {
                    if *f != 0 {
                        *f = f.saturating_sub(prev_xvtr).saturating_add(next_xvtr);
                    }
                }
            }
            // Needs the previous NCOs, so before they are overwritten.
            sh.follow_parked(&resp.state);
            // Mirror the per-slot NCO map so the frequency heading can show
            // the currently selected source's tune (see `freq_for`).
            *sh.tuning.borrow_mut() = resp.state.tuning.clone();
            // `spectrum_source: Ep4` → None; `Ep6 { slot }` → Some(slot).
            // A source change is a different magnitude regime (EP4 raw wideband
            // vs a DDC'd EP6 slot, or another slot) — recompute the auto scale
            // from scratch
            let prev_source = *sh.spectrum_source.borrow();
            let next_source: Option<u8> = match &resp.state.spectrum_source {
                hl2_common::SpectrumSource::Ep4 => {
                    *sh.spectrum_source.borrow_mut() = None;
                    None
                }
                hl2_common::SpectrumSource::Ep6 { slot } => {
                    *sh.spectrum_source.borrow_mut() = Some(*slot);
                    Some(*slot)
                }
            };
            if *sh.floor_auto.borrow() && next_source != prev_source {
                *sh.auto_recenter.borrow_mut() = true;
            }
            if radio_changed {
                // Follow the new radio's displayed slot so the active tab
                // (and therefore `reconcile_vrx`'s notion of "active")
                // matches what this radio is showing.
                if let Some(slot) = next_source {
                    *sh.vrx_slot.borrow_mut() = slot;
                }
            }
            // This connection may still be on a tab the radio doesn't have
            // (it was on RX9 of a 12-receiver radio, say): go to RX1.
            let tabs = sh.rx_tabs();
            if *sh.vrx_slot.borrow() > tabs {
                *sh.vrx_slot.borrow_mut() = 1;
            }
            if next_source.is_some_and(|slot| slot > tabs) {
                *sh.spectrum_source.borrow_mut() = Some(1);
                Shared::send_spectrum_source(sh, Some(1));
            }
            *sh.spectrum_center_hz.borrow_mut() = resp.state.spectrum_center_hz;
            *sh.spectrum_span_hz.borrow_mut() = resp.state.spectrum_span_hz;
            // Mirror the per-slot virtual receivers (audio) so the control
            // panel + spectrum passband overlays track every client. Each
            // entry is a full `VrxState` (slot / offset / mode / bw / gain /
            // rate / muted), keyed by RX slot.
            *sh.vrx.borrow_mut() = resp.state.vrx.clone();
            *sh.other_vrx.borrow_mut() = resp.state.other_vrx.clone();
            // Where the server actually put our receivers is the truth.
            {
                let mut mf = sh.my_freq.borrow_mut();
                for (slot, v) in resp.state.vrx.iter() {
                    if let Some(&nco) = resp.state.tuning.get(slot).filter(|n| **n != 0) {
                        mf.insert(*slot, (nco as i64 + v.offset_hz as i64).max(0) as u32);
                    }
                }
            }
            if radio_changed {
                // Adopt the receivers this radio is already running as our
                // intent, so `reconcile_vrx` below leaves them exactly as
                // they are instead of muting / tearing them down.
                sh.seed_vrx_cfg_from_server();
            }
            // Mirror the per-slot signal-level meters (dB FS); these come in
            // with *every* fresh `SharedState` — including the periodic
            // `welcome` re-broadcast the hub sends on a ~100 ms tick while
            // any receiver is running (see `RadioHub::run_levels`).
            *sh.vrx_levels.borrow_mut() = resp.state.vrx_levels.clone();
            // Self-calibrate a per-slot noise-floor fallback (see
            // `track_floors`) in case an older server does not publish one…
            sh.track_floors();
            // …then let the server's own `vrx_floors` win where it supplies a
            // value. The server computes the floor from the pre-AGC stream in
            // the same reference as `vrx_levels`, so it is the authoritative
            // S-meter floor (see `api/src/meter.rs`); `vrx_floors` defaults to
            // empty for legacy servers, so slots it omits keep the fallback.
            if !resp.state.vrx_floors.is_empty() {
                let mut floors = sh.vrx_floor_db.borrow_mut();
                for (slot, fl) in resp.state.vrx_floors.clone() {
                    floors.insert(slot, fl);
                }
            }
            // Mirror the per-slot auto-decode monitors (headless digital-mode
            // decoders the server is running against known band frequencies).
            *sh.auto_monitors.borrow_mut() = resp.state.auto_monitors.clone();
            sh.set_skimmers(resp.state.skimmers.clone());
            // Auto decode on → the control defaults to the VFO, unless the
            // user already chose. Only ever set here, never unset: an NCO
            // move briefly drops the slot's decoders from the state while
            // the server rebuilds them.
            for slot in 1..=sh.rx_tabs() {
                if sh.auto_on(slot) {
                    sh.tune_nco.borrow_mut().entry(slot).or_insert(false);
                }
            }
            // Reconcile the server's per-slot receiver set with what the
            // operator wants per the auto-lifecycle model (active tab spawned
            // + their mute; non-active unmuted kept alive; non-active muted
            // torn down). Idempotent — a slot whose server state already
            // matches the desired one sends no commands.
            Shared::reconcile_vrx(sh);
        }
        if let Some(devs) = &resp.devices {
            let ips: Vec<String> = devs
                .iter()
                .map(|d| {
                    d.ip.iter()
                        .map(|o| o.to_string())
                        .collect::<Vec<_>>()
                        .join(".")
                })
                .collect();
            *sh.devices.borrow_mut() = devs.clone();
            // The server picks this tab's radio on connect (`state.radio`).
            // Only when it had none to pick (nothing discovered yet) do we
            // select the first discovered radio ourselves.
            if sh.active_device.borrow().is_none() {
                if let Some(ip) = ips.into_iter().next() {
                    Shared::select_radio(sh, ip);
                }
            }
        }

        if let Some(err) = &resp.error {
            if resp.id == TUNE_VRX_ID || resp.id == TUNE_ID {
                *sh.tune_note.borrow_mut() =
                    sh.spectrum_source.borrow().map(|slot| (slot, err.clone()));
            }
            let new = format!("error: {}", err);
            let changed = *sh.status.borrow() != new;
            *sh.status.borrow_mut() = new;
            if changed {
                sh.notify();
            }
        } else if resp.ack {
            let new = "connected".to_string();
            let changed = *sh.status.borrow() != new;
            *sh.status.borrow_mut() = new;
            if changed {
                sh.notify();
            }
        }
        sh.notify();
    }

    fn on_binary(sh: &Rc<Self>, bytes: &[u8]) {
        if bytes.len() < 2 {
            return;
        }
        let ch = u16::from_le_bytes([bytes[0], bytes[1]]);
        match ch {
            CH_WIDEBAND => {
                let (ch2, mags) = match parse_binary(bytes) {
                    Ok(v) => v,
                    Err(_) => return,
                };
                if ch2 != CH_WIDEBAND {
                    return;
                }
                *sh.latest.borrow_mut() = mags.clone();
                // Track the display scale from this frame (auto mode only).
                // Runs before `mags` is moved into the history below.
                // Re-render only if the scale actually moved, so the floor/ceil
                // readout stays live without churn while the scale is stable.
                let scale_moved = Shared::update_auto_scale(sh, &mags);
                {
                    let mut hist = sh.history.borrow_mut();
                    hist.push(mags);
                    if hist.len() > 256 {
                        let drop = hist.len() - 256;
                        hist.drain(..drop);
                    }
                }
                if scale_moved {
                    sh.notify();
                }
                draw_all(sh);
            }
            CH_AUDIO => {
                let (slot, _seq, rate_hz, samples) = match parse_audio(bytes) {
                    Some(v) => v,
                    None => return,
                };
                if samples.is_empty() {
                    return;
                }
                // Only stream audio the operator has explicitly asked to hear:
                // that's *any* slot whose receiver is running AND unmuted
                // (server-side, a muted vrx stops pushing frames, but a stray
                // frame from a recently-muted slot still arrives — discard
                // it). In practice this is a single slot: the active tab
                // spawns muted, and the one non-active tab that is
                // explicitly unmuted is the "playing" station. A single
                // shared `Audio` engine plays whichever one arrives.
                let is_listening = {
                    let vrx = sh.vrx.borrow();
                    vrx.get(&(slot as u8)).map(|v| !v.muted).unwrap_or(false)
                };
                if !is_listening {
                    return;
                }
                // Play the block. The `Audio` engine lazily creates the
                // `AudioContext` on first use and chains source nodes so the
                // stream is continuous across 25 ms server ticks. The master
                // gain is set from the user's slider (see `vrx_play_gain`) —
                // applied on connect and on every slider move.
                sh.audio.set_gain(*sh.vrx_play_gain.borrow());
                sh.audio.push_samples(&samples, rate_hz);
            }
            _ => {}
        }
    }

    fn on_open(sh: &Rc<Self>) {
        // A fresh connection means a fresh snapshot sequence: on reconnect the
        // server may have restarted (its `state_at` would have reset to 0), so
        // clear our high-water mark to avoid discarding the welcome state.
        *sh.last_state_at.borrow_mut() = 0;
        let was_reconnecting = {
            let s = sh.status.borrow();
            s.contains("reconnecting") || s.contains("reconnected")
        };
        let new = if was_reconnecting {
            "reconnected".to_string()
        } else {
            "connected".to_string()
        };
        let changed = *sh.status.borrow() != new;
        *sh.status.borrow_mut() = new;
        if changed {
            sh.notify();
        }
        // After a reconnect, go back to the radio this tab was viewing (the
        // server would otherwise pick its default for the new connection).
        let ip = sh.active_device.borrow().clone();
        if let Some(ip) = ip {
            *sh.pending_select.borrow_mut() = true;
            Shared::send_select(sh, &ip);
        }
        Shared::send_discover(sh);
    }

    fn send_select(sh: &Rc<Self>, ip: &str) {
        let msg =
            serde_json::json!({ "id": 17u64, "cmd": "select", "data": { "ip": ip } }).to_string();
        if let Some(c) = sh.client.borrow().as_ref() {
            let _ = c.send_text(&msg);
        }
    }

    /// View (and control) another radio. The server keeps the radio we are
    /// leaving running exactly as it is; this only switches what this tab
    /// shows and which radio its commands go to.
    fn select_radio(sh: &Rc<Self>, ip: String) {
        if sh.active_device.borrow().as_deref() == Some(ip.as_str()) {
            return;
        }
        sh.reset_for_radio_switch();
        *sh.active_device.borrow_mut() = Some(ip.clone());
        *sh.pending_select.borrow_mut() = true;
        Shared::send_select(sh, &ip);
        sh.notify();
    }

    /// Forget everything this tab cached about the previous radio, so its
    /// local intent (receiver configs, mute choices, start edge) can never
    /// be applied to the next one, and its waterfall / decodes don't mix in.
    fn reset_for_radio_switch(&self) {
        self.vrx_cfg.borrow_mut().clear();
        self.vrx.borrow_mut().clear();
        self.other_vrx.borrow_mut().clear();
        self.my_freq.borrow_mut().clear();
        self.tune_nco.borrow_mut().clear();
        self.live_vfo.borrow_mut().clear();
        self.parked.borrow_mut().clear();
        *self.tune_note.borrow_mut() = None;
        self.vrx_levels.borrow_mut().clear();
        self.vrx_floor_db.borrow_mut().clear();
        self.auto_monitors.borrow_mut().clear();
        self.history.borrow_mut().clear();
        self.latest.borrow_mut().clear();
        self.decode_log.borrow_mut().clear();
        self.skimmers.borrow_mut().clear();
        self.skim_spots.borrow_mut().clear();
        self.skim_heard.borrow_mut().clear();
        *self.clip_base.borrow_mut() = 0;
        *self.transverter_offset_hz.borrow_mut() = 0;
        *self.started_prev.borrow_mut() = false;
        *self.started_local.borrow_mut() = false;
        *self.auto_recenter.borrow_mut() = true;
    }

    /// Apply one slot's spot snapshot: it replaces the slot's live set,
    /// and merges into the heard list (stations missing from it go un-live).
    fn on_skim_spots(&self, batch: hl2_common::SkimSpotBatch) {
        let now = now_ms();
        let slot = batch.slot;
        {
            let mut heard = self.skim_heard.borrow_mut();
            for h in heard.iter_mut().filter(|h| h.spot.slot == slot) {
                h.live = false;
            }
            for s in &batch.spots {
                let row = match heard.iter().position(|h| h.same_track(s)) {
                    Some(i) => Some(i),
                    None => heard.iter().position(|h| h.same_call(s)),
                };
                match row.map(|i| &mut heard[i]) {
                    Some(h) => {
                        // A different call on the row is a different station.
                        if h.spot.callsign != s.callsign {
                            h.spotted = false;
                        }
                        h.spot = s.clone();
                        h.last_seen_ms = now;
                        h.live = true;
                        h.spotted |= s.spottable;
                    }
                    None => heard.push(SkimHeard {
                        spot: s.clone(),
                        last_seen_ms: now,
                        live: true,
                        spotted: s.spottable,
                    }),
                }
            }
            // One row per station and mode: rows of this slot that now read the same
            // call (a track's call changed to one another row already had)
            // collapse into the freshest — live first, then most recent.
            heard.sort_by(|a, b| {
                b.live
                    .cmp(&a.live)
                    .then(b.last_seen_ms.total_cmp(&a.last_seen_ms))
            });
            let mut calls: Vec<(u8, hl2_common::SkimMode, String)> = Vec::new();
            heard.retain(|h| match &h.spot.callsign {
                Some(c) => {
                    let key = (h.spot.slot, h.spot.mode, c.clone());
                    if calls.contains(&key) {
                        false
                    } else {
                        calls.push(key);
                        true
                    }
                }
                // A track that never produced a callsign is only worth a row
                // while it is on the air.
                None => h.live || h.spot.slot != slot,
            });
            heard.retain(|h| now - h.last_seen_ms < SKIM_HEARD_TTL_MS);
            if heard.len() > SKIM_HEARD_CAP {
                // Drop the stalest.
                heard.sort_by(|a, b| b.last_seen_ms.total_cmp(&a.last_seen_ms));
                heard.truncate(SKIM_HEARD_CAP);
            }
        }
        self.skim_spots.borrow_mut().insert(slot, batch.spots);
    }

    /// Mirror `SharedState.skimmers`; a slot whose skimmer stopped loses
    /// its live spots (its heard rows stay, dimmed, until they age out).
    fn set_skimmers(&self, sk: BTreeMap<u8, Vec<hl2_common::SkimRange>>) {
        self.skim_spots
            .borrow_mut()
            .retain(|slot, _| sk.contains_key(slot));
        for h in self.skim_heard.borrow_mut().iter_mut() {
            if !sk.contains_key(&h.spot.slot) {
                h.live = false;
            }
        }
        *self.skimmers.borrow_mut() = sk;
    }

    /// Seed the per-slot receiver intent from what the server is running,
    /// so a freshly selected radio's receivers are adopted untouched.
    fn seed_vrx_cfg_from_server(&self) {
        let running = self.vrx.borrow().clone();
        let mut cfg = self.vrx_cfg.borrow_mut();
        for (slot, v) in running {
            let mode = match v.mode {
                hl2_common::VrxMode::Usb => VrxModeChoice::Usb,
                hl2_common::VrxMode::Lsb => VrxModeChoice::Lsb,
                hl2_common::VrxMode::Am => VrxModeChoice::Am,
                hl2_common::VrxMode::Fm => VrxModeChoice::Fm,
                hl2_common::VrxMode::FmNarrow => VrxModeChoice::FmNarrow,
                hl2_common::VrxMode::Ft8 => VrxModeChoice::Ft8,
                hl2_common::VrxMode::Js8 => VrxModeChoice::Js8,
                hl2_common::VrxMode::Ft4 => VrxModeChoice::Ft4,
                hl2_common::VrxMode::Wspr => VrxModeChoice::Wspr,
                hl2_common::VrxMode::Fst4 => VrxModeChoice::Fst4,
                hl2_common::VrxMode::Q65 => VrxModeChoice::Q65,
                hl2_common::VrxMode::Jtty => VrxModeChoice::Jtty,
                hl2_common::VrxMode::Vara => VrxModeChoice::Vara,
                hl2_common::VrxMode::AprsHf => VrxModeChoice::AprsHf,
                hl2_common::VrxMode::AprsFm => VrxModeChoice::AprsFm,
                hl2_common::VrxMode::Rade => VrxModeChoice::Rade,
            };
            cfg.insert(
                slot,
                VrxSlotCfg {
                    mode,
                    bw_hz: v.bw_hz,
                    gain_db: v.gain_db,
                    muted: v.muted,
                },
            );
        }
    }

    fn send_discover(sh: &Rc<Self>) {
        if let Some(c) = sh.client.borrow().as_ref() {
            let _ = c.send_text(r#"{"id":1,"cmd":"discover"}"#);
        }
    }

    fn on_error(sh: &Rc<Self>) {
        let new = "connect error".to_string();
        let changed = *sh.status.borrow() != new;
        *sh.status.borrow_mut() = new;
        if changed {
            sh.notify();
        }
    }

    /// Send a `setSpectrumSrc` command. `src = None` → EP4; `Some(slot)` →
    /// EP6 slot. Takes effect on the server's next computed FFT frame
    fn send_spectrum_source(sh: &Rc<Self>, src: Option<u8>) {
        let inner = match src {
            None => r#""ep4""#.to_string(),
            Some(slot) => format!(r#"{{"ep6":{{"slot":{slot}}}}}"#),
        };
        // `{"id":N,"cmd":"setspectrumsource","data":{"source":<SpectrumSource>}}`
        // where `<SpectrumSource>` in serde's external-tag form is either
        // `"ep4"` or `{"ep6":{"slot":N}}`.
        let msg = format!(r#"{{"id":1234,"cmd":"setspectrumsource","data":{{"source":{inner}}}}}"#);
        if let Some(c) = sh.client.borrow().as_ref() {
            let _ = c.send_text(&msg);
        }
    }

    /// Replace the server's band → relay table; it re-derives the relays.
    fn send_filter_bank(sh: &Rc<Self>, bank: &FilterBank) {
        let bank = serde_json::to_string(bank).unwrap_or_default();
        let msg = format!(r#"{{"id":6,"cmd":"setfilterbank","data":{{"bank":{bank}}}}}"#);
        if let Some(c) = sh.client.borrow().as_ref() {
            let _ = c.send_text(&msg);
        }
    }

    /// Set the server's additive transverter LO offset in Hz.
    fn send_transverter_offset(sh: &Rc<Self>, offset_hz: u32) {
        let msg = format!(
            r#"{{"id":17,"cmd":"settransverteroffset","data":{{"offset_hz":{offset_hz}}}}}"#
        );
        if let Some(c) = sh.client.borrow().as_ref() {
            let _ = c.send_text(&msg);
        }
    }

    /// `localStorage` key for the selected radio's settings: per MAC, so
    /// each radio keeps its own filter board's table. `None` when the radio
    /// isn't in the discovery list (then only the "last used" key applies).
    fn radio_cfg_key(&self) -> Option<String> {
        let ip = self.active_device.borrow().clone()?;
        let devs = self.devices.borrow();
        let d = devs.iter().find(|d| dev_ip(d) == ip)?;
        let mac: String = d.mac.iter().map(|b| format!("{b:02x}")).collect();
        Some(format!("{RADIO_CFG_PREFIX}{mac}"))
    }

    /// This browser's saved settings for the selected radio (what `Start`
    /// applies): per-radio key, else the last saved settings, else defaults.
    fn stored_cfg(&self) -> RadioConfig {
        let Some(st) = web_sys::window().and_then(|w| w.local_storage().ok().flatten()) else {
            return RadioConfig::default();
        };
        let read = |k: &str| {
            st.get_item(k)
                .ok()
                .flatten()
                .and_then(|v| serde_json::from_str::<RadioConfig>(&v).ok())
        };
        self.radio_cfg_key()
            .and_then(|k| read(&k))
            .or_else(|| read(RADIO_CFG_LAST))
            .unwrap_or_default()
    }

    fn save_cfg(&self, cfg: &RadioConfig) {
        let Some(st) = web_sys::window().and_then(|w| w.local_storage().ok().flatten()) else {
            return;
        };
        let Ok(v) = serde_json::to_string(cfg) else {
            return;
        };
        if let Some(k) = self.radio_cfg_key() {
            let _ = st.set_item(&k, &v);
        }
        let _ = st.set_item(RADIO_CFG_LAST, &v);
    }

    /// The settings the dialog shows: the radio's live values while it runs,
    /// otherwise this browser's saved ones (applied at the next Start).
    fn view_cfg(&self) -> RadioConfig {
        if *self.started.borrow() {
            RadioConfig {
                speed_hz: *self.speed_hz.borrow(),
                lna_gain_db: *self.lna.borrow(),
                filter_bank: *self.filter_bank.borrow(),
                transverter_offset_hz: *self.transverter_offset_hz.borrow(),
            }
        } else {
            self.stored_cfg()
        }
    }

    /// Change a setting from the dialog: saved in this browser and, while
    /// the radio runs, pushed to it (any user may override the live value).
    fn edit_cfg(sh: &Rc<Self>, f: impl FnOnce(&mut RadioConfig)) {
        let before = sh.view_cfg();
        let mut cfg = before;
        f(&mut cfg);
        sh.save_cfg(&cfg);
        if *sh.started.borrow() {
            if cfg.lna_gain_db != before.lna_gain_db {
                *sh.lna.borrow_mut() = cfg.lna_gain_db;
                // New gain → new clip-hold window.
                Shared::reset_clip_hold(sh);
                Shared::send_lna(sh, cfg.lna_gain_db);
            }
            if cfg.speed_hz != before.speed_hz {
                *sh.speed_hz.borrow_mut() = cfg.speed_hz;
                Shared::send_speed(sh, cfg.speed_hz);
            }
            if cfg.filter_bank != before.filter_bank {
                *sh.filter_bank.borrow_mut() = cfg.filter_bank;
                Shared::send_filter_bank(sh, &cfg.filter_bank);
            }
            if cfg.transverter_offset_hz != before.transverter_offset_hz {
                let prev = before.transverter_offset_hz;
                let next = cfg.transverter_offset_hz;
                *sh.transverter_offset_hz.borrow_mut() = next;
                // Optimistically shift displayed NCO/VFO frequencies while the
                // server echoes the authoritative updated snapshot.
                for freq in sh.tuning.borrow_mut().values_mut() {
                    if *freq != 0 {
                        *freq = freq.saturating_sub(prev).saturating_add(next);
                    }
                }
                for freq in sh.my_freq.borrow_mut().values_mut() {
                    if *freq != 0 {
                        *freq = freq.saturating_sub(prev).saturating_add(next);
                    }
                }
                Shared::send_transverter_offset(sh, next);
            }
        }
        sh.notify();
    }

    /// `start` carrying this browser's saved settings: whoever turns the
    /// radio on configures it.
    fn start_msg(&self) -> String {
        let cfg = serde_json::to_string(&self.stored_cfg()).unwrap_or_else(|_| "null".into());
        format!(r#"{{"id":2,"cmd":"start","data":{{"initial_tuning":null,"config":{cfg}}}}}"#)
    }

    fn send_lna(sh: &Rc<Self>, gain_db: i8) {
        let msg = format!(r#"{{"id":5,"cmd":"setlnagain","data":{{"gain_db":{gain_db}}}}}"#);
        if let Some(c) = sh.client.borrow().as_ref() {
            let _ = c.send_text(&msg);
        }
    }

    /// Start a new ADC clip-hold window: the badge clears and counts clips
    /// from now on.
    fn reset_clip_hold(sh: &Rc<Self>) {
        *sh.clip_base.borrow_mut() = *sh.adc_overload_events.borrow();
    }

    /// Set the per-receiver DDC rate (C1 SPEED). Live receivers follow it in
    /// place; expect a brief audio blip.
    fn send_speed(sh: &Rc<Self>, speed_hz: u32) {
        let msg = format!(r#"{{"id":16,"cmd":"setspeed","data":{{"speed_hz":{speed_hz}}}}}"#);
        if let Some(c) = sh.client.borrow().as_ref() {
            let _ = c.send_text(&msg);
        }
    }

    /// Send a `setvrx` command **for the currently-targeted slot**
    /// ([`Shared::vrx_slot`]), enabling / rebuilding that slot's virtual
    /// receiver with the panel's current editor values (`vrx_sideband` /
    /// `vrx_bw_hz` / `vrx_gain_db`), at the live VFO's offset. The settings
    /// are per slot: both VFOs use them.
    ///
    /// Server-side, a same-mode `setvrx` (change to BW / gain / offset) is
    /// applied **in-place** on the running receiver (no decode-thread
    /// restart, no audio gap); only a **mode change** triggers the
    /// tear-down / re-spawn rebuild. The client therefore never needs to
    /// re-anchor the audio timeline for BW/gain edits — only the mode
    /// selector does.
    fn send_vrx(sh: &Rc<Self>, mode: &str, bw_hz: u32, gain_db: f32) {
        let slot = *sh.vrx_slot.borrow();
        let Some(msg) = vrx_cmd_msg(slot, sh.my_offset(slot), mode, bw_hz, gain_db) else {
            return;
        };
        if let Some(c) = sh.client.borrow().as_ref() {
            let _ = c.send_text(&msg);
        }
    }

    /// Mute / unmute the receiver on `slot` **without rebuilding it**: while
    /// muted the demod (and the FT8 decoder, in FT8 mode) keep running on the
    /// server, but it stops broadcasting that slot's `CH_AUDIO`
    fn send_vrx_mute(sh: &Rc<Self>, slot: u8, muted: bool) {
        let msg =
            format!(r#"{{"id":9,"cmd":"setvrxmute","data":{{"slot":{slot},"muted":{muted}}}}}"#);
        if let Some(c) = sh.client.borrow().as_ref() {
            let _ = c.send_text(&msg);
        }
    }

    /// Enable / disable the auto-decoder on one RX slot (`autodecode { slot,
    /// enabled }`). While enabled, the server runs a headless FT8/JS8 decoder
    /// for every known band frequency inside the slot's EP6 window. They pin
    /// the slot's NCO (the server refuses a `tune` that would push one out),
    /// so the frequency control defaults to the VFO while it is on.
    fn send_auto_decode(sh: &Rc<Self>, slot: u8, enabled: bool) {
        let msg = format!(
            r#"{{"id":11,"cmd":"autodecode","data":{{"slot":{slot},"enabled":{enabled}}}}}"#
        );
        if let Some(c) = sh.client.borrow().as_ref() {
            let _ = c.send_text(&msg);
        }
    }

    #[allow(dead_code)]
    fn send_vrx_unmute_all_except(sh: &Rc<Self>, except: u8) {
        let slots: Vec<u8> = sh
            .vrx
            .borrow()
            .iter()
            .filter(|(s, v)| **s != except && v.muted)
            .map(|(s, _)| *s)
            .collect();
        for s in slots {
            Self::send_vrx_mute(sh, s, false);
        }
    }

    /// Receiver tabs to show: as many as the viewed radio has, or the stock
    /// gateware's 4 while that is unknown.
    fn rx_tabs(&self) -> u8 {
        match *self.rx_count.borrow() {
            0 => 4,
            n => n,
        }
    }

    /// The DDC rate the settings dialog shows: the configured one, or what
    /// Start will use instead if this radio's gateware lacks it.
    fn shown_speed_hz(&self) -> u32 {
        let want = self.view_cfg().speed_hz;
        let speeds = self.speeds_hz.borrow();
        let under = speeds.iter().copied().filter(|&s| s <= want).max();
        under
            .or_else(|| speeds.iter().copied().min())
            .unwrap_or(want)
    }

    /// The user's desired config for `slot`, seeding it on first access.
    ///
    /// Seeding is band-aware: below 10 MHz the conventional sideband is LSB,
    /// above it USB (the classic "water above 10 m" rule); bandwidth and gain
    /// default to a safe voice setting; `muted` defaults to `true` so a tab
    /// is only "playing" once the operator explicitly unmutes it.
    fn cfg_for(&self, slot: u8) -> VrxSlotCfg {
        let mut cfg = self.vrx_cfg.borrow_mut();
        if cfg.get(&slot).is_none() {
            let hz = self.tuning.borrow().get(&slot).copied().unwrap_or(0);
            cfg.insert(slot, VrxSlotCfg::for_band(hz));
        }
        cfg.get(&slot).copied().unwrap_or_default()
    }

    /// Spawn (or rebuild) the receiver on `slot`, applying the user's
    /// `muted` intent. This is the "auto-spawn" for an active tab and the
    /// (re)spawn of a torn-down slot when the operator comes back to it.
    fn ensure_vrx(&self, slot: u8, muted: bool) {
        let c = self.cfg_for(slot);
        // Record the operator's mute intent for this slot.
        if let Some(v) = self.vrx_cfg.borrow_mut().get_mut(&slot) {
            v.muted = muted;
        }
        let cfg = hl2_common::VrxCfg {
            slot,
            offset_hz: self.my_offset(slot),
            mode: match c.mode {
                VrxModeChoice::Lsb => hl2_common::VrxMode::Lsb,
                VrxModeChoice::Am => hl2_common::VrxMode::Am,
                VrxModeChoice::Fm => hl2_common::VrxMode::Fm,
                VrxModeChoice::FmNarrow => hl2_common::VrxMode::FmNarrow,
                VrxModeChoice::Ft8 => hl2_common::VrxMode::Ft8,
                VrxModeChoice::Js8 => hl2_common::VrxMode::Js8,
                VrxModeChoice::Ft4 => hl2_common::VrxMode::Ft4,
                VrxModeChoice::Wspr => hl2_common::VrxMode::Wspr,
                VrxModeChoice::Fst4 => hl2_common::VrxMode::Fst4,
                VrxModeChoice::Q65 => hl2_common::VrxMode::Q65,
                VrxModeChoice::Jtty => hl2_common::VrxMode::Jtty,
                VrxModeChoice::Vara => hl2_common::VrxMode::Vara,
                VrxModeChoice::AprsHf => hl2_common::VrxMode::AprsHf,
                VrxModeChoice::AprsFm => hl2_common::VrxMode::AprsFm,
                VrxModeChoice::Rade => hl2_common::VrxMode::Rade,
                VrxModeChoice::Usb => hl2_common::VrxMode::Usb,
            },
            bw_hz: c.bw_hz,
            gain_db: c.gain_db,
        };
        // The wire `VrxCfg` has no `muted` field (mute is a separate command),
        // so send `setvrx` then `setvrxmute` to converge the mute state
        // without rebuilding.
        if let Some(cl) = self.client.borrow().as_ref() {
            let setvrx = serde_json::json!({ "id": 100u64 + slot as u64, "cmd": "setvrx", "data": { "cfg": cfg } }).to_string();
            let _ = cl.send_text(&setvrx);
            let setmute = serde_json::json!({ "id": 200u64 + slot as u64, "cmd": "setvrxmute", "data": { "slot": slot, "muted": muted } }).to_string();
            let _ = cl.send_text(&setmute);
        }
    }

    /// Tear down the receiver on `slot` (`setvrxoff`). Used for muted
    /// non-active tabs; the config stays in `vrx_cfg` so a later return
    /// re-spawns it with the remembered settings.
    fn teardown_vrx(&self, slot: u8) {
        if let Some(cl) = self.client.borrow().as_ref() {
            let msg = serde_json::json!({ "id": 300u64 + slot as u64, "cmd": "setvrxoff", "data": { "slot": slot } }).to_string();
            let _ = cl.send_text(&msg);
        }
    }

    /// The desired server state for one slot, per the auto-lifecycle model:
    ///
    /// * **Active tab** — always spawned, carrying the operator's `muted`
    ///   intent (default muted).
    /// * **Non-active tab, unmuted** — the "playing" station: stays spawned +
    ///   unmuted so switching tabs doesn't silence it.
    /// * **Non-active tab, muted** — torn down (a muted tab has no audio to
    ///   stream and nothing to decode); it respawns when re-visited.
    ///
    /// `None` radio / not started → every slot torn down.
    fn desired_vrx(&self, slot: u8) -> Option<bool> {
        // `Option<bool>`: `None` = tear down, `Some(muted)` = spawned.
        if !*self.started.borrow() {
            return None;
        }
        let active = *self.vrx_slot.borrow() == slot;
        if active {
            return Some(self.cfg_for(slot).muted);
        }
        let cfg = self.vrx_cfg.borrow();
        match cfg.get(&slot) {
            Some(c) if !c.muted => Some(false),
            _ => None,
        }
    }

    /// Self-calibrate the per-slot noise floor from the latest level samples.
    ///
    /// The S-meter has to express signal strength *relative to the ambient
    /// noise floor of the slot's band* — S1 at the floor, S9 ~54 dB above it
    /// (see [`smeter_pos`]). The server reports the absolute pre-AGC level in
    /// dB FS but has no way of knowing the band's floor, so the UI tracks it:
    /// a slow one-pole estimate that follows the running *minimum* of the
    /// level on each slot.
    ///
    /// The asymmetry matters. A quiet sample is the floor, so the estimate
    /// falls quickly toward it (attack `0.5` — a few 100 ms rebroadcasts). A
    /// loud sample is signal, *not* a higher floor, so the estimate climbs
    /// only very slowly toward it (release `0.02`) — that keeps a weak
    /// carrier sitting low on the bar while a strong one climbs, instead of
    /// the floor chasing the signal and parking the needle at S1 again. A
    /// receiver torn down (no sample) is dropped so a stale floor never lags.
    fn track_floors(&self) {
        let cur: Vec<(u8, f64)> = self
            .vrx_levels
            .borrow()
            .iter()
            .map(|(&s, &l)| (s, l))
            .collect();
        let mut floors = self.vrx_floor_db.borrow_mut();
        // Drop floors for slots no longer reporting a level.
        floors.retain(|slot, _| cur.iter().any(|(s, _)| *s == *slot));
        for (slot, level) in cur {
            let prev = floors.get(&slot).copied().unwrap_or(-120.0);
            let alpha = if level < prev { 0.5 } else { 0.02 };
            let next = prev + alpha * (level - prev);
            floors.insert(slot, next);
        }
    }

    /// Converge the server (for every slot) to the desired state above —
    /// spawning missing ones, tearing down extra ones, and flipping mute
    /// state in place (cheap, no rebuild). Idempotent: when a slot already
    /// matches, we send nothing, so the periodic level re-broadcasts cause no
    /// command churn. Call after any change that affects the model: start /
    /// stop, tab switch, tune, mode / BW / gain edit, mute toggle, or a fresh
    /// `SharedState` from the server.
    fn reconcile_vrx(&self) {
        for slot in 1..=self.rx_tabs() {
            let desired = self.desired_vrx(slot);
            // Read the actual server state for this slot *before* deciding,
            // so we don't hold a `Ref` across the command-sending below.
            let actual = self.vrx.borrow().get(&slot).copied();
            match (desired, actual) {
                (Some(m), None) => {
                    // Must exist but doesn't → spawn (with `muted`).
                    self.ensure_vrx(slot, m);
                }
                (Some(m), Some(va)) => {
                    if va.muted != m {
                        // Exists but mute state is wrong → flip it (no rebuild).
                        if let Some(cl) = self.client.borrow().as_ref() {
                            let msg = serde_json::json!({ "id": 400u64 + slot as u64, "cmd": "setvrxmute", "data": { "slot": slot, "muted": m } }).to_string();
                            let _ = cl.send_text(&msg);
                        }
                    }
                }
                (None, Some(_)) => {
                    // Present but should be torn down.
                    self.teardown_vrx(slot);
                }
                (None, None) => {}
            }
        }
    }

    /// The frequency (Hz) the frequency control shows and steps:
    ///
    /// * **EP6 slot**: the slot's NCO, or the live VFO (NCO + offset),
    ///   whichever the toggle selects (see [`Shared::nco_mode`]). An untuned
    ///   slot shows its last frequency or `0`; the first digit-click tunes
    ///   (and so activates) it.
    /// * **EP4** (raw wideband): no NCO exists, so `0` — the stepper
    ///   additionally gets the `ep4` flag from the caller, forcing the `.off`
    ///   class and a descriptive tooltip.
    fn freq_for(&self) -> Option<u32> {
        let Some(slot) = *self.spectrum_source.borrow() else {
            return Some(0);
        };
        Some(match self.nco(slot) {
            Some(nco) if self.nco_mode(slot) => nco,
            Some(nco) => add_offset(nco, self.my_offset(slot)),
            None => self.my_freq.borrow().get(&slot).copied().unwrap_or(0),
        })
    }

    /// The slot's NCO (Hz), `None` while untuned.
    fn nco(&self, slot: u8) -> Option<u32> {
        self.tuning.borrow().get(&slot).copied().filter(|n| *n != 0)
    }

    /// Whether the frequency control drives the NCO (else the live VFO). An
    /// untuned slot has no window to move a VFO in, so there it always does.
    fn nco_mode(&self, slot: u8) -> bool {
        self.nco(slot).is_none() || self.tune_nco.borrow().get(&slot).copied().unwrap_or(true)
    }

    fn live_vfo(&self, slot: u8) -> Vfo {
        self.live_vfo
            .borrow()
            .get(&slot)
            .copied()
            .unwrap_or_default()
    }

    /// Auto decode is running on `slot` (digital decoders or skimmers).
    fn auto_on(&self, slot: u8) -> bool {
        self.auto_monitors
            .borrow()
            .get(&slot)
            .is_some_and(|v| !v.is_empty())
            || self
                .skimmers
                .borrow()
                .get(&slot)
                .is_some_and(|v| !v.is_empty())
    }

    /// Our live VFO's offset from the slot's (shared) NCO: where `my_freq`
    /// sits in the window, else wherever the server has it, else centred.
    fn my_offset(&self, slot: u8) -> i32 {
        let half = (*self.speed_hz.borrow() / 2) as i64;
        if let (Some(nco), Some(f)) = (self.nco(slot), self.my_freq.borrow().get(&slot).copied()) {
            let off = f as i64 - nco as i64;
            if off.abs() < half {
                return off as i32;
            }
        }
        self.vrx
            .borrow()
            .get(&slot)
            .map(|v| v.offset_hz)
            .unwrap_or(0)
    }

    /// The largest offset that keeps our receiver inside the slot's window
    /// (the server applies the same rule).
    fn max_offset(&self, slot: u8) -> i32 {
        (*self.speed_hz.borrow() / 2) as i32 - self.cfg_for(slot).bw_hz as i32
    }

    /// Point the frequency control at the NCO (`None`) or at a VFO. Picking
    /// the parked VFO also makes it live: our receiver moves to its offset
    /// (in place, no rebuild).
    fn select_tuning(sh: &Rc<Self>, slot: u8, vfo: Option<Vfo>) {
        *sh.tune_note.borrow_mut() = None;
        sh.tune_nco.borrow_mut().insert(slot, vfo.is_none());
        if let (Some(vfo), Some(nco)) = (vfo, sh.nco(slot)) {
            if vfo != sh.live_vfo(slot) {
                let cur = sh.my_offset(slot);
                let max = sh.max_offset(slot).max(0);
                let next = sh
                    .parked
                    .borrow()
                    .get(&slot)
                    .map_or(cur, |o| (*o).clamp(-max, max));
                sh.parked.borrow_mut().insert(slot, cur);
                sh.live_vfo.borrow_mut().insert(slot, vfo);
                if next != cur {
                    Shared::tune_vfo(sh, slot, add_offset(nco, next));
                }
            }
        }
        sh.notify();
    }

    /// Move the live VFO to `freq_hz`; refused outside the slot's window.
    fn tune_vfo(sh: &Rc<Self>, slot: u8, freq_hz: u32) {
        if let Some(nco) = sh.nco(slot) {
            let max = sh.max_offset(slot).max(0) as i64;
            if (freq_hz as i64 - nco as i64).abs() > max {
                *sh.tune_note.borrow_mut() = Some((
                    slot,
                    format!(
                        "{} is outside the window; use NCO to move it",
                        fmt_dots(freq_hz)
                    ),
                ));
                return;
            }
        }
        *sh.tune_note.borrow_mut() = None;
        sh.my_freq.borrow_mut().insert(slot, freq_hz);
        if *sh.started.borrow() {
            Shared::send_tune_vrx(sh, slot, freq_hz);
        }
    }

    /// Move the slot's NCO to `freq_hz`; the live VFO keeps its offset.
    fn tune_nco(sh: &Rc<Self>, slot: u8, freq_hz: u32) {
        let xvtr = *sh.transverter_offset_hz.borrow();
        if hl2_common::rf_to_if(freq_hz, xvtr).is_none() {
            *sh.tune_note.borrow_mut() = Some((
                slot,
                format!(
                    "{} is below the {} MHz transverter offset",
                    fmt_dots(freq_hz),
                    fmt_mhz_compact(xvtr)
                ),
            ));
            return;
        }
        *sh.tune_note.borrow_mut() = None;
        let off = sh.my_offset(slot);
        sh.my_freq
            .borrow_mut()
            .insert(slot, add_offset(freq_hz, off));
        if *sh.started.borrow() {
            // Shown at once; the server's reply is the truth (it may refuse).
            sh.tuning.borrow_mut().insert(slot, freq_hz);
            Shared::send_tune(sh, slot, freq_hz);
        }
    }

    /// The server only knows the live VFO, so carry the parked ones along
    /// when a new state moves an NCO (see [`parked_shift`]).
    fn follow_parked(&self, st: &hl2_common::SharedState) {
        for (slot, off) in self.parked.borrow_mut().iter_mut() {
            let new_nco = st.tuning.get(slot).copied().filter(|n| *n != 0);
            if let (Some(old), Some(new)) = (self.nco(*slot), new_nco) {
                let new_off = st.vrx.get(slot).map(|v| v.offset_hz);
                *off += parked_shift(old, new, self.my_offset(*slot), new_off);
            }
        }
    }

    /// Move the slot's NCO, i.e. its spectrum window. Our receiver keeps its
    /// offset; the server refuses if it would strand another user's receiver
    /// or an auto-decoder.
    fn send_tune(sh: &Rc<Self>, slot: u8, freq_hz: u32) {
        let msg = format!(
            r#"{{"id":{TUNE_ID},"cmd":"tune","data":{{"slot":{slot},"freq_hz":{freq_hz}}}}}"#
        );
        if let Some(c) = sh.client.borrow().as_ref() {
            let _ = c.send_text(&msg);
        }
    }

    /// Put our receiver on `slot` at `freq_hz` by moving its offset; the NCO
    /// stays put.
    fn send_tune_vrx(sh: &Rc<Self>, slot: u8, freq_hz: u32) {
        let msg = format!(
            r#"{{"id":{TUNE_VRX_ID},"cmd":"tunevrx","data":{{"slot":{slot},"freq_hz":{freq_hz}}}}}"#
        );
        if let Some(c) = sh.client.borrow().as_ref() {
            let _ = c.send_text(&msg);
        }
    }

    fn on_close(sh: &Rc<Self>) {
        let new = "disconnected (reconnecting in 3s…)".to_string();
        let changed = *sh.status.borrow() != new;
        *sh.status.borrow_mut() = new;
        if changed {
            sh.notify();
        }
        if *sh.rearming.borrow() {
            return;
        }
        *sh.rearming.borrow_mut() = true;

        let sh_clone = sh.clone();
        let timer = Closure::<dyn FnMut()>::new(move || {
            sh_clone.rearming.replace(false);
            match Shared::connect(&sh_clone) {
                Ok(client) => {
                    *sh_clone.client.borrow_mut() = Some(client);
                }
                Err(_) => {
                    let st = "ws connect failed — retrying…".to_string();
                    let changed = *sh_clone.status.borrow() != st;
                    *sh_clone.status.borrow_mut() = st;
                    if changed {
                        sh_clone.notify();
                    }
                }
            }
        });
        if let Some(w) = web_sys::window() {
            let fn_ref = timer.as_ref().unchecked_ref::<js_sys::Function>();
            let _ = w.set_timeout_with_callback_and_timeout_and_arguments_0(fn_ref, 3000);
        }
        sh.timers.borrow_mut().push(timer);
    }

    fn connect(sh: &Rc<Self>) -> Result<WsClient, String> {
        if let Some(old) = sh.client.borrow_mut().take() {
            old.close();
        }
        let url = ws_url();
        let id_slot = Rc::new(RefCell::new(0u64));

        let s0 = sh.clone();
        let s1 = sh.clone();
        let s2 = sh.clone();
        let s3 = sh.clone();
        let s4 = sh.clone();
        let sl0 = id_slot.clone();
        let sl1 = id_slot.clone();
        let sl2 = id_slot.clone();
        let sl3 = id_slot.clone();
        let sl4 = id_slot.clone();

        let client = WsClient::connect(
            &url,
            move || {
                if is_current(&s0, *sl0.borrow()) {
                    Shared::on_open(&s0);
                }
            },
            move |text| {
                if is_current(&s1, *sl1.borrow()) {
                    Shared::on_text(&s1, text);
                }
            },
            move |bytes| {
                if is_current(&s2, *sl2.borrow()) {
                    Shared::on_binary(&s2, bytes);
                }
            },
            move || {
                if is_current(&s3, *sl3.borrow()) {
                    Shared::on_close(&s3);
                }
            },
            move || {
                if is_current(&s4, *sl4.borrow()) {
                    Shared::on_error(&s4);
                }
            },
        )
        .map_err(|e| format!("{:?}", e))?;

        *id_slot.borrow_mut() = client.id();
        Ok(client)
    }
}

fn vrx_cmd_msg(slot: u8, offset_hz: i32, mode: &str, bw_hz: u32, gain_db: f32) -> Option<String> {
    let mode = match mode {
        "lsb" => hl2_common::VrxMode::Lsb,
        "am" => hl2_common::VrxMode::Am,
        "fm" => hl2_common::VrxMode::Fm,
        // Narrow-mode spelling: `"nfm"` (preferred) or `"fmnarrow"` (serde wire).
        "nfm" | "fmnarrow" => hl2_common::VrxMode::FmNarrow,
        "ft8" => hl2_common::VrxMode::Ft8,
        "js8" => hl2_common::VrxMode::Js8,
        "ft4" => hl2_common::VrxMode::Ft4,
        "wspr" => hl2_common::VrxMode::Wspr,
        "fst4" => hl2_common::VrxMode::Fst4,
        "q65" => hl2_common::VrxMode::Q65,
        "jtty" => hl2_common::VrxMode::Jtty,
        "vara" => hl2_common::VrxMode::Vara,
        "aprshf" | "aprs_hf" => hl2_common::VrxMode::AprsHf,
        "aprsfm" | "aprs_fm" => hl2_common::VrxMode::AprsFm,
        "rade" => hl2_common::VrxMode::Rade,
        _ => hl2_common::VrxMode::Usb,
    };
    let cfg = hl2_common::VrxCfg {
        slot,
        offset_hz,
        mode,
        bw_hz,
        gain_db,
    };
    Some(serde_json::json!({ "id": 7u64, "cmd": "setvrx", "data": { "cfg": cfg } }).to_string())
}

fn is_current(sh: &Shared, my_id: u64) -> bool {
    sh.client.borrow().as_ref().map(|c| c.id()) == Some(my_id)
}

/// Request ids of the tuning commands, so a refusal can be shown next to the
/// frequency control.
const TUNE_VRX_ID: u64 = 4;
const TUNE_ID: u64 = 17;

fn add_offset(nco: u32, off: i32) -> u32 {
    nco.saturating_add_signed(off)
}

/// How far a parked VFO's offset moves when the slot's NCO goes from
/// `old_nco` to `new_nco`, judged by what the server did to our live
/// receiver's offset (`old_off` → `new_off`, `None` = no receiver there):
///
/// * the offset absorbed the move → someone else moved the NCO and our
///   receiver kept its frequency, so the parked VFO keeps its too;
/// * the offset stayed → our own NCO tune (or a refused one being rolled
///   back): both VFOs ride along with the NCO.
fn parked_shift(old_nco: u32, new_nco: u32, old_off: i32, new_off: Option<i32>) -> i32 {
    let d = new_nco as i64 - old_nco as i64;
    let absorbed = new_off.is_none_or(|o| o as i64 - old_off as i64 == -d);
    // Past the i32 range the parked VFO is far outside any window anyway.
    if absorbed {
        i32::try_from(-d).unwrap_or(0)
    } else {
        0
    }
}

/// `14_074_000` → `"14.074.000"`, grouped like the digit stepper.
fn fmt_dots(hz: u32) -> String {
    let s = fmt_freq(hz);
    let cut = s.len() - 6;
    format!("{}.{}.{}", &s[..cut], &s[cut..cut + 3], &s[cut + 3..])
}

/// The display string for the frequency heading: zero-padded to at least 8
/// decimal digits (`14_074_000` → `"14074000"`), expanding dynamically to 9+
/// digits whenever `hz >= 100_000_000` (`144_390_000` → `"144390000"`).
fn fmt_freq(hz: u32) -> String {
    format!("{:08}", hz)
}

/// Format an offset in Hz as a compact MHz string (`116_000_000` → `"116"`,
/// `116_500_000` → `"116.5"`, `116_000_250` → `"116.00025"`).
fn fmt_mhz_compact(hz: u32) -> String {
    if hz == 0 {
        return "0".to_string();
    }
    let mhz = hz / 1_000_000;
    let rem = hz % 1_000_000;
    if rem == 0 {
        mhz.to_string()
    } else {
        let frac = format!("{rem:06}");
        format!("{mhz}.{}", frac.trim_end_matches('0'))
    }
}

/// Parse a user-entered MHz offset string into Hz (`""` → `Some(0)`,
/// `"116"` → `Some(116_000_000)`). Rejects negative or non-finite values and
/// values that exceed `u32::MAX` Hz (~4.29 GHz).
fn parse_mhz_offset(raw: &str) -> Option<u32> {
    let s = raw.trim();
    if s.is_empty() {
        return Some(0);
    }
    let mhz: f64 = s.parse().ok()?;
    if !mhz.is_finite() || mhz < 0.0 {
        return None;
    }
    let hz = (mhz * 1_000_000.0).round();
    if hz > u32::MAX as f64 {
        return None;
    }
    Some(hz as u32)
}

/// Step `hz` by `delta` at decimal place `10^exp` (`exp = 0` = 1 Hz, `exp = 6`
/// = 1 MHz, `exp = 8` = 100 MHz). Saturates cleanly at `0` and `u32::MAX`.
fn step_freq_exp(hz: u32, exp: u32, delta: i8) -> u32 {
    if exp > 9 || delta == 0 {
        return hz;
    }
    let Some(place) = 10u32.checked_pow(exp) else {
        return hz;
    };
    let step = place.saturating_mul(delta.unsigned_abs() as u32);
    if delta > 0 {
        hz.saturating_add(step)
    } else {
        hz.saturating_sub(step)
    }
}

/// Step the digit at position `pos` (0 = most significant digit of
/// [`fmt_freq`]) up by 1 (`delta > 0`) or down by 1 (`delta < 0`). Supports
/// 8-digit HF frequencies and dynamically wider 9+/10-digit VHF/UHF
/// frequencies when a transverter offset is active.
#[cfg(test)]
fn step_freq(hz: u32, pos: usize, delta: i8) -> u32 {
    let digits = fmt_freq(hz).len();
    if pos >= digits || delta == 0 {
        return hz;
    }
    let exp = (digits - 1 - pos) as u32;
    step_freq_exp(hz, exp, delta)
}

/// The dotted-quad IP of a discovered radio (its identity for selection).
fn dev_ip(d: &hl2_common::DiscoveryInfo) -> String {
    d.ip.iter()
        .map(|o| o.to_string())
        .collect::<Vec<_>>()
        .join(".")
}

/// The frequency readout, rendered as an 8-digit stepper in three-digit
/// groups (`14.074.000`). Each digit can be stepped independently: the
/// **top half** increments (with normal decimal carry — a `9` wraps to `0`
/// and carries into the digit to its left), the **bottom half** decrements
/// (a `0` borrows from the digit to its left). Hovering a half reveals its
/// indicator bar (`.fstep-in` above for +, `.fstep-out` below for −).
fn freq_stepper(sh: Rc<Shared>, freq: Option<u32>, started: bool, ep4: bool) -> Html {
    // EP4 (raw wideband) has no NCO: render all-zeros, and disable it
    // (greyed out) whether or not the radio is started. An EP6 slot shows its
    // tune, or the em-dash placeholder if it hasn't been tuned yet.
    let hz = if ep4 { Some(0u32) } else { freq };
    let Some(hz) = hz else {
        return html! { <div class="fstep off"><span class="fstep-dot">{"— . — — — . — — —"}</span></div> };
    };
    let str_freq = fmt_freq(hz);
    let digits = str_freq.len();
    // The NCO is shared and the server arbitrates (a `tune` that would push
    // another user's receiver or an auto-decode target out of the window is
    // refused), so the stepper is never locked client-side.
    let enabled = started && !ep4;
    let cls = if enabled { "fstep" } else { "fstep off" };
    let mut parts: Vec<Html> = Vec::new();
    for (pos, ch) in str_freq.chars().enumerate() {
        let shc_up = sh.clone();
        let shc_dn = sh.clone();
        let exp = (digits - 1 - pos) as u32;
        let pos_s = pos.to_string();
        parts.push(html! {
            <span class="fstep-digit" title={if enabled { "hover top half for +1 (carries left) · bottom half for −1 (borrows left); click to step" } else if ep4 { "EP4 (raw wideband) has no NCO — pick an RX slot to tune" } else { "start the radio (On) to tune" }}>
                <span class="fstep-half fstep-half-top" role="button"
                      aria-label={format!("increment digit at position {pos_s} by one")}
                      onclick={Callback::from(move |_| step_and_send(&shc_up, move |prev| step_freq_exp(prev, exp, 1)))}></span>
                <span class="fstep-half fstep-half-bottom" role="button"
                      aria-label={format!("decrement digit at position {pos_s} by one")}
                      onclick={Callback::from(move |_| step_and_send(&shc_dn, move |prev| step_freq_exp(prev, exp, -1)))}></span>
                <span class="fstep-num" aria-hidden="true">{ch}</span>
                <span class="fstep-in" aria-hidden="true"></span>
                <span class="fstep-out" aria-hidden="true"></span>
            </span>
        });
        // Three-digit groups from the right (`14.074.000`, `144.390.000`,
        // `1.296.100.000`): separator after 1 GHz, 1 MHz, and 1 kHz places.
        if exp == 9 || exp == 6 || exp == 3 {
            parts.push(html! { <span class="fstep-dot" aria-hidden="true">{"."}</span> });
        }
    }
    html! {
        <div class={cls}>
            {parts}
        </div>
    }
}

fn step_and_send(sh: &Rc<Shared>, f: impl Fn(u32) -> u32) {
    let Some(slot) = *sh.spectrum_source.borrow() else {
        return; // EP4: nothing to tune (the stepper is disabled there)
    };
    let next = f(sh.freq_for().unwrap_or(0));
    if sh.nco_mode(slot) {
        Shared::tune_nco(sh, slot, next);
    } else {
        Shared::tune_vfo(sh, slot, next);
    }
    sh.notify();
}

/// `[ NCO | VFO A | VFO B ]`: what the frequency control drives. The dot marks
/// the VFO we hear, which matters while NCO is selected.
fn vfo_toggle(sh: &Rc<Shared>, slot: Option<u8>, started: bool) -> Html {
    let tuned = slot.is_some_and(|s| sh.nco(s).is_some());
    let nco_mode = slot.is_none_or(|s| sh.nco_mode(s));
    let live = slot.map_or(Vfo::A, |s| sh.live_vfo(s));
    let button = |vfo: Option<Vfo>| {
        let on = match vfo {
            None => nco_mode,
            Some(v) => !nco_mode && v == live,
        };
        let is_live = vfo == Some(live);
        // A VFO lives inside the NCO's window: the slot must be tuned.
        let disabled = !started || slot.is_none() || (vfo.is_some() && !tuned);
        let title = match vfo {
            None => "Digits tune the NCO: moves the spectrum window, and your receiver with it"
                .to_string(),
            Some(v) if v == live => format!(
                "Digits tune {} inside the window; the spectrum stays put (you hear this VFO)",
                v.label()
            ),
            Some(v) => format!(
                "Listen on {} and tune it inside the window; the spectrum stays put",
                v.label()
            ),
        };
        let sh = sh.clone();
        let onclick = Callback::from(move |_: MouseEvent| {
            if let Some(slot) = slot {
                Shared::select_tuning(&sh, slot, vfo);
            }
        });
        html! {
            <button type="button" class={classes!("vfo-btn", on.then_some("on"), is_live.then_some("live"))}
                {title} {disabled} aria-pressed={on.to_string()} {onclick}>
                {vfo.map_or("NCO", Vfo::label)}
            </button>
        }
    };
    html! {
        <div class="vfo-toggle" role="group" aria-label="Frequency control tunes">
            {button(None)}
            {button(Some(Vfo::A))}
            {button(Some(Vfo::B))}
        </div>
    }
}

/// The line under the digits: the half of (NCO, VFO) they are *not* showing,
/// our offset, and why the last step was refused, if it was.
fn vfo_info(sh: &Rc<Shared>, slot: Option<u8>, started: bool) -> Html {
    let tuned = slot.and_then(|s| sh.nco(s).map(|n| (s, n)));
    let Some((slot, nco)) = tuned.filter(|_| started) else {
        return html! { <div class="vfo-info">{"\u{a0}"}</div> };
    };
    let off = sh.my_offset(slot);
    let other = if sh.nco_mode(slot) {
        format!(
            "{} {}",
            sh.live_vfo(slot).label(),
            fmt_dots(add_offset(nco, off))
        )
    } else {
        format!("NCO {}", fmt_dots(nco))
    };
    let zero = {
        let sh = sh.clone();
        Callback::from(move |_: MouseEvent| {
            if let Some(nco) = sh.nco(slot) {
                Shared::tune_vfo(&sh, slot, nco);
            }
            sh.notify();
        })
    };
    let xvtr = *sh.transverter_offset_hz.borrow();
    html! {
        <div class="vfo-info">
            <span>{other}</span>
            <span>{format!("offset {:+.3} kHz", off as f64 / 1000.0)}</span>
            {if off != 0 {
                html! {
                    <button type="button" class="vfo-zero" onclick={zero}
                        title="Zero the offset: put this VFO back on the NCO">{"zero"}</button>
                }
            } else {
                Html::default()
            }}
            {if xvtr > 0 {
                html! {
                    <span class="xvtr-badge"
                        title={format!("Transverter LO offset active: RF = IF + {} MHz", fmt_mhz_compact(xvtr))}>
                        {format!("XVTR +{} MHz", fmt_mhz_compact(xvtr))}
                    </span>
                }
            } else {
                Html::default()
            }}
            {match sh.tune_note.borrow().as_ref() {
                Some((s, n)) if *s == slot => html! { <span class="vfo-note" role="status">{n.clone()}</span> },
                _ => Html::default(),
            }}
        </div>
    }
}

/// One J16 pin of the filter table as a compact toggle chip (same look as
/// the old F1…F7 relay chips). Pin N (1-based) is bit N−1 of the mask.
fn pin_chip(
    pin: u8,
    on: bool,
    disabled: bool,
    title: String,
    onclick: Callback<MouseEvent>,
) -> Html {
    let class = match (on, disabled) {
        (true, false) => "ochip pin on",
        (false, false) => "ochip pin",
        (true, true) => "ochip pin on disabled",
        (false, true) => "ochip pin disabled",
    };
    html! {
        <button type="button" {class} {title} {disabled} aria-pressed={on.to_string()} {onclick}>
            {pin.to_string()}
        </button>
    }
}

/// The Radio settings dialog: LNA, DDC speed and the band → filter table
/// (RX pins live; TX pins shown but disabled until TX exists).
fn radio_settings(sh: Rc<Shared>, speed_sel: NodeRef, dialog_ref: NodeRef) -> Html {
    let cfg = sh.view_cfg();
    let started = *sh.started.borrow();
    let active_band = if started {
        *sh.active_band.borrow()
    } else {
        None
    };
    let lna_pct = ((cfg.lna_gain_db as f32) + 12.0) / 60.0 * 100.0;
    let close = {
        let sh = sh.clone();
        Callback::from(move |_: MouseEvent| {
            *sh.settings_open.borrow_mut() = false;
            sh.notify();
        })
    };
    let on_key = {
        let sh = sh.clone();
        Callback::from(move |e: KeyboardEvent| {
            if e.key() == "Escape" {
                *sh.settings_open.borrow_mut() = false;
                sh.notify();
            }
        })
    };
    let sh_lna = sh.clone();
    let sh_speed = sh.clone();
    let sh_xvtr = sh.clone();
    let sh_reset = sh.clone();
    const XVTR_PRESETS: &[(&str, u32)] = &[
        ("Off", 0),
        ("6m (+22)", 22_000_000),
        ("2m (+116)", 116_000_000),
        ("70cm (+404)", 404_000_000),
    ];
    let xvtr_presets: Html = XVTR_PRESETS
        .iter()
        .map(|&(label, hz)| {
            let sh = sh.clone();
            let active = cfg.transverter_offset_hz == hz;
            html! {
                <button type="button"
                    class={if active { "ochip on" } else { "ochip" }}
                    aria-pressed={active.to_string()}
                    onclick={Callback::from(move |_| {
                        Shared::edit_cfg(&sh, |c| c.transverter_offset_hz = hz);
                    })}>
                    {label}
                </button>
            }
        })
        .collect();
    let rows = Band::ALL
        .iter()
        .map(|&band| {
            let i = band.index();
            let rx = cfg.filter_bank.rx[i];
            let tx = cfg.filter_bank.tx[i];
            let rx_chips = (0..7u8)
                .map(|bit| {
                    let sh = sh.clone();
                    let pin = bit + 1;
                    pin_chip(
                        pin,
                        rx & (1 << bit) != 0,
                        false,
                        format!("{} RX: J16 pin {pin}", band.label()),
                        Callback::from(move |_| {
                            Shared::edit_cfg(&sh, |c| c.filter_bank.rx[i] ^= 1 << bit);
                        }),
                    )
                })
                .collect::<Html>();
            let tx_chips = (0..7u8)
                .map(|bit| {
                    pin_chip(
                        bit + 1,
                        tx & (1 << bit) != 0,
                        true,
                        "TX not supported yet".to_string(),
                        Callback::noop(),
                    )
                })
                .collect::<Html>();
            let active = active_band == Some(band);
            html! {
                <tr class={if active { "fb-row active" } else { "fb-row" }}>
                    <th scope="row" class="fb-band"
                        title={if active { "Driving the filter relays now (highest tuned frequency)" } else { "" }}>
                        {band.label()}
                        {if active { html! { <span class="fb-live">{"LIVE"}</span> } } else { Html::default() }}
                    </th>
                    <td class="fb-cell"><div class="fb-pins">{rx_chips}</div></td>
                    <td class="fb-cell fb-tx"><div class="fb-pins">{tx_chips}</div></td>
                </tr>
            }
        })
        .collect::<Html>();

    html! {
        <div class="settings-backdrop" onclick={close.clone()}>
            <div class="settings-dialog" role="dialog" aria-modal="true" aria-labelledby="settings-title"
                tabindex="-1" ref={dialog_ref}
                onkeydown={on_key}
                onclick={Callback::from(|e: MouseEvent| e.stop_propagation())}>
                <div class="settings-head">
                    <h2 id="settings-title">{"Radio settings"}</h2>
                    <span class="settings-note">
                        {if started { "Live: changes apply to the radio for everyone and are saved in this browser." }
                         else { "Radio off: saved in this browser and applied when you turn the radio on." }}
                    </span>
                    <button type="button" class="settings-close" aria-label="Close" onclick={close}>{"✕"}</button>
                </div>

                <section class="settings-section">
                    <h3>{"Receive"}</h3>
                    <div class="fpanel-block">
                        <span class="fpanel-label">{"LNA"}</span>
                        <input type="range" min="-12" max="48" step="1"
                            value={cfg.lna_gain_db.to_string()}
                            style={format!("--fill: {}%", lna_pct)}
                            class="lna-slider"
                            aria-label="LNA gain (dB)"
                            oninput={Callback::from(move |e: web_sys::InputEvent| {
                                if let Some(inp) = e.target_dyn_into::<HtmlInputElement>() {
                                    let v: i8 = inp.value().parse::<i8>().unwrap_or(6).clamp(-12, 48);
                                    Shared::edit_cfg(&sh_lna, |c| c.lna_gain_db = v);
                                }
                            })}/>
                        <span class="lna-val">{format!("{:+} dB", cfg.lna_gain_db)}</span>
                    </div>
                    <div class="fpanel-block">
                        <span class="fpanel-label">{"DDC speed"}</span>
                        // Value set after each render by `sync_select`.
                        <select
                            ref={speed_sel}
                            aria-label="Per-receiver DDC decode speed"
                            onchange={Callback::from(move |e: web_sys::Event| {
                                if let Some(sel) = e.target_dyn_into::<HtmlSelectElement>() {
                                    let v: u32 = sel.value().parse::<u32>().unwrap_or(192000);
                                    Shared::edit_cfg(&sh_speed, |c| c.speed_hz = v);
                                }
                            })}>
                            {for [48_000u32, 96_000, 192_000, 384_000].iter().map(|hz| {
                                let has = sh.speeds_hz.borrow().contains(hz);
                                let khz = hz / 1000;
                                html! {
                                    <option value={hz.to_string()} disabled={!has}>
                                        {if has {
                                            format!("{khz} kHz")
                                        } else {
                                            format!("{khz} kHz (not in this gateware)")
                                        }}
                                    </option>
                                }
                            })}
                        </select>
                    </div>
                    <div class="fpanel-block xvtr-block">
                        <span class="fpanel-label">{"Transverter"}</span>
                        <div class="xvtr-controls">
                            <div class="xvtr-input-row">
                                <input type="text"
                                    key={cfg.transverter_offset_hz}
                                    class="xvtr-input"
                                    inputmode="decimal"
                                    aria-label="Transverter LO offset (MHz)"
                                    value={fmt_mhz_compact(cfg.transverter_offset_hz)}
                                    onchange={Callback::from(move |e: web_sys::Event| {
                                        if let Some(inp) = e.target_dyn_into::<HtmlInputElement>() {
                                            if let Some(hz) = parse_mhz_offset(&inp.value()) {
                                                Shared::edit_cfg(&sh_xvtr, |c| c.transverter_offset_hz = hz);
                                            }
                                        }
                                    })}/>
                                <span class="xvtr-unit">{"MHz LO"}</span>
                                <div class="xvtr-presets">{xvtr_presets}</div>
                            </div>
                            <p class="settings-help">
                                {if cfg.transverter_offset_hz > 0 {
                                    format!(
                                        "RF = IF + {} MHz (28 MHz IF → {} MHz RF). Filter relays follow the RF band.",
                                        fmt_mhz_compact(cfg.transverter_offset_hz),
                                        fmt_mhz_compact(cfg.transverter_offset_hz.saturating_add(28_000_000))
                                    )
                                } else {
                                    "Additive LO offset (0 = direct HF). Saved per radio.".to_string()
                                }}
                            </p>
                        </div>
                    </div>
                </section>

                <section class="settings-section">
                    <h3>{"Filter bank"}</h3>
                    <p class="settings-help">
                        {"The relays follow the band of the highest frequency any receiver is tuned to. Frequencies between bands use the next band up."}
                    </p>
                    <table class="fb-table">
                        <thead>
                            <tr>
                                <th scope="col">{"Band"}</th>
                                <th scope="col">{"J16 receive pins"}</th>
                                <th scope="col" class="fb-tx">{"J16 transmit pins"}</th>
                            </tr>
                        </thead>
                        <tbody>{rows}</tbody>
                    </table>
                    <div class="settings-actions">
                        <button type="button" class="btn btn-sm btn-outline-secondary"
                            title="Restore the default filter table"
                            onclick={Callback::from(move |_| {
                                Shared::edit_cfg(&sh_reset, |c| c.filter_bank = FilterBank::default());
                            })}>
                            {"Reset filters to defaults"}
                        </button>
                    </div>
                </section>
            </div>
        </div>
    }
}

/// `mag` → dB, mirroring `canvas::lin_to_db` (full-scale = 65535 = 0 dBFS,
/// clamped to [-100, +10] dB) so the auto scale is in the same units the
/// renderers draw with.
fn mag_to_db(mag: u16) -> f64 {
    const LOG_FLOOR: f64 = -100.0;
    const LOG_CEIL: f64 = 10.0;
    let v = mag as f64 / 65535.0;
    if v <= 0.0 {
        LOG_FLOOR
    } else {
        (20.0 * v.log10()).clamp(LOG_FLOOR, LOG_CEIL)
    }
}

fn auto_estimate(mags: &[u16]) -> Option<(f64, f64)> {
    if mags.is_empty() {
        return None;
    }
    let mut dbs: Vec<f64> = mags.iter().map(|&m| mag_to_db(m)).collect();
    dbs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = dbs[dbs.len() / 2];
    let max = *dbs.last().unwrap();
    Some((median, max))
}

fn auto_step_follower(
    val: &mut f64,
    target: f64,
    alpha_attack: f64,
    alpha_release: f64,
    deadband: f64,
) -> bool {
    let diff = target - *val;
    if diff.abs() <= deadband {
        return false;
    }
    let alpha = if diff > 0.0 {
        alpha_attack
    } else {
        alpha_release
    };
    *val += diff * alpha;
    true
}

impl Shared {
    pub fn update_auto_scale(sh: &Self, mags: &[u16]) -> bool {
        if !*sh.floor_auto.borrow() || mags.is_empty() {
            return false;
        }
        let Some((median, max)) = auto_estimate(mags) else {
            return false;
        };

        const HEADROOM_DB: f64 = 5.0;
        const MIN_SPAN_DB: f64 = 25.0;

        const FLOOR_ATTACK_ALPHA: f64 = 0.05;
        const FLOOR_RELEASE_ALPHA: f64 = 0.01;
        const DEADBAND_DB: f64 = 1.0;

        const CEIL_HOLD_MARGIN_DB: f64 = 4.0;
        const CEIL_HOLD_FRAMES: u32 = 12;
        const CEIL_RELEASE_DB_PER_FRAME: f64 = 0.1;

        let noise_min = (median - HEADROOM_DB).max(-100.0);
        let ceil_target = max.max(noise_min) - HEADROOM_DB;

        let mut floor = *sh.auto_floor.borrow();
        let mut ceil = *sh.auto_ceil.borrow();
        let mut age = *sh.ceil_age.borrow();

        if *sh.auto_recenter.borrow() {
            // A different magnitude regime (source change / re-enable): snap
            // both edges instead of blending from the old regime.
            floor = noise_min;
            ceil = ceil_target.min(10.0);
            age = 0;
            *sh.auto_recenter.borrow_mut() = false;
        } else {
            auto_step_follower(
                &mut floor,
                noise_min,
                FLOOR_ATTACK_ALPHA,
                FLOOR_RELEASE_ALPHA,
                DEADBAND_DB,
            );

            if ceil_target >= ceil - CEIL_HOLD_MARGIN_DB {
                // The signal that established the ceiling (or a stronger
                // one) is still present: instant attack upward, freeze
                // otherwise — keying dips within the margin never move it.
                ceil = ceil.max(ceil_target);
                age = 0;
            } else if age < CEIL_HOLD_FRAMES {
                // Max left the margin, but the grace window is still open
                // (brief keying gap / fading): hold.
                age += 1;
            } else {
                // Signal genuinely gone: slow release toward the current
                // minimum (never below the noise-floor-based target).
                ceil -= (ceil - ceil_target).min(CEIL_RELEASE_DB_PER_FRAME);
            }
        }

        enforce_min_span(&mut floor, &mut ceil, MIN_SPAN_DB);

        let moved = (*sh.auto_floor.borrow() - floor).abs() > 1e-9
            || (*sh.auto_ceil.borrow() - ceil).abs() > 1e-9;
        *sh.auto_floor.borrow_mut() = floor;
        *sh.auto_ceil.borrow_mut() = ceil;
        *sh.ceil_age.borrow_mut() = age;
        moved
    }

    /// Test accessor for the current auto scale (floor, ceil).
    #[cfg(test)]
    pub fn auto_scale(&self) -> (f64, f64) {
        (*self.auto_floor.borrow(), *self.auto_ceil.borrow())
    }
}

fn enforce_min_span(floor: &mut f64, ceil: &mut f64, min_span: f64) {
    let span = *ceil - *floor;
    if span >= min_span {
        return;
    }
    let mid = (*floor + *ceil) / 2.0;
    *floor = mid - min_span / 2.0;
    *ceil = mid + min_span / 2.0;
}

fn canvas_2d(id: &str, h: u32) -> Option<(web_sys::CanvasRenderingContext2d, u32)> {
    let el: web_sys::HtmlCanvasElement = web_sys::window()?
        .document()?
        .get_element_by_id(id)?
        .dyn_into::<web_sys::HtmlCanvasElement>()
        .ok()?;
    let w = el.client_width().max(1) as u32;
    if el.width() != w {
        el.set_width(w);
    }
    if el.height() != h {
        el.set_height(h);
    }
    let ctx = el
        .get_context("2d")
        .ok()??
        .dyn_into::<web_sys::CanvasRenderingContext2d>()
        .ok()?;
    Some((ctx, w))
}

/// Draw the panadapter (latest frame) and waterfall (history), then overlay
/// each active virtual-receiver passband (one per slot) on top of both.
fn draw_all(sh: &Shared) {
    // Auto mode: the live follower's scale. Manual: the user's inputs.
    let (floor, ceil) = if *sh.floor_auto.borrow() {
        (*sh.auto_floor.borrow(), *sh.auto_ceil.borrow())
    } else {
        (*sh.floor.borrow(), *sh.ceil.borrow())
    };
    let center_hz = *sh.spectrum_center_hz.borrow();
    let span_hz = *sh.spectrum_span_hz.borrow();
    let folded_base_hz = *sh.transverter_offset_hz.borrow();
    // EP4 (raw wideband) has no NCO and is drawn folded (0 MHz on the far left);
    // an EP6 slot is a complex baseband centred on its NCO. This flag drives
    // both the axis layout (canvas) and whether the per-receiver passbands are
    // meaningful here (they are positioned in the DDC'd baseband, so only the
    // EP6 axis).
    let folded = sh.spectrum_source.borrow().is_none();
    // Per-slot virtual receivers currently active (offset, mode, bw) —
    // each shades its own passband on the currently-displayed source.
    // (Mode → tint key via `vrx_mode_str_sideband`: LSB blue, USB/FT8 green,
    // AM amber — a symmetric band about the tune.) On EP4 there is no DDC'd
    // baseband to place them against, so no overlays.
    let shown = *sh.spectrum_source.borrow();
    let vrx_band: Option<(i32, String, u32, &str)> = shown.and_then(|slot| {
        let vrx = sh.vrx.borrow();
        let v = vrx.get(&slot)?;
        let label = sh.live_vfo(slot).letter();
        Some((v.offset_hz, vrx_mode_str_sideband(v), v.bw_hz, label))
    });
    // The parked VFO, with the same mode / BW as the live one.
    let parked_band: Option<(i32, &str)> = shown.and_then(|slot| {
        let off = sh.parked.borrow().get(&slot).copied()?;
        Some((off, sh.live_vfo(slot).other().letter()))
    });
    // Other users' receivers on the displayed slot, drawn dimmed.
    let other_bands: Vec<(i32, String, u32)> = match (folded, shown) {
        (false, Some(slot)) => sh
            .other_vrx
            .borrow()
            .get(&slot)
            .map(|vs| {
                vs.iter()
                    .map(|v| (v.offset_hz, vrx_mode_str_sideband(v), v.bw_hz))
                    .collect()
            })
            .unwrap_or_default(),
        _ => Vec::new(),
    };

    // Auto-decoder passbands: only for the *displayed* slot, and only when it
    // has auto-decode enabled (a non-empty monitor list). Each entry shades a
    // one-sided USB strip (carrier → carrier + bw) covering the decoder's
    // channel-select passband, so the user sees what the headless decoders are
    // listening to on the spectrum / waterfall. The digital modes all share the
    // 3 000 Hz channel-select bandwidth, so `(freq, 3000)` is a faithful band.
    const AUTO_BW_HZ: u32 = 3_000;
    let auto_bands: Vec<(u32, u32)> = {
        let src = *sh.spectrum_source.borrow();
        src.and_then(|slot| {
            sh.auto_monitors.borrow().get(&slot).map(|v| {
                v.iter()
                    .map(|m| (m.freq_hz, AUTO_BW_HZ))
                    .collect::<Vec<_>>()
            })
        })
        .unwrap_or_default()
    };

    // Skimmers: coverage of the displayed slot, and a label per spot. On
    // the folded EP4 view (absolute 0…span) every slot's spots are shown.
    let skim_cover: Vec<hl2_common::SkimRange> = shown
        .and_then(|slot| sh.skimmers.borrow().get(&slot).cloned())
        .unwrap_or_default();
    let skim_labels: Vec<canvas::SkimLabel> = sh
        .skim_spots
        .borrow()
        .iter()
        .filter(|(slot, _)| folded || Some(**slot) == shown)
        .flat_map(|(_, v)| v.iter())
        .map(|s| canvas::SkimLabel {
            freq_hz: s.freq_hz,
            text: s.callsign.clone().unwrap_or_else(|| {
                // No call yet: the last few characters it read.
                let t: Vec<char> = s.text.chars().collect();
                t[t.len().saturating_sub(8)..].iter().collect()
            }),
            active: s.active,
            kind: s.mode.kind(),
        })
        .collect();

    if let Some((pan, w)) = canvas_2d("panadapter", 250) {
        let mags = sh.latest.borrow().clone();
        canvas::draw_panadapter(
            &pan,
            &mags,
            floor,
            ceil,
            w as usize,
            250,
            center_hz,
            span_hz,
            folded,
            folded_base_hz,
        );
        if !skim_cover.is_empty() {
            canvas::draw_skim_coverage(&pan, &skim_cover, w as usize, 250, center_hz, span_hz);
        }
        for (offset, sb, bw) in &other_bands {
            canvas::draw_other_passband(
                &pan, sb, *bw, w as usize, 250, center_hz, span_hz, *offset,
            );
        }
        if let Some((offset, sb, bw, label)) = &vrx_band {
            if let Some((off, label)) = parked_band.filter(|(o, _)| o != offset) {
                canvas::draw_parked_passband(
                    &pan, sb, *bw, w as usize, 250, center_hz, span_hz, off, label,
                );
            }
            canvas::draw_vrx_passband(
                &pan, sb, *bw, w as usize, 250, center_hz, span_hz, *offset, label,
            );
        }
        if !auto_bands.is_empty() {
            canvas::draw_auto_passbands(&pan, &auto_bands, w as usize, 250, center_hz, span_hz);
        }
        if !skim_labels.is_empty() {
            canvas::draw_skim_spots(
                &pan,
                &skim_labels,
                w as usize,
                250,
                center_hz,
                span_hz,
                folded,
                folded_base_hz,
            );
        }
    }

    if let Some((wf, w)) = canvas_2d("waterfall", 256) {
        let history = sh.history.borrow().clone();
        canvas::paint_waterfall(
            &wf,
            &history,
            floor,
            ceil,
            w as usize,
            256,
            center_hz,
            span_hz,
            folded,
            folded_base_hz,
        );
        for (offset, sb, bw) in &other_bands {
            canvas::draw_other_passband(&wf, sb, *bw, w as usize, 256, center_hz, span_hz, *offset);
        }
        if let Some((offset, sb, bw, label)) = &vrx_band {
            if let Some((off, label)) = parked_band.filter(|(o, _)| o != offset) {
                canvas::draw_parked_passband(
                    &wf, sb, *bw, w as usize, 256, center_hz, span_hz, off, label,
                );
            }
            canvas::draw_vrx_passband(
                &wf, sb, *bw, w as usize, 256, center_hz, span_hz, *offset, label,
            );
        }
        if !auto_bands.is_empty() {
            canvas::draw_auto_passbands(&wf, &auto_bands, w as usize, 256, center_hz, span_hz);
        }
    }
}

fn vrx_mode_str_sideband(v: &hl2_common::VrxState) -> String {
    match v.mode {
        hl2_common::VrxMode::Lsb => "lsb".to_string(),
        hl2_common::VrxMode::Am => "am".to_string(),
        // FM and NFM (narrow) are both symmetric-about-carrier (both sidebands
        // pass); the canvas treats them like AM for band placement, with their
        // own colour (`"fm"` key).
        hl2_common::VrxMode::Fm | hl2_common::VrxMode::FmNarrow | hl2_common::VrxMode::AprsFm => {
            "fm".to_string()
        }
        _ => "usb".to_string(),
    }
}

/// Uppercase label for a receiver's mode, for the decode-log `Mode` column.
fn vrx_mode_label(m: &hl2_common::VrxMode) -> String {
    match m {
        hl2_common::VrxMode::Ft8 => "FT8".to_string(),
        hl2_common::VrxMode::Js8 => "JS8".to_string(),
        hl2_common::VrxMode::Ft4 => "FT4".to_string(),
        hl2_common::VrxMode::Wspr => "WSPR".to_string(),
        hl2_common::VrxMode::Fst4 => "FST4".to_string(),
        hl2_common::VrxMode::Q65 => "Q65".to_string(),
        hl2_common::VrxMode::Jtty => "JTTY".to_string(),
        hl2_common::VrxMode::Vara => "VARA".to_string(),
        hl2_common::VrxMode::AprsHf => "APRS HF".to_string(),
        hl2_common::VrxMode::AprsFm => "APRS FM".to_string(),
        hl2_common::VrxMode::Rade => "RADE".to_string(),
        hl2_common::VrxMode::Am => "AM".to_string(),
        hl2_common::VrxMode::Fm => "FM".to_string(),
        hl2_common::VrxMode::FmNarrow => "NFM".to_string(),
        hl2_common::VrxMode::Usb => "USB".to_string(),
        hl2_common::VrxMode::Lsb => "LSB".to_string(),
    }
}

/// `(slot, "RXn")` filter options.
fn rx_options(slots: &[u8]) -> Vec<(u8, String)> {
    slots.iter().map(|n| (*n, format!("RX{n}"))).collect()
}

/// A filter dropdown for the decode log and skimmer headers: `all` (= `None`)
/// followed by `options`.
fn log_filter_select<T: Copy + PartialEq + 'static>(
    all: &'static str,
    options: Vec<(T, String)>,
    current: Option<T>,
    on_pick: Callback<Option<T>>,
) -> Html {
    let values: Vec<T> = options.iter().map(|(v, _)| *v).collect();
    let onchange = Callback::from(move |e: web_sys::Event| {
        if let Some(sel) = e.target_dyn_into::<web_sys::HtmlSelectElement>() {
            let i = sel.value().parse::<usize>().ok();
            on_pick.emit(i.and_then(|i| values.get(i).copied()));
        }
    });
    html! {
        <select class="log-filter" title={all} {onchange}>
            <option value="" selected={current.is_none()}>{all}</option>
            {for options.iter().enumerate().map(|(i, (v, label))| html! {
                <option key={label.clone()} value={i.to_string()} selected={current == Some(*v)}>{label}</option>
            })}
        </select>
    }
}

/// Set a rendered `<select>`'s value on the live DOM element (no-op if it
/// isn't mounted or already shows `want`). See the `use_effect` in [`app`]
/// for why selects aren't driven through `value=` / `selected=`.
fn sync_select(node: &NodeRef, want: &str) {
    if let Some(sel) = node.cast::<HtmlSelectElement>() {
        if sel.value() != want {
            sel.set_value(want);
        }
    }
}

#[function_component(App)]
pub fn app() -> Html {
    let sh = use_state(|| Shared::new());
    let sh = (*sh).clone();
    let force = use_force_update();
    *sh.force.borrow_mut() = Some(force.clone());

    // <select>s are synced imperatively after every render. Yew's `value=`
    // is applied before the <option>s exist, and browsers ignore `selected`
    // changes once the user has touched a select, so neither reliably shows
    // the current state. New selects: add a node ref + a `sync_select` line.
    let speed_sel = use_node_ref();
    let mode_sel = use_node_ref();
    {
        let speed_sel = speed_sel.clone();
        let mode_sel = mode_sel.clone();
        let sh = sh.clone();
        use_effect(move || {
            sync_select(&speed_sel, &sh.shown_speed_hz().to_string());
            let slot = *sh.vrx_slot.borrow();
            sync_select(&mode_sel, sh.cfg_for(slot).mode.as_str());
        });
    }

    // Focus the settings dialog when it opens so Esc closes it.
    let dialog_ref = use_node_ref();
    {
        let dialog_ref = dialog_ref.clone();
        let open = *sh.settings_open.borrow();
        use_effect_with(open, move |open| {
            if *open {
                if let Some(el) = dialog_ref.cast::<web_sys::HtmlElement>() {
                    let _ = el.focus();
                }
            }
        });
    }

    {
        let sh = sh.clone();
        use_effect_with((), move |_| {
            *sh.client.borrow_mut() = match Shared::connect(&sh) {
                Ok(client) => Some(client),
                Err(_) => None,
            }
        });
    }

    let status = sh.status.borrow().clone();
    let started = *sh.started.borrow();
    let freq = sh.freq_for();
    let devices = sh.devices.borrow().clone();
    let active_device = sh.active_device.borrow().clone();
    let online = status.contains("connected") || status.contains("reconnected");
    let status_class = "status".to_string()
        + if online {
            " ok"
        } else if status.to_lowercase().contains("failed") || status.contains("error") {
            " err"
        } else {
            " warn"
        };
    let offline_class = if online { "" } else { " offline" };
    // One Rc handle per site that needs to capture an `Rc<Shared>` inside a
    // `Callback` (Yew's `Callback` must own the value it moves). The names are
    // positional to keep the diffs honest when rows are reordered.
    let sh2 = sh.clone();
    let sh7 = sh.clone();
    let sh8 = sh.clone();
    let sh10 = sh.clone();
    let sh13 = sh.clone();
    let sh14 = sh.clone();
    let sh15 = sh.clone();
    let sh16 = sh.clone();
    let sh17 = sh.clone();
    let sh18 = sh.clone();
    let sh_gear = sh.clone();
    let sh19 = sh.clone();
    let sh21 = sh.clone();
    let sh29 = sh.clone();

    let floor_auto = *sh.floor_auto.borrow();
    let scale_floor_display = if floor_auto {
        *sh.auto_floor.borrow()
    } else {
        *sh.floor.borrow()
    };
    let scale_ceil_display = if floor_auto {
        *sh.auto_ceil.borrow()
    } else {
        *sh.ceil.borrow()
    };

    // Auto decode (headless digital decoders + skimmers on the *displayed* slot):
    // on/off state + compact mode-only readout with per-mode frequency tooltips.
    let auto_slot: Option<u8> = *sh.spectrum_source.borrow();
    let auto_on: bool = auto_slot.is_some_and(|s| sh.auto_on(s));
    let empty = yew::virtual_dom::VNode::VList(std::rc::Rc::new(yew::virtual_dom::VList::new()));
    let auto_row: Html = if let Some(slot) = auto_slot {
        // Group active monitors by mode so the bar shows compact mode names
        // (e.g. `FT8 · JS8 · FT4 · WSPR · CW · RTTY`) with hover tooltips listing the
        // exact frequency/range(s) for each mode.
        let mut mode_chips: Vec<(&'static str, Vec<String>)> = Vec::new();
        if let Some(v) = sh.auto_monitors.borrow().get(&slot) {
            for m in v {
                let name = match m.mode {
                    hl2_common::VrxMode::Ft8 => "FT8",
                    hl2_common::VrxMode::Js8 => "JS8",
                    hl2_common::VrxMode::Ft4 => "FT4",
                    hl2_common::VrxMode::Wspr => "WSPR",
                    hl2_common::VrxMode::Fst4 => "FST4",
                    hl2_common::VrxMode::Q65 => "Q65",
                    hl2_common::VrxMode::Jtty => "JTTY",
                    hl2_common::VrxMode::Vara => "VARA",
                    hl2_common::VrxMode::AprsHf => "APRS HF",
                    hl2_common::VrxMode::AprsFm => "APRS FM",
                    _ => "MODE",
                };
                let freq = format!("{} MHz", fmt_freq(m.freq_hz));
                if let Some((_, freqs)) = mode_chips.iter_mut().find(|(n, _)| *n == name) {
                    freqs.push(freq);
                } else {
                    mode_chips.push((name, vec![freq]));
                }
            }
        }
        if let Some(ranges) = sh.skimmers.borrow().get(&slot) {
            for kind in hl2_common::SkimKind::ALL {
                let freqs: Vec<String> = ranges
                    .iter()
                    .filter(|r| r.kind == kind)
                    .map(|r| {
                        format!(
                            "{:.3}–{:.3} MHz",
                            r.lo_hz as f64 / 1e6,
                            r.hi_hz as f64 / 1e6
                        )
                    })
                    .collect();
                if !freqs.is_empty() {
                    mode_chips.push((kind.label(), freqs));
                }
            }
        }
        let chip_count = mode_chips.len();
        let sh_ad = sh.clone();
        html! {
            <label class="autobox">
                <input
                    type="checkbox"
                    checked={auto_on}
                    title={"Run headless digital decoders on every known band frequency in this slot's window, and skim it for CW, RTTY and PSK. They pin the NCO, so the frequency control switches to the VFO while on. Hover a mode name for its frequency."}
                    onchange={Callback::from(move |e: web_sys::Event| {
                        if let Some(dom) = e.target() {
                            if let Ok(cx) = dom.dyn_into::<HtmlInputElement>() {
                                let on = cx.checked();
                                if *sh_ad.started.borrow() {
                                    // Off → back to the NCO. On → forget an
                                    // earlier NCO choice, so the control
                                    // switches to the VFO once the server
                                    // reports decoders running.
                                    *sh_ad.tune_note.borrow_mut() = None;
                                    if !on {
                                        sh_ad.tune_nco.borrow_mut().insert(slot, true);
                                    } else if sh_ad.nco_mode(slot) {
                                        sh_ad.tune_nco.borrow_mut().remove(&slot);
                                    }
                                    Shared::send_auto_decode(&sh_ad, slot, on);
                                }
                            }
                        }
                        sh_ad.notify();
                    })}
                />
                {"Auto decode"}
                {if auto_on && chip_count > 0 {
                    html! {
                        <>
                            {" ("}
                            {for mode_chips.into_iter().enumerate().map(|(i, (name, freqs))| {
                                let tip = format!("{name}: {}", freqs.join(", "));
                                html! {
                                    <>
                                        {if i > 0 { " · " } else { "" }}
                                        <span title={tip}>{name}</span>
                                    </>
                                }
                            })}
                            {")"}
                        </>
                    }
                } else {
                    html! {}
                }}
            </label>
        }
    } else {
        empty
    };

    let vrx_slot: u8 = *sh13.vrx_slot.borrow();
    let vrx_on: bool = sh13.vrx.borrow().contains_key(&vrx_slot);
    // Mute state: `vrx_cfg` is the *user's intent* for this slot and is the
    // single source of truth (reconcile_vrx compares against it). We read the
    // button state from it, not from the server-echoed `vrx` map — the two
    // converge via `reconcile_vrx` after every state change.
    let vrx_muted_cur: bool = sh13.cfg_for(vrx_slot).muted;
    // The decode tables show while *any* slot demodulates the mode —
    // including headless auto-decode monitors (which carry no `VrxState`
    // of their own and don't appear in `vrx`).
    let auto_modes: Vec<hl2_common::VrxMode> = sh13
        .auto_monitors
        .borrow()
        .values()
        .flatten()
        .map(|m| m.mode)
        .collect();
    // The single decode-log table shows while *any* slot is demodulating a
    // digital mode (FT8 / FT4 / JS8) — including headless auto-decode
    // monitors. Which mode produced a given row is read from that row's
    // `vrx` snapshot, so no per-mode gate is needed here.
    let is_digital = |m: hl2_common::VrxMode| {
        matches!(
            m,
            hl2_common::VrxMode::Ft8
                | hl2_common::VrxMode::Js8
                | hl2_common::VrxMode::Ft4
                | hl2_common::VrxMode::Wspr
                | hl2_common::VrxMode::Fst4
                | hl2_common::VrxMode::Q65
                | hl2_common::VrxMode::Jtty
                | hl2_common::VrxMode::Vara
                | hl2_common::VrxMode::AprsHf
                | hl2_common::VrxMode::AprsFm
                | hl2_common::VrxMode::Rade
        )
    };
    let digital_on: bool = sh13.vrx.borrow().values().any(|v| is_digital(v.mode))
        || auto_modes.iter().copied().any(is_digital);
    // Per-slot editor seed: read from `vrx_cfg` (or seed from the server's
    // live `VrxState` if the operator has already spawned this slot), so
    // the panel shows the remembered settings for *this* tab. `cfg_for`
    // inserts a default on first access, so the `.clone()` is always
    // `Some` after.
    let vrx_bw_cur: u32 = sh15.cfg_for(vrx_slot).bw_hz;
    let vrx_gain_cur: f32 = sh16.cfg_for(vrx_slot).gain_db;
    let vrx_play_gain_cur: f32 = *sh17.vrx_play_gain.borrow();
    let log_filter = *sh17.log_filter.borrow();
    let log_mode = *sh17.log_mode.borrow();
    let log_empty = sh17.decode_log.borrow().is_empty();
    // The rows that pass the filters, latest activity first.
    let decode_log: Vec<hl2_common::DecodeRow> = {
        let log = sh17.decode_log.borrow();
        log.iter()
            .rev()
            .filter(|r| log_filter.is_none_or(|f| r.vrx.slot == f))
            .filter(|r| log_mode.is_none_or(|m| r.vrx.mode == m))
            .take(DECODE_LOG_CAP)
            .cloned()
            .collect()
    };

    // S-meter / SWR gauge value for the targeted slot. The live level is
    // from `vrx_levels[slot]` (dB FS, pre-AGC); the noise floor is the
    // self-calibrating per-slot estimate (see `track_floors`). No receiver
    // on the slot → 0 % (bar parked at its bottom).
    let level_dbfs: Option<f64> = sh17.vrx_levels.borrow().get(&vrx_slot).copied();
    let floor_db: f64 = sh17
        .vrx_floor_db
        .borrow()
        .get(&vrx_slot)
        .copied()
        .unwrap_or(0.0);
    let gauge_val: f64 = level_dbfs.map(|l| smeter_pos(l, floor_db)).unwrap_or(0.0);
    // Mute/Unmute label for the targeted slot (drives the toggle button text).
    let mute_label: String = if vrx_muted_cur {
        "Mute".to_string()
    } else {
        "Unmute".to_string()
    };

    // The decode-log table; rendered while *any* slot demodulates a digital
    // mode (FT8 / FT4 / JS8) — the newest-first list of decoded messages
    // pushed by the server across all modes. Each row is stamped with the RX
    // slot (from the decode's `vrx` snapshot) that demodulated it and the
    // mode of that receiver, so the single table mixes FT8 / FT4 / JS8 rows.
    let decode_log_html: Html = if digital_on {
        let rows: Html = decode_log
            .iter()
            .map(|m| {
                html! {
                    <tr>
                        <td class="ft8-rx">{format!("RX{}", m.vrx.slot)}</td>
                        <td>{vrx_mode_label(&m.vrx.mode)}</td>
                        <td>{format!("{:.1}", m.freq_hz)}</td>
                        <td>{format!("{:+.2}", m.dt_sec)}</td>
                        <td>{format!("{:.1}", m.snr_db)}</td>
                        <td>{m.slot_ms.to_string()}</td>
                        <td class="ft8-text">{m.text.as_str()}</td>
                    </tr>
                }
            })
            .collect();
        // Every slot decoding now or with rows left, plus the one filtered on.
        let mut log_slots: Vec<u8> = sh17
            .decode_log
            .borrow()
            .iter()
            .map(|r| r.vrx.slot)
            .chain(
                sh17.vrx
                    .borrow()
                    .iter()
                    .filter(|(_, v)| is_digital(v.mode))
                    .map(|(slot, _)| *slot),
            )
            .chain(sh17.auto_monitors.borrow().keys().copied())
            .chain(log_filter)
            .collect();
        log_slots.sort_unstable();
        log_slots.dedup();
        let sh_f = sh.clone();
        let on_filter = Callback::from(move |f| {
            *sh_f.log_filter.borrow_mut() = f;
            sh_f.notify();
        });
        let sh_m = sh.clone();
        let on_mode = Callback::from(move |m| {
            *sh_m.log_mode.borrow_mut() = m;
            sh_m.notify();
        });
        html! {
            <div class="ft8-log">
                <h4>
                    {"Decode Log"}
                    {log_filter_select("All RX", rx_options(&log_slots), log_filter, on_filter)}
                    {log_filter_select(
                        "All modes",
                        LOG_MODES.iter().map(|m| (*m, vrx_mode_label(m))).collect(),
                        log_mode,
                        on_mode,
                    )}
                </h4>
                <div class="log-scroll">
                {if decode_log.is_empty() {
                    html! {
                        <p class="muted">
                            {if log_empty { "Waiting for a decoded message…" } else { "No decodes match the filter." }}
                        </p>
                    }
                } else {
                    html! {
                        <table class="ft8-table">
                            <thead>
                                <tr>
                                    <th>{"Rx"}</th>
                                    <th>{"Mode"}</th>
                                    <th>{"Freq (Hz)"}</th>
                                    <th>{"Δt (s)"}</th>
                                    <th>{"SNR dB"}</th>
                                    <th>{"Slot (ms)"}</th>
                                    <th>{"Text"}</th>
                                </tr>
                            </thead>
                            <tbody>
                                {rows}
                            </tbody>
                        </table>
                    }
                }}
                </div>
            </div>
        }
    } else {
        Html::default()
    };

    // Skimmer table: shown while any slot is skimming, or while recently
    // heard stations are still listed. Live rows first, each group sorted by
    // slot then frequency.
    let skim_filter = *sh17.skim_filter.borrow();
    let skim_kind = *sh17.skim_kind.borrow();
    let skim_slots: Vec<u8> = sh17.skimmers.borrow().keys().copied().collect();
    let skim_rows: Vec<SkimHeard> = {
        let mut v: Vec<SkimHeard> = sh17
            .skim_heard
            .borrow()
            .iter()
            .filter(|h| skim_filter.is_none_or(|f| h.spot.slot == f))
            .filter(|h| skim_kind.is_none_or(|k| h.spot.mode.kind() == k))
            .cloned()
            .collect();
        // Stations on the air now first, then the finished ones.
        v.sort_by_key(|h| (!h.live, h.spot.slot, h.spot.freq_hz));
        v
    };
    let skim_any = !skim_slots.is_empty() || !sh17.skim_heard.borrow().is_empty();
    let skim_html: Html = if skim_any {
        let now = now_ms();
        let rows: Html = skim_rows
            .iter()
            .map(|h| {
                let s = &h.spot;
                let age = if h.live {
                    "live".to_string()
                } else {
                    let secs = ((now - h.last_seen_ms) / 1000.0).max(0.0) as u64;
                    if secs < 60 { format!("{secs}s") } else { format!("{}m", secs / 60) }
                };
                let class = match (h.live, s.active) {
                    (true, true) => "skim-row skim-keying",
                    (true, false) => "skim-row",
                    _ => "skim-row skim-gone",
                };
                html! {
                    <tr class={class}>
                        <td class="ft8-rx">{format!("RX{}", s.slot)}</td>
                        <td>{format!("{:.2}", s.freq_hz as f64 / 1000.0)}</td>
                        <td class={skim_kind_class(s.mode.kind())}>{s.mode.label()}</td>
                        <td class="skim-call">{s.callsign.clone().unwrap_or_default()}</td>
                        <td class={if h.spotted { "skim-conf skim-spotted" } else { "skim-conf" }}
                            title={if h.spotted { "Confident enough to spot" } else { "Not yet confident enough to spot" }}>
                            {if s.callsign.is_some() { s.confidence.to_string() } else { String::new() }}
                        </td>
                        <td>{if s.wpm > 0 { s.wpm.to_string() } else { String::new() }}</td>
                        <td>{s.snr_db.to_string()}</td>
                        <td>{age}</td>
                        <td class="ft8-text skim-text" title={s.text.clone()}><span>{s.text.as_str()}</span></td>
                    </tr>
                }
            })
            .collect();
        let sh_f = sh.clone();
        let on_filter = Callback::from(move |f| {
            *sh_f.skim_filter.borrow_mut() = f;
            sh_f.notify();
        });
        let sh_k = sh.clone();
        let on_kind = Callback::from(move |k| {
            *sh_k.skim_kind.borrow_mut() = k;
            sh_k.notify();
        });
        let mut filter_slots: Vec<u8> = skim_slots.clone();
        filter_slots.extend(sh17.skim_heard.borrow().iter().map(|h| h.spot.slot));
        filter_slots.extend(skim_filter);
        filter_slots.sort_unstable();
        filter_slots.dedup();
        html! {
            <div class="ft8-log skim-log">
                <h4>
                    {"Skimmer"}
                    {log_filter_select("All RX", rx_options(&filter_slots), skim_filter, on_filter)}
                    {log_filter_select(
                        "All modes",
                        hl2_common::SkimKind::ALL.iter().map(|k| (*k, k.label().to_string())).collect(),
                        skim_kind,
                        on_kind,
                    )}
                </h4>
                <div class="log-scroll">
                {if skim_rows.is_empty() {
                    html! { <p class="muted">{"Listening…"}</p> }
                } else {
                    html! {
                        <table class="ft8-table skim-table">
                            <thead>
                                <tr>
                                    <th>{"Rx"}</th>
                                    <th>{"Freq (kHz)"}</th>
                                    <th>{"Mode"}</th>
                                    <th>{"Call"}</th>
                                    <th title="Callsign confidence, 0–100; ✓ = confident enough to spot">{"Conf"}</th>
                                    <th>{"WPM"}</th>
                                    <th>{"SNR dB"}</th>
                                    <th>{"Heard"}</th>
                                    <th>{"Text"}</th>
                                </tr>
                            </thead>
                            <tbody>{rows}</tbody>
                        </table>
                    }
                }}
                </div>
            </div>
        }
    } else {
        Html::default()
    };

    let clips = sh10
        .adc_overload_events
        .borrow()
        .wrapping_sub(*sh10.clip_base.borrow());
    let sh_clip = sh.clone();
    let temperature_c = *sh10.temperature_c.borrow();

    // The EP4 (raw wideband) source tab — added after the last RX tab.
    let ep4_active = sh.spectrum_source.borrow().is_none();
    let sh_ep4 = sh.clone();
    let ep4_tab: Html = {
        let active = ep4_active;
        let shc = sh_ep4;
        html! {
            <li class="nav-item">
                <a class={if active { "nav-link active" } else { "nav-link" }}
                   aria-current={if active { Some("page") } else { None }}
                   href="#"
                    title="EP4 — raw wideband (76.8 MSps); no NCO, so the frequency readout is disabled"
                     onclick={Callback::from(move |_| {
                         *shc.spectrum_source.borrow_mut() = None;
                         *shc.vrx_slot.borrow_mut() = 1;
                         // EP4 is not a receiver, but it re-activates RX1
                         // as the "active tab" — reconcile so RX1 re-spawns
                         // per the auto-lifecycle model and the (former)
                         // active tab is kept or torn down accordingly.
                         shc.reconcile_vrx();
                         Shared::send_spectrum_source(&shc, None);
                         shc.notify();
                     })}>
                     {"EP4"}
                </a>
            </li>
        }
    };

    html! {
            <div class={format!("app{offline_class}")}>
                {if *sh.settings_open.borrow() {
                    radio_settings(sh.clone(), speed_sel.clone(), dialog_ref.clone())
                } else {
                    Html::default()
                }}
                <div class="headrow">
                    <h1>{"Hermes Lite 2"}
                        <span id="notifications">
                            <span id="audio_at"></span>
                            <span class={status_class}>
                                {format!("{} {}", if online { "●" } else { "○" }, status)}
                            </span>
                        </span>
                    </h1>
                </div>

                <div class="devrow">
                    {if devices.is_empty() {
                        html! { <span class="dev muted-dev">{"no radios discovered"}</span> }
                    } else {
                        devices.iter().map(|d| {
                            let ip = dev_ip(d);
                            let display = ip.clone();
                            let in_service = d.in_service;
                            html! {
                                <button
                                    class={if active_device.as_deref() == Some(&ip) { "dev active" } else { "dev" }}
                                    disabled={!online}
                                    title={if in_service { "In use by this server" } else { "Idle (discovered)" }}
                                    onclick={Callback::from({
                                        let shc = sh.clone();
                                        let ip = ip.clone();
                                        move |_| {
                                            Shared::select_radio(&shc, ip.clone());
                                        }
                                    })}
                                >
                                    <span class="dev-ip">{display}</span>
                                    <span class="dev-meta">
                                        {format!("{} RX · {}", d.rx_count, if d.sample_16bit {"16-bit"} else {"12-bit"})}
                                        {if in_service { html! { <span class="dev-inuse" title="In use by this server">{"in use"}</span> } } else { html! { <span></span> } }}
                                    </span>
                                </button>
                            }
                        }).collect::<Html>()
                    }}
                </div>

                <ul class="nav nav-tabs">
                      {(1..=sh.rx_tabs()).map(|n| {
                          let active = *sh21.spectrum_source.borrow() == Some(n);
                          let shc = sh.clone();
                          html! {
                              <li class="nav-item">
                                  <a class={if active { "nav-link active" } else { "nav-link" }}
                                     aria-current={if active { Some("page") } else { None }}
                                     href="#"
                                     onclick={Callback::from(move |_| {
                                         let src = Some(n);
                                         *shc.spectrum_source.borrow_mut() = src;
                                         *shc.vrx_slot.borrow_mut() = n;
                                         // The panel re-renders from
                                         // `vrx_cfg` (seeded from server state
                                         // on first access). Reconcile the
                                         // server to the new auto-lifecycle
                                         // state (the just-activated tab now
                                         // owns "active").
                                         shc.reconcile_vrx();
                                         Shared::send_spectrum_source(&shc, src);
                                         shc.notify();
                                     })}>
                                      {format!("RX{n} ")}
                                      {if sh21.other_vrx.borrow().get(&n).is_some_and(|v| !v.is_empty()) {
                                          html! { <span class="rx-shared" title="Other users are listening on this RX: its center frequency only moves if they all stay in range">{"shared"}</span> }
                                      } else { html! {} }}
                                  </a>
                              </li>
                          }
                      }).collect::<Html>()}
                    {ep4_tab.clone()}
                    <li class="ms-auto">
                    <div class="form-check form-switch">
                    <div class="d-flex">
        { "off" }
        <div class="form-switch ms-2">
            <input type="checkbox" class="form-check-input" id="site_state"
                checked={started}
                onchange={Callback::from(move |e: web_sys::Event| {
                    if let Some(dom) = e.target() {
                        if let Ok(cx) = dom.dyn_into::<HtmlInputElement>() {
                             let on = cx.checked();
                             if let Some(c) = sh2.client.borrow().as_ref() {
                                 let msg = if on {
                                     sh2.start_msg()
                                 } else {
                                     r#"{"id":3,"cmd":"stop"}"#.to_string()
                                 };
                                 let _ = c.send_text(&msg);
                             }
                              *sh2.started.borrow_mut() = on;
                              *sh2.started_local.borrow_mut() = on;
                              sh2.notify();
                         }
                     }
                 })} />
        </div>
        <label for="site_state" class="form-check-label">{ "on" }</label>
        <button type="button" class="gear-btn ms-3" title="Radio settings"
            aria-label="Radio settings"
            onclick={Callback::from(move |_| {
                let open = !*sh_gear.settings_open.borrow();
                *sh_gear.settings_open.borrow_mut() = open;
                sh_gear.notify();
            })}>
            {"⚙"}
        </button>
    </div>
                    </div>

                    </li>
                </ul>

                  <div class="controls-grid">
                      <div class="col-left">
                           <div class="tune-row">
                               {freq_stepper(sh.clone(), freq, started, auto_slot.is_none())}
                               {vfo_toggle(&sh, auto_slot, started)}
                           </div>
                           {vfo_info(&sh, auto_slot, started)}
                      </div>

                           // EP4 has no virtual receiver / audio, so the
                           // mode / BW / gain / volume controls don't apply and
                           // are disabled for this tab (they still work on the
                           // RX tabs).
                           <div class={if ep4_active { "cfg-row cfg-disabled" } else { "cfg-row" }}>
                      <div class="cfg-block">
                          <select
                              ref={mode_sel.clone()}
                              class="cfg-select"
                               onchange={Callback::from(move |e: web_sys::Event| {
                                  if let Some(dom) = e.target() {
                                      if let Ok(sel) = dom.dyn_into::<HtmlSelectElement>() {
                                          let v = sel.value().to_lowercase();
                                          let choice = VrxModeChoice::parse(&v);
                                          let slot = *sh14.vrx_slot.borrow();
                                          { let mut cfg = sh14.vrx_cfg.borrow_mut(); if let Some(c) = cfg.get_mut(&slot) {
                                              c.mode = choice;
                                              // FM (15 kHz) and NFM (5 kHz) are
                                              // the *same* demodulator and are
                                              // distinguished ONLY by their
                                              // channel-select bandwidth. So
                                              // whenever the operator selects
                                              // either FM mode we seed the BW to
                                              // that mode's default — this is
                                              // what makes "NFM" narrower than
                                              // "FM", and it covers USB→FM,
                                              // FM→NFM, and NFM→FM alike. Non-FM
                                              // mode switches leave the operator's
                                              // BW untouched (least surprising).
                                              if matches!(choice, VrxModeChoice::Fm | VrxModeChoice::FmNarrow) {
                                                  c.bw_hz = choice.default_bw_hz();
                                              }
                                          } }
                                          if sh14.vrx.borrow().contains_key(&slot) {
                                              let c = sh14.cfg_for(slot);
                                              sh14.audio.reset();
                                              Shared::send_vrx(&sh14, choice.as_str(), c.bw_hz, c.gain_db);
                                          }
                                          sh14.notify();
                                      }
                                  }
                              })}>
                               <option value="usb">{"USB"}</option>
                               <option value="lsb">{"LSB"}</option>
                               <option value="am">{"AM"}</option>
                               <option value="fm">{"FM"}</option>
                               <option value="nfm">{"NFM"}</option>
                               <option value="ft8">{"FT8"}</option>
                              <option value="js8">{"JS8"}</option>
                              <option value="ft4">{"FT4"}</option>
                              <option value="wspr">{"WSPR"}</option>
                              <option value="fst4">{"FST4"}</option>
                              <option value="q65">{"Q65"}</option>
                              <option value="jtty">{"JTTY"}</option>
                              <option value="vara">{"VARA"}</option>
                              <option value="aprshf">{"APRS HF"}</option>
                              <option value="aprsfm">{"APRS FM"}</option>
                              <option value="rade">{"RADE"}</option>
                          </select>
                     </div>
                     <div class="cfg-block">
                          <span class="cfg-label">{"BW Hz"}</span>
                          <input type="number" min="300" max="20000" step="100" class="cfg-number"
                              value={vrx_bw_cur.to_string()} oninput={Callback::from(move |e: web_sys::InputEvent| {
                                  if let Some(inp) = e.target_dyn_into::<HtmlInputElement>() {
                                      let v: u32 = inp.value().parse::<u32>().unwrap_or(2600).max(300).min(20000);
                                      let slot = *sh15.vrx_slot.borrow();
                                      { let mut cfg = sh15.vrx_cfg.borrow_mut(); if let Some(c) = cfg.get_mut(&slot) { c.bw_hz = v; } }
                                      if sh15.vrx.borrow().contains_key(&slot) {
                                          let c = sh15.cfg_for(slot);
                                          Shared::send_vrx(&sh15, c.mode.as_str(), v, c.gain_db);
                                      }
                                  }
                                  sh15.notify();
                             })} />
                     </div>
                     <div class="cfg-block">
                         <span class="cfg-label">{"Gain dB"}</span>
                         <input type="number" min="-40" max="40" step="1" class="cfg-number"
                             value={format!("{:.1}", vrx_gain_cur)} oninput={Callback::from(move |e: web_sys::InputEvent| {
                                 if let Some(inp) = e.target_dyn_into::<HtmlInputElement>() {
                                      let v: f32 = inp.value().parse::<f32>().unwrap_or(0.0).clamp(-40.0, 40.0);
                                      let slot = *sh16.vrx_slot.borrow();
                                      { let mut cfg = sh16.vrx_cfg.borrow_mut(); if let Some(c) = cfg.get_mut(&slot) { c.gain_db = v; } }
                                      if sh16.vrx.borrow().contains_key(&slot) {
                                          let c = sh16.cfg_for(slot);
                                          Shared::send_vrx(&sh16, c.mode.as_str(), c.bw_hz, v);
                                      }
                                  }
                                  sh16.notify();
                              })} />
                      </div>
                      <div>
                        <span class="audio-label">{"Volume"}</span>
                        <input type="range" min="0" max="100" step="1" class="vol-slider"
                            value={((vrx_play_gain_cur * 100.0).round() as i32).to_string()}
                            style={format!("--fill: {}%", (vrx_play_gain_cur * 100.0).round() as i32)}
                            oninput={Callback::from(move |e: web_sys::InputEvent| {
                                if let Some(inp) = e.target_dyn_into::<HtmlInputElement>() {
                                    let v: i32 = inp.value().parse::<i32>().unwrap_or(80).max(0).min(100);
                                    let lin = (v as f32) / 100.0;
                                    *sh19.vrx_play_gain.borrow_mut() = lin;
                                    sh19.audio.set_gain(lin);
                                }
                                sh19.notify();
                            })} />
                        <span class="vol-val">{((vrx_play_gain_cur * 100.0).round() as i32).to_string()}{"%"}</span>
                        <span class="audio-sep"></span>
                        <button
                            class={if vrx_muted_cur { "mute-btn muted" } else { "mute-btn" }}
                            disabled={!vrx_on}
                            title={if vrx_muted_cur { "Unmute — re-enable audio on this receiver (the demod keeps running)" } else { "Mute — silence audio on this receiver (the demod keeps running)" }}
                            onclick={Callback::from(move |_| {
                                let slot = *sh29.vrx_slot.borrow();
                                let new_muted = !sh29.cfg_for(slot).muted;
                                // 1. Update the user-intent map (the source of
                                //    truth for this slot).
                                if let Some(cfg) = sh29.vrx_cfg.borrow_mut().get_mut(&slot) {
                                    cfg.muted = new_muted;
                                }
                                // 2. Tell the server to flip the live mute state
                                //    without rebuilding the receiver.
                                if sh29.vrx.borrow().contains_key(&slot) {
                                    Shared::send_vrx_mute(&sh29, slot, new_muted);
                                    if new_muted { sh29.audio.mute(); } else { sh29.audio.unmute(); }
                                }
                                // 3. Reconcile so the server's state matches the
                                //    intent (e.g. if the server hadn't applied
                                //    the mute yet, or the receiver wasn't
                                //    spawned yet — in which case the server will
                                //    be told to spawn on the next tick with the
                                //    right `muted`).
                                sh29.reconcile_vrx();
                                sh29.notify();
                            })}>
                            {mute_label}
                        </button>
                      </div>
                  </div>
                      <div class="col-right">
                            // S-meter / SWR gauge — driven by the *virtual
                            // receiver's* signal level + noise floor, so it has
                            // no meaning on EP4 (no receiver, no audio). Hide
                            // it while that tab is active.
                            {if ep4_active {
                                Html::default()
                            } else {
                                html! {
                                <div class="gauge">
                                <span class="gauge-rowname gauge-rowname-top">{"S"}</span>
                                <div class="gauge-outer-labels">
                                    {
                                        SMETER_TICKS.iter().map(|(lbl, frac)| {
                                            let red = *frac > 0.6;
                                            html! { <span class={if red {"gauge-tick red"} else {"gauge-tick"}} style={format!("left: calc({}%)", (*frac * 100.0).floor())}>{*lbl}</span> }
                                        }).collect::<Html>()
                                    }
                                </div>
                                <div class="gauge-track">
                                    <div class="gauge-fill" style={format!("width: {}%", gauge_val)}></div>
                                </div>
                                <div class="gauge-inner-labels">
                                    {
                                        SWR_TICKS.iter().map(|(lbl, frac)| {
                                            let red = *frac > 0.625;
                                            html! { <span class={if red {"gauge-tick red"} else {"gauge-tick"}} style={format!("left: calc({}%)", (*frac * 100.0).floor())}>{*lbl}</span> }
                                        }).collect::<Html>()
                                    }
                                </div>
                                <span class="gauge-rowname gauge-rowname-bottom">{"SWR"}</span>
                            </div> }
                            }}
                       </div>
                  </div>


                      <canvas id="panadapter" width="800" height="250"></canvas>
                      <canvas id="waterfall" width="800" height="256" class="waterfall"></canvas>
                        // Auto decode on its own row so a long monitor list
                        // (3 modes x multiple bands) can't wrap the Floor/Ceil
                        // inputs onto a different line from the Auto scale box.
                         <div class="row autodecode-row">
                           <div class="autodecode-main">{auto_row.clone()}</div>
                           // Radio health, always visible: ADC clip hold
                           // (latches red with a count of overload events
                           // until clicked or the LNA gain changes) + board
                           // temperature (55 °C is a soft "running warm"
                           // threshold, not a hardware limit).
                           <div class="hw-status">
                               <span class={match temperature_c {
                                       Some(t) if t >= 55.0 => "lna-val hw-warn",
                                       _ => "lna-val",
                                   }}
                                   title="Board temperature">
                                   {match temperature_c {
                                       Some(t) => format!("{t:.0} °C"),
                                       None => "-- °C".to_string(),
                                   }}
                               </span>
                               <button type="button"
                                   class={if clips > 0 { "hw-badge err" } else { "hw-badge ok" }}
                                   title="ADC overloads since you last cleared this (click) or changed the LNA gain"
                                   onclick={Callback::from(move |_| {
                                       Shared::reset_clip_hold(&sh_clip);
                                       sh_clip.notify();
                                   })}>
                                   {if clips > 0 { format!("CLIP ×{clips}") } else { "ADC OK".to_string() }}
                               </button>
                           </div>
                         </div>
                         <div class="row scale-row">
                           <label class="autobox">
                             <input
                                 type="checkbox"
                                 checked={floor_auto}
                                 onchange={Callback::from(move |e: web_sys::Event| {
                                     if let Some(dom) = e.target() {
                                         if let Ok(cx) = dom.dyn_into::<HtmlInputElement>() {
                                             let on = cx.checked();
                                             if on {
                                                 *sh18.auto_recenter.borrow_mut() = true;
                                             } else {
                                                 *sh18.floor.borrow_mut() = *sh18.auto_floor.borrow();
                                                 *sh18.ceil.borrow_mut() = *sh18.auto_ceil.borrow();
                                             }
                                             *sh18.floor_auto.borrow_mut() = on;
                                         }
                                     }
                                     sh18.notify();
                                 })}
                             />
                             {"Auto scale"}
                         </label>
                         <label>{"Floor dB "}
                             <input type="number" min="-120" max="0" disabled={floor_auto}
                                 value={scale_floor_display.to_string()} oninput={Callback::from(move |e: web_sys::InputEvent| {
                                 if let Some(inp) = e.target_dyn_into::<HtmlInputElement>() {
                                     let v: f64 = inp.value().parse::<f64>().unwrap_or(*sh7.floor.borrow());
                                     *sh7.floor.borrow_mut() = v;
                                     *sh7.floor_auto.borrow_mut() = false;
                                 }
                                 sh7.notify();
                             })} />
                         </label>
                         <label>{"Ceil dB "}
                             <input type="number" min="-100" max="30" disabled={floor_auto}
                                 value={scale_ceil_display.to_string()} oninput={Callback::from(move |e: web_sys::InputEvent| {
                                 if let Some(inp) = e.target_dyn_into::<HtmlInputElement>() {
                                     let v: f64 = inp.value().parse::<f64>().unwrap_or(*sh8.ceil.borrow());
                                     *sh8.ceil.borrow_mut() = v;
                                     *sh8.floor_auto.borrow_mut() = false;
                                 }
                                 sh8.notify();
                             })} />
                         </label>
                     </div>

                 <div class="panel decode-panel">
                     {skim_html}
                     {decode_log_html}
                 </div>

                 <footer class="hint">
                     <p>{"Binary frames: "}<code>{"0x01 0x00"}</code>{" (CH_WIDEBAND) → magnitude spectrum. Control via JSON."}</p>
                     // AGPL §13: a server built with the CW skimmer links the
                     // AGPL-3.0 DeepCW model, so its users get a source link.
                     <p class="source">
                         {format!("hl2-rs v{} · ", env!("CARGO_PKG_VERSION"))}
                         <a href={SOURCE_URL} target="_blank" rel="noopener">{"Source code"}</a>
                         {" (GPL-3.0; the CW skimmer's DeepCW decoder is AGPL-3.0)"}
                     </p>
                 </footer>
             </div>
         }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(
        slot: u8,
        mode: &str,
        id: Option<u64>,
        slot_ms: u64,
        text: &str,
    ) -> hl2_common::DecodeRow {
        hl2_common::DecodeRow {
            text: text.into(),
            freq_hz: 1500.0,
            dt_sec: 0.5,
            snr_db: 0.0,
            slot_ms,
            vrx: serde_json::from_value(serde_json::json!({
                "slot": slot, "offset_hz": 0, "mode": mode, "bw_hz": 3000,
                "gain_db": 0.0, "rate_hz": 12000, "muted": false,
            }))
            .unwrap(),
            id,
        }
    }

    #[test]
    fn a_growing_message_is_replaced_and_moves_up() {
        let mut log = Vec::new();
        append_decodes(
            &mut log,
            vec![
                row(1, "js8", Some(7), 1_000, "K1ABC: HELLO …"),
                row(1, "ft8", None, 2_000, "CQ W1AW FN31"),
                // Same id on another receiver, and rows without an id.
                row(2, "js8", Some(7), 1_000, "other"),
                row(1, "ft8", None, 3_000, "CQ W1AW FN31"),
            ],
        );
        append_decodes(
            &mut log,
            vec![row(1, "js8", Some(7), 16_000, "K1ABC: HELLO WORLD")],
        );
        let texts: Vec<&str> = log.iter().map(|r| r.text.as_str()).collect();
        assert_eq!(
            texts,
            [
                "CQ W1AW FN31",
                "other",
                "CQ W1AW FN31",
                "K1ABC: HELLO WORLD"
            ]
        );
        assert_eq!(log[3].slot_ms, 1_000, "keeps the message's start time");
    }

    #[test]
    fn a_busy_mode_does_not_push_out_a_quiet_one() {
        let mut log = Vec::new();
        append_decodes(&mut log, vec![row(1, "js8", Some(1), 0, "js8")]);
        let busy = (0..DECODE_LOG_CAP as u64 + 50).map(|i| row(1, "ft8", None, i, "ft8"));
        append_decodes(&mut log, busy.collect());
        assert_eq!(log.len(), DECODE_LOG_CAP + 1);
        assert_eq!(log[0].text, "js8");
        assert_eq!(log[1].slot_ms, 50, "oldest FT8 rows dropped");
    }

    #[test]
    fn fmt_dots_groups_digits() {
        assert_eq!(fmt_dots(14_074_000), "14.074.000");
        assert_eq!(fmt_dots(7_074_123), "07.074.123");
        assert_eq!(fmt_dots(0), "00.000.000");
        assert_eq!(fmt_dots(144_200_000), "144.200.000");
    }

    #[test]
    fn parked_vfo_rides_along_with_my_own_nco_tune() {
        // Our offset stayed: we moved the NCO.
        assert_eq!(parked_shift(14_074_000, 14_100_000, 2_000, Some(2_000)), 0);
        // Refused and rolled back by the server's echo.
        assert_eq!(parked_shift(14_100_000, 14_074_000, 2_000, Some(2_000)), 0);
    }

    #[test]
    fn parked_vfo_keeps_its_frequency_when_someone_else_tunes() {
        // NCO up 26 kHz, our receiver stayed on frequency.
        assert_eq!(
            parked_shift(14_074_000, 14_100_000, 2_000, Some(-24_000)),
            -26_000
        );
        // No receiver of ours on the slot (muted background tab).
        assert_eq!(parked_shift(14_074_000, 14_100_000, 0, None), -26_000);
        // NCO unchanged: only the live VFO moved.
        assert_eq!(parked_shift(14_074_000, 14_074_000, 0, Some(1_000)), 0);
        assert_eq!(parked_shift(14_074_000, 14_074_000, 0, None), 0);
    }

    #[test]
    fn fmt_freq_zero_pads_to_eight_digits() {
        assert_eq!(fmt_freq(14_074_000), "14074000");
        assert_eq!(fmt_freq(7), "00000007");
        assert_eq!(fmt_freq(10_000_000), "10000000");
        assert_eq!(fmt_freq(0), "00000000");
    }

    #[test]
    fn step_increments_single_digit() {
        // 14 074 000 → "14074000".
        // pos 3 = ten-thousands place (the `7`): 7 → 8.
        assert_eq!(step_freq(14_074_000, 3, 1), 14_084_000);
        // pos 4 = thousands place (the `4`): 4 → 5.
        assert_eq!(step_freq(14_074_000, 4, 1), 14_075_000);
        // pos 7 = ones (always 0 at the start): 0 → 1.
        assert_eq!(step_freq(14_074_000, 7, 1), 14_074_001);
    }

    #[test]
    fn step_carry_on_increment_wraps_nine() {
        // 14 074 900 → "14074900"; pos 5 (hundreds) is `9`.
        // 9 wraps to 0 and carries into pos 4: 14074900 + 100 → 14075000.
        assert_eq!(step_freq(14_074_900, 5, 1), 14_075_000);
        // 99 → "00000099"; pos 6 (tens) is `9`.
        // 9 → 0, carry into pos 5 (hundreds 0 → 1): 99 + 10 → 109.
        assert_eq!(step_freq(99, 6, 1), 109);
    }

    #[test]
    fn step_decrements_single_digit() {
        // pos 4 (the `5` in 14 075 000): 5 → 4.
        assert_eq!(step_freq(14_075_000, 4, -1), 14_074_000);
        // pos 7 (ones `1` in 14 074 001): 1 → 0.
        assert_eq!(step_freq(14_074_001, 7, -1), 14_074_000);
    }

    #[test]
    fn step_borrow_on_decrement_wraps_zero() {
        // 14 075 000 → "14075000"; pos 5 (hundreds) is `0`.
        // 0 → 9, borrow from pos 4 (thousands 5 → 4): 14075000 − 100 → 14074900.
        assert_eq!(step_freq(14_075_000, 5, -1), 14_074_900);
        // 1000 → "00001000"; pos 5 (hundreds) is `0`.
        // 0 → 9, borrow from pos 4 (thousands 1 → 0): 1000 − 100 → 900.
        assert_eq!(step_freq(1_000, 5, -1), 900);
    }

    #[test]
    fn step_out_of_range_positions_are_ignored() {
        assert_eq!(step_freq(14_074_000, 8, 1), 14_074_000);
        assert_eq!(step_freq(14_074_000, 99, 1), 14_074_000);
        assert_eq!(step_freq(14_074_000, 8, -1), 14_074_000);
    }

    #[test]
    fn step_saturates_at_extremes() {
        // Max: 99.999.999 → incrementing the MSB wraps to 0.900.000.0 (i.e.
        // adding 10^7 to 99 999 999 → 109 999 999) — fits in u32.
        assert_eq!(step_freq(99_999_999, 0, 1), 109_999_999);
        // 0 − 1 (ones) saturates at 0 (can't go negative).
        assert_eq!(step_freq(0, 7, -1), 0);
        // 0 − 10 (tens, pos 6) also saturates at 0.
        assert_eq!(step_freq(0, 6, -1), 0);
    }

    #[test]
    fn step_is_inverse_of_itself_mid_digit() {
        let base = 14_074_321u32;
        for pos in 0..8usize {
            let up = step_freq(base, pos, 1);
            assert_eq!(step_freq(up, pos, -1), base, "pos {pos} not inverse");
        }
    }

    #[test]
    fn nine_digit_vhf_formatting_and_stepping() {
        // Below 100 MHz stays 8 digits; >= 100 MHz dynamically gains the 100 MHz digit.
        assert_eq!(fmt_freq(99_999_999), "99999999");
        assert_eq!(fmt_freq(100_000_000), "100000000");
        assert_eq!(fmt_freq(144_390_000), "144390000");
        assert_eq!(fmt_dots(144_390_000), "144.390.000");

        // Stepping 9-digit frequencies by position (0 = 100 MHz, 2 = 1 MHz, 8 = 1 Hz).
        assert_eq!(step_freq(144_390_000, 0, 1), 244_390_000);
        assert_eq!(step_freq(144_390_000, 2, 1), 145_390_000);
        assert_eq!(step_freq(144_390_000, 5, 1), 144_391_000);
        assert_eq!(step_freq(144_390_000, 8, 1), 144_390_001);
        assert_eq!(step_freq(144_390_000, 9, 1), 144_390_000);

        // Carrying across 99 → 100 MHz and borrowing back 100 → 99 MHz via exp.
        assert_eq!(step_freq_exp(99_500_000, 6, 1), 100_500_000);
        assert_eq!(step_freq_exp(100_500_000, 6, -1), 99_500_000);
    }

    #[test]
    fn transverter_mhz_input_roundtrips() {
        assert_eq!(parse_mhz_offset(""), Some(0));
        assert_eq!(parse_mhz_offset("0"), Some(0));
        assert_eq!(parse_mhz_offset("116"), Some(116_000_000));
        assert_eq!(parse_mhz_offset("116.5"), Some(116_500_000));
        assert_eq!(parse_mhz_offset("116.00025"), Some(116_000_250));
        assert_eq!(parse_mhz_offset("-10"), None);
        assert_eq!(parse_mhz_offset("abc"), None);

        assert_eq!(fmt_mhz_compact(0), "0");
        assert_eq!(fmt_mhz_compact(116_000_000), "116");
        assert_eq!(fmt_mhz_compact(116_500_000), "116.5");
        assert_eq!(fmt_mhz_compact(116_000_250), "116.00025");
    }

    fn db_to_mag(db: f64) -> u16 {
        // Inverse of `20*log10(mag/65535)`: `mag/65535 = 10^(db/20)`.
        let v = 10.0f64.powf(db / 20.0).clamp(0.0, 1.0);
        (v * 65535.0) as u16
    }

    /// 1000 bins mostly at -50 dB, with two spikes at 0 dB.
    fn signal_with_noise() -> Vec<u16> {
        let mut v = vec![db_to_mag(-50.0); 1000];
        v[100] = db_to_mag(0.0);
        v[500] = db_to_mag(0.0);
        v
    }

    #[test]
    fn mag_to_db_is_inverse_of_db_to_mag() {
        // u16 magnitude quantization: near 0 dB LSB ≈ 0.12 dB, and truncation
        // at low mags is coarser (≈0.3 dB around −70 dB) → small tolerance.
        for &db in &[-70.0, -50.0, -20.0, -6.0, 0.0] {
            let m = db_to_mag(db);
            let back = mag_to_db(m);
            assert!((back - db).abs() < 0.5, "db {db} → mag {m} → {back}");
        }
        // Bounds match canvas.rs:lin_to_db: 0 mag → −100 dB floor; full scale
        // is 0 dBFS (the +10 clamp only guards mags past full scale).
        assert!((mag_to_db(0) + 100.0).abs() < 1e-9);
        assert!(mag_to_db(65535).abs() < 1e-9);
    }

    #[test]
    fn auto_estimate_returns_median_and_peak() {
        let (f, c) = auto_estimate(&signal_with_noise()).unwrap();
        // 2 of 1000 bins are spikes, so the median is the noise level (−50,
        // ±u16 quantization); the max is the spike level (0). Headroom and
        // the peak-hold are applied downstream in `update_auto_scale`.
        assert!((f + 50.0).abs() < 2e-2, "median was {f}");
        assert!(c.abs() < 2e-2, "max was {c}");
    }

    #[test]
    fn estimate_is_unaffected_by_spike_count() {
        let mut v = signal_with_noise();
        v[250] = db_to_mag(0.0); // one more spike
        v[750] = db_to_mag(-10.0); // a weaker one too
        let (f, c) = auto_estimate(&v).unwrap();
        assert!((f + 50.0).abs() < 2e-2, "median was {f}");
        assert!(c.abs() < 2e-2, "max was {c}");
    }

    #[test]
    fn follower_deadband_holds() {
        let mut val = -55.0;
        // Target within the deadband → no move.
        assert!(!auto_step_follower(&mut val, -54.0, 0.3, 0.05, 1.0));
        assert_eq!(val, -55.0);
        assert!(!auto_step_follower(&mut val, -55.9, 0.3, 0.05, 1.0));
        assert_eq!(val, -55.0);
    }

    #[test]
    fn follower_attack_is_faster_than_release() {
        let mut a = -55.0;
        let mut r = -55.0;
        auto_step_follower(&mut a, -40.0, 0.30, 0.05, 1.0); // rise
        auto_step_follower(&mut r, -70.0, 0.30, 0.05, 1.0); // fall
        let a_move = (a - -55.0).abs();
        let r_move = (-55.0 - r).abs();
        assert!(
            a_move > r_move,
            "attack {a_move} should exceed release {r_move}"
        );
        // Both move monotonically toward the target (never overshoot).
        assert!(a < -40.0);
        assert!(r > -70.0);
    }

    #[test]
    fn follower_tracks_over_time_without_overshoot() {
        let mut val = -85.0;
        for _ in 0..10_000 {
            auto_step_follower(&mut val, -55.0, 0.05, 0.01, 1.0);
        }
        // Converged to within the deadband of the target, from below, never
        // overshooting (exponential approach is strictly monotone).
        assert!((val + 55.0).abs() <= 1.0 + 1e-9, "val {val}");
        assert!(
            val <= -55.0 + 1e-9,
            "should approach from below, not overshoot"
        );
    }

    #[test]
    fn enforce_min_span_expands_symmetrically() {
        let mut f = -40.0;
        let mut c = -30.0;
        enforce_min_span(&mut f, &mut c, 25.0);
        assert!((c - f - 25.0).abs() < 1e-9);
        assert!((f + 47.5).abs() < 1e-9, "floor was {f}");
        assert!((c - -22.5).abs() < 1e-9, "ceil was {c}");
        // A healthy span is untouched.
        let mut f2 = -85.0;
        let mut c2 = -15.0;
        enforce_min_span(&mut f2, &mut c2, 25.0);
        assert_eq!((f2, c2), (-85.0, -15.0));
    }

    #[test]
    fn auto_scale_moves_upward_toward_a_new_signal() {
        let sh = Shared::new();
        // A frame well outside the seed range (−85/−15): ceiling target is
        // peak(0) − headroom(5) = −5, floor (median −50) − 5 = −55, so both
        // edges must start closing the gap upward immediately.
        assert!(Shared::update_auto_scale(&sh, &signal_with_noise()));
        let (f, c) = sh.auto_scale();
        assert!(
            f > -85.0 + 0.5,
            "floor should rise from seed toward estimate, got {f}"
        );
        assert!(
            c > -15.0 + 0.5,
            "ceil should rise from seed toward estimate, got {c}"
        );
    }

    /// A signal "strobe" — strong, then weak, then strong again (a keyed CW
    /// tone / bursty digital signal, or anything flapping a few dB) — must
    /// NOT make the computed ceiling bounce up and down: the ceiling follower's
    /// slow release (α=0.02/frame) moves it only a fraction of a dB per keying
    /// burst, while the fast attack re-covers the small drop instantly.
    fn frame_at(peak_db: f64) -> Vec<u16> {
        let mut v = vec![db_to_mag(-50.0); 1000];
        if peak_db != f64::MIN {
            v[42] = db_to_mag(peak_db);
        }
        v
    }

    /// A CW-like strobe: the signal keys between −25 dB (on) and −28 dB (off)
    /// around a peak of −25 — i.e. within the 4 dB hold margin, which is the
    /// real "aggressive Morse / bursty signal" scenario. The ceiling must NOT
    /// track the −25 ↔ −28 keying; it must hold at the peak.
    #[test]
    fn strobing_signal_does_not_oscillate_the_ceiling() {
        let sh = Shared::new();

        // Establish the ceiling with a held −25 dB signal. The ceiling starts
        // above the target (seed −15 vs target −30) and closes it on the slow
        // release tail (0.1 dB/frame), so this needs a couple hundred frames.
        for _ in 0..250 {
            Shared::update_auto_scale(&sh, &frame_at(-25.0));
        }
        let c_settled = sh.auto_scale().1;
        // Steady state: floor has converged to the median-based target
        // (−50 − 5 headroom ≈ −55), so the 25 dB min-span expansion pins the
        // ceiling just above the headroom target (−25 − 5 = −30) — it lands at
        // −26.1 with the headroom's 5 dB preserved minus the span expansion.
        assert!(
            (c_settled + 26.1).abs() <= 1.0,
            "warmup not settled: {c_settled}"
        );

        // Now key it between −25 dB (on) and −28 dB (off), 10 frames each.
        // Both phases stay within the 4 dB hold margin of the −25 peak, so
        // the ceiling must stay frozen — the 3 dB keying must not strobe it.
        let mut hi = f64::MIN;
        let mut lo = f64::MAX;
        for _ in 0..10 {
            for _ in 0..10 {
                Shared::update_auto_scale(&sh, &frame_at(-25.0)); // on
                hi = hi.max(sh.auto_scale().1);
                lo = lo.min(sh.auto_scale().1);
            }
            for _ in 0..10 {
                Shared::update_auto_scale(&sh, &frame_at(-28.0)); // off
                hi = hi.max(sh.auto_scale().1);
                lo = lo.min(sh.auto_scale().1);
            }
        }
        let span = hi - lo;
        assert!(
            span < 1.0,
            "ceil strobed {lo}…{hi} (span {span:.2} dB; settled {c_settled})"
        );
    }

    /// A genuinely gone signal (falls well below the hold margin) must still
    /// release the ceiling — the ceiling may never be truly stuck above a
    /// signal that has disappeared.
    #[test]
    fn gone_signal_still_releases_the_ceiling() {
        let sh = Shared::new();
        // Hold the ceiling up with a −20 dB signal.
        for _ in 0..50 {
            Shared::update_auto_scale(&sh, &frame_at(-20.0));
        }
        let c_with = sh.auto_scale().1;
        // Now the signal is gone (median floor −50, max −50 is well below the
        // 4 dB hold margin of the peak, so it starts releasing after the
        // ~12-frame hold window).
        for _ in 0..500 {
            Shared::update_auto_scale(&sh, &frame_at(-50.0));
        }
        let c_after = sh.auto_scale().1;
        assert!(
            c_with - c_after > 5.0,
            "ceil did not release after signal gone: {c_with} → {c_after}"
        );
    }
}
