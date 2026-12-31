//! Streaming passive VARA HF monitor (`VaraDecoder`), `RawSampleTap` bridge
//! (`VaraTap`), and `DecodedMessage` implementation (`VaraMessage`).
//!
//! Works on both live 12 kHz USB audio from `hl2-rs`'s `DigitalCore` /
//! `FftChannelizer` and offline 48 kHz audio (e.g. WAV recordings).
//!
//! Higher-layer payloads (VarAC Advanced Beacons & broadcasts, AX.25 / APRS,
//! Winlink B2F control lines, plaintext / `FILES`-deflate chat) are decoded in
//! [`super::payload`], while bulk binary/compressed transfers collapse into a
//! single live-updating `XFER` row via [`DecodedMessage::message_id`] so large
//! transfers never flood the UI decode log with hex spam.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use hl2_common::spot::{base_callsign, callsign_is_valid, grid_is_square};
use hl2_common::{DecodedMessage, SpotFields, SpotStation};
use num_complex::Complex32;
use rustfft::FftPlanner;

use super::call::CqPayload;
use super::control::{
    CtrlDetection, CtrlTag, CtrlWatch, callsign_watches, code, code_name, default_unproto_watches,
    detect_control_frames,
};
use super::frame::{
    CompressionMode, ControlByte, CtrlFormat, DecodedVaraFrame, HeaderFrame, ParsedDataFrame,
    classify_frame,
};
use super::frontend::{InputRate, VaraFrontend};
use super::fsk::scan_fsk_level;
use super::ofdm::{OfdmFftCache, scan_ofdm_level_cached};
use super::params::{Bandwidth, FS3_HZ, Waveform};
use super::payload::{PayloadKind, classify_payload, flatten_line};
use super::psk::scan_psk_level;

/// 12 kHz — the `hl2-rs` digital receiver input rate (matches `VRX_FT8_RATE_HZ`).
pub const VARA_SAMPLE_RATE_HZ: u32 = 12_000;

/// Rolling 3 kHz complex baseband buffer cap: 16 seconds (`48 000` samples at 3 kHz).
/// Enough to span a full two-frame burst at the slowest level (L1 ≈ 10.7 s) plus lead-in.
const BB_CAP_3K: usize = 16 * (FS3_HZ as usize);

/// Live scan cadence in 3 kHz samples (~1.5 s between sweeps).
const REARM_SAMPLES_3K: u64 = 4_500;

/// Gap (in 3 kHz samples, 25 s) after which an active chat/XFER stream starts a new row id.
const STREAM_TIMEOUT_3K: u64 = 25 * (FS3_HZ as u64);

/// Standard VarAC / VARA HF calling frequencies (USB dial, Hz).
pub const KNOWN_FREQS: &[u32] = &[
    1_839_000,  // 160 m
    3_595_000,  // 80 m
    7_105_000,  // 40 m
    10_133_000, // 30 m
    14_105_000, // 20 m
    18_107_000, // 17 m
    21_105_000, // 15 m
    24_927_000, // 12 m
    28_105_000, // 10 m
    50_330_000, // 6 m
];

/// Structured VARA HF passive decode event.
#[derive(Debug, Clone, PartialEq)]
pub enum VaraEvent {
    /// Unproto or watched-callsign MFSK control codeword.
    Control {
        code: u8,
        name: &'static str,
        tag: CtrlTag,
        hits: usize,
        score: f32,
    },
    /// 500 Hz record-15 CQ broadcast frame.
    Cq(CqPayload),
    /// Caller identification header frame (start of an ARQ link).
    Header {
        bw: Bandwidth,
        level: u8,
        iterations: usize,
        header: HeaderFrame,
    },
    /// Decoded ARQ or unproto data frame with semantic payload classification.
    Data {
        bw: Bandwidth,
        level: u8,
        iterations: usize,
        frame: ParsedDataFrame,
        kind: PayloadKind,
    },
}

/// One decoded VARA HF event, implementing `hl2_common::DecodedMessage`.
#[derive(Debug, Clone, PartialEq)]
pub struct VaraMessage {
    pub event: VaraEvent,
    /// Human-readable summary line for UI log / CSV logging.
    pub text: String,
    /// Optional row-update id for multi-frame `CHAT` turns or bulk `XFER` progress.
    pub msg_id: Option<u64>,
    /// Nominal audio centre + measured CFO (Hz, around 1500 Hz).
    pub freq_hz: f32,
    /// Estimated carrier frequency offset (Hz).
    pub cfo_hz: f32,
    /// Estimated SNR (dB, VARA SN scale).
    pub snr_db: f32,
    /// Wall-clock timestamp (ms since Unix epoch).
    pub slot_ms: u64,
    /// Absolute 3 kHz sample index of the event in the stream.
    pub sample_3k: u64,
}

impl DecodedMessage for VaraMessage {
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
        match &self.event {
            VaraEvent::Cq(_)
            | VaraEvent::Data {
                kind: PayloadKind::VaracBeacon(_),
                ..
            } => "VARAC",
            _ => "VARA",
        }
    }

    fn display(&self) -> &str {
        &self.text
    }

    fn message_id(&self) -> Option<u64> {
        self.msg_id
    }

    fn spot_fields(&self, st: &SpotStation) -> Option<SpotFields> {
        let (raw_call, raw_grid): (&str, &str) = match &self.event {
            VaraEvent::Data {
                kind: PayloadKind::VaracBeacon(b),
                ..
            } => (&b.callsign, &b.grid),
            VaraEvent::Cq(cq) => (&cq.callsign, ""),
            _ => return None,
        };
        // Strip optional VARA/AX.25 `-SSID` suffix (e.g. `VE3XYZ-2` -> `VE3XYZ`)
        // before validation and PSK Reporter submission.
        let call = raw_call.split('-').next().unwrap_or(raw_call).trim();
        if !callsign_is_valid(call) {
            return None;
        }
        let my_raw = st.callsign.split('-').next().unwrap_or(&st.callsign);
        let my_base = base_callsign(my_raw);
        let caller_base = base_callsign(call);
        if !my_base.is_empty() && caller_base.eq_ignore_ascii_case(my_base) {
            return None;
        }
        let grid = raw_grid.trim();
        let locator = if grid_is_square(grid) {
            grid.to_ascii_uppercase()
        } else {
            String::new()
        };
        Some(SpotFields {
            caller: call.to_ascii_uppercase(),
            locator,
        })
    }
}

fn fmt_ctrl_fmt(f: CtrlFormat) -> &'static str {
    match f {
        CtrlFormat::F0 => "F0",
        CtrlFormat::F1 => "F1",
        CtrlFormat::F2 => "F2",
    }
}

/// Compact PHY + FEC summary tag: `2300 L10 OFDM-DQPSK r=1/2 2011bps · 2it`.
fn fmt_phy_tag(bw: Bandwidth, level: u8, iterations: usize) -> String {
    let spec = bw.record(level);
    format!(
        "{} L{level} {} r={} {}bps · {iterations}it",
        bw.hz(),
        spec.mod_name(),
        spec.rate_label(),
        spec.net_bps()
    )
}

/// Compact ARQ control-byte suffix (only non-trivial fields).
fn fmt_arq_suffix(ctrl: ControlByte, next_level: Option<u8>) -> String {
    let mut parts = Vec::new();
    parts.push(format!("rep={}", fmt_ctrl_fmt(ctrl.reply)));
    if ctrl.hint > 0 {
        parts.push(format!("q={}", ctrl.hint));
    }
    if let Some(nl) = next_level {
        parts.push(format!("LAST→L{nl}"));
    }
    parts.join(" ")
}

fn fmt_byte_size(bytes: usize) -> String {
    if bytes >= 1024 {
        format!("{:.1} KB", (bytes as f64) / 1024.0)
    } else {
        format!("{bytes}B")
    }
}

fn format_ctrl_event(name: &str, tag: &CtrlTag, hits: usize) -> String {
    match tag {
        CtrlTag::Unproto => format!("CTRL {name} ({hits} hits)"),
        CtrlTag::ConnectReq { callee, bw } => {
            format!("CTRL {name} → {callee} ({} Hz)", bw.hz())
        }
        CtrlTag::ConnectReply { callee, bw, q } => {
            format!("CTRL {name} ← {callee} ({} Hz, hdr=L{q})", bw.hz())
        }
        CtrlTag::Session { callee, bw } => {
            format!("CTRL {name} ({callee} {} Hz)", bw.hz())
        }
    }
}

fn format_header_event(
    bw: Bandwidth,
    level: u8,
    iterations: usize,
    header: &HeaderFrame,
) -> String {
    let comp = match header.compression {
        CompressionMode::Off => "off",
        CompressionMode::Text => "text",
        CompressionMode::Files => "files",
        CompressionMode::Unknown(_) => "?",
    };
    let reg = if header.registered { "reg" } else { "unreg" };
    let phy = fmt_phy_tag(bw, level, iterations);
    format!(
        "HDR {} [{phy} · offer=L{} {reg} comp={comp} rep={}]",
        header.callsign,
        header.offer_level,
        fmt_ctrl_fmt(header.reply_format)
    )
}

/// Active multi-frame plaintext chat turn tracker (updates one UI row in place).
#[derive(Debug, Clone)]
struct ChatStream {
    id: u64,
    bw: Bandwidth,
    marker: Option<u8>,
    caller: Option<String>,
    text: String,
    frames: usize,
    last_3k: u64,
}

/// Active multi-frame bulk/compressed transfer tracker (collapses N frames into one `XFER` row).
#[derive(Debug, Clone)]
struct XferStream {
    id: u64,
    bw: Bandwidth,
    marker: Option<u8>,
    caller: Option<String>,
    frames: usize,
    total_bytes: usize,
    compressed: bool,
    last_3k: u64,
}

/// Configuration for [`VaraDecoder`].
#[derive(Debug, Clone)]
pub struct VaraConfig {
    /// Input audio sample rate (`Hz12000` for `hl2-rs` VRX/auto, `Hz48000` for WAVs).
    pub input_rate: InputRate,
    /// Maximum CFO search range (Hz) for unlinked FSK and control frames (default `117.0`).
    pub max_cfo_hz: f32,
    /// Also scan middle/high PSK & OFDM levels (L4–L17) on active bursts, not only
    /// control + FSK L1–L4 + CQ. Enabled by default; guided by spectral bandwidth estimate.
    pub scan_high_levels: bool,
}

impl Default for VaraConfig {
    fn default() -> Self {
        Self {
            input_rate: InputRate::Hz12000,
            max_cfo_hz: 117.0,
            scan_high_levels: true,
        }
    }
}

/// Recent decode key for suppressing duplicates across overlapping rolling windows.
#[derive(Debug, Clone, PartialEq, Eq)]
enum DedupKey {
    Ctrl {
        code: u8,
        bucket: u64,
    },
    Frame {
        bw: Bandwidth,
        level: u8,
        bytes: Vec<u8>,
        bucket: u64,
    },
}

/// Passive streaming VARA HF monitor.
pub struct VaraDecoder {
    cfg: VaraConfig,
    frontend: VaraFrontend,
    /// Rolling 3 kHz complex baseband buffer.
    bb: Vec<Complex32>,
    /// Total 3 kHz samples ever produced (index of the end of `bb`).
    total_3k: u64,
    /// Next `total_3k` threshold at which `step` will run a scan.
    next_scan_3k: u64,
    /// Control codewords armed in the STFT detector.
    watches: Vec<CtrlWatch>,
    /// Recent session hints: `(bw, likely_level)` learned from headers / `next_level`.
    hinted_levels: Vec<(Bandwidth, u8)>,
    /// Last observed session caller callsign (learned from Header frame).
    last_caller: Option<String>,
    /// Last observed caller terminator marker for cleaner passive payload trimming.
    last_marker: Option<u8>,
    /// Negotiated link compression mode from the most recent Header frame.
    last_compression: CompressionMode,
    /// Monotonic id counter for collapsible `CHAT` / `XFER` rows.
    next_msg_id: u64,
    /// Active plaintext chat stream being stitched into one updating row.
    active_chat: Option<ChatStream>,
    /// Active bulk/compressed transfer collapsed into one updating `XFER` row.
    active_xfer: Option<XferStream>,
    /// Recent emitted keys to suppress duplicates across overlapping windows.
    seen: VecDeque<DedupKey>,
    /// Optional channelizer group-delay metadata (for `AutoMode` compatibility).
    group_delay_samples: f64,
}

impl VaraDecoder {
    /// Create a live 12 kHz passive VARA HF monitor (matching `hl2-rs`'s `DigitalCore`).
    pub fn new() -> Self {
        Self::with_config(VaraConfig::default())
    }

    /// Create a monitor with explicit configuration (e.g., `InputRate::Hz48000` for WAVs).
    pub fn with_config(cfg: VaraConfig) -> Self {
        Self {
            frontend: VaraFrontend::new(cfg.input_rate),
            cfg,
            bb: Vec::with_capacity(BB_CAP_3K),
            total_3k: 0,
            next_scan_3k: 3_000, // wait for at least 1 s of audio
            watches: default_unproto_watches(),
            hinted_levels: Vec::new(),
            last_caller: None,
            last_marker: None,
            last_compression: CompressionMode::Off,
            next_msg_id: 1,
            active_chat: None,
            active_xfer: None,
            seen: VecDeque::with_capacity(128),
            group_delay_samples: 0.0,
        }
    }

    /// Register a callsign to passively detect `CONNECT_REQ` and `CONNECT_REPLY` frames for.
    pub fn watch_callsign(&mut self, call: &str) {
        self.watches
            .extend(callsign_watches(&call.to_ascii_uppercase()));
    }

    /// Compatible with `hl2-api`'s auto-channelizer group-delay hook.
    pub fn set_group_delay_samples(&mut self, samples: f64) {
        self.group_delay_samples = samples;
    }

    /// Push real audio samples at `cfg.input_rate` into the rolling 3 kHz baseband buffer.
    pub fn push_samples(&mut self, samples: &[f32]) {
        let before = self.bb.len();
        self.frontend.process(samples, &mut self.bb);
        let added = self.bb.len() - before;
        self.total_3k += added as u64;
        if self.bb.len() > BB_CAP_3K {
            let excess = self.bb.len() - BB_CAP_3K;
            self.bb.drain(..excess);
        }
    }

    /// Flush filter group delay (used for offline finite buffers).
    pub fn flush(&mut self) {
        let decim = match self.cfg.input_rate {
            InputRate::Hz48000 => 16,
            InputRate::Hz12000 => 4,
        };
        let pad = vec![0.0_f32; (self.frontend.group_delay_3k() + 2) * decim];
        self.push_samples(&pad);
    }

    /// Snapshot current baseband if enough new samples arrived since the last scan.
    pub fn take_ready_window(&mut self) -> Option<(Vec<Complex32>, u64)> {
        if self.total_3k < self.next_scan_3k || self.bb.len() < 3_000 {
            return None;
        }
        self.next_scan_3k = self.total_3k + REARM_SAMPLES_3K;
        let start_3k = self.total_3k - (self.bb.len() as u64);
        Some((self.bb.clone(), start_3k))
    }

    /// Run a passive scan over `window` (starting at stream index `start_3k`),
    /// returning newly decoded (deduplicated) [`VaraMessage`]s.
    pub fn scan_window(
        &mut self,
        window: &[Complex32],
        start_3k: u64,
        now_ms: u64,
    ) -> Vec<VaraMessage> {
        let mut out = Vec::new();
        if window.len() < 128 {
            return out;
        }

        // Quick silence gate (ignore completely dead channels)
        let mean_p: f32 = window.iter().map(|c| c.norm_sqr()).sum::<f32>() / (window.len() as f32);
        if mean_p < 1e-10 {
            return out;
        }

        let max_hb = ((self.cfg.max_cfo_hz / (3_000.0 / 256.0)).ceil() as i32).clamp(3, 12);

        // 1. Control frames (unproto CQ / KISS + any watched callsigns)
        let ctrl_hits = detect_control_frames(window, &self.watches, max_hb);
        let mut trigger_cq = false;
        let mut trigger_kiss: Vec<u8> = Vec::new();
        for det in &ctrl_hits {
            if det.code == code::CQ {
                trigger_cq = true;
            } else if det.code == code::KISS_L1 {
                trigger_kiss.push(1);
            } else if det.code == code::KISS_L2 {
                trigger_kiss.push(2);
            } else if det.code == code::KISS_L4 {
                trigger_kiss.push(4);
            } else if let CtrlTag::ConnectReply { bw, q, .. } = det.tag {
                self.remember_hint(bw, q);
            }
            if let Some(msg) = self.accept_ctrl(det, start_3k, now_ms) {
                out.push(msg);
            }
        }

        // 2. Always check 500 Hz Record 15 (CQ broadcast frame) + FSK L1–L4 (headers & robust frames)
        let mut fsk_targets: Vec<(Bandwidth, u8)> = Vec::with_capacity(14);
        if trigger_cq {
            fsk_targets.push((Bandwidth::Bw500, 15));
        }
        for lvl in trigger_kiss {
            if lvl <= 3 {
                fsk_targets.push((Bandwidth::Bw500, lvl));
            } else {
                self.remember_hint(Bandwidth::Bw500, lvl);
            }
        }

        // Spectral bandwidth classification to prioritize likely bandwidths first
        let active_bws = estimate_active_bandwidths(window);
        if !trigger_cq {
            fsk_targets.push((Bandwidth::Bw500, 15));
        }
        for &bw in &active_bws {
            let max_fsk = if bw == Bandwidth::Bw500 { 3 } else { 4 };
            for lvl in 1u8..=max_fsk {
                if !fsk_targets.contains(&(bw, lvl)) {
                    fsk_targets.push((bw, lvl));
                }
            }
        }

        // Collect all raw frame hits sorted chronologically before state-machine classification
        // so Header frames update session context before subsequent Data frames!
        struct RawHit {
            bw: Bandwidth,
            level: u8,
            bytes: Vec<u8>,
            iterations: usize,
            abs_3k: u64,
            cfo_hz: f32,
            snr_db: f32,
        }
        let mut raw_hits: Vec<RawHit> = Vec::new();

        for (bw, lvl) in fsk_targets {
            for h in scan_fsk_level(window, bw, lvl, self.cfg.max_cfo_hz) {
                raw_hits.push(RawHit {
                    bw: h.bw,
                    level: h.level,
                    bytes: h.frame.bytes,
                    iterations: h.frame.iterations,
                    abs_3k: start_3k + (h.start_sample_3k as u64),
                    cfo_hz: h.cfo_hz,
                    snr_db: h.snr_db,
                });
            }
        }

        // 3. PSK & OFDM levels (hinted levels first, then active bandwidth ladder)
        if self.cfg.scan_high_levels {
            let mut high_targets: Vec<(Bandwidth, u8)> = self.hinted_levels.clone();
            for &bw in &active_bws {
                let start_lvl = if bw == Bandwidth::Bw500 { 4 } else { 5 };
                for lvl in start_lvl..=bw.max_ladder_level() {
                    if !high_targets.contains(&(bw, lvl)) {
                        high_targets.push((bw, lvl));
                    }
                }
            }

            let mut ofdm_cache: Option<OfdmFftCache> = None;
            for (bw, lvl) in high_targets {
                match bw.record(lvl).waveform {
                    Waveform::Psk { .. } => {
                        for h in scan_psk_level(window, bw, lvl) {
                            raw_hits.push(RawHit {
                                bw: h.bw,
                                level: h.level,
                                bytes: h.frame.bytes,
                                iterations: h.frame.iterations,
                                abs_3k: start_3k + (h.start_sample_3k as u64),
                                cfo_hz: h.cfo_hz,
                                snr_db: h.snr_db,
                            });
                        }
                    }
                    Waveform::OfdmDpsk { .. } | Waveform::OfdmQam { .. } => {
                        let cache = ofdm_cache.get_or_insert_with(|| OfdmFftCache::build(window));
                        for h in scan_ofdm_level_cached(window, cache, bw, lvl) {
                            raw_hits.push(RawHit {
                                bw: h.bw,
                                level: h.level,
                                bytes: h.frame.bytes,
                                iterations: h.frame.iterations,
                                abs_3k: start_3k + (h.start_sample_3k as u64),
                                cfo_hz: h.cfo_hz,
                                snr_db: h.snr_db,
                            });
                        }
                    }
                    Waveform::Fsk { .. } => {}
                }
            }
        }

        raw_hits.sort_by_key(|h| h.abs_3k);
        for h in raw_hits {
            if let Some(msg) = self.accept_raw_frame(
                h.bw,
                h.level,
                &h.bytes,
                h.iterations,
                h.abs_3k,
                h.cfo_hz,
                h.snr_db,
                now_ms,
            ) {
                out.push(msg);
            }
        }

        out.sort_by_key(|m| m.sample_3k);
        out
    }

    fn alloc_msg_id(&mut self) -> u64 {
        let id = self.next_msg_id;
        self.next_msg_id = self.next_msg_id.wrapping_add(1).max(1);
        id
    }

    fn remember_hint(&mut self, bw: Bandwidth, level: u8) {
        if !(1..=bw.max_ladder_level()).contains(&level) {
            return;
        }
        if let Some(pos) = self.hinted_levels.iter().position(|&x| x == (bw, level)) {
            self.hinted_levels.remove(pos);
        }
        self.hinted_levels.insert(0, (bw, level));
        self.hinted_levels.truncate(8);
    }

    fn record_seen(&mut self, key: DedupKey) -> bool {
        if self.seen.contains(&key) {
            return false;
        }
        if self.seen.len() >= 128 {
            self.seen.pop_front();
        }
        self.seen.push_back(key);
        true
    }

    fn accept_ctrl(
        &mut self,
        det: &CtrlDetection,
        start_3k: u64,
        now_ms: u64,
    ) -> Option<VaraMessage> {
        let abs_3k = start_3k + (det.end_sample_3k as u64);
        let bucket = abs_3k / 1_500;
        if !self.record_seen(DedupKey::Ctrl {
            code: det.code,
            bucket,
        }) {
            return None;
        }
        let name = code_name(det.code);
        let text = format_ctrl_event(name, &det.tag, det.hits);
        let event = VaraEvent::Control {
            code: det.code,
            name,
            tag: det.tag.clone(),
            hits: det.hits,
            score: det.score,
        };
        Some(VaraMessage {
            event,
            text,
            msg_id: None,
            freq_hz: 1_500.0 + det.cfo_hz,
            cfo_hz: det.cfo_hz,
            snr_db: det.snr_norm_db,
            slot_ms: now_ms,
            sample_3k: abs_3k,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn accept_raw_frame(
        &mut self,
        bw: Bandwidth,
        level: u8,
        raw: &[u8],
        iterations: usize,
        abs_3k: u64,
        cfo_hz: f32,
        snr_db: f32,
        now_ms: u64,
    ) -> Option<VaraMessage> {
        let bucket = abs_3k / 3_000;
        if !self.record_seen(DedupKey::Frame {
            bw,
            level,
            bytes: raw.to_vec(),
            bucket,
        }) {
            return None;
        }

        let classified = classify_frame(bw, level, raw, self.last_marker)?;
        let phy = fmt_phy_tag(bw, level, iterations);

        let (event, text, msg_id) = match classified {
            DecodedVaraFrame::Cq(cq) => {
                let txt = match cq.bandwidth {
                    Some(cbw) => format!("CQ {} ({} Hz) [{phy}]", cq.callsign, cbw.hz()),
                    None => format!("CQ {} [{phy}]", cq.callsign),
                };
                (VaraEvent::Cq(cq), txt, None)
            }
            DecodedVaraFrame::Header(header) => {
                let txt = format_header_event(bw, level, iterations, &header);
                self.last_caller = Some(header.callsign.clone());
                self.last_marker = Some(super::call::term_marker(&header.callsign));
                self.last_compression = header.compression;
                self.active_chat = None;
                self.active_xfer = None;
                self.remember_hint(bw, header.offer_level);
                (
                    VaraEvent::Header {
                        bw,
                        level,
                        iterations,
                        header,
                    },
                    txt,
                    None,
                )
            }
            DecodedVaraFrame::Data(frame) => {
                if let Some(nl) = frame.next_level {
                    self.remember_hint(bw, nl);
                }
                if let Some(m) = frame.marker {
                    if self.last_marker != Some(m) {
                        self.last_marker = Some(m);
                        // New session marker clears stale caller name
                        self.last_caller = None;
                        self.last_compression = CompressionMode::Off;
                    }
                }
                let files_mode = self.last_compression == CompressionMode::Files;
                let kind = classify_payload(&frame.payload, frame.control.compressed, files_mode);
                let arq = fmt_arq_suffix(frame.control, frame.next_level);
                let caller_prefix = self
                    .last_caller
                    .as_deref()
                    .map(|c| format!("{c} "))
                    .unwrap_or_default();

                let (txt, msg_id) = match &kind {
                    PayloadKind::VaracBeacon(b) => {
                        self.active_chat = None;
                        self.active_xfer = None;
                        (format!("BEACON {} · {} [{phy}]", b.callsign, b.grid), None)
                    }
                    PayloadKind::Broadcast(s) => {
                        self.active_chat = None;
                        self.active_xfer = None;
                        (format!("BCAST [{phy}] \"{s}\""), None)
                    }
                    PayloadKind::Aprs(ax) => {
                        self.active_chat = None;
                        self.active_xfer = None;
                        let tag = if ax.is_aprs { "APRS" } else { "AX25" };
                        let path = if ax.path.is_empty() {
                            String::new()
                        } else {
                            format!(",{}", ax.path.join(","))
                        };
                        (
                            format!("{tag} {}>{}{path} [{phy}] {}", ax.src, ax.dst, ax.info),
                            None,
                        )
                    }
                    PayloadKind::Winlink(wl) => {
                        self.active_chat = None;
                        self.active_xfer = None;
                        (
                            format!("WINLINK {caller_prefix}[{phy} · {arq}] {}", wl.summary),
                            None,
                        )
                    }
                    PayloadKind::ChatText(chunk) => {
                        self.active_xfer = None;
                        let cont = self.active_chat.as_ref().is_some_and(|st| {
                            st.bw == bw
                                && st.marker == frame.marker
                                && abs_3k.saturating_sub(st.last_3k) <= STREAM_TIMEOUT_3K
                        });
                        let st = if cont {
                            let s = self.active_chat.as_mut().unwrap();
                            if !s.text.is_empty() && !chunk.is_empty() {
                                s.text.push(' ');
                            }
                            s.text.push_str(chunk);
                            s.frames += 1;
                            s.last_3k = abs_3k;
                            s.clone()
                        } else {
                            let id = self.alloc_msg_id();
                            let s = ChatStream {
                                id,
                                bw,
                                marker: frame.marker,
                                caller: self.last_caller.clone(),
                                text: chunk.clone(),
                                frames: 1,
                                last_3k: abs_3k,
                            };
                            self.active_chat = Some(s.clone());
                            s
                        };
                        let who = st
                            .caller
                            .as_deref()
                            .map(|c| format!("{c} "))
                            .unwrap_or_default();
                        let preview = flatten_line(&st.text, 160);
                        let fcnt = if st.frames > 1 {
                            format!(" · {}fr", st.frames)
                        } else {
                            String::new()
                        };
                        let line = format!("CHAT {who}[{phy}{fcnt} · {arq}] \"{preview}\"");
                        // End of turn closes this chat stream so the next turn gets a fresh row
                        if frame.control.last {
                            self.active_chat = None;
                        }
                        (line, Some(st.id))
                    }
                    PayloadKind::Bulk { bytes, compressed } => {
                        self.active_chat = None;
                        let cont = self.active_xfer.as_ref().is_some_and(|st| {
                            st.bw == bw
                                && st.marker == frame.marker
                                && abs_3k.saturating_sub(st.last_3k) <= STREAM_TIMEOUT_3K
                        });
                        let st = if cont {
                            let s = self.active_xfer.as_mut().unwrap();
                            s.frames += 1;
                            s.total_bytes += *bytes;
                            s.compressed |= *compressed;
                            s.last_3k = abs_3k;
                            s.clone()
                        } else {
                            let id = self.alloc_msg_id();
                            let s = XferStream {
                                id,
                                bw,
                                marker: frame.marker,
                                caller: self.last_caller.clone(),
                                frames: 1,
                                total_bytes: *bytes,
                                compressed: *compressed,
                                last_3k: abs_3k,
                            };
                            self.active_xfer = Some(s.clone());
                            s
                        };
                        let who = st
                            .caller
                            .as_deref()
                            .map(|c| format!("{c} "))
                            .unwrap_or_default();
                        let ctag = if st.compressed { " comp" } else { " bin" };
                        let plural = if st.frames == 1 { "frame" } else { "frames" };
                        let line = format!(
                            "XFER {who}[{phy} · {arq}] {} {plural} · {}{ctag}",
                            st.frames,
                            fmt_byte_size(st.total_bytes)
                        );
                        if frame.control.last {
                            self.active_xfer = None;
                        }
                        (line, Some(st.id))
                    }
                };

                (
                    VaraEvent::Data {
                        bw,
                        level,
                        iterations,
                        frame,
                        kind,
                    },
                    txt,
                    msg_id,
                )
            }
        };

        Some(VaraMessage {
            event,
            text,
            msg_id,
            freq_hz: 1_500.0 + cfo_hz,
            cfo_hz,
            snr_db,
            slot_ms: now_ms,
            sample_3k: abs_3k,
        })
    }

    /// Convenience offline decoder for a complete 48 kHz real audio recording.
    pub fn decode_audio_48k(samples: &[f32], watched_calls: &[&str]) -> Vec<VaraMessage> {
        let mut dec = Self::with_config(VaraConfig {
            input_rate: InputRate::Hz48000,
            max_cfo_hz: 117.0,
            scan_high_levels: true,
        });
        for &c in watched_calls {
            dec.watch_callsign(c);
        }
        Self::decode_offline_chunked(&mut dec, samples, 48_000)
    }

    /// Convenience offline decoder for a complete 12 kHz real audio recording.
    pub fn decode_audio_12k(samples: &[f32], watched_calls: &[&str]) -> Vec<VaraMessage> {
        let mut dec = Self::with_config(VaraConfig {
            input_rate: InputRate::Hz12000,
            max_cfo_hz: 117.0,
            scan_high_levels: true,
        });
        for &c in watched_calls {
            dec.watch_callsign(c);
        }
        Self::decode_offline_chunked(&mut dec, samples, 12_000)
    }

    fn decode_offline_chunked(
        dec: &mut VaraDecoder,
        samples: &[f32],
        fs: usize,
    ) -> Vec<VaraMessage> {
        let mut all = Vec::new();
        let step_samples = fs * 8; // 8-second chunks (with 16 s rolling buffer -> 8 s overlap)
        let mut pos = 0usize;
        while pos < samples.len() {
            let end = (pos + step_samples).min(samples.len());
            dec.push_samples(&samples[pos..end]);
            pos = end;
            if pos == samples.len() {
                dec.flush();
            }
            let start_3k = dec.total_3k - (dec.bb.len() as u64);
            let win = dec.bb.clone();
            all.extend(dec.scan_window(&win, start_3k, 0));
        }
        all.sort_by_key(|m| m.sample_3k);
        all
    }
}

impl Default for VaraDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Inspect the power spectrum of `bb_3k` to order likely active bandwidths
/// (500 Hz vs 2300 Hz vs 2750 Hz).
fn estimate_active_bandwidths(bb_3k: &[Complex32]) -> Vec<Bandwidth> {
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(64);
    let mut buf = vec![Complex32::new(0.0, 0.0); 64];
    let mut acc = [0.0_f32; 64];
    let step = (bb_3k.len() / 64).max(1);
    let mut blocks = 0usize;
    let mut i = 0usize;
    while i + 64 <= bb_3k.len() && blocks < 64 {
        buf.copy_from_slice(&bb_3k[i..i + 64]);
        fft.process(&mut buf);
        for k in 0..64 {
            acc[k] += buf[k].norm_sqr();
        }
        i += step.max(64);
        blocks += 1;
    }

    let p_500: f32 = acc[27..=37].iter().sum::<f32>() / 11.0;
    let p_2300_wing: f32 =
        (acc[8..=26].iter().sum::<f32>() + acc[38..=56].iter().sum::<f32>()) / 38.0;
    let p_2750_edge: f32 =
        (acc[3..=7].iter().sum::<f32>() + acc[57..=61].iter().sum::<f32>()) / 10.0;

    let mut bws = Vec::with_capacity(3);
    if p_2750_edge > 0.35 * p_2300_wing && p_2300_wing > 0.25 * p_500 {
        bws.push(Bandwidth::Bw2750);
        bws.push(Bandwidth::Bw2300);
        bws.push(Bandwidth::Bw500);
    } else if p_2300_wing > 0.20 * p_500 {
        bws.push(Bandwidth::Bw2300);
        bws.push(Bandwidth::Bw500);
        bws.push(Bandwidth::Bw2750);
    } else {
        bws.push(Bandwidth::Bw500);
        bws.push(Bandwidth::Bw2300);
    }
    bws
}

// ── Shared handle + RawSampleTap bridge for hl2-api ──────────────────────────

/// Shared, thread-safe handle to a [`VaraDecoder`] (matching `Js8SharedDecoder`).
pub type VaraSharedDecoder = Arc<Mutex<VaraDecoder>>;

/// Allocate a fresh shared 12 kHz [`VaraDecoder`].
pub fn shared() -> VaraSharedDecoder {
    Arc::new(Mutex::new(VaraDecoder::new()))
}

/// [`RawSampleTap`] that feeds raw pre-AGC 12 kHz `f32` audio into a shared [`VaraDecoder`].
pub struct VaraTap {
    dec: VaraSharedDecoder,
}

impl std::fmt::Debug for VaraTap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VaraTap").finish_non_exhaustive()
    }
}

impl VaraTap {
    pub fn from_shared(dec: VaraSharedDecoder) -> Self {
        Self { dec }
    }
}

impl crate::receiver::demod::RawSampleTap for VaraTap {
    fn append(&self, samples: &[f32]) {
        if let Ok(mut d) = self.dec.lock() {
            d.push_samples(samples);
        }
    }
}

/// Run one decode step on a shared [`VaraDecoder`] (called periodically by `hl2-api`).
///
/// Copies the rolling baseband window under a brief lock, runs the DSP scan
/// without holding the audio-tap mutex, and commits dedup/session state afterwards.
pub fn vara_step(shared: &VaraSharedDecoder, now_ms: u64) -> Result<Vec<VaraMessage>, String> {
    let (window, start_3k, mut worker) = {
        let mut guard = shared
            .lock()
            .map_err(|_| "vara decoder poisoned".to_string())?;
        let Some((win, start)) = guard.take_ready_window() else {
            return Ok(Vec::new());
        };
        let worker = VaraDecoder {
            cfg: guard.cfg.clone(),
            frontend: VaraFrontend::new(guard.cfg.input_rate),
            bb: Vec::new(),
            total_3k: guard.total_3k,
            next_scan_3k: guard.next_scan_3k,
            watches: guard.watches.clone(),
            hinted_levels: guard.hinted_levels.clone(),
            last_caller: guard.last_caller.clone(),
            last_marker: guard.last_marker,
            last_compression: guard.last_compression,
            next_msg_id: guard.next_msg_id,
            active_chat: guard.active_chat.clone(),
            active_xfer: guard.active_xfer.clone(),
            seen: guard.seen.clone(),
            group_delay_samples: guard.group_delay_samples,
        };
        (win, start, worker)
    };

    let msgs = worker.scan_window(&window, start_3k, now_ms);

    if let Ok(mut guard) = shared.lock() {
        guard.hinted_levels = worker.hinted_levels;
        guard.last_caller = worker.last_caller;
        guard.last_marker = worker.last_marker;
        guard.last_compression = worker.last_compression;
        guard.next_msg_id = worker.next_msg_id;
        guard.active_chat = worker.active_chat;
        guard.active_xfer = worker.active_xfer;
        guard.seen = worker.seen;
    }

    Ok(msgs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::demod::RawSampleTap;
    use crate::receiver::vara::call::pack_cq_frame;
    use crate::receiver::vara::control::{modulate_control_48k, unproto_codebook};
    use crate::receiver::vara::frame::{CtrlFormat, pack_data_frame};
    use crate::receiver::vara::fsk::modulate_fsk_48k;
    use crate::receiver::vara::ofdm::modulate_ofdm_48k;
    use crate::receiver::vara::psk::modulate_psk_48k;

    #[test]
    fn offline_monitor_decodes_cq_header_psk_and_ofdm_session() {
        let book = unproto_codebook();
        let cq_ctrl = book.get(CtrlFormat::F0, code::CQ);
        let cq_bytes = pack_cq_frame("K1ABC", Bandwidth::Bw500);

        let hdr = HeaderFrame {
            callsign: "N0CALL-1".to_string(),
            valid: true,
            compression: CompressionMode::Off,
            registered: true,
            offer_level: 10,
            reply_format: CtrlFormat::F2,
            hint: 3,
        };
        let marker = super::super::call::term_marker("N0CALL-1");
        let hdr_raw = hdr.pack(Bandwidth::Bw2300.record(4).frame_bytes());
        let psk_raw = pack_data_frame(
            Bandwidth::Bw2300.record(5).frame_bytes(),
            b"QSO START ON VARA PSK",
            CtrlFormat::F2,
            false,
            2,
            Some(10),
            marker,
        );
        let ofdm_raw = pack_data_frame(
            Bandwidth::Bw2300.record(10).frame_bytes(),
            b"HIGH SPEED OFDM DATA STREAM!",
            CtrlFormat::F2,
            false,
            0,
            None,
            marker,
        );

        let mut audio = vec![0.0_f32; 4_800];
        audio.extend(modulate_control_48k(cq_ctrl, 1));
        audio.extend(vec![0.0_f32; 1_920]);
        audio.extend(modulate_fsk_48k(Bandwidth::Bw500, 15, &[&cq_bytes]));
        audio.extend(vec![0.0_f32; 24_000]);
        audio.extend(modulate_fsk_48k(Bandwidth::Bw2300, 4, &[&hdr_raw]));
        audio.extend(vec![0.0_f32; 24_000]);
        audio.extend(modulate_psk_48k(Bandwidth::Bw2300, 5, &[&psk_raw]));
        audio.extend(vec![0.0_f32; 24_000]);
        audio.extend(modulate_ofdm_48k(Bandwidth::Bw2300, 10, &[&ofdm_raw]));
        audio.extend(vec![0.0_f32; 4_800]);

        let msgs = VaraDecoder::decode_audio_48k(&audio, &[]);
        assert!(
            msgs.iter()
                .any(|m| matches!(&m.event, VaraEvent::Control { code: c, .. } if *c == code::CQ)),
            "missing CQ control in {msgs:?}"
        );
        assert!(
            msgs.iter()
                .any(|m| matches!(&m.event, VaraEvent::Cq(cq) if cq.callsign == "K1ABC")),
            "missing CQ frame in {msgs:?}"
        );
        assert!(
            msgs.iter()
                .any(|m| matches!(&m.event, VaraEvent::Header { header, .. } if header.callsign == "N0CALL-1")),
            "missing Header frame in {msgs:?}"
        );
        assert!(
            msgs.iter()
                .any(|m| m.text.contains("CHAT N0CALL-1")
                    && m.text.contains("QSO START ON VARA PSK")),
            "missing formatted CHAT PSK row in {msgs:?}"
        );
        assert!(
            msgs.iter().any(|m| m.text.contains("OFDM-DQPSK")
                && m.text.contains("HIGH SPEED OFDM DATA STREAM!")),
            "missing formatted OFDM row in {msgs:?}"
        );
    }

    #[test]
    fn bulk_transfer_frames_collapse_under_same_message_id() {
        let mut dec = VaraDecoder::new();
        let f = Bandwidth::Bw2300.record(10).frame_bytes();
        let bin1: Vec<u8> = (0..100).map(|i| (i * 13) as u8).collect();
        let bin2: Vec<u8> = (0..120).map(|i| (i * 17 + 1) as u8).collect();
        let raw1 = pack_data_frame(f, &bin1, CtrlFormat::F2, true, 6, None, 0x5A);
        let raw2 = pack_data_frame(f, &bin2, CtrlFormat::F2, true, 4, Some(12), 0x5A);

        let m1 = dec
            .accept_raw_frame(Bandwidth::Bw2300, 10, &raw1, 2, 3_000, 0.0, 10.0, 1000)
            .expect("first xfer frame");
        let m2 = dec
            .accept_raw_frame(Bandwidth::Bw2300, 10, &raw2, 2, 14_000, 0.0, 11.0, 2000)
            .expect("second xfer frame");

        assert!(m1.msg_id.is_some());
        assert_eq!(
            m1.msg_id, m2.msg_id,
            "consecutive bulk frames should share row id"
        );
        assert!(m1.text.starts_with("XFER "), "m1: {}", m1.text);
        assert!(m2.text.contains("2 frames · 220B comp"), "m2: {}", m2.text);
        assert!(m2.text.contains("LAST→L12"), "m2: {}", m2.text);
    }

    #[test]
    fn live_12khz_tap_decodes_cq_frame() {
        let book = unproto_codebook();
        let cq_ctrl = book.get(CtrlFormat::F0, code::CQ);
        let cq_bytes = pack_cq_frame("VE3XYZ-2", Bandwidth::Bw2300);

        let mut audio48 = vec![0.0_f32; 4_800];
        audio48.extend(modulate_control_48k(cq_ctrl, 1));
        audio48.extend(vec![0.0_f32; 1_920]);
        audio48.extend(modulate_fsk_48k(Bandwidth::Bw500, 15, &[&cq_bytes]));
        audio48.extend(vec![0.0_f32; 96_000]);

        let audio12: Vec<f32> = audio48
            .chunks_exact(4)
            .map(|c| 0.25 * (c[0] + c[1] + c[2] + c[3]))
            .collect();

        let sh = shared();
        let tap = VaraTap::from_shared(sh.clone());
        let mut all_msgs = Vec::new();
        for chunk in audio12.chunks(12_000) {
            tap.append(chunk);
            all_msgs.extend(vara_step(&sh, 1_700_000_000_000).unwrap());
        }
        assert!(
            all_msgs
                .iter()
                .any(|m| matches!(&m.event, VaraEvent::Cq(cq) if cq.callsign == "VE3XYZ-2" && cq.bandwidth == Some(Bandwidth::Bw2300))),
            "expected VE3XYZ-2 CQ via 12 kHz live tap, got {all_msgs:?}"
        );
    }

    #[test]
    fn varac_beacon_and_cq_spot_fields_and_mode() {
        use crate::receiver::vara::payload::VaracBeacon;

        let st = SpotStation::new("K9ABC", "FN31");
        let mk = |event: VaraEvent| VaraMessage {
            event,
            text: String::new(),
            msg_id: None,
            freq_hz: 1_500.0,
            cfo_hz: 0.0,
            snr_db: -4.0,
            slot_ms: 1_700_000_000_000,
            sample_3k: 0,
        };
        let dummy_data = |kind: PayloadKind| {
            mk(VaraEvent::Data {
                bw: Bandwidth::Bw500,
                level: 1,
                iterations: 1,
                frame: ParsedDataFrame {
                    control: ControlByte::from_byte(0),
                    next_level: None,
                    payload: Vec::new(),
                    marker: None,
                },
                kind,
            })
        };

        // VarAC Advanced Beacon spots call + 6-char grid under "VARAC" (SSID stripped).
        let beacon = dummy_data(PayloadKind::VaracBeacon(VaracBeacon {
            callsign: "KD6HWZ-1".into(),
            grid: "CN86QV".into(),
            tag: "20G".into(),
        }));
        assert_eq!(beacon.mode(), "VARAC");
        assert_eq!(
            beacon.spot_fields(&st),
            Some(SpotFields {
                caller: "KD6HWZ".into(),
                locator: "CN86QV".into(),
            })
        );

        // Record-15 CQ spots call with empty locator under "VARAC" (SSID stripped).
        let cq = mk(VaraEvent::Cq(CqPayload {
            callsign: "VE3XYZ-2".into(),
            bandwidth: Some(Bandwidth::Bw500),
        }));
        assert_eq!(cq.mode(), "VARAC");
        assert_eq!(
            cq.spot_fields(&st),
            Some(SpotFields {
                caller: "VE3XYZ".into(),
                locator: String::new(),
            })
        );

        // Self-spots are suppressed (direct, SSID, and portable prefix).
        for self_call in ["K9ABC", "K9ABC-1", "W1AW/K9ABC-2"] {
            let self_cq = mk(VaraEvent::Cq(CqPayload {
                callsign: self_call.into(),
                bandwidth: Some(Bandwidth::Bw500),
            }));
            assert_eq!(self_cq.spot_fields(&st), None, "self call {self_call}");
        }

        // Non-VarAC frames (Header, Control, ChatText, Bulk) do not spot and stay "VARA".
        let hdr = mk(VaraEvent::Header {
            bw: Bandwidth::Bw2300,
            level: 4,
            iterations: 1,
            header: HeaderFrame {
                callsign: "N0CALL".into(),
                valid: true,
                compression: CompressionMode::Off,
                registered: true,
                offer_level: 4,
                reply_format: CtrlFormat::F0,
                hint: 0,
            },
        });
        assert_eq!(hdr.mode(), "VARA");
        assert_eq!(hdr.spot_fields(&st), None);

        let chat = dummy_data(PayloadKind::ChatText("Hello de K1ABC".into()));
        assert_eq!(chat.mode(), "VARA");
        assert_eq!(chat.spot_fields(&st), None);
    }
}
