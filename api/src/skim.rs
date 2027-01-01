//! The per-slot skimmer pipeline (part of Auto Decode): CW, RTTY and PSK.
//!
//! When a slot has Auto Decode on and its EP6 window overlaps a stretch of
//! band some skimmer covers (`hl2_common::SkimKind::segments`), [`crate::hub`]
//! runs one [`SkimTask`] for it: a std thread that reads the slot's
//! [`BasebandRing`] with its own cursor (the same reader loop the auto-decode
//! demod threads use) and feeds every block to
//!
//! * a [`DigiSkimmer`] (RTTY and PSK), always;
//! * a `hl2::receiver::cw::CwSkimmer`, with the `cw` feature. Its model runs
//!   on the process-wide DeepCW pool, not here.
//!
//! About once a second it broadcasts the slot's combined spot snapshot as
//! [`WsEvent::SkimSpots`] to everyone viewing the radio.
//!
//! **Spotting.** Each snapshot's *spottable* stations (see
//! `hl2/src/receiver/skim/callsign.rs` for the confidence gate) pass a
//! per-`(call, band, mode)` 10-minute dedup, then:
//!
//! * `HL2_SKIM_SPOT_LOG=<path>` appends a CSV row per spot — the **shadow
//!   log**, for checking the gate against RBN or by ear before posting;
//! * `HL2_SKIM_SPOT=<kinds>` *also* queues the listed kinds (`cw`, `rtty`,
//!   `psk`, comma-separated) for PSK Reporter, and only when the reporter is
//!   enabled (`PSK_CALL`). None by default.
//!
//! `HL2_CW_SPOT_LOG` (CW only, without the `mode` column) and `HL2_CW_SPOT=1`
//! predate the other modes and still work.
//!
//! Everything that depends on the `cw` feature is behind [`Cw`], so the hub
//! needs no `cfg` of its own and a default build never links the AGPL model
//! crate.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use hl2::receiver::baseband_ring::BasebandRing;
use hl2::receiver::skim::SpotInfo;
use hl2::receiver::skim::digi::DigiSkimmer;
use hl2_common::{SkimKind, SkimRange, SkimSpot, SkimSpotBatch, skim_coverage};
use num_complex::Complex;

use crate::hub::{Fanout, WsEvent};
use crate::pskrep_hook::SharedPsk;

/// Half-width of the window the skimmers use, either side of the NCO: the
/// rest is DDC roll-off (`EDGE_FRAC` in both skimmers).
fn half_span_hz(speed_hz: u32) -> u32 {
    (speed_hz as f64 * 0.45) as u32
}

/// The CW skimmer, if this build has one and its model loaded.
#[cfg(feature = "cw")]
struct Cw(hl2::receiver::cw::CwSkimmer);

#[cfg(feature = "cw")]
impl Cw {
    fn new(slot: u8, rate: u32, nco_hz: u32) -> Option<Self> {
        use hl2::receiver::cw::{CwSkimmer, max_decoded_from_env};
        match CwSkimmer::new(rate, nco_hz, max_decoded_from_env()) {
            Ok(sk) => Some(Cw(sk)),
            Err(e) => {
                eprintln!("[SKIM] slot {slot}: CW skimmer unavailable: {e}");
                None
            }
        }
    }

    fn set_rate(&mut self, rate: u32) {
        self.0.set_rate(rate);
    }

    fn set_vetoes(&mut self, hz: &[(f64, f64)]) {
        self.0.set_vetoes(hz);
    }

    /// Feed a block; an empty one only collects finished decodes.
    fn process(&mut self, iq: &[Complex<f32>]) {
        self.0.process(iq);
    }

    fn spots(&self, slot: u8) -> Vec<(SkimSpot, SpotInfo)> {
        self.0.spots_detailed(slot)
    }
}

/// Built without the `cw` feature: there is no CW skimmer.
#[cfg(not(feature = "cw"))]
enum Cw {}

#[cfg(not(feature = "cw"))]
impl Cw {
    fn new(_slot: u8, _rate: u32, _nco_hz: u32) -> Option<Self> {
        None
    }

    fn set_rate(&mut self, _rate: u32) {}

    fn set_vetoes(&mut self, _hz: &[(f64, f64)]) {}

    fn process(&mut self, _iq: &[Complex<f32>]) {}

    fn spots(&self, _slot: u8) -> Vec<(SkimSpot, SpotInfo)> {
        Vec::new()
    }
}

/// The skimmers running on one slot. Dropping it stops them (joining the
/// thread) — hand it to `hub::retire` rather than dropping it on a runtime
/// worker.
#[derive(Debug)]
pub struct SkimTask {
    kinds: Vec<SkimKind>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl SkimTask {
    /// Start skimming `slot` (NCO on `nco_hz`), following the hub's DDC rate
    /// in `speed_hz`. `None` if there is nothing to skim in the window
    /// (checked at the widest rate, so a later speed change can still bring
    /// something in).
    pub fn spawn(
        ring: Arc<StdMutex<BasebandRing>>,
        fanout: Arc<Fanout>,
        slot: u8,
        nco_hz: u32,
        speed_hz: Arc<AtomicU64>,
        pskrep: SharedPsk,
    ) -> Option<Self> {
        let debug = std::env::var("HL2_DEBUG").is_ok();
        let in_reach = |k: &SkimKind| !skim_coverage(*k, nco_hz, half_span_hz(384_000)).is_empty();
        let mut kinds: Vec<SkimKind> = SkimKind::ALL.into_iter().filter(in_reach).collect();
        let rate = speed_hz.load(Ordering::Relaxed) as u32;
        let mut cw = kinds
            .contains(&SkimKind::Cw)
            .then(|| Cw::new(slot, rate, nco_hz))
            .flatten();
        if cw.is_none() {
            kinds.retain(|&k| k != SkimKind::Cw);
        }
        if kinds.is_empty() {
            return None;
        }
        if debug {
            eprintln!("[SKIM] slot {slot}: {kinds:?} (nco={nco_hz}, rate={rate})");
        }

        let mut digi = DigiSkimmer::new(rate, nco_hz);
        let mut spotter = Spotter::from_env(slot, pskrep);
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let thread = std::thread::Builder::new()
            .name(format!("skim-rx{slot}"))
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                const EMIT_EVERY: Duration = Duration::from_secs(1);
                const BLOCK: usize = 8192;
                let mut iq_buf: Vec<Complex<f32>> = Vec::with_capacity(BLOCK);
                let mut cursor: u64 = 0;
                let mut bound_rate = rate;
                let mut last_emit = Instant::now();
                let mut last_was_empty = true;
                loop {
                    if stop2.load(Ordering::Relaxed) {
                        return;
                    }
                    let want = speed_hz.load(Ordering::Relaxed) as u32;
                    if want != bound_rate {
                        bound_rate = want;
                        digi.set_rate(want);
                        if let Some(cw) = &mut cw {
                            cw.set_rate(want);
                        }
                        if debug {
                            eprintln!("[SKIM] slot {slot}: rebound to {want} Hz");
                        }
                    }
                    let got = {
                        let mut g = ring.lock().unwrap_or_else(|p| p.into_inner());
                        let base = g.base_seq();
                        if cursor < base {
                            cursor = base;
                            0
                        } else {
                            g.peek(cursor, &mut iq_buf, BLOCK)
                        }
                    };
                    if got == 0 {
                        // Idle: still collect finished CW decodes.
                        if let Some(cw) = &mut cw {
                            cw.process(&[]);
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    } else {
                        cursor += got as u64;
                        digi.process(&iq_buf);
                        if let Some(cw) = &mut cw {
                            cw.process(&iq_buf);
                        }
                    }
                    if last_emit.elapsed() >= EMIT_EVERY {
                        last_emit = Instant::now();
                        let mut detailed = digi.spots_detailed(slot);
                        if let Some(cw) = &mut cw {
                            // What RTTY/PSK has identified is not Morse.
                            cw.set_vetoes(&digi.occupied());
                            detailed.extend(cw.spots(slot));
                        }
                        spotter.offer(&detailed);
                        let spots: Vec<SkimSpot> = detailed.into_iter().map(|(s, _)| s).collect();
                        // An empty snapshot is sent once, so a cleared band
                        // clears in the UI, and then not repeated.
                        if !(spots.is_empty() && last_was_empty) {
                            last_was_empty = spots.is_empty();
                            let _ = fanout.send(WsEvent::SkimSpots {
                                batch: SkimSpotBatch { slot, spots },
                            });
                        }
                    }
                }
            });
        match thread {
            Ok(t) => Some(SkimTask {
                kinds,
                stop,
                thread: Some(t),
            }),
            Err(e) => {
                eprintln!("[SKIM] slot {slot}: spawn skimmer thread: {e}");
                None
            }
        }
    }

    /// The stretches of band covered with the NCO on `nco_hz` at `speed_hz`:
    /// what `SharedState::skimmers` reports.
    pub fn coverage(&self, nco_hz: u32, speed_hz: u32) -> Vec<SkimRange> {
        self.kinds
            .iter()
            .flat_map(|&k| skim_coverage(k, nco_hz, half_span_hz(speed_hz)))
            .collect()
    }

    /// Raise the stop flag without joining (the thread stops consuming
    /// baseband at its next check; dropping the task joins it).
    pub fn signal_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl Drop for SkimTask {
    fn drop(&mut self) {
        self.signal_stop();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Which skimmed kinds `HL2_SKIM_SPOT` / the older `HL2_CW_SPOT` turn posting
/// on for. Unknown words are reported, not guessed at.
fn post_kinds(list: Option<&str>, cw_spot: Option<&str>) -> Vec<SkimKind> {
    let mut out = Vec::new();
    for word in list.unwrap_or("").split(',').map(str::trim) {
        let kind = SkimKind::ALL
            .into_iter()
            .find(|k| k.label().eq_ignore_ascii_case(word));
        match kind {
            Some(k) => out.push(k),
            None if word.is_empty() => {}
            None => eprintln!("[SKIM] HL2_SKIM_SPOT: {word:?} is not one of cw, rtty, psk"),
        }
    }
    if cw_spot.is_some_and(|v| v.trim() == "1") {
        out.push(SkimKind::Cw);
    }
    out
}

/// Turns a slot's spottable stations into shadow-log rows and (opt-in) PSK
/// Reporter spots, after a short settle hold ([`Spotter::HOLD_SECS`]) and
/// once per `(call, band, mode)` per [`Spotter::DEDUP_SECS`].
struct Spotter {
    slot: u8,
    pskrep: SharedPsk,
    /// `HL2_SKIM_SPOT_LOG`: where every kind's shadow rows go, if anywhere.
    log_path: Option<PathBuf>,
    /// `HL2_CW_SPOT_LOG`: CW only, in its original columns.
    cw_log_path: Option<PathBuf>,
    /// Kinds to post as well as log.
    post: Vec<SkimKind>,
    /// `(call, band, mode)` → when it first became `spottable` (must stay
    /// spottable for [`Self::HOLD_SECS`] before posting/logging, so a follow-up
    /// `599` or competing variant can veto an early mistake).
    pending: std::collections::HashMap<(String, u32, &'static str), Instant>,
    /// `(call, band, mode)` → epoch seconds it was last spotted.
    recent: std::collections::HashMap<(String, u32, &'static str), u64>,
}

impl Spotter {
    /// A station is spotted at most this often per band. Longer than the
    /// slotted digital modes' 5 min: a contest run sits on one frequency for
    /// hours.
    const DEDUP_SECS: u64 = 600;
    /// Settle hold before posting or shadow-logging a newly spottable call.
    const HOLD_SECS: u64 = 5;
    /// Convert 47 Hz skimmer-bin SNR to 2500 Hz PSK Reporter reference
    /// bandwidth (`10 * log10(47 / 2500) ≈ -17.3 dB`).
    const PSKREP_SNR_OFFSET_DB: i16 = 17;

    fn from_env(slot: u8, pskrep: SharedPsk) -> Self {
        let path = |name: &str| {
            std::env::var_os(name)
                .filter(|p| !p.is_empty())
                .map(PathBuf::from)
        };
        let var = |name: &str| std::env::var(name).ok();
        Spotter {
            slot,
            pskrep,
            log_path: path("HL2_SKIM_SPOT_LOG"),
            cw_log_path: path("HL2_CW_SPOT_LOG"),
            post: post_kinds(
                var("HL2_SKIM_SPOT").as_deref(),
                var("HL2_CW_SPOT").as_deref(),
            ),
            pending: Default::default(),
            recent: Default::default(),
        }
    }

    fn offer(&mut self, spots: &[(SkimSpot, SpotInfo)]) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        self.offer_at(spots, now, Instant::now());
    }

    fn offer_at(&mut self, spots: &[(SkimSpot, SpotInfo)], now: u64, mono: Instant) {
        if self.log_path.is_none() && self.cw_log_path.is_none() && self.post.is_empty() {
            return;
        }
        self.recent
            .retain(|_, &mut t| now.saturating_sub(t) < Self::DEDUP_SECS);

        let hold = Duration::from_secs(Self::HOLD_SECS);
        let live_keys: std::collections::HashSet<(String, u32, &'static str)> = spots
            .iter()
            .filter_map(|(s, _)| {
                let call = s.callsign.as_deref().filter(|_| s.spottable)?;
                Some((call.to_string(), pskrep::band_of(s.freq_hz), report_mode(s)))
            })
            .collect();
        // Cancel any pending spot whose station is no longer spottable (e.g.
        // a following `599` flipped it to Addressee or a rival lowered Conf).
        self.pending.retain(|k, _| live_keys.contains(k));

        for (s, info) in spots {
            let Some(call) = s.callsign.as_deref() else {
                continue;
            };
            if !s.spottable {
                continue;
            }
            let mode = report_mode(s);
            let key = (call.to_string(), pskrep::band_of(s.freq_hz), mode);
            if self.recent.contains_key(&key) {
                continue;
            }
            let first = *self.pending.entry(key.clone()).or_insert(mono);
            if mono.duration_since(first) < hold {
                continue;
            }
            self.pending.remove(&key);
            self.recent.insert(key, now);

            let snr_2500 =
                (s.snr_db - Self::PSKREP_SNR_OFFSET_DB).clamp(i8::MIN as i16, i8::MAX as i16) as i8;
            let posted = self.post.contains(&s.mode.kind())
                && self
                    .pskrep
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .spot_raw(pskrep::Spot {
                        caller: call.to_string(),
                        locator: String::new(),
                        freq_hz: s.freq_hz,
                        snr: snr_2500,
                        time_epoch: now as u32,
                        mode: mode.into(),
                    });
            if std::env::var("HL2_DEBUG").is_ok() {
                eprintln!(
                    "[SKIM] slot {}: {mode} spot {call} {} Hz conf {} ({} sightings, ±{:.0} Hz){}",
                    self.slot,
                    s.freq_hz,
                    s.confidence,
                    info.sightings,
                    info.freq_std_hz,
                    if posted { " → PSK Reporter" } else { "" }
                );
            }
            let cw_log = self
                .cw_log_path
                .as_ref()
                .filter(|_| s.mode.kind() == SkimKind::Cw);
            for (path, with_mode) in [(self.log_path.as_ref(), true), (cw_log, false)] {
                let Some(path) = path else { continue };
                if let Err(e) = append_row(path, with_mode, now, self.slot, s, info, posted) {
                    eprintln!("[SKIM] shadow log {}: {e}", path.display());
                }
            }
        }
    }
}

/// The mode name reported with a spot. RTTY is RTTY at any speed; the PSK
/// speeds are modes of their own.
fn report_mode(s: &SkimSpot) -> &'static str {
    match s.mode.kind() {
        SkimKind::Rtty => SkimKind::Rtty.label(),
        _ => s.mode.label(),
    }
}

/// Append one shadow-log row, writing the header first if the file is new.
/// `with_mode` adds the `mode` column after `freq_hz`.
fn append_row(
    path: &Path,
    with_mode: bool,
    epoch: u64,
    slot: u8,
    s: &SkimSpot,
    info: &SpotInfo,
    posted: bool,
) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    if f.metadata()?.len() == 0 {
        writeln!(
            f,
            "utc,slot,freq_hz,{}call,snr_db,wpm,confidence,sightings,freq_std_hz,posted,text",
            if with_mode { "mode," } else { "" }
        )?;
    }
    let mode = if with_mode {
        format!("{},", s.mode.label())
    } else {
        String::new()
    };
    writeln!(
        f,
        "{},{},{},{mode}{},{},{},{},{},{:.1},{},\"{}\"",
        utc_iso(epoch),
        slot,
        s.freq_hz,
        s.callsign.as_deref().unwrap_or(""),
        s.snr_db,
        s.wpm,
        s.confidence,
        info.sightings,
        info.freq_std_hz,
        posted,
        s.text.replace('"', "\"\""),
    )
}

/// `YYYY-MM-DDTHH:MM:SSZ` for epoch seconds (no date crate on the server).
fn utc_iso(epoch: u64) -> String {
    let days = (epoch / 86_400) as i64;
    let secs = epoch % 86_400;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn utc_iso_formats_epoch_seconds() {
        assert_eq!(super::utc_iso(0), "1970-01-01T00:00:00Z");
        assert_eq!(super::utc_iso(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(super::utc_iso(1_798_156_799), "2026-12-24T23:59:59Z");
    }

    #[test]
    fn posting_is_off_unless_asked_for_by_kind() {
        use super::post_kinds;
        use hl2_common::SkimKind::*;
        assert!(post_kinds(None, None).is_empty());
        assert!(post_kinds(Some(""), Some("0")).is_empty());
        assert_eq!(post_kinds(Some("rtty, PSK"), None), vec![Rtty, Psk]);
        assert_eq!(post_kinds(None, Some("1")), vec![Cw]);
        // A yes/no value names no mode, so it posts nothing.
        assert!(post_kinds(Some("1"), None).is_empty());
    }

    #[test]
    fn shadow_log_rows_match_their_header() {
        let path = std::env::temp_dir().join(format!("hl2-skim-log-{}.csv", std::process::id()));
        let spot = hl2_common::SkimSpot {
            id: 1,
            slot: 0,
            mode: hl2_common::SkimMode::Rtty75,
            freq_hz: 14_085_000,
            callsign: Some("K3LR".into()),
            text: "TEST K3LR".into(),
            snr_db: 20,
            wpm: 0,
            active: true,
            confidence: 90,
            spottable: true,
        };
        let info = hl2::receiver::skim::SpotInfo {
            sightings: 2,
            freq_std_hz: 1.0,
            reason: "",
        };
        assert_eq!(super::report_mode(&spot), "RTTY");
        for (with_mode, columns) in [(true, 12), (false, 11)] {
            let _ = std::fs::remove_file(&path);
            super::append_row(&path, with_mode, 0, 0, &spot, &info, false).unwrap();
            let text = std::fs::read_to_string(&path).unwrap();
            let counts: Vec<usize> = text.lines().map(|l| l.split(',').count()).collect();
            assert_eq!(counts, vec![columns; 2], "{text}");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn spotter_holds_for_five_seconds_and_converts_snr_to_2500hz() {
        use super::*;
        let mut psk = crate::pskrep_hook::Pskrep::from_env();
        psk.station.callsign = "K9ABC".into();
        psk.enabled = true;
        let psk = Arc::new(StdMutex::new(psk));
        let path = std::env::temp_dir().join(format!("hl2-skim-hold-{}.csv", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let mut sp = Spotter {
            slot: 0,
            pskrep: psk.clone(),
            log_path: Some(path.clone()),
            cw_log_path: None,
            post: vec![SkimKind::Cw],
            pending: Default::default(),
            recent: Default::default(),
        };
        let mk = |call: &str, spottable: bool| {
            (
                SkimSpot {
                    id: 1,
                    slot: 0,
                    mode: hl2_common::SkimMode::Cw,
                    freq_hz: 14_025_000,
                    callsign: Some(call.into()),
                    text: format!("CQ DE {call} {call} K"),
                    snr_db: 22,
                    wpm: 25,
                    active: true,
                    confidence: if spottable { 92 } else { 70 },
                    spottable,
                },
                SpotInfo {
                    sightings: 2,
                    freq_std_hz: 3.0,
                    reason: if spottable { "" } else { "close variant" },
                },
            )
        };

        let t0 = Instant::now();
        // First seen at t=0: held (neither posted nor shadow-logged).
        sp.offer_at(&[mk("K1ABC", true)], 1_700_000_000, t0);
        assert!(psk.lock().unwrap().reporter.is_empty());
        assert!(!path.exists());

        // Vetoed at t=3s: cancelled!
        sp.offer_at(
            &[mk("K1ABC", false)],
            1_700_000_003,
            t0 + Duration::from_secs(3),
        );
        sp.offer_at(
            &[mk("K1ABC", true)],
            1_700_000_006,
            t0 + Duration::from_secs(6),
        );
        assert!(
            psk.lock().unwrap().reporter.is_empty(),
            "hold must restart after veto"
        );

        // Still spottable 5s later (t=11s): posts with 2500 Hz SNR (22 - 17 = 5 dB) and logs.
        sp.offer_at(
            &[mk("K1ABC", true)],
            1_700_000_011,
            t0 + Duration::from_secs(11),
        );
        let queued = psk.lock().unwrap().reporter.drain();
        assert_eq!(queued.len(), 1);
        assert_eq!(queued[0].caller, "K1ABC");
        assert_eq!(queued[0].snr, 5);
        assert!(path.exists());
        let _ = std::fs::remove_file(&path);
    }

    /// "CQ TEST K3LR K3LR CQ " in 45.45-baud, 170 Hz RTTY `off_hz` above the
    /// NCO at 48 kHz, as the HL2 sends it (inverted), over a little noise.
    fn rtty_iq(off_hz: f64) -> Vec<num_complex::Complex<f32>> {
        // Baudot: LTRS, C Q space T E S T space, K FIGS 3 LTRS L R space…
        const CALL: [u8; 7] = [15, 27, 1, 31, 18, 10, 4];
        let mut codes = vec![31, 31, 31, 14, 23, 4, 16, 1, 5, 16, 4];
        codes.extend(CALL.iter().chain(&CALL));
        codes.extend([14, 23, 4, 31, 31, 31]);
        let bit = 48_000.0 / 45.45;
        let (mut out, mut ph, mut end) = (Vec::new(), 0.0f64, 0.0f64);
        let mut seed = 1u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let mut tone = |level: f32, mark: bool, samples: f64| {
            end += samples;
            let hz = off_hz + if mark { 85.0 } else { -85.0 };
            while (out.len() as f64) < end {
                ph = (ph - std::f64::consts::TAU * hz / 48_000.0) % std::f64::consts::TAU;
                let n = num_complex::Complex::new(noise(), noise()) * 0.1;
                out.push((num_complex::Complex::from_polar(level, ph as f32) + n) * 1e-5);
            }
        };
        tone(0.0, true, 48_000.0);
        for c in codes {
            tone(1.0, false, bit);
            for i in 0..5 {
                tone(1.0, (c >> i) & 1 == 1, bit);
            }
            tone(1.0, true, 1.5 * bit);
        }
        tone(0.0, true, 24_000.0);
        out
    }

    /// Ring → thread → broadcast, without the `cw` feature's help.
    #[test]
    fn a_station_in_the_ring_comes_out_as_an_event() {
        use super::*;
        let ring = Arc::new(StdMutex::new(BasebandRing::new(1 << 16)));
        let fanout = Arc::new(Fanout::new());
        let mut sub = fanout.subscribe();
        let speed = Arc::new(AtomicU64::new(48_000));
        let psk = Arc::new(StdMutex::new(crate::pskrep_hook::Pskrep::from_env()));
        let nco = 14_090_000;
        assert!(
            SkimTask::spawn(
                ring.clone(),
                fanout.clone(),
                1,
                9_600_000,
                speed.clone(),
                psk.clone()
            )
            .is_none(),
            "nothing to skim on a broadcast band"
        );
        let task = SkimTask::spawn(ring.clone(), fanout, 1, nco, speed, psk).expect("a task");
        let cov = task.coverage(nco, 48_000);
        assert!(cov.iter().any(|r| r.kind == SkimKind::Rtty));
        assert!(cov.iter().any(|r| r.kind == SkimKind::Psk));

        let mut heard = None;
        for block in rtty_iq(3_000.0).chunks(4_096) {
            // Faster than real time, but not so fast the ring drops any.
            ring.lock().unwrap().push(block);
            std::thread::sleep(Duration::from_millis(20));
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while heard.is_none() && Instant::now() < deadline {
            while let Ok(ev) = sub.control.try_recv() {
                if let WsEvent::SkimSpots { batch } = ev {
                    heard = batch.spots.into_iter().find(|s| s.callsign.is_some());
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let s = heard.expect("the station was not reported");
        assert_eq!(s.callsign.as_deref(), Some("K3LR"));
        assert_eq!(s.mode, hl2_common::SkimMode::Rtty45);
        assert!(s.freq_hz.abs_diff(nco + 3_085) <= 4, "{s:?}");
    }
}
