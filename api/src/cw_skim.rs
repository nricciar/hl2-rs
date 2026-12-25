//! The per-slot CW skimmer pipeline (part of Auto Decode).
//!
//! When a slot has Auto Decode on and its EP6 window overlaps a CW sub-band
//! (`hl2_common::CW_SEGMENTS`), [`crate::hub`] runs one [`CwSkimTask`] for it:
//! a std thread that reads the slot's [`BasebandRing`] with its own cursor
//! (the same reader loop the auto-decode demod threads use), feeds every block
//! to a [`hl2::receiver::cw::CwSkimmer`], and about once a second broadcasts
//! the slot's spot snapshot as [`WsEvent::CwSpots`] to everyone viewing the
//! radio. Model inference runs on the process-wide DeepCW pool, not here.
//!
//! **Spotting.** Each snapshot's *spottable* stations (see
//! `hl2/src/receiver/cw/callsign.rs` for the confidence gate) pass a
//! per-`(call, band)` 10-minute dedup, then:
//!
//! * `HL2_CW_SPOT_LOG=<path>` appends a CSV row per spot — the **shadow log**,
//!   for checking the gate against RBN or by ear before posting anything;
//! * `HL2_CW_SPOT=1` *also* queues it for PSK Reporter (mode `CW`), and only
//!   when the reporter is enabled (`PSK_CALL`). Off by default.
//!
//! Without the `cw` feature this module is a stub: [`CwSkimTask::spawn`]
//! returns `None`, so the hub needs no `cfg` of its own and the GPL-only
//! default build never links the AGPL model crate.

use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::AtomicU64;

use hl2::receiver::baseband_ring::BasebandRing;

use crate::hub::Fanout;
use crate::pskrep_hook::SharedPsk;

/// A running CW skimmer for one slot. Dropping it stops it (joining the
/// thread) — hand it to `hub::retire` rather than dropping it on a runtime
/// worker.
#[derive(Debug)]
pub struct CwSkimTask {
    #[cfg(feature = "cw")]
    stop: Arc<std::sync::atomic::AtomicBool>,
    #[cfg(feature = "cw")]
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "cw")]
impl CwSkimTask {
    /// Start skimming `slot` (NCO on `nco_hz`), following the hub's DDC rate
    /// in `speed_hz`. `None` if the window holds no CW sub-band (checked at
    /// the widest rate, so a later speed change can still bring one in) or the
    /// model will not load.
    pub fn spawn(
        ring: Arc<StdMutex<BasebandRing>>,
        fanout: Arc<Fanout>,
        slot: u8,
        nco_hz: u32,
        speed_hz: Arc<AtomicU64>,
        pskrep: SharedPsk,
    ) -> Option<Self> {
        use hl2::receiver::cw::{CwSkimmer, max_decoded_from_env, usable_half_span_hz};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};

        let debug = std::env::var("HL2_DEBUG").is_ok();
        if hl2_common::cw_coverage(nco_hz, usable_half_span_hz(384_000)).is_empty() {
            return None;
        }
        let rate = speed_hz.load(Ordering::Relaxed) as u32;
        let mut sk = match CwSkimmer::new(rate, nco_hz, max_decoded_from_env()) {
            Ok(sk) => sk,
            Err(e) => {
                eprintln!("[CW] slot {slot}: skimmer unavailable: {e}");
                return None;
            }
        };
        if debug {
            eprintln!(
                "[CW] slot {slot}: skimming {:?} (nco={nco_hz}, rate={rate})",
                sk.coverage()
            );
        }

        let mut spotter = Spotter::from_env(slot, pskrep);
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let thread = std::thread::Builder::new()
            .name(format!("cw-skim-rx{slot}"))
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                const EMIT_EVERY: Duration = Duration::from_secs(1);
                const BLOCK: usize = 8192;
                let mut iq_buf: Vec<num_complex::Complex<f32>> = Vec::with_capacity(BLOCK);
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
                        sk.set_rate(want);
                        if debug {
                            eprintln!("[CW] slot {slot}: rebound to {want} Hz");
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
                        // Idle: still collect finished decodes.
                        sk.process(&[]);
                        std::thread::sleep(Duration::from_millis(2));
                    } else {
                        cursor += got as u64;
                        sk.process(&iq_buf);
                    }
                    if last_emit.elapsed() >= EMIT_EVERY {
                        last_emit = Instant::now();
                        let detailed = sk.spots_detailed(slot);
                        spotter.offer(&detailed);
                        let spots: Vec<hl2_common::CwSpot> =
                            detailed.into_iter().map(|(s, _)| s).collect();
                        // An empty snapshot is sent once, so a cleared band
                        // clears in the UI, and then not repeated.
                        if !(spots.is_empty() && last_was_empty) {
                            last_was_empty = spots.is_empty();
                            let _ = fanout.send(crate::hub::WsEvent::CwSpots {
                                batch: hl2_common::CwSpotBatch { slot, spots },
                            });
                        }
                    }
                }
            });
        match thread {
            Ok(t) => Some(CwSkimTask {
                stop,
                thread: Some(t),
            }),
            Err(e) => {
                eprintln!("[CW] slot {slot}: spawn skimmer thread: {e}");
                None
            }
        }
    }

    /// Raise the stop flag without joining (the thread stops consuming
    /// baseband at its next check; dropping the task joins it).
    pub fn signal_stop(&self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    fn stop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(feature = "cw")]
impl Drop for CwSkimTask {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(not(feature = "cw"))]
impl CwSkimTask {
    /// Built without the `cw` feature: there is no skimmer.
    pub fn spawn(
        _ring: Arc<StdMutex<BasebandRing>>,
        _fanout: Arc<Fanout>,
        _slot: u8,
        _nco_hz: u32,
        _speed_hz: Arc<AtomicU64>,
        _pskrep: SharedPsk,
    ) -> Option<Self> {
        None
    }

    pub fn signal_stop(&self) {}
}

/// Turns a slot's spottable CW stations into shadow-log rows and (opt-in)
/// PSK Reporter spots, once per `(call, band)` per [`Spotter::DEDUP_SECS`].
#[cfg(feature = "cw")]
struct Spotter {
    slot: u8,
    pskrep: SharedPsk,
    /// `HL2_CW_SPOT_LOG`: where shadow rows go, if anywhere.
    log_path: Option<std::path::PathBuf>,
    /// `HL2_CW_SPOT=1`: post as well as log.
    post: bool,
    /// `(call, band)` → epoch seconds it was last spotted.
    recent: std::collections::HashMap<(String, u32), u64>,
}

#[cfg(feature = "cw")]
impl Spotter {
    /// A CW station is spotted at most this often per band. Longer than the
    /// digital modes' 5 min: a CW run sits on one frequency for hours.
    const DEDUP_SECS: u64 = 600;

    fn from_env(slot: u8, pskrep: SharedPsk) -> Self {
        let log_path = std::env::var_os("HL2_CW_SPOT_LOG")
            .filter(|p| !p.is_empty())
            .map(std::path::PathBuf::from);
        let post = std::env::var("HL2_CW_SPOT").is_ok_and(|v| v.trim() == "1");
        Spotter {
            slot,
            pskrep,
            log_path,
            post,
            recent: Default::default(),
        }
    }

    fn offer(&mut self, spots: &[(hl2_common::CwSpot, hl2::receiver::cw::SpotInfo)]) {
        if self.log_path.is_none() && !self.post {
            return;
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        self.recent
            .retain(|_, &mut t| now.saturating_sub(t) < Self::DEDUP_SECS);
        for (s, info) in spots {
            let Some(call) = s.callsign.as_deref() else {
                continue;
            };
            if !s.spottable {
                continue;
            }
            let key = (call.to_string(), pskrep::band_of(s.freq_hz));
            if self.recent.contains_key(&key) {
                continue;
            }
            self.recent.insert(key, now);

            let posted = self.post
                && self
                    .pskrep
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .spot_raw(pskrep::Spot {
                        caller: call.to_string(),
                        locator: String::new(),
                        freq_hz: s.freq_hz,
                        snr: s.snr_db.clamp(i8::MIN as i16, i8::MAX as i16) as i8,
                        time_epoch: now as u32,
                        mode: "CW".into(),
                    });
            if std::env::var("HL2_DEBUG").is_ok() {
                eprintln!(
                    "[CW] slot {}: spot {call} {} Hz conf {} ({} sightings, ±{:.0} Hz){}",
                    self.slot,
                    s.freq_hz,
                    s.confidence,
                    info.sightings,
                    info.freq_std_hz,
                    if posted { " → PSK Reporter" } else { "" }
                );
            }
            if let Some(path) = &self.log_path {
                if let Err(e) = append_row(path, now, self.slot, s, info, posted) {
                    eprintln!("[CW] shadow log {}: {e}", path.display());
                }
            }
        }
    }
}

/// Append one shadow-log row, writing the header first if the file is new.
#[cfg(feature = "cw")]
fn append_row(
    path: &std::path::Path,
    epoch: u64,
    slot: u8,
    s: &hl2_common::CwSpot,
    info: &hl2::receiver::cw::SpotInfo,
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
            "utc,slot,freq_hz,call,snr_db,wpm,confidence,sightings,freq_std_hz,posted,text"
        )?;
    }
    writeln!(
        f,
        "{},{},{},{},{},{},{},{},{:.1},{},\"{}\"",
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
#[cfg(any(feature = "cw", test))]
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
}

/// The CW sub-band stretches a skimmer on `nco_hz` covers at `speed_hz` — what
/// `SharedState::cw_skimmers` reports. Mirrors `CwSkimmer::coverage`.
pub fn coverage(nco_hz: u32, speed_hz: u32) -> Vec<hl2_common::CwRange> {
    // Same edge guard as `hl2::receiver::cw::usable_half_span_hz` (kept here
    // so the stub build, which cannot see that module, agrees with it).
    hl2_common::cw_coverage(nco_hz, (speed_hz as f64 * 0.45) as u32)
}
