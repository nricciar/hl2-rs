//! What a [`Mode::Rade`](super::Mode::Rade) receiver reports beside its audio:
//! one live-updating [`RadeMessage`] per over, with the callsign RADE V2
//! streams under the speech.
//!
//! The demodulator ([`demod::rade`](super::demod::rade)) runs the decoder and
//! feeds a [`RadeLog`]; `hl2-api` drains it. See PROTOCOL.md §16.15.

use std::sync::{Arc, Mutex};

use hl2_common::{DecodedMessage, SpotFields, SpotStation};
use hl2_rade::{RadeEvent, RadeStatus};

/// The audio rate of decoded RADE speech (Hz).
pub const RADE_AUDIO_RATE_HZ: u32 = hl2_rade::SPEECH_RATE_HZ;
/// Where the signal sits in the USB passband (Hz).
pub const RADE_CENTER_HZ: f32 = 1_500.0;

/// An over shorter than this without a callsign is taken for a false lock on
/// noise and not reported.
const MIN_OVER_MS: u64 = 1_500;
/// How often a live row is refreshed.
const UPDATE_MS: u64 = 1_000;
/// Undrained messages kept. Rows are merged by id, so this is this many overs.
const MAX_PENDING: usize = 32;

/// One over, or a mistuned signal. Sent again with the same id as it develops.
#[derive(Debug, Clone, PartialEq)]
pub struct RadeMessage {
    /// The far end's callsign, once decoded.
    pub callsign: Option<String>,
    pub text: String,
    pub snr_db: f32,
    /// Tuning error (Hz). Zero for a mistuned signal: only its direction is known.
    pub offset_hz: f32,
    /// When the over started (ms since the Unix epoch); also the row's id.
    pub start_ms: u64,
}

impl DecodedMessage for RadeMessage {
    fn freq_hz(&self) -> f32 {
        RADE_CENTER_HZ + self.offset_hz
    }
    fn dt_sec(&self) -> f32 {
        0.0
    }
    fn snr_db(&self) -> f32 {
        self.snr_db
    }
    fn slot_ms(&self) -> u64 {
        self.start_ms
    }
    fn mode(&self) -> &'static str {
        "RADE"
    }
    fn display(&self) -> &str {
        &self.text
    }
    fn message_id(&self) -> Option<u64> {
        Some(self.start_ms)
    }
    /// Never spotted: RADE reception is only logged.
    fn spot_fields(&self, _: &SpotStation) -> Option<SpotFields> {
        None
    }
}

#[derive(Debug)]
struct Over {
    start_ms: u64,
    updated_ms: u64,
    callsign: Option<String>,
    snr_db: f32,
    offset_hz: f32,
}

impl Over {
    fn message(&self, now_ms: u64, ended: Option<bool>) -> RadeMessage {
        let who = self.callsign.as_deref().unwrap_or("(no callsign yet)");
        let secs = now_ms.saturating_sub(self.start_ms) / 1000;
        let state = match ended {
            None => "",
            Some(true) => ", over",
            Some(false) => ", signal lost",
        };
        RadeMessage {
            callsign: self.callsign.clone(),
            text: format!("{who}: voice {secs} s{state}"),
            snr_db: self.snr_db,
            offset_hz: self.offset_hz,
            start_ms: self.start_ms,
        }
    }
}

/// Turns the decoder's events into log rows.
#[derive(Debug, Default)]
pub struct RadeLog {
    over: Option<Over>,
    /// Direction and start of the mistuned signal being reported.
    mistuned: Option<(i8, u64)>,
    last_id: u64,
    pending: Vec<RadeMessage>,
}

/// A [`RadeLog`] shared between the demod thread and its reader.
pub type RadeMonitor = Arc<Mutex<RadeLog>>;

impl RadeLog {
    /// Account for `events` and the receiver's condition at `now_ms`.
    pub fn update(&mut self, now_ms: u64, status: RadeStatus, events: &[RadeEvent]) {
        for e in events {
            match e {
                RadeEvent::Synced => {
                    // Still open only if the receiver was rebuilt mid-over.
                    if let Some(o) = self.over.take()
                        && o.callsign.is_some()
                    {
                        self.push(o.message(now_ms, Some(false)));
                    }
                    let start_ms = self.new_id(now_ms);
                    self.over = Some(Over {
                        start_ms,
                        updated_ms: start_ms,
                        callsign: None,
                        snr_db: status.snr_db,
                        offset_hz: status.freq_offset_hz,
                    });
                }
                RadeEvent::Text(t) => {
                    if let Some(o) = self.over.as_mut()
                        && o.callsign.as_deref() != Some(t)
                    {
                        o.callsign = Some(t.clone());
                        let m = o.message(now_ms, None);
                        self.push(m);
                    }
                }
                RadeEvent::Ended { end_of_over } => {
                    if let Some(o) = self.over.take()
                        && (o.callsign.is_some()
                            || now_ms.saturating_sub(o.start_ms) >= MIN_OVER_MS)
                    {
                        self.push(o.message(now_ms, Some(*end_of_over)));
                    }
                }
            }
        }
        if let Some(o) = self.over.as_mut()
            && status.synced
            && now_ms.saturating_sub(o.updated_ms) >= UPDATE_MS
        {
            o.updated_ms = now_ms;
            o.snr_db = status.snr_db;
            o.offset_hz = status.freq_offset_hz;
            if now_ms.saturating_sub(o.start_ms) >= MIN_OVER_MS || o.callsign.is_some() {
                let m = o.message(now_ms, None);
                self.push(m);
            }
        }
        self.update_mistuned(now_ms, status);
    }

    fn update_mistuned(&mut self, now_ms: u64, status: RadeStatus) {
        if status.mistune == 0 {
            self.mistuned = None;
            return;
        }
        if self.mistuned.is_some_and(|(d, _)| d == status.mistune) {
            return;
        }
        // A change of direction corrects the row already there.
        let start_ms = match self.mistuned {
            Some((_, id)) => id,
            None => self.new_id(now_ms),
        };
        self.mistuned = Some((status.mistune, start_ms));
        let way = if status.mistune > 0 { "up" } else { "down" };
        self.push(RadeMessage {
            callsign: None,
            text: format!("Signal off frequency by more than 31 Hz: tune {way}"),
            snr_db: status.snr_db,
            offset_hz: 0.0,
            start_ms,
        });
    }

    /// The time as a row id, nudged if two rows start in the same millisecond.
    fn new_id(&mut self, now_ms: u64) -> u64 {
        self.last_id = now_ms.max(self.last_id + 1);
        self.last_id
    }

    fn push(&mut self, m: RadeMessage) {
        self.pending.retain(|p| p.start_ms != m.start_ms);
        if self.pending.len() == MAX_PENDING {
            self.pending.remove(0);
        }
        self.pending.push(m);
    }

    /// Take the rows that are new or have changed since the last call.
    pub fn drain(&mut self) -> Vec<RadeMessage> {
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T0: u64 = 1_800_000_000_000;

    fn synced(snr_db: f32) -> RadeStatus {
        RadeStatus {
            synced: true,
            snr_db,
            freq_offset_hz: 4.0,
            ..Default::default()
        }
    }

    #[test]
    fn an_over_is_one_row_that_develops() {
        let mut log = RadeLog::default();
        log.update(T0, synced(3.0), &[RadeEvent::Synced]);
        log.update(T0 + 1_000, synced(5.0), &[]);
        assert!(
            log.drain().is_empty(),
            "too early to tell from a false lock"
        );
        log.update(T0 + 2_000, synced(6.0), &[]);
        let rows = log.drain();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].text, "(no callsign yet): voice 2 s");
        assert_eq!((rows[0].snr_db, rows[0].freq_hz()), (6.0, 1_504.0));

        let call = RadeEvent::Text("K1ABC".into());
        log.update(T0 + 5_000, synced(7.0), &[call.clone()]);
        log.update(T0 + 9_000, synced(7.0), &[call]);
        let end = RadeEvent::Ended { end_of_over: true };
        log.update(T0 + 12_000, RadeStatus::default(), &[end]);
        let rows = log.drain();
        assert_eq!(rows.len(), 1, "updates of one over are merged: {rows:?}");
        assert_eq!(rows[0].text, "K1ABC: voice 12 s, over");
        assert_eq!(rows[0].snr_db, 7.0, "the level before the end, not after");
        assert_eq!(rows[0].message_id(), Some(T0));
    }

    #[test]
    fn a_brief_false_lock_is_not_reported() {
        let mut log = RadeLog::default();
        log.update(T0, synced(-5.0), &[RadeEvent::Synced]);
        let end = RadeEvent::Ended { end_of_over: false };
        log.update(T0 + 900, RadeStatus::default(), &[end]);
        assert!(log.drain().is_empty());
    }

    #[test]
    fn a_mistuned_signal_says_which_way_to_tune_once() {
        let mut log = RadeLog::default();
        let off = |mistune| RadeStatus {
            mistune,
            ..Default::default()
        };
        log.update(T0, off(1), &[]);
        log.update(T0 + 20, off(1), &[]);
        let rows = log.drain();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].text.ends_with("tune up"));
        log.update(T0 + 40, off(-1), &[]);
        let rows = log.drain();
        assert!(rows[0].text.ends_with("tune down"));
        assert_eq!(rows[0].message_id(), Some(T0));
    }

    #[test]
    fn nothing_is_ever_spotted() {
        let mut log = RadeLog::default();
        let text = RadeEvent::Text("K1ABC".into());
        log.update(T0, synced(9.0), &[RadeEvent::Synced, text]);
        let rows = log.drain();
        assert_eq!(rows[0].callsign.as_deref(), Some("K1ABC"));
        assert_eq!(rows[0].spot_fields(&SpotStation::new("W1AW", "FN31")), None);
    }
}
