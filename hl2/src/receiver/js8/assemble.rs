//! Joins the frames of a multi-frame JS8 message.
//!
//! A frame carries only a few words, so js8call sends anything longer as a
//! run of frames, one per cycle at the same frequency, with the `First` and
//! `Last` type bits marking the ends. This follows js8call's receive buffer
//! (`processDecodeEvent.cpp`, `processBufferedActivity.cpp`): frames of one
//! speed within a few Hz of each other belong together, `First` starts over,
//! `Last` completes, and a sender silent for a minute is given up on.
//!
//! Unlike js8call, the text so far is reported after every frame, and what is
//! missing is shown: `…` stands for a lost frame, or for the frames still to
//! come at the end of an unfinished message.
//!
//! See PROTOCOL.md §16.11.

use crate::receiver::js8::msg::{
    DecodedFrame, FRAME_COMPOUND, FRAME_COMPOUND_DIRECTED, FRAME_DIRECTED, FRAME_HEARTBEAT,
    JS8_FIRST, JS8_LAST, checksum16, is_checksummed_cmd,
};
use crate::receiver::js8::params::Mode;

/// A message with no new frame for this long (ms) is abandoned (js8call
/// closes its buffer after a minute too).
const JOIN_GAP_MS: i64 = 60_000;

/// How long (ms) a transmission is remembered to recognise its re-decodes.
const SEEN_MS: i64 = 90_000;

/// Longest message kept, in frames.
const MAX_PARTS: usize = 200;

/// One transmitted frame already reported.
#[derive(Debug)]
struct Seen {
    mode_id: u8,
    start_ms: i64,
    freq_hz: f32,
    message: String,
}

#[derive(Debug)]
struct Part {
    frame: DecodedFrame,
    /// Frames were lost between the previous part and this one.
    gap_before: bool,
}

/// A message under reception.
#[derive(Debug)]
struct Open {
    id: u64,
    mode_id: u8,
    /// Frequency and start time (UTC ms) of the latest frame.
    freq_hz: f32,
    start_ms: i64,
    parts: Vec<Part>,
}

/// The message a frame belongs to, including that frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Joined {
    /// Identifies the message: the same for each of its frames.
    pub id: u64,
    /// The message so far.
    pub text: String,
}

/// Per-decoder joining state, for all speeds.
#[derive(Debug, Default)]
pub struct Assembler {
    seen: Vec<Seen>,
    open: Vec<Open>,
}

impl Assembler {
    /// Take one decoded frame sent at `start_ms` (UTC) in the cycle starting
    /// at `slot_ms`. `None` if that very transmission was reported before:
    /// the decoder looks at each cycle several times. The same text sent
    /// again in a later cycle is a new frame.
    pub fn push(
        &mut self,
        mode: &Mode,
        frame: &DecodedFrame,
        freq_hz: f32,
        slot_ms: u64,
        start_ms: i64,
    ) -> Option<Joined> {
        let cycle = mode.cycle_ms as i64;
        let near = |id: u8, f: f32| id == mode.id && (f - freq_hz).abs() <= mode.join_hz;

        self.seen
            .retain(|s| (start_ms - s.start_ms).abs() <= SEEN_MS);
        if self.seen.iter().any(|s| {
            near(s.mode_id, s.freq_hz)
                && (start_ms - s.start_ms).abs() < cycle / 2
                && s.message == frame.message
        }) {
            return None;
        }
        self.seen.push(Seen {
            mode_id: mode.id,
            start_ms,
            freq_hz,
            message: frame.message.clone(),
        });

        self.open
            .retain(|o| (start_ms - o.start_ms).abs() <= JOIN_GAP_MS + cycle / 2);

        // A heartbeat / CQ is always a whole message.
        let first = frame.flags & JS8_FIRST != 0 || frame.kind == FRAME_HEARTBEAT;
        let last = frame.flags & JS8_LAST != 0 || frame.kind == FRAME_HEARTBEAT;

        // The nearest message this frame could continue: at least half a
        // cycle newer than its latest frame.
        let current = self
            .open
            .iter()
            .enumerate()
            .filter(|(_, o)| near(o.mode_id, o.freq_hz) && start_ms - o.start_ms >= cycle / 2)
            .min_by(|(_, a), (_, b)| {
                (a.freq_hz - freq_hz)
                    .abs()
                    .total_cmp(&(b.freq_hz - freq_hz).abs())
            })
            .map(|(i, _)| i);
        let mut msg = match current.map(|i| self.open.swap_remove(i)) {
            Some(mut open) if !first => {
                let cycles = (start_ms - open.start_ms + cycle / 2) / cycle;
                open.parts.push(Part {
                    frame: frame.clone(),
                    gap_before: cycles > 1,
                });
                open
            }
            _ => Open {
                id: message_id(mode, freq_hz, slot_ms),
                mode_id: mode.id,
                freq_hz,
                start_ms,
                parts: vec![Part {
                    frame: frame.clone(),
                    gap_before: !first,
                }],
            },
        };
        msg.freq_hz = freq_hz;
        msg.start_ms = start_ms;

        let joined = Joined {
            id: msg.id,
            text: render(&msg.parts, last),
        };
        if !last && msg.parts.len() < MAX_PARTS {
            self.open.push(msg);
        }
        Some(joined)
    }
}

/// Unique per first frame, and below 2^53 so JSON clients keep it exact.
fn message_id(mode: &Mode, freq_hz: f32, slot_ms: u64) -> u64 {
    ((slot_ms / 1000) << 17) | ((freq_hz as u64 & 0x1FFF) << 4) | u64::from(mode.id)
}

/// The message text: frames run on as sent (they carry their own spaces).
fn render(parts: &[Part], complete: bool) -> String {
    let mut out = String::new();
    // Where the free text after a checksummed command starts.
    let mut body: Option<usize> = None;
    for (i, part) in parts.iter().enumerate() {
        if part.gap_before {
            out.truncate(out.trim_end().len());
            out.push_str(if i == 0 { "… " } else { " … " });
            body = None;
        }
        let f = &part.frame;
        match f.kind {
            // Names the sender of the frames after it; its grid would read
            // as part of the message.
            FRAME_COMPOUND if i + 1 < parts.len() => {
                out.push_str(&f.callsign);
                out.push_str(": ");
            }
            FRAME_DIRECTED | FRAME_COMPOUND_DIRECTED => {
                // The placeholder for a sender named by the frame before.
                let text = if i > 0 {
                    f.message.strip_prefix("<....>: ").unwrap_or(&f.message)
                } else {
                    &f.message
                };
                out.push_str(text);
                body = f
                    .cmd
                    .as_deref()
                    .is_some_and(is_checksummed_cmd)
                    .then_some(out.len());
            }
            _ => out.push_str(&f.message),
        }
    }
    out.truncate(out.trim_end().len());
    if !complete {
        out.push_str(" …");
    } else if body
        .and_then(|b| out.get(b..))
        .is_some_and(ends_in_valid_checksum)
    {
        out.truncate(out.len() - 4);
    }
    out
}

/// `text` ends in a space and its own 3-character checksum.
fn ends_in_valid_checksum(text: &str) -> bool {
    let text = text.trim_start();
    text.len()
        .checked_sub(4)
        .and_then(|cut| Some((text.get(..cut)?, text.get(cut..)?.strip_prefix(' ')?)))
        .is_some_and(|(msg, sum)| sum == checksum16(msg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::js8::params::{MODE_A, MODE_I};

    /// A cycle start (UTC ms).
    const T0: u64 = 1_700_000_010_000;

    fn frame(kind: u8, flags: u8, message: &str) -> DecodedFrame {
        DecodedFrame {
            kind,
            flags,
            callsign: String::new(),
            to: None,
            grid: None,
            cmd: None,
            num: None,
            bits3: 0,
            is_alt: false,
            text: String::new(),
            message: message.into(),
        }
    }

    fn data(flags: u8, text: &str) -> DecodedFrame {
        frame(DecodedFrame::KIND_DATA_JSC, flags, text)
    }

    fn directed(flags: u8, message: &str, cmd: &str) -> DecodedFrame {
        let mut f = frame(FRAME_DIRECTED, flags, message);
        f.cmd = Some(cmd.into());
        f
    }

    /// Feed `f` in cycle `n`; the text, if reported.
    fn at(a: &mut Assembler, mode: &Mode, n: u64, freq: f32, f: &DecodedFrame) -> Option<Joined> {
        let slot = T0 + n * mode.cycle_ms;
        a.push(mode, f, freq, slot, slot as i64 + 500)
    }

    #[test]
    fn frames_join_until_the_last() {
        let mut a = Assembler::default();
        let m = &MODE_A;
        let one = at(
            &mut a,
            m,
            0,
            1500.0,
            &directed(JS8_FIRST, "K1ABC: W1AW ", ""),
        )
        .unwrap();
        assert_eq!(one.text, "K1ABC: W1AW …");
        // Words split across frames, and the frequency wanders a little.
        let two = at(&mut a, m, 1, 1501.5, &data(0, "GOOD MOR")).unwrap();
        assert_eq!(two.text, "K1ABC: W1AW GOOD MOR …");
        let three = at(&mut a, m, 2, 1503.0, &data(JS8_LAST, "NING")).unwrap();
        assert_eq!(three.text, "K1ABC: W1AW GOOD MORNING");
        assert!(one.id == two.id && two.id == three.id);
        // Complete: what follows is another message.
        let next = at(&mut a, m, 3, 1503.0, &data(JS8_FIRST | JS8_LAST, "73")).unwrap();
        assert_eq!(next.text, "73");
        assert_ne!(next.id, one.id);
    }

    #[test]
    fn redecodes_are_dropped_but_repeats_are_kept() {
        let mut a = Assembler::default();
        let m = &MODE_A;
        assert!(at(&mut a, m, 0, 1500.0, &data(JS8_FIRST, "HA ")).is_some());
        assert_eq!(at(&mut a, m, 0, 1504.0, &data(JS8_FIRST, "HA ")), None);
        // Another station sending the same text in the same cycle.
        assert!(at(&mut a, m, 0, 1800.0, &data(JS8_FIRST, "HA ")).is_some());
        assert_eq!(at(&mut a, m, 0, 1500.0, &data(JS8_FIRST, "HA ")), None);
        // The same words again in the next frame are part of the message.
        let two = at(&mut a, m, 1, 1500.0, &data(JS8_LAST, "HA ")).unwrap();
        assert_eq!(two.text, "HA HA");
    }

    #[test]
    fn stations_and_speeds_do_not_mix() {
        let mut a = Assembler::default();
        at(&mut a, &MODE_A, 0, 1500.0, &data(JS8_FIRST, "ONE "));
        at(&mut a, &MODE_A, 0, 1560.0, &data(JS8_FIRST, "TWO "));
        at(&mut a, &MODE_I, 0, 1500.0, &data(JS8_FIRST, "FAST "));
        let end = data(JS8_LAST, "END");
        assert_eq!(
            at(&mut a, &MODE_A, 1, 1500.0, &end).unwrap().text,
            "ONE END"
        );
        assert_eq!(
            at(&mut a, &MODE_A, 1, 1560.0, &end).unwrap().text,
            "TWO END"
        );
        assert_eq!(
            at(&mut a, &MODE_I, 1, 1500.0, &end).unwrap().text,
            "FAST END"
        );
    }

    #[test]
    fn missing_frames_are_marked() {
        let mut a = Assembler::default();
        let m = &MODE_A;
        // Tuned in after the first frame.
        assert_eq!(
            at(&mut a, m, 0, 1500.0, &data(0, "ORNING ")).unwrap().text,
            "… ORNING …"
        );
        // One cycle not decoded.
        assert_eq!(
            at(&mut a, m, 2, 1500.0, &data(JS8_LAST, "ALL"))
                .unwrap()
                .text,
            "… ORNING … ALL"
        );
        // Silent too long: not the same message.
        at(&mut a, m, 10, 1500.0, &data(JS8_FIRST, "HELLO "));
        assert_eq!(
            at(&mut a, m, 15, 1500.0, &data(0, "THERE ")).unwrap().text,
            "… THERE …"
        );
    }

    #[test]
    fn a_first_frame_starts_over() {
        let mut a = Assembler::default();
        let m = &MODE_A;
        let old = at(&mut a, m, 0, 1500.0, &data(JS8_FIRST, "OLD ")).unwrap();
        let new = at(&mut a, m, 1, 1500.0, &data(JS8_FIRST, "NEW ")).unwrap();
        assert_eq!(new.text, "NEW …");
        assert_ne!(new.id, old.id);
        assert_eq!(
            at(&mut a, m, 2, 1500.0, &data(JS8_LAST, "END"))
                .unwrap()
                .text,
            "NEW END"
        );
    }

    #[test]
    fn heartbeats_stand_alone() {
        let mut a = Assembler::default();
        let hb = frame(FRAME_HEARTBEAT, 0, "N1MM: HB FN42 ");
        assert_eq!(
            at(&mut a, &MODE_A, 0, 1500.0, &hb).unwrap().text,
            "N1MM: HB FN42"
        );
        assert!(a.open.is_empty());
    }

    /// js8call sends a compound sender or addressee as two frames.
    #[test]
    fn compound_calls_read_as_one_line() {
        let mut from = frame(FRAME_COMPOUND, JS8_FIRST, "VE7/K1ABC: FN42 ");
        from.callsign = "VE7/K1ABC".into();
        for second in [
            directed(JS8_LAST, "<....>: W1AW SNR -05 ", "SNR"),
            frame(FRAME_COMPOUND_DIRECTED, JS8_LAST, "W1AW SNR -05 "),
        ] {
            let mut a = Assembler::default();
            at(&mut a, &MODE_A, 0, 1500.0, &from);
            assert_eq!(
                at(&mut a, &MODE_A, 1, 1500.0, &second).unwrap().text,
                "VE7/K1ABC: W1AW SNR -05"
            );
        }
    }

    #[test]
    fn valid_checksum_is_removed() {
        let sum = checksum16("HELLO THERE");
        let run = |tail: &str| {
            let mut a = Assembler::default();
            let m = &MODE_A;
            at(
                &mut a,
                m,
                0,
                1500.0,
                &directed(JS8_FIRST, "K1ABC: W1AW MSG ", "MSG"),
            );
            at(&mut a, m, 1, 1500.0, &data(0, "HELLO "));
            at(&mut a, m, 2, 1500.0, &data(JS8_LAST, tail))
                .unwrap()
                .text
        };
        assert_eq!(run(&format!("THERE {sum}")), "K1ABC: W1AW MSG HELLO THERE");
        // Not the checksum of this text: shown as received.
        assert_eq!(run("THERE NOW"), "K1ABC: W1AW MSG HELLO THERE NOW");
        assert_eq!(run(""), "K1ABC: W1AW MSG HELLO");
    }
}
