//! Pick out the callsign of the station a skimmed channel is hearing, and
//! decide whether we are sure enough of it to spot it. Shared by the CW
//! skimmer ([`crate::receiver::cw`]) and the RTTY/PSK one ([`super::digi`]).
//!
//! `looks_like_call` is ported from sdroxide's `sdroxide-skimmer/src/callsign.rs`
//! (GPL-3.0-or-later). Hand-rolled (no regex dep): each whitespace/`/`-delimited
//! token is checked against the general callsign shape (prefix + call-area
//! digit + 1–4 letters).
//!
//! **Evidence, not votes (hl2-rs).** The CW model re-reads a rolling 12 s window
//! every ~4 s, so one transmission of a call turns up in about three decodes.
//! Counting decodes would count the same audio three times. [`CallEvidence`]
//! instead places every call-shaped token on the detector's clock (each
//! decoded character carries its frame position) and treats a token that
//! overlaps an earlier one of the same call as a *re-read* of that
//! occurrence. Only distinct stretches of audio count as independent
//! sightings.
//!
//! Each occurrence also carries:
//!
//! * the decoder's confidence in its weakest character ([`TimedChar::conf`]), so a call read through a coin-flip character does not count as a
//!   clean sighting;
//! * a **role** from its context: after `DE`, after `CQ`/`TEST`, or sent twice
//!   in a row, it is the *sender*; followed by `DE` it is the station being
//!   *called*, which is not transmitting on this frequency at all.
//!
//! [`CallEvidence::verdict`] turns that into a spot decision: the station
//! must have been heard at least twice, at least once as the sender, and no
//! one-character variant of the call (`NM5M` vs `NM5K`) may have comparable
//! support. Weights decay with age so the channel follows a change of
//! transmitting station (the other half of a QSO on the same frequency).
//!
//! **Two ways in.** CW hands over whole re-read windows
//! ([`CallEvidence::add_window`]). RTTY and PSK decode each character exactly
//! once, as a stream ([`CallEvidence::push_stream`]): there are no re-reads to
//! merge and no window edges to distrust, but a call's role can depend on the
//! word *after* it, so the last few words are looked at again as each new one
//! completes.

/// One decoded character, placed on the caller's clock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedChar {
    pub ch: char,
    pub start_ms: f64,
    pub end_ms: f64,
    /// How sure the decoder is of it, 0–1.
    pub conf: f32,
}

/// A character the model was less sure of than this is a busted read: the
/// occurrence is kept (it still names the station in the UI) but is not a
/// clean sighting.
pub const MIN_CONF: f32 = 0.6;
/// Clean independent sightings needed for a spot. Re-reads of the same audio
/// never count twice, however sure each read is: overlapping windows share
/// most of their input, so their agreement is not independent evidence.
const MIN_SIGHTINGS: usize = 2;
/// A one-character variant with at least this share of the leader's score
/// means we cannot tell which is right: hold.
const RIVAL_FRAC: f32 = 1.0 / 3.0;
/// Two reads of the same call are the same audio if their spans overlap, give
/// or take this (ms).
const SAME_AUDIO_SLACK_MS: f64 = 100.0;
/// A call token this close to the start / end of its window may have been cut
/// by it (ms). The start allows a slow word gap (7 units at 10 WPM is 840 ms,
/// less the gap the model itself places); the end stays under the 500 ms of
/// silence the tail read keeps after a station stops, so a call sent last is
/// still read.
const START_EDGE_MS: f64 = 600.0;
const END_EDGE_MS: f64 = 300.0;
/// An occurrence's weight halves every this many ms.
const HALF_LIFE_MS: f64 = 45_000.0;
/// Occurrences older than this are forgotten (ms).
const EXPIRE_MS: f64 = 180_000.0;
/// Role weights in the score.
const SENDER_W: f32 = 1.5;
const NEUTRAL_W: f32 = 1.0;
const ADDRESSEE_W: f32 = 0.25;
/// A busted (low-confidence) occurrence counts this much of a clean one.
const BUSTED_W: f32 = 0.5;

/// What the context says about the station whose call this is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// After `DE`, after `CQ`/`TEST`, or doubled: the station transmitting.
    Sender,
    /// Followed by `DE`: the station being called.
    Addressee,
    Neutral,
}

/// One whitespace/`/`-delimited token of a decode, placed in time.
#[derive(Debug, Clone)]
struct Token {
    text: String,
    start_ms: f64,
    end_ms: f64,
    min_conf: f32,
    mean_conf: f32,
}

/// Split a decode into tokens.
fn tokens(chars: &[TimedChar]) -> Vec<Token> {
    let mut out = Vec::new();
    let mut cur: Vec<TimedChar> = Vec::new();
    for c in chars {
        if c.ch.is_whitespace() || c.ch == '/' {
            out.extend(token_of(&cur));
            cur.clear();
        } else {
            cur.push(*c);
        }
    }
    out.extend(token_of(&cur));
    out
}

/// The token a run of non-delimiter characters makes, if there are any.
fn token_of(cur: &[TimedChar]) -> Option<Token> {
    let (first, last) = (cur.first()?, cur.last()?);
    Some(Token {
        text: cur.iter().map(|c| c.ch).collect(),
        start_ms: first.start_ms,
        end_ms: last.end_ms,
        min_conf: cur.iter().map(|c| c.conf).fold(1.0, f32::min),
        mean_conf: cur.iter().map(|c| c.conf).sum::<f32>() / cur.len() as f32,
    })
}

/// The role context gives the call at `toks[i]`.
fn role_of(toks: &[Token], i: usize) -> Role {
    let text = |j: usize| toks.get(j).map(|t| t.text.as_str());
    let me = toks[i].text.as_str();
    let prev = i.checked_sub(1).and_then(text);
    let next = text(i + 1);
    // "W1AW DE K3LR" / "W1AW W1AW DE K3LR": W1AW is being called.
    if prev != Some("DE") && (next == Some("DE") || (next == Some(me) && text(i + 2) == Some("DE")))
    {
        return Role::Addressee;
    }
    if prev == Some("DE") || prev == Some(me) || next == Some(me) {
        return Role::Sender;
    }
    // "CQ K1ABC", "TEST K1ABC", or one qualifier between ("CQ DX K1ABC",
    // "CQ POTA K1ABC") — but not a second call ("CQ DE NM5M NM5K": the NM5K
    // is a busted repeat, not a CQ).
    let cq = |t: Option<&str>| matches!(t, Some("CQ" | "TEST"));
    let prev2 = i.checked_sub(2).and_then(text);
    if cq(prev) || (cq(prev2) && !prev.is_some_and(looks_like_call)) {
        return Role::Sender;
    }
    Role::Neutral
}

/// One stretch of audio in which a call was read, however many windows read it.
#[derive(Debug, Clone)]
struct Occurrence {
    call: String,
    start_ms: f64,
    end_ms: f64,
    /// Best weakest-character confidence across the reads.
    min_conf: f32,
    /// Best mean confidence across the reads.
    mean_conf: f32,
    /// Windows that read it this way (diagnostic; not independent evidence).
    #[allow(dead_code)]
    reads: u32,
    /// Reads whose context made it the sender / the station called.
    sender_reads: u32,
    addressee_reads: u32,
    /// Decode round that last counted it (one read per window).
    round: u64,
}

impl Occurrence {
    fn role(&self) -> Role {
        use std::cmp::Ordering::*;
        match self.sender_reads.cmp(&self.addressee_reads) {
            Greater => Role::Sender,
            Less => Role::Addressee,
            Equal => Role::Neutral,
        }
    }

    fn clean(&self) -> bool {
        self.min_conf >= MIN_CONF
    }

    fn weight(&self, now_ms: f64) -> f32 {
        let role = match self.role() {
            Role::Sender => SENDER_W,
            Role::Neutral => NEUTRAL_W,
            Role::Addressee => ADDRESSEE_W,
        };
        let clean = if self.clean() { 1.0 } else { BUSTED_W };
        let age = (now_ms - self.end_ms).max(0.0);
        let decay = 0.5f64.powf(age / HALF_LIFE_MS) as f32;
        self.mean_conf * role * clean * decay
    }
}

/// The spot decision for a channel's best call.
#[derive(Debug, Clone, PartialEq)]
pub struct CallVerdict {
    pub call: String,
    /// 0–100, for display and the shadow log.
    pub confidence: u8,
    /// Clean independent sightings.
    pub sightings: usize,
    pub spottable: bool,
    /// Why not, when not spottable.
    pub reason: &'static str,
}

/// Every call a channel's decodes have contained, as time-placed occurrences.
#[derive(Debug, Default, Clone)]
pub struct CallEvidence {
    occ: Vec<Occurrence>,
    round: u64,
    /// Clock of the newest decode, for [`Self::best`].
    last_ms: f64,
    /// Streaming input: the word still being received, and the last few
    /// finished ones (context for [`role_of`]).
    open: Vec<TimedChar>,
    recent: Vec<Token>,
    /// Whether the open word's first character may not be the word's real
    /// start: true until the stream's first delimiter.
    clipped: bool,
}

/// Finished words kept as context for a stream's roles.
const STREAM_CONTEXT: usize = 8;
/// How many of the newest words have their role looked at again when another
/// one completes: a role depends on at most two words after it.
const STREAM_REVISIT: usize = 3;

impl CallEvidence {
    /// Count the callsigns in one decode of a whole window, which began at
    /// `start_ms` and lasted `span_ms` on the caller's clock; `now_ms` is that
    /// clock now.
    pub fn add_window(&mut self, chars: &[TimedChar], start_ms: f64, span_ms: f64, now_ms: f64) {
        self.round += 1;
        self.last_ms = now_ms;
        let toks = tokens(chars);
        for (i, tok) in toks.iter().enumerate() {
            if !looks_like_call(&tok.text) {
                continue;
            }
            // A call cut by either end of the window is read *confidently*
            // wrong (a K6XX whose last X is clipped comes back K6XE at 0.99),
            // so it is not evidence. The next window, or the tail read taken
            // once the station stops, sees it whole.
            if tok.start_ms - start_ms < START_EDGE_MS
                || start_ms + span_ms - tok.end_ms < END_EDGE_MS
            {
                continue;
            }
            let role = role_of(&toks, i);
            let round = self.round;
            let same = self.occ.iter().position(|o| {
                o.call == tok.text
                    && o.round != round
                    && tok.start_ms < o.end_ms + SAME_AUDIO_SLACK_MS
                    && o.start_ms < tok.end_ms + SAME_AUDIO_SLACK_MS
            });
            let o = match same {
                Some(k) => {
                    let o = &mut self.occ[k];
                    o.reads += 1;
                    o.min_conf = o.min_conf.max(tok.min_conf);
                    o.mean_conf = o.mean_conf.max(tok.mean_conf);
                    o.start_ms = tok.start_ms;
                    o.end_ms = tok.end_ms;
                    o
                }
                None => {
                    self.occ.push(Occurrence {
                        call: tok.text.clone(),
                        start_ms: tok.start_ms,
                        end_ms: tok.end_ms,
                        min_conf: tok.min_conf,
                        mean_conf: tok.mean_conf,
                        reads: 1,
                        sender_reads: 0,
                        addressee_reads: 0,
                        round,
                    });
                    self.occ.last_mut().expect("just pushed")
                }
            };
            o.round = round;
            match role {
                Role::Sender => o.sender_reads += 1,
                Role::Addressee => o.addressee_reads += 1,
                Role::Neutral => {}
            }
        }
        self.occ.retain(|o| now_ms - o.end_ms < EXPIRE_MS);
    }

    /// A new transmission is starting on this channel: its first word may be
    /// missing its front.
    pub fn begin_stream(&mut self) {
        self.open.clear();
        self.recent.clear();
        self.clipped = true;
    }

    /// Take one freshly decoded character of a stream. Each is given once, in
    /// order. A word counts when the space after it arrives.
    pub fn push_stream(&mut self, c: TimedChar, now_ms: f64) {
        self.last_ms = now_ms;
        if c.ch.is_whitespace() || c.ch == '/' {
            let clipped = std::mem::replace(&mut self.clipped, false);
            self.close_word(clipped);
        } else if self.open.len() < 32 {
            self.open.push(TimedChar {
                ch: c.ch.to_ascii_uppercase(),
                ..c
            });
        }
    }

    /// The stream stopped. A word still open may have lost its end, so it can
    /// name the station but is not a clean sighting.
    pub fn end_stream(&mut self, now_ms: f64) {
        self.last_ms = now_ms;
        self.close_word(true);
        self.recent.clear();
        self.clipped = true;
    }

    /// Finish the open word and (re)judge the newest few. `cut` marks a word
    /// that may be missing characters.
    fn close_word(&mut self, cut: bool) {
        // PSK31 is prose: "de K1ABC, name Bob". A trailing "?" is kept, since
        // "K1ABC?" is a guess at someone else's call.
        let edge = |c: &TimedChar| matches!(c.ch, ',' | '.' | ':' | ';' | '(' | ')' | '-' | '=');
        while self.open.last().is_some_and(edge) {
            self.open.pop();
        }
        let lead = self.open.iter().take_while(|c| edge(c)).count();
        let word = token_of(&self.open[lead..]);
        self.open.clear();
        let Some(mut word) = word else { return };
        if cut {
            word.min_conf = 0.0;
        }
        self.recent.push(word);
        if self.recent.len() > STREAM_CONTEXT {
            self.recent.remove(0);
        }
        let n = self.recent.len();
        for i in n.saturating_sub(STREAM_REVISIT)..n {
            let tok = &self.recent[i];
            if !looks_like_call(&tok.text) {
                continue;
            }
            let mut role = role_of(&self.recent, i);
            // Contest style: "TU K3LR CQ" is K3LR signing and calling again.
            if role == Role::Neutral
                && self
                    .recent
                    .get(i + 1)
                    .is_some_and(|t| matches!(t.text.trim_end_matches('?'), "CQ" | "QRZ"))
            {
                role = Role::Sender;
            }
            let k = match self
                .occ
                .iter()
                .position(|o| o.call == tok.text && (o.start_ms - tok.start_ms).abs() < 1.0)
            {
                Some(k) => k,
                None => {
                    self.occ.push(Occurrence {
                        call: tok.text.clone(),
                        start_ms: tok.start_ms,
                        end_ms: tok.end_ms,
                        min_conf: tok.min_conf,
                        mean_conf: tok.mean_conf,
                        reads: 1,
                        sender_reads: 0,
                        addressee_reads: 0,
                        round: 0,
                    });
                    self.occ.len() - 1
                }
            };
            // The newest look has the most context, so it replaces the others.
            self.occ[k].sender_reads = u32::from(role == Role::Sender);
            self.occ[k].addressee_reads = u32::from(role == Role::Addressee);
        }
    }

    /// Drop occurrences older than [`EXPIRE_MS`] (a channel nobody is
    /// decoding gets no [`Self::add_window`] to do it).
    pub fn expire(&mut self, now_ms: f64) {
        self.occ.retain(|o| now_ms - o.end_ms < EXPIRE_MS);
    }

    /// Nothing left to remember.
    pub fn is_empty(&self) -> bool {
        self.occ.is_empty()
    }

    /// `(call, score, newest end)` per call, highest score first.
    fn scores(&self, now_ms: f64) -> Vec<(&str, f32, f64)> {
        let mut out: Vec<(&str, f32, f64)> = Vec::new();
        for o in &self.occ {
            let w = o.weight(now_ms);
            match out.iter_mut().find(|e| e.0 == o.call) {
                Some(e) => {
                    e.1 += w;
                    e.2 = e.2.max(o.end_ms);
                }
                None => out.push((o.call.as_str(), w, o.end_ms)),
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.2.total_cmp(&a.2)));
        out
    }

    /// The best-supported call (ties: the most recently read), if any.
    #[cfg(test)]
    pub fn best(&self) -> Option<&str> {
        self.scores(self.last_ms).first().map(|e| e.0)
    }

    /// Whether the best call is safe to spot, and how sure we are of it.
    pub fn verdict(&self, now_ms: f64) -> Option<CallVerdict> {
        let scores = self.scores(now_ms);
        let &(call, score, _) = scores.first()?;
        let rival = scores
            .iter()
            .skip(1)
            .filter(|e| within_one_edit(e.0, call))
            .map(|e| e.1)
            .fold(0.0f32, f32::max);
        let mine: Vec<&Occurrence> = self.occ.iter().filter(|o| o.call == call).collect();
        let clean: Vec<&&Occurrence> = mine.iter().filter(|o| o.clean()).collect();
        let sightings = clean.len();
        let sender = mine.iter().filter(|o| o.role() == Role::Sender).count();
        let addressee = mine.iter().filter(|o| o.role() == Role::Addressee).count();
        let rival_share = if score > 0.0 { rival / score } else { 1.0 };

        let reason = if sightings < MIN_SIGHTINGS {
            "few sightings"
        } else if sender == 0 || addressee > sender {
            "not the sender"
        } else if rival_share >= RIVAL_FRAC {
            "close variant"
        } else {
            ""
        };

        let conf_src: Vec<f32> = if clean.is_empty() {
            mine.iter().map(|o| o.mean_conf).collect()
        } else {
            clean.iter().map(|o| o.mean_conf).collect()
        };
        let mean_conf = conf_src.iter().sum::<f32>() / conf_src.len().max(1) as f32;
        let indep = 1.0 - 0.5f32.powi(sightings.min(8) as i32);
        let role = if sender > 0 && sender >= addressee {
            1.0
        } else {
            0.6
        };
        let confidence = (100.0 * indep * mean_conf * role * (1.0 - rival_share.min(1.0))).round();

        Some(CallVerdict {
            call: call.to_string(),
            confidence: confidence.clamp(0.0, 100.0) as u8,
            sightings,
            spottable: reason.is_empty(),
            reason,
        })
    }
}

/// True if `a` and `b` differ by at most one substitution, insertion or
/// deletion — the shape of a single busted character.
fn within_one_edit(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let (s, l) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    match l.len() - s.len() {
        0 => s.iter().zip(l).filter(|(x, y)| x != y).count() <= 1,
        1 => {
            let i = s.iter().zip(l).take_while(|(x, y)| x == y).count();
            s[i..] == l[i + 1..]
        }
        _ => false,
    }
}

/// True if `tok` matches the general amateur-callsign shape:
/// a 1–2 char prefix containing a letter, a call-area digit, then 1–4 letters.
fn looks_like_call(tok: &str) -> bool {
    if tok.len() < 3 || tok.len() > 6 {
        return false;
    }
    if !tok
        .bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
    {
        return false;
    }
    // No ITU prefix starts with Q (the Q-code series) or with 0/1 (hl2-rs):
    // QRL, QSY-style busts and noise like "0A1B" are not calls.
    if tok.starts_with(['Q', '0', '1']) {
        return false;
    }
    // Suffix = trailing letters (1–4).
    let suffix_len = tok
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_alphabetic())
        .count();
    if !(1..=4).contains(&suffix_len) {
        return false;
    }
    let head = &tok[..tok.len() - suffix_len]; // prefix + call-area digit
    if !head.ends_with(|c: char| c.is_ascii_digit()) {
        return false;
    }
    let prefix = &head[..head.len() - 1];
    if prefix.is_empty() || prefix.len() > 2 {
        return false;
    }
    // A real prefix has at least one letter (rejects "599", "5NN", RST cut numbers).
    prefix.bytes().any(|b| b.is_ascii_uppercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A window's decode, as the CW model gives it: characters by frame.
    #[derive(Clone)]
    struct CharSpan {
        ch: char,
        start_frame: usize,
        end_frame: usize,
        conf: f32,
    }
    #[derive(Clone)]
    struct Decoded {
        frames: usize,
        chars: Vec<CharSpan>,
    }

    /// The characters of `d`, whose window began at `start_ms`, in time.
    fn timed(d: &Decoded, start_ms: f64, span_ms: f64) -> Vec<TimedChar> {
        let ms = span_ms / d.frames.max(1) as f64;
        d.chars
            .iter()
            .map(|c| TimedChar {
                ch: c.ch,
                start_ms: start_ms + c.start_frame as f64 * ms,
                end_ms: start_ms + (c.end_frame + 1) as f64 * ms,
                conf: c.conf,
            })
            .collect()
    }

    fn add_decode(ev: &mut CallEvidence, d: &Decoded, start_ms: f64, span_ms: f64, now_ms: f64) {
        ev.add_window(&timed(d, start_ms, span_ms), start_ms, span_ms, now_ms);
    }

    /// Frames per character / space in [`read`] (~60 ms at 15 ms frames).
    const FPC: usize = 4;
    const FRAME_MS: f64 = 15.0;

    /// A decode of `text`, every character `conf` sure, except characters at
    /// the byte positions in `weak`, which get 0.3.
    fn read_weak(text: &str, conf: f32, weak: &[usize]) -> Decoded {
        let chars: Vec<CharSpan> = text
            .chars()
            .enumerate()
            .map(|(i, ch)| CharSpan {
                ch,
                start_frame: i * FPC,
                end_frame: i * FPC + FPC - 1,
                conf: if weak.contains(&i) { 0.3 } else { conf },
            })
            .collect();
        Decoded {
            frames: text.len() * FPC,
            chars,
        }
    }

    fn read(text: &str) -> Decoded {
        read_weak(text, 0.95, &[])
    }

    /// Feed `text` as heard starting at `at_ms`, inside a window with a
    /// second of silence either side (clear of the edge guards).
    fn feed(ev: &mut CallEvidence, d: &Decoded, at_ms: f64) {
        let pad = 1_000.0;
        let span = d.frames as f64 * FRAME_MS + 2.0 * pad;
        let mut d = d.clone();
        let shift = (pad / FRAME_MS) as usize;
        for c in &mut d.chars {
            c.start_frame += shift;
            c.end_frame += shift;
        }
        d.frames += 2 * shift;
        add_decode(ev, &d, at_ms - pad, span, at_ms - pad + span);
    }

    fn verdict(ev: &CallEvidence) -> CallVerdict {
        ev.verdict(ev.last_ms).expect("a call")
    }

    /// The call a single decode of `text` names.
    fn find_callsign(text: &str) -> Option<String> {
        let mut v = CallEvidence::default();
        feed(&mut v, &read(text), 0.0);
        v.best().map(str::to_string)
    }

    #[test]
    fn rereads_of_the_same_audio_are_one_sighting() {
        // One "DE K1ABC" read by three overlapping windows: three reads, one
        // sighting — not enough to spot.
        let mut ev = CallEvidence::default();
        let d = read("CQ DE K1ABC K");
        for _ in 0..3 {
            feed(&mut ev, &d, 1_000.0);
        }
        let v = verdict(&ev);
        assert_eq!(v.call, "K1ABC");
        assert_eq!(v.sightings, 1);
        assert!(!v.spottable);
        assert_eq!(v.reason, "few sightings");
    }

    #[test]
    fn two_transmissions_make_a_spot() {
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ DE K1ABC K"), 0.0);
        feed(&mut ev, &read("CQ DE K1ABC K"), 8_000.0);
        let v = verdict(&ev);
        assert_eq!(v.sightings, 2);
        assert!(v.spottable, "{v:?}");
    }

    #[test]
    fn a_doubled_call_in_one_transmission_is_two_sightings() {
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ CQ DE K1ABC K1ABC K"), 0.0);
        let v = verdict(&ev);
        assert_eq!(v.sightings, 2);
        assert!(v.spottable, "{v:?}");
    }

    #[test]
    fn the_station_called_is_never_spotted() {
        let mut ev = CallEvidence::default();
        for k in 0..3 {
            feed(&mut ev, &read("W1AW DE K3LR K3LR K"), k as f64 * 10_000.0);
        }
        let v = verdict(&ev);
        assert_eq!(v.call, "K3LR");
        assert!(v.spottable);
        // Even alone, W1AW only ever appears as the addressee.
        let mut ev = CallEvidence::default();
        for k in 0..3 {
            feed(&mut ev, &read("W1AW W1AW DE"), k as f64 * 10_000.0);
        }
        let v = verdict(&ev);
        assert_eq!(v.call, "W1AW");
        assert!(!v.spottable);
        assert_eq!(v.reason, "not the sender");
    }

    #[test]
    fn context_roles() {
        let roles = |text: &str| {
            let toks = tokens(&timed(&read(text), 0.0, 1000.0));
            (0..toks.len())
                .filter(|&i| looks_like_call(&toks[i].text))
                .map(|i| role_of(&toks, i))
                .collect::<Vec<_>>()
        };
        use Role::*;
        assert_eq!(roles("CQ DX K1ABC"), vec![Sender]);
        assert_eq!(roles("TEST K1ABC"), vec![Sender]);
        assert_eq!(roles("CQ DE NM5M NM5K"), vec![Sender, Neutral]);
        assert_eq!(
            roles("W1AW W1AW DE K3LR"),
            vec![Addressee, Addressee, Sender]
        );
        assert_eq!(roles("TU K1ABC 5NN"), vec![Neutral]);
    }

    #[test]
    fn a_call_with_no_sender_context_is_held() {
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("TU K1ABC 5NN"), 0.0);
        feed(&mut ev, &read("TU K1ABC 5NN"), 6_000.0);
        let v = verdict(&ev);
        assert_eq!(v.sightings, 2);
        assert_eq!(v.reason, "not the sender");
    }

    #[test]
    fn one_busted_read_does_not_flip_the_call() {
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ DE NM5M NM5M K"), 0.0);
        feed(&mut ev, &read("CQ DE NM5M NM5K K"), 10_000.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "NM5M");
        assert!(v.spottable, "{v:?}");
    }

    #[test]
    fn an_even_split_between_variants_holds() {
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ DE NM5M NM5M K"), 0.0);
        feed(&mut ev, &read("CQ DE NM5K NM5K K"), 10_000.0);
        let v = verdict(&ev);
        assert!(!v.spottable);
        assert_eq!(v.reason, "close variant");
    }

    #[test]
    fn unsure_characters_do_not_count_as_sightings() {
        let mut ev = CallEvidence::default();
        // "CQ DE K1ABC K1ABC": the 'B' of each call (bytes 9 and 15) is weak.
        feed(
            &mut ev,
            &read_weak("CQ DE K1ABC K1ABC", 0.95, &[9, 15]),
            0.0,
        );
        let v = verdict(&ev);
        assert_eq!(v.call, "K1ABC");
        assert_eq!(v.sightings, 0);
        assert!(!v.spottable);
    }

    #[test]
    fn the_evidence_follows_a_new_sender() {
        // The other half of a QSO on the same frequency takes over.
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ DE W1AW W1AW K"), 0.0);
        for k in 1..=4 {
            feed(&mut ev, &read("W1AW DE K3LR K3LR K"), k as f64 * 15_000.0);
        }
        assert_eq!(ev.best(), Some("K3LR"));
    }

    #[test]
    fn old_occurrences_expire() {
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ DE K1ABC K"), 0.0);
        feed(&mut ev, &read("CQ"), EXPIRE_MS + 10_000.0);
        assert!(ev.is_empty());
    }

    #[test]
    fn a_call_cut_by_the_window_edge_is_ignored() {
        // A second of lead-in, then the call, then `tail` frames to the end.
        let windowed = |tail: usize| {
            let mut d = read("CQ DE K6XE");
            let lead = (1_000.0 / FRAME_MS) as usize;
            for c in &mut d.chars {
                c.start_frame += lead;
                c.end_frame += lead;
            }
            d.frames += lead + tail;
            let span = d.frames as f64 * FRAME_MS;
            (d, span)
        };
        let mut ev = CallEvidence::default();
        // The window ends 90 ms after the clipped call: not evidence.
        let (d, span) = windowed(6);
        add_decode(&mut ev, &d, 0.0, span, span);
        assert!(ev.is_empty());
        // The same read with 400 ms of room after it counts.
        let (d, span) = windowed(27);
        add_decode(&mut ev, &d, 0.0, span, span);
        assert!(!ev.is_empty());
    }

    #[test]
    fn within_one_edit_is_one_busted_character() {
        assert!(within_one_edit("NM5M", "NM5K"));
        assert!(within_one_edit("K1ABC", "K1AB"));
        assert!(within_one_edit("K1AB", "K1ABC"));
        assert!(within_one_edit("W1AW", "W1AW"));
        assert!(!within_one_edit("K1ABC", "K1XYC"));
        assert!(!within_one_edit("K1ABC", "K1A"));
    }

    #[test]
    fn finds_common_calls() {
        assert_eq!(
            find_callsign("CQ CQ DE W1AW W1AW K").as_deref(),
            Some("W1AW")
        );
        assert_eq!(find_callsign("W1AW DE K3LR K").as_deref(), Some("K3LR"));
        assert_eq!(
            find_callsign("TNX QSO OE3JJS/P 73").as_deref(),
            Some("OE3JJS")
        );
        assert_eq!(find_callsign("UP2 9A1A TEST").as_deref(), Some("9A1A"));
        assert_eq!(find_callsign("PY2ABC").as_deref(), Some("PY2ABC"));
    }

    #[test]
    fn rejects_non_calls() {
        assert_eq!(find_callsign("599 TU 73 GL"), None);
        assert_eq!(find_callsign("CQ CQ TEST DE"), None);
        assert_eq!(find_callsign("RANDOM NOISE QRZ"), None);
        assert_eq!(find_callsign(""), None);
        assert_eq!(find_callsign("QA1ABC"), None);
        assert_eq!(find_callsign("0A1B"), None);
        assert_eq!(find_callsign("1A1B"), None);
    }

    /// Stream `text` into `ev`, 100 ms a character, from `at_ms`.
    fn stream(ev: &mut CallEvidence, text: &str, conf: f32, at_ms: f64) -> f64 {
        let mut t = at_ms;
        for ch in text.chars() {
            let c = TimedChar {
                ch,
                start_ms: t,
                end_ms: t + 100.0,
                conf,
            };
            t += 100.0;
            ev.push_stream(c, t);
        }
        t
    }

    fn streamed(text: &str) -> CallEvidence {
        let mut ev = CallEvidence::default();
        ev.begin_stream();
        let t = stream(&mut ev, text, 0.95, 0.0);
        ev.end_stream(t);
        ev
    }

    #[test]
    fn a_streamed_cq_is_spottable() {
        let v = verdict(&streamed("\nCQ TEST K3LR K3LR CQ "));
        assert_eq!((v.call.as_str(), v.sightings), ("K3LR", 2));
        assert!(v.spottable, "{v:?}");
        // PSK31 is sent in lower case, with punctuation.
        let v = verdict(&streamed(" cq cq de k1abc k1abc, pse k "));
        assert_eq!(v.call, "K1ABC");
        assert!(v.spottable, "{v:?}");
    }

    #[test]
    fn a_role_can_come_from_the_word_after() {
        // The station called, and the runner signing with "CQ" after.
        let v = verdict(&streamed(" W1AW W1AW DE "));
        assert!(!v.spottable, "{v:?}");
        let ev = streamed(" N1XX TU K3LR CQ ");
        let k3lr = ev.occ.iter().find(|o| o.call == "K3LR").unwrap();
        assert_eq!(k3lr.role(), Role::Sender);
        let n1xx = ev.occ.iter().find(|o| o.call == "N1XX").unwrap();
        assert_eq!(n1xx.role(), Role::Neutral);
    }

    #[test]
    fn a_streamed_call_that_may_be_cut_is_not_clean() {
        // Joined mid-word ("W" lost from WN3LR), and stopped mid-word.
        let ev = streamed("N3LR TEST DE K1AB");
        assert_eq!(ev.occ.len(), 2);
        assert!(ev.occ.iter().all(|o| !o.clean()));
    }
}
