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
//! **Per-character Bayesian consensus & encoding-space awareness.** Each
//! occurrence keeps its per-character confidences ([`TimedChar::conf`]) and
//! its contextual **role** (sender / addressee / neutral). [`CallEvidence::verdict`]
//! evaluates the leading callsign character-by-character:
//!
//! * Every independent read of position `j` shrinks the residual uncertainty
//!   at that slot (`∏ (1 - eff_conf)`), with a single-read certainty cap so
//!   one decode can never spot on its own. Clean channels spot as soon as two
//!   clean reads agree (≥ 90%); unrelated non-addressee trash raises the
//!   single-read error floor so noisy channels wait for more reads, without
//!   ever drowning out a clear repeating station.
//! * Near-misses — judged in the mode's actual **encoding space** (Morse
//!   element edit distance for CW, catching 0-element pause-shift pairs like
//!   `K1ABC`↔`K1WSC`; 5-bit ITA2 distance for RTTY; Varicode bit distance for
//!   PSK) — align to the leader: matching character positions corroborate it,
//!   while disagreeing positions contest that exact slot via a z-score
//!   posterior (distinguishing `5 vs 1+1+1` scattered typos from `5 vs 3`
//!   systematic ambiguity).
//! * Broken non-call tokens that match an already-heard callsign in encoding
//!   space (CW short-pause splits like `K1A BC` → `K1ABC`; RTTY missed
//!   `LTRS`/`FIGS` shifts like `KELR` → `K3LR`) are recovered as corroborating
//!   sightings without ever inventing an unseen callsign.
//! * A station is spottable once it has sender context and its calibrated
//!   0–100 confidence clears [`MIN_SPOT_CONF`] (default 90, overridable via
//!   `HL2_SKIM_MIN_CONF`).

use std::sync::OnceLock;

use hl2_common::SkimKind;

/// One decoded character, placed on the caller's clock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedChar {
    pub ch: char,
    pub start_ms: f64,
    pub end_ms: f64,
    /// How sure the decoder is of it, 0–1.
    pub conf: f32,
}

/// A character the decoder was less sure of than this is a busted read: the
/// occurrence is kept (it still names the station in the UI and its confident
/// letters can corroborate) but it is not a clean whole-call sighting.
pub const MIN_CONF: f32 = 0.6;
/// Default calibrated confidence (0–100) required for a call to be spottable.
/// Overridable via `HL2_SKIM_MIN_CONF`.
pub const MIN_SPOT_CONF: u8 = 90;
/// Clean independent sightings normally expected before a spot. (A single
/// whole sighting can also reach [`MIN_SPOT_CONF`] only if corroborated by
/// recovered/near-miss audio on every character.)
const MIN_SIGHTINGS: usize = 2;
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
/// An occurrence's ranking weight halves every this many ms (lets the channel
/// follow a change of transmitting station during a QSO).
const HALF_LIFE_MS: f64 = 45_000.0;
/// Consensus evidence stays at full weight for this long (ms) before decaying
/// with [`CONSENSUS_HALF_LIFE_MS`], so a 30 s CQ run isn't penalised.
const CONSENSUS_FLAT_MS: f64 = 30_000.0;
const CONSENSUS_HALF_LIFE_MS: f64 = 60_000.0;
/// Occurrences older than this are forgotten (ms).
const EXPIRE_MS: f64 = 180_000.0;
/// Role weights in candidate ranking (`scores`).
const SENDER_W: f32 = 1.5;
const NEUTRAL_W: f32 = 1.0;
const ADDRESSEE_W: f32 = 0.25;
/// A busted (low-confidence) occurrence counts this much of a clean one in
/// candidate ranking.
const BUSTED_W: f32 = 0.5;
/// Base single-read per-character error floor on a spotless channel (`0.13` →
/// single clean read caps at `0.87`, two clean reads hit `~90–95%`).
const BASE_CHAR_ERR: f32 = 0.13;
/// Additional single-read error floor scaled by channel trash ratio
/// (`trash / (leader + trash)`): noisy channels need more reads without
/// drowning out a repeating station.
const TRASH_ERR_SCALE: f32 = 0.25;
/// Weight discount for matching characters contributed by an aligned near-miss.
const NEAR_MATCH_SCALE: f32 = 0.80;
/// Weight discount for a recovered broken token (CW split / RTTY shift slip).
const CORROB_SCALE: f32 = 0.90;
/// Weight given to scattered secondary rivals (beyond the strongest single
/// rival character at a slot) when computing disagreement.
const SCATTER_RIVAL_W: f32 = 0.35;
/// Logistic steepness for per-slot disagreement z-score `σ(DISAGREE_K * z)`.
const DISAGREE_K: f32 = 2.7;
/// Maximum gap (ms) between two CW tokens to treat them as a single call
/// accidentally split by a slightly long inter-character pause.
const CW_SPLIT_GAP_MS: f64 = 600.0;
/// Maximum unmatched non-call tokens kept for order-independent recovery.
const MAX_UNMATCHED: usize = 32;

/// Minimum confidence for a call to be spottable: `HL2_SKIM_MIN_CONF` (1–100)
/// if set and valid, else [`MIN_SPOT_CONF`] (90).
pub fn min_spot_conf() -> u8 {
    static VAL: OnceLock<u8> = OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("HL2_SKIM_MIN_CONF")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .filter(|&n| (1..=100).contains(&n))
            .unwrap_or(MIN_SPOT_CONF)
    })
}

/// What the context says about the station whose call this is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// After `DE`, after `CQ`/`TEST`, doubled, or followed by a turn/CQ cue:
    /// the station transmitting.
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
    char_confs: Vec<f32>,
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
    let char_confs: Vec<f32> = cur.iter().map(|c| c.conf.clamp(0.0, 1.0)).collect();
    let min_conf = char_confs.iter().copied().fold(1.0, f32::min);
    let mean_conf = char_confs.iter().sum::<f32>() / char_confs.len() as f32;
    Some(Token {
        text: cur.iter().map(|c| c.ch).collect(),
        start_ms: first.start_ms,
        end_ms: last.end_ms,
        min_conf,
        mean_conf,
        char_confs,
    })
}

/// Words that are protocol keywords/prosigns rather than parts of a split or
/// shift-slipped callsign.
fn is_keyword(t: &str) -> bool {
    matches!(
        t.trim_end_matches('?'),
        "CQ" | "DE"
            | "TEST"
            | "QRZ"
            | "PSE"
            | "TU"
            | "TNX"
            | "TKS"
            | "K"
            | "KN"
            | "BK"
            | "SK"
            | "AR"
            | "BT"
            | "5NN"
            | "599"
            | "59"
            | "73"
            | "88"
            | "RR"
            | "RRR"
            | "NAME"
            | "QTH"
            | "RST"
            | "AGN"
            | "UR"
            | "MY"
            | "HR"
            | "FB"
            | "OM"
            | "YL"
            | "ES"
            | "GL"
            | "VY"
            | "HI"
            | "OK"
            | "NO"
            | "YES"
            | "DX"
            | "POTA"
            | "SOTA"
    )
}

/// The role context gives a call token flanked by `(prev2, prev, next, next2)`.
fn role_from_neighbors(
    me: &str,
    prev2: Option<&str>,
    prev: Option<&str>,
    next: Option<&str>,
    next2: Option<&str>,
) -> Role {
    // "W1AW DE K3LR" / "W1AW W1AW DE K3LR": W1AW is being called.
    if prev != Some("DE") && (next == Some("DE") || (next == Some(me) && next2 == Some("DE"))) {
        return Role::Addressee;
    }
    if prev == Some("DE") || prev == Some(me) || next == Some(me) {
        return Role::Sender;
    }
    // "CQ K1ABC", "TEST K1ABC", or one qualifier between ("CQ DX K1ABC",
    // "CQ POTA K1ABC") — but not a second call ("CQ DE NM5M NM5K": the NM5K
    // is a busted repeat, not a CQ).
    let cq = |t: Option<&str>| matches!(t, Some("CQ" | "TEST"));
    if cq(prev) || (cq(prev2) && !prev.is_some_and(looks_like_call)) {
        return Role::Sender;
    }
    // Closing / turn-over cues right after a call ("TU K3LR CQ", "TU K1ABC K",
    // "K1ABC PSE K", "K1ABC TEST").
    if next.is_some_and(|t| {
        matches!(
            t.trim_end_matches('?'),
            "CQ" | "QRZ" | "TEST" | "K" | "KN" | "PSE" | "BK" | "SK" | "AR"
        )
    }) {
        return Role::Sender;
    }
    Role::Neutral
}

/// The role context gives the call at `toks[i]`.
fn role_of(toks: &[Token], i: usize) -> Role {
    let text = |j: usize| toks.get(j).map(|t| t.text.as_str());
    role_from_neighbors(
        toks[i].text.as_str(),
        i.checked_sub(2).and_then(text),
        i.checked_sub(1).and_then(text),
        text(i + 1),
        text(i + 2),
    )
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
    /// Best per-character confidence across the reads (one per char in `call`).
    char_confs: Vec<f32>,
    /// True if recovered from a broken non-call token (CW split / RTTY shift
    /// slip): corroborates an already-heard call, never invents one alone.
    corroboration_only: bool,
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
        let corrob = if self.corroboration_only {
            CORROB_SCALE
        } else {
            1.0
        };
        let age = (now_ms - self.end_ms).max(0.0);
        let decay = 0.5f64.powf(age / HALF_LIFE_MS) as f32;
        self.mean_conf * role * clean * corrob * decay
    }

    fn consensus_decay(&self, now_ms: f64) -> f32 {
        let age = (now_ms - self.end_ms).max(0.0);
        if age <= CONSENSUS_FLAT_MS {
            1.0
        } else {
            0.5f64.powf((age - CONSENSUS_FLAT_MS) / CONSENSUS_HALF_LIFE_MS) as f32
        }
    }
}

/// A recent non-call token kept briefly for order-independent RTTY shift-slip
/// recovery (e.g. `KELR` heard just before `K3LR`).
#[derive(Debug, Clone)]
struct UnmatchedToken {
    tok: Token,
    role: Role,
}

/// The spot decision for a channel's best call.
#[derive(Debug, Clone, PartialEq)]
pub struct CallVerdict {
    pub call: String,
    /// Calibrated 0–100 callsign confidence (for both display and the spot gate).
    pub confidence: u8,
    /// Clean independent sightings.
    pub sightings: usize,
    pub spottable: bool,
    /// Why not, when not spottable.
    pub reason: &'static str,
}

/// Every call a channel's decodes have contained, as time-placed occurrences.
#[derive(Debug, Clone)]
pub struct CallEvidence {
    kind: SkimKind,
    occ: Vec<Occurrence>,
    round: u64,
    /// Clock of the newest decode, for [`Self::best`].
    last_ms: f64,
    /// Streaming input: the word still being received, and the last few
    /// finished ones (context for [`role_of`]).
    open: Vec<TimedChar>,
    recent: Vec<Token>,
    /// Recent non-call tokens for RTTY shift-slip recovery.
    unmatched: Vec<UnmatchedToken>,
    /// Whether the open word's first character may not be the word's real
    /// start: true until the stream's first delimiter.
    clipped: bool,
}

impl Default for CallEvidence {
    fn default() -> Self {
        Self::new(SkimKind::Cw)
    }
}

/// Finished words kept as context for a stream's roles.
const STREAM_CONTEXT: usize = 8;
/// How many of the newest words have their role looked at again when another
/// one completes: a role depends on at most two words after it.
const STREAM_REVISIT: usize = 3;

impl CallEvidence {
    /// Start an empty evidence tracker for one channel of `kind`.
    pub fn new(kind: SkimKind) -> Self {
        Self {
            kind,
            occ: Vec::new(),
            round: 0,
            last_ms: 0.0,
            open: Vec::new(),
            recent: Vec::new(),
            unmatched: Vec::new(),
            clipped: false,
        }
    }

    /// Count the callsigns in one decode of a whole window, which began at
    /// `start_ms` and lasted `span_ms` on the caller's clock; `now_ms` is that
    /// clock now.
    pub fn add_window(&mut self, chars: &[TimedChar], start_ms: f64, span_ms: f64, now_ms: f64) {
        self.round += 1;
        self.last_ms = now_ms;
        let toks = tokens(chars);
        let in_bounds = |tok: &Token| {
            tok.start_ms - start_ms >= START_EDGE_MS
                && start_ms + span_ms - tok.end_ms >= END_EDGE_MS
        };

        // Pass 1: ingest normal whole callsign tokens.
        for (i, tok) in toks.iter().enumerate() {
            if !looks_like_call(&tok.text) || !in_bounds(tok) {
                continue;
            }
            let role = role_of(&toks, i);
            self.ingest_window_occ(tok, &tok.text, &tok.char_confs, role, false);
        }

        // Pass 2 (CW): recover split calls (`"K1A BC"` → existing `"K1ABC"`).
        // Only matches a whole callsign already heard on this channel, so
        // real exchanges like `"K1A BC"` (British Columbia) never falsely merge.
        if self.kind == SkimKind::Cw && toks.len() >= 2 {
            let mut skip_next = false;
            for i in 0..toks.len() - 1 {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                let (a, b) = (&toks[i], &toks[i + 1]);
                if !in_bounds(a) || !in_bounds(b) {
                    continue;
                }
                if is_keyword(&a.text) || is_keyword(&b.text) {
                    continue;
                }
                let gap = b.start_ms - a.end_ms;
                if gap < -SAME_AUDIO_SLACK_MS || gap > CW_SPLIT_GAP_MS {
                    continue;
                }
                let joined = format!("{}{}", a.text, b.text);
                if !looks_like_call(&joined) {
                    continue;
                }
                let has_whole = self
                    .occ
                    .iter()
                    .any(|o| !o.corroboration_only && o.call == joined);
                if !has_whole {
                    continue;
                }
                // Drop any partial call created from `a` or `b` at this exact
                // audio span during pass 1 so it doesn't act as a bogus rival.
                let round = self.round;
                self.occ.retain(|o| {
                    !(o.round == round
                        && ((o.call == a.text && (o.start_ms - a.start_ms).abs() < 1.0)
                            || (o.call == b.text && (o.start_ms - b.start_ms).abs() < 1.0)))
                });
                let mut char_confs = Vec::with_capacity(a.char_confs.len() + b.char_confs.len());
                char_confs.extend_from_slice(&a.char_confs);
                char_confs.extend_from_slice(&b.char_confs);
                let min_conf = char_confs.iter().copied().fold(1.0, f32::min);
                let mean_conf = char_confs.iter().sum::<f32>() / char_confs.len() as f32;
                let merged = Token {
                    text: joined.clone(),
                    start_ms: a.start_ms,
                    end_ms: b.end_ms,
                    min_conf,
                    mean_conf,
                    char_confs,
                };
                let text = |j: usize| toks.get(j).map(|t| t.text.as_str());
                let role = role_from_neighbors(
                    &joined,
                    i.checked_sub(2).and_then(text),
                    i.checked_sub(1).and_then(text),
                    text(i + 2),
                    text(i + 3),
                );
                self.ingest_window_occ(&merged, &joined, &merged.char_confs, role, true);
                skip_next = true;
            }
        }

        self.occ.retain(|o| now_ms - o.end_ms < EXPIRE_MS);
    }

    fn ingest_window_occ(
        &mut self,
        tok: &Token,
        call: &str,
        char_confs: &[f32],
        role: Role,
        corroboration_only: bool,
    ) {
        let round = self.round;
        let same = self.occ.iter().position(|o| {
            o.call == call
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
                if o.char_confs.len() == char_confs.len() {
                    for (dst, &src) in o.char_confs.iter_mut().zip(char_confs) {
                        *dst = dst.max(src);
                    }
                }
                // A whole read upgrades an earlier corroboration of the same span.
                o.corroboration_only &= corroboration_only;
                o.start_ms = tok.start_ms;
                o.end_ms = tok.end_ms;
                o
            }
            None => {
                self.occ.push(Occurrence {
                    call: call.to_string(),
                    start_ms: tok.start_ms,
                    end_ms: tok.end_ms,
                    min_conf: tok.min_conf,
                    mean_conf: tok.mean_conf,
                    char_confs: char_confs.to_vec(),
                    corroboration_only,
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
        // "K1ABC?" is a guess at someone else's call. On RTTY, keep ')' in the
        // middle of a token (it is the FIGURES mirror of 'L', e.g. `K3)4`).
        let edge = |c: &TimedChar| {
            matches!(c.ch, ',' | '.' | ':' | ';' | '(' | '-' | '=')
                || (c.ch == ')' && self.kind != SkimKind::Rtty)
        };
        while self.open.last().is_some_and(edge) {
            self.open.pop();
        }
        let lead = self.open.iter().take_while(|c| edge(c)).count();
        let word = token_of(&self.open[lead..]);
        self.open.clear();
        let Some(mut word) = word else { return };
        if cut {
            word.min_conf = 0.0;
            for c in &mut word.char_confs {
                *c *= 0.4;
            }
        }
        self.recent.push(word);
        if self.recent.len() > STREAM_CONTEXT {
            self.recent.remove(0);
        }
        let n = self.recent.len();
        for i in n.saturating_sub(STREAM_REVISIT)..n {
            let tok = self.recent[i].clone();
            let role = role_of(&self.recent, i);
            if looks_like_call(&tok.text) {
                let is_new = self.upsert_stream_occ(&tok, &tok.text, role, false);
                // If this whole call just arrived on RTTY, check whether any
                // earlier unmatched shift-slipped token (e.g. `KELR` before
                // `K3LR`) matches its 5-bit ITA2 stream.
                if is_new && self.kind == SkimKind::Rtty {
                    self.recover_unmatched_rtty(&tok.text);
                }
            } else if self.kind == SkimKind::Rtty
                && !cut
                && (3..=6).contains(&tok.text.len())
                && !is_keyword(&tok.text)
            {
                // RTTY missed LTRS/FIGS shift: check if `tok` shares the exact
                // 5-bit ITA2 sequence of an existing whole callsign.
                if let Some(target) = self.find_rtty_shift_target(&tok.text) {
                    self.upsert_stream_occ(&tok, &target, role, true);
                } else if let Some(u) = self
                    .unmatched
                    .iter_mut()
                    .find(|u| (u.tok.start_ms - tok.start_ms).abs() < 1.0)
                {
                    u.role = role;
                } else {
                    if self.unmatched.len() >= MAX_UNMATCHED {
                        self.unmatched.remove(0);
                    }
                    self.unmatched.push(UnmatchedToken { tok, role });
                }
            }
        }
    }

    fn upsert_stream_occ(
        &mut self,
        tok: &Token,
        call: &str,
        role: Role,
        corroboration_only: bool,
    ) -> bool {
        let (k, is_new) = match self
            .occ
            .iter()
            .position(|o| o.call == call && (o.start_ms - tok.start_ms).abs() < 1.0)
        {
            Some(k) => (k, false),
            None => {
                self.occ.push(Occurrence {
                    call: call.to_string(),
                    start_ms: tok.start_ms,
                    end_ms: tok.end_ms,
                    min_conf: tok.min_conf,
                    mean_conf: tok.mean_conf,
                    char_confs: tok.char_confs.clone(),
                    corroboration_only,
                    reads: 1,
                    sender_reads: 0,
                    addressee_reads: 0,
                    round: 0,
                });
                (self.occ.len() - 1, true)
            }
        };
        // The newest look has the most context, so it replaces the others.
        self.occ[k].sender_reads = u32::from(role == Role::Sender);
        self.occ[k].addressee_reads = u32::from(role == Role::Addressee);
        is_new
    }

    fn find_rtty_shift_target(&self, tok: &str) -> Option<String> {
        let mut best: Option<(String, f32)> = None;
        for o in &self.occ {
            if o.corroboration_only || o.call == tok || !ita2_same_codes(tok, &o.call) {
                continue;
            }
            let w = o.weight(self.last_ms);
            if best.as_ref().is_none_or(|b| w > b.1) {
                best = Some((o.call.clone(), w));
            }
        }
        best.map(|b| b.0)
    }

    fn recover_unmatched_rtty(&mut self, call: &str) {
        let mut recovered = Vec::new();
        self.unmatched.retain(|u| {
            if u.tok.text != call && ita2_same_codes(&u.tok.text, call) {
                recovered.push(u.clone());
                false
            } else {
                true
            }
        });
        for u in recovered {
            self.upsert_stream_occ(&u.tok, call, u.role, true);
        }
    }

    /// Drop occurrences older than [`EXPIRE_MS`] (a channel nobody is
    /// decoding gets no [`Self::add_window`] to do it).
    pub fn expire(&mut self, now_ms: f64) {
        self.occ.retain(|o| now_ms - o.end_ms < EXPIRE_MS);
        self.unmatched.retain(|u| now_ms - u.tok.end_ms < EXPIRE_MS);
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

    /// Whether the best call is safe to spot, and how sure we are of it
    /// (using [`min_spot_conf`]).
    pub fn verdict(&self, now_ms: f64) -> Option<CallVerdict> {
        self.verdict_at(now_ms, min_spot_conf())
    }

    /// Like [`Self::verdict`], with an explicit minimum confidence threshold
    /// (0–100) for spottability.
    pub fn verdict_at(&self, now_ms: f64, min_conf: u8) -> Option<CallVerdict> {
        let scores = self.scores(now_ms);
        // Prefer the highest-scoring call that was actually decoded whole at
        // least once (never invent a callsign from recovered fragments alone).
        let (call, _, _) = scores
            .iter()
            .copied()
            .find(|(c, _, _)| {
                self.occ
                    .iter()
                    .any(|o| o.call == *c && !o.corroboration_only)
            })
            .or_else(|| scores.first().copied())?;

        let mine: Vec<&Occurrence> = self.occ.iter().filter(|o| o.call == call).collect();
        let whole_clean = mine
            .iter()
            .filter(|o| !o.corroboration_only && o.clean())
            .count();
        let sightings = mine.iter().filter(|o| o.clean()).count();
        let sender = mine.iter().filter(|o| o.role() == Role::Sender).count();
        let addressee = mine.iter().filter(|o| o.role() == Role::Addressee).count();
        let is_sender = sender > 0 && sender >= addressee;

        // Calls that appeared primarily as addressees (`W1AW DE K3LR`) are the
        // other half of a QSO, not channel trash against the sender.
        let is_known_addressee = |other: &str| {
            let mut s = 0usize;
            let mut a = 0usize;
            for o in &self.occ {
                if o.call == other {
                    match o.role() {
                        Role::Sender => s += 1,
                        Role::Addressee => a += 1,
                        Role::Neutral => {}
                    }
                }
            }
            a > s
        };

        let len = call.len();
        let mut leader_w = 0.0f32;
        let mut trash_w = 0.0f32;

        // Per-slot observations:
        //   supports[j]: Vec<(char_conf, decay)> for `call[j]`
        //   rivals[j]:   Vec<(competing_byte, weighted_vote)>
        let mut supports: Vec<Vec<(f32, f32)>> = vec![Vec::new(); len];
        let mut rivals: Vec<Vec<(u8, f32)>> = vec![Vec::new(); len];

        for o in &self.occ {
            let decay = o.consensus_decay(now_ms);
            if o.call == call {
                let scale = if o.corroboration_only {
                    CORROB_SCALE
                } else {
                    1.0
                };
                leader_w += o.mean_conf * scale * decay;
                for (j, slot) in supports.iter_mut().enumerate() {
                    let c = o.char_confs.get(j).copied().unwrap_or(o.mean_conf) * scale;
                    slot.push((c, decay));
                }
            } else if is_known_addressee(&o.call) || o.role() == Role::Addressee {
                continue;
            } else if is_close_variant(self.kind, &o.call, call) {
                align_near_miss(
                    &o.call,
                    &o.char_confs,
                    o.mean_conf,
                    call,
                    decay,
                    &mut supports,
                    &mut rivals,
                );
            } else {
                trash_w += o.mean_conf * decay;
            }
        }

        // Channel noise raises the single-read error floor smoothly without
        // ever letting scattered trash drown out a strong repeating station.
        let trash_ratio = if leader_w + trash_w > 0.0 {
            trash_w / (leader_w + trash_w)
        } else {
            0.0
        };
        let err_floor = (BASE_CHAR_ERR + TRASH_ERR_SCALE * trash_ratio).clamp(0.05, 0.55);
        let max_single = 1.0 - err_floor;

        let mut total_acq = 1.0f32;
        let mut total_dis = 1.0f32;
        let mut min_dis = 1.0f32;

        for j in 0..len {
            let mut residual_err = 1.0f32;
            let mut s_weight = 0.0f32;
            for &(c, decay) in &supports[j] {
                let u = (c.min(max_single) * decay).clamp(0.0, max_single);
                residual_err *= 1.0 - u;
                s_weight += c * decay;
            }
            let p_acq = 1.0 - residual_err;
            total_acq *= p_acq;

            let p_dis = if rivals[j].is_empty() {
                1.0
            } else {
                let r_sum: f32 = rivals[j].iter().map(|&(_, w)| w).sum();
                let r_max: f32 = rivals[j].iter().map(|&(_, w)| w).fold(0.0, f32::max);
                let r_eff = r_max + SCATTER_RIVAL_W * (r_sum - r_max);
                let denom = (s_weight + r_eff).sqrt();
                let z = if denom > 1e-6 {
                    (s_weight - r_eff) / denom
                } else {
                    0.0
                };
                1.0 / (1.0 + (-DISAGREE_K * z).exp())
            };
            total_dis *= p_dis;
            min_dis = min_dis.min(p_dis);
        }

        let role_factor = if is_sender { 1.0 } else { 0.6 };
        let prob = total_acq * total_dis * role_factor;
        let confidence = (100.0 * prob).round().clamp(0.0, 100.0) as u8;

        let reason = if whole_clean == 0 || (sightings < MIN_SIGHTINGS && confidence < min_conf) {
            "few sightings"
        } else if !is_sender {
            "not the sender"
        } else if confidence < min_conf {
            if min_dis < 0.90 {
                "close variant"
            } else {
                "low confidence"
            }
        } else {
            ""
        };

        Some(CallVerdict {
            call: call.to_string(),
            confidence,
            sightings,
            spottable: reason.is_empty(),
            reason,
        })
    }
}

/// Align a near-miss occurrence `cand` against `target`: matching positions
/// add discounted corroboration to `supports`, while disagreeing positions
/// record competing character evidence in `rivals`.
fn align_near_miss(
    cand: &str,
    cand_confs: &[f32],
    cand_mean: f32,
    target: &str,
    decay: f32,
    supports: &mut [Vec<(f32, f32)>],
    rivals: &mut [Vec<(u8, f32)>],
) {
    let cb = cand.as_bytes();
    let tb = target.as_bytes();
    let c_conf = |idx: usize| cand_confs.get(idx).copied().unwrap_or(cand_mean);

    let add_rival = |slot: &mut Vec<(u8, f32)>, ch: u8, w: f32| {
        if let Some(entry) = slot.iter_mut().find(|e| e.0 == ch) {
            entry.1 += w;
        } else {
            slot.push((ch, w));
        }
    };

    if cb.len() == tb.len() {
        for j in 0..tb.len() {
            let conf = c_conf(j);
            if cb[j] == tb[j] {
                supports[j].push((conf * NEAR_MATCH_SCALE, decay));
            } else {
                add_rival(&mut rivals[j], cb[j], conf * decay);
            }
        }
        return;
    }

    // Different lengths (deletion, insertion, or CW/PSK split/merge): align
    // longest matching prefix + suffix; unaligned interior slots are contested.
    let min_len = cb.len().min(tb.len());
    let prefix = cb.iter().zip(tb).take_while(|(a, b)| a == b).count();
    let max_suffix = min_len.saturating_sub(prefix);
    let suffix = cb
        .iter()
        .rev()
        .zip(tb.iter().rev())
        .take(max_suffix)
        .take_while(|(a, b)| a == b)
        .count();

    for j in 0..prefix {
        supports[j].push((c_conf(j) * NEAR_MATCH_SCALE, decay));
    }
    for k in 0..suffix {
        let cj = cb.len() - 1 - k;
        let tj = tb.len() - 1 - k;
        supports[tj].push((c_conf(cj) * NEAR_MATCH_SCALE, decay));
    }

    let c_mid = &cand_confs
        [prefix.min(cand_confs.len())..cb.len().saturating_sub(suffix).min(cand_confs.len())];
    let mid_conf = if c_mid.is_empty() {
        cand_mean
    } else {
        c_mid.iter().sum::<f32>() / c_mid.len() as f32
    };
    let mid_end = tb.len().saturating_sub(suffix);
    if prefix < mid_end {
        for slot in &mut rivals[prefix..mid_end] {
            add_rival(slot, 0, mid_conf * decay);
        }
    } else if !tb.is_empty() {
        // Pure insertion in `cand` between `prefix-1` and `prefix`: contest
        // the boundary slot of `target`.
        let boundary = prefix.min(tb.len() - 1);
        add_rival(&mut rivals[boundary], 0, mid_conf * decay);
    }
}

/// True if `a` and `b` are plausible single-error variants of one another
/// under `kind`'s symbol encoding (always includes 1-edit ASCII).
fn is_close_variant(kind: SkimKind, a: &str, b: &str) -> bool {
    if within_one_edit(a, b) {
        return true;
    }
    match kind {
        SkimKind::Cw => {
            if let (Some(ma), Some(mb)) = (morse_of(a), morse_of(b)) {
                return bounded_edit_distance(ma.as_bytes(), mb.as_bytes(), 1) <= 1;
            }
            false
        }
        SkimKind::Rtty => a.len() == b.len() && ita2_bit_distance(a, b).is_some_and(|d| d <= 1),
        SkimKind::Psk => {
            if let (Some(va), Some(vb)) = (varicode_of(a), varicode_of(b)) {
                return bounded_edit_distance(va.as_bytes(), vb.as_bytes(), 2) <= 2;
            }
            false
        }
    }
}

/// Bounded Levenshtein edit distance: returns `> cap` early when the distance
/// cannot be `<= cap`. Used on short Morse / Varicode strings (≤ 60 bytes).
fn bounded_edit_distance(a: &[u8], b: &[u8], cap: usize) -> usize {
    if a.len().abs_diff(b.len()) > cap {
        return cap + 1;
    }
    let m = b.len();
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0usize; m + 1];
    for (i, &ac) in a.iter().enumerate() {
        curr[0] = i + 1;
        let mut row_min = curr[0];
        for (j, &bc) in b.iter().enumerate() {
            let cost = usize::from(ac != bc);
            let v = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
            curr[j + 1] = v;
            row_min = row_min.min(v);
        }
        if row_min > cap {
            return cap + 1;
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

// ───────────────────────────── encoding tables ─────────────────────────────

/// International Morse for ASCII alphanumerics (inlined so `skim` never links
/// the AGPL `hl2-deepcw` crate).
fn morse_char(ch: char) -> Option<&'static str> {
    Some(match ch.to_ascii_uppercase() {
        'A' => ".-",
        'B' => "-...",
        'C' => "-.-.",
        'D' => "-..",
        'E' => ".",
        'F' => "..-.",
        'G' => "--.",
        'H' => "....",
        'I' => "..",
        'J' => ".---",
        'K' => "-.-",
        'L' => ".-..",
        'M' => "--",
        'N' => "-.",
        'O' => "---",
        'P' => ".--.",
        'Q' => "--.-",
        'R' => ".-.",
        'S' => "...",
        'T' => "-",
        'U' => "..-",
        'V' => "...-",
        'W' => ".--",
        'X' => "-..-",
        'Y' => "-.--",
        'Z' => "--..",
        '0' => "-----",
        '1' => ".----",
        '2' => "..---",
        '3' => "...--",
        '4' => "....-",
        '5' => ".....",
        '6' => "-....",
        '7' => "--...",
        '8' => "---..",
        '9' => "----.",
        _ => return None,
    })
}

fn morse_of(s: &str) -> Option<String> {
    let mut out = String::with_capacity(s.len() * 4);
    for ch in s.chars() {
        out.push_str(morse_char(ch)?);
    }
    Some(out)
}

/// 5-bit ITA2 (US-TTY) code for `ch`, shift-blind (matching `rtty.rs`).
fn ita2_code(ch: char) -> Option<u8> {
    Some(match ch.to_ascii_uppercase() {
        'E' | '3' => 1,
        'A' | '-' => 3,
        ' ' => 4,
        'S' => 5,
        'I' | '8' => 6,
        'U' | '7' => 7,
        'D' | '$' => 9,
        'R' | '4' => 10,
        'J' | '\'' => 11,
        'N' | ',' => 12,
        'F' | '!' => 13,
        'C' | ':' => 14,
        'K' | '(' => 15,
        'T' | '5' => 16,
        'Z' | '"' => 17,
        'L' | ')' => 18,
        'W' | '2' => 19,
        'H' | '#' => 20,
        'Y' | '6' => 21,
        'P' | '0' => 22,
        'Q' | '1' => 23,
        'O' | '9' => 24,
        'B' | '?' => 25,
        'G' | '&' => 26,
        'M' | '.' => 28,
        'X' | '/' => 29,
        'V' | ';' => 30,
        _ => return None,
    })
}

/// True if `a` and `b` have the exact same 5-bit ITA2 code sequence (0 bit
/// errors; only `LTRS`/`FIGS` shift differed, e.g. `KELR` ↔ `K3LR`).
fn ita2_same_codes(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.chars()
        .zip(b.chars())
        .all(|(ca, cb)| matches!((ita2_code(ca), ita2_code(cb)), (Some(x), Some(y)) if x == y))
}

/// Total 5-bit ITA2 Hamming distance across two equal-length strings.
fn ita2_bit_distance(a: &str, b: &str) -> Option<usize> {
    if a.len() != b.len() {
        return None;
    }
    let mut dist = 0usize;
    for (ca, cb) in a.chars().zip(b.chars()) {
        let (x, y) = (ita2_code(ca)?, ita2_code(cb)?);
        dist += (x ^ y).count_ones() as usize;
    }
    Some(dist)
}

/// PSK31 Varicode bitstring for ASCII alphanumerics (uppercase, matching
/// `psk.rs::VARICODE`).
fn varicode_char(ch: char) -> Option<&'static str> {
    Some(match ch.to_ascii_uppercase() {
        '0' => "10110111",
        '1' => "10111101",
        '2' => "11101101",
        '3' => "11111111",
        '4' => "101110111",
        '5' => "101011011",
        '6' => "101101011",
        '7' => "110101101",
        '8' => "110101011",
        '9' => "110110111",
        'A' => "1111101",
        'B' => "11101011",
        'C' => "10101101",
        'D' => "10110101",
        'E' => "1110111",
        'F' => "11011011",
        'G' => "11111101",
        'H' => "101010101",
        'I' => "1111111",
        'J' => "111111101",
        'K' => "101111101",
        'L' => "11010111",
        'M' => "10111011",
        'N' => "11011101",
        'O' => "10101011",
        'P' => "11010101",
        'Q' => "111011101",
        'R' => "10101111",
        'S' => "1101111",
        'T' => "1101101",
        'U' => "101010111",
        'V' => "110110101",
        'W' => "101011101",
        'X' => "101110101",
        'Y' => "101111011",
        'Z' => "1010101101",
        _ => return None,
    })
}

fn varicode_of(s: &str) -> Option<String> {
    let mut out = String::with_capacity(s.len() * 10);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 {
            out.push_str("00");
        }
        out.push_str(varicode_char(ch)?);
    }
    Some(out)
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
        ev.verdict_at(ev.last_ms, MIN_SPOT_CONF).expect("a call")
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
        assert!(v.confidence < MIN_SPOT_CONF, "{v:?}");
        assert_eq!(v.reason, "few sightings");
    }

    #[test]
    fn two_transmissions_make_a_spot() {
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ DE K1ABC K"), 0.0);
        feed(&mut ev, &read("CQ DE K1ABC K"), 8_000.0);
        let v = verdict(&ev);
        assert_eq!(v.sightings, 2);
        assert!(v.confidence >= MIN_SPOT_CONF, "{v:?}");
        assert!(v.spottable, "{v:?}");
    }

    #[test]
    fn a_doubled_call_in_one_transmission_is_two_sightings() {
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ CQ DE K1ABC K1ABC K"), 0.0);
        let v = verdict(&ev);
        assert_eq!(v.sightings, 2);
        assert!(v.confidence >= MIN_SPOT_CONF, "{v:?}");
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
        assert!(v.spottable, "{v:?}");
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
        assert_eq!(roles("TU K1ABC K"), vec![Sender]);
        assert_eq!(roles("K1ABC PSE K"), vec![Sender]);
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
        assert!(!v.spottable, "{v:?}");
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
        assert!(!v.spottable, "{v:?}");
    }

    #[test]
    fn one_good_one_bad_repeated_with_different_busts_holds() {
        // Two good reads vs two scattered 1-char busts: 50% busted on the
        // contested slot → must hold below 90%.
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ DE NM5M NM5K"), 0.0);
        feed(&mut ev, &read("CQ DE NM5M NM5E"), 10_000.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "NM5M");
        assert!(!v.spottable, "2 good vs 2 busts should hold: {v:?}");
        assert!(v.confidence < MIN_SPOT_CONF, "{v:?}");
    }

    #[test]
    fn noisy_trash_blocks_two_reads_but_does_not_drown_five_reads() {
        // 2× K1ABC amidst 4 unrelated trash calls → holds.
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ DE K1ABC W9ZZ N4QQ"), 0.0);
        feed(&mut ev, &read("CQ DE K1ABC K7PP G3MM"), 8_000.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "K1ABC");
        assert!(!v.spottable, "2 reads in heavy trash should hold: {v:?}");

        // 5× K1ABC + 3× different 1-char typos + 2× trash → spots confidently!
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ DE K1ABC K1ABD W9ZZ"), 0.0);
        feed(&mut ev, &read("CQ DE K1ABC K1ABE N4QQ"), 6_000.0);
        feed(&mut ev, &read("CQ DE K1ABC K1XBC"), 12_000.0);
        feed(&mut ev, &read("CQ DE K1ABC K1ABC K"), 18_000.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "K1ABC");
        assert!(
            v.spottable,
            "5 good + 3 scattered typos + 2 trash should spot: {v:?}"
        );
        assert!(v.confidence >= MIN_SPOT_CONF, "{v:?}");
    }

    #[test]
    fn five_vs_three_systematic_same_rival_holds() {
        // 5× K1ABC vs 3× K1ABD (concentrated on one specific 1-edit rival):
        // slot 5 is genuinely contested → hold!
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ DE K1ABC K1ABD"), 0.0);
        feed(&mut ev, &read("CQ DE K1ABC K1ABD"), 6_000.0);
        feed(&mut ev, &read("CQ DE K1ABC K1ABD"), 12_000.0);
        feed(&mut ev, &read("CQ DE K1ABC K1ABC"), 18_000.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "K1ABC");
        assert!(!v.spottable, "5 vs 3 on same rival should hold: {v:?}");
        assert_eq!(v.reason, "close variant");
    }

    #[test]
    fn cw_morse_pause_shift_rival_is_caught() {
        // K1ABC (.- -...) vs K1WSC (.-- ...): 2 ASCII edits apart, 0 Morse
        // element edits apart (pure pause shift!). Must be treated as rivals!
        assert!(is_close_variant(SkimKind::Cw, "K1ABC", "K1WSC"));
        let mut ev = CallEvidence::new(SkimKind::Cw);
        feed(&mut ev, &read("CQ DE K1ABC K1ABC"), 0.0);
        feed(&mut ev, &read("CQ DE K1WSC K1WSC"), 8_000.0);
        let v = verdict(&ev);
        assert!(!v.spottable, "Morse pause-shift split must hold: {v:?}");
        assert_eq!(v.reason, "close variant");

        // 4× K1ABC vs 1× K1WSC clears comfortably.
        let mut ev = CallEvidence::new(SkimKind::Cw);
        feed(&mut ev, &read("CQ DE K1ABC K1ABC"), 0.0);
        feed(&mut ev, &read("CQ DE K1ABC K1ABC"), 8_000.0);
        feed(&mut ev, &read("CQ DE K1WSC"), 14_000.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "K1ABC");
        assert!(v.spottable, "4 vs 1 pause shift should spot: {v:?}");
    }

    #[test]
    fn cw_split_call_corroborates_existing_call() {
        // First transmission decoded whole; second split by a short pause into
        // "K1A BC". Should recover K1ABC and clear 90% instead of creating a
        // bogus "K1A" rival.
        let mut ev = CallEvidence::new(SkimKind::Cw);
        feed(&mut ev, &read("CQ DE K1ABC K"), 0.0);
        feed(&mut ev, &read("CQ DE K1A BC K"), 8_000.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "K1ABC");
        assert_eq!(v.sightings, 2);
        assert!(v.spottable, "split call should corroborate K1ABC: {v:?}");
    }

    #[test]
    fn cw_split_does_not_invent_unseen_call() {
        // K1A sending its contest section "BC" (British Columbia): K1ABC was
        // never heard whole, so K1A + BC must stay K1A.
        let mut ev = CallEvidence::new(SkimKind::Cw);
        feed(&mut ev, &read("CQ DE K1A BC"), 0.0);
        feed(&mut ev, &read("CQ DE K1A BC"), 8_000.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "K1A");
        assert!(v.spottable, "{v:?}");
    }

    #[test]
    fn rtty_missed_figs_shift_corroborates_call() {
        // "KELR" has the exact 5-bit ITA2 codes of "K3LR" (missed FIGS shift).
        // Order 1: whole call first, then unshifted.
        let mut ev = CallEvidence::new(SkimKind::Rtty);
        ev.begin_stream();
        let t = stream(&mut ev, " CQ DE K3LR KELR ", 0.95, 0.0);
        ev.end_stream(t);
        let v = verdict(&ev);
        assert_eq!(v.call, "K3LR");
        assert_eq!(v.sightings, 2);
        assert!(
            v.spottable,
            "RTTY shift slip should corroborate K3LR: {v:?}"
        );

        // Order 2: unshifted first, then whole call.
        let mut ev = CallEvidence::new(SkimKind::Rtty);
        ev.begin_stream();
        let t = stream(&mut ev, " CQ DE KELR K3LR ", 0.95, 0.0);
        ev.end_stream(t);
        let v = verdict(&ev);
        assert_eq!(v.call, "K3LR");
        assert_eq!(v.sightings, 2);
        assert!(v.spottable, "order-independent RTTY recovery: {v:?}");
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
        let mut ev = CallEvidence::new(SkimKind::Psk);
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
