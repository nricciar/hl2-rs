//! Pick out the callsign of the station a skimmed channel is hearing, and
//! decide whether we are sure enough of it to spot it. Shared by the CW
//! skimmer ([`crate::receiver::cw`]) and the RTTY/PSK one ([`super::digi`]).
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
//!   at that slot (`∏ (1 - eff_conf)`), normalized to a canonical 5-character
//!   call while preserving the weakest-character bottleneck so 4-char and
//!   9-char calls face the same bar. 3-character (1×1) calls require 3 clean
//!   sightings and at least one explicit `DE`/`CQ`/`TEST` intro.
//! * Worked stations (`N1XX N1XX 599`, `N1XX TU`, `N1XX PSE AGN`) are
//!   classified as `Addressee`, keeping them from being spotted as the sender
//!   and excluding them from channel trash against a busy contest runner.
//! * Near-misses — judged in the mode's actual **encoding space** (Morse
//!   element edit distance for CW, catching 0-element pause-shift pairs like
//!   `K1ABC`↔`K1WSC`; exact 1-missed-shift + 5-bit ITA2 distance for RTTY;
//!   Varicode bit distance for PSK; plus strict prefix/suffix superstrings
//!   like `VE6AV`↔`VE6A`) — align to the leader: matching positions
//!   corroborate, while disagreeing slots contest via a z-score posterior.
//! * Broken non-call tokens that match an already-heard callsign in encoding
//!   space (CW short-pause splits like `K1A BC` → `K1ABC`; RTTY exact
//!   1-missed-shift slips like `KELR` / `K3)4` → `K3LR`, without letting
//!   `9-2LCM` back `OA2LCM`) are recovered as corroborating sightings without
//!   ever inventing an unseen callsign. Dropped-character sentinels (`\u{FFFD}`)
//!   from RTTY/PSK mark adjacent words cut so truncated calls (`VE6AV`→`VE6A`)
//!   are never clean sightings.
//! * A station is spottable once it has ≥ 2 clean sightings (3 for 1×1 calls),
//!   sender context, and calibrated 0–100 confidence ≥ [`MIN_SPOT_CONF`]
//!   (default 90, overridable via `HL2_SKIM_MIN_CONF`).

use std::sync::OnceLock;

use hl2_common::SkimKind;
use hl2_common::spot::callsign_is_valid;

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
/// Clean independent sightings required for normal (≥ 4-char) callsigns.
const MIN_SIGHTINGS: usize = 2;
/// Clean independent sightings required for 3-char (1×1) callsigns (`K4S`,
/// `N7W`, `D4C`), which are far more prone to truncation/clipping bursts.
const MIN_SHORT_SIGHTINGS: usize = 3;
/// Extra single-read error floor for 3-char (1×1) calls so 2 clean reads sit
/// well under 90% and 3 clean reads clear 90%.
const SHORT_CALL_ERR: f32 = 0.12;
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
/// single clean read caps at `0.87`, two clean reads hit `~92%` for any length
/// ≥ 4).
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
    /// After `DE`, after `CQ`/`TEST`, or followed by an unambiguous sender cue.
    Sender,
    /// Followed by `DE`, a signal report/exchange (`599`, `5NN`, `TU`, ...),
    /// or `PSE AGN` / `PSE RPT`: the station being worked.
    Addressee,
    Neutral,
}

/// One whitespace-delimited token of a decode, placed in time.
#[derive(Debug, Clone)]
struct Token {
    text: String,
    start_ms: f64,
    end_ms: f64,
    min_conf: f32,
    mean_conf: f32,
    char_confs: Vec<f32>,
}

/// Split a decode into tokens, preserving `/` inside valid portable callsigns
/// (`VP9/K1ABC`, `OE3JJS/P`) while splitting non-portable slash runs
/// (`599/K1ABC` → `599`, `K1ABC`).
fn tokens(chars: &[TimedChar]) -> Vec<Token> {
    let mut out = Vec::new();
    let mut cur: Vec<TimedChar> = Vec::new();
    let flush = |cur: &mut Vec<TimedChar>, out: &mut Vec<Token>| {
        if cur.is_empty() {
            return;
        }
        // Strip leading/trailing slashes (e.g. `/K1ABC` or `K1ABC/`).
        let start = cur.iter().take_while(|c| c.ch == '/').count();
        let end = cur.len() - cur.iter().rev().take_while(|c| c.ch == '/').count();
        if start < end {
            let slice = &cur[start..end];
            if let Some(tok) = token_of(slice) {
                if tok.text.contains('/') && !looks_like_call(&tok.text) {
                    // Not a valid portable call (e.g. `599/K1ABC` or `CQ/TEST`):
                    // split into separate tokens on `/`.
                    for part in slice.split(|c| c.ch == '/') {
                        out.extend(token_of(part));
                    }
                } else {
                    out.push(tok);
                }
            }
        }
        cur.clear();
    };
    for c in chars {
        if c.ch.is_whitespace() {
            flush(&mut cur, &mut out);
        } else {
            cur.push(*c);
        }
    }
    flush(&mut cur, &mut out);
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
            | "5N"
            | "ENN"
            | "73"
            | "88"
            | "R"
            | "RR"
            | "RRR"
            | "NAME"
            | "QTH"
            | "RST"
            | "AGN"
            | "RPT"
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
            | "QSL"
            | "CFM"
            | "NR"
            | "CALL"
    )
}

/// True if `t` looks like a contest report, numeric serial, or QSO
/// acknowledgement that follows the *worked* station's callsign
/// (`N1XX N1XX 599 05`, `N1XX TU`, `N1XX UR 5NN`).
fn is_report_or_exchange(t: &str) -> bool {
    let t = t.trim_end_matches('?');
    matches!(
        t,
        "599"
            | "5NN"
            | "59"
            | "5N"
            | "ENN"
            | "RST"
            | "UR"
            | "TU"
            | "TNX"
            | "TKS"
            | "QSL"
            | "CFM"
            | "RR"
            | "RRR"
            | "73"
            | "88"
            | "GL"
            | "BK"
            | "AGN"
            | "RPT"
    ) || ((2..=4).contains(&t.len()) && t.bytes().all(|b| b.is_ascii_digit()))
}

/// True if `call`'s base ends with an RST cut/report (`R5NN`, `UR5NN`, `R599`).
/// Such calls can be valid amateur calls, so we don't ban them outright — we
/// only accept them as `Sender` right after `DE`, `CQ`, or `TEST`.
fn ends_with_rst(call: &str) -> bool {
    let b = call_base(call);
    b.ends_with("5NN") || b.ends_with("599")
}

/// True if `t` is a different station's callsign (so a `CQ`/`TEST` right after
/// it is that station's closing CQ, not an intro for `me`).
fn is_other_call(t: Option<&str>, me: &str) -> bool {
    t.is_some_and(|s| looks_like_call(s) && call_base(s) != call_base(me))
}

/// True if `(before_cq, prev2, prev)` is a `CQ` / `TEST` intro (`CQ [qual]`,
/// `TEST [qual]`) that is NOT a closing CQ belonging to another station's call
/// (`TU K3LR CQ N1XX` → false, `K3LR TEST K3LR` → true).
fn is_cq_intro(me: &str, prev3: Option<&str>, prev2: Option<&str>, prev: Option<&str>) -> bool {
    let cq = |t: Option<&str>| matches!(t, Some("CQ" | "TEST"));
    if cq(prev) && !is_other_call(prev2, me) {
        return true;
    }
    cq(prev2) && !prev.is_some_and(looks_like_call) && !is_other_call(prev3, me)
}

/// True if `(next, next2)` after a call unambiguously marks the sender signing
/// over (`K3LR CQ`, `K3LR QRZ`, `K3LR TEST`, `K1ABC PSE K`, `K1ABC K` when not
/// thanking a worked station like `TU N1XX K`).
fn is_sender_outro(prev: Option<&str>, next: Option<&str>, next2: Option<&str>) -> bool {
    let Some(n1) = next.map(|t| t.trim_end_matches('?')) else {
        return false;
    };
    if matches!(n1, "CQ" | "QRZ" | "TEST" | "SK" | "AR") {
        return true;
    }
    let after_ack = matches!(
        prev,
        Some("TU" | "TNX" | "TKS" | "R" | "RR" | "RRR" | "QSL" | "CFM")
    );
    if matches!(n1, "K" | "KN") && !after_ack {
        return true;
    }
    if n1 == "PSE"
        && !after_ack
        && matches!(next2.map(|t| t.trim_end_matches('?')), Some("K" | "KN"))
    {
        return true;
    }
    false
}

/// Returns `(role, explicit_intro)` for a call token flanked by neighbors on
/// each side.
#[allow(clippy::too_many_arguments)]
fn role_from_neighbors(
    me: &str,
    prev4: Option<&str>,
    prev3: Option<&str>,
    prev2: Option<&str>,
    prev: Option<&str>,
    next: Option<&str>,
    next2: Option<&str>,
    next3: Option<&str>,
) -> (Role, bool) {
    let same = |t: Option<&str>| t.is_some_and(|s| call_base(s) == call_base(me));
    let pse_ask = |a: Option<&str>, b: Option<&str>| {
        a == Some("PSE")
            && matches!(
                b.map(|t| t.trim_end_matches('?')),
                Some("AGN" | "RPT" | "NR" | "QTH" | "NAME" | "CALL")
            )
    };

    // 1. "W1AW DE K3LR" / "W1AW W1AW DE K3LR": W1AW is being called.
    if prev != Some("DE") && (next == Some("DE") || (same(next) && next2 == Some("DE"))) {
        return (Role::Addressee, false);
    }
    // 2. "N1XX PSE AGN" / "N1XX N1XX PSE AGN": asking the worked station to repeat.
    if prev != Some("DE") && (pse_ask(next, next2) || (same(next) && pse_ask(next2, next3))) {
        return (Role::Addressee, false);
    }
    // 3. Explicit `DE` before the call always wins (even before `73`/`TU`, e.g.
    //    `DE K1ABC 73` or `DE K1ABC K1ABC`).
    if prev == Some("DE") {
        return (Role::Sender, true);
    }
    if same(prev) && prev2 == Some("DE") {
        return (Role::Sender, !ends_with_rst(me));
    }
    // 4. Followed by a report/exchange/ack (`N1XX N1XX 599`, `N1XX TU`,
    //    `TU K1ABC 5NN`): beats a preceding `CQ`/`TEST` (e.g. a closing
    //    `TU K3LR CQ` followed immediately by `N1XX N1XX 599`).
    if next.is_some_and(is_report_or_exchange)
        || (same(next) && next2.is_some_and(is_report_or_exchange))
    {
        return (Role::Addressee, false);
    }
    // 5. Explicit `CQ` / `TEST` intro before the call (never when that
    //    `CQ`/`TEST` immediately followed another station's call).
    if is_cq_intro(me, prev3, prev2, prev) {
        return (Role::Sender, true);
    }
    if same(prev) && is_cq_intro(me, prev4, prev3, prev2) {
        return (Role::Sender, !ends_with_rst(me));
    }
    // 6. `…5NN` / `…599` calls (e.g. `R5NN`, `UR5NN`) are only accepted as
    //    Sender from an explicit `DE`/`CQ`/`TEST` intro above.
    if ends_with_rst(me) {
        return (Role::Neutral, false);
    }
    // 7. Unambiguous sender outro (`TU K3LR CQ`, `K3LR K3LR CQ`, `K1ABC PSE K`).
    if is_sender_outro(prev, next, next2)
        || (same(next) && is_sender_outro(prev, next2, next3))
        || (same(prev) && is_sender_outro(prev2, next, next2))
    {
        return (Role::Sender, false);
    }
    (Role::Neutral, false)
}

/// The role and explicit-intro flag for the call at `toks[i]`.
fn role_of(toks: &[Token], i: usize) -> (Role, bool) {
    let text = |j: usize| toks.get(j).map(|t| t.text.as_str());
    role_from_neighbors(
        toks[i].text.as_str(),
        i.checked_sub(4).and_then(text),
        i.checked_sub(3).and_then(text),
        i.checked_sub(2).and_then(text),
        i.checked_sub(1).and_then(text),
        text(i + 1),
        text(i + 2),
        text(i + 3),
    )
}

/// True if a 3-char token at `toks[i]` is immediately followed by a single
/// stray non-keyword letter (`K4S X` → likely a split 4-char call `K4SX`).
fn has_stray_trailing_letter(toks: &[Token], i: usize) -> bool {
    if call_base(&toks[i].text).len() != 3 {
        return false;
    }
    let Some(next) = toks.get(i + 1) else {
        return false;
    };
    let gap = next.start_ms - toks[i].end_ms;
    gap <= CW_SPLIT_GAP_MS
        && next.text.len() == 1
        && next.text.as_bytes()[0].is_ascii_alphabetic()
        && next.text != "K"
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
    /// Reads preceded directly by `DE`, `CQ`, or `TEST`.
    intro_reads: u32,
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
    intro: bool,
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
    /// start: true until the stream's first clean delimiter.
    clipped: bool,
}

impl Default for CallEvidence {
    fn default() -> Self {
        Self::new(SkimKind::Cw)
    }
}

/// Finished words kept as context for a stream's roles.
const STREAM_CONTEXT: usize = 10;
/// How many of the newest words have their role looked at again when another
/// one completes: a role depends on up to three words after it.
const STREAM_REVISIT: usize = 4;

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
            let (role, intro) = role_of(&toks, i);
            let mut tok = tok.clone();
            if has_stray_trailing_letter(&toks, i) {
                tok.min_conf = 0.0;
                for c in &mut tok.char_confs {
                    *c *= 0.4;
                }
            }
            self.ingest_window_occ(&tok, &tok.text, &tok.char_confs, role, intro, false);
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
                let (role, intro) = role_from_neighbors(
                    &joined,
                    i.checked_sub(4).and_then(text),
                    i.checked_sub(3).and_then(text),
                    i.checked_sub(2).and_then(text),
                    i.checked_sub(1).and_then(text),
                    text(i + 2),
                    text(i + 3),
                    text(i + 4),
                );
                self.ingest_window_occ(&merged, &joined, &merged.char_confs, role, intro, true);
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
        intro: bool,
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
                    intro_reads: 0,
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
        if intro {
            o.intro_reads += 1;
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
    /// order. A word counts when the space after it arrives. A `'\u{FFFD}'`
    /// sentinel marks a dropped/failed character and flags adjacent words as
    /// clipped (preventing `VE6AV` → `VE6A` false clean sightings).
    pub fn push_stream(&mut self, c: TimedChar, now_ms: f64) {
        self.last_ms = now_ms;
        if c.ch == '\u{FFFD}' {
            self.close_word(true);
            self.clipped = true;
        } else if c.ch.is_whitespace() {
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
        // "K1ABC?" is a guess at someone else's call. On RTTY, keep ')' and
        // '-' inside a token (FIGURES mirrors of 'L' and 'A', e.g. `K3)4`,
        // `9-2LCM`), and trim leading/trailing '/'.
        let edge = |c: &TimedChar| {
            matches!(c.ch, ',' | '.' | ':' | ';' | '(' | '=' | '/')
                || (matches!(c.ch, ')' | '-') && self.kind != SkimKind::Rtty)
        };
        while self.open.last().is_some_and(edge) {
            self.open.pop();
        }
        let lead = self.open.iter().take_while(|c| edge(c)).count();
        let slice = self.open[lead..].to_vec();
        self.open.clear();
        let Some(word) = token_of(&slice) else { return };

        // Preserve `/` inside valid portable calls (`VP9/K1ABC`, `OE3JJS/P`),
        // but split invalid slash merges (`599/K1ABC` → `599`, `K1ABC`).
        let words: Vec<Token> = if word.text.contains('/') && !looks_like_call(&word.text) {
            slice.split(|c| c.ch == '/').filter_map(token_of).collect()
        } else {
            vec![word]
        };

        for mut w in words {
            if cut {
                w.min_conf = 0.0;
                for c in &mut w.char_confs {
                    *c *= 0.4;
                }
            }
            self.recent.push(w);
            if self.recent.len() > STREAM_CONTEXT {
                self.recent.remove(0);
            }
            self.revisit_stream(cut);
        }
    }

    fn revisit_stream(&mut self, last_cut: bool) {
        let n = self.recent.len();
        for i in n.saturating_sub(STREAM_REVISIT)..n {
            let mut tok = self.recent[i].clone();
            let (role, intro) = role_of(&self.recent, i);
            let is_cut = tok.min_conf == 0.0 || (i + 1 == n && last_cut);
            if looks_like_call(&tok.text) {
                if has_stray_trailing_letter(&self.recent, i) {
                    tok.min_conf = 0.0;
                    for c in &mut tok.char_confs {
                        *c *= 0.4;
                    }
                    // Demote any earlier clean record of this exact span too.
                    if let Some(o) = self
                        .occ
                        .iter_mut()
                        .find(|o| o.call == tok.text && (o.start_ms - tok.start_ms).abs() < 1.0)
                    {
                        o.min_conf = 0.0;
                    }
                }
                let is_new = self.upsert_stream_occ(&tok, &tok.text, role, intro, false);
                if is_new && self.kind == SkimKind::Rtty {
                    self.recover_unmatched_rtty(&tok.text);
                }
            } else if self.kind == SkimKind::Rtty
                && !is_cut
                && (3..=10).contains(&tok.text.len())
                && !is_keyword(&tok.text)
            {
                // Exact 1-missed-shift recovery: only backs a target call `T`
                // if `tok` is literally produced by dropping ONE shift on `T`
                // (`KELR` / `K3)4` → `K3LR`, NEVER `9-2LCM` → `OA2LCM`!).
                if let Some(target) = self.find_rtty_shift_target(&tok.text) {
                    self.upsert_stream_occ(&tok, &target, role, intro, true);
                } else {
                    // Check if un-shifting stuck FIGS punctuation (e.g. `9-2LCM`
                    // → `9A2LCM`) yields a valid call that is a 1-missed-shift
                    // rival of an existing candidate (`OA2LCM`) — if so, record
                    // it as a corroboration-only rival so it holds `OA2LCM`!
                    if let Some(rival_call) = rtty_unshift_stuck_figs(&tok.text)
                        && self.occ.iter().any(|o| {
                            !o.corroboration_only
                                && o.call != rival_call
                                && (rtty_is_one_missed_shift(&o.call, &rival_call)
                                    || rtty_is_one_missed_shift(&rival_call, &o.call))
                        })
                    {
                        self.upsert_stream_occ(&tok, &rival_call, role, intro, true);
                    }
                    if let Some(u) = self
                        .unmatched
                        .iter_mut()
                        .find(|u| (u.tok.start_ms - tok.start_ms).abs() < 1.0)
                    {
                        u.role = role;
                        u.intro = intro;
                    } else {
                        if self.unmatched.len() >= MAX_UNMATCHED {
                            self.unmatched.remove(0);
                        }
                        self.unmatched.push(UnmatchedToken { tok, role, intro });
                    }
                }
            }
        }
    }

    fn upsert_stream_occ(
        &mut self,
        tok: &Token,
        call: &str,
        role: Role,
        intro: bool,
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
                    intro_reads: 0,
                    round: 0,
                });
                (self.occ.len() - 1, true)
            }
        };
        // The newest look has the most context, so it replaces the others.
        self.occ[k].sender_reads = u32::from(role == Role::Sender);
        self.occ[k].addressee_reads = u32::from(role == Role::Addressee);
        self.occ[k].intro_reads = u32::from(intro);
        is_new
    }

    fn find_rtty_shift_target(&self, tok: &str) -> Option<String> {
        let mut best: Option<(String, f32)> = None;
        for o in &self.occ {
            if o.corroboration_only || o.call == tok || !rtty_is_one_missed_shift(&o.call, tok) {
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
            if u.tok.text != call && rtty_is_one_missed_shift(call, &u.tok.text) {
                recovered.push(u.clone());
                false
            } else {
                true
            }
        });
        for u in recovered {
            self.upsert_stream_occ(&u.tok, call, u.role, u.intro, true);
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

        let primary = self.eval_candidate(call, now_ms, min_conf);
        // If a portable call (`K1ABC/P`) only has 1 exact sighting, but the
        // station also sent its bare base call (`K1ABC`), evaluate `K1ABC`
        // (combining both) so a station mixing both forms still spots cleanly!
        if !primary.spottable && call.contains('/') {
            let base = call_base(call);
            if self
                .occ
                .iter()
                .any(|o| !o.corroboration_only && o.call == base)
            {
                let fallback = self.eval_candidate(base, now_ms, min_conf);
                if fallback.spottable || fallback.confidence > primary.confidence {
                    return Some(fallback);
                }
            }
        }
        Some(primary)
    }

    fn eval_candidate(&self, call: &str, now_ms: f64, min_conf: u8) -> CallVerdict {
        let base = call_base(call);
        let is_short = base.len() <= 3;
        let min_sightings = if is_short {
            MIN_SHORT_SIGHTINGS
        } else {
            MIN_SIGHTINGS
        };

        // Calls that share the same base call when one is bare (`K1ABC` +
        // `K1ABC/P` or `VP9/K1ABC`) are the same station, not rivals/trash.
        let same_station_portable = |other: &str| {
            other != call
                && call_base(other) == base
                && (!other.contains('/') || !call.contains('/'))
        };

        // Count occurrences for `call` (plus portable-superset occurrences when
        // evaluating a bare base call like `K1ABC` alongside `K1ABC/P`).
        let mut whole_clean = 0usize;
        let mut sightings = 0usize;
        let mut sender = 0usize;
        let mut addressee = 0usize;
        let mut intros = 0usize;
        for o in &self.occ {
            let counts_for_call =
                o.call == call || (!call.contains('/') && same_station_portable(&o.call));
            if !counts_for_call {
                continue;
            }
            if o.clean() {
                sightings += 1;
                if !o.corroboration_only {
                    whole_clean += 1;
                }
            }
            match o.role() {
                Role::Sender => sender += 1,
                Role::Addressee => addressee += 1,
                Role::Neutral => {}
            }
            if o.intro_reads > 0 {
                intros += 1;
            }
        }
        let is_sender = sender > 0 && sender >= addressee && (!is_short || intros > 0);

        // Calls that appeared primarily as addressees (`W1AW DE K3LR`,
        // `N1XX N1XX 599`, `N1XX PSE AGN`) are worked stations, not trash.
        let is_known_addressee = |other: &str| {
            let ob = call_base(other);
            let mut s = 0usize;
            let mut a = 0usize;
            for o in &self.occ {
                if call_base(&o.call) == ob {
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
            } else if same_station_portable(&o.call) {
                // Bare `K1ABC` supports the base-call slots of `K1ABC/P`, and
                // `K1ABC/P` supports all slots of bare `K1ABC`.
                leader_w += o.mean_conf * decay;
                if let Some((t_off, o_off, blen)) = base_overlap(call, &o.call) {
                    for k in 0..blen {
                        let c = o.char_confs.get(o_off + k).copied().unwrap_or(o.mean_conf);
                        supports[t_off + k].push((c, decay));
                    }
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

        let trash_ratio = if leader_w + trash_w > 0.0 {
            trash_w / (leader_w + trash_w)
        } else {
            0.0
        };
        let short_pen = if is_short { SHORT_CALL_ERR } else { 0.0 };
        let err_floor =
            (BASE_CHAR_ERR + short_pen + TRASH_ERR_SCALE * trash_ratio).clamp(0.05, 0.55);
        let max_single = 1.0 - err_floor;

        let mut total_acq = 1.0f32;
        let mut min_acq = 1.0f32;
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
            min_acq = min_acq.min(p_acq);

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

        // Length-normalize acquisition to a canonical 5-character call while
        // preserving the weakest-character bottleneck: 4-char (`W1AW`), 5-char
        // (`K1ABC`), and 9-char (`VP9/K1ABC`) face the exact same bar, and a
        // single shaky letter can never hide inside a long call.
        let norm_acq = if len <= 1 {
            min_acq
        } else {
            let rest = (total_acq / min_acq.max(1e-6)).clamp(0.0, 1.0);
            min_acq * rest.powf(4.0 / (len - 1) as f32)
        };

        let role_factor = if is_sender { 1.0 } else { 0.6 };
        let prob = norm_acq * total_dis * role_factor;
        let confidence = (100.0 * prob).round().clamp(0.0, 100.0) as u8;

        let reason = if whole_clean == 0 || sightings < min_sightings {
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

        CallVerdict {
            call: call.to_string(),
            confidence,
            sightings,
            spottable: reason.is_empty(),
            reason,
        }
    }
}

/// Find the byte offsets `(a_off, b_off, len)` of the shared base call inside
/// two portable/bare forms of the same station (e.g. `K1ABC/P` and `K1ABC`).
fn base_overlap(a: &str, b: &str) -> Option<(usize, usize, usize)> {
    let base = call_base(a);
    let ao = a.find(base)?;
    let bo = b.find(base)?;
    Some((ao, bo, base.len()))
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

    // Different lengths (deletion, insertion, superstring/substring, or CW/PSK
    // split/merge): align longest matching prefix + suffix; unaligned interior
    // slots (or the contested boundary slot on a pure insertion) get rival
    // votes WITHOUT double-counting that contested boundary as support!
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

    let mid_end = tb.len().saturating_sub(suffix);
    let pure_insertion = prefix >= mid_end && !tb.is_empty();
    let boundary = if pure_insertion {
        if prefix == tb.len() {
            // Trailing extra char(s) (e.g. `F7OJE` vs `F7OJ`, `VE6AV` vs `VE6A`)
            Some(tb.len() - 1)
        } else {
            // Leading or interior extra char(s) (e.g. `NK4S` vs `K4S`)
            Some(prefix.min(tb.len() - 1))
        }
    } else {
        None
    };

    for j in 0..prefix {
        if boundary != Some(j) {
            supports[j].push((c_conf(j) * NEAR_MATCH_SCALE, decay));
        }
    }
    for k in 0..suffix {
        let cj = cb.len() - 1 - k;
        let tj = tb.len() - 1 - k;
        if boundary != Some(tj) {
            supports[tj].push((c_conf(cj) * NEAR_MATCH_SCALE, decay));
        }
    }

    let c_mid_lo = prefix.min(cand_confs.len());
    let c_mid_hi = cb.len().saturating_sub(suffix).min(cand_confs.len());
    let c_mid = if c_mid_lo < c_mid_hi {
        &cand_confs[c_mid_lo..c_mid_hi]
    } else {
        &[]
    };
    let mid_conf = if c_mid.is_empty() {
        cand_mean
    } else {
        c_mid.iter().sum::<f32>() / c_mid.len() as f32
    };

    if prefix < mid_end {
        for slot in &mut rivals[prefix..mid_end] {
            add_rival(slot, 0, mid_conf * decay);
        }
    } else if let Some(b) = boundary {
        add_rival(&mut rivals[b], 0, mid_conf * decay);
    }
}

/// True if `a` and `b` are plausible single-error variants of one another
/// under `kind`'s symbol encoding (always includes 1-edit ASCII and strict
/// prefix/suffix superstrings like `K4S`↔`K4SXY` or `VE6A`↔`VE6AV`).
fn is_close_variant(kind: SkimKind, a: &str, b: &str) -> bool {
    if within_one_edit(a, b) {
        return true;
    }
    let (ba, bb) = (call_base(a), call_base(b));
    if ba != bb {
        let (short, long) = if ba.len() <= bb.len() {
            (ba, bb)
        } else {
            (bb, ba)
        };
        if long.starts_with(short) || long.ends_with(short) {
            return true;
        }
    }
    match kind {
        SkimKind::Cw => {
            if let (Some(ma), Some(mb)) = (morse_of(a), morse_of(b)) {
                return bounded_edit_distance(ma.as_bytes(), mb.as_bytes(), 1) <= 1;
            }
            false
        }
        SkimKind::Rtty => {
            rtty_is_one_missed_shift(a, b)
                || rtty_is_one_missed_shift(b, a)
                || (a.len() == b.len() && ita2_bit_distance(a, b).is_some_and(|d| d <= 1))
        }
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

/// International Morse for ASCII alphanumerics + `/` (inlined so `skim` never
/// links the AGPL `hl2-deepcw` crate).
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
        '/' => "-..-.",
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

/// ITA2 letters / US-TTY figures tables (matching `rtty.rs`).
const ITA2_LETTERS: [char; 32] = [
    '\0', 'E', ' ', 'A', ' ', 'S', 'I', 'U', ' ', 'D', 'R', 'J', 'N', 'F', 'C', 'K', 'T', 'Z', 'L',
    'W', 'H', 'Y', 'P', 'Q', 'O', 'B', 'G', '\0', 'M', 'X', 'V', '\0',
];
const ITA2_FIGURES: [char; 32] = [
    '\0', '3', ' ', '-', ' ', '\0', '8', '7', ' ', '$', '4', '\'', ',', '!', ':', '(', '5', '"',
    ')', '2', '#', '6', '0', '1', '9', '?', '&', '\0', '.', '/', ';', '\0',
];

/// `(5-bit ITA2 code, requires_figs)` for `ch`.
fn ita2_code_shift(ch: char) -> Option<(u8, bool)> {
    let ch = ch.to_ascii_uppercase();
    if let Some(i) = ITA2_LETTERS.iter().position(|&c| c == ch && c != '\0') {
        return Some((i as u8, false));
    }
    if let Some(i) = ITA2_FIGURES.iter().position(|&c| c == ch && c != '\0') {
        return Some((i as u8, true));
    }
    None
}

/// True if `observed` is the exact output of transmitting `target` over RTTY
/// (starting in `LTRS` after space) when **exactly one** `LTRS`/`FIGS` shift
/// character is lost.
///
/// Examples:
/// * `K3LR` (`L F L L`) → `KELR` (drop `L→F` at 1) or `K3)4` (drop `F→L` at 2).
/// * `9A2LCM` (`F L F L L L`) → `OA2LCM` (drop at 0) or `9-2LCM` (drop at 1).
/// * `OA2LCM` (`L L F L L L`) → `OAWLCM` or `OA2):.` — **never** `9-2LCM`!
fn rtty_is_one_missed_shift(target: &str, observed: &str) -> bool {
    if target.len() != observed.len() || target == observed {
        return false;
    }
    let mut codes = Vec::with_capacity(target.len());
    let mut want_figs = Vec::with_capacity(target.len());
    for ch in target.chars() {
        let Some((code, figs)) = ita2_code_shift(ch) else {
            return false;
        };
        codes.push(code);
        want_figs.push(figs);
    }
    let obs: Vec<char> = observed.chars().map(|c| c.to_ascii_uppercase()).collect();

    // Find every shift transition sent when starting in LTRS (unshift on space).
    let mut prev = false;
    let mut transitions = Vec::new();
    for (i, &f) in want_figs.iter().enumerate() {
        if f != prev {
            transitions.push(i);
            prev = f;
        }
    }

    for drop_at in transitions {
        let mut cur_figs = false;
        let mut ok = true;
        for i in 0..codes.len() {
            let trans = i == 0 && want_figs[0] || i > 0 && want_figs[i] != want_figs[i - 1];
            if trans && i != drop_at {
                cur_figs = want_figs[i];
            }
            let expected = if cur_figs {
                ITA2_FIGURES[codes[i] as usize]
            } else {
                ITA2_LETTERS[codes[i] as usize]
            };
            if expected == '\0' || expected != obs[i] {
                ok = false;
                break;
            }
        }
        if ok {
            return true;
        }
    }
    false
}

/// If a non-call RTTY token contains stuck-`FIGS` punctuation (e.g. `9-2LCM`),
/// map those punctuation characters back to their `LTRS` equivalents (`9A2LCM`)
/// and return the resulting callsign if it is valid.
fn rtty_unshift_stuck_figs(tok: &str) -> Option<String> {
    let mut has_punct = false;
    let mut out = String::with_capacity(tok.len());
    for ch in tok.chars() {
        if ch.is_ascii_alphanumeric() || ch == '/' {
            out.push(ch.to_ascii_uppercase());
        } else if let Some((code, true)) = ita2_code_shift(ch) {
            let letter = ITA2_LETTERS[code as usize];
            if !letter.is_ascii_uppercase() {
                return None;
            }
            has_punct = true;
            out.push(letter);
        } else {
            return None;
        }
    }
    if has_punct && looks_like_call(&out) {
        Some(out)
    } else {
        None
    }
}

/// Total 5-bit ITA2 Hamming distance across two equal-length strings.
fn ita2_bit_distance(a: &str, b: &str) -> Option<usize> {
    if a.len() != b.len() {
        return None;
    }
    let mut dist = 0usize;
    for (ca, cb) in a.chars().zip(b.chars()) {
        let ((x, _), (y, _)) = (ita2_code_shift(ca)?, ita2_code_shift(cb)?);
        dist += (x ^ y).count_ones() as usize;
    }
    Some(dist)
}

/// PSK31 Varicode bitstring for ASCII alphanumerics + `/` (matching `psk.rs`).
fn varicode_char(ch: char) -> Option<&'static str> {
    Some(match ch.to_ascii_uppercase() {
        '/' => "110101111",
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

/// Extract the base callsign from a bare or portable call (`VP9/K1ABC` →
/// `K1ABC`, `OE3JJS/P` → `OE3JJS`, `K1ABC` → `K1ABC`).
fn call_base(call: &str) -> &str {
    if !call.contains('/') {
        return call;
    }
    let mut best: Option<&str> = None;
    for part in call.split('/') {
        if is_valid_single_call(part) && best.is_none_or(|b| part.len() >= b.len()) {
            best = Some(part);
        }
    }
    best.unwrap_or(call)
}

/// True if a single non-`/` token is a valid amateur base callsign
/// (delegates shape to [`hl2_common::spot::callsign_is_valid`] for `TM100A`,
/// `3DA0RU`, `LZ130TS`, etc., plus the ITU `Q`/`0`/`1` guard).
fn is_valid_single_call(tok: &str) -> bool {
    if tok.contains('/') || tok.starts_with(['Q', '0', '1']) {
        return false;
    }
    if !tok
        .bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
    {
        return false;
    }
    callsign_is_valid(tok)
}

/// True if `p` is a valid portable prefix before `/` (e.g. `VP9`, `EA6`, `W1`,
/// `PJ4`, `9A` — 1–4 uppercase alnum containing a letter, not a keyword/report).
fn is_portable_prefix(p: &str) -> bool {
    (1..=4).contains(&p.len())
        && p.bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        && p.bytes().any(|b| b.is_ascii_uppercase())
        && !p.starts_with(['Q', '0', '1'])
        && !is_keyword(p)
        && !is_report_or_exchange(p)
}

/// True if `s` is a valid portable suffix after `/` (`P`, `M`, `MM`, `AM`,
/// `QRP`, `A`, `B`, `R`, `LH`, single digit `0..=9`, or a country/area prefix).
fn is_portable_suffix(s: &str) -> bool {
    matches!(s, "P" | "M" | "MM" | "AM" | "QRP" | "A" | "B" | "R" | "LH")
        || (s.len() == 1 && s.as_bytes()[0].is_ascii_digit())
        || is_portable_prefix(s)
}

/// True if `tok` matches a valid amateur callsign (including special-event
/// multi-digit prefixes like `TM100A` / `LZ130TS`, 3-char prefixes like
/// `3DA0RU`, and portable forms like `VP9/K1ABC` / `OE3JJS/P`), while
/// rejecting non-portable merges like `599/K1ABC` or `QRL`.
fn looks_like_call(tok: &str) -> bool {
    if tok.len() < 3 || tok.len() > 13 {
        return false;
    }
    if !tok.contains('/') {
        return is_valid_single_call(tok);
    }
    let parts: Vec<&str> = tok.split('/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        return false;
    }
    let (a, b) = (parts[0], parts[1]);
    (is_valid_single_call(a) && is_portable_suffix(b))
        || (is_portable_prefix(a) && is_valid_single_call(b))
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
    fn worked_station_doubled_before_report_or_pse_agn_is_never_spotted() {
        // Contest runner working N1XX mid-run: N1XX N1XX 599 must NEVER spot N1XX.
        let mut ev = CallEvidence::new(SkimKind::Rtty);
        ev.begin_stream();
        let t = stream(&mut ev, " N1XX N1XX 599 05 05 N1XX ", 0.95, 0.0);
        ev.end_stream(t);
        let v = verdict(&ev);
        assert_eq!(v.call, "N1XX");
        assert!(!v.spottable, "worked station spotted: {v:?}");
        assert_eq!(v.reason, "not the sender");

        // N1XX PSE AGN and TU N1XX K must not spot N1XX either.
        for phrase in [" N1XX PSE AGN N1XX PSE AGN ", " TU N1XX K TU N1XX K "] {
            let mut ev = CallEvidence::new(SkimKind::Cw);
            ev.begin_stream();
            let t = stream(&mut ev, phrase, 0.95, 0.0);
            ev.end_stream(t);
            let v = verdict(&ev);
            assert!(!v.spottable, "{phrase:?} wrongly spotted: {v:?}");
        }
    }

    #[test]
    fn busy_contest_runner_is_spotted_despite_worked_stations() {
        // Contest runner signing once per contact while working several
        // different stations: worked stations are Addressee, NOT channel trash!
        let mut ev = CallEvidence::new(SkimKind::Rtty);
        ev.begin_stream();
        let mut t = 0.0;
        for worked in ["N1XX", "W2YY", "G3ZZ", "DL4AA"] {
            let line = format!(" {worked} {worked} 599 05 05 {worked} ");
            t = stream(&mut ev, &line, 0.95, t);
            t += 5_000.0;
        }
        // Two signings by the runner across the run:
        t = stream(&mut ev, " N1XX TU K3LR CQ ", 0.95, t);
        t += 15_000.0;
        t = stream(&mut ev, " W2YY TU K3LR CQ ", 0.95, t);
        ev.end_stream(t);
        let v = verdict(&ev);
        assert_eq!(v.call, "K3LR", "{v:?}");
        assert!(v.spottable, "busy runner should spot: {v:?}");
    }

    #[test]
    fn closing_cq_does_not_introduce_next_worked_station() {
        // Exact contest sequence: `TU K3LR CQ` immediately followed by
        // `N1XX N1XX 599` (no stream reset between contacts!). `CQ` belongs to
        // K3LR, NOT to N1XX; N1XX must be Addressee, and K3LR must spot.
        let mut ev = CallEvidence::new(SkimKind::Rtty);
        ev.begin_stream();
        let mut t = 0.0;
        t = stream(&mut ev, " W1AW TU K3LR CQ ", 0.95, t);
        t += 5_000.0;
        t = stream(&mut ev, " N1XX N1XX 599 05 05 N1XX ", 0.95, t);
        t += 5_000.0;
        t = stream(&mut ev, " N1XX TU K3LR CQ ", 0.95, t);
        t += 5_000.0;
        t = stream(&mut ev, " G3ZZ G3ZZ 599 14 14 G3ZZ ", 0.95, t);
        ev.end_stream(t);

        for o in &ev.occ {
            if o.call == "N1XX" || o.call == "G3ZZ" {
                assert_ne!(
                    o.role(),
                    Role::Sender,
                    "worked station {} wrongly marked Sender: {o:?}",
                    o.call
                );
            }
        }
        let v = verdict(&ev);
        assert_eq!(v.call, "K3LR", "{v:?}");
        assert!(v.spottable, "runner K3LR should spot cleanly: {v:?}");

        // Even before `599` arrives, `TU K3LR CQ N1XX` must not mark N1XX Sender.
        let mut ev = CallEvidence::new(SkimKind::Rtty);
        ev.begin_stream();
        let t = stream(&mut ev, " TU K3LR CQ N1XX ", 0.95, 0.0);
        ev.end_stream(t);
        let n1xx = ev.occ.iter().find(|o| o.call == "N1XX").unwrap();
        assert_eq!(n1xx.role(), Role::Neutral);

        // `K3LR TEST K3LR` (same call) still marks the second K3LR as Sender.
        let mut ev = CallEvidence::new(SkimKind::Cw);
        feed(&mut ev, &read("K3LR TEST K3LR"), 0.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "K3LR");
        assert!(v.spottable, "same-call TEST repeat should spot: {v:?}");
    }

    #[test]
    fn context_roles() {
        let roles = |text: &str| {
            let toks = tokens(&timed(&read(text), 0.0, 1000.0));
            (0..toks.len())
                .filter(|&i| looks_like_call(&toks[i].text))
                .map(|i| role_of(&toks, i).0)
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
        assert_eq!(roles("TU K1ABC 5NN"), vec![Addressee]);
        assert_eq!(roles("N1XX N1XX 599 05"), vec![Addressee, Addressee]);
        assert_eq!(roles("N1XX PSE AGN"), vec![Addressee]);
        assert_eq!(roles("TU N1XX K"), vec![Neutral]);
        assert_eq!(roles("K1ABC PSE K"), vec![Sender]);
        assert_eq!(roles("TU K3LR CQ"), vec![Sender]);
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
    fn single_sighting_cannot_spot_via_longer_near_miss() {
        // F7OJ heard once + F7OJE heard once must NEVER spot F7OJ.
        let mut ev = CallEvidence::new(SkimKind::Rtty);
        ev.begin_stream();
        let t = stream(&mut ev, " CQ DE F7OJ F7OJE ", 0.95, 0.0);
        ev.end_stream(t);
        let v = verdict(&ev);
        assert!(!v.spottable, "1 sighting + longer rival must hold: {v:?}");
    }

    #[test]
    fn dropped_trailing_char_marks_word_cut() {
        // VE6A followed by a dropped-character sentinel (`\u{FFFD}`) before space
        // is cut (not clean) and never spots VE6A.
        let mut ev = CallEvidence::new(SkimKind::Rtty);
        ev.begin_stream();
        let t = stream(
            &mut ev,
            " CQ DE VE6A\u{FFFD} CQ DE VE6A\u{FFFD} ",
            0.95,
            0.0,
        );
        ev.end_stream(t);
        let v = verdict(&ev);
        assert_eq!(v.call, "VE6A");
        assert_eq!(v.sightings, 0);
        assert!(!v.spottable, "truncated VE6A should hold: {v:?}");
    }

    #[test]
    fn short_1x1_calls_require_three_clean_sightings_and_intro() {
        // Two sightings of K4S hold; 3rd clean sighting with DE/CQ/TEST spots N7W.
        let mut ev = CallEvidence::new(SkimKind::Cw);
        feed(&mut ev, &read("CQ DE N7W N7W K"), 0.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "N7W");
        assert!(!v.spottable, "1x1 call should hold at 2 sightings: {v:?}");

        feed(&mut ev, &read("CQ DE N7W K"), 8_000.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "N7W");
        assert_eq!(v.sightings, 3);
        assert!(
            v.spottable,
            "valid 1x1 call should spot at 3 sightings: {v:?}"
        );

        // Fragment "K4S X" repeated 3 times must NOT spot K4S.
        let mut ev = CallEvidence::new(SkimKind::Cw);
        for k in 0..3 {
            feed(&mut ev, &read("CQ DE K4S X"), k as f64 * 8_000.0);
        }
        let v = verdict(&ev);
        assert!(!v.spottable, "K4S X fragment must not spot K4S: {v:?}");
    }

    #[test]
    fn unsure_characters_do_not_count_as_sightings() {
        let mut ev = CallEvidence::default();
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
        let mut ev = CallEvidence::default();
        feed(&mut ev, &read("CQ DE K1ABC W9ZZ N4QQ"), 0.0);
        feed(&mut ev, &read("CQ DE K1ABC K7PP G3MM"), 8_000.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "K1ABC");
        assert!(!v.spottable, "2 reads in heavy trash should hold: {v:?}");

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
        assert!(is_close_variant(SkimKind::Cw, "K1ABC", "K1WSC"));
        let mut ev = CallEvidence::new(SkimKind::Cw);
        feed(&mut ev, &read("CQ DE K1ABC K1ABC"), 0.0);
        feed(&mut ev, &read("CQ DE K1WSC K1WSC"), 8_000.0);
        let v = verdict(&ev);
        assert!(!v.spottable, "Morse pause-shift split must hold: {v:?}");
        assert_eq!(v.reason, "close variant");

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
        // never heard whole, so K1A + BC stays K1A (and spots at 3 reads).
        let mut ev = CallEvidence::new(SkimKind::Cw);
        feed(&mut ev, &read("CQ DE K1A BC"), 0.0);
        feed(&mut ev, &read("CQ DE K1A BC"), 8_000.0);
        feed(&mut ev, &read("CQ DE K1A BC"), 16_000.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "K1A");
        assert!(v.spottable, "{v:?}");
    }

    #[test]
    fn rtty_one_missed_shift_recovers_honest_slips_and_rejects_oa2lcm_bug() {
        assert!(rtty_is_one_missed_shift("K3LR", "KELR"));
        assert!(rtty_is_one_missed_shift("K3LR", "K3)4"));
        assert!(rtty_is_one_missed_shift("9A2LCM", "9-2LCM"));
        assert!(rtty_is_one_missed_shift("9A2LCM", "OA2LCM"));
        assert!(!rtty_is_one_missed_shift("OA2LCM", "9-2LCM"));

        // Honest slips: both KELR and K3)4 corroborate K3LR.
        for phrase in [
            " CQ DE K3LR KELR ",
            " CQ DE KELR K3LR ",
            " CQ DE K3LR K3)4 ",
        ] {
            let mut ev = CallEvidence::new(SkimKind::Rtty);
            ev.begin_stream();
            let t = stream(&mut ev, phrase, 0.95, 0.0);
            ev.end_stream(t);
            let v = verdict(&ev);
            assert_eq!(v.call, "K3LR", "{phrase}");
            assert_eq!(v.sightings, 2, "{phrase}");
            assert!(v.spottable, "{phrase}: {v:?}");
        }

        // Regression: 9A2LCM misread as OA2LCM, then 9-2LCM must NOT back OA2LCM!
        let mut ev = CallEvidence::new(SkimKind::Rtty);
        ev.begin_stream();
        let t = stream(&mut ev, " CQ DE OA2LCM 9-2LCM ", 0.95, 0.0);
        ev.end_stream(t);
        let v = verdict(&ev);
        assert!(!v.spottable, "9-2LCM must not back OA2LCM: {v:?}");

        // Even with two OA2LCM reads + one 9-2LCM read, 9-2LCM acts as a rival
        // (9A2LCM) and holds OA2LCM below 90%.
        let mut ev = CallEvidence::new(SkimKind::Rtty);
        ev.begin_stream();
        let t = stream(&mut ev, " CQ DE OA2LCM OA2LCM 9-2LCM ", 0.95, 0.0);
        ev.end_stream(t);
        let v = verdict(&ev);
        assert!(!v.spottable, "9-2LCM should rival OA2LCM: {v:?}");
    }

    #[test]
    fn extended_calls_portables_and_5nn_context() {
        // Extended special-event & 3-char prefix calls are recognized & spottable.
        for call in ["TM100A", "3DA0RU", "LZ130TS", "VP9/K1ABC"] {
            assert!(looks_like_call(call), "{call} should be valid");
            let mut ev = CallEvidence::new(SkimKind::Cw);
            feed(&mut ev, &read(&format!("CQ DE {call} {call} K")), 0.0);
            let v = verdict(&ev);
            assert_eq!(v.call, call, "{call}: {v:?}");
            assert!(v.spottable, "{call} should spot cleanly: {v:?}");
        }

        // Non-portable slash merges like 599/K1ABC are not valid calls.
        assert!(!looks_like_call("599/K1ABC"));
        assert!(!looks_like_call("CQ/K1ABC"));
        assert!(!looks_like_call("K1ABC/599"));

        // Mixing K1ABC/P and K1ABC does not make them fight as rivals.
        let mut ev = CallEvidence::new(SkimKind::Cw);
        feed(&mut ev, &read("CQ DE K1ABC/P K"), 0.0);
        feed(&mut ev, &read("CQ DE K1ABC K"), 8_000.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "K1ABC", "{v:?}");
        assert!(v.spottable, "K1ABC/P + K1ABC should confirm K1ABC: {v:?}");

        // R5NN / UR5NN in exchanges are held, while CQ DE R5NN still works.
        for exchange in [" TU R5NN K TU R5NN K ", " UR5NN 05 UR5NN 05 "] {
            let mut ev = CallEvidence::new(SkimKind::Cw);
            ev.begin_stream();
            let t = stream(&mut ev, exchange, 0.95, 0.0);
            ev.end_stream(t);
            let v = verdict(&ev);
            assert!(!v.spottable, "{exchange:?} must not spot: {v:?}");
        }
        let mut ev = CallEvidence::new(SkimKind::Cw);
        feed(&mut ev, &read("CQ DE R5NN R5NN K"), 0.0);
        let v = verdict(&ev);
        assert_eq!(v.call, "R5NN");
        assert!(v.spottable, "real CQ DE R5NN should still spot: {v:?}");
    }

    #[test]
    fn the_evidence_follows_a_new_sender() {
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
        let (d, span) = windowed(6);
        add_decode(&mut ev, &d, 0.0, span, span);
        assert!(ev.is_empty());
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
            Some("OE3JJS/P")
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
        let v = verdict(&streamed(" W1AW W1AW DE "));
        assert!(!v.spottable, "{v:?}");
        let ev = streamed(" N1XX TU K3LR CQ ");
        let k3lr = ev.occ.iter().find(|o| o.call == "K3LR").unwrap();
        assert_eq!(k3lr.role(), Role::Sender);
        let n1xx = ev.occ.iter().find(|o| o.call == "N1XX").unwrap();
        assert_eq!(n1xx.role(), Role::Addressee);
    }

    #[test]
    fn a_streamed_call_that_may_be_cut_is_not_clean() {
        // Joined mid-word ("W" lost from WN3LR), and stopped mid-word.
        let ev = streamed("N3LR TEST DE K1AB");
        assert_eq!(ev.occ.len(), 2);
        assert!(ev.occ.iter().all(|o| !o.clean()));
    }
}
