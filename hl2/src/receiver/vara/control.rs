//! VARA HF MFSK control frames: fixed lead-in grid, callsign-keyed & unproto
//! codebooks, 48 kHz modulator, and 3 kHz complex STFT detector.
//!
//! Reference: SPEEDBIRD VARA HF Protocol Specification §Ctrl "Control-frame
//! waveform", "Codebooks", "Control code set", and "Detection".

use std::f32::consts::TAU;
use std::sync::OnceLock;

use num_complex::Complex32;
use rustfft::FftPlanner;

use super::call::call_hash;
use super::frame::CtrlFormat;
use super::params::Bandwidth;
use super::rnd::VbRnd;

/// Control symbol length at 48 kHz (`42.667 ms`, 23.4375 baud).
pub const CTRL_SYM_48K: usize = 2048;
/// Control symbol length at 3 kHz complex baseband (`128` samples).
pub const CTRL_SYM_3K: usize = 128;
/// STFT hop at 3 kHz (`16` samples = 1/8 symbol = 5.333 ms).
pub const CTRL_HOP_3K: usize = 16;

/// Named VARA HF control codes (`1..=58`).
pub mod code {
    pub const ACK_STAY: u8 = 1;
    pub const NACK: u8 = 2;
    pub const QRT: u8 = 3;
    pub const ACK_UP2: u8 = 5;
    pub const ACK_DOWN: u8 = 6;
    pub const ACK_UP1: u8 = 7;
    pub const ACK_UP3: u8 = 8;
    pub const ACK_UP4: u8 = 9;
    pub const ACK_SECOND_ONLY: u8 = 10;
    pub const ACK_FIRST_ONLY: u8 = 11;
    pub const ACK_REQ_0: u8 = 12;
    pub const ACK_REQ_1: u8 = 13;
    pub const GO_AHEAD: u8 = 14;
    pub const CONNECT_REPLY_2300_Q1: u8 = 15;
    pub const NACK_MISSED: u8 = 19;
    pub const NO_TRAFFIC: u8 = 21;
    pub const CONNECT_REPLY_500_Q1: u8 = 22;
    pub const CONNECT_REQ_2300_A0: u8 = 26;
    pub const CONNECT_REQ_500_A0: u8 = 31;
    pub const CONNECT_REQ_2750_A0: u8 = 36;
    pub const CONNECT_REPLY_2750_Q1: u8 = 41;
    pub const KISS_L1: u8 = 45;
    pub const QRT_NO_CWID: u8 = 46;
    pub const KISS_L2: u8 = 47;
    pub const CQ: u8 = 48;
    pub const BREAK: u8 = 49;
    pub const IDLE: u8 = 50;
    pub const START_LEVEL_1: u8 = 51;
    pub const KISS_L4: u8 = 58;
}

/// Human-readable label for a control code number (`1..=58`).
pub fn code_name(c: u8) -> &'static str {
    match c {
        1 => "ACK_STAY",
        2 => "NACK",
        3 => "QRT",
        5 => "ACK_UP2",
        6 => "ACK_DOWN",
        7 => "ACK_UP1",
        8 => "ACK_UP3",
        9 => "ACK_UP4",
        10 => "ACK_SECOND_ONLY",
        11 => "ACK_FIRST_ONLY",
        12 => "ACK_REQ_0",
        13 => "ACK_REQ_1",
        14 => "GO_AHEAD",
        15 => "CONNECT_REPLY_2300_Q1",
        16 => "CONNECT_REPLY_2300_Q2",
        17 => "CONNECT_REPLY_2300_Q3",
        18 => "CONNECT_REPLY_2300_Q4",
        19 => "NACK_MISSED",
        21 => "NO_TRAFFIC",
        22 => "CONNECT_REPLY_500_Q1",
        23 => "CONNECT_REPLY_500_Q2",
        24 => "CONNECT_REPLY_500_Q3",
        25 => "CONNECT_REPLY_500_Q4",
        26..=30 => "CONNECT_REQ_2300",
        31..=35 => "CONNECT_REQ_500",
        36..=40 => "CONNECT_REQ_2750",
        41 => "CONNECT_REPLY_2750_Q1",
        42 => "CONNECT_REPLY_2750_Q2",
        43 => "CONNECT_REPLY_2750_Q3",
        44 => "CONNECT_REPLY_2750_Q4",
        45 => "KISS_L1",
        46 => "QRT_NO_CWID",
        47 => "KISS_L2",
        48 => "CQ",
        49 => "BREAK",
        50 => "IDLE",
        51 => "START_LEVEL_1",
        52 => "START_LEVEL_2",
        53 => "START_LEVEL_3",
        54 => "START_LEVEL_4",
        55 => "START_LEVEL_5",
        56 => "START_LEVEL_6",
        57 => "START_LEVEL_7",
        58 => "KISS_L4",
        _ => "UNKNOWN",
    }
}

/// Parameters of control formats F0, F1, F2.
impl CtrlFormat {
    pub const ALL: [CtrlFormat; 3] = [CtrlFormat::F0, CtrlFormat::F1, CtrlFormat::F2];

    /// Number of codeword symbols (`nsym - 1`: 31, 15, or 7).
    pub const fn codeword_symbols(self) -> usize {
        match self {
            CtrlFormat::F0 => 31,
            CtrlFormat::F1 => 15,
            CtrlFormat::F2 => 7,
        }
    }

    /// Number of simultaneous tones per symbol (`1` for F0/F1, `2` for F2).
    pub const fn ntones(self) -> usize {
        match self {
            CtrlFormat::F0 | CtrlFormat::F1 => 1,
            CtrlFormat::F2 => 2,
        }
    }

    /// Minimum matching cells required to accept a detection.
    pub const fn min_hits(self) -> usize {
        match self {
            CtrlFormat::F0 => 19,
            CtrlFormat::F1 => 13,
            CtrlFormat::F2 => 12,
        }
    }

    /// `k_db` parameter for normalised SNR.
    pub const fn k_db(self) -> f32 {
        match self {
            CtrlFormat::F0 | CtrlFormat::F1 => 3.0,
            CtrlFormat::F2 => 6.0,
        }
    }

    /// Short / long lead-in symbol count for `c` (excluding `extra`).
    pub const fn base_lead_in(self, c: u8) -> usize {
        let long = matches!(
            c,
            code::GO_AHEAD | code::NO_TRAFFIC | code::BREAK | code::IDLE
        );
        match (self, long) {
            (CtrlFormat::F0, _) => 1,
            (CtrlFormat::F1, false) => 1,
            (CtrlFormat::F1, true) => 2,
            (CtrlFormat::F2, false) => 1,
            (CtrlFormat::F2, true) => 4,
        }
    }
}

/// Station role in a session (determines codebook offsets).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Caller,
    Answerer,
}

impl Role {
    pub const fn book_off(self) -> u64 {
        match self {
            Role::Caller => 50,
            Role::Answerer => 278,
        }
    }

    pub const fn connect_off(self) -> u64 {
        match self {
            Role::Caller => 850,
            Role::Answerer => 1078,
        }
    }
}

/// One control codeword: `codeword_symbols` rows, each with 1 or 2 tone bins
/// on the 23.4375 Hz grid (`bin * 23.4375 Hz`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Codeword {
    pub fmt: CtrlFormat,
    pub family: u8,
    /// Per-symbol tones (`tones[i]` has 1 entry for F0/F1, 2 entries for F2).
    pub symbols: Vec<[u8; 2]>,
}

/// Fixed shared lead-in tone grid (`100` rows for each of F0, F1, F2).
pub struct LeadInGrid {
    pub f0: Vec<[u8; 1]>,
    pub f1: Vec<[u8; 1]>,
    pub f2: Vec<[u8; 2]>,
}

impl LeadInGrid {
    fn build() -> Self {
        let mut r = VbRnd::new(); // unseeded 0x050000
        let mut f0 = Vec::with_capacity(100);
        for _ in 0..100 {
            f0.push([(r.rand_int(34) + 50) as u8]);
        }
        let mut f1 = Vec::with_capacity(100);
        for _ in 0..100 {
            f1.push([(r.rand_int(34) + 50) as u8]);
        }
        let mut f2 = Vec::with_capacity(100);
        for _ in 0..100 {
            let t0 = (r.rand_int(34) + 50) as u8;
            let mut t1 = (r.rand_int(34) + 50) as u8;
            while t1 == t0 {
                t1 = (r.rand_int(34) + 50) as u8;
            }
            f2.push([t0, t1]);
        }
        Self { f0, f1, f2 }
    }
}

/// Global singleton for the shared control lead-in grid.
pub fn lead_in_grid() -> &'static LeadInGrid {
    static GRID: OnceLock<LeadInGrid> = OnceLock::new();
    GRID.get_or_init(LeadInGrid::build)
}

/// Codeword tone family (1, 2, or 3) for control code `c` under session bandwidth `bw`.
pub const fn code_family(c: u8, bw: Bandwidth) -> u8 {
    match c {
        // CONNECT_REPLY_2300 (15..=18)
        15..=18 => 2,
        // CONNECT_REPLY_500 (22..=25)
        22..=25 => 1,
        // CONNECT_REQ_2300 (26..=30) & CONNECT_REQ_2750 (36..=40) -> family 2
        26..=30 | 36..=40 => 2,
        // CONNECT_REQ_500 (31..=35) -> family 1
        31..=35 => 1,
        // CONNECT_REPLY_2750 (41..=44) -> family 3
        41..=44 => 3,
        // KISS_L1, KISS_L2, CQ, KISS_L4 -> family 1
        45 | 47 | 48 | 58 => 1,
        _ => bw.ctrl_family(),
    }
}

/// `(num_blocks - 1, first_bin)` for codeword family `1..=3`.
pub const fn family_params(family: u8) -> (usize, usize) {
    match family {
        1 => (1, 50),
        2 => (4, 29),
        _ => (5, 22),
    }
}

/// Generate one control codeword from `r` in format `fmt` and tone family `family`.
pub fn gen_code(r: &mut VbRnd, fmt: CtrlFormat, family: u8) -> Codeword {
    let (n_blocks_m1, off) = family_params(family);
    let nsym_code = fmt.codeword_symbols();
    let ntones = fmt.ntones();
    let mut symbols = Vec::with_capacity(nsym_code);

    for i in 0..nsym_code {
        let s = i + 2; // s in 2..=nsym
        let mut blocks = [0usize; 2];
        let mut count = 0usize;
        while count < ntones {
            let b = r.draw(n_blocks_m1 + 1) * 14 + off;
            if count == 0 || b != blocks[0] {
                blocks[count] = b;
                count += 1;
            }
        }
        let par = if s % 2 == 0 && family != 1 { 1 } else { 0 };
        let mut tones = [0u8; 2];
        for t in 0..ntones {
            tones[t] = (blocks[t] + par + 2 * r.draw(7)) as u8;
        }
        symbols.push(tones);
    }

    Codeword {
        fmt,
        family,
        symbols,
    }
}

/// One side of a VARA HF codebook: `codes[fmt_idx][code_1_based]` for codes `1..=58`.
#[derive(Debug, Clone)]
pub struct CodebookSide {
    /// Indexed `[fmt as usize][c as usize]` (`c = 1..=58`; slot 0 is unused).
    codes: [Vec<Codeword>; 3],
}

impl CodebookSide {
    /// Build one codebook side for `(session_seed, mycall_hashes, role, bw, is_tx)`.
    pub fn build(
        session_seed: u32,
        mycall_hashes: &[u32; 5],
        role: Role,
        bw: Bandwidth,
        is_tx: bool,
    ) -> Self {
        let s = session_seed as u64;
        let role_off = role.book_off();
        let mut per_fmt: [Vec<Codeword>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for fmt in CtrlFormat::ALL {
            let fo = (fmt as u64) + role_off;
            let mut list: Vec<Codeword> = Vec::with_capacity(59);
            list.push(Codeword {
                fmt,
                family: 1,
                symbols: Vec::new(),
            });

            let mut r = VbRnd::seed_rnd_wide(s + 10 + fo);
            for c in 1u8..=58 {
                match c {
                    // CONNECT_REQ_2300 alias 0..4
                    26..=30 => {
                        let k = (c - 26) as usize;
                        let h = if is_tx && k == 0 {
                            s
                        } else {
                            mycall_hashes[k] as u64
                        };
                        r = VbRnd::seed_rnd_wide(h + fo); // req_seed_off(2300) = 0
                    }
                    // CONNECT_REQ_500 alias 0..4
                    31..=35 => {
                        let k = (c - 31) as usize;
                        let h = if is_tx && k == 0 {
                            s
                        } else {
                            mycall_hashes[k] as u64
                        };
                        r = VbRnd::seed_rnd_wide(h + fo + 7); // req_seed_off(500) = 7
                    }
                    // CONNECT_REQ_2750 alias 0..4
                    36..=40 => {
                        let k = (c - 36) as usize;
                        let h = if is_tx && k == 0 {
                            s
                        } else {
                            mycall_hashes[k] as u64
                        };
                        r = VbRnd::seed_rnd_wide(h + fo + 8); // req_seed_off(2750) = 8
                    }
                    41 => r = VbRnd::seed_rnd_wide(s + 300 + fo),
                    47 => r = VbRnd::seed_rnd_wide(0x00CD_80A4 + fo),
                    48 => r = VbRnd::seed_rnd_wide(0x00A3_CE37 + fo),
                    51 => r = VbRnd::seed_rnd_wide(s + 1500 + fo),
                    58 => r = VbRnd::seed_rnd_wide(0x0049_E730 + fo),
                    _ => {}
                }
                list.push(gen_code(&mut r, fmt, code_family(c, bw)));
            }
            // KISS_L1 (code 45) is overwritten after the loop from its fixed seed
            let mut r_k1 = VbRnd::seed_rnd_wide(0x02D2_77B0 + fo);
            list[45] = gen_code(&mut r_k1, fmt, 1);

            per_fmt[fmt as usize] = list;
        }

        Self { codes: per_fmt }
    }

    /// Build the fixed unproto codebook (`CQ`, `KISS_L1`, `KISS_L2`, `KISS_L4`).
    pub fn unproto() -> Self {
        Self::build(0, &[0; 5], Role::Caller, Bandwidth::Bw500, true)
    }

    /// Build the transmit-side `CONNECT_REQ` codeword for calling `dest_call` on `bw`.
    pub fn connect_req_for(dest_call: &str, bw: Bandwidth, fmt: CtrlFormat) -> Codeword {
        let h = call_hash(dest_call) as u64;
        let fo = (fmt as u64) + Role::Caller.book_off();
        let req_off = match bw {
            Bandwidth::Bw500 => 7,
            Bandwidth::Bw2300 => 0,
            Bandwidth::Bw2750 => 8,
        };
        let mut r = VbRnd::seed_rnd_wide(h + fo + req_off);
        let fam = if bw == Bandwidth::Bw500 { 1 } else { 2 };
        gen_code(&mut r, fmt, fam)
    }

    /// Regenerate connect-keyed `BREAK` (49) and `IDLE` (50) using `caller_hash`.
    pub fn apply_connect_key(&mut self, caller_hash: u32, role: Role, bw: Bandwidth) {
        let c = caller_hash as u64;
        let off = role.connect_off();
        for fmt in CtrlFormat::ALL {
            let mut r = VbRnd::seed_rnd_wide(c + (fmt as u64) + off);
            self.codes[fmt as usize][code::BREAK as usize] =
                gen_code(&mut r, fmt, code_family(code::BREAK, bw));
            self.codes[fmt as usize][code::IDLE as usize] =
                gen_code(&mut r, fmt, code_family(code::IDLE, bw));
        }
    }

    /// Fetch the codeword for `(fmt, code_num 1..=58)`.
    pub fn get(&self, fmt: CtrlFormat, code_num: u8) -> &Codeword {
        &self.codes[fmt as usize][code_num as usize]
    }
}

/// Global singleton for the fixed unproto codebook (`CQ`, `KISS_L1`, `KISS_L2`, `KISS_L4`).
pub fn unproto_codebook() -> &'static CodebookSide {
    static BOOK: OnceLock<CodebookSide> = OnceLock::new();
    BOOK.get_or_init(CodebookSide::unproto)
}

/// Modulate a control frame (`lead_in` symbols + `codeword`) to 48 kHz real audio.
pub fn modulate_control_48k(cw: &Codeword, lead_in_syms: usize) -> Vec<f32> {
    let grid = lead_in_grid();
    let ntones = cw.fmt.ntones();
    let amp = if ntones == 1 {
        std::f32::consts::SQRT_2
    } else {
        1.0_f32
    };
    let total_syms = lead_in_syms + cw.symbols.len();
    let mut out = Vec::with_capacity(total_syms * CTRL_SYM_48K);

    // Lead-in
    for i in 0..lead_in_syms {
        let row = i % 100;
        let tones: &[u8] = match cw.fmt {
            CtrlFormat::F0 => &grid.f0[row],
            CtrlFormat::F1 => &grid.f1[row],
            CtrlFormat::F2 => &grid.f2[row],
        };
        render_ctrl_symbol_48k(tones, amp, &mut out);
    }

    // Codeword
    for sym in &cw.symbols {
        render_ctrl_symbol_48k(&sym[..ntones], amp, &mut out);
    }

    out
}

fn render_ctrl_symbol_48k(tones: &[u8], amp: f32, out: &mut Vec<f32>) {
    let scale = TAU / (CTRL_SYM_48K as f32);
    for n in 0..CTRL_SYM_48K {
        let mut s = 0.0_f32;
        for &bin in tones {
            s += (scale * (bin as f32) * (n as f32)).sin();
        }
        out.push(s * amp);
    }
}

/// One candidate entry armed in the control-frame detector.
#[derive(Debug, Clone)]
pub struct CtrlWatch {
    pub tag: CtrlTag,
    pub code: u8,
    pub cw: Codeword,
}

/// Semantic identity of a watched control codeword.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CtrlTag {
    /// Fixed unproto announcement (`CQ`, `KISS_L1`, `KISS_L2`, `KISS_L4`).
    Unproto,
    /// `CONNECT_REQ` addressed to a watched callsign + bandwidth.
    ConnectReq { callee: String, bw: Bandwidth },
    /// `CONNECT_REPLY` from a watched callsign + bandwidth + header level `q`.
    ConnectReply {
        callee: String,
        bw: Bandwidth,
        q: u8,
    },
    /// Generic session control code for a known session.
    Session { callee: String, bw: Bandwidth },
}

/// A detected control frame in the 3 kHz complex baseband stream.
#[derive(Debug, Clone)]
pub struct CtrlDetection {
    pub tag: CtrlTag,
    pub code: u8,
    pub fmt: CtrlFormat,
    /// Sample index (at 3 kHz) of the end of the codeword.
    pub end_sample_3k: usize,
    /// Estimated carrier frequency offset in Hz.
    pub cfo_hz: f32,
    /// Number of matched cells (`hits`) out of `cells`.
    pub hits: usize,
    /// Mean tone-to-block-sum ratio (`>= 0.15`).
    pub score: f32,
    /// Estimated SNR in 2500 Hz bandwidth (dB).
    pub snr_db: f32,
    /// Normalised SNR (`snr_db - (9.4 - k_db)`).
    pub snr_norm_db: f32,
}

/// Build the default passive unproto watch list (`CQ`, `KISS_L1`, `KISS_L2`, `KISS_L4` in F0).
pub fn default_unproto_watches() -> Vec<CtrlWatch> {
    let book = unproto_codebook();
    [code::CQ, code::KISS_L1, code::KISS_L2, code::KISS_L4]
        .into_iter()
        .map(|c| CtrlWatch {
            tag: CtrlTag::Unproto,
            code: c,
            cw: book.get(CtrlFormat::F0, c).clone(),
        })
        .collect()
}

/// Build `CONNECT_REQ` (F0) and `CONNECT_REPLY` (F1, q=1..=4) watches for a known callsign.
pub fn callsign_watches(call: &str) -> Vec<CtrlWatch> {
    let mut out = Vec::new();
    let h = call_hash(call);
    for bw in Bandwidth::ALL {
        let req_code = match bw {
            Bandwidth::Bw500 => code::CONNECT_REQ_500_A0,
            Bandwidth::Bw2300 => code::CONNECT_REQ_2300_A0,
            Bandwidth::Bw2750 => code::CONNECT_REQ_2750_A0,
        };
        out.push(CtrlWatch {
            tag: CtrlTag::ConnectReq {
                callee: call.to_string(),
                bw,
            },
            code: req_code,
            cw: CodebookSide::connect_req_for(call, bw, CtrlFormat::F0),
        });
    }
    // Answerer's TX codebook for CONNECT_REPLY (F1, q = 1..=4)
    let ans_book_2300 = CodebookSide::build(h, &[0; 5], Role::Answerer, Bandwidth::Bw2300, true);
    for (bw, base) in [
        (Bandwidth::Bw500, code::CONNECT_REPLY_500_Q1),
        (Bandwidth::Bw2300, code::CONNECT_REPLY_2300_Q1),
        (Bandwidth::Bw2750, code::CONNECT_REPLY_2750_Q1),
    ] {
        for q in 1u8..=4 {
            let c = base + q - 1;
            out.push(CtrlWatch {
                tag: CtrlTag::ConnectReply {
                    callee: call.to_string(),
                    bw,
                    q,
                },
                code: c,
                cw: ans_book_2300.get(CtrlFormat::F1, c).clone(),
            });
        }
    }
    out
}

/// Scan a 3 kHz complex baseband buffer for any watched control frames.
///
/// Implements the exact STFT detector from spec §Ctrl "Detection":
/// 128-sample window, hop 16 samples, 256-point zero-padded FFT (11.71875 Hz
/// half-bins), 14-tone block peak check, `hits >= min_hits`, `score >= 0.15`,
/// peak hold (2 hops) + refractory window (`4 * nsym` hops per format).
pub fn detect_control_frames(
    bb_3k: &[Complex32],
    watches: &[CtrlWatch],
    max_offset_halfbins: i32,
) -> Vec<CtrlDetection> {
    if bb_3k.len() < CTRL_SYM_3K || watches.is_empty() {
        return Vec::new();
    }

    let n_hops = (bb_3k.len() - CTRL_SYM_3K) / CTRL_HOP_3K + 1;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(256);

    // Precompute 256-point power spectrum for every hop
    let mut spec = vec![[0.0_f32; 256]; n_hops];
    let mut scratch = vec![Complex32::new(0.0, 0.0); 256];
    for h in 0..n_hops {
        let start = h * CTRL_HOP_3K;
        scratch[..128].copy_from_slice(&bb_3k[start..start + 128]);
        scratch[128..].fill(Complex32::new(0.0, 0.0));
        fft.process(&mut scratch);
        for k in 0..256 {
            spec[h][k] = scratch[k].norm_sqr();
        }
    }

    // For each hop and each half-bin `hb`, compute block max and block sum over the
    // 14 tones of a codeword block (stride 2 half-bins: `hb + 2*0 .. hb + 2*13`).
    // Actually we only need this for `b_start + o` where `b_start` is a block start bin (even half-bin 2*b).
    // Precomputing block_max/block_sum for all valid half-bins `0..=228` is tiny and fast.
    let mut blk_max = vec![[0.0_f32; 230]; n_hops];
    let mut blk_sum = vec![[0.0_f32; 230]; n_hops];
    for h in 0..n_hops {
        let row = &spec[h];
        for hb in 0..230 {
            let mut mx = 0.0_f32;
            let mut sm = 0.0_f32;
            for t in 0..14 {
                let p = row[hb + 2 * t];
                if p > mx {
                    mx = p;
                }
                sm += p;
            }
            blk_max[h][hb] = mx;
            blk_sum[h][hb] = sm;
        }
    }

    // Peak-hold & refractory state per format
    let mut pending: [Option<(CtrlDetection, usize)>; 3] = [None, None, None];
    let mut suppress_until = [0usize; 3];
    let mut detections = Vec::new();

    for h in 0..n_hops {
        // Evaluate best hit per format at hop `h` (representing the LAST codeword symbol)
        let mut best_at_h: [Option<CtrlDetection>; 3] = [None, None, None];

        for w in watches {
            let fmt = w.cw.fmt;
            let fi = fmt as usize;
            if h < suppress_until[fi] {
                continue;
            }
            let nsym = fmt.codeword_symbols();
            let span_hops = (nsym - 1) * 8;
            if h < span_hops {
                continue;
            }
            let first_h = h - span_hops;
            let ntones = fmt.ntones();
            let cells = nsym * ntones;
            let min_hits = fmt.min_hits();
            let (_, fam_off) = family_params(w.cw.family);

            for o in -max_offset_halfbins..=max_offset_halfbins {
                let mut hits = 0usize;
                let mut score_sum = 0.0_f32;
                let mut tone_sum = 0.0_f32;
                let mut noise_sum = 0.0_f32;
                let mut valid = true;

                for (i, sym_tones) in w.cw.symbols.iter().enumerate() {
                    let row_h = first_h + i * 8;
                    let prow = &spec[row_h];
                    let bmax = &blk_max[row_h];
                    let bsum = &blk_sum[row_h];
                    for t in 0..ntones {
                        let bin = sym_tones[t] as i32;
                        let hb = 2 * bin + o;
                        if hb < 1 || hb >= 255 {
                            valid = false;
                            break;
                        }
                        let blk_idx = (sym_tones[t] as usize - fam_off) / 14;
                        let blk_start_bin = (fam_off + blk_idx * 14) as i32;
                        let blk_hb = 2 * blk_start_bin + o;
                        if blk_hb < 0 || blk_hb >= 230 {
                            valid = false;
                            break;
                        }
                        let p = prow[hb as usize];
                        let mx = bmax[blk_hb as usize];
                        let sm = bsum[blk_hb as usize];
                        if p > 1e-9 && p >= mx * 0.999_999 {
                            hits += 1;
                        }
                        if sm > 1e-12 {
                            score_sum += p / sm;
                        }
                        tone_sum += p;
                        // Estimate in-block noise from the other 13 bins
                        noise_sum += ((sm - p).max(0.0)) / 13.0;
                    }
                    if !valid {
                        break;
                    }
                }

                if !valid || hits < min_hits {
                    continue;
                }
                let score = score_sum / (cells as f32);
                if score < 0.15 {
                    continue;
                }

                // Parabolic frequency refinement around offset `o`
                let mut p_left = 0.0_f32;
                let mut p_mid = 0.0_f32;
                let mut p_right = 0.0_f32;
                for (i, sym_tones) in w.cw.symbols.iter().enumerate() {
                    let prow = &spec[first_h + i * 8];
                    for t in 0..ntones {
                        let hb = (2 * (sym_tones[t] as i32) + o) as usize;
                        p_left += prow[hb - 1];
                        p_mid += prow[hb];
                        p_right += prow[hb + 1];
                    }
                }
                let denom = p_left - 2.0 * p_mid + p_right;
                let delta = if denom.abs() > 1e-12 {
                    (0.5 * (p_left - p_right) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                let cfo_hz = ((o as f32) + delta) * (3_000.0 / 256.0);

                // Spec §Ctrl SNR: 10*log10(mean tone / block-noise) + 10*log10(ntones) - 3.01 - 13.8
                let ratio = (tone_sum / noise_sum.max(1e-12)).max(1e-6);
                let snr_db = 10.0 * ratio.log10() + 10.0 * (ntones as f32).log10() - 3.01 - 13.8;
                let snr_norm_db = snr_db - (9.4 - fmt.k_db());

                let cand = CtrlDetection {
                    tag: w.tag.clone(),
                    code: w.code,
                    fmt,
                    end_sample_3k: h * CTRL_HOP_3K + CTRL_SYM_3K,
                    cfo_hz,
                    hits,
                    score,
                    snr_db,
                    snr_norm_db,
                };
                let replace = match &best_at_h[fi] {
                    None => true,
                    Some(prev) => {
                        cand.hits > prev.hits || (cand.hits == prev.hits && cand.score > prev.score)
                    }
                };
                if replace {
                    best_at_h[fi] = Some(cand);
                }
            }
        }

        // Peak-hold per format (report after 2 hops without a better metric)
        for fi in 0..3 {
            let fmt = CtrlFormat::ALL[fi];
            if let Some(cand) = best_at_h[fi].take() {
                match &mut pending[fi] {
                    None => pending[fi] = Some((cand, h)),
                    Some((prev, _best_h)) => {
                        if cand.hits > prev.hits
                            || (cand.hits == prev.hits && cand.score > prev.score)
                        {
                            *prev = cand;
                            pending[fi].as_mut().unwrap().1 = h;
                        }
                    }
                }
            }
            if let Some((_, best_h)) = &pending[fi] {
                if h >= *best_h + 2 {
                    let (det, _) = pending[fi].take().unwrap();
                    suppress_until[fi] = h + 4 * fmt.codeword_symbols();
                    detections.push(det);
                }
            }
        }
    }

    // Flush any remaining held peaks at end of buffer
    for fi in 0..3 {
        if let Some((det, _)) = pending[fi].take() {
            detections.push(det);
        }
    }

    detections.sort_by_key(|d| d.end_sample_3k);
    detections
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::vara::frontend::{InputRate, VaraFrontend};

    #[test]
    fn spec_lead_in_grid_vectors() {
        let g = lead_in_grid();
        let f0: Vec<u8> = g.f0[..12].iter().map(|r| r[0]).collect();
        assert_eq!(f0, vec![74, 68, 70, 60, 60, 77, 50, 76, 78, 74, 51, 64]);

        let f1: Vec<u8> = g.f1[..10].iter().map(|r| r[0]).collect();
        assert_eq!(f1, vec![62, 67, 55, 66, 59, 72, 68, 55, 82, 72]);

        assert_eq!(
            &g.f2[..6],
            &[[67, 64], [74, 56], [64, 69], [78, 68], [64, 67], [57, 71]]
        );
    }

    #[test]
    fn detect_cq_and_connect_control_frames_with_cfo_and_noise() {
        let book = unproto_codebook();
        let cq_cw = book.get(CtrlFormat::F0, code::CQ);
        let mut audio = vec![0.0_f32; 8_000];
        audio.extend(modulate_control_48k(cq_cw, 1));
        audio.extend(vec![0.0_f32; 12_000]);

        // Also append a CONNECT_REQ_2300 to N0CALL and a CONNECT_REPLY_2300 q3
        let req_cw = CodebookSide::connect_req_for("N0CALL", Bandwidth::Bw2300, CtrlFormat::F0);
        audio.extend(modulate_control_48k(&req_cw, 10));
        audio.extend(vec![0.0_f32; 12_000]);

        let ans_book = CodebookSide::build(
            call_hash("N0CALL"),
            &[0; 5],
            Role::Answerer,
            Bandwidth::Bw2300,
            true,
        );
        let rep_cw = ans_book.get(CtrlFormat::F1, code::CONNECT_REPLY_2300_Q1 + 2);
        audio.extend(modulate_control_48k(rep_cw, 8));
        audio.extend(vec![0.0_f32; 8_000]);

        // Apply +42 Hz frequency offset (at 3 kHz baseband after frontend) + AWGN
        let mut fe = VaraFrontend::new(InputRate::Hz48000);
        let mut bb = fe.convert_all(&audio);
        let cfo_hz = 42.0_f32;
        let mut rng: u64 = 0xCAFE_BABE_1234_5678;
        let mut next_u = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) + 0.5) / 16_777_216.0
        };
        let sigma = 0.5_f32; // noisy channel
        for (n, s) in bb.iter_mut().enumerate() {
            let ph = TAU * cfo_hz * (n as f32) / 3_000.0;
            let rot = Complex32::new(ph.cos(), ph.sin());
            let u1 = next_u().max(1e-7);
            let u2 = next_u();
            let r = (-2.0 * u1.ln()).sqrt() * sigma;
            let noise = Complex32::new(r * (TAU * u2).cos(), r * (TAU * u2).sin());
            *s = *s * rot + noise;
        }

        let mut watches = default_unproto_watches();
        watches.extend(callsign_watches("N0CALL"));
        let dets = detect_control_frames(&bb, &watches, 10);

        assert_eq!(dets.len(), 3, "expected 3 control frames, got {dets:?}");
        assert_eq!(dets[0].code, code::CQ);
        assert!(
            (dets[0].cfo_hz - cfo_hz).abs() < 4.0,
            "cfo {}",
            dets[0].cfo_hz
        );
        assert_eq!(dets[1].code, code::CONNECT_REQ_2300_A0);
        assert_eq!(
            dets[1].tag,
            CtrlTag::ConnectReq {
                callee: "N0CALL".into(),
                bw: Bandwidth::Bw2300
            }
        );
        assert_eq!(dets[2].code, code::CONNECT_REPLY_2300_Q1 + 2);
        assert_eq!(
            dets[2].tag,
            CtrlTag::ConnectReply {
                callee: "N0CALL".into(),
                bw: Bandwidth::Bw2300,
                q: 3
            }
        );
    }
}
