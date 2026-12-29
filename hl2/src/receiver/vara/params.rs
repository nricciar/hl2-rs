//! VARA HF bandwidth profiles and speed-level tables (all 3 × 17 records).
//!
//! Reference: SPEEDBIRD VARA HF Protocol Specification §PHY "Speed-level tables"
//! and "Derived constants".

/// Audio sample rate (Hz) on the wire specification grid.
pub const FS_HZ: u32 = 48_000;

/// Receiver complex baseband rate (Hz) (`FS_HZ / 16`).
pub const FS3_HZ: u32 = 3_000;

/// Nominal audio centre frequency (Hz) on USB.
pub const CENTER_HZ: f32 = 1_500.0;

/// VARA HF operating bandwidth modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Bandwidth {
    Bw500,
    Bw2300,
    Bw2750,
}

impl Bandwidth {
    pub const ALL: [Bandwidth; 3] = [Bandwidth::Bw500, Bandwidth::Bw2300, Bandwidth::Bw2750];

    pub const fn hz(self) -> u16 {
        match self {
            Bandwidth::Bw500 => 500,
            Bandwidth::Bw2300 => 2300,
            Bandwidth::Bw2750 => 2750,
        }
    }

    /// Number of speed levels in the normal ladder (extra records sit above this).
    pub const fn max_ladder_level(self) -> u8 {
        match self {
            Bandwidth::Bw500 => 13,
            Bandwidth::Bw2300 => 16,
            Bandwidth::Bw2750 => 17,
        }
    }

    /// Control-frame codeword family for this bandwidth (1, 2, or 3).
    pub const fn ctrl_family(self) -> u8 {
        match self {
            Bandwidth::Bw500 => 1,
            Bandwidth::Bw2300 => 2,
            Bandwidth::Bw2750 => 3,
        }
    }

    /// All 17 table records (1-based `level = 1..=17`, indexed `0..17`).
    pub const fn records(self) -> &'static [LevelSpec; 17] {
        match self {
            Bandwidth::Bw500 => &LEVELS_500,
            Bandwidth::Bw2300 => &LEVELS_2300,
            Bandwidth::Bw2750 => &LEVELS_2750,
        }
    }

    /// Look up 1-based record `r` (`1..=17`).
    pub const fn record(self, r: u8) -> &'static LevelSpec {
        &self.records()[(r - 1) as usize]
    }
}

/// Pulse-shaping filter used by parallel single-carrier DPSK ("PSK") levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PskPulse {
    /// Raised cosine, β = 1, 33 taps at 3 kHz (T = 16).
    Rc,
    /// Root raised cosine, β = 1, span ±1 symbol (65 taps at 3 kHz, T = 32).
    Rrc1,
    /// Root raised cosine, β = 1, span ±2 symbols (129 taps at 3 kHz, T = 32).
    Rrc2,
}

impl PskPulse {
    pub const fn span_symbols(self) -> usize {
        match self {
            PskPulse::Rc => 1,
            PskPulse::Rrc1 => 1,
            PskPulse::Rrc2 => 2,
        }
    }

    /// Number of taps at 3 kHz.
    pub const fn num_taps(self) -> usize {
        match self {
            PskPulse::Rc => 33,
            PskPulse::Rrc1 => 65,
            PskPulse::Rrc2 => 129,
        }
    }
}

/// Waveform family and family-specific parameters for a speed-level record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Waveform {
    /// Non-coherent frequency-hopped M-FSK (8-FSK or 16-FSK).
    Fsk {
        /// Samples per symbol at 3 kHz (`128`, `64`, or `32`; `16 * sps` at 48 kHz).
        sps: usize,
        /// First allowed FFT bin of the `sps`-point grid.
        first_bin: usize,
        /// Last allowed FFT bin (inclusive).
        last_bin: usize,
        /// Tone bin step (`1` or `2`).
        step: usize,
    },
    /// Parallel single-carrier DPSK (DBPSK or DQPSK) at 93.75 Bd.
    Psk {
        /// Carrier centre frequencies in Hz.
        carriers_hz: &'static [u16],
        pulse: PskPulse,
        /// Number of phase-repeat markers per carrier.
        markers: usize,
    },
    /// Differential OFDM (DQPSK or D8PSK), 1024-pt @ 48 kHz (64-pt @ 3 kHz), 24 ms/sym.
    OfdmDpsk {
        first_bin: usize,
        num_carriers: usize,
        markers: usize,
    },
    /// Pilot-aided coherent OFDM (16QAM or 32QAM).
    OfdmQam {
        first_bin: usize,
        num_carriers: usize,
        markers: usize,
    },
}

/// Complete PHY parameter record for one `(Bandwidth, level 1..=17)`.
#[derive(Debug, Clone, Copy)]
pub struct LevelSpec {
    pub level: u8,
    pub extra: bool,
    pub waveform: Waveform,
    /// Bits per modulation symbol (1..=5).
    pub bps: usize,
    /// Code parameter "symbols per frame" (`spf`). A frame occupies `s - 1` symbols.
    pub s: usize,
    /// Turbo puncturing period `P` (`1, 2, 4, 6, 8, 10`).
    pub p: usize,
    /// Turbo information block length in bits.
    pub k: usize,
    /// Output amplitude normaliser (informative, unit-RMS scaling).
    pub norm: f32,
    /// SNR step threshold in VARA SN scale (dB, informative).
    pub thr_snr_db: f32,
}

impl LevelSpec {
    /// Number of symbols on air per frame (`S - 1`).
    pub const fn frame_symbols(&self) -> usize {
        self.s - 1
    }

    /// Number of data modulation cells per frame.
    pub const fn data_cells(&self) -> usize {
        match self.waveform {
            Waveform::Fsk { .. } => self.s - 1 - 24,
            Waveform::Psk {
                carriers_hz,
                markers,
                ..
            } => carriers_hz.len() * (self.s - 2 - markers),
            Waveform::OfdmDpsk {
                num_carriers,
                markers,
                ..
            } => num_carriers * (self.s - 2 - markers),
            Waveform::OfdmQam {
                num_carriers,
                markers,
                ..
            } => {
                let pilots = (self.s - 3) / 8 + 1;
                num_carriers * (self.s - 1 - markers - pilots)
            }
        }
    }

    /// Channel (coded) bits per frame (`N = data_cells * bps`).
    pub const fn n_coded_bits(&self) -> usize {
        self.data_cells() * self.bps
    }

    /// Frame length in bytes (`F = floor(K / 8)`), including control byte and 2-byte CRC.
    pub const fn frame_bytes(&self) -> usize {
        self.k / 8
    }

    /// Length of the punctured turbo codeword before zero padding to `N`.
    pub const fn punctured_len(&self) -> usize {
        if self.p == 1 {
            3 * self.k + 12
        } else {
            let n1 = self.k.div_ceil(self.p);
            let half = self.p / 2;
            let n2 = if self.k > half {
                (self.k - 1 - half) / self.p + 1
            } else {
                0
            };
            self.k + n1 + n2 + 12
        }
    }

    /// Zero-padding bits appended after turbo puncturing (`N - punctured_len`).
    pub const fn pad_bits(&self) -> usize {
        self.n_coded_bits() - self.punctured_len()
    }

    /// Symbol duration in samples at 48 kHz.
    pub const fn symbol_samples_48k(&self) -> usize {
        match self.waveform {
            Waveform::Fsk { sps, .. } => 16 * sps,
            Waveform::Psk { .. } => 512,
            Waveform::OfdmDpsk { .. } | Waveform::OfdmQam { .. } => 1152,
        }
    }

    /// Symbol duration in samples at 3 kHz complex baseband (`symbol_samples_48k / 16`).
    pub const fn symbol_samples_3k(&self) -> usize {
        self.symbol_samples_48k() / 16
    }

    /// Symbol duration in milliseconds.
    pub fn symbol_ms(&self) -> f64 {
        (self.symbol_samples_48k() as f64) * 1000.0 / (FS_HZ as f64)
    }

    /// Frame airtime without lead-in, in milliseconds.
    pub fn frame_ms(&self) -> f64 {
        (self.frame_symbols() as f64) * self.symbol_ms()
    }

    /// Number of lead-in symbols (`ceil(t_L / T_s)`, 80 ms if `bps < 4` else 120 ms).
    pub const fn lead_in_symbols(&self) -> usize {
        let lead_samples_48k: usize = if self.bps < 4 { 3840 } else { 5760 }; // 80 ms / 120 ms @ 48 kHz
        lead_samples_48k.div_ceil(self.symbol_samples_48k())
    }

    /// True for coherent QAM OFDM levels (16QAM / 32QAM).
    pub const fn is_qam(&self) -> bool {
        matches!(self.waveform, Waveform::OfdmQam { .. })
    }

    /// PAPR estimate (dB) used for VARA SN-scale reporting.
    pub const fn papr_db(&self) -> f32 {
        match self.waveform {
            Waveform::Fsk { .. } => 3.0,
            Waveform::Psk { carriers_hz, .. } => match carriers_hz.len() {
                2 => 4.4,
                3 => 5.6,
                4 => 6.4,
                6 => 7.4,
                8 => 8.0,
                10 => 8.5,
                _ => 8.9,
            },
            Waveform::OfdmDpsk { .. } => 8.8,
            Waveform::OfdmQam { .. } => 9.2,
        }
    }

    /// Short modulation label for logs/UI (e.g. `"8FSK"`, `"DQPSK"`, `"OFDM-16QAM"`).
    pub const fn mod_name(&self) -> &'static str {
        match (self.waveform, self.bps) {
            (Waveform::Fsk { .. }, 3) => "8FSK",
            (Waveform::Fsk { .. }, 4) => "16FSK",
            (Waveform::Fsk { .. }, _) => "FSK",
            (Waveform::Psk { .. }, 1) => "DBPSK",
            (Waveform::Psk { .. }, _) => "DQPSK",
            (Waveform::OfdmDpsk { .. }, 2) => "OFDM-DQPSK",
            (Waveform::OfdmDpsk { .. }, _) => "OFDM-D8PSK",
            (Waveform::OfdmQam { .. }, 4) => "OFDM-16QAM",
            (Waveform::OfdmQam { .. }, _) => "OFDM-32QAM",
        }
    }

    /// Nominal Turbo code rate label (`"1/3"`, `"1/2"`, `"2/3"`, `"3/4"`, `"4/5"`, `"5/6"`).
    pub const fn rate_label(&self) -> &'static str {
        match self.p {
            1 => "1/3",
            2 => "1/2",
            4 => "2/3",
            6 => "3/4",
            8 => "4/5",
            10 => "5/6",
            _ => "?",
        }
    }

    /// Nominal on-air net bitrate in bit/s (`8 * F / frame_time`, matching VARA `BITRATE`).
    pub fn net_bps(&self) -> u32 {
        let secs = self.frame_ms() / 1000.0;
        if secs <= 0.0 {
            return 0;
        }
        ((8.0 * (self.frame_bytes() as f64)) / secs).round() as u32
    }
}

// ── Carrier frequency lists for parallel single-carrier DPSK ("PSK") ─────────

const PSK_500_2: &[u16] = &[1350, 1650];
const PSK_500_3: &[u16] = &[1320, 1500, 1680];

const PSK_2300_3: &[u16] = &[900, 1500, 2100];
const PSK_2300_4: &[u16] = &[750, 1250, 1750, 2250];
const PSK_2300_6: &[u16] = &[700, 1020, 1340, 1660, 1980, 2300];
const PSK_2300_8: &[u16] = &[702, 930, 1158, 1386, 1614, 1842, 2070, 2298];
const PSK_2300_10: &[u16] = &[555, 765, 975, 1185, 1395, 1605, 1815, 2025, 2235, 2445];

const PSK_2750_3: &[u16] = &[600, 1500, 2400];
const PSK_2750_4: &[u16] = &[510, 1170, 1830, 2490];
const PSK_2750_6: &[u16] = &[450, 870, 1290, 1710, 2130, 2550];
const PSK_2750_8: &[u16] = &[380, 700, 1020, 1340, 1660, 1980, 2300, 2620];
const PSK_2750_10: &[u16] = &[375, 625, 875, 1125, 1375, 1625, 1875, 2125, 2375, 2625];
const PSK_2750_13: &[u16] = &[
    240, 450, 660, 870, 1080, 1290, 1500, 1710, 1920, 2130, 2340, 2550, 2760,
];

// ── 500 Hz table (records 1..=17) ────────────────────────────────────────────

pub const LEVELS_500: [LevelSpec; 17] = [
    LevelSpec {
        level: 1,
        extra: false,
        waveform: Waveform::Fsk {
            sps: 128,
            first_bin: 54,
            last_bin: 74,
            step: 2,
        },
        bps: 3,
        s: 125,
        p: 1,
        k: 96,
        norm: 1.41,
        thr_snr_db: -13.6,
    },
    LevelSpec {
        level: 2,
        extra: false,
        waveform: Waveform::Fsk {
            sps: 64,
            first_bin: 27,
            last_bin: 37,
            step: 1,
        },
        bps: 3,
        s: 229,
        p: 1,
        k: 200,
        norm: 1.41,
        thr_snr_db: -11.2,
    },
    LevelSpec {
        level: 3,
        extra: false,
        waveform: Waveform::Fsk {
            sps: 64,
            first_bin: 27,
            last_bin: 37,
            step: 1,
        },
        bps: 3,
        s: 227,
        p: 2,
        k: 297,
        norm: 1.41,
        thr_snr_db: -10.4,
    },
    LevelSpec {
        level: 4,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_500_2,
            pulse: PskPulse::Rc,
            markers: 18,
        },
        bps: 1,
        s: 394,
        p: 2,
        k: 368,
        norm: 0.61,
        thr_snr_db: -8.4,
    },
    LevelSpec {
        level: 5,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_500_2,
            pulse: PskPulse::Rc,
            markers: 18,
        },
        bps: 2,
        s: 395,
        p: 2,
        k: 744,
        norm: 0.61,
        thr_snr_db: -5.4,
    },
    LevelSpec {
        level: 6,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_500_3,
            pulse: PskPulse::Rrc2,
            markers: 12,
        },
        bps: 2,
        s: 376,
        p: 2,
        k: 1080,
        norm: 1.22,
        thr_snr_db: -3.8,
    },
    LevelSpec {
        level: 7,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 27,
            num_carriers: 11,
            markers: 4,
        },
        bps: 2,
        s: 150,
        p: 2,
        k: 1578,
        norm: 4.9678,
        thr_snr_db: -1.2,
    },
    LevelSpec {
        level: 8,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 27,
            num_carriers: 11,
            markers: 4,
        },
        bps: 2,
        s: 150,
        p: 4,
        k: 2104,
        norm: 4.9678,
        thr_snr_db: 0.6,
    },
    LevelSpec {
        level: 9,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 27,
            num_carriers: 11,
            markers: 4,
        },
        bps: 2,
        s: 150,
        p: 8,
        k: 2524,
        norm: 4.9678,
        thr_snr_db: 2.6,
    },
    LevelSpec {
        level: 10,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 27,
            num_carriers: 11,
            markers: 4,
        },
        bps: 3,
        s: 150,
        p: 4,
        k: 3160,
        norm: 4.9678,
        thr_snr_db: 5.0,
    },
    LevelSpec {
        level: 11,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 27,
            num_carriers: 11,
            markers: 4,
        },
        bps: 3,
        s: 150,
        p: 8,
        k: 3792,
        norm: 4.9678,
        thr_snr_db: 6.4,
    },
    LevelSpec {
        level: 12,
        extra: false,
        waveform: Waveform::OfdmQam {
            first_bin: 27,
            num_carriers: 11,
            markers: 4,
        },
        bps: 4,
        s: 155,
        p: 10,
        k: 4755,
        norm: 4.21,
        thr_snr_db: 8.0,
    },
    LevelSpec {
        level: 13,
        extra: false,
        waveform: Waveform::OfdmQam {
            first_bin: 27,
            num_carriers: 11,
            markers: 4,
        },
        bps: 5,
        s: 155,
        p: 8,
        k: 5708,
        norm: 4.67,
        thr_snr_db: 10.6,
    },
    // Extra records (14..=17) — must stay exact because seed-43 table stream runs over all 17
    LevelSpec {
        level: 14,
        extra: true,
        waveform: Waveform::Psk {
            carriers_hz: PSK_500_2,
            pulse: PskPulse::Rc,
            markers: 18,
        },
        bps: 2,
        s: 451,
        p: 2,
        k: 856,
        norm: 0.61,
        thr_snr_db: -5.4,
    },
    // Record 15: CQ broadcast frame (8 bytes, 8-FSK)
    LevelSpec {
        level: 15,
        extra: true,
        waveform: Waveform::Fsk {
            sps: 128,
            first_bin: 54,
            last_bin: 74,
            step: 2,
        },
        bps: 3,
        s: 93,
        p: 1,
        k: 64,
        norm: 1.41,
        thr_snr_db: -13.6,
    },
    LevelSpec {
        level: 16,
        extra: true,
        waveform: Waveform::OfdmQam {
            first_bin: 27,
            num_carriers: 11,
            markers: 4,
        },
        bps: 5,
        s: 51,
        p: 8,
        k: 1704,
        norm: 4.67,
        thr_snr_db: 5.4,
    },
    LevelSpec {
        level: 17,
        extra: true,
        waveform: Waveform::OfdmQam {
            first_bin: 27,
            num_carriers: 11,
            markers: 4,
        },
        bps: 5,
        s: 51,
        p: 8,
        k: 1704,
        norm: 4.67,
        thr_snr_db: 5.4,
    },
];

// ── 2300 Hz table (records 1..=17) ───────────────────────────────────────────

pub const LEVELS_2300: [LevelSpec; 17] = [
    LevelSpec {
        level: 1,
        extra: false,
        waveform: Waveform::Fsk {
            sps: 128,
            first_bin: 33,
            last_bin: 96,
            step: 2,
        },
        bps: 3,
        s: 125,
        p: 1,
        k: 96,
        norm: 1.41,
        thr_snr_db: -13.6,
    },
    LevelSpec {
        level: 2,
        extra: false,
        waveform: Waveform::Fsk {
            sps: 64,
            first_bin: 17,
            last_bin: 48,
            step: 2,
        },
        bps: 3,
        s: 229,
        p: 1,
        k: 200,
        norm: 1.41,
        thr_snr_db: -11.2,
    },
    LevelSpec {
        level: 3,
        extra: false,
        waveform: Waveform::Fsk {
            sps: 64,
            first_bin: 17,
            last_bin: 48,
            step: 2,
        },
        bps: 4,
        s: 229,
        p: 2,
        k: 402,
        norm: 1.41,
        thr_snr_db: -9.4,
    },
    LevelSpec {
        level: 4,
        extra: false,
        waveform: Waveform::Fsk {
            sps: 32,
            first_bin: 9,
            last_bin: 24,
            step: 1,
        },
        bps: 4,
        s: 396,
        p: 2,
        k: 736,
        norm: 1.41,
        thr_snr_db: -6.6,
    },
    LevelSpec {
        level: 5,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_2300_3,
            pulse: PskPulse::Rc,
            markers: 12,
        },
        bps: 2,
        s: 376,
        p: 2,
        k: 1080,
        norm: 0.75,
        thr_snr_db: -3.6,
    },
    LevelSpec {
        level: 6,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_2300_4,
            pulse: PskPulse::Rc,
            markers: 9,
        },
        bps: 2,
        s: 365,
        p: 2,
        k: 1410,
        norm: 0.86,
        thr_snr_db: -2.4,
    },
    LevelSpec {
        level: 7,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_2300_6,
            pulse: PskPulse::Rrc2,
            markers: 6,
        },
        bps: 2,
        s: 355,
        p: 2,
        k: 2076,
        norm: 1.73,
        thr_snr_db: -0.6,
    },
    LevelSpec {
        level: 8,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_2300_8,
            pulse: PskPulse::Rrc2,
            markers: 5,
        },
        bps: 2,
        s: 352,
        p: 2,
        k: 2754,
        norm: 2.0,
        thr_snr_db: 0.4,
    },
    LevelSpec {
        level: 9,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_2300_10,
            pulse: PskPulse::Rrc1,
            markers: 4,
        },
        bps: 2,
        s: 349,
        p: 2,
        k: 3424,
        norm: 2.23,
        thr_snr_db: 1.3,
    },
    LevelSpec {
        level: 10,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 8,
            num_carriers: 49,
            markers: 1,
        },
        bps: 2,
        s: 150,
        p: 2,
        k: 7197,
        norm: 10.44435,
        thr_snr_db: 5.4,
    },
    LevelSpec {
        level: 11,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 8,
            num_carriers: 49,
            markers: 1,
        },
        bps: 2,
        s: 150,
        p: 4,
        k: 9596,
        norm: 10.44435,
        thr_snr_db: 7.2,
    },
    LevelSpec {
        level: 12,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 8,
            num_carriers: 49,
            markers: 1,
        },
        bps: 2,
        s: 150,
        p: 8,
        k: 11512,
        norm: 10.44435,
        thr_snr_db: 8.5,
    },
    LevelSpec {
        level: 13,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 8,
            num_carriers: 49,
            markers: 1,
        },
        bps: 3,
        s: 150,
        p: 4,
        k: 14398,
        norm: 10.44435,
        thr_snr_db: 11.2,
    },
    LevelSpec {
        level: 14,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 8,
            num_carriers: 49,
            markers: 1,
        },
        bps: 3,
        s: 150,
        p: 8,
        k: 17276,
        norm: 10.44435,
        thr_snr_db: 13.2,
    },
    LevelSpec {
        level: 15,
        extra: false,
        waveform: Waveform::OfdmQam {
            first_bin: 8,
            num_carriers: 49,
            markers: 1,
        },
        bps: 4,
        s: 155,
        p: 10,
        k: 21710,
        norm: 8.82035,
        thr_snr_db: 14.2,
    },
    LevelSpec {
        level: 16,
        extra: false,
        waveform: Waveform::OfdmQam {
            first_bin: 8,
            num_carriers: 49,
            markers: 1,
        },
        bps: 5,
        s: 155,
        p: 8,
        k: 26056,
        norm: 10.01805,
        thr_snr_db: 17.2,
    },
    LevelSpec {
        level: 17,
        extra: true,
        waveform: Waveform::OfdmQam {
            first_bin: 27,
            num_carriers: 11,
            markers: 4,
        },
        bps: 5,
        s: 51,
        p: 8,
        k: 1704,
        norm: 4.67,
        thr_snr_db: 5.4,
    },
];

// ── 2750 Hz table (records 1..=17) ───────────────────────────────────────────

pub const LEVELS_2750: [LevelSpec; 17] = [
    LevelSpec {
        level: 1,
        extra: false,
        waveform: Waveform::Fsk {
            sps: 128,
            first_bin: 24,
            last_bin: 103,
            step: 2,
        },
        bps: 3,
        s: 125,
        p: 1,
        k: 96,
        norm: 1.41,
        thr_snr_db: -13.6,
    },
    LevelSpec {
        level: 2,
        extra: false,
        waveform: Waveform::Fsk {
            sps: 64,
            first_bin: 12,
            last_bin: 51,
            step: 2,
        },
        bps: 3,
        s: 229,
        p: 1,
        k: 200,
        norm: 1.41,
        thr_snr_db: -11.2,
    },
    LevelSpec {
        level: 3,
        extra: false,
        waveform: Waveform::Fsk {
            sps: 64,
            first_bin: 12,
            last_bin: 51,
            step: 2,
        },
        bps: 4,
        s: 229,
        p: 2,
        k: 402,
        norm: 1.41,
        thr_snr_db: -9.4,
    },
    LevelSpec {
        level: 4,
        extra: false,
        waveform: Waveform::Fsk {
            sps: 32,
            first_bin: 6,
            last_bin: 25,
            step: 1,
        },
        bps: 4,
        s: 396,
        p: 2,
        k: 736,
        norm: 1.41,
        thr_snr_db: -6.6,
    },
    LevelSpec {
        level: 5,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_2750_3,
            pulse: PskPulse::Rc,
            markers: 12,
        },
        bps: 2,
        s: 376,
        p: 2,
        k: 1080,
        norm: 0.75,
        thr_snr_db: -3.6,
    },
    LevelSpec {
        level: 6,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_2750_4,
            pulse: PskPulse::Rc,
            markers: 9,
        },
        bps: 2,
        s: 365,
        p: 2,
        k: 1410,
        norm: 0.86,
        thr_snr_db: -2.4,
    },
    LevelSpec {
        level: 7,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_2750_6,
            pulse: PskPulse::Rrc2,
            markers: 6,
        },
        bps: 2,
        s: 355,
        p: 2,
        k: 2076,
        norm: 1.73,
        thr_snr_db: -0.6,
    },
    LevelSpec {
        level: 8,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_2750_8,
            pulse: PskPulse::Rrc2,
            markers: 5,
        },
        bps: 2,
        s: 352,
        p: 2,
        k: 2754,
        norm: 2.0,
        thr_snr_db: 0.4,
    },
    LevelSpec {
        level: 9,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_2750_10,
            pulse: PskPulse::Rrc1,
            markers: 4,
        },
        bps: 2,
        s: 349,
        p: 2,
        k: 3424,
        norm: 2.23,
        thr_snr_db: 1.3,
    },
    LevelSpec {
        level: 10,
        extra: false,
        waveform: Waveform::Psk {
            carriers_hz: PSK_2750_13,
            pulse: PskPulse::Rrc1,
            markers: 3,
        },
        bps: 2,
        s: 349,
        p: 2,
        k: 4466,
        norm: 2.5422,
        thr_snr_db: 2.3,
    },
    LevelSpec {
        level: 11,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 3,
            num_carriers: 59,
            markers: 1,
        },
        bps: 2,
        s: 150,
        p: 2,
        k: 8667,
        norm: 11.4219,
        thr_snr_db: 6.0,
    },
    LevelSpec {
        level: 12,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 3,
            num_carriers: 59,
            markers: 1,
        },
        bps: 2,
        s: 150,
        p: 4,
        k: 11556,
        norm: 11.4219,
        thr_snr_db: 8.0,
    },
    LevelSpec {
        level: 13,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 3,
            num_carriers: 59,
            markers: 1,
        },
        bps: 2,
        s: 150,
        p: 8,
        k: 13864,
        norm: 11.4219,
        thr_snr_db: 9.3,
    },
    LevelSpec {
        level: 14,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 3,
            num_carriers: 59,
            markers: 1,
        },
        bps: 3,
        s: 150,
        p: 4,
        k: 17338,
        norm: 11.4219,
        thr_snr_db: 11.8,
    },
    LevelSpec {
        level: 15,
        extra: false,
        waveform: Waveform::OfdmDpsk {
            first_bin: 3,
            num_carriers: 59,
            markers: 1,
        },
        bps: 3,
        s: 150,
        p: 8,
        k: 20804,
        norm: 11.4219,
        thr_snr_db: 14.0,
    },
    LevelSpec {
        level: 16,
        extra: false,
        waveform: Waveform::OfdmQam {
            first_bin: 3,
            num_carriers: 59,
            markers: 1,
        },
        bps: 4,
        s: 155,
        p: 10,
        k: 26145,
        norm: 9.6459,
        thr_snr_db: 15.0,
    },
    LevelSpec {
        level: 17,
        extra: false,
        waveform: Waveform::OfdmQam {
            first_bin: 3,
            num_carriers: 59,
            markers: 1,
        },
        bps: 5,
        s: 155,
        p: 8,
        k: 31376,
        norm: 10.9557,
        thr_snr_db: 18.0,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Cross-check every single derived quantity (F, data_cells, N, pad_bits, lead_in)
    /// against the normative speed-level tables in SPEEDBIRD's VARA HF spec.
    #[test]
    fn spec_tables_500hz_exact() {
        // (level, F, data_cells, N, pad_bits, lead_in)
        let expected: &[(u8, usize, usize, usize, usize, usize)] = &[
            (1, 12, 100, 300, 0, 2),
            (2, 25, 204, 612, 0, 4),
            (3, 37, 202, 606, 0, 4),
            (4, 46, 748, 748, 0, 8),
            (5, 93, 750, 1500, 0, 8),
            (6, 135, 1086, 2172, 0, 8),
            (7, 197, 1584, 3168, 0, 4),
            (8, 263, 1584, 3168, 0, 4),
            (9, 315, 1584, 3168, 1, 4),
            (10, 395, 1584, 4752, 0, 4),
            (11, 474, 1584, 4752, 0, 4),
            (12, 594, 1430, 5720, 2, 5),
            (13, 713, 1430, 7150, 3, 5),
            (14, 107, 862, 1724, 0, 8),
            (15, 8, 68, 204, 0, 2),
            (16, 213, 429, 2145, 3, 5),
            (17, 213, 429, 2145, 3, 5),
        ];
        for &(lvl, f, cells, n, pad, lead) in expected {
            let r = Bandwidth::Bw500.record(lvl);
            assert_eq!(r.level, lvl);
            assert_eq!(r.frame_bytes(), f, "500 L{lvl} F");
            assert_eq!(r.data_cells(), cells, "500 L{lvl} cells");
            assert_eq!(r.n_coded_bits(), n, "500 L{lvl} N");
            assert_eq!(r.pad_bits(), pad, "500 L{lvl} pad");
            assert_eq!(r.lead_in_symbols(), lead, "500 L{lvl} lead_in");
        }
    }

    #[test]
    fn spec_tables_2300hz_exact() {
        let expected: &[(u8, usize, usize, usize, usize, usize)] = &[
            (1, 12, 100, 300, 0, 2),
            (2, 25, 204, 612, 0, 4),
            (3, 50, 204, 816, 0, 6),
            (4, 92, 371, 1484, 0, 12),
            (5, 135, 1086, 2172, 0, 8),
            (6, 176, 1416, 2832, 0, 8),
            (7, 259, 2082, 4164, 0, 8),
            (8, 344, 2760, 5520, 0, 8),
            (9, 428, 3430, 6860, 0, 8),
            (10, 899, 7203, 14406, 0, 4),
            (11, 1199, 7203, 14406, 0, 4),
            (12, 1439, 7203, 14406, 4, 4),
            (13, 1799, 7203, 21609, 0, 4),
            (14, 2159, 7203, 21609, 2, 4),
            (15, 2713, 6517, 26068, 4, 5),
            (16, 3257, 6517, 32585, 3, 5),
            (17, 213, 429, 2145, 3, 5),
        ];
        for &(lvl, f, cells, n, pad, lead) in expected {
            let r = Bandwidth::Bw2300.record(lvl);
            assert_eq!(r.level, lvl);
            assert_eq!(r.frame_bytes(), f, "2300 L{lvl} F");
            assert_eq!(r.data_cells(), cells, "2300 L{lvl} cells");
            assert_eq!(r.n_coded_bits(), n, "2300 L{lvl} N");
            assert_eq!(r.pad_bits(), pad, "2300 L{lvl} pad");
            assert_eq!(r.lead_in_symbols(), lead, "2300 L{lvl} lead_in");
        }
    }

    #[test]
    fn spec_tables_2750hz_exact() {
        let expected: &[(u8, usize, usize, usize, usize, usize)] = &[
            (1, 12, 100, 300, 0, 2),
            (2, 25, 204, 612, 0, 4),
            (3, 50, 204, 816, 0, 6),
            (4, 92, 371, 1484, 0, 12),
            (5, 135, 1086, 2172, 0, 8),
            (6, 176, 1416, 2832, 0, 8),
            (7, 259, 2082, 4164, 0, 8),
            (8, 344, 2760, 5520, 0, 8),
            (9, 428, 3430, 6860, 0, 8),
            (10, 558, 4472, 8944, 0, 8),
            (11, 1083, 8673, 17346, 0, 4),
            (12, 1444, 8673, 17346, 0, 4),
            (13, 1733, 8673, 17346, 4, 4),
            (14, 2167, 8673, 26019, 0, 4),
            (15, 2600, 8673, 26019, 2, 4),
            (16, 3268, 7847, 31388, 2, 5),
            (17, 3922, 7847, 39235, 3, 5),
        ];
        for &(lvl, f, cells, n, pad, lead) in expected {
            let r = Bandwidth::Bw2750.record(lvl);
            assert_eq!(r.level, lvl);
            assert_eq!(r.frame_bytes(), f, "2750 L{lvl} F");
            assert_eq!(r.data_cells(), cells, "2750 L{lvl} cells");
            assert_eq!(r.n_coded_bits(), n, "2750 L{lvl} N");
            assert_eq!(r.pad_bits(), pad, "2750 L{lvl} pad");
            assert_eq!(r.lead_in_symbols(), lead, "2750 L{lvl} lead_in");
        }
    }
}
