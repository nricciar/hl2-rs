//! End-to-end tests against synthetic HL2 baseband, rendered the way the HL2
//! delivers it: **frequency-inverted**, and very quiet.

use super::*;

/// HL2 baseband is tiny: about this for an S5 signal on 80 m.
const LEVEL: f32 = 2e-6;

/// Gaussian noise from a fixed seed.
struct Noise(u64);

impl Noise {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Complex Gaussian of unit power.
    fn next(&mut self) -> C32 {
        let r = (-(1.0 - self.unit()).max(1e-9).ln()).sqrt();
        C32::from_polar(r, std::f32::consts::TAU * self.unit())
    }
}

/// The band: noise plus stations, at `rate`.
struct Band {
    rate: f64,
    iq: Vec<C32>,
}

impl Band {
    /// `secs` of noise with `n0` power per Hz of 1, so a station's amplitude
    /// sets its SNR.
    fn new(rate: f64, secs: f64, seed: u64) -> Self {
        let mut n = Noise(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let a = rate.sqrt() as f32;
        Band {
            rate,
            iq: (0..(secs * rate) as usize).map(|_| n.next() * a).collect(),
        }
    }

    /// Add `sig` from `at` seconds, `snr` dB over the noise in 47 Hz.
    fn add(&mut self, sig: &[C32], at: f64, snr: f64) {
        let a = (47.0 * 10f64.powf(snr / 10.0)).sqrt() as f32;
        let from = (at * self.rate) as usize;
        for (d, s) in self.iq[from..].iter_mut().zip(sig) {
            *d += s * a;
        }
    }

    fn rtty(&mut self, text: &str, off: f64, at: f64, snr: f64) {
        let keys = rtty::tx::keying(text, 45.45);
        let sig = rtty::tx::render(&keys, off, false, self.rate);
        self.add(&sig, at, snr);
    }

    fn psk(&mut self, text: &str, off: f64, baud: f64, at: f64, snr: f64) {
        let sig = psk::tx::render(&psk::tx::keying(text, 32), off, baud, self.rate);
        self.add(&sig, at, snr);
    }

    /// Run it past a skimmer on `nco`, as the HL2 would send it, and collect
    /// the last reading of every track.
    fn skim(&self, nco: u32) -> Vec<(SkimSpot, SpotInfo)> {
        let mut sk = DigiSkimmer::new(self.rate as u32, nco);
        let scale = LEVEL / (47.0f32 * 30.0).sqrt();
        let wire: Vec<C32> = self.iq.iter().map(|z| z.conj() * scale).collect();
        let mut seen: Vec<(SkimSpot, SpotInfo)> = Vec::new();
        for block in wire.chunks(8192) {
            sk.process(block);
            for s in sk.spots_detailed(1) {
                match seen.iter_mut().find(|o| o.0.id == s.0.id) {
                    Some(o) => *o = s,
                    None => seen.push(s),
                }
            }
        }
        seen
    }
}

fn find<'a>(spots: &'a [(SkimSpot, SpotInfo)], call: &str) -> &'a SkimSpot {
    let hit = spots.iter().find(|s| s.0.callsign.as_deref() == Some(call));
    &hit.unwrap_or_else(|| panic!("{call} not heard in {spots:#?}"))
        .0
}

const RATES: [f64; 4] = [48_000.0, 96_000.0, 192_000.0, 384_000.0];

#[test]
fn the_low_quantile_floor_is_the_noise() {
    let band = Band::new(48_000.0, 6.0, 1);
    let mut sk = DigiSkimmer::new(48_000, 14_090_000);
    let mut ratios = Vec::new();
    for b in band.iq.chunks(8192) {
        sk.process(b);
        if sk.frames > 40 {
            let n0 = sk.floor.iter().sum::<f32>() / sk.floor.len() as f32 * sk.n0_per_floor;
            ratios.push(n0);
        }
    }
    let mean = ratios.iter().sum::<f32>() / ratios.len() as f32;
    assert!(
        (mean - 1.0).abs() < 0.08,
        "floor is {mean} of the true noise"
    );
}

#[test]
fn rtty_is_read_at_every_rate_and_on_frequency() {
    for (i, rate) in RATES.into_iter().enumerate() {
        // Either side of the NCO, each at a low and a high rate.
        {
            let off = [-9_004.0, 6_013.7][i % 2];
            let mut b = Band::new(rate, 12.0, 2);
            b.rtty(
                "~~CQ TEST K3LR K3LR CQ ~~~~CQ TEST K3LR K3LR CQ ",
                off,
                1.0,
                20.0,
            );
            let spots = b.skim(14_090_000);
            assert_eq!(spots.len(), 1, "{rate} {off}: {spots:#?}");
            let s = find(&spots, "K3LR");
            assert_eq!(s.mode, SkimMode::Rtty45);
            assert!(s.spottable, "{rate} {off}: {spots:?}");
            // Mark is the upper tone.
            let want = 14_090_000.0 + off + 85.0;
            assert!((s.freq_hz as f64 - want).abs() < 4.0, "{rate} {off}: {s:?}");
            assert!((s.snr_db - 20).abs() <= 3, "{s:?}");
        }
    }
}

#[test]
fn every_psk_speed_is_read_at_every_rate_and_on_frequency() {
    for (i, rate) in RATES.into_iter().enumerate() {
        for (baud, mode) in [
            (31.25, SkimMode::Psk31),
            (62.5, SkimMode::Psk63),
            (125.0, SkimMode::Psk125),
        ] {
            {
                let off = [-8_003.3, -7_421.0][i % 2];
                let mut b = Band::new(rate, 14.0, 3);
                let n = if baud < 40.0 { 1 } else { 3 };
                let text = "cq cq de K1ABC K1ABC pse k ".repeat(n);
                b.psk(&text, off, baud, 1.0, 18.0);
                // 14.080 puts these on 14.072: under FST4's 14.071 passband.
                let spots = b.skim(14_080_000);
                assert_eq!(spots.len(), 1, "{rate} {baud} {off}: {spots:#?}");
                let s = find(&spots, "K1ABC");
                assert_eq!(s.mode, mode);
                assert!(s.spottable, "{rate} {baud} {off}: {spots:?}");
                let want = 14_080_000.0 + off;
                assert!((s.freq_hz as f64 - want).abs() < 2.0, "{off}: {s:?}");
            }
        }
    }
}

/// `n` made-up calls that are not one edit apart.
fn calls(n: usize) -> Vec<String> {
    let l = |k: usize| (b'A' + (k % 26) as u8) as char;
    (0..n)
        .map(|i| {
            format!(
                "{}{}{}{}",
                l(i * 7 + 10),
                i % 8 + 2,
                l(i * 11 + 3),
                l(i * 5 + 1)
            )
        })
        .collect()
}

/// A packed contest band: 40 stations 300 Hz apart, 30 dB from loudest to
/// weakest, all sending at once. The calls sent, and what was heard.
fn contest(seed: u64) -> (Vec<String>, Vec<(SkimSpot, SpotInfo)>) {
    let mut b = Band::new(192_000.0, 14.0, 4 + seed);
    let calls = calls(40);
    let k = seed as usize;
    for (i, c) in calls.iter().enumerate() {
        let off = -6_000.0 + 300.0 * i as f64 + ((i * 37 + k * 11) % 40) as f64 - 20.0;
        let snr = 12.0 + ((i * 13 + k * 7) % 31) as f64;
        let text = format!("~~CQ TEST {c} {c} CQ ").repeat(3);
        b.rtty(&text, off, 0.5 + ((i + k) % 7) as f64 * 0.31, snr);
    }
    let spots = b.skim(14_090_000);
    (calls, spots)
}

#[test]
fn a_full_contest_band_is_read() {
    let (calls, spots) = contest(0);
    let heard = calls
        .iter()
        .filter(|c| spots.iter().any(|s| s.0.callsign.as_ref() == Some(c)))
        .count();
    let wrong: Vec<_> = spots
        .iter()
        .filter(|s| s.0.spottable && !calls.contains(s.0.callsign.as_ref().unwrap()))
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(heard >= 35, "only {heard} of 40 read");
}

/// The replay: a short exchange is over almost before it is noticed.
#[test]
fn a_short_exchange_is_read_from_its_start() {
    let mut b = Band::new(96_000.0, 9.0, 5);
    b.rtty("~TU K3LR 599 123 123 ", 4_000.0, 3.0, 18.0);
    let spots = b.skim(14_090_000);
    assert_eq!(find(&spots, "K3LR").text, "TU K3LR 599 123 123");
}

/// PSK31 stations 80 Hz apart, 15 dB different.
#[test]
fn neighbouring_psk31_stations_are_told_apart() {
    let mut b = Band::new(48_000.0, 16.0, 6);
    for (i, c) in ["K1ABC", "W9XYZ", "N5KO"].iter().enumerate() {
        let snr = [12.0, 27.0, 14.0][i];
        b.psk(
            &format!("cq cq de {c} {c} {c} k "),
            1_000.0 + 80.0 * i as f64,
            31.25,
            1.0,
            snr,
        );
    }
    let spots = b.skim(14_070_000);
    for c in ["K1ABC", "W9XYZ", "N5KO"] {
        find(&spots, c);
    }
}

#[test]
fn nothing_else_on_the_band_is_a_station() {
    let rate = 96_000.0;
    let nco = 14_085_000;
    let mut r = Noise(99);
    // Noise alone.
    assert_eq!(Band::new(rate, 20.0, 7).skim(nco), vec![]);

    let mut b = Band::new(rate, 30.0, 8);
    let n = b.iq.len();
    let tone = |f: f64, on: &dyn Fn(f64) -> bool| -> Vec<C32> {
        (0..n)
            .map(|i| {
                let t = i as f64 / rate;
                let a = f32::from(on(t));
                C32::from_polar(
                    a,
                    ((std::f64::consts::TAU * f * t) % std::f64::consts::TAU) as f32,
                )
            })
            .collect()
    };
    // Birdies in the PSK sub-band, two of them an RTTY shift apart.
    for f in [-14_000.0, -13_830.0, -12_500.0] {
        b.add(&tone(f, &|_| true), 0.0, 25.0);
    }
    // Morse at PSK31's own rhythm, and at others.
    for (f, dits) in [(-13_300.0, 15.625), (-13_000.0, 10.0), (3_000.0, 12.0)] {
        b.add(&morse(&mut r, f, dits / 2.0 * 2.4, rate, 30.0), 0.0, 25.0);
    }
    // FT8: 8-FSK, 6.25 baud, several stations over a couple of kHz, two of
    // them 170 Hz apart.
    for f in [-4_500.0, -4_330.0, -4_000.0, -3_700.0, 5_000.0, 5_170.0] {
        let mut ph = 0.0f64;
        let mut step = 0.0;
        let sig: Vec<C32> = (0..n)
            .map(|i| {
                if i % (rate * 0.16) as usize == 0 {
                    let k = (r.unit() * 8.0) as f64;
                    step = std::f64::consts::TAU * (f + 6.25 * k.floor()) / rate;
                }
                ph = (ph + step) % std::f64::consts::TAU;
                C32::from_polar(1.0, ph as f32)
            })
            .collect();
        b.add(&sig, 0.0, 22.0);
    }
    // FSK with RTTY's shift and speed but no framing (a data burst mode).
    let keys: Vec<(bool, f64)> = (0..1_300).map(|_| (r.unit() > 0.5, 1.0 / 45.45)).collect();
    b.add(&rtty::tx::render(&keys, 9_000.0, false, rate), 0.0, 25.0);
    let keys: Vec<(bool, f64)> = (0..2_200).map(|_| (r.unit() > 0.5, 1.0 / 75.0)).collect();
    b.add(&rtty::tx::render(&keys, 11_000.0, false, rate), 0.0, 25.0);

    let spots = b.skim(nco);
    let named: Vec<_> = spots.iter().filter(|s| s.0.callsign.is_some()).collect();
    assert!(named.is_empty(), "{named:#?}");
    assert!(spots.is_empty(), "{spots:#?}");
}

/// Random Morse at `wpm`, with 5 ms edges.
fn morse(r: &mut Noise, off: f64, wpm: f64, rate: f64, secs: f64) -> Vec<C32> {
    let dit = 1.2 / wpm;
    let mut on = Vec::new();
    let mut t = 0.0;
    while t < secs {
        let len = if r.unit() < 0.55 { dit } else { 3.0 * dit };
        on.push((t, t + len));
        let gap = r.unit();
        t += len
            + dit
                * if gap < 0.6 {
                    1.0
                } else if gap < 0.9 {
                    3.0
                } else {
                    7.0
                };
    }
    let mut k = 0;
    (0..(secs * rate) as usize)
        .map(|i| {
            let t = i as f64 / rate;
            while on[k].1 < t && k + 1 < on.len() {
                k += 1;
            }
            let edge = ((t - on[k].0).min(on[k].1 - t) / 0.005).clamp(0.0, 1.0);
            let a = 0.5 * (1.0 - (std::f64::consts::PI * edge).cos());
            let ph = (std::f64::consts::TAU * off * t) % std::f64::consts::TAU;
            C32::from_polar(a as f32, ph as f32)
        })
        .collect()
}

/// 60 Morse stations 170 Hz apart: every neighbour a possible tone pair.
fn cw_contest(seed: u64) -> Vec<(SkimSpot, SpotInfo)> {
    let rate = 96_000.0;
    let mut r = Noise(seed * 7_919 + 5);
    let mut b = Band::new(rate, 30.0, 12 + seed);
    for i in 0..60 {
        let off = -8_000.0 + 170.0 * i as f64 + (r.unit() * 20.0) as f64;
        let wpm = 18.0 + (r.unit() * 20.0) as f64;
        let snr = 10.0 + (r.unit() * 25.0) as f64;
        b.add(&morse(&mut r, off, wpm, rate, 30.0), 0.0, snr);
    }
    b.skim(7_040_000)
}

/// On 40 m the RTTY range runs through the CW sub-band. A CW contest there is
/// full of carriers 170 Hz apart, all keyed.
#[test]
fn a_cw_contest_is_not_rtty() {
    let spots = cw_contest(0);
    assert!(spots.iter().all(|s| s.0.callsign.is_none()), "{spots:#?}");
    assert!(spots.len() <= 1, "{spots:#?}");
}

/// The same over many bands. Run with `--ignored --nocapture`.
#[test]
#[ignore = "a measurement, not an assertion"]
fn false_alarm_sweep() {
    let (mut rows, mut named, mut spotted) = (0, 0, 0);
    let seeds = 12u64;
    for seed in 1..=seeds {
        for (s, _) in cw_contest(seed) {
            rows += 1;
            named += usize::from(s.callsign.is_some());
            spotted += usize::from(s.spottable);
        }
    }
    println!(
        "{} band-minutes of CW contest: {rows} rows, {named} named, {spotted} spottable",
        seeds as f64 / 2.0
    );
    let (mut read, mut wrong) = (0, 0);
    for seed in 1..7 {
        let (calls, spots) = contest(seed);
        for (s, _) in spots.iter().filter(|s| s.0.spottable) {
            let right = calls.contains(s.callsign.as_ref().expect("spottable has a call"));
            read += usize::from(right);
            wrong += usize::from(!right);
        }
    }
    println!("6 RTTY contests of 40 stations: {read} of 240 spottable, {wrong} wrong");
}

#[test]
fn stations_outside_their_sub_band_are_ignored() {
    let mut b = Band::new(96_000.0, 10.0, 9);
    // PSK31 up at 14.090; RTTY in the FT8 window and above 14.150.
    b.psk("cq cq de K1ABC K1ABC k ", 0.0, 31.25, 0.5, 25.0);
    assert_eq!(b.skim(14_090_000), vec![]);
    let mut b = Band::new(96_000.0, 10.0, 9);
    b.rtty(
        "~~CQ TEST K3LR K3LR CQ CQ TEST K3LR K3LR CQ ",
        5_500.0,
        0.5,
        25.0,
    );
    assert_eq!(b.skim(14_070_000), vec![]);
    assert_eq!(b.skim(14_150_000), vec![]);
    // Broadcast: nothing covered, nothing done.
    let sk = DigiSkimmer::new(384_000, 9_600_000);
    assert!(!sk.any && sk.coverage().is_empty());
}

/// Both sides of a contact on one frequency: only the one signing is spotted,
/// and a reply comes back to the same channel.
#[test]
fn a_contact_names_the_station_sending() {
    let mut b = Band::new(48_000.0, 24.0, 10);
    b.rtty("~~CQ TEST K3LR K3LR CQ ", 2_000.0, 0.5, 20.0);
    b.rtty("~DE N5KO N5KO ", 2_012.0, 6.0, 16.0);
    b.rtty("~N5KO 599 001 001 ~", 2_000.0, 10.0, 20.0);
    b.rtty("~TU K3LR CQ ", 2_000.0, 18.0, 20.0);
    let spots = b.skim(14_090_000);
    let s = spots.last().unwrap();
    assert_eq!(s.0.callsign.as_deref(), Some("K3LR"), "{spots:#?}");
    assert!(s.0.spottable, "{spots:#?}");
}

/// How weak a station can be. Run with `--ignored --nocapture`.
#[test]
#[ignore = "a measurement, not an assertion"]
fn sensitivity_sweep() {
    println!("dB in 47 Hz (3 kHz) | spotted: RTTY  PSK31  PSK63  PSK125   of 10");
    for snr in [18.0, 15.0, 12.0, 10.0, 8.0, 6.0, 4.0] {
        let trial = |seed: u64, which: usize| {
            let mut b = Band::new(48_000.0, 20.0, 100 + seed);
            let off = 2_000.0 + 17.3 * seed as f64;
            match which {
                0 => b.rtty(&"~~CQ TEST K3LR K3LR CQ ".repeat(3), off, 1.0, snr),
                k => {
                    let baud = psk::BAUDS[k - 1];
                    let n = [2, 4, 8][k - 1];
                    b.psk(
                        &"cq de K3LR K3LR k ".repeat(n),
                        off - 1_500.0,
                        baud,
                        1.0,
                        snr,
                    );
                }
            }
            let nco = if which == 0 { 14_090_000 } else { 14_070_000 };
            let hit =
                |s: &(SkimSpot, SpotInfo)| s.0.spottable && s.0.callsign.as_deref() == Some("K3LR");
            b.skim(nco).iter().any(hit)
        };
        let n: Vec<usize> = (0..4)
            .map(|w| (0..10).filter(|&s| trial(s, w)).count())
            .collect();
        println!(
            "{snr:5.0} ({:4.0})           {:12}{:7}{:7}{:8}",
            snr - 10.0 * (3000.0f64 / 47.0).log10(),
            n[0],
            n[1],
            n[2],
            n[3]
        );
    }
}

/// What a slot costs at the widest rate on a contest weekend. Run with
/// `--ignored --nocapture --release`.
#[test]
#[ignore = "a measurement, not an assertion"]
fn cost_of_a_busy_slot() {
    let secs = 10.0;
    for stations in [0usize, 100] {
        let mut b = Band::new(384_000.0, secs, 11);
        for (i, c) in calls(stations).iter().enumerate() {
            b.rtty(
                &format!("~~CQ TEST {c} {c} CQ ").repeat(3),
                -12_000.0 + 400.0 * i as f64,
                0.0,
                25.0,
            );
        }
        let mut sk = DigiSkimmer::new(384_000, 14_100_000);
        let wire: Vec<C32> = b.iq.iter().map(|z| z.conj()).collect();
        let t = std::time::Instant::now();
        for block in wire.chunks(8192) {
            sk.process(block);
        }
        println!(
            "{stations} stations: {:.1} % of a core, {} tracks",
            t.elapsed().as_secs_f64() / secs * 100.0,
            sk.tracks.len()
        );
    }
}
