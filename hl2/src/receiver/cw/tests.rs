//! End-to-end skimmer tests against synthetic HL2 baseband.
//!
//! Every clip is rendered the way the HL2 delivers it — **frequency-inverted**
//! (a station `f` above the NCO sits at `-f` complex baseband) — so these also
//! pin [`CwSkimmer::process`]'s conjugation: get it wrong and every spot lands
//! mirrored about the NCO.

use super::*;

/// Keyed-carrier on intervals (seconds) for `text` at `wpm`, starting at
/// `lead` seconds.
fn key_intervals(text: &str, wpm: f32, lead: f64) -> (Vec<(f64, f64)>, f64) {
    let dit = 1.2 / wpm as f64;
    let mut t = lead;
    let mut on = Vec::new();
    for ch in text.chars() {
        if ch == ' ' {
            // Word gap is seven units; three already follow every character.
            t += 4.0 * dit;
            continue;
        }
        let Some(code) = hl2_deepcw::morse_encode(ch) else {
            continue;
        };
        for e in code.chars() {
            let len = if e == '.' { dit } else { 3.0 * dit };
            on.push((t, t + len));
            t += len + dit;
        }
        t += 2.0 * dit;
    }
    (on, t)
}

/// A keyed carrier `off_hz` above the NCO (true orientation), amplitude
/// `amp`, rendered as the HL2 sends it (inverted), with raised-cosine 5 ms
/// edges. Half a second of silence leads; three seconds trail so the skimmer
/// sees the station stop and takes the decode that reads its tail.
fn synth(text: &str, off_hz: f64, wpm: f32, rate: f64, amp: f32) -> Vec<C32> {
    let (on, end) = key_intervals(text, wpm, 0.5);
    let n = ((end + 3.0) * rate) as usize;
    let ramp = 0.005;
    let mut out = Vec::with_capacity(n);
    let mut seg = 0usize;
    // HL2 inversion: true +f is complex -f on the wire.
    let dphi = -std::f64::consts::TAU * off_hz / rate;
    for j in 0..n {
        let t = j as f64 / rate;
        while seg < on.len() && on[seg].1 < t {
            seg += 1;
        }
        let a = match on.get(seg) {
            Some(&(s, e)) if t >= s && t <= e => {
                let edge = (t - s).min(e - t);
                if edge >= ramp {
                    1.0
                } else {
                    0.5 * (1.0 - (std::f64::consts::PI * edge / ramp).cos())
                }
            }
            _ => 0.0,
        };
        let ph = dphi * j as f64;
        out.push(C32::new(
            (a * ph.cos()) as f32 * amp,
            (a * ph.sin()) as f32 * amp,
        ));
    }
    out
}

/// Mix clips and add one white noise floor (amplitude `noise` per component).
fn mix(parts: &[Vec<C32>], noise: f32, seed: u32) -> Vec<C32> {
    let len = parts.iter().map(Vec::len).max().unwrap_or(0);
    let mut out = vec![C32::default(); len];
    for p in parts {
        for (o, s) in out.iter_mut().zip(p) {
            *o += *s;
        }
    }
    let mut seed = seed;
    let mut r = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    for o in out.iter_mut() {
        *o += C32::new(noise * r(), noise * r());
    }
    out
}

fn skimmer(rate: u32, nco: u32) -> CwSkimmer {
    CwSkimmer::new(rate, nco, DEFAULT_MAX_DECODED).expect("model loads")
}

/// Feed a clip the way the server does, letting the decoders keep up so which
/// windows the pool took (and so each station's final text) is deterministic,
/// then drain whatever is still owed.
///
/// Returns every spot seen along the way, latest reading per track — what a
/// client watching the ~1 s snapshots would have shown. A station that stops
/// is pruned a few seconds later, so the final snapshot alone would miss
/// anyone who finished before the clip did.
fn run(sk: &mut CwSkimmer, iq: &[C32], slot: u8) -> Vec<SkimSpot> {
    run_detailed(sk, iq, slot)
        .into_iter()
        .map(|(s, _)| s)
        .collect()
}

/// [`run`], keeping each spot's [`SpotInfo`].
fn run_detailed(sk: &mut CwSkimmer, iq: &[C32], slot: u8) -> Vec<(SkimSpot, SpotInfo)> {
    let mut seen: std::collections::BTreeMap<u64, (SkimSpot, SpotInfo)> = Default::default();
    let mut collect = |sk: &CwSkimmer| {
        for (s, i) in sk.spots_detailed(slot) {
            seen.insert(s.id, (s, i));
        }
    };
    for chunk in iq.chunks(8192) {
        sk.process(chunk);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while std::time::Instant::now() < deadline && sk.outstanding > 0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
            sk.process(&[]);
        }
        collect(sk);
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    while std::time::Instant::now() < deadline && sk.busy() {
        sk.process(&[]);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    collect(sk);
    seen.into_values().collect()
}

fn spot_for<'a>(spots: &'a [SkimSpot], call: &str) -> &'a SkimSpot {
    spots
        .iter()
        .find(|s| s.callsign.as_deref() == Some(call))
        .unwrap_or_else(|| panic!("{call} not spotted; got {spots:#?}"))
}

#[test]
fn fft_size_tracks_the_rate() {
    assert_eq!(fft_size_for(48_000.0), 1024);
    assert_eq!(fft_size_for(96_000.0), 2048);
    assert_eq!(fft_size_for(192_000.0), 4096);
    assert_eq!(fft_size_for(384_000.0), 8192);
    assert_eq!(usable_half_span_hz(192_000), 86_400);
}

#[test]
fn decodes_several_stations_at_once() {
    let rate = 192_000;
    let nco = 14_030_000;
    let want = [
        ("CQ TEST DE W1AW W1AW K", "W1AW", 6_000.0, 18.0, 1.0),
        ("CQ CQ DE K5ZZ K5ZZ K", "K5ZZ", -2_500.0, 30.0, 0.06),
        ("CQ DE VK3XY VK3XY K", "VK3XY", 12_000.0, 24.0, 0.3),
    ];
    let parts: Vec<Vec<C32>> = want
        .iter()
        .map(|(text, _, off, wpm, amp)| synth(text, *off, *wpm, rate as f64, *amp))
        .collect();
    let iq = mix(&parts, 0.02, 0xC0FF_EE01);

    let mut sk = skimmer(rate, nco);
    let spots = run(&mut sk, &iq, 3);
    for (_, call, off, wpm, _) in want {
        let hit = spot_for(&spots, call);
        assert_eq!(hit.slot, 3);
        // `nco + off`: the inversion was undone (mirrored would be `nco - off`).
        let err = hit.freq_hz as f64 - (nco as f64 + off);
        assert!(err.abs() < 60.0, "{call} spotted {err:+.0} Hz off");
        assert!(
            (hit.wpm as f32 - wpm).abs() < 4.0,
            "{call} read as {} WPM, sent at {wpm}",
            hit.wpm
        );
    }
}

#[test]
fn reads_a_station_at_every_ddc_rate() {
    for rate in [48_000u32, 96_000, 384_000] {
        let nco = 7_025_000;
        // Inside the usable span and inside 40 m's 7.000–7.060 CW segment.
        let off = -(rate as f64 * 0.2).min(20_000.0);
        let iq = mix(
            &[synth("CQ DE K6XX K6XX K", off, 22.0, rate as f64, 0.5)],
            0.02,
            rate,
        );
        let mut sk = skimmer(rate, nco);
        let spots = run(&mut sk, &iq, 1);
        let hit = spot_for(&spots, "K6XX");
        let err = hit.freq_hz as f64 - (nco as f64 + off);
        assert!(err.abs() < 60.0, "{rate} Hz: spotted {err:+.0} Hz off");
    }
}

#[test]
fn only_cw_sub_band_signals_are_reported() {
    // NCO on 14.070 at 96 kHz: 14.022–14.070 is CW, 14.070–14.113 is not.
    let rate = 96_000;
    let nco = 14_070_000;
    let iq = mix(
        &[
            synth("CQ DE W1AW W1AW K", -20_000.0, 22.0, rate as f64, 0.5),
            synth("CQ DE K5ZZ K5ZZ K", 20_000.0, 22.0, rate as f64, 0.5),
        ],
        0.02,
        7,
    );
    let mut sk = skimmer(rate, nco);
    let spots = run(&mut sk, &iq, 1);
    spot_for(&spots, "W1AW");
    assert!(
        spots.iter().all(|s| s.freq_hz <= 14_070_000),
        "a spot outside the CW sub-band was reported: {spots:#?}"
    );
    assert_eq!(
        sk.coverage(),
        vec![SkimRange {
            kind: SkimKind::Cw,
            lo_hz: 14_026_800,
            hi_hz: 14_070_000
        }]
    );
}

#[test]
fn a_window_with_no_cw_allocation_does_nothing() {
    let rate = 192_000;
    let mut sk = skimmer(rate, 9_600_000);
    assert!(!sk.has_cw());
    assert!(sk.coverage().is_empty());
    let iq = mix(
        &[synth("CQ DE W1AW W1AW K", 5_000.0, 22.0, rate as f64, 0.5)],
        0.02,
        3,
    );
    assert!(run(&mut sk, &iq, 1).is_empty());
    assert!(sk.tracks.is_empty());
}

#[test]
fn a_rate_change_starts_from_a_clean_band() {
    let mut sk = skimmer(192_000, 14_030_000);
    let iq = mix(
        &[synth("CQ DE W1AW", 5_000.0, 22.0, 192_000.0, 0.5)],
        0.02,
        11,
    );
    run(&mut sk, &iq[..iq.len() / 2], 1);
    assert!(
        !sk.tracks.is_empty(),
        "the station should be tracked by now"
    );
    let old_ids: Vec<u64> = sk.tracks.iter().map(|t| t.id).collect();
    sk.set_rate(96_000);
    assert!(sk.tracks.is_empty());
    assert_eq!(sk.fft_size, 2048);
    // Ids keep counting so a late result for an old track can't land on a new one.
    run(
        &mut sk,
        &mix(
            &[synth("CQ DE W1AW", 5_000.0, 22.0, 96_000.0, 0.5)],
            0.02,
            12,
        ),
        1,
    );
    assert!(
        sk.tracks.iter().all(|t| !old_ids.contains(&t.id)),
        "a track id was reused after the rebuild"
    );
}

#[test]
fn a_strong_station_is_spotted_once() {
    // 47 dB over the floor: its key clicks raise keyed sidebands ~400 Hz either
    // side that cross the detection threshold. They must not become spots.
    let rate = 192_000;
    let nco = 14_030_000;
    let iq = mix(
        &[synth(
            "CQ CQ DE K5ZZ K5ZZ K",
            -2_500.0,
            30.0,
            rate as f64,
            1.0,
        )],
        0.02,
        1,
    );
    let mut sk = skimmer(rate, nco);
    let spots = run(&mut sk, &iq, 1);
    assert_eq!(spots.len(), 1, "{spots:#?}");
    assert_eq!(spots[0].callsign.as_deref(), Some("K5ZZ"));
}

#[test]
fn decodes_at_hl2_baseband_levels() {
    // What the HL2 actually delivers: an S5-ish 80 m station is ~2e-6 of full
    // scale (read off the panadapter, ~-37 dB on a 16k-point Hann FFT), with
    // the noise ~20 dB under it. Without per-window levelling this reached the
    // model a thousand times below where it copies anything, and nothing was
    // ever spotted. Two weaker and stronger stations either side, all tiny.
    let rate = 192_000;
    let nco = 3_550_000;
    let iq = mix(
        &[
            synth("CQ CQ DE N5RZ N5RZ K", -27_000.0, 24.0, rate as f64, 2e-6),
            synth("CQ CQ DE W9XT W9XT K", 18_000.0, 20.0, rate as f64, 6e-7),
        ],
        2e-8,
        11,
    );
    let mut sk = skimmer(rate, nco);
    let spots = run(&mut sk, &iq, 0);
    let a = spot_for(&spots, "N5RZ");
    assert!((a.freq_hz as f64 - 3_523_000.0).abs() < 60.0, "{a:?}");
    let b = spot_for(&spots, "W9XT");
    assert!((b.freq_hz as f64 - 3_568_000.0).abs() < 60.0, "{b:?}");
}

/// The spot-confidence gate (see `callsign.rs`): a station calling CQ with its
/// call doubled is heard cleanly twice, as the sender, on a steady carrier —
/// spottable, and on frequency to within a PSK Reporter-worthy 10 Hz at every
/// DDC rate, with the carrier deliberately off any bin centre.
#[test]
fn a_cq_with_a_doubled_call_is_spottable_on_frequency() {
    for rate in [48_000u32, 96_000, 192_000, 384_000] {
        let nco = 7_025_000;
        let off = -(rate as f64 * 0.2).min(20_000.0) + 17.0;
        let iq = mix(
            &[synth("CQ CQ DE K1ABC K1ABC K", off, 22.0, rate as f64, 0.5)],
            0.02,
            rate ^ 0x5EED,
        );
        let mut sk = skimmer(rate, nco);
        let spots = run_detailed(&mut sk, &iq, 1);
        let (hit, info) = spots
            .iter()
            .find(|(s, _)| s.callsign.as_deref() == Some("K1ABC"))
            .unwrap_or_else(|| panic!("{rate} Hz: K1ABC not spotted; got {spots:#?}"));
        let err = hit.freq_hz as f64 - (nco as f64 + off);
        assert!(
            err.abs() <= 10.0,
            "{rate} Hz: spotted {err:+.0} Hz off ({info:?})"
        );
        assert!(hit.spottable, "{rate} Hz: not spottable: {hit:?} {info:?}");
        assert!(info.sightings >= 2, "{info:?}");
        assert!(info.freq_std_hz <= MAX_FREQ_STD_HZ, "{info:?}");
    }
}

/// One transmission with the call sent once is shown, but is not enough
/// to post.
#[test]
fn a_call_heard_once_is_shown_but_not_spottable() {
    let rate = 192_000;
    let nco = 14_030_000;
    let iq = mix(
        &[synth(
            "CQ CQ CQ DE K1ABC K",
            4_000.0,
            22.0,
            rate as f64,
            0.5,
        )],
        0.02,
        21,
    );
    let mut sk = skimmer(rate, nco);
    let spots = run_detailed(&mut sk, &iq, 1);
    let (hit, info) = spots
        .iter()
        .find(|(s, _)| s.callsign.as_deref() == Some("K1ABC"))
        .unwrap_or_else(|| panic!("K1ABC not shown; got {spots:#?}"));
    assert!(!hit.spottable, "{hit:?} {info:?}");
    assert_eq!(info.reason, "few sightings", "{info:?}");
}

/// A station that only ever answers ("<call> DE <me>") names the station it
/// is calling, which is not on this frequency: never post that call.
#[test]
fn the_station_being_called_is_not_spotted() {
    let rate = 192_000;
    let nco = 14_030_000;
    let iq = mix(
        &[synth("W1AW W1AW DE", -6_000.0, 22.0, rate as f64, 0.5)],
        0.02,
        33,
    );
    let mut sk = skimmer(rate, nco);
    let spots = run(&mut sk, &iq, 1);
    assert!(
        spots.iter().all(|s| !s.spottable),
        "an addressee was marked spottable: {spots:#?}"
    );
}

/// Noise alone may produce the odd garbage read, but never a spottable call.
#[test]
fn noise_alone_spots_nothing() {
    let rate = 192_000;
    let nco = 14_030_000;
    let n = rate as usize * 20;
    let iq = mix(&[vec![C32::default(); n]], 0.02, 99);
    let mut sk = skimmer(rate, nco);
    let spots = run(&mut sk, &iq, 1);
    assert!(spots.iter().all(|s| !s.spottable), "{spots:#?}");
}

/// Contest density + QRM resilience: two CW stations spaced only 240 Hz apart
/// (previously suppressed by `PEAK_SPACING = 8` ≈ ±376 Hz) with a 14 dB power
/// ratio — and one placed near a coarse bin edge (+0.45 bin) — must both copy.
#[test]
fn closely_spaced_contest_stations_and_off_bin_carrier_both_copy() {
    let rate = 192_000;
    let nco = 14_030_000;
    let bin_hz = rate as f64 / fft_size_for(rate as f64) as f64;
    let f1 = 100.45 * bin_hz; // right near a coarse bin boundary!
    let f2 = f1 + 240.0; // only 240 Hz away (inside DeepCW's ±400 Hz slice)
    let iq = mix(
        &[
            synth("CQ CQ TEST DE W1AW W1AW W1AW K", f1, 22.0, rate as f64, 0.5),
            synth("CQ CQ TEST DE K9ZZ K9ZZ K9ZZ K", f2, 20.0, rate as f64, 0.1),
        ],
        0.02,
        0x5150,
    );
    let mut sk = skimmer(rate, nco);
    let spots = run(&mut sk, &iq, 1);
    spot_for(&spots, "W1AW");
    spot_for(&spots, "K9ZZ");
}

/// Signals falling inside known overlapping digital-mode passbands (e.g. 80 m
/// FT8 at 3.573–3.5766 MHz, 40 m FT4 at 7.0475–7.0511 MHz, 40 m WSPR at
/// 7.03995–7.04025 MHz) are masked out of the CW detector outright so they
/// never spawn tracks or noise spots, while CW outside those ranges copies.
#[cfg(all(feature = "ft8", feature = "ft4", feature = "wspr"))]
#[test]
fn rejects_signals_inside_known_digital_subbands() {
    assert!(is_excluded_digital(3_574_500.0)); // 80 m FT8
    assert!(is_excluded_digital(7_048_500.0)); // 40 m FT4 / FST4
    assert!(is_excluded_digital(7_040_100.0)); // 40 m WSPR
    assert!(!is_excluded_digital(3_530_000.0)); // 80 m CW
    assert!(!is_excluded_digital(7_030_000.0)); // 40 m CW

    let rate = 192_000;
    let nco = 3_550_000;
    let iq = mix(
        &[
            // Real CW station at 3.530 MHz (well outside digital sub-bands).
            synth("CQ CQ DE W1AW W1AW K", -20_000.0, 22.0, rate as f64, 0.5),
            // Keyed carrier right inside 80 m FT8 (3.5745 MHz) — must be ignored!
            synth("CQ CQ DE N9FT8 N9FT8 K", 24_500.0, 22.0, rate as f64, 0.5),
        ],
        0.02,
        0xD161,
    );
    let mut sk = skimmer(rate, nco);
    let spots = run(&mut sk, &iq, 1);
    spot_for(&spots, "W1AW");
    assert!(
        spots.iter().all(|s| s.freq_hz < 3_570_000),
        "signal inside 80 m FT8 sub-band was not rejected: {spots:#?}"
    );
}

/// Where the RTTY/PSK skimmer has a station, there is no Morse to read; next
/// door there still is.
#[test]
fn a_vetoed_stretch_is_left_alone() {
    let rate = 48_000.0;
    let nco = 7_040_000;
    let iq = mix(
        &[
            synth("CQ CQ DE K1ABC K1ABC K", 3_000.0, 25.0, rate, 0.3),
            synth("CQ CQ DE W9XYZ W9XYZ K", 5_000.0, 25.0, rate, 0.3),
        ],
        0.01,
        3,
    );
    let mut sk = skimmer(rate as u32, nco);
    sk.set_vetoes(&[(7_042_900.0, 7_043_100.0)]);
    let spots = run(&mut sk, &iq, 0);
    spot_for(&spots, "W9XYZ");
    assert_eq!(spots.len(), 1, "{spots:#?}");
}
