//! Compares the Rust receiver with the C reference, `freedv/rade_c`.
//!
//! `data/` was made by `tools/reference.c` (see the README): a 9.8 s over
//! carrying the callsign K1ABC, sent by the C transmitter as 8 kHz real audio,
//! and everything the C receiver made of it, running on the same int8 weights.
//!
//! The reference was built with Opus's portable scalar kernels. Its x86 SIMD
//! ones use approximate reciprocals and saturating products, so they disagree
//! with the scalar ones, and with each other, by more than these tolerances.

use hl2_rade::internals::*;
use hl2_rade::{Complex32, RadeEvent, RadeReceiver};

fn floats(name: &str) -> Vec<f32> {
    let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(path).unwrap();
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn signal() -> Vec<Complex32> {
    include_bytes!("data/signal.i16")
        .chunks_exact(2)
        .map(|c| Complex32::new(f32::from(i16::from_le_bytes([c[0], c[1]])) / 8192.0, 0.0))
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

#[test]
fn networks_match_the_reference() {
    let model = RadeModel::load(RADE_WEIGHTS).unwrap();
    let mut state = DecoderState::default();
    for (i, rec) in floats("nets.f32").chunks_exact(56 + 84 + 1).enumerate() {
        let z = rec[..56].try_into().unwrap();
        let d = max_diff(&state.step(&model, z), &rec[56..140]);
        assert!(d < 1e-4, "decoder step {i} differs by {d}");
        let d = (model.frame_sync(z) - rec[140]).abs();
        assert!(d < 1e-4, "frame sync {i} differs by {d}");
    }
}

#[test]
fn modem_matches_the_reference_symbol_by_symbol() {
    let model = RadeModel::load(RADE_WEIGHTS).unwrap();
    let mut modem = Modem::new();
    let mut x = signal();
    let features = floats("features.f32");
    let mut features = features.chunks_exact(80);
    let (mut at, mut frames, mut err) = (0, 0, 0.0f32);
    for (i, s) in floats("symbols.f32").chunks_exact(8).enumerate() {
        let nin = modem.nin();
        assert_eq!(nin, s[1] as usize, "symbol {i}: input length");
        let out = modem.process(&model, &mut x[at..at + nin]);
        at += nin;
        assert_eq!(modem.synced(), s[0] != 0.0, "symbol {i}: sync");
        let ret = i32::from(out.frame.is_some()) | i32::from(out.end_of_over) << 1;
        assert_eq!(ret, s[2] as i32, "symbol {i}: frame / end of over");
        assert!((modem.timing() - s[3]).abs() < 1e-2, "symbol {i}: timing");
        assert!(
            (modem.freq_offset_hz() - s[4]).abs() < 1e-2,
            "symbol {i}: frequency"
        );
        assert!((modem.snr_db() - s[5]).abs() < 0.05, "symbol {i}: SNR");
        assert_eq!(f32::from(modem.mistune()), s[7], "symbol {i}: mistune");
        if let Some(f) = out.frame {
            let ours: Vec<f32> = f.chunks_exact(21).flat_map(|f| &f[..20]).copied().collect();
            let want = features.next().unwrap();
            err += ours
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>();
            assert!((f[20] - s[6]).abs() < 2e-2, "symbol {i}: text symbol");
            frames += 1;
        }
    }
    assert_eq!(frames, 240);
    assert!(features.next().is_none());
    // Not exact: a last-bit difference in a latent can flip an int8 rounding,
    // which the recurrent layers then carry. The features' own RMS is 2.1, and
    // the codec's error against the transmitted speech 0.23.
    let rms = (err / (frames * 80) as f32).sqrt();
    println!("feature difference {rms} RMS");
    assert!(rms < 0.02, "features differ by {rms} RMS");
}

#[test]
fn vocoder_matches_the_reference() {
    let model = FarganModel::load(FARGAN_WEIGHTS).unwrap();
    let mut vocoder = Vocoder::new(&model);
    let (mut err, mut power) = (0.0f64, 0.0f64);
    let features = floats("features.f32");
    for (i, (f, want)) in features
        .chunks_exact(20)
        .zip(floats("speech.f32").chunks_exact(160))
        .enumerate()
    {
        let got = vocoder.synthesize(&model, f.try_into().unwrap());
        for (g, w) in got.iter().zip(want) {
            err += f64::from(g - w).powi(2);
            power += f64::from(*w).powi(2);
        }
        if i == 9 || i == 99 {
            println!("frame {i}: error {:.1} dB", 10.0 * (err / power).log10());
        }
    }
    assert!(power > 1.0, "the reference is not silent");
    assert!(
        err / power < 1e-3,
        "error {} dB",
        10.0 * (err / power).log10()
    );
}

/// The whole receiver, fed in awkward block sizes.
#[test]
fn receiver_recovers_speech_and_callsign() {
    let mut rx = RadeReceiver::new();
    let (mut speech, mut events) = (Vec::new(), Vec::new());
    for block in signal().chunks(333) {
        events.extend(rx.push(block, &mut speech));
    }
    let (voice, fade) = speech.split_at(240 * hl2_rade::SPEECH_BLOCK);
    assert_eq!(fade.len(), 80);
    // No step at the end of the over larger than speech itself makes.
    assert!((voice[voice.len() - 1] - fade[0]).abs() < 0.05);
    assert_eq!(fade[79], 0.0);
    assert_eq!(events.first(), Some(&RadeEvent::Synced));
    assert_eq!(events.last(), Some(&RadeEvent::Ended { end_of_over: true }));
    assert!(
        events.contains(&RadeEvent::Text("K1ABC".into())),
        "{events:?}"
    );
}
