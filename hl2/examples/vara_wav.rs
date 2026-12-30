//! Decode VARA HF traffic from a PCM `.wav` file (any sample rate: 8 kHz, 12 kHz,
//! 44.1 kHz, 48 kHz, mono or stereo, 16-bit int or 32-bit float).
//!
//! Usage:
//!   cargo run --release -p hl2 --example vara_wav -- path/to/recording.wav [WATCH_CALL...]

use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufReader, Read};

use hl2::receiver::vara::VaraDecoder;

fn read_u32_le(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn load_wav(path: &str) -> Result<(u32, Vec<f32>), String> {
    let f = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let mut r = BufReader::new(f);
    let mut riff = [0u8; 12];
    r.read_exact(&mut riff)
        .map_err(|e| format!("header: {e}"))?;
    if &riff[0..4] != b"RIFF" || &riff[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut audio_fmt = 0u16;
    let mut channels = 1u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut raw_data = Vec::new();

    loop {
        let mut id = [0u8; 4];
        if r.read_exact(&mut id).is_err() {
            break;
        }
        let size = read_u32_le(&mut r).map_err(|e| format!("chunk size: {e}"))? as usize;
        if &id == b"fmt " {
            let mut fmt = vec![0u8; size];
            r.read_exact(&mut fmt).map_err(|e| format!("fmt: {e}"))?;
            audio_fmt = u16::from_le_bytes([fmt[0], fmt[1]]);
            channels = u16::from_le_bytes([fmt[2], fmt[3]]);
            sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
            bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
        } else if &id == b"data" {
            raw_data.resize(size, 0);
            r.read_exact(&mut raw_data)
                .map_err(|e| format!("data: {e}"))?;
        } else {
            let mut skip = vec![0u8; size];
            r.read_exact(&mut skip).map_err(|e| format!("skip: {e}"))?;
        }
        if size % 2 == 1 {
            let mut pad = [0u8; 1];
            let _ = r.read_exact(&mut pad);
        }
    }

    if sample_rate == 0 || raw_data.is_empty() {
        return Err("missing fmt or data chunk".into());
    }
    let ch = channels.max(1) as usize;
    let mut mono = Vec::new();
    match (audio_fmt, bits_per_sample) {
        (1, 16) => {
            for frame in raw_data.chunks_exact(2 * ch) {
                let s = i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0;
                mono.push(s);
            }
        }
        (3, 32) => {
            for frame in raw_data.chunks_exact(4 * ch) {
                let s = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
                mono.push(s);
            }
        }
        _ => {
            return Err(format!(
                "unsupported WAV format={audio_fmt} bits={bits_per_sample} (need 16-bit PCM or 32-bit float)"
            ));
        }
    }
    Ok((sample_rate, mono))
}

/// Windowed-sinc resampler from `src_hz` to `dst_hz`.
fn resample(input: &[f32], src_hz: u32, dst_hz: u32) -> Vec<f32> {
    if src_hz == dst_hz {
        return input.to_vec();
    }
    let ratio = (dst_hz as f64) / (src_hz as f64);
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    let cutoff = 0.92 * ratio.min(1.0);
    let half_taps = 24i64;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let center = (i as f64) / ratio;
        let base = center.floor() as i64;
        let mut acc = 0.0_f64;
        let mut wsum = 0.0_f64;
        for k in (base - half_taps)..=(base + half_taps) {
            if k < 0 || (k as usize) >= input.len() {
                continue;
            }
            let x = (k as f64) - center;
            let sinc = if x.abs() < 1e-12 {
                cutoff
            } else {
                (PI * cutoff * x).sin() / (PI * x)
            };
            let u = x / (half_taps as f64);
            let win = 0.54 + 0.46 * (PI * u).cos(); // Hamming
            let w = sinc * win;
            acc += (input[k as usize] as f64) * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-12 {
            (acc / wsum) as f32
        } else {
            0.0
        });
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: vara_wav <file.wav> [WATCH_CALL...]");
        std::process::exit(1);
    }
    let path = &args[0];
    let watch_calls: Vec<&str> = args[1..].iter().map(String::as_str).collect();

    let (sr, mono) = load_wav(path).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1);
    });
    println!(
        "Loaded {path}: {} samples @ {sr} Hz ({:.2} s)",
        mono.len(),
        mono.len() as f64 / sr as f64
    );

    let t0 = std::time::Instant::now();
    let msgs = if sr == 48_000 {
        VaraDecoder::decode_audio_48k(&mono, &watch_calls)
    } else if sr == 12_000 {
        VaraDecoder::decode_audio_12k(&mono, &watch_calls)
    } else {
        println!("Resampling {sr} Hz -> 48000 Hz...");
        let resampled = resample(&mono, sr, 48_000);
        VaraDecoder::decode_audio_48k(&resampled, &watch_calls)
    };

    println!(
        "Decoded {} event(s) in {:.2} s:",
        msgs.len(),
        t0.elapsed().as_secs_f64()
    );
    for m in &msgs {
        let t_sec = (m.sample_3k as f64) / 3_000.0;
        println!(
            "  [{:6.2}s] {:+6.1} Hz | {:+5.1} dB | {}",
            t_sec, m.cfo_hz, m.snr_db, m.text
        );
    }
}
