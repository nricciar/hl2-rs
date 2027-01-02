//! Decode a recording: `decode <in.wav> <out.wav>`.
//!
//! Input: 16-bit mono PCM at 8 kHz, a USB receiver's audio with the RADE V2
//! signal around 1500 Hz. Output: 16 kHz speech, with the time the receiver is
//! out of sync left out. What it hears is printed.

use hl2_rade::{Complex32, RadeReceiver, SPEECH_RATE_HZ};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, input, output] = &args[..] else {
        return Err("usage: decode <in.wav> <out.wav>".into());
    };
    let wav = std::fs::read(input)?;
    let field = |at: usize| u16::from_le_bytes([wav[at], wav[at + 1]]);
    if wav.len() < 44 || (field(22), field(24), field(34)) != (1, 8000, 16) {
        return Err("expected 16-bit mono PCM at 8 kHz".into());
    }
    // Real audio has half its power in the image, hence 8192 rather than 16384.
    let iq: Vec<Complex32> = wav[44..]
        .chunks_exact(2)
        .map(|c| Complex32::new(f32::from(i16::from_le_bytes([c[0], c[1]])) / 8192.0, 0.0))
        .collect();

    let mut rx = RadeReceiver::new();
    let mut speech = Vec::new();
    let start = std::time::Instant::now();
    for (i, block) in iq.chunks(160).enumerate() {
        for e in rx.push(block, &mut speech) {
            let s = rx.status();
            println!(
                "{:7.2} s  {e:?}  {:.1} dB  {:+.1} Hz",
                i as f32 * 0.02,
                s.snr_db,
                s.freq_offset_hz
            );
        }
    }
    let (took, length) = (start.elapsed().as_secs_f32(), iq.len() as f32 / 8000.0);
    println!(
        "{length:.1} s decoded in {took:.2} s: {:.1}% of one core",
        100.0 * took / length
    );

    let data: Vec<u8> = speech
        .iter()
        .flat_map(|s| ((s * 32_768.0) as i16).to_le_bytes())
        .collect();
    let mut out = b"RIFF".to_vec();
    out.extend((36 + data.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    out.extend(SPEECH_RATE_HZ.to_le_bytes());
    out.extend((2 * SPEECH_RATE_HZ).to_le_bytes());
    out.extend(b"\x02\0\x10\0data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    std::fs::write(output, out)?;
    Ok(())
}
