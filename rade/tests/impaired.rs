//! The receiver on signals a radio would really hand it.

use hl2_rade::{Complex32, MODEM_RATE_HZ, RadeEvent, RadeReceiver, RadeStatus};

const FS: f32 = MODEM_RATE_HZ as f32;

fn signal() -> Vec<Complex32> {
    include_bytes!("data/signal.i16")
        .chunks_exact(2)
        .map(|c| Complex32::new(f32::from(i16::from_le_bytes([c[0], c[1]])) / 8192.0, 0.0))
        .collect()
}

/// Deterministic unit-variance Gaussian noise.
struct Noise(u64);
impl Noise {
    fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn next(&mut self) -> f32 {
        (-2.0 * self.uniform().ln()).sqrt() * (std::f32::consts::TAU * self.uniform()).cos()
    }
}

/// Add noise for `snr_db` in 3 kHz. Real noise, as from an SSB receiver.
fn add_noise(x: &mut [Complex32], snr_db: f32, seed: u64) {
    let active: Vec<f32> = x
        .iter()
        .map(|v| v.norm_sqr())
        .filter(|p| *p > 0.0)
        .collect();
    let power = active.iter().sum::<f32>() / active.len() as f32;
    let sigma = (power / 10f32.powf(snr_db / 10.0) * (FS / 2.0) / 3000.0).sqrt();
    let mut noise = Noise(seed);
    x.iter_mut().for_each(|v| v.re += sigma * noise.next());
}

fn shift(x: &mut [Complex32], hz: f32) {
    for (n, v) in x.iter_mut().enumerate() {
        let theta = std::f64::consts::TAU * f64::from(hz) * n as f64 / f64::from(FS);
        *v *= Complex32::new(theta.cos() as f32, theta.sin() as f32);
    }
}

struct Result {
    events: Vec<RadeEvent>,
    speech: Vec<f32>,
    statuses: Vec<RadeStatus>,
}

impl Result {
    fn heard(&self, call: &str) -> bool {
        self.events.contains(&RadeEvent::Text(call.into()))
    }
    fn frames(&self) -> usize {
        self.speech.len() / hl2_rade::SPEECH_BLOCK
    }
    /// Status once tracking has settled, 4 s in.
    fn settled(&self) -> RadeStatus {
        self.statuses[200]
    }
}

fn receive(x: &[Complex32]) -> Result {
    let mut rx = RadeReceiver::new();
    let (mut events, mut speech, mut statuses) = (Vec::new(), Vec::new(), Vec::new());
    for block in x.chunks(160) {
        events.extend(rx.push(block, &mut speech));
        statuses.push(rx.status());
    }
    assert!(speech.iter().all(|s| s.is_finite()));
    Result {
        events,
        speech,
        statuses,
    }
}

#[test]
fn decodes_near_the_published_noise_limit() {
    let mut x = signal();
    add_noise(&mut x, -3.0, 1);
    let r = receive(&x);
    assert!(r.frames() > 200, "{} frames", r.frames());
    let snr = r.settled().snr_db;
    assert!((-7.0..1.0).contains(&snr), "estimated {snr} dB");

    // The callsign needs a clean copy or several combined ones. This over only
    // has room for two, so give it more signal than the speech needs.
    let mut x = signal();
    add_noise(&mut x, 3.0, 1);
    let r = receive(&x);
    assert!(r.heard("K1ABC"), "{:?}", r.events);
}

#[test]
fn corrects_a_frequency_offset() {
    for hz in [-25.0, 25.0] {
        let mut x = signal();
        shift(&mut x, hz);
        add_noise(&mut x, 10.0, 2);
        let r = receive(&x);
        assert!(r.heard("K1ABC"), "{hz} Hz: {:?}", r.events);
        let found = r.settled().freq_offset_hz;
        assert!(
            (found - hz).abs() < 2.0,
            "{hz} Hz offset measured as {found}"
        );
    }
}

/// Beyond half a carrier spacing the receiver must say which way to tune, not
/// lock on one carrier out and play garble.
#[test]
fn reports_a_mistuned_signal_instead_of_decoding_it() {
    for (hz, want) in [(62.5, 1), (-62.5, -1)] {
        let mut x = signal();
        shift(&mut x, hz);
        add_noise(&mut x, 10.0, 3);
        let r = receive(&x);
        let hints: Vec<i8> = r
            .statuses
            .iter()
            .map(|s| s.mistune)
            .filter(|m| *m != 0)
            .collect();
        assert!(hints.len() > 100, "{hz} Hz: {} hints", hints.len());
        assert!(hints.iter().all(|m| *m == want), "{hz} Hz: wrong direction");
        assert!(r.frames() < 10, "{hz} Hz: decoded {} frames", r.frames());
    }
}

#[test]
fn follows_a_sample_clock_error() {
    for ppm in [-100.0f64, 100.0] {
        let x = signal();
        let y: Vec<Complex32> = (0..x.len() - 4)
            .map(|n| {
                let t = (n as f64 * (1.0 + ppm * 1e-6)).min((x.len() - 3) as f64);
                let (i, f) = (t as usize, t.fract() as f32);
                // Catmull-Rom.
                let p = |k: usize| x[(i + k).saturating_sub(1)];
                let (a, b, c, d) = (p(0), p(1), p(2), p(3));
                b + (c - a) * (0.5 * f)
                    + (a * 2.0 - b * 5.0 + c * 4.0 - d) * (0.5 * f * f)
                    + ((b - c) * 3.0 + d - a) * (0.5 * f * f * f)
            })
            .collect();
        let r = receive(&y);
        assert!(r.heard("K1ABC"), "{ppm} ppm: {:?}", r.events);
        assert!(r.frames() > 230, "{ppm} ppm: {} frames", r.frames());
    }
}

/// A minute of noise, then a steady carrier: nothing to decode in either.
#[test]
fn stays_silent_without_a_signal() {
    let mut noise = Noise(4);
    let x: Vec<Complex32> = (0..60 * 8000)
        .map(|_| Complex32::new(noise.next(), 0.0))
        .collect();
    let r = receive(&x);
    assert_eq!((r.frames(), r.events.len()), (0, 0));

    let tone: Vec<Complex32> = (0..10 * 8000)
        .map(|n| {
            let t = std::f32::consts::TAU * 1500.0 * (n % 16) as f32 / FS;
            Complex32::new(t.cos() + 0.05 * noise.next(), 0.0)
        })
        .collect();
    let r = receive(&tone);
    assert_eq!((r.frames(), r.events.len()), (0, 0));
}

#[test]
fn survives_bad_samples_and_wild_levels() {
    let mut x = signal();
    x[30_000] = Complex32::new(f32::NAN, 0.0);
    x[40_000] = Complex32::new(f32::INFINITY, f32::NEG_INFINITY);
    let r = receive(&x);
    assert!(r.frames() > 220, "{} frames", r.frames());
    assert!(r.heard("K1ABC"));

    // HL2 baseband runs at 1e-5 or so.
    for gain in [1e-6, 1e-4, 0.15, 100.0] {
        let x: Vec<Complex32> = signal().iter().map(|v| v * gain).collect();
        assert!(receive(&x).heard("K1ABC"), "gain {gain}");
    }
}

/// Tuning onto an over already in progress must sound the same at any level.
/// Under-levelled input to the frame-sync network shows up as extra frames.
#[test]
fn starts_cleanly_at_any_level() {
    let over = &signal()[6_400..];
    let want = receive(over).frames();
    for gain in [1e-6, 1e-5, 1e-3, 100.0] {
        let x: Vec<Complex32> = over.iter().map(|v| v * gain).collect();
        assert_eq!(receive(&x).frames(), want, "gain {gain}");

        // The same after a second of something 50 dB louder.
        let mut noise = Noise(6);
        let mut x: Vec<Complex32> = (0..8_000)
            .map(|_| Complex32::new(300.0 * gain * noise.next(), 0.0))
            .collect();
        x.extend(over.iter().map(|v| v * gain));
        let got = receive(&x).frames();
        assert!(
            got.abs_diff(want) <= 2,
            "gain {gain}: {got} frames, not {want}"
        );
    }
}

/// A clean callsign takes one 4.5 s pass, not two.
#[test]
fn reads_the_callsign_on_the_first_pass() {
    let mut rx = RadeReceiver::new();
    let mut speech = Vec::new();
    let text = signal().chunks(160).position(|b| {
        let events = rx.push(b, &mut speech);
        events.iter().any(|e| matches!(e, RadeEvent::Text(_)))
    });
    let secs = text.expect("a callsign") as f32 * 0.02;
    assert!(secs < 6.5, "{secs} s");
}

/// Two overs back to back, as in a QSO: each is its own over with its own text.
#[test]
fn resynchronises_for_the_next_over() {
    let mut x = signal();
    x.extend(signal());
    let r = receive(&x);
    let count = |e: &RadeEvent| r.events.iter().filter(|x| *x == e).count();
    assert_eq!(count(&RadeEvent::Synced), 2);
    assert_eq!(count(&RadeEvent::Ended { end_of_over: true }), 2);
    assert!(count(&RadeEvent::Text("K1ABC".into())) >= 2);
}
