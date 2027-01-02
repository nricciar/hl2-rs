//! FARGAN, the neural vocoder that turns RADE's features into 16 kHz speech.
//!
//! Derived from `opus-wave` 3.0.1 (<https://github.com/chastabor/opus-wave>,
//! BSD-3-Clause), a Rust port of libopus's `dnn/fargan.c`.

use crate::decoder::NUM_FEATURES;
use crate::nnet::{Blob, Gru, Linear, WeightError};

/// Samples per 10 ms vocoder frame at 16 kHz.
pub const FRAME: usize = 160;
const SUBFRAMES: usize = 4;
const SUB: usize = FRAME / SUBFRAMES;
const DEEMPHASIS: f32 = 0.85;
const PITCH_MAX: usize = 256;
/// Feature index of the pitch.
pub(crate) const PITCH: usize = 18;

const PEMBED: usize = 12;
const FDENSE1: usize = 64;
const FCONV1: usize = 128;
/// Conditioning values per subframe.
const COND: usize = 80;
/// Conditioning, pitch prediction (with 2 samples either side) and last output.
const SIG_IN: usize = COND + 2 * SUB + 4;
const FWC0: usize = 192;
const GRU1: usize = 160;
const GRU2: usize = 128;
const GRU3: usize = 128;
const SKIP_IN: usize = GRU1 + GRU2 + GRU3 + FWC0 + 2 * SUB;
const SKIP: usize = 128;

/// FARGAN's weights. Immutable, so every vocoder can share one.
pub struct Model {
    pembed: Linear,
    fdense1: Linear,
    fconv1: Linear,
    fdense2: Linear,
    cond_gain: Linear,
    fwc0: Linear,
    fwc0_glu: Linear,
    gain_out: Linear,
    gru: [Gru; 3],
    gru_glu: [Linear; 3],
    skip: Linear,
    skip_glu: Linear,
    out: Linear,
}

impl Model {
    pub fn load(blob: &[u8]) -> Result<Self, WeightError> {
        let b = Blob::parse(blob)?;
        Ok(Model {
            pembed: b.linear("cond_net_pembed", 224, PEMBED)?,
            fdense1: b.linear("cond_net_fdense1", NUM_FEATURES + PEMBED, FDENSE1)?,
            fconv1: b.linear("cond_net_fconv1", 3 * FDENSE1, FCONV1)?,
            fdense2: b.linear("cond_net_fdense2", FCONV1, SUBFRAMES * COND)?,
            cond_gain: b.linear("sig_net_cond_gain_dense", COND, 1)?,
            fwc0: b.linear("sig_net_fwc0_conv", 2 * SIG_IN, FWC0)?,
            fwc0_glu: b.linear("sig_net_fwc0_glu_gate", FWC0, FWC0)?,
            gain_out: b.linear("sig_net_gain_dense_out", FWC0, 4)?,
            gru: [
                Gru::load(&b, "sig_net_gru1", FWC0 + 2 * SUB, GRU1)?,
                Gru::load(&b, "sig_net_gru2", GRU1 + 2 * SUB, GRU2)?,
                Gru::load(&b, "sig_net_gru3", GRU2 + 2 * SUB, GRU3)?,
            ],
            gru_glu: [
                b.linear("sig_net_gru1_glu_gate", GRU1, GRU1)?,
                b.linear("sig_net_gru2_glu_gate", GRU2, GRU2)?,
                b.linear("sig_net_gru3_glu_gate", GRU3, GRU3)?,
            ],
            skip: b.linear("sig_net_skip_dense", SKIP_IN, SKIP)?,
            skip_glu: b.linear("sig_net_skip_glu_gate", SKIP, SKIP)?,
            out: b.linear("sig_net_sig_dense_out", SKIP, SUB)?,
        })
    }
}

/// One vocoder: features in, speech out, 10 ms at a time.
#[derive(Clone)]
pub struct Vocoder {
    deemph: f32,
    pitch_buf: [f32; PITCH_MAX],
    fconv1_mem: [f32; 2 * FDENSE1],
    fwc0_mem: [f32; SIG_IN],
    gru: [[f32; GRU1]; 3],
    last_period: usize,
}

fn pitch_period(feature: f32) -> usize {
    // A garbage feature must not index outside the pitch buffer.
    let p = (0.5 + 256.0 / 2.0f32.powf(feature + 1.5)).floor();
    (p.max(0.0) as usize).clamp(1, PITCH_MAX)
}

impl Vocoder {
    /// A vocoder primed with silence, ready to synthesise.
    pub fn new(model: &Model) -> Self {
        let mut v = Vocoder {
            deemph: 0.0,
            pitch_buf: [0.0; PITCH_MAX],
            fconv1_mem: [0.0; 2 * FDENSE1],
            fwc0_mem: [0.0; SIG_IN],
            gru: [[0.0; GRU1]; 3],
            last_period: 0,
        };
        // `fargan_cont` on 20 ms of zeros and five all-zero feature frames.
        let silence = [0.0; NUM_FEATURES];
        let mut cond = [0.0; SUBFRAMES * COND];
        let period = pitch_period(0.0);
        for _ in 0..5 {
            cond = v.condition(model, &silence, period);
        }
        v.last_period = period;
        for c in cond.chunks_exact(COND) {
            v.subframe(model, &mut [0.0; SUB], c, period);
            v.pitch_buf[PITCH_MAX - SUB..].fill(0.0);
        }
        v.deemph = 0.0;
        v
    }

    /// Synthesise one frame, nominally within ±1.
    pub fn synthesize(&mut self, model: &Model, features: &[f32; NUM_FEATURES]) -> [f32; FRAME] {
        let period = pitch_period(features[PITCH]);
        let cond = self.condition(model, features, period);
        let mut pcm = [0.0; FRAME];
        for (out, c) in pcm.chunks_exact_mut(SUB).zip(cond.chunks_exact(COND)) {
            // The features lead the signal by a frame: last frame's pitch.
            self.subframe(model, out.try_into().unwrap(), c, self.last_period);
        }
        self.last_period = period;
        pcm
    }

    fn condition(
        &mut self,
        m: &Model,
        features: &[f32; NUM_FEATURES],
        period: usize,
    ) -> [f32; SUBFRAMES * COND] {
        let mut dense_in = [0.0; NUM_FEATURES + PEMBED];
        dense_in[..NUM_FEATURES].copy_from_slice(features);
        dense_in[NUM_FEATURES..]
            .copy_from_slice(m.pembed.column(period.saturating_sub(32).min(223)));
        let mut h1 = [0.0; FDENSE1];
        m.fdense1.tanh(&mut h1, &dense_in);
        let mut h2 = [0.0; FCONV1];
        m.fconv1.conv_tanh(&mut h2, &mut self.fconv1_mem, &h1);
        let mut cond = [0.0; SUBFRAMES * COND];
        m.fdense2.tanh(&mut cond, &h2);
        cond
    }

    fn subframe(&mut self, m: &Model, pcm: &mut [f32; SUB], cond: &[f32], period: usize) {
        let mut gain = [0.0];
        m.cond_gain.apply(&mut gain, cond);
        let gain = gain[0].exp();
        let norm = 1.0 / (1e-5 + gain);

        // The output one pitch period ago, repeated if the period is short.
        let mut pred = [0.0f32; SUB + 4];
        let mut pos = PITCH_MAX as isize - period as isize - 2;
        for p in &mut pred {
            *p = (norm * self.pitch_buf[pos.max(0) as usize]).clamp(-1.0, 1.0);
            pos += 1;
            if pos == PITCH_MAX as isize {
                pos -= period as isize;
            }
        }
        let mut prev = [0.0f32; SUB];
        for (p, &v) in prev.iter_mut().zip(&self.pitch_buf[PITCH_MAX - SUB..]) {
            *p = (norm * v).clamp(-1.0, 1.0);
        }

        let mut sig_in = [0.0; SIG_IN];
        sig_in[..COND].copy_from_slice(cond);
        sig_in[COND..COND + SUB + 4].copy_from_slice(&pred);
        sig_in[COND + SUB + 4..].copy_from_slice(&prev);
        let mut fwc0 = [0.0; FWC0];
        m.fwc0.conv_tanh(&mut fwc0, &mut self.fwc0_mem, &sig_in);
        let mut fwc0_out = [0.0; FWC0];
        m.fwc0_glu.glu(&mut fwc0_out, &fwc0);
        let mut gate = [0.0; 4];
        m.gain_out.sigmoid(&mut gate, &fwc0_out);

        // Each GRU sees the layer before it, the gated prediction and the last
        // output; the skip layer sees them all.
        let mut skip_in = [0.0; SKIP_IN];
        let mut x = [0.0; FWC0 + 2 * SUB];
        x[..FWC0].copy_from_slice(&fwc0_out);
        let mut n = FWC0;
        let mut at = 0;
        for i in 0..3 {
            for (o, &p) in x[n..n + SUB].iter_mut().zip(&pred[2..]) {
                *o = gate[i] * p;
            }
            x[n + SUB..n + 2 * SUB].copy_from_slice(&prev);
            m.gru[i].step(&mut self.gru[i], &x[..n + 2 * SUB]);
            n = m.gru_glu[i].n_out;
            m.gru_glu[i].glu(&mut x, &self.gru[i]);
            skip_in[at..at + n].copy_from_slice(&x[..n]);
            at += n;
        }
        skip_in[at..at + FWC0].copy_from_slice(&fwc0_out);
        at += FWC0;
        for (o, &p) in skip_in[at..at + SUB].iter_mut().zip(&pred[2..]) {
            *o = gate[3] * p;
        }
        skip_in[at + SUB..].copy_from_slice(&prev);

        let mut skip = [0.0; SKIP];
        m.skip.tanh(&mut skip, &skip_in);
        let mut skip_out = [0.0; SKIP];
        m.skip_glu.glu(&mut skip_out, &skip);
        m.out.tanh(pcm, &skip_out);
        pcm.iter_mut().for_each(|v| *v *= gain);

        self.pitch_buf.copy_within(SUB.., 0);
        self.pitch_buf[PITCH_MAX - SUB..].copy_from_slice(pcm);
        for v in pcm.iter_mut() {
            *v += DEEMPHASIS * self.deemph;
            self.deemph = *v;
        }
    }
}
