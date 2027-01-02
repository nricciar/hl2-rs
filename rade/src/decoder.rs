//! RADE V2's two receive networks: the core decoder (latents → vocoder
//! features) and the frame-sync classifier.
//!
//! Port of `rade_dec_v2.c` and `rade_sync.c` in
//! <https://github.com/freedv/rade_c> (BSD-2-Clause, © 2025 David Rowe).

use crate::nnet::{Blob, Gru, Linear, WeightError};

/// Real values per modem frame: 2 symbols × 14 carriers × I/Q.
pub const LATENT_DIM: usize = 56;
/// 10 ms vocoder frames one modem frame decodes to.
pub const FRAMES_PER_STEP: usize = 4;
/// Vocoder features per frame (18 cepstra, pitch, voicing).
pub const NUM_FEATURES: usize = 20;
/// Decoder outputs per frame: the features and the text channel's symbol.
pub const NUM_OUTPUTS: usize = NUM_FEATURES + 1;
/// Decoder outputs per modem frame.
pub const DECODER_OUT: usize = FRAMES_PER_STEP * NUM_OUTPUTS;

const WIDTH: usize = 128;
const CONV: usize = 32;
const LAYERS: usize = 5;
const CAT: usize = WIDTH + LAYERS * (WIDTH + CONV);

struct Stage {
    gru: Gru,
    glu: Linear,
    conv: Linear,
}

/// The networks' weights. Immutable, so every receiver can share one.
pub struct Model {
    dense: Linear,
    stages: Vec<Stage>,
    output: Linear,
    sync: [Linear; 3],
}

impl Model {
    pub fn load(blob: &[u8]) -> Result<Self, WeightError> {
        let b = Blob::parse(blob)?;
        let mut stages = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            // DenseNet: each stage sees everything computed before it.
            let n = WIDTH + i * (WIDTH + CONV);
            stages.push(Stage {
                gru: Gru::load(&b, &format!("dec_v2_gru{}", i + 1), n, WIDTH)?,
                glu: b.linear(&format!("dec_v2_glu{}", i + 1), WIDTH, WIDTH)?,
                conv: b.linear(&format!("dec_v2_conv{}", i + 1), 2 * (n + WIDTH), CONV)?,
            });
        }
        Ok(Model {
            dense: b.linear("dec_v2_dense1", LATENT_DIM, WIDTH)?,
            stages,
            output: b.linear("dec_v2_output", CAT, DECODER_OUT)?,
            sync: [
                b.linear("sync_dense1", LATENT_DIM, 64)?,
                b.linear("sync_dense2", 64, 64)?,
                b.linear("sync_dense3", 64, 1)?,
            ],
        })
    }

    /// How much `z` looks like a whole, correctly aligned modem frame, 0–1.
    pub fn frame_sync(&self, z: &[f32; LATENT_DIM]) -> f32 {
        let (mut h1, mut h2, mut out) = ([0.0; 64], [0.0; 64], [0.0; 1]);
        self.sync[0].relu(&mut h1, z);
        self.sync[1].relu(&mut h2, &h1);
        self.sync[2].sigmoid(&mut out, &h2);
        out[0]
    }
}

/// The decoder's recurrent state.
///
/// Like the reference, it is never reset between overs: it starts at zero and
/// carries on across a loss of sync.
pub struct DecoderState {
    gru: [[f32; WIDTH]; LAYERS],
    conv: [[f32; CAT]; LAYERS],
}

impl Default for DecoderState {
    fn default() -> Self {
        DecoderState {
            gru: [[0.0; WIDTH]; LAYERS],
            conv: [[0.0; CAT]; LAYERS],
        }
    }
}

impl DecoderState {
    pub fn step(&mut self, model: &Model, z: &[f32; LATENT_DIM]) -> [f32; DECODER_OUT] {
        let mut cat = [0.0f32; CAT];
        model.dense.tanh(&mut cat, z);
        let mut n = WIDTH;
        for (i, s) in model.stages.iter().enumerate() {
            s.gru.step(&mut self.gru[i], &cat[..n]);
            s.glu.glu(&mut cat[n..], &self.gru[i]);
            n += WIDTH;
            let (seen, rest) = cat.split_at_mut(n);
            s.conv.conv_tanh(rest, &mut self.conv[i], seen);
            n += CONV;
        }
        let mut out = [0.0; DECODER_OUT];
        model.output.apply(&mut out, &cat);
        out
    }
}
