//! The neural-network layers RADE's models are built from, and the reader for
//! Opus's `DNNw` weight blobs.
//!
//! Derived from `opus-wave` 3.0.1 (<https://github.com/chastabor/opus-wave>,
//! BSD-3-Clause), a Rust port of `dnn/nnet.c`, `dnn/vec.h` and
//! `dnn/parse_lpcnet_weights.c` in libopus. Trimmed to the layer kinds RADE and
//! FARGAN use, all dense, with the int8 weights unpacked to rows of `i16`: the
//! form LLVM turns into fast dot products without any `unsafe`.
//!
//! Quantised layers use the signed-input form on every CPU (input
//! `round(127 x)`, plain `bias`). libopus on x86 uses an unsigned input and a
//! compensating `subias`; the two are the same sum, so the blobs' `subias`
//! arrays are not read.

/// A blob did not hold the layer asked for, at the size asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightError(pub String);

impl std::fmt::Display for WeightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "missing or wrong-sized weights: {}", self.0)
    }
}
impl std::error::Error for WeightError {}

const HEADER: usize = 64;

/// The named arrays of a `DNNw` blob.
pub struct Blob<'a>(Vec<(&'a str, &'a [u8])>);

impl<'a> Blob<'a> {
    /// Split `data` into its records: a 64-byte header (magic, version, type,
    /// size, padded size, name) followed by the padded payload.
    pub fn parse(data: &'a [u8]) -> Result<Self, WeightError> {
        let bad = || WeightError("malformed blob".into());
        let mut arrays = Vec::new();
        let mut rest = data;
        while !rest.is_empty() {
            let head = rest.get(..HEADER).ok_or_else(bad)?;
            let int = |at: usize| u32::from_le_bytes(head[at..at + 4].try_into().unwrap()) as usize;
            let (size, padded) = (int(12), int(16));
            let name = head[20..].split(|&b| b == 0).next().unwrap_or(&[]);
            let name = std::str::from_utf8(name).map_err(|_| bad())?;
            let body = rest
                .get(HEADER..HEADER.checked_add(padded).ok_or_else(bad)?)
                .ok_or_else(bad)?;
            if &head[..4] != b"DNNw" {
                return Err(bad());
            }
            arrays.push((name, body.get(..size).ok_or_else(bad)?));
            rest = &rest[HEADER + padded..];
        }
        Ok(Blob(arrays))
    }

    fn find(&self, name: &str) -> Option<&'a [u8]> {
        self.0.iter().find(|(n, _)| *n == name).map(|(_, d)| *d)
    }

    fn floats(&self, name: &str, len: usize) -> Result<Vec<f32>, WeightError> {
        let d = self.find(name).filter(|d| d.len() == len * 4);
        let d = d.ok_or_else(|| WeightError(name.into()))?;
        Ok(d.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Load the layer `name` (`n_in` → `n_out`): int8 if the blob has int8
    /// weights for it, float otherwise.
    pub fn linear(&self, name: &str, n_in: usize, n_out: usize) -> Result<Linear, WeightError> {
        let bias_name = format!("{name}_bias");
        let bias = match self.find(&bias_name) {
            Some(_) => self.floats(&bias_name, n_out)?,
            None => Vec::new(),
        };
        let q_name = format!("{name}_weights_int8");
        let weights = match self.find(&q_name) {
            None => Weights::Float(self.floats(&format!("{name}_weights_float"), n_in * n_out)?),
            Some(q) => {
                let err = || WeightError(q_name.clone());
                if !n_in.is_multiple_of(4) || !n_out.is_multiple_of(8) {
                    return Err(err());
                }
                // A sparse layer would be smaller. None of these models has one.
                if q.len() != n_in * n_out {
                    return Err(err());
                }
                // Stored as 8-row × 4-column tiles, along each group of rows.
                let mut w = vec![0i16; n_in * n_out];
                for (i, &b) in q.iter().enumerate() {
                    let (group, i) = (i / (8 * n_in), i % (8 * n_in));
                    let row = group * 8 + i % 32 / 4;
                    let col = i / 32 * 4 + i % 4;
                    w[row * n_in + col] = i16::from(b as i8);
                }
                Weights::Int8 {
                    w,
                    scale: self.floats(&format!("{name}_scale"), n_out)?,
                }
            }
        };
        Ok(Linear {
            n_in,
            n_out,
            bias,
            weights,
        })
    }
}

#[derive(Debug, Clone)]
enum Weights {
    /// Column-major.
    Float(Vec<f32>),
    /// Row-major, int8 values.
    Int8 { w: Vec<i16>, scale: Vec<f32> },
}

/// An affine layer, `y = W x + b`.
#[derive(Debug, Clone)]
pub struct Linear {
    pub n_in: usize,
    pub n_out: usize,
    bias: Vec<f32>,
    weights: Weights,
}

/// Widest layer input in any model here (the V2 decoder's `conv5`).
const MAX_INPUTS: usize = 1792;

impl Linear {
    /// Column `i` of a float layer: an embedding lookup.
    pub fn column(&self, i: usize) -> &[f32] {
        match &self.weights {
            Weights::Float(w) => &w[i * self.n_out..(i + 1) * self.n_out],
            Weights::Int8 { .. } => unreachable!("embeddings are float"),
        }
    }

    pub fn apply(&self, out: &mut [f32], x: &[f32]) {
        let out = &mut out[..self.n_out];
        let x = &x[..self.n_in];
        match &self.weights {
            Weights::Float(w) => {
                out.fill(0.0);
                for (col, &xj) in w.chunks_exact(self.n_out).zip(x) {
                    for (o, &wij) in out.iter_mut().zip(col) {
                        *o += wij * xj;
                    }
                }
            }
            Weights::Int8 { w, scale } => {
                let mut q = [0i16; MAX_INPUTS];
                let q = &mut q[..self.n_in];
                for (q, &v) in q.iter_mut().zip(x) {
                    *q = quantize(v);
                }
                for ((o, row), &s) in out.iter_mut().zip(w.chunks_exact(self.n_in)).zip(scale) {
                    let products = row.iter().zip(&*q);
                    let sum: i32 = products.map(|(&w, &q)| i32::from(w) * i32::from(q)).sum();
                    *o = sum as f32 * s;
                }
            }
        }
        for (o, &b) in out.iter_mut().zip(&self.bias) {
            *o += b;
        }
    }

    pub fn tanh(&self, out: &mut [f32], x: &[f32]) {
        self.apply(out, x);
        out[..self.n_out].iter_mut().for_each(|v| *v = tanh(*v));
    }

    pub fn sigmoid(&self, out: &mut [f32], x: &[f32]) {
        self.apply(out, x);
        out[..self.n_out].iter_mut().for_each(|v| *v = sigmoid(*v));
    }

    pub fn relu(&self, out: &mut [f32], x: &[f32]) {
        self.apply(out, x);
        out[..self.n_out].iter_mut().for_each(|v| *v = v.max(0.0));
    }

    /// Gated linear unit: `out = x · σ(W x + b)`.
    pub fn glu(&self, out: &mut [f32], x: &[f32]) {
        self.sigmoid(out, x);
        for (o, &v) in out[..self.n_out].iter_mut().zip(x) {
            *o *= v;
        }
    }

    /// Causal 1-D convolution with a tanh. `mem` holds the past inputs.
    pub fn conv_tanh(&self, out: &mut [f32], mem: &mut [f32], x: &[f32]) {
        let past = self.n_in - x.len();
        let mut window = [0.0f32; MAX_INPUTS];
        window[..past].copy_from_slice(&mem[..past]);
        window[past..self.n_in].copy_from_slice(x);
        self.tanh(out, &window[..self.n_in]);
        mem[..past].copy_from_slice(&window[x.len()..self.n_in]);
    }
}

/// A gated recurrent unit; its state lives with the caller.
#[derive(Debug, Clone)]
pub struct Gru {
    input: Linear,
    recurrent: Linear,
}

const MAX_NEURONS: usize = 160;

impl Gru {
    pub fn load(blob: &Blob, name: &str, n_in: usize, n: usize) -> Result<Self, WeightError> {
        Ok(Gru {
            input: blob.linear(&format!("{name}_input"), n_in, 3 * n)?,
            recurrent: blob.linear(&format!("{name}_recurrent"), n, 3 * n)?,
        })
    }

    pub fn step(&self, state: &mut [f32], x: &[f32]) {
        let n = self.recurrent.n_in;
        let mut zrh = [0.0f32; 3 * MAX_NEURONS];
        let mut rec = [0.0f32; 3 * MAX_NEURONS];
        self.input.apply(&mut zrh, x);
        self.recurrent.apply(&mut rec, state);
        for i in 0..2 * n {
            zrh[i] = sigmoid(zrh[i] + rec[i]);
        }
        for i in 0..n {
            let h = tanh(zrh[2 * n + i] + rec[2 * n + i] * zrh[n + i]);
            let z = zrh[i];
            state[i] = z * state[i] + (1.0 - z) * h;
        }
    }
}

/// `floor(127 v + ½)`, limited to int8. `f32::floor` is a library call on
/// baseline x86-64, and this runs over a million times a second.
#[inline(always)]
fn quantize(v: f32) -> i16 {
    let x = (0.5 + 127.0 * v).clamp(-128.0, 127.0);
    let truncated = x as i32;
    (truncated - i32::from(truncated as f32 > x)) as i16
}

/// libopus's rational tanh approximation, which the models were tuned with.
fn tanh(x: f32) -> f32 {
    let x2 = x * x;
    let num = (0.608_630_4 * x2 + 96.392_36) * x2 + 952.528;
    let den = (11.886_009 * x2 + 413.368) * x2 + 952.724;
    (num * x / den).clamp(-1.0, 1.0)
}

fn sigmoid(x: f32) -> f32 {
    0.5 + 0.5 * tanh(0.5 * x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(name: &str, data: &[u8]) -> Vec<u8> {
        let padded = data.len().next_multiple_of(64);
        let mut r = vec![0u8; 64];
        r[..4].copy_from_slice(b"DNNw");
        r[12..16].copy_from_slice(&(data.len() as u32).to_le_bytes());
        r[16..20].copy_from_slice(&(padded as u32).to_le_bytes());
        r[20..20 + name.len()].copy_from_slice(name.as_bytes());
        r.extend_from_slice(data);
        r.resize(64 + padded, 0);
        r
    }

    #[test]
    fn float_layer_is_column_major() {
        let w: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let data = record("l_weights_float", &w);
        let blob = Blob::parse(&data).unwrap();
        let mut y = [0.0; 2];
        blob.linear("l", 3, 2)
            .unwrap()
            .apply(&mut y, &[1.0, 1.0, 1.0]);
        assert_eq!(y, [9.0, 12.0]);
        assert!(blob.linear("l", 4, 2).is_err());
        assert!(blob.linear("missing", 3, 2).is_err());
    }

    #[test]
    fn truncated_or_foreign_blobs_are_errors() {
        let good = record("x", &[0; 8]);
        assert!(Blob::parse(&good[..100]).is_err());
        assert!(Blob::parse(&good[..30]).is_err());
        let mut wrong = good.clone();
        wrong[0] = b'X';
        assert!(Blob::parse(&wrong).is_err());
    }

    /// Blobs store int8 weights as 8×4 tiles; `apply` must see the same matrix.
    #[test]
    fn int8_tiles_are_unpacked_to_rows() {
        let at = |r: usize, c: usize| ((r * 12 + c) as i32 - 90) as i8;
        let tiles: Vec<u8> = (0..16 * 12)
            .map(|i| at(i / 96 * 8 + i % 32 / 4, i % 96 / 32 * 4 + i % 4) as u8)
            .collect();
        let scale: Vec<u8> = [1.0f32; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut data = record("l_weights_int8", &tiles);
        data.extend(record("l_scale", &scale));
        let layer = Blob::parse(&data).unwrap().linear("l", 12, 16).unwrap();
        for c in 0..12 {
            let (mut x, mut y) = ([0.0; 12], [0.0; 16]);
            x[c] = 1.0;
            layer.apply(&mut y, &x);
            for (r, y) in y.iter().enumerate() {
                assert_eq!(*y, 127.0 * f32::from(at(r, c)), "row {r} column {c}");
            }
        }
        assert!(Blob::parse(&data).unwrap().linear("l", 8, 16).is_err());
    }

    /// The branch-free rounding is exactly `floor(127 v + ½)`, ties included.
    #[test]
    fn quantiser_is_an_exact_floor() {
        for bits in (0..0x4000_0000u32).step_by(997) {
            for v in [f32::from_bits(bits), -f32::from_bits(bits)] {
                let want = (0.5 + 127.0 * v).floor().clamp(-128.0, 127.0) as i16;
                assert_eq!(quantize(v), want, "{v:e}");
            }
        }
        // Adding an offset first to make a cast round down gets this one wrong.
        assert_eq!(quantize(0.003_936_949), 0);
    }
}
