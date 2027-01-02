//! The neural-network layers RADE's models are built from, and the reader for
//! Opus's `DNNw` weight blobs.
//!
//! Derived from `opus-wave` 3.0.1 (<https://github.com/chastabor/opus-wave>,
//! BSD-3-Clause), a Rust port of `dnn/nnet.c`, `dnn/vec.h` and
//! `dnn/parse_lpcnet_weights.c` in libopus. Trimmed to the layer kinds RADE and
//! FARGAN use, with the int8 products accumulated as integers.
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
    /// weights for it, sparse if it has an index, float otherwise.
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
                let index = match self.find(&format!("{name}_weights_idx")) {
                    Some(d) => parse_index(d, n_in, n_out).ok_or_else(err)?,
                    // Dense is sparse with every column block present.
                    None => vec![(0..n_in).step_by(4).collect(); n_out / 8],
                };
                if q.len() != 32 * index.iter().map(Vec::len).sum::<usize>() {
                    return Err(err());
                }
                Weights::Int8 {
                    w: q.iter().map(|&b| b as i8).collect(),
                    index,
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

/// Column positions of each 8-row block's 8×4 weight blocks.
fn parse_index(data: &[u8], n_in: usize, n_out: usize) -> Option<Vec<Vec<usize>>> {
    let mut ints = data
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()));
    let mut rows = Vec::with_capacity(n_out / 8);
    for _ in 0..n_out / 8 {
        let n = usize::try_from(ints.next()?).ok()?;
        let mut cols = Vec::new();
        for _ in 0..n {
            let at = usize::try_from(ints.next()?).ok()?;
            if at % 4 != 0 || at + 4 > n_in {
                return None;
            }
            cols.push(at);
        }
        rows.push(cols);
    }
    ints.next().is_none().then_some(rows)
}

#[derive(Debug, Clone)]
enum Weights {
    /// Column-major.
    Float(Vec<f32>),
    /// 8×4 blocks, row group by row group.
    Int8 {
        w: Vec<i8>,
        index: Vec<Vec<usize>>,
        scale: Vec<f32>,
    },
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
            Weights::Int8 { w, index, scale } => {
                let mut q = [0i16; MAX_INPUTS];
                for (q, &v) in q.iter_mut().zip(x) {
                    *q = (0.5 + 127.0 * v).floor().clamp(-128.0, 127.0) as i16;
                }
                let mut blocks = w.chunks_exact(32);
                for ((out, scale), cols) in out
                    .chunks_exact_mut(8)
                    .zip(scale.chunks_exact(8))
                    .zip(index)
                {
                    let mut acc = [0i32; 8];
                    for (&at, b) in cols.iter().zip(&mut blocks) {
                        let q: &[i16; 4] = q[at..at + 4].try_into().unwrap();
                        let b: &[i8; 32] = b.try_into().unwrap();
                        for (r, a) in acc.iter_mut().enumerate() {
                            for k in 0..4 {
                                *a += i32::from(b[r * 4 + k]) * i32::from(q[k]);
                            }
                        }
                    }
                    for ((o, &a), &s) in out.iter_mut().zip(&acc).zip(scale) {
                        *o = a as f32 * s;
                    }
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

    /// A sparse index must cover exactly the layer's rows and stay inside its
    /// inputs.
    #[test]
    fn bad_sparse_indices_are_rejected() {
        let idx = |v: &[i32]| v.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>();
        assert_eq!(parse_index(&idx(&[2, 0, 4]), 8, 8), Some(vec![vec![0, 4]]));
        assert_eq!(parse_index(&idx(&[1, 8]), 8, 8), None);
        assert_eq!(parse_index(&idx(&[1, 2]), 8, 8), None);
        assert_eq!(parse_index(&idx(&[0, 0]), 8, 8), None);
        assert_eq!(parse_index(&idx(&[-1]), 8, 8), None);
    }
}
