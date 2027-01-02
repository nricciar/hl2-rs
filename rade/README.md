# hl2-rade

A pure-Rust receiver for FreeDV **RADE V2**, the neural digital-voice mode
FreeDV 3.0 sends. No C, no Python, no build script, no network access.

```sh
cargo test -p hl2-rade --release
# decode a recording: 16-bit mono WAV at 8 kHz, USB audio
cargo run -p hl2-rade --release --example decode -- in.wav out.wav
```

RADE V1 is a different waveform and is not supported. Neither is transmitting.

## Where things come from

| Here | From | Licence |
|---|---|---|
| `src/modem.rs`, `ofdm.rs`, `bpf.rs`, `decoder.rs` | ported from [freedv/rade_c](https://github.com/freedv/rade_c) `9728c286` | BSD-2-Clause |
| `src/nnet.rs`, `fargan.rs` | derived from [opus-wave](https://github.com/chastabor/opus-wave) 3.0.1, a Rust port of libopus | BSD-3-Clause |
| `src/text/`, `tests/text_vectors.rs` | vendored from [sdroxide](https://github.com/dividebysandwich/sdroxide) `4f9b6a75`, itself a port of freedv-backend | GPL-3.0-or-later (from BSD-2-Clause) |
| `assets/rade_v2.bin` | weights in rade_c's `rade_dec_v2_data.c` and `rade_sync_data.c` | BSD-2-Clause |
| `assets/fargan.bin` | weights in Opus 1.6.1's `dnn/fargan_data.c` | BSD-3-Clause |

Binaries that include this crate must carry the notices in `licenses/`.

## Weights

Both files are Opus `DNNw` blobs. `rade_v2.bin` leaves out the float copies of
the int8 layers, and arrays this crate has no use for (`_subias`, and sparse
indices that list every column), which makes it 1.8 MB instead of 7.4 MB. rade_c uses those
float copies when they are present; on the test over, int8 raises the error
against the transmitted features from 0.229 to 0.233 RMS.

```
7d6ce948557644d6b5d6f9bc73d7d37d2229b85e2b9333771da0a6f9152c8b5e  assets/rade_v2.bin
90714f0b993b40795d4c687d97dd08be9c75c8e3ae519c70bfb3fccebd93e907  assets/fargan.bin
```

## Test data

`tools/reference.c` links against rade_c and Opus 1.6.1 (with rade_c's
`MAX_CONV_INPUTS_ALL` patch) and produced everything in `tests/data` and
`assets`, from rade_c's `input_sample.wav`:

```sh
reference tx input_sample.wav signal.i16
reference rx signal.i16 out int8      # out.sym -> symbols.f32, out.feat -> features.f32
reference nets nets.f32 int8
reference fargan out.feat speech.f32  # first 100 frames kept
reference blob rade_v2.bin; reference fblob fargan.bin
```

Compile Opus's `dnn/nnet_default.c` with `-U__SSE2__ -U__SSE__` and link it
ahead of `libopus.a`. That selects the portable scalar kernels, which this
crate reproduces bit for bit; the x86 SIMD ones approximate.
