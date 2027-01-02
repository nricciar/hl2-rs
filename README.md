# hl2-rs

![Screenshot of hl2-api 40m](doc/screenshot.png)

Hermes Lite 2 SDR client implemented in Rust. Project is a work in progress with known bugs and limitations [see issues].

## Workspace

| Crate    | Path    | Role                                                                    |
|----------|---------|-------------------------------------------------------------------------|
| `hl2`    | `hl2/`  | high-level client (discovery, start/stop, tune, receive pump). |
| `hl2-common` | `common/` | Serde wire types + WS contract shared by server and browser.           |
| `hl2-api`| `api/`  | Rocket + WebSocket server; Provides API access to hl2 radio |
| `hl2-ui` | `ui/`   | Yew/WASM UI.            |
| `pskrep` | `pskrep/` | PSK Reporter client + spot queue/dedup.  |
| `hl2-rade` | `rade/` | Pure-Rust FreeDV RADE V2 digital voice receiver. |
| `hl2-deepcw` | `deepcw/` | Neural CW decoder (vendored DeepCW + model) for the CW skimmer. **AGPL-3.0-only**, opt-in `cw` feature. |
| `teensy` | `teensy/` | Teensy hl2 client/ui |

## Supported Modes

* AM
* FM
* NFM
* SSB (USB/LSB)
* FT8 - mfsk-core provided ft8 decoder
* FT4 - mfsk-core provided ft4 decoder
* FST4 - mfsk-core provided fst4 decoder
* Q65 - mfsk-core provided q65 decoder
* WSPR - mfsk-core provided wspr decoder
* JTTY - mfsk-core provided jtty decoder
* JS8Call - `hl2/src/receiver/js8` decoder based on js8call
* RTTY / PSK31 / PSK63 / PSK125 Skimmer - wideband multi-station decoding, modems based on sdroxide
* CW Skimmer (`cw` feature) - wideband multi-station CW decoding
* RADE V2 - FreeDV digital voice with callsign decoding, ported from rade_c (receive only)
* VARA HF Modem - based on speedbird.io docs

## Usage

```
PSK_CALL="MYCALL" PSK_GRID="XXYYzz" PSK_ANTENNA="dipole" PSK_RIG="Hermes Lite 2"  ./hl2-api
```

* PSKReporter spotting will be enabled if `PSK_CALL` is set
* CW skimmer tuning (builds with `--features cw`): `HL2_CW_THREADS` (model
  inference threads shared by every slot, default half the cores, max 6) and
  `HL2_CW_SLOTS` (stations per receiver that get decoded, default 12)
* Skimmer spotting (CW, RTTY, PSK): `HL2_SKIM_SPOT_LOG=skim-shadow.csv` logs
  every station the skimmers are confident enough to spot, without posting
  anything; `HL2_SKIM_SPOT=cw,rtty,psk` (any of the three) also posts those
  modes to PSK Reporter (needs `PSK_CALL`)
* Additional debugging can be enabled by providing `HL2_DEBUG=1` during startup

## AI SLOP WARNING

Most of the code in this repo was auto generated with Qwen 3.8 27b and OpenCode. Fair warning.

## TODO

* Modes [CW, and more]
* TX
