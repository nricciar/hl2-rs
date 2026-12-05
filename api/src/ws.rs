//! The WebSocket endpoint. Each connection is handled by an async task that:
//!
//! 1. Subscribes to both lanes of the hub's fan-out (see `hub::Fanout`):
//!    the reliable *control* lane (JSON state, decode logs) and the lossy
//!    *stream* lane (spectrum, audio).
//! 2. Reads JSON `ClientCmd` envelopes from the client.
//! 3. Queues each command onto a per-connection **lane** (see [`Lane`]). Each
//!    lane's worker applies its commands to the hub one at a time, in arrival
//!    order — so a burst of `Tune`s from a drag cannot finish out of order and
//!    leave the radio on a stale frequency — while different lanes (e.g. two
//!    slots' `AutoDecode`s) run concurrently, so one slow command never
//!    holds up unrelated ones. Nothing here blocks outbound traffic.

use rocket::State;
use rocket::futures::{SinkExt, StreamExt};
use rocket_ws::{Channel, Message, WebSocket};
use serde::Deserialize;
use std::sync::Arc;

use crate::hub::{RadioHub, Subscription, WsEvent};
use hl2_common::{AudioFrame, CH_AUDIO, CH_WIDEBAND, ClientCmd, encode_ws_binary};

/// Ordering domain for client commands. Commands in the same lane are applied
/// in arrival order; different lanes run concurrently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Lane {
    /// Everything scoped to one RX slot: its NCO, its listening receiver and
    /// its auto-decoders (a `Tune` tears down that slot's auto pipelines, so
    /// they must stay ordered with `AutoDecode`).
    Slot(u8),
    /// Radio lifecycle + rate + all-slot teardown: start/stop/discover/speed,
    /// `SetVrx { cfg: None }`.
    Radio,
    Lna,
    OcBits,
    SpectrumSource,
    State,
}

fn lane(cmd: &ClientCmd) -> Lane {
    match cmd {
        ClientCmd::Tune { slot, .. }
        | ClientCmd::SetVrxMute { slot, .. }
        | ClientCmd::SetVrxOff { slot }
        | ClientCmd::AutoDecode { slot, .. } => Lane::Slot(*slot),
        ClientCmd::SetVrx { cfg: Some(cfg) } => Lane::Slot(cfg.slot),
        // `None` tears down every slot's receiver.
        ClientCmd::SetVrx { cfg: None }
        | ClientCmd::Discover
        | ClientCmd::Start { .. }
        | ClientCmd::Stop
        | ClientCmd::SetSpeed { .. } => Lane::Radio,
        ClientCmd::SetLnaGain { .. } => Lane::Lna,
        ClientCmd::SetOcBits { .. } => Lane::OcBits,
        ClientCmd::SetSpectrumSource { .. } => Lane::SpectrumSource,
        ClientCmd::State => Lane::State,
    }
}

/// Control envelope: `{"id": N, ...ClientCmd fields}`.
#[derive(Debug, Deserialize)]
pub struct Envelope {
    #[serde(default)]
    pub id: u64,
    #[serde(flatten)]
    pub cmd: ClientCmd,
}

fn parse_envelope(json: &str) -> Option<Envelope> {
    serde_json::from_str(json).ok()
}

fn to_message(ev: &WsEvent) -> Message {
    match ev {
        WsEvent::Json(resp) => {
            Message::Text(serde_json::to_string(resp).unwrap_or_else(|_| "{}".into()))
        }
        WsEvent::Wideband { mags, .. } => {
            let frame = hl2_common::SpectrumFrame {
                seq_start: 0,
                bin_count: mags.len() as u16,
                mags: mags.clone(),
            };
            Message::Binary(encode_ws_binary(CH_WIDEBAND, &frame.to_bytes()))
        }
        WsEvent::Audio {
            slot,
            seq,
            rate_hz,
            samples,
        } => {
            let frame = AudioFrame {
                slot: *slot as u16,
                seq: *seq,
                rate_hz: *rate_hz,
                samples: samples.clone(),
            };
            Message::Binary(encode_ws_binary(CH_AUDIO, &frame.to_bytes()))
        }
        WsEvent::Log(log) => {
            // `{"cmd":"log","data":[{…}, …]}` — one per decode burst, for
            // whichever digital mode (FT8 / FT4 / JS8) produced it. The
            // mode is carried per-row in `data[..].vrx.mode`, so the UI
            // does not need a mode-specific envelope. `data` = every
            // CRC-passing decode from that slot.
            // JSON text frame (not a binary channel — rows are sparse and
            // human-readable, so text keeps the log visible in any WS
            // client / browser devtools).
            #[derive(serde::Serialize)]
            struct LogEnvelope<'a> {
                cmd: &'static str,
                data: &'a [hl2_common::DecodeRow],
            }
            let env = LogEnvelope {
                cmd: "log",
                data: &log.decodes,
            };
            Message::Text(
                serde_json::to_string(&env).unwrap_or_else(|_| r#"{"cmd":"log","data":[]}"#.into()),
            )
        }
    }
}

#[rocket::get("/api/ws")]
pub fn ws_route(ws: WebSocket, hub: &State<Arc<RadioHub>>) -> Channel<'static> {
    let hub = hub.inner().clone();

    ws.channel(move |mut stream| {
        Box::pin(async move {
            let Subscription {
                control: mut control_rx,
                stream: mut stream_rx,
            } = hub.subscribe();

            // One worker per lane, created on first use. When the socket
            // closes the senders drop; each worker finishes its queued
            // commands and exits.
            let mut lanes: std::collections::HashMap<
                Lane,
                tokio::sync::mpsc::UnboundedSender<Envelope>,
            > = std::collections::HashMap::new();

            // Immediately tell this (and everyone already connected) what the
            // radio's actual state is: started?, tuning, LNA, plus the last
            // discovered devices. Without this, a tab that opens while the radio
            // is already running sees the spectrum stream but has no
            // authoritative `started` / `tuning` to enable Stop/Tune/SetLNA or to
            // mirror the frequency field.
            hub.push_welcome().await;

            loop {
                tokio::select! {
                    biased;

                    res = stream.next() => {
                        if let Some(Err(e)) = res.as_ref() {
                            eprintln!("[WS] stream err: {e}");
                        }
                        match res {
                            Some(Ok(Message::Text(json))) => {
                                if let Some(env) = parse_envelope(&json) {
                                    let tx = lanes.entry(lane(&env.cmd)).or_insert_with(|| {
                                        let (tx, mut rx) =
                                            tokio::sync::mpsc::unbounded_channel::<Envelope>();
                                        let hub = hub.clone();
                                        tokio::spawn(async move {
                                            while let Some(env) = rx.recv().await {
                                                hub.handle_cmd(env.id, &env.cmd).await;
                                            }
                                        });
                                        tx
                                    });
                                    let _ = tx.send(env);
                                } else if std::env::var("HL2_DEBUG").is_ok() {
                                    eprintln!("[WS] unparseable text: {json}");
                                }
                            }
                            Some(Ok(_)) => {}
                            _ => break,
                        }
                    }

                    ev = control_rx.recv() => {
                        let msg = match ev {
                            Ok(ev) => to_message(&ev),
                            Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                                // State updates were dropped for this client:
                                // resync it with a fresh snapshot.
                                eprintln!("[WS] control lane lagged by {n}; resending state");
                                to_message(&WsEvent::Json(hub.welcome_response().await))
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                        };
                        if stream.send(msg).await.is_err() {
                            break;
                        }
                    }

                    ev = stream_rx.recv() => {
                        match ev {
                            Ok(ev) => {
                                if stream.send(to_message(&ev)).await.is_err() {
                                    break;
                                }
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                                if std::env::var("HL2_DEBUG").is_ok() {
                                    eprintln!("[WS] stream lane lagged by {n}, skipping");
                                }
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                        }
                    }
                }
            }
            Ok(())
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_commands_share_a_lane_per_slot() {
        let tune1 = ClientCmd::Tune {
            slot: 1,
            freq_hz: 7_074_000,
        };
        let auto1 = ClientCmd::AutoDecode {
            slot: 1,
            enabled: true,
        };
        let auto2 = ClientCmd::AutoDecode {
            slot: 2,
            enabled: true,
        };
        // Tune tears down the same slot's auto pipelines: keep them ordered.
        assert_eq!(lane(&tune1), lane(&auto1));
        // Different slots must not wait on each other.
        assert_ne!(lane(&auto1), lane(&auto2));
        assert_eq!(lane(&ClientCmd::Stop), Lane::Radio);
        assert_eq!(lane(&ClientCmd::SetVrx { cfg: None }), Lane::Radio);
    }
}
