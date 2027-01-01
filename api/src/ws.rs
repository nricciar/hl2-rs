//! The WebSocket endpoint: `GET /api/ws?client=<id>`. Each connection is
//! handled by an async task that:
//!
//! 1. Belongs to a **user**: the `client` query parameter (a browser's
//!    persistent id; a missing / invalid one gets a per-connection id). All
//!    of a user's tabs share its virtual receivers; the user's receivers on a
//!    radio are torn down when its last connection there leaves.
//! 2. Views one radio (`ClientCmd::Select`; on connect, the hub's default)
//!    and subscribes to both lanes of *that radio's* fan-out (see
//!    `hub::Fanout`). Switching radios swaps the subscription; it never
//!    stops the radio being left. The hub-wide device list arrives on its
//!    own lane.
//! 3. Keeps a per-connection **view** ([`View`]): the spectrum source it
//!    displays (only that source's frames are forwarded, and the radio only
//!    computes sources someone displays), its own S-meter (computed here
//!    from those frames for this user's receiver), and the user's id (audio
//!    and own-receiver decodes are forwarded only to their owner). Every
//!    `SharedState` it sends is rendered for this view.
//! 4. Reads JSON `ClientCmd` envelopes and queues each onto a per-connection
//!    **lane** (see [`Lane`]). Each lane's worker applies its commands one
//!    at a time, in arrival order, while different lanes run concurrently.
//!    `Select` and `SetSpectrumSource` are connection-local and applied
//!    inline. Nothing here blocks outbound traffic.

use rocket::State;
use rocket::futures::{SinkExt, StreamExt};
use rocket_ws::{Channel, Message, WebSocket};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::net::IpAddr;
use std::sync::Arc;

use crate::hub::{ClientId, Radio, RadioHub, Subscription, WsEvent, src_key};
use hl2_common::{
    AudioFrame, CH_AUDIO, CH_WIDEBAND, ClientCmd, ServerResponse, SharedState, SpectrumSource,
    VrxState, encode_ws_binary,
};

/// Ordering domain for client commands. Commands in the same lane are applied
/// in arrival order; different lanes run concurrently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Lane {
    /// Everything scoped to one RX slot: its NCO, the user's receiver on it
    /// and its auto-decoders (a tune rebuilds the slot's auto pipelines, so
    /// they must stay ordered with `AutoDecode`).
    Slot(u8),
    /// Radio lifecycle + rate + all-slot teardown: start/stop/discover/speed,
    /// `SetVrx { cfg: None }`.
    Radio,
    Lna,
    FilterBank,
    State,
}

fn lane(cmd: &ClientCmd) -> Lane {
    match cmd {
        ClientCmd::Tune { slot, .. }
        | ClientCmd::TuneVrx { slot, .. }
        | ClientCmd::SetVrxMute { slot, .. }
        | ClientCmd::SetVrxOff { slot }
        | ClientCmd::AutoDecode { slot, .. } => Lane::Slot(*slot),
        ClientCmd::SetVrx { cfg: Some(cfg) } => Lane::Slot(cfg.slot),
        // `None` tears down every slot's receiver (of this user).
        ClientCmd::SetVrx { cfg: None }
        | ClientCmd::Discover
        | ClientCmd::Start { .. }
        | ClientCmd::Stop
        | ClientCmd::SetSpeed { .. }
        | ClientCmd::SetTransverterOffset { .. } => Lane::Radio,
        ClientCmd::SetLnaGain { .. } => Lane::Lna,
        ClientCmd::SetFilterBank { .. } => Lane::FilterBank,
        // `Select` / `SetSpectrumSource` are applied inline, never queued.
        ClientCmd::State | ClientCmd::Select { .. } | ClientCmd::SetSpectrumSource { .. } => {
            Lane::State
        }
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

fn json_msg(resp: &ServerResponse) -> Message {
    Message::Text(serde_json::to_string(resp).unwrap_or_else(|_| "{}".into()))
}

fn wideband_msg(mags: &[u16]) -> Message {
    let frame = hl2_common::SpectrumFrame {
        seq_start: 0,
        bin_count: mags.len() as u16,
        mags: mags.to_vec(),
    };
    Message::Binary(encode_ws_binary(CH_WIDEBAND, &frame.to_bytes()))
}

fn audio_msg(slot: u8, seq: u32, rate_hz: u16, samples: &[i16]) -> Message {
    let frame = AudioFrame {
        slot: slot as u16,
        seq,
        rate_hz,
        samples: samples.to_vec(),
    };
    Message::Binary(encode_ws_binary(CH_AUDIO, &frame.to_bytes()))
}

/// `{"cmd":"log","data":[{…}, …]}` — one per decode burst, for whichever
/// digital mode produced it (the mode is per-row in `data[..].vrx.mode`).
/// A JSON text frame so the log stays readable in any WS client.
fn log_msg(log: &hl2_common::DecodeLog) -> Message {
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

/// `{"cmd":"skimspots","data":{"slot":…,"spots":[…]}}` — one slot's
/// skimmer snapshot (replaces that slot's previous spots).
fn skimspots_msg(batch: &hl2_common::SkimSpotBatch) -> Message {
    #[derive(serde::Serialize)]
    struct Envelope<'a> {
        cmd: &'static str,
        data: &'a hl2_common::SkimSpotBatch,
    }
    Message::Text(
        serde_json::to_string(&Envelope {
            cmd: "skimspots",
            data: batch,
        })
        .unwrap_or_default(),
    )
}

/// The `client` query parameter if it is a sane id, else a fresh
/// per-connection one.
fn client_id(raw: Option<String>) -> ClientId {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    match raw {
        Some(c)
            if (1..=64).contains(&c.len())
                && c.chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_') =>
        {
            Arc::from(c.as_str())
        }
        _ => Arc::from(
            format!(
                "conn-{}",
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            )
            .as_str(),
        ),
    }
}

/// One connection's view of the hub: who it is, which radio and spectrum
/// source it shows, and its own S-meter. Dropping it leaves the radio.
struct View {
    client: ClientId,
    radio: Option<Arc<Radio>>,
    src: SpectrumSource,
    /// `(slot, level dB, floor dB)` for this user's receiver on the
    /// displayed slot, from the last forwarded frame.
    level: Option<(u8, f64, f64)>,
    /// From the last rendered state: this user's receivers (for the meter's
    /// passband) and the DDC rate (for the bin width).
    my_vrx: BTreeMap<u8, VrxState>,
    speed_hz: u32,
}

impl View {
    fn new(client: ClientId) -> Self {
        Self {
            client,
            radio: None,
            src: SpectrumSource::Ep6 { slot: 1 },
            level: None,
            my_vrx: BTreeMap::new(),
            speed_hz: SharedState::DEFAULT_SPEED_HZ,
        }
    }

    /// Start viewing `r` (leaving the previous radio, if any).
    fn attach(&mut self, r: Arc<Radio>) {
        if let Some(old) = self.radio.take() {
            old.leave(&self.client, &self.src);
        }
        r.join(&self.client, &self.src);
        self.radio = Some(r);
        self.level = None;
    }

    fn set_src(&mut self, src: SpectrumSource) {
        if let Some(r) = &self.radio {
            r.move_demand(&self.src, &src);
        }
        self.src = src;
        self.level = None;
    }

    async fn render(&mut self, hub: &RadioHub) -> SharedState {
        let st = match &self.radio {
            Some(r) => r.render(&self.client, &self.src, self.level).await,
            None => hub.idle_state(&self.src),
        };
        self.my_vrx = st.vrx.clone();
        self.speed_hz = st.speed_hz;
        st
    }

    /// Update the S-meter from a frame of the displayed source.
    fn meter(&mut self, mags: &[u16]) {
        let SpectrumSource::Ep6 { slot } = self.src else {
            self.level = None;
            return;
        };
        let Some(v) = self.my_vrx.get(&slot) else {
            self.level = None;
            return;
        };
        let bin_span = self.speed_hz as f64 / mags.len().max(1) as f64;
        let (offset, width) = if bin_span > 0.0 {
            (
                (v.offset_hz as f64 / bin_span).round() as i64,
                ((v.bw_hz as f64 / bin_span) as usize).max(1),
            )
        } else {
            (0, 1)
        };
        let shape = crate::meter::shape_for_mode(&v.mode);
        let (lev, fl) = crate::meter::compute_s_meter(mags, offset, width, shape, 25);
        self.level = Some((slot, lev, fl));
    }
}

impl Drop for View {
    fn drop(&mut self) {
        if let Some(r) = self.radio.take() {
            r.leave(&self.client, &self.src);
        }
    }
}

/// One broadcast lane, or a never-ready future when the connection has no
/// radio selected.
async fn recv_opt(
    rx: Option<&mut tokio::sync::broadcast::Receiver<WsEvent>>,
) -> Result<WsEvent, tokio::sync::broadcast::error::RecvError> {
    match rx {
        Some(rx) => rx.recv().await,
        None => std::future::pending().await,
    }
}

#[rocket::get("/api/ws?<client>")]
pub fn ws_route(
    ws: WebSocket,
    client: Option<String>,
    hub: &State<Arc<RadioHub>>,
) -> Channel<'static> {
    let hub = hub.inner().clone();
    let client = client_id(client);

    ws.channel(move |mut stream| {
        Box::pin(async move {
            use tokio::sync::broadcast::error::RecvError;

            let mut view = View::new(client);
            let (mut control_rx, mut stream_rx) = (None, None);
            if let Some(r) = hub.default_radio().await {
                let Subscription { control, stream: media } = r.subscribe();
                control_rx = Some(control);
                stream_rx = Some(media);
                view.attach(r);
            }
            let mut devices_rx = hub.subscribe_devices();
            // Responses to this connection's own commands; the state in each
            // is re-rendered for this view before sending.
            let (reply_tx, mut reply_rx) = tokio::sync::mpsc::unbounded_channel::<ServerResponse>();

            // One worker per (radio, lane), created on first use. When the
            // socket closes the senders drop; each worker finishes its queued
            // commands and exits. Keying by radio means commands queued for a
            // previously selected radio still go to it.
            let mut lanes: std::collections::HashMap<
                (Option<IpAddr>, Lane),
                tokio::sync::mpsc::UnboundedSender<Envelope>,
            > = std::collections::HashMap::new();

            // The S-meter / radio-status heartbeat: re-send this view's state
            // when its meter reading or the radio status changes.
            let mut tick = tokio::time::interval(tokio::time::Duration::from_millis(100));
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let mut last_beat: Option<(Option<(u8, i64, i64)>, Option<i32>, u32)> = None;

            // Tell this client its radio's actual state plus the devices.
            let st = view.render(&hub).await;
            let welcome = ServerResponse::welcome(&st).with_devices(hub.devices().await);
            if stream.send(json_msg(&welcome)).await.is_err() {
                return Ok(());
            }

            loop {
                tokio::select! {
                    biased;

                    res = stream.next() => {
                        if let Some(Err(e)) = res.as_ref() {
                            eprintln!("[WS] stream err: {e}");
                        }
                        let json = match res {
                            Some(Ok(Message::Text(json))) => json,
                            Some(Ok(_)) => continue,
                            _ => break,
                        };
                        let Some(env) = parse_envelope(&json) else {
                            if std::env::var("HL2_DEBUG").is_ok() {
                                eprintln!("[WS] unparseable text: {json}");
                            }
                            continue;
                        };

                        // Connection-local: which spectrum this view shows.
                        if let ClientCmd::SetSpectrumSource { source } = &env.cmd {
                            view.set_src(source.clone());
                            let st = view.render(&hub).await;
                            if stream.send(json_msg(&ServerResponse::ok(env.id, &st))).await.is_err() {
                                break;
                            }
                            continue;
                        }

                        // Resolve which radio this command targets *now*, in
                        // arrival order, so a Select followed by a Start can
                        // never start the old radio.
                        let target: Option<Arc<Radio>> = match &env.cmd {
                            ClientCmd::Select { ip } => match ip.parse::<IpAddr>() {
                                Ok(ip) => Some(hub.radio(ip).await),
                                Err(_) => {
                                    let st = view.render(&hub).await;
                                    let resp = ServerResponse::err(env.id, &st, format!("invalid radio IP {ip:?}"));
                                    if stream.send(json_msg(&resp)).await.is_err() {
                                        break;
                                    }
                                    continue;
                                }
                            },
                            // A Start with nothing selected picks the
                            // configured / first discovered radio.
                            ClientCmd::Start { .. } if view.radio.is_none() => hub.start_target().await,
                            _ => view.radio.clone(),
                        };
                        let switch = match (&target, &view.radio) {
                            (Some(t), Some(s)) => t.addr() != s.addr(),
                            (Some(_), None) => true,
                            _ => false,
                        };
                        if switch {
                            let r = target.clone().expect("switch implies a target");
                            if std::env::var("HL2_DEBUG").is_ok() {
                                eprintln!("[WS] {} selects radio {}", view.client, r.addr());
                            }
                            // Drop the old radio's receivers before sending the
                            // new radio's welcome: no stale frames slip in.
                            let Subscription { control, stream: media } = r.subscribe();
                            control_rx = Some(control);
                            stream_rx = Some(media);
                            view.attach(r);
                            last_beat = None;
                            let st = view.render(&hub).await;
                            let welcome = ServerResponse::welcome(&st).with_devices(hub.devices().await);
                            if stream.send(json_msg(&welcome)).await.is_err() {
                                break;
                            }
                        }
                        if matches!(env.cmd, ClientCmd::Select { .. }) {
                            let st = view.render(&hub).await;
                            if stream.send(json_msg(&ServerResponse::ok(env.id, &st))).await.is_err() {
                                break;
                            }
                            continue;
                        }

                        let key = (target.as_ref().map(|r| r.addr()), lane(&env.cmd));
                        let tx = lanes.entry(key).or_insert_with(|| {
                            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Envelope>();
                            let hub = hub.clone();
                            let radio = target.clone();
                            let reply = reply_tx.clone();
                            let client = view.client.clone();
                            tokio::spawn(async move {
                                while let Some(env) = rx.recv().await {
                                    hub.dispatch(radio.clone(), env.id, &env.cmd, &client, &reply).await;
                                }
                            });
                            tx
                        });
                        let _ = tx.send(env);
                    }

                    resp = reply_rx.recv() => {
                        let Some(mut resp) = resp else { break };
                        resp.state = view.render(&hub).await;
                        if stream.send(json_msg(&resp)).await.is_err() {
                            break;
                        }
                    }

                    devs = devices_rx.recv() => {
                        // Every connection gets the device list, wrapped with
                        // the state of the radio *it* is viewing.
                        let devices = match devs {
                            Ok(d) => d,
                            Err(RecvError::Lagged(_)) => hub.devices().await,
                            Err(RecvError::Closed) => break,
                        };
                        let st = view.render(&hub).await;
                        let resp = ServerResponse::welcome(&st).with_devices(devices);
                        if stream.send(json_msg(&resp)).await.is_err() {
                            break;
                        }
                    }

                    ev = recv_opt(control_rx.as_mut()) => {
                        let msg = match ev {
                            Ok(WsEvent::Changed) | Err(RecvError::Lagged(_)) => {
                                // Something changed (or we missed updates):
                                // send this view a fresh render.
                                let st = view.render(&hub).await;
                                Some(json_msg(&ServerResponse::welcome(&st)))
                            }
                            Ok(WsEvent::Log { owner, log }) => {
                                // Shared auto-decoder rows go to everyone;
                                // a receiver's own rows only to its owner.
                                (owner.is_none() || owner.as_ref() == Some(&view.client))
                                    .then(|| log_msg(&log))
                            }
                            Ok(WsEvent::SkimSpots { batch }) => Some(skimspots_msg(&batch)),
                            Ok(_) => None,
                            Err(RecvError::Closed) => break,
                        };
                        if let Some(msg) = msg {
                            if stream.send(msg).await.is_err() {
                                break;
                            }
                        }
                    }

                    ev = recv_opt(stream_rx.as_mut()) => {
                        let msg = match ev {
                            Ok(WsEvent::Wideband { src, mags }) if src as usize == src_key(&view.src) => {
                                view.meter(&mags);
                                Some(wideband_msg(&mags))
                            }
                            Ok(WsEvent::Audio { owner, slot, seq, rate_hz, samples }) if owner == view.client => {
                                Some(audio_msg(slot, seq, rate_hz, &samples))
                            }
                            Ok(_) => None,
                            Err(RecvError::Lagged(n)) => {
                                if std::env::var("HL2_DEBUG").is_ok() {
                                    eprintln!("[WS] stream lane lagged by {n}, skipping");
                                }
                                None
                            }
                            Err(RecvError::Closed) => break,
                        };
                        if let Some(msg) = msg {
                            if stream.send(msg).await.is_err() {
                                break;
                            }
                        }
                    }

                    _ = tick.tick(), if view.radio.is_some() => {
                        let st = view.render(&hub).await;
                        let beat = (
                            view.level.map(|(s, l, f)| (s, (l * 10.0) as i64, (f * 10.0) as i64)),
                            st.temperature_c.map(|t| t.round() as i32),
                            st.adc_overload_events,
                        );
                        if last_beat.as_ref() != Some(&beat) {
                            last_beat = Some(beat);
                            if stream.send(json_msg(&ServerResponse::welcome(&st))).await.is_err() {
                                break;
                            }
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

    /// The meter reads the passband at the VFO (NCO + offset), not at the NCO.
    #[test]
    fn meter_follows_the_vfo_offset() {
        const BINS: usize = 1024;
        const SPEED_HZ: u32 = 192_000;
        let bin = |hz: i32| (BINS as i32 / 2 + hz * BINS as i32 / SPEED_HZ as i32) as usize;
        // One LSB signal filling the 3 kHz below `hz`, on a flat noise band.
        let signal_below = |hz: i32| {
            let mut m = vec![100u16; BINS];
            m[bin(hz - 3_000)..bin(hz)].fill(20_000);
            m
        };
        let margin = |offset_hz: i32, mags: &[u16]| {
            let mut view = View::new(client_id(None));
            view.speed_hz = SPEED_HZ;
            view.my_vrx.insert(
                1,
                VrxState {
                    slot: 1,
                    offset_hz,
                    mode: hl2_common::VrxMode::Lsb,
                    bw_hz: 3_000,
                    gain_db: 0.0,
                    rate_hz: 48_000,
                    muted: false,
                },
            );
            view.meter(mags);
            let (_, level, floor) = view.level.expect("a receiver on the slot has a level");
            level - floor
        };
        for vfo in [-60_000, 0, 30_000] {
            let on = margin(vfo, &signal_below(vfo));
            assert!(on > 40.0, "signal at VFO {vfo:+} Hz reads only {on:.1} dB");
        }
        // Somebody else's signal at the NCO is not ours.
        let off = margin(30_000, &signal_below(0));
        assert!(
            off < 1.0,
            "a signal at the NCO leaks {off:.1} dB into the VFO"
        );
    }
}
