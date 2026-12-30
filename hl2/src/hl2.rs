//! High-level Hermes-Lite 2 client.
//!
//! Two roles are split across two types:
//!
//! * **`Hl2`** — an *owned, clonable* control handle for one device. It wraps
//!   the single shared UDP socket via `Arc`, so many websocket clients can
//!   share one physical radio; control writes are serialized by an internal
//!   mutex.
//! * **`Hl2Pump`** — spawns the receive/keep-alive task that owns the socket
//!   read side and emits completed `IQBlock`s + C&C ACKs over an `mpsc`.
//!
//! One socket, bound once at start time, is shared by both.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use tokio::net::UdpSocket;
use tokio::sync::Mutex;
use tokio::sync::mpsc;
use tokio::time;

use crate::protocol::data::{
    BasebandChunk, BlockAssembler, IQBlock, Item, SampleFormat, parse_receive_packet_into,
};
use crate::protocol::discovery::{
    ALL_SPEEDS_HZ, DiscoveryInfo, discovery_request, parse_discovery_response, pick_speed_hz,
};
use crate::protocol::session::Session;
pub use crate::protocol::status::RadioStatus;
use crate::protocol::{
    BOARD_ID_HL2, DATA_PACKET_SIZE, DEFAULT_LNA_GAIN_DB, DISCOVERY_RESPONSE_SIZE, HL2_PORT,
    KEEPALIVE_INTERVAL_MS, MAX_RX, hz_for_speed_bits, speed_bits_for_khz,
};
use crate::receiver::fanout::BasebandFanout;

/// Slot constants for `tune` (1-based: RX1 = 1, RX2 = 2, …). These are slot
/// numbers, not register addresses: see [`crate::protocol::nco_addr`]. A radio
/// has as many receivers as its discovery reply says (4 on stock gateware, up
/// to [`MAX_RX`]); the client tracks the slots in use via [`Hl2::tune`] and
/// the [`BasebandFanout`].
pub const TX1_ADDR: u8 = 0x00;
pub const RX1_ADDR: u8 = 0x01;
pub const RX2_ADDR: u8 = 0x02;
pub const RX3_ADDR: u8 = 0x03;
pub const RX4_ADDR: u8 = 0x04;
pub const RX5_ADDR: u8 = 0x05;
pub const RX6_ADDR: u8 = 0x06;
pub const RX7_ADDR: u8 = 0x07;

/// Receive buffer the pump asks for. 12 receivers at 192 kHz are 16 000
/// datagrams/s, which fill Linux's default ~200 KB in about 6 ms: less than the
/// pump can be kept waiting while every slot's decoders run at once. The kernel
/// caps this at `net.core.rmem_max` (PROTOCOL.md §16.1).
const RECV_BUFFER_BYTES: usize = 8 << 20;

/// How long the radio may be silent while started before the pump treats the
/// link as lost and re-sends START (also the retry interval).
const LINK_SILENCE: time::Duration = time::Duration::from_secs(1);

/// Information returned from a successful start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StartInfo {
    /// Sample bit depth detected from the HL2.
    pub sample_format: SampleFormat,
    /// Number of hardware receivers.
    pub rx_count: usize,
    /// The local UDP port the HL2 streams wideband data to.
    pub local_port: u16,
    /// The per-receiver DDC rate the radio was started at: the requested one,
    /// or the nearest its gateware has. Size downstream DSP from this.
    pub speed_hz: u32,
    /// Gateware `(major, minor)`, if the radio answered discovery.
    pub gateware: Option<(u8, u8)>,
}

/// An event the pump emits for every interesting thing on the receive stream.
#[derive(Debug, Clone)]
pub enum Hl2Event {
    /// A complete wideband block from the EP4 stream (`IQ_PAIRS_PER_BLOCK`).
    Block(IQBlock),
    /// A reply (ACK=1) to an RQST command. Classic status responses are not
    /// emitted as events — they are folded into [`Hl2::status`].
    CmdAck {
        ack: bool,
        raddr: u8,
        ptt: bool,
        data: u32,
    },
    /// A complex baseband I/Q frame from the EP6 stream, de-interleaved into
    /// one stream **per active receiver**: `per_rx[p]` is the p-th active slot
    /// in ascending order (e.g. slots {1,3} active → `per_rx[0]`=RX1,
    /// `per_rx[1]`=RX3). 24-bit I/Q, normalised to `f32` in [-1, +1].
    /// Each stream's rate = C1 SPEED / 2 complex Sps, independent of the
    /// receiver count. For the single-receiver case this is one element.
    ///
    /// Per-receiver fan-out to the shared rings is done by the pump — see
    /// [`Hl2::baseband_ring`].
    Baseband(BasebandChunk),
}

/// Shared handle state for one physical HL2 device.
#[derive(Debug)]
struct Shared {
    socket: Arc<UdpSocket>,
    /// The peer (device) address we send control frames to.
    hl2_peer: IpAddr,
    local_port: u16,
    started: Mutex<bool>,
    rx_count: Mutex<u8>,
    /// DDC rates this radio's gateware has (see
    /// [`crate::protocol::discovery::supported_speeds_hz`]).
    speeds_hz: &'static [u32],
    /// Serializes control writes (start/stop/tune) across clients.
    write_lock: Mutex<()>,
    /// The shared HL2 [`Session`]: the monotonic send-sequence counter **plus**
    /// the persistent C&C config — the C1 SPEED bits (per-receiver DDC rate
    /// 48/96/192/384 kHz, re-asserted by every keep-alive so the board holds
    /// that rate between tune writes) and the RX open-collector filter relay
    /// mask (LSB-first, bit 0 = relay 1 … bit 6 = relay 7; re-asserted in
    /// every keep-alive's C2 so the MRF101 companion filter board holds its
    /// band between NCO tunes — see PROTOCOL.md §11.4 and
    /// `build_keepalive_packet`).
    ///
    /// Held behind a [`tokio::sync::Mutex`] because it is written by any
    /// control client and read/built by the pump's keep-alive tick; the
    /// critical section is a few-byte copy + a frame build, never an `.await`
    /// point inside it. `n_recv` is deliberately **not** stored here — it is
    /// derived live from the [`BasebandFanout`] per frame (it changes as slots
    /// are tuned on/off) and passed to the frame builders as a parameter.
    session: Mutex<Session>,
    /// The RX LNA gain currently programmed on the board (dB), so a `State`
    /// snapshot can report it without a register read.
    lna_gain_db: Mutex<i8>,
    /// The per-slot EP6 baseband fan-out: one [`BasebandRing`] per active
    /// receiver, tracked from the host's own tune history. This replaces the
    /// old single `ring` field (RX1-only). The pump is the sole writer; any
    /// number of `VirtualReceiver`s can read the ring of the slot they were
    /// configured for. Decouples the socket RX loop from the (potentially
    /// slow) demod so the pump never blocks on DSP.
    ///
    /// `BasebandFanout` wraps a `std::sync::Mutex` so it is `Arc`-shareable
    /// across the pump and every demod reader; the critical section is
    /// memcpy/insert sized and never awaits. See
    /// [`crate::receiver::fanout::BasebandFanout`] for the position↔slot
    /// mapping and PROTOCOL.md §16.
    fanout: Arc<BasebandFanout>,
    /// Cumulative complex samples pushed by the pump (all slots, per chunk),
    /// for the `[pump] pair_rate` diagnostic. Reset by the log line.
    delivered: AtomicUsize,
    /// Cumulative EP6 UDP sequence gaps detected by the pump. Gaps of 1..=64
    /// packets are zero-filled into every active slot ring so downstream
    /// FFT/decoder timebases stay aligned.
    ep6_dropped_packets: AtomicU64,
    /// Optional VCXO frequency calibration offset in parts-per-million
    /// (loaded from `HL2_FREQ_PPM`, editable at runtime via [`Hl2::set_freq_ppm`]).
    /// Applied to every NCO tune frequency: `f_hw = f_req * (1 + ppm * 1e-6)`.
    freq_ppm: std::sync::Mutex<f64>,
    /// Latest classic status (overload, temperature, …) from the EP6 C0–C4
    /// responses; written by the pump per chunk, read via [`Hl2::status`].
    status: std::sync::Mutex<RadioStatus>,
}

impl Shared {
    async fn send_packet(&self, bytes: &[u8]) -> std::io::Result<usize> {
        let dst = SocketAddr::new(self.hl2_peer, HL2_PORT);
        self.socket.send_to(bytes, dst).await
    }
}

/// A clonable control handle for one HL2 device.
#[derive(Debug, Clone)]
pub struct Hl2 {
    inner: Arc<Shared>,
}

impl Hl2 {
    /// Create a new controller on an *already-bound* shared socket and send
    /// the Metis start+wideband command. Returns controller, event receiver,
    /// and start info. The receive task is spawned and runs to completion.
    pub async fn start(
        hl2_addr: IpAddr,
    ) -> Result<
        (Self, mpsc::UnboundedReceiver<Hl2Event>, StartInfo),
        Box<dyn std::error::Error + Send + Sync>,
    > {
        // Historical default: 192 kSps per receiver.
        Self::start_with_speed(hl2_addr, 192_000).await
    }

    /// Create a controller for `hl2_addr` and run a receive pump that emits
    /// [`Hl2Event`]s over an mpsc. `c1_speed_hz` is the *per-receiver* DDC
    /// rate (kHz) requested from the hardware — one of 48/96/192/384 (the
    /// standard openHPSDR DDC options). Use this to pair the C1 bit with the
    /// matching `source_rate_hz` you pass to a downstream
    /// [`crate::receiver::VirtualReceiver`]; the radio delivers the option
    /// rate per receiver, so the downstream decimator must see it too.
    ///
    /// A rate the radio's gateware lacks is replaced by the nearest it has;
    /// [`StartInfo::speed_hz`] is the one in use.
    pub async fn start_with_speed(
        hl2_addr: IpAddr,
        c1_speed_hz: u32,
    ) -> Result<
        (Self, mpsc::UnboundedReceiver<Hl2Event>, StartInfo),
        Box<dyn std::error::Error + Send + Sync>,
    > {
        let socket = UdpSocket::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0))
            .await
            .map_err(|e| e.to_string())?;
        let local_port = socket.local_addr().map_err(|e| e.to_string())?.port();
        // Best effort: a smaller buffer still works, it just drops sooner.
        let sock = socket2::SockRef::from(&socket);
        let _ = sock.set_recv_buffer_size(RECV_BUFFER_BYTES);
        if std::env::var("HL2_DEBUG").is_ok() {
            eprintln!("[DBG] UDP receive buffer: {:?}", sock.recv_buffer_size());
        }
        let socket = Arc::new(socket);

        // Fetch the device's real receiver count via a directed discovery
        // before we start streaming. While in "waiting" the HL2 answers this
        // with its capability (rx_count in `DiscoveryInfo`). If the radio
        // doesn't respond (e.g. we were passed a stale IP and nothing is
        // listening, or it's already locked into sending for a different
        // host) we fall back to the hardware default of 4 — the HL2 always
        // has 4 NCO slots available for use, so the tune API keeps working,
        // and the fan-out map grows as we tune.
        let discovered = discover_single(hl2_addr).await;
        let rx_count: u8 = discovered
            .as_ref()
            .map(|(_, info)| info.rx_count.min(MAX_RX))
            .unwrap_or(4);
        let speeds_hz = discovered
            .as_ref()
            .map_or(ALL_SPEEDS_HZ, |(_, info)| info.supported_speeds_hz());
        let mut speed_hz = hz_for_speed_bits(speed_bits_for_khz(c1_speed_hz / 1000));
        if !speeds_hz.contains(&speed_hz) {
            let used = pick_speed_hz(speeds_hz, speed_hz);
            eprintln!(
                "[hl2] this gateware has no {} kHz mode; using {} kHz",
                speed_hz / 1000,
                used / 1000
            );
            speed_hz = used;
        }
        if std::env::var("HL2_DEBUG").is_ok() {
            eprintln!(
                "[DBG] rx_count={rx_count} (from discovery: {})",
                discovered.is_some()
            );
        }

        let freq_ppm: f64 = std::env::var("HL2_FREQ_PPM")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && v.abs() <= 500.0)
            .unwrap_or(0.0);
        let session = Session::new(speed_bits_for_khz(speed_hz / 1000), 0u8);
        let shared = Arc::new(Shared {
            socket: socket.clone(),
            hl2_peer: hl2_addr,
            local_port,
            started: Mutex::new(false),
            rx_count: Mutex::new(0),
            speeds_hz,
            write_lock: Mutex::new(()),
            session: Mutex::new(session),
            lna_gain_db: Mutex::new(DEFAULT_LNA_GAIN_DB),
            fanout: Arc::new(BasebandFanout::new()),
            delivered: AtomicUsize::new(0),
            ep6_dropped_packets: AtomicU64::new(0),
            freq_ppm: std::sync::Mutex::new(freq_ppm),
            status: std::sync::Mutex::new(RadioStatus::default()),
        });

        let self_ = Self {
            inner: shared.clone(),
        };

        // Phase 1 — pre-START: force the device into a clean "waiting" state
        // and drain any in-flight wideband/C&C frames still being sent from a
        // previous session. Without this, the first frames we see after START
        // may be old-session leftovers (typically all-zero wideband buffers)
        // and the handshake falsely fails.
        if std::env::var("HL2_DEBUG").is_ok() {
            eprintln!("[DBG] sending STOP + drain to reset device state");
        }
        let stop = {
            let mut s = self_.inner.session.lock().await;
            s.stop_frame()
        };
        let _ = self_.inner.send_packet(&stop).await;
        let drain_deadline = time::Instant::now() + time::Duration::from_secs(3);
        let mut last_frame_at = time::Instant::now() - time::Duration::from_millis(300);
        let mut drained = 0u32;
        while time::Instant::now() < drain_deadline {
            let mut buf = [0u8; 2048];
            match time::timeout(time::Duration::from_millis(300), {
                let s = self_.inner.socket.clone();
                async move { s.recv_from(&mut buf).await }
            })
            .await
            {
                Ok(Ok((len, _src))) => {
                    drained += 1;
                    if std::env::var("HL2_DEBUG").is_ok() {
                        eprintln!(
                            "[DBG] drain[{}] len={} zeros={} first8={:02x?}",
                            drained,
                            len,
                            buf[..len].iter().all(|b| *b == 0),
                            &buf[..8.min(len)],
                        );
                    }
                    last_frame_at = time::Instant::now();
                }
                Ok(Err(e)) => return Err(e.to_string().into()),
                Err(_) => {
                    // 300 ms of silence → device is idle. Stop draining.
                    if last_frame_at.elapsed() >= time::Duration::from_millis(300) {
                        break;
                    }
                }
            }
        }
        if std::env::var("HL2_DEBUG").is_ok() {
            eprintln!("[DBG] drain complete, {} frames discarded", drained);
        }

        // Phase 2 — send the START command. The HL2 answers with 1032-byte
        // frames immediately. Depending on device state (fresh boot vs.
        // recently-reset via watchdog), the first frame(s) may be all-zero
        // wideband buffers or valid C&C status frames. In every case a
        // 1032-byte datagram from `hl2_peer:1024` is the ACK — the device is
        // streaming. We accept it after seeing at least one non-zero frame or
        // after collecting 5+ frames (device can take a few frames to produce
        // non-zero output after a watchdog reset). The pump task will handle
        // the rest of the stream.
        let pkt = {
            let mut s = self_.inner.session.lock().await;
            s.start_frame()
        };
        if std::env::var("HL2_DEBUG").is_ok() {
            let dst = SocketAddr::new(self_.inner.hl2_peer, HL2_PORT);
            eprintln!(
                "[DBG] sending START frame len={} to={} pkt={:02x?}",
                pkt.len(),
                dst,
                &pkt[..8],
            );
        }
        self_
            .inner
            .send_packet(&pkt)
            .await
            .map_err(|e| e.to_string())?;

        // Await the first acknowledgement datagram from `hl2_peer`. After
        // START the device emits either a C&C status frame (non-zero `EF FE`
        // header) or wideband frames (1032 B, possibly all-zero while the ADC
        // is settling). Either one is the ACK that the device is in "sending"
        // mode.
        let deadline = time::Instant::now() + time::Duration::from_secs(3);
        let mut got_ack = false;
        let mut frame_count: u32 = 0;
        while !got_ack && time::Instant::now() < deadline {
            let remain = deadline.saturating_duration_since(time::Instant::now());
            let mut buf = [0u8; DATA_PACKET_SIZE + 64];
            let (len, _src) = match time::timeout(remain, {
                let s = self_.inner.socket.clone();
                async move { s.recv_from(&mut buf).await }
            })
            .await
            {
                Ok(Ok(v)) => v,
                Ok(Err(e)) => return Err(e.to_string().into()),
                Err(_) => break,
            };
            frame_count += 1;
            let all_zero = len > 0 && buf[..len].iter().all(|b| *b == 0);
            if std::env::var("HL2_DEBUG").is_ok() {
                eprintln!(
                    "[DBG] post-start frame[{}] len={} zeros={} first8={:02x?}",
                    frame_count,
                    len,
                    all_zero,
                    &buf[..8.min(len)],
                );
            }
            // Any datagram from the device = it responded to START.
            got_ack = true;
            // Drain a few more frames so the socket buffer isn't full by the
            // time the pump task starts (avoids a burst of stale data).
            let drain_n = 4u32.min(frame_count / 2 + 1);
            for _ in 0..drain_n {
                let mut b2 = [0u8; 2048];
                let _ = time::timeout(time::Duration::from_millis(50), {
                    let s = self_.inner.socket.clone();
                    async move { s.recv_from(&mut b2).await }
                })
                .await;
            }
        }
        if !got_ack {
            return Err("timeout: no reply after START".into());
        }

        // rx_count / sample_16bit aren't recoverable from the C&C status burst
        // in this path; use the HL2 defaults (4 RX slots, 16-bit). Refine
        // later via a read of the sample-depth register if needed.
        // Fold what we learned from discovery into the stub `DiscoveryInfo`
        // (the fields the C&C burst does not let us recover). When we did not
        // get a discovery reply, keep the HL2 defaults (4 RX slots, 16-bit).
        let (info_rx_count, info_sample_16bit) = match discovered.as_ref() {
            Some((_, info)) => (rx_count, info.sample_16bit),
            None => (4, true),
        };
        let info = DiscoveryInfo {
            mac: [0u8; 6],
            gateware_major: 0,
            gateware_minor: 0,
            board_id: BOARD_ID_HL2,
            rx_count: info_rx_count,
            is_sending: true,
            sample_16bit: info_sample_16bit,
            ip: [0, 0, 0, 0],
        };

        *self_.inner.started.lock().await = true;
        *self_.inner.rx_count.lock().await = info.rx_count;

        // Program the RX LNA so the board amplifies weak signals from the
        // moment we start listening (e.g. the `ssb` ALSA path). The default is
        // `DEFAULT_LNA_GAIN_DB`; clients can change it later via `set_lna_gain`.
        let lna = {
            let g = self_.inner.lna_gain_db.lock().await;
            *g
        };
        let lna_pkt = {
            let mut s = self_.inner.session.lock().await;
            s.lna_frame(lna, 1)
        };
        self_
            .inner
            .send_packet(&lna_pkt)
            .await
            .map_err(|e| e.to_string())?;
        if std::env::var("HL2_DEBUG").is_ok() {
            eprintln!("[DBG] LNA gain set to {lna:+} dB at start");
        }

        let start_info = StartInfo {
            sample_format: if info.sample_16bit {
                SampleFormat::Sample16
            } else {
                SampleFormat::Sample12
            },
            rx_count: info.rx_count as usize,
            local_port,
            speed_hz,
            gateware: discovered
                .as_ref()
                .map(|(_, d)| (d.gateware_major, d.gateware_minor)),
        };

        // Spawn the receive + keep-alive loop.
        let (tx, rx) = mpsc::unbounded_channel::<Hl2Event>();
        let pump = self_.clone();
        tokio::spawn(async move { run_loop(pump, tx).await });

        Ok((self_, rx, start_info))
    }

    /// Send the Metis stop command.
    pub async fn stop(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let pkt = {
            let mut s = self.inner.session.lock().await;
            s.stop_frame()
        };
        self.inner
            .send_packet(&pkt)
            .await
            .map_err(|e| e.to_string())?;
        *self.inner.started.lock().await = false;
        Ok(())
    }

    /// Tune the NCO for a receiver slot.
    ///
    /// * **A new slot** is registered active: the fan-out gains a ring for it
    ///   and the next EP6 record starts carrying its I/Q pair. This is the
    ///   "add receiver" step (exactly what the reference tracks as the
    ///   active-receiver list).
    /// * **A repeated tune of an already-active slot** re-tunes the NCO in
    ///   place; the interleaved count is unchanged and no new ring is created.
    /// * **Passing `freq_hz == 0`** unregisters the slot (idempotent). This is
    ///   the "remove receiver" step and shrinks `N` so the gateware stops
    ///   interleaving that position.
    ///
    /// The active-slot set is the source of truth for the de-interleaver,
    /// the C4[6:3] receiver-count field, and which rings exist. The tune frame
    /// already embeds the prospective count in C4 for this commit; the
    /// keep-alive keeps reasserting it on every tick (so the count and the
    /// rate stay stable between tunes).
    pub async fn tune(
        &self,
        slot: u8,
        freq_hz: u32,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        // The gateware streams RX1..RXN contiguously, so a slot beyond the
        // board's DDC count can never be streamed (nor has it an NCO
        // register, past RX12).
        let max_slot = match *self.inner.rx_count.lock().await {
            0 => MAX_RX,
            n => n.min(MAX_RX),
        };
        if slot == 0 || slot > max_slot {
            return Err(format!("RX slot {slot} out of range 1..={max_slot}").into());
        }
        let _guard = self.inner.write_lock.lock().await;
        let closing = freq_hz == 0;
        if closing {
            self.inner.fanout.unregister_slot(slot);
            // Keep slot 1 as the anchor receiver when the consumed set
            // empties (N = 1 either way; this keeps `baseband_ring(1)` live).
            if self.inner.fanout.active_count() == 0 {
                self.inner.fanout.register_slot(RX1_ADDR);
            }
        } else {
            self.inner.fanout.register_slot(slot);
        }
        if std::env::var("HL2_DEBUG").is_ok() && closing {
            eprintln!(
                "[DBG] closing RX{slot}: active={:?} (note: gateware NCO for this slot is not reset — \
                 re-tune to 0 or restart to fully retire it on the radio side)",
                self.inner.fanout.slots()
            );
        }
        // The *prospective* stream width (after this tune commits) so the
        // baseline chunk's C4 receiver-count field matches what the gateware
        // will stream once this tune lands: N = highest consumed slot.
        let n_recv = self.inner.fanout.stream_width() as u8;
        let hw_freq_hz = if freq_hz == 0 {
            0
        } else {
            let ppm = *self.inner.freq_ppm.lock().unwrap();
            ((freq_hz as f64) * (1.0 + ppm * 1e-6)).round().max(1.0) as u32
        };
        let pkt = {
            let mut s = self.inner.session.lock().await;
            s.tune_frame(slot, hw_freq_hz, n_recv)
        };
        if std::env::var("HL2_DEBUG").is_ok() {
            // C0 now lives in the *second* chunk (the register-write chunk).
            let c0 = pkt[8 + crate::protocol::CHUNK_SIZE + 3];
            eprintln!(
                "[DBG] tune RX{slot} (close={closing}): freq={freq_hz} C0=0x{c0:02x} n_recv={n_recv} active={:?} (CONFIG_BOTH baseline)",
                self.inner.fanout.slots()
            );
        }
        self.inner
            .send_packet(&pkt)
            .await
            .map_err(|e| e.to_string())?;
        // Give the hardware a few ms to emit its ACK before another client's
        // write could starve the classic EP6 response.
        time::sleep(time::Duration::from_millis(5)).await;
        Ok(())
    }

    /// The currently active receiver slots, in ascending slot order. This is
    /// the set that will be interleaved in the EP6 baseband stream (one I/Q
    /// pair per slot, in this order, in every record). Tuning a slot adds it;
    /// `tune(slot, 0)` removes it. The pump de-interleaves against this exact
    /// set per frame.
    pub fn active_slots(&self) -> Vec<u8> {
        self.inner.fanout.slots()
    }

    /// Whether `slot` is currently *active* — i.e. registered in the fan-out
    /// and owning a dedicated [`BasebandRing`]. Slot 1 is seeded active at
    /// construction; a later `tune(slot, f≠0)` activates other slots;
    /// `tune(slot, 0)` deactivates.
    ///
    /// Callers that consume a slot's baseband stream (`VirtualReceiver`
    /// demods, spectrum taps, mode decoders) typically bind to the slot's
    /// ring at spawn time; `baseband_ring(slot)` resolves to that dedicated
    /// ring **only if the slot is active** (otherwise it falls back to the
    /// position-0 ring, which is still the RX1 anchor). Comparing ring
    /// handles to detect this is fragile — apps should ask the library
    /// directly:
    ///
    /// ```text
    /// let ring = hl2.baseband_ring(slot);
    /// let active = hl2.is_slot_active(slot);
    /// // ... if a running consumer must be re-bound when `active`
    /// // transitions from `false` to `true`, the app knows to rebuild it.
    /// ```
    pub fn is_slot_active(&self, slot: u8) -> bool {
        self.inner.fanout.ring_for_slot(slot).is_some()
    }

    /// The EP6 stream width N (the value in C4[6:3] + 1 and what the
    /// de-interleaver partitions the EP6 payload into): the highest active
    /// slot, since the gateware streams RX1..RXN contiguously. Always ≥ 1.
    pub fn rx_count_active(&self) -> usize {
        self.inner.fanout.stream_width()
    }

    /// Set the RX low-noise-amplifier gain.
    ///
    /// `gain_db` is the AD9866 LNA gain in dB (register range −12…+48 dB; the
    /// 6-bit "Set" field passed straight to the part). Clamped to that range.
    /// This is what the `hl2 ssb` ALSA path relies on to amplify a weak
    /// signal; the board otherwise sits at its power-on default.
    pub async fn set_lna_gain(
        &self,
        gain_db: i8,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let clamped = gain_db.clamp(-12, 48);
        let _guard = self.inner.write_lock.lock().await;
        let n_recv = self.inner.fanout.stream_width() as u8;
        let pkt = {
            let mut s = self.inner.session.lock().await;
            s.lna_frame(clamped, n_recv)
        };
        self.inner
            .send_packet(&pkt)
            .await
            .map_err(|e| e.to_string())?;
        *self.inner.lna_gain_db.lock().await = clamped;
        // Give the hardware a few ms to emit its ACK before another client's
        // write could starve the classic EP6 response.
        time::sleep(time::Duration::from_millis(5)).await;
        Ok(())
    }

    /// The RX LNA gain (dB) currently programmed on the board.
    pub async fn lna_gain(&self) -> i8 {
        *self.inner.lna_gain_db.lock().await
    }

    /// Set the RX open-collector filter relay mask.
    ///
    /// `oc_bits` is an LSB-first 7-bit mask: bit **0** = relay/checkbox **1**,
    /// bit **6** = relay/checkbox **7**. This is re-asserted in the C2 byte of
    /// *every* subsequent keep-alive (wire position C2[7:1]) so the HL2-driven
    /// companion filter board (e.g. MRF101) holds the selected band. See
    /// PROTOCOL.md §11.4 (the reference re-asserts the mask the same way).
    ///
    /// `0x00` = all relays off (board factory default). Bit 7 and above are
    /// ignored. This takes effect on the *next* keep-alive tick (≤ 40 ms), so
    /// there is no blocking round-trip and no register ACK to await.
    pub async fn set_oc_bits(&self, oc_bits: u8) {
        let mut s = self.inner.session.lock().await;
        s.set_oc_bits(oc_bits & crate::protocol::OC_MASK_RX);
    }

    /// The RX open-collector filter relay mask currently held, LSB-first
    /// (bit 0 = relay/checkbox 1 … bit 6 = relay/checkbox 7).
    pub async fn oc_bits(&self) -> u8 {
        self.inner.session.lock().await.oc_bits() & crate::protocol::OC_MASK_RX
    }

    /// The per-receiver DDC rates (Hz, ascending) this radio can run at.
    pub fn supported_speeds_hz(&self) -> &'static [u32] {
        self.inner.speeds_hz
    }

    /// Set the per-receiver DDC rate (C1 SPEED) at runtime; `c1_speed_hz` is
    /// snapped to the nearest legal option, and refused if the gateware lacks
    /// it ([`Self::supported_speeds_hz`]). Every keepalive / C&C frame
    /// carries the C1 bits (`build_baseline_chunk`), so the radio switches on
    /// the next ~40 ms tick without a Stop/Start. Receivers bound to the old
    /// rate must follow (`VirtualReceiver::set_source_rate`).
    pub async fn set_speed(
        &self,
        c1_speed_hz: u32,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let bits = speed_bits_for_khz(c1_speed_hz / 1000);
        let hz = hz_for_speed_bits(bits);
        if !self.inner.speeds_hz.contains(&hz) {
            return Err(format!("this radio's gateware has no {} kHz mode", hz / 1000).into());
        }
        self.inner.session.lock().await.set_c1_speed(bits);
        Ok(())
    }

    /// Latest radio status (ADC overload, temperature, …) from the classic
    /// EP6 responses. Defaults until the first frames arrive.
    pub fn status(&self) -> RadioStatus {
        *self.inner.status.lock().unwrap()
    }

    /// Cumulative EP6 UDP sequence gaps detected by the pump since start.
    pub fn ep6_dropped_packets(&self) -> u64 {
        self.inner.ep6_dropped_packets.load(Ordering::Relaxed)
    }

    /// Current VCXO frequency calibration offset (parts per million).
    pub fn freq_ppm(&self) -> f64 {
        *self.inner.freq_ppm.lock().unwrap()
    }

    /// Update the VCXO frequency calibration offset (parts per million,
    /// clamped to ±500 ppm). Takes effect on subsequent [`Hl2::tune`] calls.
    pub fn set_freq_ppm(&self, ppm: f64) {
        if ppm.is_finite() {
            *self.inner.freq_ppm.lock().unwrap() = ppm.clamp(-500.0, 500.0);
        }
    }

    /// The local port the hardware streams wideband data to.
    pub fn local_port(&self) -> u16 {
        self.inner.local_port
    }

    /// The target HL2 address.
    pub fn hl2_addr(&self) -> IpAddr {
        self.inner.hl2_peer
    }

    pub async fn is_started(&self) -> bool {
        *self.inner.started.lock().await
    }

    pub async fn rx_count(&self) -> u8 {
        *self.inner.rx_count.lock().await
    }

    /// A clone of the [`Arc<Mutex<BasebandRing>>`] for the shared EP6
    /// baseband fan-out ring for **one specific receiver slot**.
    ///
    /// The pump is the sole writer for every slot's ring; any number of
    /// `VirtualReceiver`s (one per audio sink) can clone the handle for the
    /// slot they demodulate and peek it from their own thread/task. Hold the
    /// lock only long enough to `push`/`peek` (a memcpy); never `await` under
    /// it.
    ///
    /// Resolution: if `slot` is active (tuned) we return its dedicated ring.
    /// Otherwise we fall back to the position-0 (slot 1) ring so the call
    /// never returns a `None` and the legacy RX1-only call sites keep working
    /// unchanged (`baseband_ring()` == `baseband_ring(1)`).
    ///
    /// For the SSB CLI / `hl2-api` audio sinks:
    /// `let ring = hl2.baseband_ring(2);` for RX2.
    pub fn baseband_ring(
        &self,
        slot: u8,
    ) -> Arc<std::sync::Mutex<crate::receiver::baseband_ring::BasebandRing>> {
        self.inner
            .fanout
            .ring_for_slot(slot)
            .or_else(|| self.inner.fanout.rings_in_order().into_iter().next())
            .expect("fan-out always has ≥1 ring (slot 1 is seeded at start)")
    }

    /// Backward-compatible no-arg form of [`Self::baseband_ring`]: the RX1
    /// slot's ring (position 0). Existing call sites that were written for the
    /// single-receiver design keep compiling unchanged.
    pub fn baseband_ring_slot1(
        &self,
    ) -> Arc<std::sync::Mutex<crate::receiver::baseband_ring::BasebandRing>> {
        self.baseband_ring(RX1_ADDR)
    }

    /// Atomic handle to the pump's cumulative RX1 delivered counter (for
    /// external `[pump] pair_rate`-style diagnostics). The pump resets it to
    /// `0` each second when `HL2_DEBUG` is set; when not, it monotonically
    /// increases since `start_with_speed`.
    pub fn baseband_delivered(&self) -> &AtomicUsize {
        &self.inner.delivered
    }
}

/// Discover HL2 devices on the local network.
pub async fn discover() -> Vec<(SocketAddr, DiscoveryInfo)> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").unwrap();
    socket.set_broadcast(true).unwrap();

    let request = discovery_request();
    let _ = socket.send_to(
        &request,
        SocketAddr::new(IpAddr::V4(Ipv4Addr::BROADCAST), HL2_PORT),
    );

    let local_addr = socket.local_addr().unwrap();
    drop(socket);

    let receive_socket = UdpSocket::bind(local_addr).await.unwrap();
    let mut results = Vec::new();
    let mut buf = [0u8; DISCOVERY_RESPONSE_SIZE];

    time::timeout(time::Duration::from_secs(3), async {
        loop {
            let (len, src) = match time::timeout(time::Duration::from_millis(500), {
                async { receive_socket.recv_from(&mut buf).await }
            })
            .await
            {
                Ok(Ok((len, src))) => (len, src),
                Ok(Err(_)) => continue,
                Err(_) => break,
            };
            if len >= DISCOVERY_RESPONSE_SIZE {
                if let Some(info) = parse_discovery_response(&buf[..].try_into().unwrap()) {
                    if !results.iter().any(|(s, _)| *s == src) {
                        results.push((src, info));
                    }
                }
            }
        }
    })
    .await
    .ok();

    results
}

/// Discover a single HL2 by directed packet, asking up to three times: the
/// receiver count and supported rates come from the reply, so one lost
/// datagram should not cost them.
pub async fn discover_single(hl2_addr: IpAddr) -> Option<(SocketAddr, DiscoveryInfo)> {
    let socket = UdpSocket::bind("0.0.0.0:0").await.unwrap();
    let request = discovery_request();
    let mut buf = [0u8; DISCOVERY_RESPONSE_SIZE];
    for _ in 0..3 {
        let _ = socket
            .send_to(&request, SocketAddr::new(hl2_addr, HL2_PORT))
            .await;
        let reply = time::timeout(time::Duration::from_secs(1), socket.recv_from(&mut buf)).await;
        if let Ok(Ok((len, src))) = reply {
            if len >= DISCOVERY_RESPONSE_SIZE {
                if let Some(info) = parse_discovery_response(&buf) {
                    return Some((src, info));
                }
            }
        }
    }
    None
}

/// The receive + keep-alive loop. Runs until the event channel closes (the
/// consumer dropped the receiver, e.g. `hl2-api` aborted the spectrum task on
/// Stop), or the socket errors.
///
/// For every decoded EP6 baseband chunk the pump de-interleaves the payload
/// against the **current active-slot set** (from the [`BasebandFanout`]) and
/// pushes each receiver's stream into that receiver's dedicated
/// [`crate::receiver::baseband_ring::BasebandRing`]. The cumulative
/// `delivered` counter tracks all slots combined. A 1 Hz diagnostic
/// (`HL2_DEBUG`) prints the total pair rate.
/// `HL2_DEBUG` diagnostic for the EP6 C0–C4 status stream: per RADDR, how
/// many responses arrived in the last second and which data bits changed
/// (`or ^ and` of every word seen). Used to locate status bits on real
/// hardware, e.g. which bit tracks ADC clipping.
#[derive(Default)]
struct StatusDiag {
    /// Indexed by classic RADDR (0..16); slot 16 counts ACK=1 replies.
    count: [u32; 17],
    or: [u32; 17],
    and: [u32; 17],
    c0_or: u8,
}

impl StatusDiag {
    fn record(&mut self, cmd: &crate::protocol::command::CommandData) {
        let i = if cmd.header.ack {
            16
        } else {
            (cmd.header.raddr & 0x0F) as usize
        };
        if self.count[i] == 0 {
            self.and[i] = u32::MAX;
        }
        self.count[i] += 1;
        self.or[i] |= cmd.data;
        self.and[i] &= cmd.data;
        self.c0_or |=
            (cmd.header.raddr << 3) | ((cmd.header.cw_dot as u8) << 2) | cmd.header.ptt as u8;
    }

    fn report_and_reset(&mut self) {
        let mut line = String::from("[pump] status");
        for i in 0..17 {
            if self.count[i] == 0 {
                continue;
            }
            let name = if i == 16 {
                "ack".to_string()
            } else {
                format!("r{i:x}")
            };
            line.push_str(&format!(
                " {name}:n={} and=0x{:08x} toggled=0x{:08x}",
                self.count[i],
                self.and[i],
                self.or[i] ^ self.and[i],
            ));
        }
        line.push_str(&format!(" c0_or=0x{:02x}", self.c0_or));
        eprintln!("{line}");
        *self = Self::default();
    }
}

async fn run_loop(hl2: Hl2, tx: mpsc::UnboundedSender<Hl2Event>) {
    let socket = hl2.inner.socket.clone();
    let mut assembler = BlockAssembler::new();
    let mut keepalive = time::interval(time::Duration::from_millis(KEEPALIVE_INTERVAL_MS));
    keepalive.set_missed_tick_behavior(time::MissedTickBehavior::Delay);

    let mut buf = [0u8; DATA_PACKET_SIZE];
    // Reused across frames so the steady-state parse loop never reallocates.
    let mut iq: Vec<i16> = Vec::new();
    let mut baseband: Vec<BasebandChunk> = Vec::new();
    let dbg = std::env::var("HL2_DEBUG").is_ok();
    let mut rate_start = time::Instant::now();
    let mut status_diag = StatusDiag::default();
    let delivered = &hl2.inner.delivered;
    let ep6_dropped = &hl2.inner.ep6_dropped_packets;
    let fanout = &hl2.inner.fanout;
    let peer = SocketAddr::new(hl2.inner.hl2_peer, HL2_PORT);
    let mut last_ep6_seq: Option<u32> = None;
    let mut last_drop_log: Option<time::Instant> = None;

    // Link supervision. A UDP socket surfaces ICMP errors from earlier sends
    // (e.g. `ECONNREFUSED` while the HL2 reboots) on a later `recv_from`; those
    // are transient and must not end the pump. If the radio goes quiet while
    // we are started (power cycle, watchdog reset to "waiting"), re-send
    // START once a second; the keep-alive's register refresh then restores
    // the NCOs and LNA.
    let mut last_rx = time::Instant::now();
    let mut last_restart = time::Instant::now();
    let mut link_lost = false;
    let mut last_err_log: Option<time::Instant> = None;

    'pump: loop {
        tokio::select! {
            biased;

            // Exit as soon as the event receiver is dropped — the `tx.send(..)`
            // `is_err()` checks below cover the *next* branch that fires, but a
            // `select!` without this arm never woken by a closed channel keeps
            // the loop (and its keep-alive ticks) alive for the life of the
            // runtime. Without this, the pump outlives the spectrum pipeline
            // that Stop/Start aborts, and a stale keep-alive with the old
            // session's `oc_bits` races the new pump's keep-alives (filter
            // relays chattering).
            _ = tx.closed() => break,

            _ = keepalive.tick() => {
                let n_recv = fanout.stream_width() as u8;
                let pkt = {
                    let mut s = hl2.inner.session.lock().await;
                    s.keepalive_frame(n_recv)
                };
                let _ = socket.send_to(&pkt, peer).await;

                let silent = last_rx.elapsed();
                if silent >= LINK_SILENCE && *hl2.inner.started.lock().await {
                    if !link_lost {
                        link_lost = true;
                        eprintln!(
                            "[pump] no data from {peer} for {:.1}s; re-sending START",
                            silent.as_secs_f32()
                        );
                    }
                    if last_restart.elapsed() >= LINK_SILENCE {
                        last_restart = time::Instant::now();
                        let start = hl2.inner.session.lock().await.start_frame();
                        let _ = socket.send_to(&start, peer).await;
                    }
                }

                // 1 Hz delivery-rate diagnostic.
                if dbg {
                    let now = time::Instant::now();
                    let dt = now.duration_since(rate_start).as_secs_f64();
                    if dt >= 1.0 {
                        let n = delivered.swap(0, Ordering::Relaxed);
                        eprintln!(
                            "[pump] pair_rate={:.0}/s (all slots, {} active, {:.1}s)",
                            n as f64 / dt,
                            fanout.stream_width(),
                            dt,
                        );
                        status_diag.report_and_reset();
                        rate_start = now;
                    }
                }
            }

            recv_res = socket.recv_from(&mut buf) => match recv_res {
                Ok((len, src)) => {
                    if len != DATA_PACKET_SIZE || src.ip() != hl2.inner.hl2_peer {
                        continue;
                    }
                    last_rx = time::Instant::now();
                    if link_lost {
                        link_lost = false;
                        eprintln!("[pump] data from {peer} resumed");
                    }
                    // Bind the de-interleave N and the destination rings to
                    // one consistent snapshot so a tune() arriving mid-frame
                    // cannot change the set between parse and push.
                    let (n_recv, rings) = fanout.snapshot();
                    let n = n_recv as u8;
                    // Parse into reused buffers (no per-frame allocation in
                    // steady state). The buffers are shared across events, so
                    // the baseband chunk is `clone`d for the by-value `Hl2Event`;
                    // the ring push is by reference and needs no clone.
                    let Some(parsed) = parse_receive_packet_into(&buf, n, &mut iq, &mut baseband)
                    else {
                        continue;
                    };

                    let mut closed = false;
                    for cmd in [parsed.chunk1_command, parsed.chunk2_command].into_iter().flatten() {
                        if dbg {
                            status_diag.record(&cmd);
                        }
                        if cmd.header.ack {
                            closed |= tx.send(Hl2Event::CmdAck {
                                ack: true,
                                raddr: cmd.header.raddr,
                                ptt: cmd.header.ptt,
                                data: cmd.data,
                            }).is_err();
                        } else {
                            hl2.inner.status.lock().unwrap().apply(&cmd);
                        }
                    }
                    if closed {
                        break;
                    }

                    if !parsed.iq.is_empty() {
                        if let Some(Item::Block(block)) = assembler.feed(&parsed.header, parsed.iq) {
                            if tx.send(Hl2Event::Block(block)).is_err() {
                                break;
                            }
                        }
                    }

                    if !parsed.baseband.is_empty() {
                        let gap = ep6_seq_gap(last_ep6_seq, parsed.header.seq);
                        last_ep6_seq = Some(parsed.header.seq);
                        if gap > 0 {
                            ep6_dropped.fetch_add(u64::from(gap), Ordering::Relaxed);
                            if gap <= 64 {
                                let samples_per_pkt: usize = parsed
                                    .baseband
                                    .iter()
                                    .map(|c| c.per_rx.first().map_or(0, Vec::len))
                                    .sum();
                                let zeros = gap as usize * samples_per_pkt;
                                if zeros > 0 {
                                    for ring in rings.iter().flatten() {
                                        ring.lock()
                                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                                            .push_zeros(zeros);
                                    }
                                }
                            }
                            if dbg
                                && last_drop_log
                                    .is_none_or(|t| t.elapsed() >= time::Duration::from_secs(1))
                            {
                                last_drop_log = Some(time::Instant::now());
                                eprintln!(
                                    "[pump] EP6 seq gap={gap} (total_dropped={})",
                                    ep6_dropped.load(Ordering::Relaxed)
                                );
                            }
                        }
                    }

                    for chunk in parsed.baseband.iter() {
                        // Fan every per_rx stream into its slot's ring.
                        // `per_rx[p]` is wire position p = slot p+1 (the
                        // gateware streams RX1..RXN contiguously); `rings[p]`
                        // is that slot's ring, or `None` if no one consumes it.
                        for (samples, ring) in chunk.per_rx.iter().zip(&rings) {
                            if let Some(ring) = ring {
                                // Keep reception running if a reader poisoned the lock.
                                ring.lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                    .push(samples);
                                delivered.fetch_add(samples.len(), Ordering::Relaxed);
                            }
                        }
                        if tx.send(Hl2Event::Baseband(chunk.clone())).is_err() {
                            break 'pump;
                        }
                    }
                }
                Err(e) => {
                    // Transient on UDP (ICMP-reported refusals, interrupted
                    // calls, buffer pressure). Log at most once a second and
                    // back off briefly so a persistent error cannot spin.
                    if last_err_log.is_none_or(|t| t.elapsed() >= time::Duration::from_secs(1)) {
                        last_err_log = Some(time::Instant::now());
                        eprintln!("[pump] recv error (continuing): {e}");
                    }
                    time::sleep(time::Duration::from_millis(10)).await;
                }
            }
        }
    }
}

/// Compute the number of missing EP6 packets between `prev` and `seq`.
/// Returns `0` on the first packet, consecutive packets (`prev + 1`), or
/// backwards/duplicate reordered packets (`delta == 0` or `delta > 0x7FFF_FFFF`).
fn ep6_seq_gap(prev: Option<u32>, seq: u32) -> u32 {
    let Some(p) = prev else {
        return 0;
    };
    let delta = seq.wrapping_sub(p);
    if delta == 0 || delta > 0x7FFF_FFFF {
        return 0;
    }
    delta - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ep6_seq_gap_handles_normal_wrap_and_drops() {
        assert_eq!(ep6_seq_gap(None, 42), 0);
        assert_eq!(ep6_seq_gap(Some(42), 43), 0);
        assert_eq!(ep6_seq_gap(Some(42), 45), 2);
        // 32-bit wrap-around: u32::MAX -> 0 is consecutive (gap 0), -> 3 is gap 3.
        assert_eq!(ep6_seq_gap(Some(u32::MAX), 0), 0);
        assert_eq!(ep6_seq_gap(Some(u32::MAX), 3), 3);
        // Duplicate or slightly out-of-order past packet is not a forward gap.
        assert_eq!(ep6_seq_gap(Some(100), 100), 0);
        assert_eq!(ep6_seq_gap(Some(100), 99), 0);
    }
}
