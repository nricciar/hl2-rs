//! VARA HF dual-port TCP TNC server (default command `127.0.0.1:8300`, data
//! `127.0.0.1:8301`).
//!
//! Enabled via `HL2_VARA_TNC_ADDR` (`1` → `127.0.0.1:8300` + `:8301`, or an
//! explicit `host:port` where data binds on `port + 1`).
//!
//! Speaks the standard VARA HF `<cr>`-terminated TCP host protocol used by Pat
//! (Winlink), VarAC, BPQ32, and VARA Chat:
//! * `MYCALL` entries automatically arm `VaraDecoder::watch_callsign` across
//!   all running and newly spawned VARA HF receivers.
//! * Decoded on-air `CQ` frames emit `CQFRAME <call> <bw>\r` when `LISTEN` is
//!   `ON` or `CQ`; activity transitions emit `BUSY ON\r` / `BUSY OFF\r`; `CHAT
//!   ON` emits `SN <snr>\r`; `IAMALIVE\r` is sent every 60 s.
//! * Data port (`port + 1`) accepts client connections cleanly so dual-socket
//!   clients complete startup and are ready for TX/ARQ streaming later.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hl2::receiver::{VaraMessage, VaraTncState, fmt_tnc_line};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::broadcast;

/// Default VARA HF TCP command port (data port is `+ 1` = `8301`).
pub const DEFAULT_VARA_TNC_ADDR: &str = "127.0.0.1:8300";

/// Holdoff after the last decoded VARA event before emitting `BUSY OFF`.
const BUSY_HOLDOFF_MS: u64 = 4_000;

/// Periodic VARA heartbeat interval on the command port.
const IAMALIVE_INTERVAL: Duration = Duration::from_secs(60);

struct Inner {
    state: Mutex<VaraTncState>,
    cmd_tx: broadcast::Sender<String>,
    data_tx: broadcast::Sender<Vec<u8>>,
    /// All callsigns ever registered via `MYCALL` (monotonically grows, small).
    watch_calls: Mutex<Vec<String>>,
    /// Bumped whenever `watch_calls` grows so live `VaraDecoder` tasks sync.
    watch_rev: AtomicU64,
    /// Epoch-ms timestamp of the most recent on-air VARA activity (for BUSY).
    last_activity_ms: AtomicU64,
}

/// Cloneable handle shared across `RadioHub` / `Radio` / VARA decode tasks.
#[derive(Clone)]
pub struct VaraTnc {
    inner: Option<Arc<Inner>>,
}

impl std::fmt::Debug for VaraTnc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VaraTnc")
            .field("enabled", &self.inner.is_some())
            .finish()
    }
}

impl Default for VaraTnc {
    fn default() -> Self {
        Self::disabled()
    }
}

impl VaraTnc {
    /// No-op handle used when `HL2_VARA_TNC_ADDR` is not set (or in tests).
    pub fn disabled() -> Self {
        Self { inner: None }
    }

    /// Create an enabled VARA TNC bus (caller spawns [`run_listener`]).
    pub fn new_bus() -> Self {
        let (cmd_tx, _rx) = broadcast::channel(256);
        let (data_tx, _drx) = broadcast::channel(256);
        Self {
            inner: Some(Arc::new(Inner {
                state: Mutex::new(VaraTncState::new()),
                cmd_tx,
                data_tx,
                watch_calls: Mutex::new(Vec::new()),
                watch_rev: AtomicU64::new(0),
                last_activity_ms: AtomicU64::new(0),
            })),
        }
    }

    /// Parse `HL2_VARA_TNC_ADDR` from the environment:
    /// * unset / empty / `"0"` / `"false"` → `None` (disabled)
    /// * `"1"` / `"true"` → `Some(127.0.0.1:8300)`
    /// * valid `SocketAddr` → `Some(addr)` (data port is `addr.port() + 1`)
    pub fn addr_from_env() -> Option<SocketAddr> {
        let raw = std::env::var("HL2_VARA_TNC_ADDR").ok()?;
        parse_vara_tnc_addr(&raw)
    }

    /// Monotonic revision of `MYCALL` watches (0 when disabled or empty).
    pub fn watch_revision(&self) -> u64 {
        self.inner
            .as_ref()
            .map_or(0, |i| i.watch_rev.load(Ordering::Relaxed))
    }

    /// Snapshot of all callsigns registered via `MYCALL`.
    pub fn watched_calls(&self) -> Vec<String> {
        self.inner
            .as_ref()
            .map(|i| i.watch_calls.lock().unwrap().clone())
            .unwrap_or_default()
    }

    /// Feed a decoded on-air [`VaraMessage`] into the TNC state machine,
    /// broadcasting `BUSY ON` and any `CQFRAME` / `SN` notifications to
    /// connected command-port clients.
    pub fn publish_vara(&self, msg: &VaraMessage) {
        let Some(inner) = &self.inner else {
            return;
        };
        inner.last_activity_ms.store(now_ms(), Ordering::Relaxed);
        let mut lines = Vec::new();
        {
            let mut st = inner.state.lock().unwrap();
            if let Some(busy_line) = st.set_busy(true) {
                lines.push(busy_line);
            }
            lines.extend(st.on_vara_message(msg));
        }
        if inner.cmd_tx.receiver_count() > 0 {
            for line in lines {
                let _ = inner.cmd_tx.send(line);
            }
        }
    }

    fn handle_cmd_line(&self, line: &str) -> (Vec<String>, bool) {
        let Some(inner) = &self.inner else {
            return (Vec::new(), false);
        };
        let outcome = inner.state.lock().unwrap().handle_line(line);
        if !outcome.new_watch_calls.is_empty() {
            let mut w = inner.watch_calls.lock().unwrap();
            let mut added = false;
            for c in outcome.new_watch_calls {
                if !w.contains(&c) {
                    w.push(c);
                    added = true;
                }
            }
            if added {
                inner.watch_rev.fetch_add(1, Ordering::Relaxed);
            }
        }
        (outcome.replies, outcome.tx_blocked)
    }

    fn tick_busy_timeout(&self) {
        let Some(inner) = &self.inner else {
            return;
        };
        let last = inner.last_activity_ms.load(Ordering::Relaxed);
        if last == 0 || now_ms().saturating_sub(last) < BUSY_HOLDOFF_MS {
            return;
        }
        let line = inner.state.lock().unwrap().set_busy(false);
        if let Some(l) = line {
            if inner.cmd_tx.receiver_count() > 0 {
                let _ = inner.cmd_tx.send(l);
            }
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn parse_vara_tnc_addr(raw: &str) -> Option<SocketAddr> {
    let s = raw.trim();
    if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("false") {
        return None;
    }
    if s == "1" || s.eq_ignore_ascii_case("true") {
        return DEFAULT_VARA_TNC_ADDR.parse().ok();
    }
    match s.parse::<SocketAddr>() {
        Ok(addr) => Some(addr),
        Err(e) => {
            eprintln!("[VARA-TNC] invalid HL2_VARA_TNC_ADDR={s:?}: {e}");
            None
        }
    }
}

/// Bind the VARA TCP command port (`cmd_addr`) and data port (`port + 1`) and
/// serve clients forever.
pub async fn run_listener(cmd_addr: SocketAddr, tnc: VaraTnc) {
    let Some(data_port) = cmd_addr.port().checked_add(1) else {
        eprintln!(
            "[VARA-TNC] command port {} cannot allocate data port +1",
            cmd_addr.port()
        );
        return;
    };
    let data_addr = SocketAddr::new(cmd_addr.ip(), data_port);

    let cmd_listener = match TcpListener::bind(cmd_addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[VARA-TNC] failed to bind command port {cmd_addr}: {e}");
            return;
        }
    };
    let data_listener = match TcpListener::bind(data_addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[VARA-TNC] failed to bind data port {data_addr}: {e}");
            return;
        }
    };
    eprintln!("[VARA-TNC] TCP TNC listening on cmd={cmd_addr} data={data_addr} (RX-only)");
    run_accept_loops(cmd_listener, data_listener, tnc).await;
}

async fn run_accept_loops(cmd_listener: TcpListener, data_listener: TcpListener, tnc: VaraTnc) {
    // Periodic BUSY OFF holdoff checker (1 s cadence).
    let tnc_busy = tnc.clone();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(1));
        loop {
            tick.tick().await;
            tnc_busy.tick_busy_timeout();
        }
    });

    let tnc_data = tnc.clone();
    tokio::spawn(async move {
        loop {
            match data_listener.accept().await {
                Ok((stream, peer)) => {
                    let _ = stream.set_nodelay(true);
                    if std::env::var("HL2_DEBUG").is_ok() {
                        eprintln!("[VARA-TNC] data client connected: {peer}");
                    }
                    let t = tnc_data.clone();
                    tokio::spawn(async move {
                        handle_data_client(stream, peer, t).await;
                        if std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[VARA-TNC] data client disconnected: {peer}");
                        }
                    });
                }
                Err(e) => {
                    eprintln!("[VARA-TNC] data accept error: {e}");
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
            }
        }
    });

    loop {
        match cmd_listener.accept().await {
            Ok((stream, peer)) => {
                let _ = stream.set_nodelay(true);
                if std::env::var("HL2_DEBUG").is_ok() {
                    eprintln!("[VARA-TNC] cmd client connected: {peer}");
                }
                let t = tnc.clone();
                tokio::spawn(async move {
                    handle_cmd_client(stream, peer, t).await;
                    if std::env::var("HL2_DEBUG").is_ok() {
                        eprintln!("[VARA-TNC] cmd client disconnected: {peer}");
                    }
                });
            }
            Err(e) => {
                eprintln!("[VARA-TNC] cmd accept error: {e}");
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        }
    }
}

async fn handle_cmd_client(mut stream: TcpStream, peer: SocketAddr, tnc: VaraTnc) {
    let Some(inner) = &tnc.inner else {
        return;
    };
    let mut rx = inner.cmd_tx.subscribe();
    let mut heartbeat = tokio::time::interval(IAMALIVE_INTERVAL);
    // Don't fire immediately on connect; first heartbeat after 60 s.
    heartbeat.tick().await;

    let mut read_buf = [0u8; 1024];
    let mut line_buf: Vec<u8> = Vec::with_capacity(256);

    loop {
        tokio::select! {
            _ = heartbeat.tick() => {
                if stream.write_all(fmt_tnc_line("IAMALIVE").as_bytes()).await.is_err() {
                    break;
                }
            }
            res = rx.recv() => {
                match res {
                    Ok(line) => {
                        if stream.write_all(line.as_bytes()).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {}
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            res = stream.read(&mut read_buf) => {
                match res {
                    Ok(0) => break,
                    Ok(n) => {
                        for &b in &read_buf[..n] {
                            if b == b'\r' || b == b'\n' {
                                if !line_buf.is_empty() {
                                    let line = String::from_utf8_lossy(&line_buf).to_string();
                                    line_buf.clear();
                                    let (replies, tx_blocked) = tnc.handle_cmd_line(&line);
                                    if std::env::var("HL2_DEBUG").is_ok() {
                                        eprintln!(
                                            "[VARA-TNC] {peer} < {line:?} -> {replies:?}{}",
                                            if tx_blocked { " (RX-only)" } else { "" }
                                        );
                                    }
                                    for r in replies {
                                        if stream.write_all(r.as_bytes()).await.is_err() {
                                            return;
                                        }
                                    }
                                }
                            } else if line_buf.len() < 512 {
                                line_buf.push(b);
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
        }
    }
}

async fn handle_data_client(mut stream: TcpStream, peer: SocketAddr, tnc: VaraTnc) {
    let Some(inner) = &tnc.inner else {
        return;
    };
    let mut rx = inner.data_tx.subscribe();
    let mut read_buf = [0u8; 2048];

    loop {
        tokio::select! {
            res = rx.recv() => {
                match res {
                    Ok(bytes) => {
                        if stream.write_all(&bytes).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {}
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            res = stream.read(&mut read_buf) => {
                match res {
                    Ok(0) => break,
                    Ok(n) => {
                        if std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[VARA-TNC] {peer} data TX ({n} B) dropped (RX-only)");
                        }
                    }
                    Err(_) => break,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hl2::receiver::VaraEvent;
    use hl2::receiver::vara::call::CqPayload;
    use hl2::receiver::vara::params::Bandwidth;

    #[test]
    fn parse_vara_tnc_addr_handles_flags_and_explicit_addrs() {
        assert_eq!(parse_vara_tnc_addr(""), None);
        assert_eq!(parse_vara_tnc_addr("0"), None);
        assert_eq!(parse_vara_tnc_addr("false"), None);
        assert_eq!(
            parse_vara_tnc_addr("1"),
            Some("127.0.0.1:8300".parse().unwrap())
        );
        assert_eq!(
            parse_vara_tnc_addr("0.0.0.0:8400"),
            Some("0.0.0.0:8400".parse().unwrap())
        );
    }

    #[tokio::test]
    async fn vara_tnc_dual_socket_handshake_and_cqframe_notifications() {
        let tnc = VaraTnc::new_bus();
        let cmd_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let data_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let cmd_addr = cmd_listener.local_addr().unwrap();
        let data_addr = data_listener.local_addr().unwrap();

        let tnc_srv = tnc.clone();
        let srv = tokio::spawn(async move {
            run_accept_loops(cmd_listener, data_listener, tnc_srv).await;
        });

        let mut cmd_cli = TcpStream::connect(cmd_addr).await.unwrap();
        let _data_cli = TcpStream::connect(data_addr).await.unwrap();

        cmd_cli
            .write_all(b"VERSION\rMYCALL W1AW\rLISTEN CQ\rBW2300\rFOOBAR\r")
            .await
            .unwrap();

        let mut out = String::new();
        let mut buf = [0u8; 512];
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while out.matches('\r').count() < 5 && tokio::time::Instant::now() < deadline {
            let n = tokio::time::timeout(Duration::from_millis(500), cmd_cli.read(&mut buf))
                .await
                .unwrap()
                .unwrap();
            out.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
        let lines: Vec<&str> = out.split('\r').filter(|s| !s.is_empty()).collect();
        assert_eq!(lines.len(), 5, "got {lines:?}");
        assert!(lines[0].starts_with("VERSION VARA HF"));
        assert_eq!(lines[1], "OK");
        assert_eq!(lines[2], "OK");
        assert_eq!(lines[3], "OK");
        assert_eq!(lines[4], "WRONG");
        assert_eq!(tnc.watched_calls(), vec!["W1AW"]);
        assert_eq!(tnc.watch_revision(), 1);

        // Publish a decoded CQ frame and confirm BUSY ON + CQFRAME arrive.
        let msg = VaraMessage {
            event: VaraEvent::Cq(CqPayload {
                callsign: "K1XYZ".into(),
                bandwidth: Some(Bandwidth::Bw500),
            }),
            text: "CQ K1XYZ (500 Hz)".into(),
            msg_id: None,
            freq_hz: 1500.0,
            cfo_hz: 0.0,
            snr_db: -4.0,
            slot_ms: 1,
            sample_3k: 0,
        };
        tnc.publish_vara(&msg);

        let mut async_out = String::new();
        while async_out.matches('\r').count() < 2 {
            let n = tokio::time::timeout(Duration::from_secs(2), cmd_cli.read(&mut buf))
                .await
                .expect("timed out waiting for VARA async events")
                .unwrap();
            async_out.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
        let async_lines: Vec<&str> = async_out.split('\r').filter(|s| !s.is_empty()).collect();
        assert_eq!(async_lines, vec!["BUSY ON", "CQFRAME K1XYZ 500"]);

        srv.abort();
    }
}
