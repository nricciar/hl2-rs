//! KISS-over-TCP TNC server (Direwolf convention, default `127.0.0.1:8001`).
//!
//! Enabled via `HL2_KISS_ADDR` (set to `1` for `127.0.0.1:8001`, or an explicit
//! `host:port` like `0.0.0.0:8001`).
//!
//! Every AX.25 frame decoded by any `AprsHf` or `AprsFm` virtual receiver or
//! auto-decode monitor is KISS-encoded (`hl2::receiver::kiss_encode`) and
//! fanned out to all connected TCP clients (`YAAC`, `Xastir`, `aprx`, `Pat`,
//! `LinBPQ`, `kissutil`, …). Inbound client KISS frames are parsed via
//! `hl2::receiver::KissDecoder`; parameter commands are accepted and TX data
//! frames are logged and dropped until TX support is wired up.

use std::net::SocketAddr;

use hl2::receiver::{KissCmd, KissDecoder, kiss_encode};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::broadcast;

/// Default Direwolf-convention KISS-over-TCP bind address.
pub const DEFAULT_KISS_ADDR: &str = "127.0.0.1:8001";

/// Cloneable handle shared across `RadioHub` / `Radio` / AX.25 decode tasks.
#[derive(Clone, Debug)]
pub struct KissTnc {
    tx: Option<broadcast::Sender<Vec<u8>>>,
}

impl Default for KissTnc {
    fn default() -> Self {
        Self::disabled()
    }
}

impl KissTnc {
    /// No-op handle used when `HL2_KISS_ADDR` is not set (or in unit tests).
    pub fn disabled() -> Self {
        Self { tx: None }
    }

    /// Create an enabled TNC broadcast bus (caller spawns [`run_listener`]).
    pub fn new_bus() -> Self {
        let (tx, _rx) = broadcast::channel(256);
        Self { tx: Some(tx) }
    }

    /// Parse `HL2_KISS_ADDR` from the environment:
    /// * unset / empty / `"0"` / `"false"` → `None` (disabled)
    /// * `"1"` / `"true"` → `Some(127.0.0.1:8001)`
    /// * valid `SocketAddr` → `Some(addr)`
    pub fn addr_from_env() -> Option<SocketAddr> {
        let raw = std::env::var("HL2_KISS_ADDR").ok()?;
        parse_kiss_addr(&raw)
    }

    /// Whether a KISS-over-TCP listener is active.
    #[allow(dead_code)]
    pub fn enabled(&self) -> bool {
        self.tx.is_some()
    }

    /// Publish one verified raw AX.25 frame (no flags, no FCS) on KISS `port`
    /// (`0` = primary TNC port) to every connected TCP client.
    pub fn publish_ax25(&self, port: u8, raw_ax25: &[u8]) {
        let Some(tx) = &self.tx else {
            return;
        };
        if tx.receiver_count() == 0 {
            return;
        }
        let wire = kiss_encode(port, KissCmd::Data, raw_ax25);
        let _ = tx.send(wire);
    }

    /// Subscribe to outbound KISS wire frames (used by per-client TCP tasks).
    fn subscribe(&self) -> Option<broadcast::Receiver<Vec<u8>>> {
        self.tx.as_ref().map(|tx| tx.subscribe())
    }
}

fn parse_kiss_addr(raw: &str) -> Option<SocketAddr> {
    let s = raw.trim();
    if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("false") {
        return None;
    }
    if s == "1" || s.eq_ignore_ascii_case("true") {
        return DEFAULT_KISS_ADDR.parse().ok();
    }
    match s.parse::<SocketAddr>() {
        Ok(addr) => Some(addr),
        Err(e) => {
            eprintln!("[KISS] invalid HL2_KISS_ADDR={s:?}: {e}");
            None
        }
    }
}

/// Bind `addr` and accept KISS-over-TCP clients forever.
pub async fn run_listener(addr: SocketAddr, tnc: KissTnc) {
    let listener = match TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[KISS] failed to bind {addr}: {e}");
            return;
        }
    };
    eprintln!("[KISS] TCP TNC listening on {addr} (RX-only)");
    accept_loop(listener, tnc).await;
}

async fn accept_loop(listener: TcpListener, tnc: KissTnc) {
    loop {
        match listener.accept().await {
            Ok((stream, peer)) => {
                let _ = stream.set_nodelay(true);
                if std::env::var("HL2_DEBUG").is_ok() {
                    eprintln!("[KISS] client connected: {peer}");
                }
                let tnc = tnc.clone();
                tokio::spawn(async move {
                    handle_client(stream, peer, tnc).await;
                    if std::env::var("HL2_DEBUG").is_ok() {
                        eprintln!("[KISS] client disconnected: {peer}");
                    }
                });
            }
            Err(e) => {
                eprintln!("[KISS] accept error: {e}");
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            }
        }
    }
}

async fn handle_client(mut stream: TcpStream, peer: SocketAddr, tnc: KissTnc) {
    let Some(mut rx) = tnc.subscribe() else {
        return;
    };
    let mut decoder = KissDecoder::new();
    let mut read_buf = [0u8; 1024];

    loop {
        tokio::select! {
            // Forward decoded AX.25 frames (already KISS-framed) to this client.
            res = rx.recv() => {
                match res {
                    Ok(frame) => {
                        if stream.write_all(&frame).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(n)) => {
                        if std::env::var("HL2_DEBUG").is_ok() {
                            eprintln!("[KISS] {peer} lagged by {n} frame(s)");
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            // Read inbound KISS commands / TX frames from the client.
            res = stream.read(&mut read_buf) => {
                match res {
                    Ok(0) => break,
                    Ok(n) => {
                        for frame in decoder.push(&read_buf[..n]) {
                            match frame.cmd {
                                KissCmd::Data => {
                                    if std::env::var("HL2_DEBUG").is_ok() {
                                        eprintln!(
                                            "[KISS] {peer} port {} TX frame ({} B) dropped (RX-only)",
                                            frame.port,
                                            frame.data.len()
                                        );
                                    }
                                }
                                KissCmd::Return => {
                                    return;
                                }
                                other => {
                                    if std::env::var("HL2_DEBUG").is_ok() {
                                        eprintln!(
                                            "[KISS] {peer} port {} param {other:?} = {:?}",
                                            frame.port, frame.data
                                        );
                                    }
                                }
                            }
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
    use hl2::receiver::Ax25Frame;

    #[test]
    fn parse_kiss_addr_handles_flags_and_explicit_addrs() {
        assert_eq!(parse_kiss_addr(""), None);
        assert_eq!(parse_kiss_addr("0"), None);
        assert_eq!(parse_kiss_addr("false"), None);
        assert_eq!(
            parse_kiss_addr("1"),
            Some("127.0.0.1:8001".parse().unwrap())
        );
        assert_eq!(
            parse_kiss_addr("0.0.0.0:8100"),
            Some("0.0.0.0:8100".parse().unwrap())
        );
    }

    #[tokio::test]
    async fn kiss_tcp_streams_ax25_frames_to_connected_client() {
        let tnc = KissTnc::new_bus();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let tnc_srv = tnc.clone();
        let srv = tokio::spawn(async move {
            accept_loop(listener, tnc_srv).await;
        });

        let mut client = TcpStream::connect(addr).await.unwrap();
        // Send a client TxDelay param frame first to exercise inbound parsing.
        client
            .write_all(&kiss_encode(0, KissCmd::TxDelay, &[30]))
            .await
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;

        let ax = Ax25Frame::build_ui("W1AW-9", "APRS", &["WIDE1-1"], b">KISS test").unwrap();
        tnc.publish_ax25(0, &ax.raw);

        let mut buf = [0u8; 512];
        let n = tokio::time::timeout(std::time::Duration::from_secs(2), client.read(&mut buf))
            .await
            .expect("timed out waiting for KISS frame")
            .unwrap();
        let mut dec = KissDecoder::new();
        let frames = dec.push(&buf[..n]);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].port, 0);
        assert_eq!(frames[0].cmd, KissCmd::Data);
        assert_eq!(frames[0].data, ax.raw);

        srv.abort();
    }
}
