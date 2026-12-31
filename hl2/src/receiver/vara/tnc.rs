//! VARA HF TCP TNC command protocol codec & state machine.
//!
//! Pure, I/O-free implementation of the VARA HF host control protocol (default
//! TCP command port `8300` + binary data port `8301`, `<cr>`-terminated ASCII
//! lines) used by Pat (Winlink), VarAC, BPQ32, and VARA Chat.
//!
//! Currently operates in RX-only mode: all host configuration commands
//! (`MYCALL`, `LISTEN`, `BW500`/`BW2300`/`BW2750`, `COMPRESSION`, `PUBLIC`,
//! `CHAT`, `WINLINK SESSION`, `P2P SESSION`, `VERSION`, `SN`, `DISCONNECT`,
//! `ABORT`) are handled and persisted in [`VaraTncState`], `MYCALL` entries
//! dynamically arm `VaraDecoder::watch_callsign`, and decoded on-air events
//! emit `BUSY ON/OFF`, `CQFRAME <call> <bw>`, and `SN <snr>` notifications.
//! TX-dependent actions (`CONNECT`, `CQFRAME` TX, `PING`) cleanly terminate
//! without stalling the client until TX support is added.

use super::decoder::{VaraEvent, VaraMessage};
use super::params::Bandwidth;

/// Reported version string for `VERSION` queries (contains `VARA HF` so
/// clients such as VarAC and Pat recognise the modem family).
pub const VARA_TNC_VERSION: &str = "VARA HF 4.8.0-hl2rs";

/// `LISTEN` mode configured by the host application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VaraListenMode {
    #[default]
    Off,
    On,
    Cq,
}

/// `COMPRESSION` mode configured by the host application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VaraCompression {
    #[default]
    Off,
    Text,
    Files,
}

/// `WINLINK SESSION` vs `P2P SESSION` retry profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VaraSessionMode {
    #[default]
    Winlink,
    P2p,
}

/// Parsed inbound ASCII command from the TCP command port (8300).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VaraTncCommand {
    MyCall(Vec<String>),
    Listen(VaraListenMode),
    Bandwidth(Bandwidth),
    Compression(VaraCompression),
    Public(bool),
    Chat(bool),
    Session(VaraSessionMode),
    Version,
    Connect {
        src: String,
        dst: String,
        digis: Vec<String>,
    },
    Disconnect,
    Abort,
    CqFrame {
        src: String,
        bw: Bandwidth,
    },
    Ping {
        src: String,
        dst: String,
    },
    Sn,
    Unknown(String),
}

/// Parse one `<cr>`/`<lf>`-stripped line from a VARA TCP command client.
pub fn parse_tnc_command(raw_line: &str) -> Option<VaraTncCommand> {
    let trimmed = raw_line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    let cmd = tokens[0].to_ascii_uppercase();

    let parsed = match cmd.as_str() {
        "MYCALL" => {
            if tokens.len() < 2 || tokens.len() > 6 {
                VaraTncCommand::Unknown(trimmed.to_string())
            } else {
                let calls: Vec<String> =
                    tokens[1..].iter().map(|c| c.to_ascii_uppercase()).collect();
                if calls.iter().all(|c| is_valid_vara_call(c)) {
                    VaraTncCommand::MyCall(calls)
                } else {
                    VaraTncCommand::Unknown(trimmed.to_string())
                }
            }
        }
        "LISTEN" => match tokens.get(1).map(|s| s.to_ascii_uppercase()).as_deref() {
            Some("ON") => VaraTncCommand::Listen(VaraListenMode::On),
            Some("OFF") => VaraTncCommand::Listen(VaraListenMode::Off),
            Some("CQ") => VaraTncCommand::Listen(VaraListenMode::Cq),
            _ => VaraTncCommand::Unknown(trimmed.to_string()),
        },
        "BW500" => VaraTncCommand::Bandwidth(Bandwidth::Bw500),
        "BW2300" => VaraTncCommand::Bandwidth(Bandwidth::Bw2300),
        "BW2750" => VaraTncCommand::Bandwidth(Bandwidth::Bw2750),
        "COMPRESSION" => match tokens.get(1).map(|s| s.to_ascii_uppercase()).as_deref() {
            Some("OFF") => VaraTncCommand::Compression(VaraCompression::Off),
            Some("TEXT") => VaraTncCommand::Compression(VaraCompression::Text),
            Some("FILES") => VaraTncCommand::Compression(VaraCompression::Files),
            _ => VaraTncCommand::Unknown(trimmed.to_string()),
        },
        "PUBLIC" => match tokens.get(1).map(|s| s.to_ascii_uppercase()).as_deref() {
            Some("ON") => VaraTncCommand::Public(true),
            Some("OFF") => VaraTncCommand::Public(false),
            _ => VaraTncCommand::Unknown(trimmed.to_string()),
        },
        "CHAT" => match tokens.get(1).map(|s| s.to_ascii_uppercase()).as_deref() {
            Some("ON") => VaraTncCommand::Chat(true),
            Some("OFF") => VaraTncCommand::Chat(false),
            _ => VaraTncCommand::Unknown(trimmed.to_string()),
        },
        "WINLINK" => {
            if tokens.len() == 1
                || tokens[1].eq_ignore_ascii_case("SESSION")
                || tokens[1].eq_ignore_ascii_case("ON")
            {
                VaraTncCommand::Session(VaraSessionMode::Winlink)
            } else {
                VaraTncCommand::Unknown(trimmed.to_string())
            }
        }
        "P2P" => {
            if tokens.len() == 1 || tokens[1].eq_ignore_ascii_case("SESSION") {
                VaraTncCommand::Session(VaraSessionMode::P2p)
            } else {
                VaraTncCommand::Unknown(trimmed.to_string())
            }
        }
        "VERSION" => VaraTncCommand::Version,
        "CONNECT" => {
            if tokens.len() < 3 {
                VaraTncCommand::Unknown(trimmed.to_string())
            } else {
                let src = tokens[1].to_ascii_uppercase();
                let dst = tokens[2].to_ascii_uppercase();
                let mut digis = Vec::new();
                if let Some(via_pos) = tokens[3..]
                    .iter()
                    .position(|t| t.eq_ignore_ascii_case("VIA"))
                {
                    for d in &tokens[4 + via_pos..] {
                        digis.push(d.to_ascii_uppercase());
                    }
                } else {
                    for d in &tokens[3..] {
                        digis.push(d.to_ascii_uppercase());
                    }
                }
                if is_valid_vara_call(&src) && is_valid_vara_call(&dst) {
                    VaraTncCommand::Connect { src, dst, digis }
                } else {
                    VaraTncCommand::Unknown(trimmed.to_string())
                }
            }
        }
        "DISCONNECT" => VaraTncCommand::Disconnect,
        "ABORT" => VaraTncCommand::Abort,
        "CQFRAME" => {
            if tokens.len() < 3 {
                VaraTncCommand::Unknown(trimmed.to_string())
            } else {
                let src = tokens[1].to_ascii_uppercase();
                let bw = match tokens[2] {
                    "500" => Some(Bandwidth::Bw500),
                    "2300" => Some(Bandwidth::Bw2300),
                    "2750" => Some(Bandwidth::Bw2750),
                    _ => None,
                };
                match (is_valid_vara_call(&src), bw) {
                    (true, Some(bw)) => VaraTncCommand::CqFrame { src, bw },
                    _ => VaraTncCommand::Unknown(trimmed.to_string()),
                }
            }
        }
        "PING" => {
            if tokens.len() < 3 {
                VaraTncCommand::Unknown(trimmed.to_string())
            } else {
                let src = tokens[1].to_ascii_uppercase();
                let dst = tokens[2].to_ascii_uppercase();
                if is_valid_vara_call(&src) && is_valid_vara_call(&dst) {
                    VaraTncCommand::Ping { src, dst }
                } else {
                    VaraTncCommand::Unknown(trimmed.to_string())
                }
            }
        }
        "SN" => VaraTncCommand::Sn,
        _ => VaraTncCommand::Unknown(trimmed.to_string()),
    };
    Some(parsed)
}

fn is_valid_vara_call(call: &str) -> bool {
    let (base, ssid) = match call.split_once('-') {
        Some((b, s)) => (b, Some(s)),
        None => (call, None),
    };
    if !(3..=7).contains(&base.len()) || !base.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return false;
    }
    match ssid {
        None => true,
        Some("T" | "R" | "X" | "L") => true,
        Some(n) => matches!(n.parse::<u8>(), Ok(1..=15)),
    }
}

/// Format a VARA TNC line with trailing `\r`.
pub fn fmt_tnc_line(body: &str) -> String {
    format!("{body}\r")
}

/// Result of handling one inbound client command on the VARA TCP command port.
#[derive(Debug, Clone, Default)]
pub struct TncCommandOutcome {
    /// Immediate `<cr>`-terminated reply lines to write back to the caller.
    pub replies: Vec<String>,
    /// Newly added callsigns from `MYCALL` that should be armed on live
    /// [`super::VaraDecoder`] instances.
    pub new_watch_calls: Vec<String>,
    /// True if the client requested a TX action while `tx_capable == false`.
    pub tx_blocked: bool,
}

/// Shared VARA HF TNC session state (command port `8300` + data port `8301`).
#[derive(Debug, Clone)]
pub struct VaraTncState {
    pub my_calls: Vec<String>,
    pub listen: VaraListenMode,
    pub bandwidth: Bandwidth,
    pub compression: VaraCompression,
    pub public: bool,
    pub chat: bool,
    pub session: VaraSessionMode,
    pub busy: bool,
    pub last_snr_db: Option<f32>,
    /// Currently `false` (RX-only); future TX/ARQ flips this to `true`.
    pub tx_capable: bool,
}

impl Default for VaraTncState {
    fn default() -> Self {
        Self::new()
    }
}

impl VaraTncState {
    pub fn new() -> Self {
        Self {
            my_calls: Vec::new(),
            listen: VaraListenMode::Off,
            bandwidth: Bandwidth::Bw2300,
            compression: VaraCompression::Off,
            public: false,
            chat: false,
            session: VaraSessionMode::Winlink,
            busy: false,
            last_snr_db: None,
            tx_capable: false,
        }
    }

    /// Apply one inbound command line and return immediate replies + any newly
    /// registered `MYCALL` watches.
    pub fn handle_line(&mut self, line: &str) -> TncCommandOutcome {
        let Some(cmd) = parse_tnc_command(line) else {
            return TncCommandOutcome::default();
        };
        let mut out = TncCommandOutcome::default();
        match cmd {
            VaraTncCommand::MyCall(calls) => {
                for c in &calls {
                    if !self.my_calls.contains(c) {
                        out.new_watch_calls.push(c.clone());
                    }
                }
                self.my_calls = calls;
                out.replies.push(fmt_tnc_line("OK"));
            }
            VaraTncCommand::Listen(mode) => {
                self.listen = mode;
                out.replies.push(fmt_tnc_line("OK"));
            }
            VaraTncCommand::Bandwidth(bw) => {
                self.bandwidth = bw;
                out.replies.push(fmt_tnc_line("OK"));
            }
            VaraTncCommand::Compression(c) => {
                self.compression = c;
                out.replies.push(fmt_tnc_line("OK"));
            }
            VaraTncCommand::Public(p) => {
                self.public = p;
                out.replies.push(fmt_tnc_line("OK"));
            }
            VaraTncCommand::Chat(c) => {
                self.chat = c;
                out.replies.push(fmt_tnc_line("OK"));
            }
            VaraTncCommand::Session(s) => {
                self.session = s;
                out.replies.push(fmt_tnc_line("OK"));
            }
            VaraTncCommand::Version => {
                out.replies
                    .push(fmt_tnc_line(&format!("VERSION {VARA_TNC_VERSION}")));
            }
            VaraTncCommand::Sn => {
                let snr = self.last_snr_db.unwrap_or(0.0).round() as i32;
                out.replies.push(fmt_tnc_line(&format!("SN {snr}")));
            }
            VaraTncCommand::Disconnect | VaraTncCommand::Abort => {
                out.replies.push(fmt_tnc_line("OK"));
                out.replies.push(fmt_tnc_line("DISCONNECTED"));
            }
            VaraTncCommand::Connect { .. } => {
                out.replies.push(fmt_tnc_line("OK"));
                if !self.tx_capable {
                    // Cleanly terminate dial attempt on RX-only builds so Pat /
                    // VarAC do not hang waiting for a link.
                    out.replies.push(fmt_tnc_line("DISCONNECTED"));
                    out.tx_blocked = true;
                }
            }
            VaraTncCommand::CqFrame { .. } | VaraTncCommand::Ping { .. } => {
                out.replies.push(fmt_tnc_line("OK"));
                if !self.tx_capable {
                    out.tx_blocked = true;
                }
            }
            VaraTncCommand::Unknown(_) => {
                out.replies.push(fmt_tnc_line("WRONG"));
            }
        }
        out
    }

    /// Translate one decoded on-air [`VaraMessage`] into asynchronous VARA TNC
    /// command-port notifications (`CQFRAME <src> <bw>`, `SN <snr>`).
    ///
    /// Channel `BUSY ON` / `BUSY OFF` transitions are driven by [`Self::set_busy`].
    pub fn on_vara_message(&mut self, msg: &VaraMessage) -> Vec<String> {
        self.last_snr_db = Some(msg.snr_db);
        let mut events = Vec::new();
        match &msg.event {
            VaraEvent::Cq(cq) => {
                if self.listen != VaraListenMode::Off {
                    let bw = cq.bandwidth.unwrap_or(Bandwidth::Bw500).hz();
                    events.push(fmt_tnc_line(&format!("CQFRAME {} {bw}", cq.callsign)));
                }
            }
            VaraEvent::Data { .. } => {
                if self.chat {
                    let snr = msg.snr_db.round() as i32;
                    events.push(fmt_tnc_line(&format!("SN {snr}")));
                }
            }
            VaraEvent::Control { .. } | VaraEvent::Header { .. } => {}
        }
        events
    }

    /// Transition channel busy state, returning `Some("BUSY ON\r" | "BUSY OFF\r")`
    /// only when the state actually changes.
    pub fn set_busy(&mut self, busy: bool) -> Option<String> {
        if self.busy == busy {
            return None;
        }
        self.busy = busy;
        Some(fmt_tnc_line(if busy { "BUSY ON" } else { "BUSY OFF" }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receiver::vara::call::CqPayload;

    #[test]
    fn parses_core_vara_tnc_commands() {
        assert_eq!(
            parse_tnc_command("MYCALL W1AW W1AW-10"),
            Some(VaraTncCommand::MyCall(vec![
                "W1AW".into(),
                "W1AW-10".into()
            ]))
        );
        assert_eq!(
            parse_tnc_command("listen cq"),
            Some(VaraTncCommand::Listen(VaraListenMode::Cq))
        );
        assert_eq!(
            parse_tnc_command("BW500"),
            Some(VaraTncCommand::Bandwidth(Bandwidth::Bw500))
        );
        assert_eq!(
            parse_tnc_command("COMPRESSION FILES"),
            Some(VaraTncCommand::Compression(VaraCompression::Files))
        );
        assert_eq!(
            parse_tnc_command("CONNECT W1AW K1ABC VIA N1DIGI"),
            Some(VaraTncCommand::Connect {
                src: "W1AW".into(),
                dst: "K1ABC".into(),
                digis: vec!["N1DIGI".into()],
            })
        );
        assert_eq!(
            parse_tnc_command("CQFRAME W1AW 2300"),
            Some(VaraTncCommand::CqFrame {
                src: "W1AW".into(),
                bw: Bandwidth::Bw2300,
            })
        );
        assert!(matches!(
            parse_tnc_command("BOGUS 123"),
            Some(VaraTncCommand::Unknown(_))
        ));
    }

    #[test]
    fn state_machine_arms_watches_and_emits_cqframe_and_busy() {
        let mut st = VaraTncState::new();
        let o = st.handle_line("MYCALL W1AW W1AW-1");
        assert_eq!(o.replies, vec!["OK\r"]);
        assert_eq!(o.new_watch_calls, vec!["W1AW", "W1AW-1"]);

        // Re-sending same MYCALL doesn't duplicate watch entries.
        let o2 = st.handle_line("MYCALL W1AW");
        assert!(o2.new_watch_calls.is_empty());

        // LISTEN OFF suppresses CQFRAME; LISTEN CQ enables it.
        let msg = VaraMessage {
            event: VaraEvent::Cq(CqPayload {
                callsign: "K1XYZ".into(),
                bandwidth: Some(Bandwidth::Bw500),
            }),
            text: "CQ K1XYZ (500 Hz)".into(),
            msg_id: None,
            freq_hz: 1500.0,
            cfo_hz: 0.0,
            snr_db: -3.2,
            slot_ms: 0,
            sample_3k: 0,
        };
        assert!(st.on_vara_message(&msg).is_empty());

        assert_eq!(st.handle_line("LISTEN CQ").replies, vec!["OK\r"]);
        assert_eq!(st.on_vara_message(&msg), vec!["CQFRAME K1XYZ 500\r"]);
        assert_eq!(st.handle_line("SN").replies, vec!["SN -3\r"]);

        assert_eq!(st.set_busy(true).as_deref(), Some("BUSY ON\r"));
        assert_eq!(st.set_busy(true), None);
        assert_eq!(st.set_busy(false).as_deref(), Some("BUSY OFF\r"));

        // RX-only CONNECT cleanly terminates with OK + DISCONNECTED.
        let conn = st.handle_line("CONNECT W1AW K1XYZ");
        assert_eq!(conn.replies, vec!["OK\r", "DISCONNECTED\r"]);
        assert!(conn.tx_blocked);
    }
}
