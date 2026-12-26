//! Shared HL2 session state + frame drivers.
//!
//! The wire *bytes* live in [`super::data`] / [`super::discovery`]; this module
//! is the thin "how a client drives the radio" layer on top: it owns the
//! **send-sequence counter** and the **persistent session config**
//! (C1 SPEED bits + RX open-collector relay mask) and hands back ready-to-send
//! frames, each stamped with the next sequence number.
//!
//! It exists so the two transports — the tokio `hl2::hl2` client and the
//! `no_std` `teensy` smoltcp radio — stop duplicating:
//!
//! * the take-the-sequence-and-increment step (was
//!   `Shared::next_send_seq` in `hl2::hl2` and `Radio::next_seq` in
//!   `teensy::radio::control`, byte-for-byte identical),
//! * passing the same `(c1_speed, oc_bits)` pair into every `build_*` call on
//!   every client,
//! * re-deriving "is this datagram a discovery reply / an EP4 wideband frame /
//!   an EP6 baseband frame / an EP2 C&C frame" inline in each receive loop.
//!
//! ## Why `n_recv` is a per-call parameter
//!
//! The active receiver count is **not** persistent: in the tokio client it is
//! derived live from the [`crate::receiver::BasebandFanout`] active-slot set on
//! every build (it changes as slots are tuned on/off), while in the `no_std`
//! `teensy` radio it is a fixed const. So `n_recv` is threaded into each frame
//! builder — matching the `super::data::build_*` signatures, where it is the
//! last argument — rather than stored on the [`Session`].
//!
//! ## What it is *not*
//!
//! * The async / polling **driver** — the tokio client drives a `select!`
//!   loop, the smoltcp client a hand-rolled poll loop, each with its own
//!   socket + timers. The shared part here is the *bytes + ordering*, not the
//!   IO plumbing.
//! * The START-ack phase machine, the per-slot `BasebandRing` / demod, or the
//!   block assembler — those stay in `crate::hl2` / `crate::receiver`
//!   (`dsp`). `Session` is deliberately small and heap-free: `Copy`, no
//!   interior mutability, no allocation. To share it across tasks/threads,
//!   wrap it in your own `Mutex` (the tokio client does exactly that).
//!
//! `no_std`-clean: depends only on the wire builders in [`super::data`],
//! `super::discovery` and the constants in [`super`]. No `alloc`, no `std`.

use super::data::{
    build_baseline_chunk, build_cc_frame, build_keepalive_packet, build_lna_chunk,
    build_lna_gain_frame, build_nco_chunk, build_nco_packet, build_start_stop_frame,
};
use super::discovery::{DiscoveryInfo, parse_discovery_response};
use super::{
    DATA_PACKET_SIZE, DISCOVERY_RESPONSE_SIZE, ENDPOINT_CONTROL, ENDPOINT_DATA_TX,
    ENDPOINT_WIDEBAND, METIS_MARKER, START_REQUEST_SIZE, STATUS_NOT_SENDING, STATUS_SENDING,
};

/// The kind of a received UDP datagram, as the receive side needs to classify
/// it before dispatch. Both the tokio pump and the smoltcp radio task used to
/// re-derive this inline; [`Session::classify`] is the single place now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatagramKind {
    /// A 60-byte discovery **response** (marker + status `0x02`/`0x03`).
    Discovery,
    /// A 1032-byte **EP4 wideband** frame (endpoint `0x04`).
    Ep4Wideband,
    /// A 1032-byte **EP6 baseband** frame (endpoint `0x06`).
    Ep6Baseband,
    /// A 1032-byte **EP2 C&C** frame (endpoint `0x02`) — keep-alive / ACKs.
    Ep2Control,
    /// Anything else (wrong size, wrong marker, unknown endpoint).
    Other,
}

/// RX NCO registers the session remembers and refreshes.
pub const SESSION_RX_SLOTS: usize = super::MAX_RX as usize;

/// One driven HL2 session: the persistent C&C config **plus** the 32-bit
/// send-sequence counter. `Copy` by design for the single-threaded `no_std`
/// path (the `teensy` radio owns it by value and mutates it in its own loop);
/// the multi-threaded tokio path holds it behind a `Mutex`.
///
/// `c1_speed` and `oc_bits` are the two *persistent* config bytes re-asserted
/// in every host→radio C&C frame (the keep-alive baseline and the first chunk
/// of every NCO/LNA write) so the gateware holds the per-receiver DDC rate and
/// the open-collector filter relay between register writes. LNA gain, the NCO
/// frequency, and the receiver count are *commands* / per-call values
/// ([`Session::lna_frame`] / [`Session::tune_frame`] / the `n_recv` arg), not
/// stored config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Session {
    /// C1 SPEED bits, raw (one of `C1_SPEED_48K / _96K / _192K / _384K`).
    c1_speed: u8,
    /// RX open-collector filter relay mask, LSB-first
    /// (bit 0 = relay 1 … bit 6 = relay 7). `0x00` = all relays off (board
    /// default); the wire puts it in C2[7:1].
    oc_bits: u8,
    /// Monotonic send sequence. The HL2 does not strictly enforce monotonicity;
    /// wrap-around is allowed. Each [`Session::stop_frame`] / [`start_frame`]
    /// / [`lna_frame`] / [`tune_frame`] / [`keepalive_frame`] stamps it and
    /// increments it, exactly as the two transports did independently.
    seq: u32,
    /// Last NCO frequency written per RX slot (index = slot − 1; `0` = never
    /// written / retired). Refreshed round-robin by [`Session::keepalive_frame`].
    rx_freq: [u32; SESSION_RX_SLOTS],
    /// Last LNA gain written (dB), refreshed like `rx_freq`.
    lna_db: Option<i8>,
    /// Round-robin cursor over the refreshable registers.
    refresh_cursor: u8,
}

impl Session {
    /// Begin a session for `c1_speed` bits + `oc_bits` relay mask, sequence
    /// reset to `0`. (`n_recv` is supplied per frame, see the module docs.)
    pub fn new(c1_speed_bits: u8, oc_bits: u8) -> Self {
        Self {
            c1_speed: c1_speed_bits,
            oc_bits,
            seq: 0,
            rx_freq: [0; SESSION_RX_SLOTS],
            lna_db: None,
            refresh_cursor: 0,
        }
    }

    /// The NCO frequency last written for `slot` (1-based), if any.
    pub fn rx_freq(&self, slot: u8) -> Option<u32> {
        let f = *self.rx_freq.get(usize::from(slot).checked_sub(1)?)?;
        (f != 0).then_some(f)
    }

    /// The LNA gain last written, if any.
    pub const fn lna_db(&self) -> Option<i8> {
        self.lna_db
    }

    /// The register-write chunk the next keep-alive should refresh, advancing
    /// the round-robin cursor. Registers: index 0 = LNA, 1..=12 = RX1..RX12 NCO;
    /// unset ones are skipped. `None` when nothing has been written yet.
    fn next_refresh_chunk(&mut self) -> Option<[u8; super::CHUNK_SIZE]> {
        const REGS: u8 = 1 + SESSION_RX_SLOTS as u8;
        for _ in 0..REGS {
            let r = self.refresh_cursor;
            self.refresh_cursor = (r + 1) % REGS;
            if r == 0 {
                if let Some(g) = self.lna_db {
                    return Some(build_lna_chunk(g));
                }
            } else {
                let f = self.rx_freq[usize::from(r - 1)];
                if f != 0 {
                    return Some(build_nco_chunk(r, f));
                }
            }
        }
        None
    }

    /// The C1 SPEED bits this session drives frames with.
    #[inline]
    pub const fn c1_speed(&self) -> u8 {
        self.c1_speed
    }

    /// The RX open-collector relay mask this session drives frames with.
    #[inline]
    pub const fn oc_bits(&self) -> u8 {
        self.oc_bits
    }

    /// Update the C1 SPEED bits for subsequent frames (no send; the next
    /// frame builds with the new value). Used if a client renegotiates the
    /// per-receiver DDC rate without re-starting.
    #[inline]
    pub fn set_c1_speed(&mut self, bits: u8) {
        self.c1_speed = bits;
    }

    /// Update the open-collector relay mask for subsequent frames.
    #[inline]
    pub fn set_oc_bits(&mut self, bits: u8) {
        self.oc_bits = bits;
    }

    /// Return the current send sequence and advance it (wrapping at 2³²).
    ///
    /// This is the one-line `cur; self = cur.wrapping_add(1); cur` that used to
    /// be copy-pasted into both transports. Kept public so a client that builds
    /// its own frames (rare) can stay consistent; the frame helpers below use
    /// it internally.
    #[inline]
    pub fn next_seq(&mut self) -> u32 {
        let cur = self.seq;
        self.seq = cur.wrapping_add(1);
        cur
    }

    /// Build the 64-byte **STOP** frame (C&C). Stamps the next sequence.
    pub fn stop_frame(&mut self) -> [u8; START_REQUEST_SIZE] {
        build_start_stop_frame(self.next_seq(), false)
    }

    /// Build the 64-byte **START** frame (C&C). Stamps the next sequence.
    pub fn start_frame(&mut self) -> [u8; START_REQUEST_SIZE] {
        build_start_stop_frame(self.next_seq(), true)
    }

    /// Build the 1032-byte **LNA-gain** C&C frame for `gain_db`
    /// (−12…+48). `n_recv` is the receiver count to assert in the baseline
    /// C4. Stamps the next sequence.
    pub fn lna_frame(&mut self, gain_db: i8, n_recv: u8) -> [u8; DATA_PACKET_SIZE] {
        self.lna_db = Some(gain_db);
        build_lna_gain_frame(
            self.next_seq(),
            gain_db,
            self.c1_speed,
            self.oc_bits,
            n_recv,
        )
    }

    /// Build the 1032-byte **NCO** C&C frame tuning `slot` (1-based) to `hz`.
    /// `n_recv` is the receiver count to assert in the baseline C4 (compute it
    /// as the *post-tune* active set, cf. `hl2::hl2::Hl2::tune`). Stamps the
    /// next sequence.
    pub fn tune_frame(&mut self, slot: u8, hz: u32, n_recv: u8) -> [u8; DATA_PACKET_SIZE] {
        if let Some(f) = usize::from(slot)
            .checked_sub(1)
            .and_then(|i| self.rx_freq.get_mut(i))
        {
            *f = hz;
        }
        build_nco_packet(
            self.next_seq(),
            slot,
            hz,
            self.c1_speed,
            self.oc_bits,
            n_recv,
        )
    }

    /// Build the 1032-byte **keep-alive** C&C frame re-asserting `n_recv`.
    /// Stamps the next sequence.
    ///
    /// Register writes ride over UDP and are otherwise sent once, so a lost
    /// tune/LNA packet or a gateware reset would leave the radio silently
    /// wrong. Once any register has been written, the keep-alive's second
    /// chunk carries one of them (LNA, RX1…RX12 NCO), cycling round-robin — the
    /// same continuous refresh the reference hosts do. With no registers
    /// written yet both chunks are the baseline, as before.
    pub fn keepalive_frame(&mut self, n_recv: u8) -> [u8; DATA_PACKET_SIZE] {
        let seq = self.next_seq();
        match self.next_refresh_chunk() {
            Some(reg) => {
                let baseline = build_baseline_chunk(self.c1_speed, self.oc_bits, n_recv);
                build_cc_frame(seq, &baseline, &reg)
            }
            None => build_keepalive_packet(seq, self.c1_speed, self.oc_bits, n_recv),
        }
    }

    /// Classify a received datagram into a [`DatagramKind`].
    ///
    /// Distincts discovery (60 B) from data frames (1032 B) by length + marker,
    /// then the four data-frame endpoints by the header endpoint byte. Returns
    /// [`DatagramKind::Other`] when it matches none — the caller drops or logs
    /// it.
    #[inline]
    pub fn classify(dgram: &[u8]) -> DatagramKind {
        // Discovery response: `[EFEF][status 0x02|0x03][…]`, 60 bytes.
        if dgram.len() == DISCOVERY_RESPONSE_SIZE
            && dgram[0] == METIS_MARKER[0]
            && dgram[1] == METIS_MARKER[1]
            && (dgram[2] == STATUS_NOT_SENDING || dgram[2] == STATUS_SENDING)
        {
            return DatagramKind::Discovery;
        }
        // Data frame: `[EFEF][0x01][endpoint][seq 4B]`, 1032 bytes.
        if dgram.len() == DATA_PACKET_SIZE
            && dgram[0] == METIS_MARKER[0]
            && dgram[1] == METIS_MARKER[1]
            && dgram[2] == 0x01
        {
            return match dgram[3] {
                ENDPOINT_WIDEBAND => DatagramKind::Ep4Wideband,
                ENDPOINT_DATA_TX => DatagramKind::Ep6Baseband,
                ENDPOINT_CONTROL => DatagramKind::Ep2Control,
                _ => DatagramKind::Other,
            };
        }
        DatagramKind::Other
    }

    /// Attempt to parse `dgram` as a discovery reply. `Some` only if it is a
    /// 60-byte, marker-valid HL2 response — the caller then sets its peer from
    /// `DiscoveryInfo`.
    #[inline]
    pub fn try_parse_discovery(dgram: &[u8]) -> Option<DiscoveryInfo> {
        let slice = dgram.get(..DISCOVERY_RESPONSE_SIZE)?.try_into().ok()?;
        parse_discovery_response(&slice)
    }
}

#[cfg(test)]
mod tests {
    use super::super::C1_SPEED_96K;
    use super::*;
    use alloc::{vec, vec::Vec};

    const SPEED: u8 = C1_SPEED_96K;
    const OC: u8 = 0x40;

    #[test]
    fn new_stores_config_and_resets_seq() {
        let mut s = Session::new(SPEED, OC);
        assert_eq!(s.c1_speed(), SPEED);
        assert_eq!(s.oc_bits(), OC);
        assert_eq!(s.next_seq(), 0);
    }

    #[test]
    fn set_config_roundtrips() {
        let mut s = Session::new(SPEED, OC);
        s.set_c1_speed(0x02);
        s.set_oc_bits(0x7F);
        assert_eq!(s.c1_speed(), 0x02);
        assert_eq!(s.oc_bits(), 0x7F);
    }

    #[test]
    fn next_seq_increments_and_wraps() {
        let mut s = Session::new(SPEED, OC);
        assert_eq!(s.next_seq(), 0);
        assert_eq!(s.next_seq(), 1);
        assert_eq!(s.next_seq(), 2);
        // force wrap: consume u32::MAX, counter rolls to 0
        s.seq = u32::MAX;
        assert_eq!(s.next_seq(), u32::MAX);
        assert_eq!(s.next_seq(), 0);
    }

    #[test]
    fn start_stop_frames_match_codec_and_burn_seq() {
        let mut s = Session::new(SPEED, OC);
        let stop = s.stop_frame();
        assert_eq!(stop, build_start_stop_frame(0, false));
        let start = s.start_frame();
        assert_eq!(start, build_start_stop_frame(1, true));
    }

    #[test]
    fn lna_frame_matches_codec_and_burns_seq() {
        let mut s = Session::new(SPEED, OC);
        // gain +6 dB, n_recv = 1
        assert_eq!(
            s.lna_frame(6, 1),
            build_lna_gain_frame(0, 6, C1_SPEED_96K, 0x40, 1)
        );
    }

    #[test]
    fn tune_frame_matches_codec_and_burns_seq() {
        let mut s = Session::new(SPEED, OC);
        // RX1 @ 7.074 MHz, n_recv = 1
        let frame = s.tune_frame(1, 7_074_000, 1);
        assert_eq!(
            frame,
            build_nco_packet(0, 1, 7_074_000, C1_SPEED_96K, OC, 1)
        );
        // chunk-2 C0 for RX1 is 0x04
        assert_eq!(frame[8 + 512 + 3], 0x04);
    }

    #[test]
    fn keepalive_frame_matches_codec_and_burns_seq() {
        let mut s = Session::new(SPEED, OC);
        assert_eq!(
            s.keepalive_frame(1),
            build_keepalive_packet(0, C1_SPEED_96K, 0x40, 1)
        );
    }

    #[test]
    fn frames_honor_per_call_n_recv() {
        // n_recv is threaded per-call (not stored), so two builds with
        // different counts must produce different C4 baselines.
        let mut s = Session::new(SPEED, OC);
        let one = s.keepalive_frame(1);
        let two = s.keepalive_frame(2);
        // `one` consumed the session's first sequence (0), `two` the second (1).
        assert_eq!(one, build_keepalive_packet(0, C1_SPEED_96K, 0x40, 1));
        assert_eq!(two, build_keepalive_packet(1, C1_SPEED_96K, 0x40, 2));
        assert_ne!(one, two, "n_recv must reach the C4 baseline byte");
    }

    #[test]
    fn keepalive_refreshes_written_registers_round_robin() {
        let mut s = Session::new(SPEED, OC);
        let _ = s.tune_frame(1, 7_074_000, 3);
        let _ = s.tune_frame(3, 14_074_000, 3);
        let _ = s.lna_frame(20, 3);
        assert_eq!(s.rx_freq(1), Some(7_074_000));
        assert_eq!(s.rx_freq(2), None);
        assert_eq!(s.lna_db(), Some(20));

        // Three registers set → the keep-alive cycles LNA, RX1, RX3, LNA, …
        let mut seen = Vec::new();
        for _ in 0..6 {
            let seq = s.seq;
            let f = s.keepalive_frame(3);
            let baseline = build_baseline_chunk(SPEED, OC, 3);
            assert_eq!(&f[8..8 + 512], &baseline[..], "chunk 1 stays the baseline");
            assert_eq!(f[4..8], seq.to_be_bytes());
            seen.push(f[8 + 512 + 3]);
        }
        assert_eq!(seen, vec![0x14, 0x04, 0x08, 0x14, 0x04, 0x08]);

        // The NCO chunk carries the remembered frequency.
        let f = loop {
            let f = s.keepalive_frame(3);
            if f[8 + 512 + 3] == 0x08 {
                break f;
            }
        };
        assert_eq!(f[8 + 512 + 4..8 + 512 + 8], 14_074_000u32.to_be_bytes());
    }

    #[test]
    fn keepalive_refreshes_all_twelve_receivers() {
        let mut s = Session::new(SPEED, OC);
        for slot in 1..=12u8 {
            let _ = s.tune_frame(slot, 1_000_000 * u32::from(slot), 12);
        }
        let mut seen = Vec::new();
        for _ in 0..12 {
            let f = s.keepalive_frame(12);
            let hz = u32::from_be_bytes(f[8 + 512 + 4..8 + 512 + 8].try_into().unwrap());
            seen.push((f[8 + 512 + 3], hz / 1_000_000));
        }
        // C0 per slot; note nothing lands on 0x09 << 1 (TX drive / PA).
        let want: Vec<(u8, u32)> = [4, 6, 8, 10, 12, 14, 16, 0x24, 0x26, 0x28, 0x2A, 0x2C]
            .into_iter()
            .zip(1..=12)
            .collect();
        assert_eq!(seen, want);
    }

    #[test]
    fn retired_slot_is_not_refreshed() {
        let mut s = Session::new(SPEED, OC);
        let _ = s.tune_frame(2, 3_573_000, 2);
        let _ = s.tune_frame(2, 0, 1);
        assert_eq!(s.rx_freq(2), None);
        assert_eq!(
            s.keepalive_frame(1),
            build_keepalive_packet(2, SPEED, OC, 1)
        );
    }

    fn dgram(status: u8, endpoint: u8, len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        if !v.is_empty() {
            v[0] = 0xEF;
        }
        if v.len() > 1 {
            v[1] = 0xFE;
        }
        if v.len() > 2 {
            v[2] = status;
        }
        if v.len() > 3 {
            v[3] = endpoint;
        }
        v
    }

    #[test]
    fn classify_discovery() {
        let d = dgram(STATUS_NOT_SENDING, 0, DISCOVERY_RESPONSE_SIZE);
        assert_eq!(Session::classify(&d), DatagramKind::Discovery);
    }

    #[test]
    fn classify_data_frames_by_endpoint() {
        for (ep, kind) in [
            (ENDPOINT_WIDEBAND, DatagramKind::Ep4Wideband),
            (ENDPOINT_DATA_TX, DatagramKind::Ep6Baseband),
            (ENDPOINT_CONTROL, DatagramKind::Ep2Control),
        ] {
            let d = dgram(0x01, ep, DATA_PACKET_SIZE);
            assert_eq!(Session::classify(&d), kind, "endpoint {ep:#04x}");
        }
    }

    #[test]
    fn classify_rejects_wrong_size_and_marker() {
        // right length, wrong marker (status byte where marker should be)
        let mut d = vec![0u8; DATA_PACKET_SIZE];
        d[0] = 0xEF;
        d[2] = 0x01;
        d[3] = ENDPOINT_WIDEBAND;
        assert_eq!(Session::classify(&d), DatagramKind::Other, "bad marker");

        // data length but discovery status → not discovery (needs 60 B) and
        // not a data frame (status 0x02 != 0x01)
        let d = dgram(STATUS_SENDING, ENDPOINT_WIDEBAND, DATA_PACKET_SIZE);
        assert_eq!(Session::classify(&d), DatagramKind::Other);

        // discovery status but data length → Other (discovery is 60 B only)
        let d = dgram(STATUS_NOT_SENDING, 0, DATA_PACKET_SIZE);
        assert_eq!(Session::classify(&d), DatagramKind::Other);

        // empty
        let d: Vec<u8> = Vec::new();
        assert_eq!(Session::classify(&d), DatagramKind::Other);
    }

    #[test]
    fn try_parse_discovery_delegates_to_codec() {
        let mut buf = [0u8; DISCOVERY_RESPONSE_SIZE];
        buf[0] = 0xEF;
        buf[1] = 0xFE;
        buf[2] = STATUS_NOT_SENDING;
        buf[3..9].copy_from_slice(&[0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC]);
        buf[0x13] = 4;

        // exact-size slice parses
        assert_eq!(
            Session::try_parse_discovery(&buf[..]).map(|i| i.rx_count),
            Some(4)
        );
        // longer slice (padding after the 60 B) still parses the head
        let mut padded = [0u8; DISCOVERY_RESPONSE_SIZE + 16];
        padded[..60].copy_from_slice(&buf);
        assert_eq!(
            Session::try_parse_discovery(&padded[..]).map(|i| i.mac),
            Some([0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC])
        );
        // too short → None
        assert!(Session::try_parse_discovery(&buf[..10]).is_none());
        // wrong marker → None
        let mut bad = buf;
        bad[0] = 0x00;
        assert!(Session::try_parse_discovery(&bad[..]).is_none());
    }
}
