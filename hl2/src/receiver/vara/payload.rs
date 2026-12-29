//! Higher-layer payload decoders for VARA HF passive monitoring.
//!
//! Turns raw VARA HF data-frame payloads into human-readable amateur-radio
//! intelligence instead of dumping raw hex into the UI log:
//! - **VarAC Advanced Beacons & 7-bit KISS broadcasts** (`!20GCN86QVKD6HWZ` ->
//!   `KD6HWZ` + grid `CN86QV`, plus free-text broadcasts).
//! - **AX.25 UI / APRS packets** over VARA KISS (source/dest/path + APRS info).
//! - **Winlink B2F session lines** (banners, `;FW:`, `FC` proposals, `FS`, `FQ`).
//! - **VARA `FILES` (mode 2) raw-DEFLATE chunk inflation** (pure-Rust RFC 1951
//!   inflater with zero external dependencies).

use hl2_common::spot::{callsign_is_valid, grid_is_square};

// ── 1. 7-bit KISS unproto & VarAC Advanced Beacons ───────────────────────────

/// Try to decode VARA KISS generic-data 7-bit packed ASCII (spec §Host "KISS port"):
/// bit 0 == `0` followed by 7-bit MSB-first printable ASCII characters, padded to a
/// byte boundary with `1` bits (used by VarAC Advanced Beacons and broadcasts).
pub fn try_unpack_kiss_7bit(bytes: &[u8]) -> Option<String> {
    if bytes.len() < 4 || (bytes[0] & 0x80) != 0 {
        return None;
    }
    let total_bits = bytes.len() * 8;
    let mut out = String::with_capacity(total_bits / 7);
    let mut bit_pos = 1usize; // skip leading 0 flag bit
    while bit_pos + 7 <= total_bits {
        let mut v = 0u8;
        for j in 0..7 {
            let p = bit_pos + j;
            let b = (bytes[p / 8] >> (7 - (p % 8))) & 1;
            v = (v << 1) | b;
        }
        bit_pos += 7;
        if v == 0x7F {
            break;
        }
        if !((0x20..=0x7E).contains(&v) || v == b'\r' || v == b'\n') {
            return None;
        }
        out.push(if v == b'\r' || v == b'\n' {
            ' '
        } else {
            v as char
        });
    }
    let trimmed = out.trim_end();
    if trimmed.len() < 4 {
        return None;
    }
    let alnum = trimmed
        .bytes()
        .filter(|b| b.is_ascii_alphanumeric())
        .count();
    if alnum * 2 < trimmed.len() {
        return None;
    }
    Some(trimmed.to_string())
}

/// Parsed VarAC Advanced Beacon (e.g. `"!20GCN86QVKD6HWZ"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaracBeacon {
    pub callsign: String,
    pub grid: String,
    /// 3-character VarAC header/slot tag right after `'!'` (e.g. `"20G"`).
    pub tag: String,
}

/// Parse a VarAC Advanced Beacon string of the form `!<3-char tag><6-char grid><callsign>`.
pub fn parse_varac_beacon(text: &str) -> Option<VaracBeacon> {
    let t = text.trim();
    if !t.starts_with('!') || t.len() < 13 || !t.is_ascii() {
        return None;
    }
    let tag = &t[1..4];
    let grid = &t[4..10];
    let call = t[10..].trim();
    if !grid_is_square(grid) {
        return None;
    }
    // Base callsign (strip optional -SSID) must look like a real callsign
    let base = call.split('-').next().unwrap_or(call);
    if !callsign_is_valid(base) {
        return None;
    }
    Some(VaracBeacon {
        callsign: call.to_ascii_uppercase(),
        grid: grid.to_ascii_uppercase(),
        tag: tag.to_string(),
    })
}

// ── 2. AX.25 UI / APRS over VARA KISS ────────────────────────────────────────

/// Decoded AX.25 UI frame (standard packet / APRS over VARA KISS).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ax25UiFrame {
    pub src: String,
    pub dst: String,
    pub path: Vec<String>,
    pub info: String,
    pub is_aprs: bool,
}

fn decode_ax25_addr(raw: &[u8]) -> Option<(String, bool)> {
    if raw.len() != 7 {
        return None;
    }
    let mut call = String::with_capacity(6);
    for &b in &raw[..6] {
        let ch = b >> 1;
        if !(ch.is_ascii_uppercase() || ch.is_ascii_digit() || ch == b' ') {
            return None;
        }
        call.push(ch as char);
    }
    let trimmed = call.trim_end().to_string();
    if trimmed.len() < 2 {
        return None;
    }
    let ssid_byte = raw[6];
    let ssid = (ssid_byte >> 1) & 0x0F;
    let last = (ssid_byte & 0x01) != 0;
    let full = if ssid == 0 {
        trimmed
    } else {
        format!("{trimmed}-{ssid}")
    };
    Some((full, last))
}

/// Try to parse an AX.25 UI frame (`dst + src + [digis...] + 0x03 + 0xF0 + info`),
/// optionally prefixed by a KISS FEND/command byte (`0xC0 0x00` or `0x00`/`0x01`).
pub fn parse_ax25_ui(bytes: &[u8]) -> Option<Ax25UiFrame> {
    // Try offset 0 (bare AX.25), offset 1 (KISS cmd byte), offset 2 (0xC0 + KISS cmd)
    let candidates: &[usize] =
        if bytes.starts_with(&[0xC0, 0x00]) || bytes.starts_with(&[0xC0, 0x01]) {
            &[2, 0]
        } else if bytes.first().copied().is_some_and(|b| b <= 0x01) {
            &[1, 0]
        } else {
            &[0]
        };

    for &start in candidates {
        if let Some(frame) = parse_ax25_ui_at(&bytes[start..]) {
            return Some(frame);
        }
    }
    None
}

fn parse_ax25_ui_at(data: &[u8]) -> Option<Ax25UiFrame> {
    if data.len() < 16 {
        return None;
    }
    let (dst, dst_last) = decode_ax25_addr(&data[0..7])?;
    if dst_last {
        return None; // must have at least dst + src
    }
    let (src, mut last) = decode_ax25_addr(&data[7..14])?;
    let base_src = src.split('-').next().unwrap_or(&src);
    if !callsign_is_valid(base_src) {
        return None;
    }
    let mut pos = 14usize;
    let mut path = Vec::new();
    while !last {
        if pos + 7 > data.len() || path.len() >= 8 {
            return None;
        }
        let (digi, is_last) = decode_ax25_addr(&data[pos..pos + 7])?;
        path.push(digi);
        last = is_last;
        pos += 7;
    }
    // Control (0x03 = UI frame) + PID (0xF0 = no layer 3)
    if pos + 2 > data.len() || data[pos] != 0x03 || data[pos + 1] != 0xF0 {
        return None;
    }
    let raw_info = &data[pos + 2..];
    // Trim optional trailing 0xC0 (KISS FEND) / CR / LF / NUL
    let raw_info = raw_info.strip_suffix(&[0xC0]).unwrap_or(raw_info);
    let info_str: String = raw_info
        .iter()
        .take_while(|&&b| b != 0x00)
        .filter(|&&b| (0x20..=0x7E).contains(&b) || b == b'\r' || b == b'\n')
        .map(|&b| {
            if b == b'\r' || b == b'\n' {
                ' '
            } else {
                b as char
            }
        })
        .collect();
    let info = info_str.trim().to_string();
    if info.is_empty() {
        return None;
    }
    let is_aprs = matches!(
        info.as_bytes().first(),
        Some(b'!' | b'=' | b'/' | b'@' | b':' | b'>' | b';' | b'_' | b'`' | b'\'')
    ) || dst.starts_with("AP");
    Some(Ax25UiFrame {
        src,
        dst,
        path,
        info,
        is_aprs,
    })
}

// ── 3. Winlink B2F protocol detection ────────────────────────────────────────

/// Recognised Winlink B2F session control summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WinlinkSummary {
    pub summary: String,
}

/// Inspect printable ASCII text for standard Winlink B2F protocol lines.
pub fn parse_winlink_b2f(text: &str) -> Option<WinlinkSummary> {
    let mut parts: Vec<String> = Vec::new();
    for raw_line in text.split(['\r', '\n']) {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') && line.contains('-') && line.len() >= 6 {
            // e.g. [RMS Express-1.7.12.0-B2FWIHJM$] or [WL2K-5.0-B2FWIHJM$]
            if line.contains("B2F")
                || line.contains("WL2K")
                || line.contains("RMS")
                || line.contains("Pat")
            {
                parts.push(line.to_string());
            }
        } else if let Some(rest) = line.strip_prefix(";FW:") {
            parts.push(format!("FW:{}", rest.trim()));
        } else if line.starts_with(";PQ:") {
            parts.push("PQ-challenge".to_string());
        } else if let Some(rest) = line.strip_prefix("FC ") {
            // FC EM <mid> <uncomp> <comp> <offset>
            let toks: Vec<&str> = rest.split_whitespace().collect();
            if toks.len() >= 4 {
                parts.push(format!("PROPOSAL {} {} ({}B)", toks[0], toks[1], toks[2]));
            } else {
                parts.push(format!("FC {rest}"));
            }
        } else if let Some(rest) = line.strip_prefix("FS ") {
            if rest
                .chars()
                .all(|c| matches!(c, 'Y' | 'N' | 'D' | 'H' | 'A' | 'E' | '+' | '-'))
                && !rest.is_empty()
            {
                parts.push(format!("FS {rest}"));
            }
        } else if line == "FF" {
            parts.push("FF (no more)".to_string());
        } else if line == "FQ" {
            parts.push("FQ (quit)".to_string());
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(WinlinkSummary {
            summary: parts.join(" · "),
        })
    }
}

// ── 4. Pure-Rust RFC 1951 raw DEFLATE inflater (VARA FILES mode 2) ───────────

const MAX_INFLATE_BYTES: usize = 50_000; // spec §ARQ "FILES (mode 2)" limit

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    fn read_bit(&mut self) -> Option<u32> {
        let byte_idx = self.bit_pos / 8;
        if byte_idx >= self.data.len() {
            return None;
        }
        let bit = ((self.data[byte_idx] >> (self.bit_pos % 8)) & 1) as u32;
        self.bit_pos += 1;
        Some(bit)
    }

    #[inline]
    fn read_bits(&mut self, n: usize) -> Option<u32> {
        let mut val = 0u32;
        for i in 0..n {
            val |= self.read_bit()? << i;
        }
        Some(val)
    }

    fn align_byte(&mut self) {
        let rem = self.bit_pos % 8;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }

    fn read_u16_le(&mut self) -> Option<u16> {
        self.align_byte();
        let idx = self.bit_pos / 8;
        if idx + 2 > self.data.len() {
            return None;
        }
        self.bit_pos += 16;
        Some(u16::from_le_bytes([self.data[idx], self.data[idx + 1]]))
    }

    fn read_bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        self.align_byte();
        let idx = self.bit_pos / 8;
        if idx + n > self.data.len() {
            return None;
        }
        self.bit_pos += n * 8;
        Some(&self.data[idx..idx + n])
    }
}

/// Canonical Huffman table for DEFLATE (lengths `0..=15`).
struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if (len as usize) >= 16 {
                return None;
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..16 {
            offsets[bits] = total;
            total = total.checked_add(counts[bits])?;
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Some(Self { counts, symbols })
    }

    fn decode(&self, r: &mut BitReader<'_>) -> Option<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= r.read_bit()? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return self.symbols.get((index + (code - first)) as usize).copied();
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        None
    }
}

const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [usize; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [usize; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CLEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Inflate a raw RFC 1951 DEFLATE stream (no zlib/gzip wrapper).
pub fn inflate_raw(input: &[u8]) -> Option<Vec<u8>> {
    let mut r = BitReader::new(input);
    let mut out = Vec::new();

    loop {
        let bfinal = r.read_bit()?;
        let btype = r.read_bits(2)?;
        match btype {
            0 => {
                // Stored (uncompressed) block
                let len = r.read_u16_le()? as usize;
                let nlen = r.read_u16_le()?;
                if (len as u16) != !nlen {
                    return None;
                }
                if out.len() + len > MAX_INFLATE_BYTES {
                    return None;
                }
                out.extend_from_slice(r.read_bytes(len)?);
            }
            1 | 2 => {
                let (lit_tbl, dist_tbl) = if btype == 1 {
                    let mut lit_len = [0u8; 288];
                    lit_len[0..=143].fill(8);
                    lit_len[144..=255].fill(9);
                    lit_len[256..=279].fill(7);
                    lit_len[280..=287].fill(8);
                    let dist_len = [5u8; 32];
                    (
                        HuffTable::from_lengths(&lit_len)?,
                        HuffTable::from_lengths(&dist_len)?,
                    )
                } else {
                    let hlit = (r.read_bits(5)? as usize) + 257;
                    let hdist = (r.read_bits(5)? as usize) + 1;
                    let hclen = (r.read_bits(4)? as usize) + 4;
                    if hlit > 286 || hdist > 30 {
                        return None;
                    }
                    let mut clen = [0u8; 19];
                    for i in 0..hclen {
                        clen[CLEN_ORDER[i]] = r.read_bits(3)? as u8;
                    }
                    let clen_tbl = HuffTable::from_lengths(&clen)?;
                    let total_lens = hlit + hdist;
                    let mut lengths = Vec::with_capacity(total_lens);
                    while lengths.len() < total_lens {
                        let sym = clen_tbl.decode(&mut r)?;
                        match sym {
                            0..=15 => lengths.push(sym as u8),
                            16 => {
                                let prev = *lengths.last()?;
                                let rep = (r.read_bits(2)? as usize) + 3;
                                for _ in 0..rep {
                                    lengths.push(prev);
                                }
                            }
                            17 => {
                                let rep = (r.read_bits(3)? as usize) + 3;
                                lengths.resize(lengths.len() + rep, 0);
                            }
                            18 => {
                                let rep = (r.read_bits(7)? as usize) + 11;
                                lengths.resize(lengths.len() + rep, 0);
                            }
                            _ => return None,
                        }
                    }
                    if lengths.len() != total_lens {
                        return None;
                    }
                    (
                        HuffTable::from_lengths(&lengths[..hlit])?,
                        HuffTable::from_lengths(&lengths[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_tbl.decode(&mut r)? as usize;
                    if sym < 256 {
                        if out.len() >= MAX_INFLATE_BYTES {
                            return None;
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length = LEN_BASE[li] + (r.read_bits(LEN_EXTRA[li])? as usize);
                        let di = dist_tbl.decode(&mut r)? as usize;
                        if di >= 30 {
                            return None;
                        }
                        let dist = DIST_BASE[di] + (r.read_bits(DIST_EXTRA[di])? as usize);
                        if dist == 0 || dist > out.len() || out.len() + length > MAX_INFLATE_BYTES {
                            return None;
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return None;
                    }
                }
            }
            _ => return None,
        }
        if bfinal != 0 {
            break;
        }
    }
    Some(out)
}

/// Try to decode a VARA `FILES` (mode 2) chunk at the start of `bytes`.
///
/// Header (2 bytes big-endian): bit 15 = `D` (1 = raw deflate, 0 = raw body),
/// bits 14..0 = body length. Returns `(decoded_bytes, consumed_input_bytes)`.
pub fn try_decode_files_chunk(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    if bytes.len() < 3 {
        return None;
    }
    let hdr = u16::from_be_bytes([bytes[0], bytes[1]]);
    let is_deflate = (hdr & 0x8000) != 0;
    let body_len = (hdr & 0x7FFF) as usize;
    if body_len == 0 || 2 + body_len > bytes.len() {
        return None;
    }
    let body = &bytes[2..2 + body_len];
    if is_deflate {
        let inflated = inflate_raw(body)?;
        Some((inflated, 2 + body_len))
    } else {
        Some((body.to_vec(), 2 + body_len))
    }
}

// ── 5. Unified semantic payload classifier ───────────────────────────────────

/// High-level semantic classification of a decoded VARA HF data frame payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PayloadKind {
    /// VarAC Advanced Beacon (`!20G<GRID><CALL>`).
    VaracBeacon(VaracBeacon),
    /// 7-bit KISS unproto broadcast text (VarAC EmComm / broadcast bulletin).
    Broadcast(String),
    /// AX.25 UI / APRS packet.
    Aprs(Ax25UiFrame),
    /// Winlink B2F protocol control lines (banner, `;FW:`, `FC`, `FS`, `FQ`).
    Winlink(WinlinkSummary),
    /// Readable plaintext (VARA Chat / VarAC QSO text / unproto text).
    ChatText(String),
    /// Compressed or binary payload (summarized cleanly without raw hex spam).
    Bulk { bytes: usize, compressed: bool },
}

fn extract_printable_text(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() {
        return None;
    }
    let printable = bytes
        .iter()
        .filter(|&&b| (0x20..=0x7E).contains(&b) || b == b'\r' || b == b'\n' || b == b'\t')
        .count();
    if printable * 5 < bytes.len() * 4 {
        return None;
    }
    let s: String = bytes
        .iter()
        .map(|&b| match b {
            b'\r' | b'\n' | b'\t' => '\n',
            0x20..=0x7E => b as char,
            _ => ' ',
        })
        .collect();
    if s.trim().is_empty() {
        return None;
    }
    Some(s)
}

/// Collapse internal newlines into single spaces for a clean one-line UI preview.
pub fn flatten_line(s: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(s.len().min(max_chars + 4));
    let mut prev_space = true;
    for ch in s.chars() {
        let is_ws = ch.is_whitespace();
        if is_ws {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
        if out.chars().count() >= max_chars {
            out.push('…');
            break;
        }
    }
    out.trim().to_string()
}

/// Classify a VARA HF data-frame payload into a structured [`PayloadKind`].
pub fn classify_payload(bytes: &[u8], compressed: bool, files_mode: bool) -> PayloadKind {
    if bytes.is_empty() {
        return PayloadKind::Bulk {
            bytes: 0,
            compressed,
        };
    }

    // 1. If session is in FILES (mode 2) or payload looks like a standalone deflate chunk, try inflating
    if !compressed && (files_mode || (bytes.len() >= 6 && (bytes[0] & 0x80) != 0)) {
        if let Some((inflated, consumed)) = try_decode_files_chunk(bytes) {
            // Only accept heuristic deflate when it consumed the whole frame or session is FILES mode
            if files_mode || consumed == bytes.len() {
                if let Some(txt) = extract_printable_text(&inflated) {
                    if let Some(wl) = parse_winlink_b2f(&txt) {
                        return PayloadKind::Winlink(wl);
                    }
                    return PayloadKind::ChatText(flatten_line(&txt, 140));
                }
                return PayloadKind::Bulk {
                    bytes: inflated.len(),
                    compressed: true,
                };
            }
        }
    }

    if compressed {
        // TEXT (mode 1) compressed frame — summarized cleanly without hex dump
        return PayloadKind::Bulk {
            bytes: bytes.len(),
            compressed: true,
        };
    }

    // 2. AX.25 UI / APRS packet (KISS 0x00 / 0x01)
    if let Some(ax) = parse_ax25_ui(bytes) {
        return PayloadKind::Aprs(ax);
    }

    // 3. Printable ASCII (Winlink B2F, VARA Chat, VarAC QSO, plaintext beacons)
    if let Some(txt) = extract_printable_text(bytes) {
        if let Some(b) = parse_varac_beacon(&txt) {
            return PayloadKind::VaracBeacon(b);
        }
        if let Some(wl) = parse_winlink_b2f(&txt) {
            return PayloadKind::Winlink(wl);
        }
        return PayloadKind::ChatText(flatten_line(&txt, 140));
    }

    // 4. 7-bit packed KISS unproto text (VarAC Advanced Beacons & Broadcasts)
    // Strip any unstripped 0x14 terminator tail if present (e.g. non-zero KISS pad)
    let kiss_slice = bytes
        .iter()
        .rposition(|&b| b == 0x14)
        .filter(|&p| p >= 4 && p + 4 >= bytes.len())
        .map(|p| &bytes[..p])
        .unwrap_or(bytes);
    if let Some(txt) = try_unpack_kiss_7bit(kiss_slice) {
        if let Some(b) = parse_varac_beacon(&txt) {
            return PayloadKind::VaracBeacon(b);
        }
        return PayloadKind::Broadcast(flatten_line(&txt, 140));
    }

    // 5. Generic binary payload — never dump raw hex into the UI
    PayloadKind::Bulk {
        bytes: bytes.len(),
        compressed: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_real_40m_varac_beacons() {
        let real_frames: &[(&str, &str, &str)] = &[
            ("2164C23C39CE1B51AD2E236915ED204081020F", "KD6HWZ", "CN86QV"),
            ("2164C24C69AC1AD0972E8B4A35E4204081020F", "KQ4QWH", "FM05PK"),
            ("2164C65C59CE5B438F5A2B39F3ED204081020F", "VE3OOZ", "EN96CG"),
        ];
        for &(hex, want_call, want_grid) in real_frames {
            let bytes: Vec<u8> = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect();
            match classify_payload(&bytes, false, false) {
                PayloadKind::VaracBeacon(b) => {
                    assert_eq!(b.callsign, want_call);
                    assert_eq!(b.grid, want_grid);
                }
                other => panic!("expected VaracBeacon, got {other:?}"),
            }
        }
    }

    #[test]
    fn parse_ax25_aprs_packet() {
        fn enc_addr(call: &str, ssid: u8, last: bool) -> [u8; 7] {
            let mut out = [b' ' << 1; 7];
            for (i, b) in call.bytes().take(6).enumerate() {
                out[i] = b << 1;
            }
            out[6] = 0x60 | ((ssid & 0x0F) << 1) | (last as u8);
            out
        }
        let mut pkt = Vec::new();
        pkt.push(0x00); // KISS port 0
        pkt.extend_from_slice(&enc_addr("APRS", 0, false));
        pkt.extend_from_slice(&enc_addr("W1AW", 7, false));
        pkt.extend_from_slice(&enc_addr("WIDE1", 1, true));
        pkt.push(0x03); // UI
        pkt.push(0xF0); // PID
        pkt.extend_from_slice(b"!4142.88N/07243.62W-VARA HF APRS");

        match classify_payload(&pkt, false, false) {
            PayloadKind::Aprs(ax) => {
                assert_eq!(ax.src, "W1AW-7");
                assert_eq!(ax.dst, "APRS");
                assert_eq!(ax.path, vec!["WIDE1-1"]);
                assert!(ax.is_aprs);
                assert_eq!(ax.info, "!4142.88N/07243.62W-VARA HF APRS");
            }
            other => panic!("expected Aprs, got {other:?}"),
        }
    }

    #[test]
    fn parse_winlink_b2f_lines() {
        let msg =
            b"[RMS Express-1.7.12.0-B2FWIHJM$]\r;FW: N0CALL\rFC EM ABC123456789 1024 612 0\rFS Y\r";
        match classify_payload(msg, false, false) {
            PayloadKind::Winlink(wl) => {
                assert!(wl.summary.contains("RMS Express"));
                assert!(wl.summary.contains("FW:N0CALL"));
                assert!(wl.summary.contains("PROPOSAL EM ABC123456789 (1024B)"));
                assert!(wl.summary.contains("FS Y"));
            }
            other => panic!("expected Winlink, got {other:?}"),
        }
    }

    #[test]
    fn inflate_raw_deflate_fixed_and_dynamic_files_chunk() {
        // 1. Fixed Huffman (btype=1), zlib level=6 wbits=-15
        let deflated: &[u8] = &[
            0xf3, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0x48, 0x2b, 0xca, 0xcf, 0x55, 0x08, 0x73, 0x0c,
            0x72, 0x54, 0xf0, 0x70, 0x53, 0x70, 0xf3, 0xf4, 0x71, 0x0d, 0x56, 0xc8, 0xcd, 0x4f,
            0x49, 0x55, 0x54, 0xf0, 0xc0, 0x2b, 0x0d, 0x00,
        ];
        let inflated = inflate_raw(deflated).expect("raw inflate fixed");
        assert_eq!(
            inflated,
            b"Hello from VARA HF FILES mode! Hello from VARA HF FILES mode!"
        );

        // Wrap in VARA FILES chunk header (D=1 | len)
        let mut chunk = Vec::new();
        let hdr = 0x8000u16 | (deflated.len() as u16);
        chunk.extend_from_slice(&hdr.to_be_bytes());
        chunk.extend_from_slice(deflated);
        match classify_payload(&chunk, false, true) {
            PayloadKind::ChatText(t) => {
                assert_eq!(
                    t,
                    "Hello from VARA HF FILES mode! Hello from VARA HF FILES mode!"
                );
            }
            other => panic!("expected inflated ChatText, got {other:?}"),
        }

        // 2. Dynamic Huffman (btype=2), zlib level=6 wbits=-15
        let dyn_hex = "05c1416ec2400c05d0ab7c2e80a02cba8e2a100b14a1aa82b59571265667ecc8768ab87ddffb5924200182333550a7e4cde154c4f0146da2bfe81c419511ac09fb63c763f81e70bd600bd18af256ea32e1bacd732745e1b9513226ebab738498eef17942618c87afe17683282ee3e9b8c3dd6da54a29a630c5c7019d933d2081ea4c893495ba245e920b9abda026c1202d8874d38a90aad40234b9456034cf0543679789405a70dedc56deff03";
        let dyn_bytes: Vec<u8> = (0..dyn_hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&dyn_hex[i..i + 2], 16).unwrap())
            .collect();
        let dyn_out = inflate_raw(&dyn_bytes).expect("raw inflate dynamic");
        assert_eq!(
            dyn_out,
            b"This is a real amateur radio Winlink message sent over VARA HF using dynamic Huffman deflate compression. 73 de N0CALL in FN31! Propagation on 20 meters is great tonight with low noise and strong signals across North America and Europe."
        );
    }

    #[test]
    fn binary_payload_summarized_without_hex_spam() {
        let bin: Vec<u8> = (0u8..200).collect();
        match classify_payload(&bin, false, false) {
            PayloadKind::Bulk {
                bytes: 200,
                compressed: false,
            } => {}
            other => panic!("expected Bulk, got {other:?}"),
        }
    }
}
