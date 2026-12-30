//! APRS 1.01 payload parser and Maidenhead grid square converter.
//!
//! Handles the packet types seen every day on 30 m HF APRS and 2 m FM APRS:
//! * Uncompressed position reports (`!`, `=`, `/`, `@`)
//! * Compressed base-91 position reports
//! * Mic-E position reports (`` ` ``, `'`) — the majority of 2 m HT/mobile traffic
//! * Objects (`;`) and Items (`)`)
//! * Messages (`:`), Status (`>`), Weather (`_`), Telemetry (`T`), Third-party (`}`)

use super::frame::Ax25Frame;

/// Decoded geographic position.
#[derive(Debug, Clone, PartialEq)]
pub struct AprsPosition {
    /// Latitude in decimal degrees (`-90.0..=90.0`, North positive).
    pub lat: f64,
    /// Longitude in decimal degrees (`-180.0..=180.0`, East positive).
    pub lon: f64,
    /// 6-character Maidenhead grid square (e.g. `"FN42gv"`).
    pub grid: String,
    /// APRS symbol table selector (`'/'`, `'\\'`, or overlay char).
    pub symbol_table: char,
    /// APRS symbol code.
    pub symbol_code: char,
    /// Optional course in degrees (`1..=360`).
    pub course_deg: Option<u16>,
    /// Optional speed in knots.
    pub speed_kt: Option<u16>,
}

/// High-level classification of an APRS UI payload.
#[derive(Debug, Clone, PartialEq)]
pub enum AprsKind {
    Position,
    MicE {
        status: &'static str,
    },
    Object {
        name: String,
        live: bool,
    },
    Item {
        name: String,
        live: bool,
    },
    Message {
        addressee: String,
        text: String,
        msg_no: Option<String>,
    },
    Status {
        text: String,
    },
    Weather,
    Telemetry,
    ThirdParty,
    Other,
}

/// Parsed APRS summary attached to an [`Ax25Frame`].
#[derive(Debug, Clone, PartialEq)]
pub struct AprsPacket {
    pub kind: AprsKind,
    pub position: Option<AprsPosition>,
    pub comment: String,
}

/// Convert WGS84 `(lat, lon)` in decimal degrees to a 6-character Maidenhead
/// locator (e.g. `(42.3601, -71.0589)` → `Some("FN42li")`).
pub fn latlon_to_grid(lat: f64, lon: f64) -> Option<String> {
    if !lat.is_finite()
        || !lon.is_finite()
        || !(-90.0..=90.0).contains(&lat)
        || !(-180.0..=180.0).contains(&lon)
    {
        return None;
    }
    // Clamp slightly away from the +90 / +180 boundary so indices stay in-range.
    let adj_lon = (lon + 180.0).clamp(0.0, 359.999_999);
    let adj_lat = (lat + 90.0).clamp(0.0, 179.999_999);

    let f_lon = (adj_lon / 20.0).floor() as u8;
    let f_lat = (adj_lat / 10.0).floor() as u8;

    let rem_lon = adj_lon - (f_lon as f64) * 20.0;
    let rem_lat = adj_lat - (f_lat as f64) * 10.0;

    let s_lon = (rem_lon / 2.0).floor() as u8;
    let s_lat = rem_lat.floor() as u8;

    let rem_lon2 = rem_lon - (s_lon as f64) * 2.0;
    let rem_lat2 = rem_lat - (s_lat as f64);

    let sub_lon = (rem_lon2 * 12.0).floor().min(23.0) as u8;
    let sub_lat = (rem_lat2 * 24.0).floor().min(23.0) as u8;

    let mut out = String::with_capacity(6);
    out.push((b'A' + f_lon) as char);
    out.push((b'A' + f_lat) as char);
    out.push((b'0' + s_lon) as char);
    out.push((b'0' + s_lat) as char);
    out.push((b'a' + sub_lon) as char);
    out.push((b'a' + sub_lat) as char);
    Some(out)
}

/// Attempt to parse an APRS payload from a verified [`Ax25Frame`].
/// Returns `None` for non-UI/non-APRS frames or empty info fields.
pub fn parse_aprs(frame: &Ax25Frame) -> Option<AprsPacket> {
    if !frame.is_aprs_ui() || frame.info.is_empty() {
        return None;
    }
    let info = &frame.info;
    let dti = info[0];
    match dti {
        b'!' | b'=' => {
            // `!` / `=` without timestamp; body starts at info[1..].
            if let Some((pos, comment)) = parse_position_body(&info[1..]) {
                Some(AprsPacket {
                    kind: AprsKind::Position,
                    position: Some(pos),
                    comment,
                })
            } else {
                Some(AprsPacket {
                    kind: AprsKind::Other,
                    position: None,
                    comment: clean_ascii(&info[1..]),
                })
            }
        }
        b'/' | b'@' => {
            // `/` / `@` with 7-byte timestamp (`DDHHMMz` / `HHMMSSh` / `MMDDHHMM`).
            let body = if info.len() > 8 { &info[8..] } else { &[][..] };
            if let Some((pos, comment)) = parse_position_body(body) {
                Some(AprsPacket {
                    kind: AprsKind::Position,
                    position: Some(pos),
                    comment,
                })
            } else {
                Some(AprsPacket {
                    kind: AprsKind::Other,
                    position: None,
                    comment: clean_ascii(&info[1..]),
                })
            }
        }
        b'`' | b'\'' => parse_mic_e(frame),
        b';' => parse_object(info),
        b')' => parse_item(info),
        b':' => parse_message(info),
        b'>' => Some(AprsPacket {
            kind: AprsKind::Status {
                text: clean_ascii(&info[1..]),
            },
            position: None,
            comment: String::new(),
        }),
        b'_' => Some(AprsPacket {
            kind: AprsKind::Weather,
            position: None,
            comment: clean_ascii(&info[1..]),
        }),
        b'T' => Some(AprsPacket {
            kind: AprsKind::Telemetry,
            position: None,
            comment: clean_ascii(&info[1..]),
        }),
        b'}' => Some(AprsPacket {
            kind: AprsKind::ThirdParty,
            position: None,
            comment: clean_ascii(&info[1..]),
        }),
        _ => None,
    }
}

/// Format a decoded [`Ax25Frame`] (with optional [`AprsPacket`]) into a single
/// compact, readable line for the UI decode log.
pub fn format_summary(frame: &Ax25Frame, aprs: Option<&AprsPacket>) -> String {
    let hdr = if frame.digis.is_empty() {
        format!(
            "{}>{}",
            frame.src.display_no_star(),
            frame.dest.display_no_star()
        )
    } else {
        format!(
            "{}>{},{}",
            frame.src.display_no_star(),
            frame.dest.display_no_star(),
            frame.path_string()
        )
    };
    let Some(pkt) = aprs else {
        return frame.to_tnc2();
    };
    match &pkt.kind {
        AprsKind::Message {
            addressee,
            text,
            msg_no,
        } => {
            if let Some(n) = msg_no {
                format!("{hdr} MSG → {addressee} #{n}: {text}")
            } else {
                format!("{hdr} MSG → {addressee}: {text}")
            }
        }
        AprsKind::Status { text } => format!("{hdr} STATUS: {text}"),
        AprsKind::Object { name, live } => {
            let tag = if *live { "OBJ" } else { "KILL-OBJ" };
            fmt_with_pos(
                &format!("{hdr} {tag} {name}"),
                pkt.position.as_ref(),
                &pkt.comment,
            )
        }
        AprsKind::Item { name, live } => {
            let tag = if *live { "ITEM" } else { "KILL-ITEM" };
            fmt_with_pos(
                &format!("{hdr} {tag} {name}"),
                pkt.position.as_ref(),
                &pkt.comment,
            )
        }
        AprsKind::MicE { status } => {
            let prefix = if status.is_empty() {
                hdr
            } else {
                format!("{hdr} [{status}]")
            };
            fmt_with_pos(&prefix, pkt.position.as_ref(), &pkt.comment)
        }
        AprsKind::Position => fmt_with_pos(&hdr, pkt.position.as_ref(), &pkt.comment),
        AprsKind::Weather => format!("{hdr} WX {}", pkt.comment),
        AprsKind::Telemetry => format!("{hdr} TLM {}", pkt.comment),
        AprsKind::ThirdParty => format!("{hdr} 3P {}", pkt.comment),
        AprsKind::Other => frame.to_tnc2(),
    }
}

fn fmt_with_pos(prefix: &str, pos: Option<&AprsPosition>, comment: &str) -> String {
    let mut out = prefix.to_string();
    if let Some(p) = pos {
        let ns = if p.lat >= 0.0 { 'N' } else { 'S' };
        let ew = if p.lon >= 0.0 { 'E' } else { 'W' };
        out.push_str(&format!(
            " {} {:.4}{ns} {:.4}{ew}",
            p.grid,
            p.lat.abs(),
            p.lon.abs()
        ));
        if let (Some(c), Some(s)) = (p.course_deg, p.speed_kt) {
            if s > 0 || c > 0 {
                out.push_str(&format!(" {c:03}°/{s}kt"));
            }
        }
    }
    if !comment.is_empty() {
        out.push_str(" — ");
        out.push_str(comment);
    }
    out
}

fn clean_ascii(bytes: &[u8]) -> String {
    bytes
        .iter()
        .copied()
        .filter(|&b| (0x20..=0x7E).contains(&b))
        .map(|b| b as char)
        .collect::<String>()
        .trim()
        .to_string()
}

/// Parse either an uncompressed (`DDMM.hhN/DDDMM.hhW...`) or compressed
/// (`<symtab><4-byte lat><4-byte lon><sym><cs><t>...`) APRS position body.
fn parse_position_body(body: &[u8]) -> Option<(AprsPosition, String)> {
    if body.is_empty() {
        return None;
    }
    if body[0].is_ascii_digit() {
        parse_uncompressed_pos(body)
    } else {
        parse_compressed_pos(body)
    }
}

fn parse_uncompressed_pos(body: &[u8]) -> Option<(AprsPosition, String)> {
    // Format: `DDMM.hhN` (8) + sym_table (1) + `DDDMM.hhW` (9) + sym_code (1) = 19 bytes.
    if body.len() < 19 {
        return None;
    }
    let lat = parse_aprs_lat(&body[0..8])?;
    let symbol_table = body[8] as char;
    let lon = parse_aprs_lon(&body[9..18])?;
    let symbol_code = body[18] as char;
    let grid = latlon_to_grid(lat, lon)?;

    let rest = &body[19..];
    let (course_deg, speed_kt, comment_slice) = parse_course_speed(rest);
    Some((
        AprsPosition {
            lat,
            lon,
            grid,
            symbol_table,
            symbol_code,
            course_deg,
            speed_kt,
        },
        clean_ascii(comment_slice),
    ))
}

fn parse_aprs_lat(b: &[u8]) -> Option<f64> {
    if b.len() != 8 || b[4] != b'.' {
        return None;
    }
    let deg = parse_digits(&b[0..2])? as f64;
    // APRS allows space-padded position ambiguity in minutes/hundredths.
    let min_int = parse_digits_ambig(&b[2..4])? as f64;
    let min_frac = parse_digits_ambig(&b[5..7])? as f64;
    let hemi = b[7].to_ascii_uppercase();
    let sign = match hemi {
        b'N' => 1.0,
        b'S' => -1.0,
        _ => return None,
    };
    let val = deg + (min_int + min_frac / 100.0) / 60.0;
    if val <= 90.0 { Some(sign * val) } else { None }
}

fn parse_aprs_lon(b: &[u8]) -> Option<f64> {
    if b.len() != 9 || b[5] != b'.' {
        return None;
    }
    let deg = parse_digits(&b[0..3])? as f64;
    let min_int = parse_digits_ambig(&b[3..5])? as f64;
    let min_frac = parse_digits_ambig(&b[6..8])? as f64;
    let hemi = b[8].to_ascii_uppercase();
    let sign = match hemi {
        b'E' => 1.0,
        b'W' => -1.0,
        _ => return None,
    };
    let val = deg + (min_int + min_frac / 100.0) / 60.0;
    if val <= 180.0 { Some(sign * val) } else { None }
}

fn parse_digits(b: &[u8]) -> Option<u32> {
    let mut v = 0u32;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v * 10 + (c - b'0') as u32;
    }
    Some(v)
}

fn parse_digits_ambig(b: &[u8]) -> Option<u32> {
    let mut v = 0u32;
    for &c in b {
        let d = if c.is_ascii_digit() {
            (c - b'0') as u32
        } else if c == b' ' {
            5 // midpoint of ambiguous digit
        } else {
            return None;
        };
        v = v * 10 + d;
    }
    Some(v)
}

fn parse_course_speed(rest: &[u8]) -> (Option<u16>, Option<u16>, &[u8]) {
    if rest.len() >= 7 && rest[3] == b'/' {
        if let (Some(c), Some(s)) = (parse_digits(&rest[0..3]), parse_digits(&rest[4..7])) {
            if c <= 360 {
                return (Some(c as u16), Some(s as u16), &rest[7..]);
            }
        }
    }
    (None, None, rest)
}

/// Base-91 compressed APRS position (13 bytes: `[symtab, y1..y4, x1..x4, sym, c, s, t]`).
fn parse_compressed_pos(body: &[u8]) -> Option<(AprsPosition, String)> {
    if body.len() < 13 {
        return None;
    }
    let sym_tab = body[0];
    if sym_tab != b'/'
        && sym_tab != b'\\'
        && !sym_tab.is_ascii_uppercase()
        && !sym_tab.is_ascii_digit()
    {
        return None;
    }
    let b91 = |slice: &[u8]| -> Option<u32> {
        let mut acc = 0u32;
        for &c in slice {
            if !(33..=124).contains(&c) {
                return None;
            }
            acc = acc.checked_mul(91)?.checked_add((c - 33) as u32)?;
        }
        Some(acc)
    };
    let y = b91(&body[1..5])?;
    let x = b91(&body[5..9])?;
    let lat = 90.0 - (y as f64) / 380_926.0;
    let lon = -180.0 + (x as f64) / 190_463.0;
    let grid = latlon_to_grid(lat, lon)?;
    let symbol_code = body[9] as char;
    let comment = clean_ascii(&body[13..]);
    Some((
        AprsPosition {
            lat,
            lon,
            grid,
            symbol_table: sym_tab as char,
            symbol_code,
            course_deg: None,
            speed_kt: None,
        },
        comment,
    ))
}

/// APRS 1.01 Mic-E decoder (`info[0]` is `` ` `` or `'`).
fn parse_mic_e(frame: &Ax25Frame) -> Option<AprsPacket> {
    if frame.info.len() < 9 {
        return None;
    }
    let dest = &frame.dest.raw_call;
    let mut lat_digits = [0u8; 6];
    let mut bits = [0u8; 6];
    let mut custom = false;

    for i in 0..6 {
        let c = dest[i];
        match c {
            b'0'..=b'9' => {
                lat_digits[i] = c - b'0';
                bits[i] = 0;
            }
            b'A'..=b'J' => {
                lat_digits[i] = c - b'A';
                bits[i] = 1;
                if i < 3 {
                    custom = true;
                }
            }
            b'K' => {
                lat_digits[i] = 5;
                bits[i] = 1;
                if i < 3 {
                    custom = true;
                }
            }
            b'L' => {
                lat_digits[i] = 5;
                bits[i] = 0;
            }
            b'P'..=b'Y' => {
                lat_digits[i] = c - b'P';
                bits[i] = 1;
            }
            b'Z' => {
                lat_digits[i] = 5;
                bits[i] = 1;
            }
            _ => return None,
        }
    }

    let lat_deg = (lat_digits[0] * 10 + lat_digits[1]) as f64;
    let lat_min = (lat_digits[2] * 10 + lat_digits[3]) as f64;
    let lat_hun = (lat_digits[4] * 10 + lat_digits[5]) as f64;
    let mut lat = lat_deg + (lat_min + lat_hun / 100.0) / 60.0;
    if bits[3] == 0 {
        lat = -lat;
    }

    let lon_offset = if bits[4] != 0 { 100i32 } else { 0 };
    let west = bits[5] != 0;

    let d_raw = frame.info[1].checked_sub(28)? as i32;
    let mut lon_deg = d_raw + lon_offset;
    if (180..=189).contains(&lon_deg) {
        lon_deg -= 80;
    } else if (190..=199).contains(&lon_deg) {
        lon_deg -= 190;
    }
    if !(0..=179).contains(&lon_deg) {
        return None;
    }

    let mut lon_min = frame.info[2].checked_sub(28)? as i32;
    if lon_min >= 60 {
        lon_min -= 60;
    }
    let lon_hun = frame.info[3].checked_sub(28)? as i32;
    if !(0..=59).contains(&lon_min) || !(0..=99).contains(&lon_hun) {
        return None;
    }
    let mut lon = (lon_deg as f64) + ((lon_min as f64) + (lon_hun as f64) / 100.0) / 60.0;
    if west {
        lon = -lon;
    }
    let grid = latlon_to_grid(lat, lon)?;

    let sp = frame.info[4].checked_sub(28)? as i32;
    let dc = frame.info[5].checked_sub(28)? as i32;
    let se = frame.info[6].checked_sub(28)? as i32;
    let mut speed_kt = sp * 10 + dc / 10;
    if speed_kt >= 800 {
        speed_kt -= 800;
    }
    let mut course_deg = (dc % 10) * 100 + se;
    if course_deg >= 400 {
        course_deg -= 400;
    }

    let symbol_code = frame.info[7] as char;
    let symbol_table = frame.info[8] as char;

    let msg_code = (bits[0] << 2) | (bits[1] << 1) | bits[2];
    let status = match (custom, msg_code) {
        (_, 0) => "Emergency",
        (false, 7) => "Off Duty",
        (false, 6) => "En Route",
        (false, 5) => "In Service",
        (false, 4) => "Returning",
        (false, 3) => "Committed",
        (false, 2) => "Special",
        (false, 1) => "Priority",
        (true, 7) => "Custom-0",
        (true, 6) => "Custom-1",
        (true, 5) => "Custom-2",
        (true, 4) => "Custom-3",
        (true, 3) => "Custom-4",
        (true, 2) => "Custom-5",
        (true, 1) => "Custom-6",
        _ => "",
    };

    Some(AprsPacket {
        kind: AprsKind::MicE { status },
        position: Some(AprsPosition {
            lat,
            lon,
            grid,
            symbol_table,
            symbol_code,
            course_deg: (0..=360).contains(&course_deg).then_some(course_deg as u16),
            speed_kt: (0..=999).contains(&speed_kt).then_some(speed_kt as u16),
        }),
        comment: clean_ascii(&frame.info[9..]),
    })
}

fn parse_object(info: &[u8]) -> Option<AprsPacket> {
    // `;` + 9-byte name + (`*` live or `_` killed) + 7-byte timestamp + position.
    if info.len() < 18 {
        return None;
    }
    let name = clean_ascii(&info[1..10]);
    let live = match info[10] {
        b'*' => true,
        b'_' => false,
        _ => return None,
    };
    let body = &info[18..];
    let (pos, comment) = match parse_position_body(body) {
        Some((p, c)) => (Some(p), c),
        None => (None, clean_ascii(body)),
    };
    Some(AprsPacket {
        kind: AprsKind::Object { name, live },
        position: pos,
        comment,
    })
}

fn parse_item(info: &[u8]) -> Option<AprsPacket> {
    // `)` + 3..=9-byte name + (`!` live or `_` killed) + position.
    let end = info[1..]
        .iter()
        .take(10)
        .position(|&b| b == b'!' || b == b'_')?;
    let name = clean_ascii(&info[1..1 + end]);
    let live = info[1 + end] == b'!';
    let body = &info[2 + end..];
    let (pos, comment) = match parse_position_body(body) {
        Some((p, c)) => (Some(p), c),
        None => (None, clean_ascii(body)),
    };
    Some(AprsPacket {
        kind: AprsKind::Item { name, live },
        position: pos,
        comment,
    })
}

fn parse_message(info: &[u8]) -> Option<AprsPacket> {
    // `:` + 9-byte addressee + `:` + message text (optional `{msgno`).
    if info.len() < 11 || info[10] != b':' {
        return None;
    }
    let addressee = clean_ascii(&info[1..10]);
    let rest = clean_ascii(&info[11..]);
    let (text, msg_no) = match rest.rsplit_once('{') {
        Some((t, n)) if !n.is_empty() && n.len() <= 5 => (t.to_string(), Some(n.to_string())),
        _ => (rest, None),
    };
    Some(AprsPacket {
        kind: AprsKind::Message {
            addressee,
            text,
            msg_no,
        },
        position: None,
        comment: String::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maidenhead_grid_conversion_matches_reference() {
        // W1AW Newington, CT ≈ 41.7147 N, 72.7272 W → FN31pr
        assert_eq!(latlon_to_grid(41.7147, -72.7272).as_deref(), Some("FN31pr"));
        // Greenwich 51.4779 N, 0.0015 W → IO91xl
        assert_eq!(latlon_to_grid(51.4779, -0.0015).as_deref(), Some("IO91xl"));
        // Out of range rejected.
        assert_eq!(latlon_to_grid(95.0, 0.0), None);
    }

    #[test]
    fn parses_uncompressed_position_and_course_speed() {
        let f = Ax25Frame::build_ui(
            "W1AW-9",
            "APRS",
            &["WIDE1-1"],
            b"!4142.88N/07243.63W>090/045Mobile on I-84",
        )
        .unwrap();
        let pkt = parse_aprs(&f).unwrap();
        assert_eq!(pkt.kind, AprsKind::Position);
        let pos = pkt.position.as_ref().unwrap();
        assert!((pos.lat - 41.7147).abs() < 0.001);
        assert!((pos.lon - (-72.7272)).abs() < 0.001);
        assert_eq!(pos.grid, "FN31pr");
        assert_eq!(pos.course_deg, Some(90));
        assert_eq!(pos.speed_kt, Some(45));
        assert_eq!(pkt.comment, "Mobile on I-84");
    }

    #[test]
    fn parses_mic_e_packet() {
        // APRS 1.01 spec example: dest = "S32U6T" → 33°25.64' N, +0 lon offset, West.
        // S=3(1), 3=3(0), 2=2(0), U=5(N), 6=6(+0), T=4(W).
        // Info: ` + lon=112°07.74'W → d=112+28=140(0x8C) wait: 112 < 118 → offset=100, d=12+28=40('(').
        // Let's use dest = "S32UWT" (W = 7 with bit=1 → +100 lon offset, T = 4 with bit=1 → West):
        // lat = 33° 25.74' N.
        // lon = 112° 07.74' W: d = 12+28 = 40 ('('), m = 7+28 = 35 ('#'), h = 74+28 = 102 ('f').
        // speed = 20 kt (sp=2 -> 30, dc=0 -> 28), course = 251 deg (dc=0+2 -> 30? dc=2 -> 30, se=51 -> 79 'O').
        // Actually speed = sp*10 + dc/10 = 20 (sp=2 -> 30, dc=2 -> 30 -> 20 kt), course = (2%10)*100 + 51 = 251.
        let info = [b'`', 40, 35, 102, 30, 30, 79, b'>', b'/', b'H', b'i'];
        let f = Ax25Frame::build_ui("K7ABC-9", "S32UWT", &[], &info).unwrap();
        let pkt = parse_aprs(&f).unwrap();
        assert_eq!(
            pkt.kind,
            AprsKind::MicE {
                status: "Returning"
            }
        );
        let pos = pkt.position.as_ref().unwrap();
        assert!((pos.lat - (33.0 + 25.74 / 60.0)).abs() < 0.001);
        assert!((pos.lon - (-(112.0 + 7.74 / 60.0))).abs() < 0.001);
        assert_eq!(pos.speed_kt, Some(20));
        assert_eq!(pos.course_deg, Some(251));
        assert_eq!(pkt.comment, "Hi");
    }

    #[test]
    fn parses_aprs_message_with_number() {
        let f =
            Ax25Frame::build_ui("N1ABC", "APRS", &[], b":W1AW     :Hello from hl2-rs{42").unwrap();
        let pkt = parse_aprs(&f).unwrap();
        assert_eq!(
            pkt.kind,
            AprsKind::Message {
                addressee: "W1AW".into(),
                text: "Hello from hl2-rs".into(),
                msg_no: Some("42".into()),
            }
        );
    }
}
