//! JA4: a TLS client's fingerprint, read from its ClientHello (FoxIO's JA4
//! specification, `github.com/FoxIO-LLC/ja4`).
//!
//! `t13d1516h2_8daaf6152771_e5627efa2ab1` reads as: TLS over TCP, 1.3, a server
//! name sent, 15 cipher suites, 16 extensions, ALPN `h2`; then the first twelve
//! hex digits of the SHA-256 of the sorted cipher suites, and of the sorted
//! extensions (less the server name and ALPN) followed by the signature
//! algorithms in the order sent. GREASE values are left out everywhere. It
//! names the client *software* — a browser build, curl, a Python library, a
//! scanner — whatever address it comes from.
//!
//! Read on the gateway's own TLS entrance, where a client's handshake ends.
//! Traffic through Cloudflare ends the visitor's TLS at the edge, and the
//! handshake the entrance sees is the edge's own: one JA4 for nearly every
//! visitor (16,594 of 16,809 requests on 2026-12-16). So the door keeps a JA4
//! only for a request from a peer that is not a Cloudflare edge — a ban on the
//! edge's would refuse everyone — and [`super::ja4h`] fingerprints every
//! request instead.

use sha2::{Digest, Sha256};

/// A request's TLS fingerprint, carried on the request by the entrance that
/// read it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ja4(pub String);

/// A ClientHello read apart: what JA4 is computed from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hello {
    pub version: u16,
    pub ciphers: Vec<u16>,
    pub extensions: Vec<u16>,
    pub alpn: Option<Vec<u8>>,
    pub sig_algs: Vec<u16>,
}

/// The first TLS record of a connection, as a ClientHello; `None` for
/// anything else, or a record cut short.
pub fn parse_client_hello(record: &[u8]) -> Option<Hello> {
    // Record: type 22 (handshake), version, length.
    if record.len() < 5 || record[0] != 0x16 {
        return None;
    }
    let len = u16::from_be_bytes([record[3], record[4]]) as usize;
    let mut r = Reader(record.get(5..5 + len)?);
    // Handshake: type 1 (ClientHello), 24-bit length.
    if r.u8()? != 0x01 {
        return None;
    }
    let body_len = r.u24()?;
    let mut h = Reader(r.take(body_len)?);
    let legacy_version = h.u16()?;
    h.take(32)?; // random
    let sid = h.u8()? as usize;
    h.take(sid)?;
    let cs_len = h.u16()? as usize;
    let mut cs = Reader(h.take(cs_len)?);
    let mut ciphers = Vec::new();
    while let Some(c) = cs.u16() {
        ciphers.push(c);
    }
    let comp = h.u8()? as usize;
    h.take(comp)?;
    let mut extensions = Vec::new();
    let mut version = legacy_version;
    let mut alpn = None;
    let mut sig_algs = Vec::new();
    if let Some(ext_len) = h.u16() {
        let mut ex = Reader(h.take(ext_len as usize)?);
        while let Some(kind) = ex.u16() {
            let n = ex.u16()? as usize;
            let mut data = Reader(ex.take(n)?);
            extensions.push(kind);
            match kind {
                // supported_versions: the highest real one.
                0x002b => {
                    let list = data.u8()? as usize;
                    let mut v = Reader(data.take(list)?);
                    while let Some(ver) = v.u16() {
                        if !is_grease(ver) && ver > version {
                            version = ver;
                        }
                    }
                }
                // ALPN: the first protocol.
                0x0010 => {
                    data.u16()?;
                    let first = data.u8()? as usize;
                    alpn = Some(data.take(first)?.to_vec());
                }
                0x000d => {
                    let list = data.u16()? as usize;
                    let mut s = Reader(data.take(list)?);
                    while let Some(alg) = s.u16() {
                        sig_algs.push(alg);
                    }
                }
                _ => {}
            }
        }
    }
    Some(Hello {
        version,
        ciphers,
        extensions,
        alpn,
        sig_algs,
    })
}

impl Hello {
    /// The fingerprint, over TCP (`t`).
    pub fn ja4(&self) -> Ja4 {
        let (a, b, c) = self.parts();
        Ja4(format!("{a}_{}_{}", hash12(&b), hash12(&c)))
    }

    /// The fingerprint's three parts before the last two are hashed.
    pub fn parts(&self) -> (String, String, String) {
        let ciphers: Vec<u16> = self
            .ciphers
            .iter()
            .copied()
            .filter(|c| !is_grease(*c))
            .collect();
        let exts: Vec<u16> = self
            .extensions
            .iter()
            .copied()
            .filter(|e| !is_grease(*e))
            .collect();
        let sni = if exts.contains(&0x0000) { 'd' } else { 'i' };
        let a = format!(
            "t{}{sni}{:02}{:02}{}",
            version_code(self.version),
            ciphers.len().min(99),
            exts.len().min(99),
            alpn_code(self.alpn.as_deref())
        );
        let mut sorted_ciphers = ciphers.clone();
        sorted_ciphers.sort_unstable();
        let b = hex_list(&sorted_ciphers);
        let mut sorted_exts: Vec<u16> = exts
            .into_iter()
            .filter(|e| *e != 0x0000 && *e != 0x0010)
            .collect();
        sorted_exts.sort_unstable();
        let sigs: Vec<u16> = self
            .sig_algs
            .iter()
            .copied()
            .filter(|s| !is_grease(*s))
            .collect();
        let c = if sigs.is_empty() {
            hex_list(&sorted_exts)
        } else {
            format!("{}_{}", hex_list(&sorted_exts), hex_list(&sigs))
        };
        (a, b, c)
    }
}

/// GREASE values (RFC 8701): `0x?a?a` with both bytes equal.
fn is_grease(v: u16) -> bool {
    (v & 0x0f0f) == 0x0a0a && (v >> 8) == (v & 0xff)
}

fn version_code(v: u16) -> &'static str {
    match v {
        0x0304 => "13",
        0x0303 => "12",
        0x0302 => "11",
        0x0301 => "10",
        0x0300 => "s3",
        0x0002 => "s2",
        0xfeff => "d1",
        0xfefd => "d2",
        0xfefc => "d3",
        _ => "00",
    }
}

/// The first ALPN's first and last characters; their hex digits when either
/// is not alphanumeric; `00` with none.
fn alpn_code(alpn: Option<&[u8]>) -> String {
    let Some(v) = alpn.filter(|v| !v.is_empty()) else {
        return "00".to_string();
    };
    let (first, last) = (v[0], v[v.len() - 1]);
    if first.is_ascii_alphanumeric() && last.is_ascii_alphanumeric() {
        format!("{}{}", first as char, last as char)
    } else {
        let hex: String = v.iter().map(|b| format!("{b:02x}")).collect();
        let cs: Vec<char> = hex.chars().collect();
        format!("{}{}", cs[0], cs[cs.len() - 1])
    }
}

fn hex_list(v: &[u16]) -> String {
    v.iter()
        .map(|x| format!("{x:04x}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// The first twelve hex digits of `s`'s SHA-256; twelve zeros for nothing.
pub fn hash12(s: &str) -> String {
    if s.is_empty() {
        return "000000000000".to_string();
    }
    let d = Sha256::digest(s.as_bytes());
    d.iter().take(6).map(|b| format!("{b:02x}")).collect()
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Some(head)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }
    fn u16(&mut self) -> Option<u16> {
        self.take(2).map(|b| u16::from_be_bytes([b[0], b[1]]))
    }
    fn u24(&mut self) -> Option<usize> {
        self.take(3)
            .map(|b| ((b[0] as usize) << 16) | ((b[1] as usize) << 8) | b[2] as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ClientHello built field by field: GREASE cipher and extension, two
    /// real ciphers, SNI, ALPN `h2`, supported_versions offering 1.3,
    /// signature algorithms, and one more extension.
    fn hello() -> Vec<u8> {
        let mut exts = Vec::new();
        let mut ext = |kind: u16, data: &[u8]| {
            exts.extend_from_slice(&kind.to_be_bytes());
            exts.extend_from_slice(&(data.len() as u16).to_be_bytes());
            exts.extend_from_slice(data);
        };
        ext(0x1a1a, &[]); // GREASE
        ext(0x0000, &[0, 6, 0, 0, 3, b'a', b'.', b'b']); // SNI
        ext(0x0010, &[0, 3, 2, b'h', b'2']); // ALPN h2
        ext(0x002b, &[4, 0x0a, 0x0a, 0x03, 0x04]); // versions: GREASE, 1.3
        ext(0x000d, &[0, 4, 0x04, 0x03, 0x08, 0x04]); // sig algs
        ext(0x0017, &[]); // extended master secret
        let mut body = Vec::new();
        body.extend_from_slice(&[0x03, 0x03]); // legacy 1.2
        body.extend_from_slice(&[0u8; 32]);
        body.push(0); // no session id
        body.extend_from_slice(&[0, 6, 0x2a, 0x2a, 0x13, 0x02, 0x13, 0x01]); // GREASE, 1302, 1301
        body.extend_from_slice(&[1, 0]); // compression: null
        body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        body.extend_from_slice(&exts);
        let mut hs = vec![0x01];
        hs.extend_from_slice(&[0, (body.len() >> 8) as u8, body.len() as u8]);
        hs.extend_from_slice(&body);
        let mut rec = vec![0x16, 0x03, 0x01];
        rec.extend_from_slice(&(hs.len() as u16).to_be_bytes());
        rec.extend_from_slice(&hs);
        rec
    }

    #[test]
    fn a_hello_reads_apart() {
        let h = parse_client_hello(&hello()).unwrap();
        assert_eq!(h.version, 0x0304);
        assert_eq!(h.ciphers, vec![0x2a2a, 0x1302, 0x1301]);
        assert_eq!(
            h.extensions,
            vec![0x1a1a, 0x0000, 0x0010, 0x002b, 0x000d, 0x0017]
        );
        assert_eq!(h.alpn.as_deref(), Some(&b"h2"[..]));
        assert_eq!(h.sig_algs, vec![0x0403, 0x0804]);
    }

    /// The parts, exactly as the specification builds them before hashing.
    #[test]
    fn the_parts_are_the_specifications() {
        let (a, b, c) = parse_client_hello(&hello()).unwrap().parts();
        assert_eq!(a, "t13d0205h2");
        assert_eq!(b, "1301,1302");
        assert_eq!(c, "000d,0017,002b_0403,0804");
        let j = parse_client_hello(&hello()).unwrap().ja4();
        assert_eq!(j.0, format!("t13d0205h2_{}_{}", hash12(&b), hash12(&c)));
    }

    #[test]
    fn hash12_is_the_head_of_sha256() {
        // SHA-256("abc") = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
        assert_eq!(hash12("abc"), "ba7816bf8f01");
        assert_eq!(hash12(""), "000000000000");
    }

    #[test]
    fn grease_is_both_bytes_alike_ending_a() {
        assert!(is_grease(0x0a0a));
        assert!(is_grease(0xfafa));
        assert!(!is_grease(0x0a1a));
        assert!(!is_grease(0x1301));
    }

    #[test]
    fn alpn_codes() {
        assert_eq!(alpn_code(Some(b"http/1.1")), "h1");
        assert_eq!(alpn_code(None), "00");
        assert_eq!(alpn_code(Some(&[0xab, 0x01])), "a1");
    }

    #[test]
    fn what_is_not_a_hello_is_none() {
        assert_eq!(parse_client_hello(b"GET / HTTP/1.1\r\n"), None);
        let mut cut = hello();
        cut.truncate(40);
        assert_eq!(parse_client_hello(&cut), None);
    }
}
