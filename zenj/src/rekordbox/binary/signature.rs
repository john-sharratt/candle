//! A byte signature for the code that reaches a global: the instruction that
//! loads it and those after it, with every byte a rebuild may change left
//! open (`??`), and where in it the RIP-relative displacement is.
//!
//! ```text
//! 48 8B 05 ?? ?? ?? ?? 48 8B 48 20 @3:7
//! ```
//!
//! `@3:7` says the displacement is the four bytes from offset 3 and the
//! instruction holding it ends at offset 7, so the global is at the match's
//! RVA + 7 + the displacement.

use std::fmt;

/// A pattern of fixed and open bytes, and where its displacement is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature {
    pub bytes: Vec<Option<u8>>,
    /// The displacement's offset in the pattern.
    pub disp: usize,
    /// Where the instruction holding it ends.
    pub end: usize,
}

impl fmt::Display for Signature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in &self.bytes {
            match b {
                Some(b) => write!(f, "{b:02X} ")?,
                None => f.write_str("?? ")?,
            }
        }
        write!(f, "@{}:{}", self.disp, self.end)
    }
}

impl Signature {
    pub fn parse(text: &str) -> Result<Signature, String> {
        let mut bytes = Vec::new();
        let mut at = None;
        for word in text.split_whitespace() {
            if let Some(spot) = word.strip_prefix('@') {
                let (d, e) = spot
                    .split_once(':')
                    .ok_or_else(|| format!("`{word}` is not @disp:end in `{text}`"))?;
                let n = |v: &str| {
                    v.parse::<usize>()
                        .map_err(|_| format!("`{word}` is not @disp:end in `{text}`"))
                };
                at = Some((n(d)?, n(e)?));
            } else if word == "??" {
                bytes.push(None);
            } else {
                bytes.push(Some(
                    u8::from_str_radix(word, 16)
                        .map_err(|_| format!("`{word}` is no byte in `{text}`"))?,
                ));
            }
        }
        let (disp, end) = at.ok_or_else(|| format!("`{text}` names no @disp:end"))?;
        if disp + 4 > end || end > bytes.len() {
            return Err(format!("`{text}`: its displacement is not inside it"));
        }
        Ok(Signature { bytes, disp, end })
    }

    fn matches_at(&self, code: &[u8], at: usize) -> bool {
        self.bytes
            .iter()
            .zip(&code[at..at + self.bytes.len()])
            .all(|(p, c)| p.is_none_or(|p| p == *c))
    }

    /// The offsets in `code` it matches at, at most `limit` of them.
    pub fn find(&self, code: &[u8], limit: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let n = self.bytes.len();
        if n == 0 || code.len() < n {
            return out;
        }
        let Some((anchor, first)) = self
            .bytes
            .iter()
            .enumerate()
            .find_map(|(i, b)| b.map(|b| (i, b)))
        else {
            return out;
        };
        let mut from = anchor;
        let last = code.len() - n + anchor;
        while from <= last {
            let Some(hit) = code[from..=last].iter().position(|&c| c == first) else {
                break;
            };
            let at = from + hit - anchor;
            if self.matches_at(code, at) {
                out.push(at);
                if out.len() >= limit {
                    break;
                }
            }
            from += hit + 1;
        }
        out
    }

    /// The global reached by the match at offset `at` of `code`, a section
    /// loaded at `code_rva`.
    pub fn target(&self, code: &[u8], code_rva: u32, at: usize) -> u32 {
        let d = at + self.disp;
        let disp = i32::from_le_bytes([code[d], code[d + 1], code[d + 2], code[d + 3]]);
        (i64::from(code_rva) + (at + self.end) as i64 + i64::from(disp)) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "48 8B 05 ?? ?? ?? ?? 48 8B 48 20 @3:7";

    #[test]
    fn a_signature_reads_and_writes_back() {
        let s = Signature::parse(TEXT).unwrap();
        assert_eq!(
            s.bytes,
            vec![
                Some(0x48),
                Some(0x8B),
                Some(0x05),
                None,
                None,
                None,
                None,
                Some(0x48),
                Some(0x8B),
                Some(0x48),
                Some(0x20)
            ]
        );
        assert_eq!((s.disp, s.end), (3, 7));
        assert_eq!(s.to_string(), TEXT);
        assert_eq!(
            Signature::parse("48 8B @5:9").unwrap_err(),
            "`48 8B @5:9`: its displacement is not inside it"
        );
        assert_eq!(
            Signature::parse("48 ZZ @0:4").unwrap_err(),
            "`ZZ` is no byte in `48 ZZ @0:4`"
        );
    }

    /// **A signature finds its code and the global it reaches**, wherever
    /// the rebuild moved both: here the load at 0x1003 reaches 0x6000.
    #[test]
    fn a_signature_finds_the_global() {
        let s = Signature::parse(TEXT).unwrap();
        let code = [
            0xCC, 0x48, 0x8B, // a partial match
            0x48, 0x8B, 0x05, 0xF6, 0x4F, 0x00, 0x00, 0x48, 0x8B, 0x48, 0x20, //
            0xC3,
        ];
        assert_eq!(s.find(&code, 4), vec![3]);
        assert_eq!(s.target(&code, 0x1000, 3), 0x6000);
        assert!(s.find(&code[..13], 4).is_empty());
    }
}
