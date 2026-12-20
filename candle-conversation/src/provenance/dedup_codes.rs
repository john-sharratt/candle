//! A turn's dedup codes as the substrate keeps them (`docs/gallery_dedup.md`
//! §2.2): the `DedupCodes` record's payload.
//!
//! Little-endian: magic `PDC1`, the codebook's id (u64), the identity of the
//! `WideQSig` record the codes name — its origin and oseq (u64 each) — the
//! token count (u32), then a u16 code a token. The codes are a turn's only
//! while both still hold: the codebook named is the one installed, and the
//! window named is the stream's current one.

use crate::persistence::identity::RecordIdentity;

/// The payload's first bytes.
const MAGIC: &[u8; 4] = b"PDC1";

/// Bytes before the codes.
const HEAD: usize = 4 + 8 + 8 + 8 + 4;

/// A sealed window's codes, named at its seal before its record has an
/// identity: they become a [`DedupCodes`] record once the window's is minted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedCodes {
    /// The codebook's id.
    pub book: u64,
    pub codes: Vec<u16>,
}

impl SealedCodes {
    /// The `DedupCodes` payload naming the window record `window`.
    pub fn payload_for(&self, window: RecordIdentity) -> Vec<u8> {
        DedupCodes::new(self.book, window, self.codes.clone()).encode()
    }
}

/// One turn's codes: what named them, which window they name, and a code a
/// token of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DedupCodes {
    /// The codebook's id ([`crate::provenance::gallery_arena::Codebook::id`]).
    pub book: u64,
    /// The origin and oseq of the `WideQSig` record named.
    pub window: (u64, u64),
    pub codes: Vec<u16>,
}

impl DedupCodes {
    /// The codes `codes` name of the window record `window` under the
    /// codebook `book`.
    pub fn new(book: u64, window: RecordIdentity, codes: Vec<u16>) -> Self {
        Self {
            book,
            window: (window.origin, window.oseq),
            codes,
        }
    }

    /// Whether these are the codes of the window record `window` under the
    /// codebook `book`.
    pub fn name(&self, book: u64, window: RecordIdentity) -> bool {
        self.book == book && self.window == (window.origin, window.oseq)
    }

    /// The record's payload.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEAD + 2 * self.codes.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.book.to_le_bytes());
        out.extend_from_slice(&self.window.0.to_le_bytes());
        out.extend_from_slice(&self.window.1.to_le_bytes());
        out.extend_from_slice(&(self.codes.len() as u32).to_le_bytes());
        for c in &self.codes {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out
    }

    /// Bytes of the payload's head: what [`Self::head`] reads.
    pub const HEAD_BYTES: usize = HEAD;

    /// What a payload's first [`Self::HEAD_BYTES`] say: the codebook, the
    /// window record named, and the token count — enough to judge the codes
    /// current or stale without reading them.
    pub fn head(bytes: &[u8]) -> Option<(u64, (u64, u64), usize)> {
        if bytes.len() < HEAD || &bytes[..4] != MAGIC {
            return None;
        }
        let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
        let n = u32::from_le_bytes(bytes[28..32].try_into().expect("4 bytes")) as usize;
        Some((u64_at(4), (u64_at(12), u64_at(20)), n))
    }

    /// The codes a payload holds, or why it holds none.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let (book, window, n) = Self::head(bytes)
            .ok_or_else(|| format!("{} bytes that are not dedup codes", bytes.len()))?;
        if bytes.len() != HEAD + 2 * n {
            return Err(format!(
                "dedup codes of {n} tokens in {} bytes, not {}",
                bytes.len(),
                HEAD + 2 * n
            ));
        }
        Ok(Self {
            book,
            window,
            codes: bytes[HEAD..]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(origin: u64, oseq: u64) -> RecordIdentity {
        RecordIdentity {
            origin,
            oseq,
            ..RecordIdentity::NONE
        }
    }

    /// **Codes encode to exactly these bytes and back**: codebook 0x0102,
    /// window (7, 9), codes 1 and 0x0F00.
    #[test]
    fn codes_encode_to_their_bytes_and_back() {
        let codes = DedupCodes::new(0x0102, window(7, 9), vec![1, 0x0F00]);
        let bytes = codes.encode();
        let mut expect = b"PDC1".to_vec();
        expect.extend_from_slice(&[2, 1, 0, 0, 0, 0, 0, 0]);
        expect.extend_from_slice(&[7, 0, 0, 0, 0, 0, 0, 0]);
        expect.extend_from_slice(&[9, 0, 0, 0, 0, 0, 0, 0]);
        expect.extend_from_slice(&[2, 0, 0, 0]);
        expect.extend_from_slice(&[1, 0, 0, 0x0F]);
        assert_eq!(bytes, expect);
        assert_eq!(DedupCodes::decode(&bytes).unwrap(), codes);
        assert_eq!(
            DedupCodes::head(&bytes[..DedupCodes::HEAD_BYTES]),
            Some((0x0102, (7, 9), 2))
        );
    }

    /// **Codes name one window under one codebook**: another codebook, or a
    /// rewritten window (a later oseq, or another origin's), is not theirs.
    #[test]
    fn codes_name_one_window_under_one_codebook() {
        let codes = DedupCodes::new(5, window(7, 9), vec![3]);
        assert!(codes.name(5, window(7, 9)));
        assert!(!codes.name(6, window(7, 9)));
        assert!(!codes.name(5, window(7, 10)));
        assert!(!codes.name(5, window(8, 9)));
    }

    /// A payload of another kind, a short one, or one whose length is not its
    /// count's is refused.
    #[test]
    fn a_malformed_payload_is_refused() {
        let bytes = DedupCodes::new(1, window(1, 1), vec![1, 2]).encode();
        assert!(DedupCodes::decode(&bytes[..bytes.len() - 1]).is_err());
        assert!(DedupCodes::decode(b"PSV2").is_err());
        let mut long = bytes.clone();
        long.extend_from_slice(&[0, 0]);
        assert!(DedupCodes::decode(&long).is_err());
    }
}
