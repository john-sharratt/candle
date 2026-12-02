//! One token's version-2 signature, 256 bytes, and a stored history of them
//! (`docs/provenance_signature_v2.md` §2).
//!
//! | bytes | holds |
//! |---|---|
//! | `0` | `e_G`, the token's scale |
//! | `1..7` | `e_{l,h}`, each head's scale relative to G, layer-major |
//! | `8..12` | the token id, u32 little-endian |
//! | `12..16` | zero |
//! | `16 + 16·l ..` | layer `l`'s 128 level bits, group `g` at byte `g / 8`, bit `g % 8` |
//! | `64 + 64·l + 32·h ..` | layer `l`, head `h`'s 256 signs, place `p` at byte `p / 8`, bit `p % 8`; set ⇔ `q ≥ 0` |
//!
//! A history is a 16-byte header — `PSV2`, the token count (u32), the
//! parameters' stamp (u64) — then the records in token order.

use super::params::{SigParams, LEVEL_GROUPS, SIG_LAYERS};
use super::scale::decode_scale;

/// Bytes a record.
pub const SIG_BYTES: usize = 256;

/// Where the level bits start.
pub const LEVELS_AT: usize = 16;

/// Where the signs start.
pub const SIGNS_AT: usize = LEVELS_AT + SIG_LAYERS * LEVEL_GROUPS / 8;

/// Bytes of one head's signs.
pub const HEAD_SIGN_BYTES: usize = 32;

/// A history's magic.
const MAGIC: &[u8; 4] = b"PSV2";

/// A history's header bytes.
pub const HISTORY_HEADER: usize = 16;

/// One token's signature.
#[derive(Clone, PartialEq, Eq)]
pub struct SigRecord(pub [u8; SIG_BYTES]);

impl std::fmt::Debug for SigRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SigRecord(token {}, e_G {})", self.token(), self.0[0])
    }
}

impl Default for SigRecord {
    fn default() -> Self {
        Self([0; SIG_BYTES])
    }
}

impl SigRecord {
    /// The token scale's byte.
    pub fn e_g(&self) -> u8 {
        self.0[0]
    }

    /// Head `h` of layer `l`'s scale byte.
    pub fn e_head(&self, l: usize, h: usize) -> u8 {
        self.0[1 + 2 * l + h]
    }

    /// The token id the signature was taken at.
    pub fn token(&self) -> u32 {
        u32::from_le_bytes(self.0[8..12].try_into().expect("4 bytes"))
    }

    /// Layer `l`'s level bit for group `g`.
    pub fn level(&self, l: usize, g: usize) -> bool {
        self.0[LEVELS_AT + 16 * l + g / 8] >> (g % 8) & 1 == 1
    }

    /// The sign at place `p` of head `h` of layer `l`: true ⇔ `q ≥ 0`.
    pub fn sign(&self, l: usize, h: usize, p: usize) -> bool {
        self.0[SIGNS_AT + 64 * l + HEAD_SIGN_BYTES * h + p / 8] >> (p % 8) & 1 == 1
    }

    /// The stored value at a place, `s · (1 + L)`: one of −2, −1, 1, 2.
    pub fn value(&self, params: &SigParams, l: usize, h: usize, p: usize) -> i8 {
        let mag = 1 + i8::from(self.level(l, params.layout.group_of(p)));
        if self.sign(l, h, p) {
            mag
        } else {
            -mag
        }
    }

    /// Head `h` of layer `l`'s magnitude, `G · r_{l,h}`.
    pub fn head_scale(&self, l: usize, h: usize) -> f32 {
        decode_scale(self.e_g()) * decode_scale(self.e_head(l, h))
    }

    /// The reconstruction at a place: `G · r_{l,h} · (1 + L) · s`.
    pub fn reconstruct(&self, params: &SigParams, l: usize, h: usize, p: usize) -> f32 {
        self.head_scale(l, h) * self.value(params, l, h, p) as f32
    }
}

/// A history's bytes, stamped with `params`.
pub fn encode_history(params: &SigParams, sigs: &[SigRecord]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HISTORY_HEADER + sigs.len() * SIG_BYTES);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(sigs.len() as u32).to_le_bytes());
    out.extend_from_slice(&params.stamp().to_le_bytes());
    for s in sigs {
        out.extend_from_slice(&s.0);
    }
    out
}

/// A history's stamp, or `None` for bytes that are not one.
pub fn history_stamp(bytes: &[u8]) -> Option<u64> {
    if bytes.len() < HISTORY_HEADER || &bytes[0..4] != MAGIC {
        return None;
    }
    Some(u64::from_le_bytes(
        bytes[8..16].try_into().expect("8 bytes"),
    ))
}

/// Why a history could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HistoryError {
    /// Not a version-2 history.
    NotAHistory,
    /// Signed under other parameters: its stamp, and the reader's.
    OtherParams { stamp: u64, expected: u64 },
    /// Shorter than its count says.
    Truncated { tokens: usize, bytes: usize },
}

/// A history's records, when it was signed under `params`.
pub fn decode_history(params: &SigParams, bytes: &[u8]) -> Result<Vec<SigRecord>, HistoryError> {
    let stamp = history_stamp(bytes).ok_or(HistoryError::NotAHistory)?;
    let expected = params.stamp();
    if stamp != expected {
        return Err(HistoryError::OtherParams { stamp, expected });
    }
    decode_records(bytes)
}

/// A history's token count, or `None` for bytes that are not one. `bytes`
/// need hold no more than the header.
pub fn history_len(bytes: &[u8]) -> Option<usize> {
    history_stamp(bytes)?;
    Some(u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes")) as usize)
}

/// A history's records, whatever its stamp — for a reader that has checked
/// the stamp itself.
pub fn decode_records(bytes: &[u8]) -> Result<Vec<SigRecord>, HistoryError> {
    let tokens = history_len(bytes).ok_or(HistoryError::NotAHistory)?;
    if bytes.len() < HISTORY_HEADER + tokens * SIG_BYTES {
        return Err(HistoryError::Truncated {
            tokens,
            bytes: bytes.len(),
        });
    }
    Ok(bytes[HISTORY_HEADER..HISTORY_HEADER + tokens * SIG_BYTES]
        .chunks_exact(SIG_BYTES)
        .map(|c| SigRecord(c.try_into().expect("256 bytes")))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::super::params::GroupLayout;
    use super::*;

    fn params() -> SigParams {
        let ident: Vec<u16> = (0..256).collect();
        SigParams {
            layers: [15, 43, 47],
            capture: [3, 10, 11],
            n_kv_head: 2,
            head_dim: 256,
            layout: GroupLayout::of(256, 32).unwrap(),
            order: [ident.clone(), ident.clone(), ident],
            massive: [vec![], vec![], vec![]],
            tau: 1.5,
        }
    }

    /// **The layout is where the table says**: 16 + 48 + 192 bytes.
    #[test]
    fn the_layout_is_where_the_table_says() {
        assert_eq!(SIGNS_AT, 64);
        assert_eq!(SIGNS_AT + 3 * 64, SIG_BYTES);
        let mut r = SigRecord::default();
        r.0[0] = 160;
        r.0[1 + 2 * 2 + 1] = 112; // layer 2, head 1
        r.0[8..12].copy_from_slice(&151_643u32.to_le_bytes());
        r.0[LEVELS_AT + 16 + 12] = 0b0000_0100; // layer 1, group 98
        r.0[SIGNS_AT + 64 * 2 + 32 + 7] = 0b1000_0000; // layer 2, head 1, place 63
        assert_eq!(r.e_g(), 160);
        assert_eq!(r.e_head(2, 1), 112);
        assert_eq!(r.token(), 151_643);
        assert!(r.level(1, 98) && !r.level(1, 97) && !r.level(0, 98));
        assert!(r.sign(2, 1, 63) && !r.sign(2, 0, 63) && !r.sign(2, 1, 62));
        let p = params();
        // Place 63 is the second half of rotary pair 31: group 31, level clear.
        assert_eq!(r.value(&p, 2, 1, 63), 1);
        assert_eq!(r.value(&p, 2, 1, 62), -1);
        // Places 136..140 are four 98 of layer 1: set, so ±2.
        assert_eq!(r.value(&p, 1, 0, 136), -2);
        // G = 4, r = ½: the head's scale is 2, its values ±2 and ±4.
        assert_eq!(r.head_scale(2, 1), 2.0);
        assert_eq!(r.reconstruct(&p, 2, 1, 63), 2.0);
        assert_eq!(r.reconstruct(&p, 2, 1, 62), -2.0);
    }

    /// **A history round-trips, and refuses another model's or a short one.**
    #[test]
    fn a_history_round_trips_and_refuses_strangers() {
        let p = params();
        let mut a = SigRecord::default();
        a.0[0] = 1;
        let mut b = SigRecord::default();
        b.0[255] = 0xAB;
        let bytes = encode_history(&p, &[a.clone(), b.clone()]);
        assert_eq!(bytes.len(), 16 + 512);
        assert_eq!(&bytes[0..8], &[b'P', b'S', b'V', b'2', 2, 0, 0, 0]);
        assert_eq!(&bytes[8..16], &p.stamp().to_le_bytes());
        assert_eq!(decode_history(&p, &bytes), Ok(vec![a, b]));

        let mut other = p.clone();
        other.tau = 1.25;
        assert_eq!(
            decode_history(&other, &bytes),
            Err(HistoryError::OtherParams {
                stamp: p.stamp(),
                expected: other.stamp()
            })
        );
        assert_eq!(
            decode_history(&p, &bytes[..300]),
            Err(HistoryError::Truncated {
                tokens: 2,
                bytes: 300
            })
        );
        assert_eq!(decode_history(&p, b"WQS5"), Err(HistoryError::NotAHistory));
    }
}
