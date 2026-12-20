//! A turn's signatures as the arena receives them: already decoded, or a stored
//! window it decodes only when the turn has to be uploaded.

use super::super::sig_v2::record::SIGNS_AT;
use super::super::sig_v2::{SigRecord, SIG_BYTES};
use super::super::SigWindow;

/// Words of a token's signs at every signed layer: 3 layers × 64 bytes.
pub const SIGN_WORDS_PER_TOKEN: usize = (SIG_BYTES - SIGNS_AT) / 8;

/// The sign words of records already read ([`TurnSigs::record_bytes`]),
/// token-major, [`SIGN_WORDS_PER_TOKEN`] a token.
pub fn sign_words_of(records: &[u8]) -> Vec<u64> {
    let mut out = Vec::with_capacity(records.len() / SIG_BYTES * SIGN_WORDS_PER_TOKEN);
    for r in records.chunks_exact(SIG_BYTES) {
        out.extend(
            r[SIGNS_AT..SIG_BYTES]
                .chunks_exact(8)
                .map(|w| u64::from_le_bytes(w.try_into().expect("8 bytes"))),
        );
    }
    out
}

/// The whole window of one turn, handed to the arena for residency.
///
/// A resident turn whose fingerprint still matches is a hit and reads nothing
/// from here but its length, so a scan over an [`Encoded`](Self::Encoded)
/// gallery that is already on the device decodes nothing at all.
#[derive(Clone, Copy, Debug)]
pub enum TurnSigs<'a> {
    /// Signatures the caller already holds decoded.
    Decoded(&'a [SigRecord]),
    /// A stored window, decoded for the length of an upload.
    Encoded(&'a SigWindow),
}

impl TurnSigs<'_> {
    /// Tokens in the turn.
    pub fn len(&self) -> usize {
        match self {
            Self::Decoded(s) => s.len(),
            Self::Encoded(w) => w.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The turn's dedup codes under the codebook `book`, when the substrate
    /// keeps codes naming its window under it (`docs/gallery_dedup.md` §2.2).
    /// Signatures handed over decoded have none kept.
    pub fn codes_under(&self, book: u64) -> Option<Vec<u16>> {
        match self {
            Self::Decoded(_) => None,
            Self::Encoded(w) => w.codes_under(book),
        }
    }

    /// Run `f` over the turn's decoded records. A stored window is decoded for
    /// the call and dropped after it.
    pub fn with_decoded<R>(&self, f: impl FnOnce(&[SigRecord]) -> R) -> R {
        match self {
            Self::Decoded(s) => f(s),
            Self::Encoded(w) => f(&w.decode()),
        }
    }

    /// The turn's sign bits, token-major, [`SIGN_WORDS_PER_TOKEN`] words a
    /// token — every head's signs at every signed layer, what the dedup
    /// codebook names a token by.
    pub fn sign_words(&self) -> Vec<u64> {
        sign_words_of(&self.record_bytes())
    }

    /// The turn's records as raw bytes, token-major, [`SIG_BYTES`] a token —
    /// what a page transposition reads, without a record a token.
    pub fn record_bytes(&self) -> Vec<u8> {
        match self {
            Self::Encoded(w) => w.record_bytes(),
            Self::Decoded(s) => {
                let mut out = Vec::with_capacity(s.len() * SIG_BYTES);
                for r in *s {
                    out.extend_from_slice(&r.0);
                }
                out
            }
        }
    }
}

impl<'a> From<&'a [SigRecord]> for TurnSigs<'a> {
    fn from(sigs: &'a [SigRecord]) -> Self {
        Self::Decoded(sigs)
    }
}

impl<'a> From<&'a Vec<SigRecord>> for TurnSigs<'a> {
    fn from(sigs: &'a Vec<SigRecord>) -> Self {
        Self::Decoded(sigs)
    }
}

impl<'a> From<&'a SigWindow> for TurnSigs<'a> {
    fn from(window: &'a SigWindow) -> Self {
        Self::Encoded(window)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::provenance::sig_v2::{encode_history, models::qwen4exp};

    fn sig(fill: u8) -> SigRecord {
        SigRecord([fill; SIG_BYTES])
    }

    /// Both forms of one turn report the same length and hand the same
    /// records and bytes to an upload.
    #[test]
    fn decoded_and_encoded_forms_of_a_turn_agree() {
        let sigs = vec![sig(1), sig(2), sig(3)];
        let window = SigWindow::new(Arc::from(encode_history(&qwen4exp::params(), &sigs))).unwrap();
        for form in [TurnSigs::from(&sigs), TurnSigs::from(&window)] {
            assert_eq!(form.len(), 3);
            assert_eq!(form.with_decoded(<[SigRecord]>::to_vec), sigs);
            let bytes = form.record_bytes();
            assert_eq!(bytes.len(), 3 * SIG_BYTES);
            assert_eq!(
                (bytes[0], bytes[SIG_BYTES], bytes[3 * SIG_BYTES - 1]),
                (1, 2, 3)
            );
        }
    }

    /// **A token's sign words are its record's signs**, 24 words a token,
    /// read from byte 64 on.
    #[test]
    fn sign_words_are_the_records_signs() {
        let mut a = sig(0);
        a.0[SIGNS_AT] = 0x11;
        a.0[SIG_BYTES - 1] = 0x22;
        let sigs = vec![a, sig(3)];
        let words = TurnSigs::from(&sigs).sign_words();
        assert_eq!(SIGN_WORDS_PER_TOKEN, 24);
        assert_eq!(words.len(), 48);
        assert_eq!(words[0], 0x11);
        assert_eq!(words[23], 0x22 << 56);
        assert_eq!(words[24], u64::from_le_bytes([3; 8]));
    }
}
