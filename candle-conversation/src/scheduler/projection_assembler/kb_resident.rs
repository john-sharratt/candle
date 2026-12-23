//! The knowledge-base sections a slot keeps resident beside its range, and
//! how the hit declaration names them (`docs/placed_section_layout.md` §3.4,
//! §3.5).
//!
//! A section is sealed whole, with one index page over all its tokens, so a
//! resident section out of scope is one pooled round under the section's round
//! ([`RoundKey::of_section`]), and the shadow scan rates it at every step.

use std::collections::HashSet;

use candle_transformers::models::hit_layers::PooledRound;
use candle_transformers::models::piece_key::PieceKey;

use crate::files::scope::Candidate;
use crate::files::{FileKey, SectionKey};
use crate::projection::rounds::RoundKey;
use crate::projection::SectionId;

/// One resident section: its key, its member, its tokens, its file and first
/// line, and the key of its index page — `None` where the slot's pool holds
/// none, so the shadow scan does not rate it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in super::super) struct KbResident {
    pub(in super::super) key: SectionKey,
    pub(in super::super) id: SectionId,
    pub(in super::super) tokens: usize,
    pub(in super::super) file: FileKey,
    pub(in super::super) first: u32,
    pub(in super::super) head: bool,
    pub(in super::super) page: Option<PieceKey>,
}

impl KbResident {
    /// The section as a candidate to enter the range.
    pub(in super::super) fn candidate(&self) -> Candidate {
        Candidate {
            key: self.key,
            tokens: self.tokens,
            file: self.file,
            first: self.first,
            head: self.head,
        }
    }
}

/// Every resident section `placed` does not hold, as pooled rounds for the
/// declaration and the keys they count under, in residency order.
pub(in super::super) fn kb_pooled_rounds(
    resident: &[KbResident],
    placed: &HashSet<SectionKey>,
) -> (Vec<RoundKey>, Vec<PooledRound>) {
    let mut keys = Vec::new();
    let mut rounds = Vec::new();
    for r in resident.iter().filter(|r| !placed.contains(&r.key)) {
        let Some(piece) = r.page else {
            continue;
        };
        keys.push(RoundKey::of_section(r.key));
        rounds.push(PooledRound {
            piece,
            positions: 0..r.tokens,
        });
    }
    (keys, rounds)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A resident section out of scope is one pooled round over its tokens;
    /// a placed one, or one with no page pooled, is none.**
    #[test]
    fn a_resident_section_is_one_pooled_round() {
        let (p, q) = (PieceKey::of(b"a page"), PieceKey::of(b"b page"));
        let of = |key: u64, tokens: usize, page: Option<PieceKey>| KbResident {
            key: SectionKey(key),
            id: SectionId::new(10 + key as u32),
            tokens,
            file: FileKey(key),
            first: 1,
            head: false,
            page,
        };
        let resident = [of(1, 70, Some(p)), of(2, 20, Some(q)), of(3, 30, None)];
        let (keys, rounds) = kb_pooled_rounds(&resident, &HashSet::from([SectionKey(2)]));
        assert_eq!(keys, vec![RoundKey::of_section(SectionKey(1))]);
        assert_eq!(
            rounds,
            vec![PooledRound {
                piece: p,
                positions: 0..70
            }]
        );
    }
}
