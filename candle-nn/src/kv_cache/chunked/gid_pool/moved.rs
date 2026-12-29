//! The pieces a compaction moved, for whoever keeps an address of one.
//!
//! A gid needs no telling: it reads its piece's place. What a slice header holds
//! is an address, so each block of every live slot is asked whether a piece its
//! header names by address has moved. The pieces are named by small integers, so
//! the set is a bit each and an answer is one load.

use super::ChunkGid;

/// A set of pieces.
#[derive(Debug, Default)]
pub struct MovedPieces {
    words: Vec<u64>,
}

impl MovedPieces {
    pub fn insert(&mut self, gid: &ChunkGid) {
        let Some(name) = gid.name() else {
            return;
        };
        let (word, bit) = (name as usize / 64, 1u64 << (name % 64));
        if word >= self.words.len() {
            self.words.resize(word + 1, 0);
        }
        self.words[word] |= bit;
    }

    #[inline]
    pub fn contains(&self, gid: &ChunkGid) -> bool {
        gid.name().is_some_and(|name| {
            self.words
                .get(name as usize / 64)
                .is_some_and(|w| w >> (name % 64) & 1 == 1)
        })
    }
}
