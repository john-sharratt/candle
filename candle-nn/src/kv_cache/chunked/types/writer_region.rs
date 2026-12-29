//! The writer boundary of a sequence, and the marks a compaction leaves on its
//! cached decode buffer.
//!
//! Chunks below the boundary are shared prefix history and are never extended.
//! Chunks at or above it are written by the decode kernel. A compaction moves
//! pieces of either: the gids follow by themselves, and the buffer's entries that
//! hold an address that moved are marked, because a count-preserving move would
//! otherwise hand the next forward addresses that now hold other data. A sealed
//! partial that the paged stores cannot write moves the boundary past it.

use super::*;
#[cfg(feature = "cuda")]
use crate::kv_cache::chunked::gid_pool::MovedPieces;

impl SequenceState {
    #[inline]
    pub(crate) fn writer_start_idx(&self) -> usize {
        self.writer_start_idx
    }

    #[inline]
    pub(crate) fn set_writer_start_idx(&mut self, idx: usize) {
        // Which chunk is the writer — the one entry whose length is the
        // offset-derived one — follows the boundary, and every chunk between
        // the old writer and the new is full, its entry what it was. So a
        // moved boundary marks the cached decode buffer stale from the writer
        // it was serialised with; the sync re-serialises from the lower of that
        // and the writer as it then stands, wherever later edits leave it.
        if idx != self.writer_start_idx {
            self.gpu_chunks.mark_stale_from(self.gpu_chunks.write_idx());
        }
        self.writer_start_idx = idx;
    }

    /// The first chunk not yet handed to a gap. See `gap_cursor`.
    #[inline]
    pub(crate) fn gap_cursor(&self) -> usize {
        self.gap_cursor
    }

    /// Record that every chunk before `cursor` has been handed to a gap.
    #[inline]
    pub(crate) fn set_gap_cursor(&mut self, cursor: usize) {
        self.gap_cursor = cursor;
    }

    /// Move the writer boundary past every chunk in the writer region the
    /// paged stores cannot write, answering whether it moved.
    ///
    /// A chunk sealed into a quantized format is read-only whatever room it
    /// has left — `store_kv_chunk_arena` writes nothing into it — so above the
    /// boundary the first such chunk with room is taken for the writer and
    /// swallows the next write without a fault. Below the boundary it is what
    /// every sealed partial tail is: a gap the next write steps over.
    pub(crate) fn seal_unwritable_writer_region(&mut self) -> bool {
        let last = (self.writer_start_idx..self.chunks.len())
            .rev()
            .find(|&i| !self.chunks[i].takes_writes());
        match last {
            Some(i) => {
                self.set_writer_start_idx(i + 1);
                true
            }
            None => false,
        }
    }

    /// The places of this slot's blocks whose entry in the cached decode buffer names a
    /// piece of `moved` by its address, ascending: a block with a record, whose header
    /// holds the record's, when that moved; and a block without one, whose heads stand
    /// inline, when any band of it did. A block whose bands moved under a record that
    /// stayed is none of them: the card rewrote the record.
    ///
    /// Reads only, so every slot can be searched at once.
    #[cfg(feature = "cuda")]
    pub(in super::super) fn moved_places(&self, moved: &MovedPieces) -> Vec<usize> {
        if !self.has_decode_gpu_chunks() {
            return Vec::new();
        }
        self.chunks
            .iter()
            .enumerate()
            .filter(|(_, cw)| match &cw.meta {
                Some(record) => moved.contains(record.gid()),
                None => cw.gids.as_slice().iter().any(|g| moved.contains(g)),
            })
            .map(|(idx, _)| idx)
            .collect()
    }

    /// Have the next sync serialise the blocks at `places` ([`Self::moved_places`])
    /// again.
    ///
    /// The cached buffer is reused whenever the chunk COUNT agrees and nothing is marked
    /// (`sync_decode_gpu_chunks`), and a move changes no count, so an entry left unmarked
    /// would hand the next forward the address its block has left. That does not fault:
    /// every address in the reservation is mapped, and it reads whatever stands there
    /// now. A move leaves the block's span, and so every other entry, as it was.
    #[cfg(feature = "cuda")]
    pub(in super::super) fn mark_moved(&mut self, places: &[usize]) {
        for &idx in places {
            self.gpu_chunks.mark_entry_stale(idx, &self.chunks[idx]);
        }
    }
}
