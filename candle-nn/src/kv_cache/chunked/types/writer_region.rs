//! The writer boundary of a sequence, and the compaction rewrite that relocates
//! its blocks without leaving the cached decode buffer stale.
//!
//! Chunks below the boundary are shared prefix history and are never extended.
//! Chunks at or above it are written by the decode kernel. Compaction rewrites
//! the gids and invalidates the cached buffer inside the same method, because a
//! count-preserving move would otherwise hand the next forward addresses that
//! now hold other data. A writer-owned chunk that carries a record is skipped
//! rather than rewritten, and it is reported so that a path breaking the
//! invariant announces itself. A sealed partial that the paged stores cannot
//! write moves the boundary past it.

use super::*;
#[cfg(feature = "cuda")]
use crate::kv_cache::chunked::compact_map::{CompactionMap, Sweep};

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

    /// The places of this slot's blocks a pass that moved `map` has anything to say
    /// to, ascending: those naming a band or a record that moved, and the writer's
    /// own that carry a record ([`Self::rewrite_for_compaction`] reports them).
    ///
    /// **Reads only, so every slot is searched at once.** A slot's table names every
    /// block it attends, the shared knowledge base's among them, so 32 conversations
    /// name the same blocks 32 times over: 2.2 million of them on BlackWorld
    /// (2026-12-28), 150 ms of every pass on one thread, to find a few hundred moved.
    #[cfg(feature = "cuda")]
    pub(in super::super) fn compaction_places(&self, map: &CompactionMap) -> Vec<usize> {
        let writer_start = self.writer_start_idx;
        self.chunks
            .iter()
            .enumerate()
            .filter(|(idx, cw)| {
                (*idx >= writer_start && cw.meta.is_some())
                    || map.moved_record(&cw.meta)
                    || map.names_moved(cw.gids.as_slice())
            })
            .map(|(idx, _)| idx)
            .collect()
    }

    /// Rewrite the gids of the blocks at `places` ([`Self::compaction_places`]) through a
    /// compaction sweep, marking the entry of each block that moved in the cached decode
    /// buffer.
    ///
    /// Returns whether this slot held anything the pass relocated.
    ///
    /// **The marks are made here, as each block moves, on purpose.** The cached
    /// buffer is reused whenever the chunk COUNT agrees and nothing is marked
    /// (`sync_decode_gpu_chunks`), and a compaction changes gids without ever
    /// changing a count — so a block moved and left unmarked would hand the next
    /// forward its pre-compaction band addresses. That does not fault, because
    /// every address in the reservation is mapped; it reads whatever now occupies
    /// the vacated slot. A move leaves the block's span, and so every other
    /// entry, as it was: the next sync re-serialises the moved entries alone,
    /// where clearing the buffer re-serialised the slot's whole depth on every
    /// layer. The moved entries' pins are taken onto the new ground at once
    /// (`GpuChunks::mark_entry_stale`), so the pass can reclaim the old.
    ///
    /// **A record is replaced, never rewritten, and a WRITER-owned chunk that has one is
    /// skipped entirely.**
    ///
    /// The pass rewrites gids and never rewrites a record's bytes. A chunk whose gids moved
    /// is given a freshly minted record; a chunk whose record was copied lower is moved
    /// onto the copy (`Sweep::follow_record`). A record holds a clone of the gids it was
    /// serialized from, so whichever record a chunk ends up holding keeps the bands it
    /// names alive, and reading through it stays correct. See `compact_backings`.
    ///
    /// That argument needs the chunk to be *immutable*, which is what
    /// [`Self::writer_start_idx`] decides: chunks below it are Arc-shared prefix history
    /// and must not be extended, chunks at or above it are the writer's and are written
    /// by the decode kernel. A writer-owned chunk writes through its **gids** (the
    /// destination) while anything resolving its record would read the **source**, so the
    /// two would diverge on the next token. Every path that gives a `ChunkWindow` a
    /// record gives it to sealed prefix history, and `set_block_gids` clears `meta` on any
    /// gid mutation — so this combination should not arise. It is skipped rather than
    /// asserted because skipping is safe under every circumstance: the chunk keeps naming
    /// its source, which its record also names, and the pass simply reclaims nothing for
    /// it. The chunks it skipped come back in [`CompactionRewrite::stranded`], which the
    /// caller reports once per slot — that report is how a new path that breaks the
    /// invariant announces itself.
    ///
    /// Only the compaction pass sweeps, and there is no host compaction.
    #[cfg(feature = "cuda")]
    pub(in super::super) fn rewrite_for_compaction(
        &mut self,
        places: &[usize],
        sweep: &mut Sweep<'_>,
    ) -> candle::Result<CompactionRewrite> {
        let mut moved = false;
        let mut stranded: Option<StrandedRecords> = None;
        let writer_start = self.writer_start_idx;
        for &idx in places {
            let cw = &mut self.chunks[idx];
            if idx >= writer_start && cw.meta.is_some() {
                let s = stranded.get_or_insert(StrandedRecords {
                    first: idx,
                    last: idx,
                    count: 0,
                    writer_start,
                });
                s.last = idx;
                s.count += 1;
                continue;
            }
            let mut this_moved = false;
            if let Some(next) = sweep.rewrite_gids(&cw.gids)? {
                // A fresh record for the new bands, and only for a chunk that had one —
                // prefix history, by the check above. Installing it retires the old
                // record, which is what releases the source once the sweep ends. A
                // chunk that cannot have a fresh one stays whole on its source.
                let movable = sweep.remint(
                    &next,
                    &mut cw.meta,
                    RecordInputs {
                        k_pal: &cw.k_pal,
                        v_pal: &cw.v_pal,
                        k_scale: &cw.k_scale,
                        v_scale: &cw.v_scale,
                        k_fmt: &cw.k_fmt,
                        v_fmt: &cw.v_fmt,
                    },
                )?;
                if movable {
                    sweep.witness(&next);
                    cw.gids = next;
                    this_moved = true;
                }
            }
            // A relocated record moves the address this slot's cached decode buffer
            // holds as `kvheads_ptr`, so it counts as a move.
            if sweep.follow_record(&mut cw.meta) {
                this_moved = true;
            }
            if this_moved {
                self.gpu_chunks.mark_entry_stale(idx, cw);
                moved = true;
            }
        }
        Ok(CompactionRewrite { moved, stranded })
    }
}
