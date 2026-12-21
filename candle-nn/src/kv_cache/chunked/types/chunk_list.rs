//! The edits that change which chunks a sequence's block table holds, each
//! keeping the cached GPU slot-state buffer true to the host chunk list.
//!
//! The decode hot path trusts that cached buffer whenever it exists, so every
//! structural change says so at the mutation site rather than leaving the
//! decode step to notice a mismatch. An edit that keeps the list's first chunks
//! where they stand — an append, a splice of sealed chunks, a truncate, a
//! split-off — marks the buffer stale from the first chunk it changed, and the
//! next sync re-serialises from there; one that moves every chunk (a prepend, a
//! front drain, a whole replacement) clears it. Re-serialising the whole list
//! at depth on every layer was the dominant host cost of a deep decode step,
//! and of every forward after a relayout. A detached block table releases its
//! chunks on whichever thread drops it and touches no device.

use super::*;

/// A freed sequence's block table, detached from its slot
/// ([`ChunkedKvBacking::free_sequence_detached`](super::ChunkedKvBacking::free_sequence_detached)).
///
/// Dropping it releases the chunks and the slot-state serialisation's pins on
/// them, on whichever thread drops it. Nothing in it touches the device.
pub struct DetachedChunks {
    pub(crate) chunks: Vec<ChunkWindow>,
    /// Held only to be dropped with the chunks, on the dropping thread.
    #[allow(dead_code)]
    pub(crate) pins: Arc<Vec<ChunkPin>>,
}

impl DetachedChunks {
    /// Nothing detached.
    pub(crate) fn none() -> Self {
        Self {
            chunks: Vec::new(),
            pins: Arc::new(Vec::new()),
        }
    }

    /// Chunks held.
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// Whether it holds no chunk.
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
}

impl SequenceState {
    // Chunk-only mutation primitives (no GPU params required)
    //
    // Structural operations update the GPU backing buffer's state eagerly
    // because the cached decode slot state is trusted on the hot path. Any
    // change to the chunk vector therefore says so at the mutation site rather
    // than relying on decode-time mismatch detection: an edit that keeps a
    // prefix marks the buffer stale from the first chunk it changed, and one
    // that keeps none clears it.

    /// Append one `ChunkWindow` to the tail and mark the cached GPU slot buffer
    /// stale from it, so the next sync serialises the new tail
    /// (`GpuChunksGuard::extend_decode`) instead of the whole list. At depth the
    /// whole list is thousands of chunks, re-serialised and re-uploaded per
    /// layer at every 32-token boundary — the dominant host cost of a deep
    /// decode step.
    ///
    /// The chunk takes the lead pending at the tail ([`Self::push_lead`]).
    #[inline]
    pub(crate) fn push_chunk(&mut self, mut cw: ChunkWindow) {
        self.take_pending_lead(&mut cw);
        let at = self.chunks.len();
        self.chunks.push(cw);
        self.gpu_chunks.mark_stale_from(at);
    }

    /// Clear all chunks and clear the GPU buffer.
    pub(crate) fn clear_chunks(&mut self) {
        self.chunks.clear();
        self.gap_cursor = 0;
        self.clear_pending_lead();
        self.gpu_chunks.as_mut().clear();
    }

    /// Move every chunk out and clear the GPU buffer, handing the chunks and
    /// the serialisation's pins on them to the caller to drop.
    pub(crate) fn take_chunks(&mut self) -> (Vec<ChunkWindow>, Arc<Vec<ChunkPin>>) {
        let chunks = std::mem::take(&mut self.chunks);
        self.gap_cursor = 0;
        self.clear_pending_lead();
        let pins = self.gpu_chunks.as_mut().clear_detached();
        (chunks, pins)
    }

    /// Drain the first `n` chunks (RAII-drops their GIDs) and clear the GPU buffer.
    pub(crate) fn drain_front_chunks(&mut self, n: usize) {
        let n = n.min(self.chunks.len());
        self.chunks.drain(..n).for_each(drop);
        self.gap_cursor = cursor_after_front_eviction(self.gap_cursor, n);
        if n > 0 {
            self.gpu_chunks.as_mut().clear();
        }
    }

    /// Prepend `prefix` before all existing chunks; GPU buffer is cleared.
    pub(crate) fn prepend_chunks(&mut self, mut prefix: Vec<ChunkWindow>) {
        self.gap_cursor = cursor_after_splice(self.gap_cursor, 0, 0, prefix.len());
        prefix.extend(std::mem::take(&mut self.chunks));
        self.chunks = prefix;
        self.gpu_chunks.as_mut().clear();
    }

    /// Replace all chunks with `new_chunks` and clear the GPU buffer.
    pub(crate) fn replace_chunks(&mut self, new_chunks: Vec<ChunkWindow>) {
        self.chunks = new_chunks;
        self.gap_cursor = 0;
        self.clear_pending_lead();
        self.gpu_chunks.as_mut().clear();
    }

    /// Replace the sealed chunks `[start, end)` with `windows`, leaving every
    /// chunk outside the range where it stands, in order; the GPU buffer is
    /// marked stale from `start`, the first chunk the layout changed — every
    /// entry before it names the chunk it did, at the position it did.
    ///
    /// **Sealed history only.** The range must lie below the writer boundary:
    /// chunks there are Arc-shared prefix that nothing writes into, so moving
    /// them is metadata, and every position after the splice is re-derived from
    /// cumulative usage when the slot is next read. The boundary moves by the
    /// change in count, so the writer region keeps exactly its chunks.
    pub(crate) fn splice_sealed_chunks(
        &mut self,
        start: usize,
        end: usize,
        windows: Vec<ChunkWindow>,
    ) -> candle::Result<()> {
        if start > end || end > self.writer_start_idx {
            candle::bail!(
                "splice_sealed_chunks: [{start}, {end}) is not sealed history below the \
                 writer boundary {} ({} chunks)",
                self.writer_start_idx,
                self.chunks.len()
            );
        }
        let inserted = windows.len();
        // A hole is the lead of the chunk after it. The lead at the splice
        // point is a hole the kept prefix ends in, and stays on whatever chunk
        // stands at `start` afterwards — or pending at the tail when nothing
        // does — so every position after it reads where it did. The leads
        // inside the range are holes of the layout the edit replaces, and go
        // with it: `windows` is the range as it now stands, and a hole the new
        // layout keeps there is a piece of its own, placed by its own edit.
        let lead = match self.chunks.get_mut(start) {
            Some(c) => std::mem::take(&mut c.lead),
            None => std::mem::take(&mut self.pending_lead),
        };
        self.chunks.splice(start..end, windows);
        if lead > 0 {
            match self.chunks.get_mut(start) {
                Some(c) => c.lead += lead,
                None => self.pending_lead += lead,
            }
        }
        self.writer_start_idx = self.writer_start_idx - (end - start) + inserted;
        self.gap_cursor = cursor_after_splice(self.gap_cursor, start, end, inserted);
        self.gpu_chunks.mark_stale_from(start);
        Ok(())
    }

    /// Drain all chunks from index `at` onward into a `Vec`. The GPU buffer is
    /// marked stale from `at`: the chunks before it stand where they did.
    pub(crate) fn split_off_chunks(&mut self, at: usize) -> Vec<ChunkWindow> {
        let tail = self.chunks.split_off(at);
        self.gap_cursor = cursor_after_truncate(self.gap_cursor, self.chunks.len());
        self.clear_pending_lead();
        self.gpu_chunks.mark_stale_from(at);
        tail
    }

    /// Truncate to `n` chunks. If the length actually decreases the GPU buffer
    /// is marked stale from `n` — the chunks kept stand where they did — and
    /// the lead pending after the old tail goes with it.
    pub(crate) fn truncate_chunks(&mut self, n: usize) {
        if n < self.chunks.len() {
            self.chunks.truncate(n);
            self.gap_cursor = cursor_after_truncate(self.gap_cursor, n);
            self.clear_pending_lead();
            self.gpu_chunks.mark_stale_from(n);
        }
    }

    /// Drop the trailing chunks that hold no token, keeping the holes they
    /// carried: their leads, with the lead pending after them, become the lead
    /// pending at the new tail, so nothing the slot gains next moves. Returns
    /// the chunks dropped.
    pub(crate) fn trim_empty_tail(&mut self) -> usize {
        let keep = self
            .chunks
            .iter()
            .rposition(|c| c.usage != 0)
            .map_or(0, |i| i + 1);
        let dropped = self.chunks.len() - keep;
        if dropped == 0 {
            return 0;
        }
        let holes: u32 =
            self.chunks[keep..].iter().map(|c| c.lead).sum::<u32>() + self.pending_lead;
        self.truncate_chunks(keep);
        self.pending_lead = holes;
        if self.writer_start_idx > keep {
            self.writer_start_idx = keep;
        }
        dropped
    }

    /// Extend with additional `ChunkWindow`s and mark the cached GPU slot
    /// buffer stale from the first of them: the chunks before it stand where
    /// they did. A writer boundary the extend moves is the sync's to follow —
    /// it re-serialises from the previous writer at the latest.
    ///
    /// An appended chunk the paged stores cannot write — a partial a mid-turn
    /// seal quantized, arriving with a restored writer tail or a view folded
    /// back into its parent — moves the writer boundary past it, so it is
    /// never the chunk a write resolves to. See
    /// [`Self::seal_unwritable_writer_region`].
    ///
    /// The first appended chunk takes the lead pending at the tail.
    pub(crate) fn extend_chunks(&mut self, iter: impl IntoIterator<Item = ChunkWindow>) {
        let at = self.chunks.len();
        let mut iter = iter.into_iter();
        if let Some(mut first) = iter.next() {
            self.take_pending_lead(&mut first);
            self.chunks.push(first);
            self.chunks.extend(iter);
        }
        self.gpu_chunks.mark_stale_from(at);
        self.seal_unwritable_writer_region();
    }
}
