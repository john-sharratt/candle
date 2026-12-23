//! Changes to one chunk of a sequence in place, each telling the cached decode
//! buffer what it changed.
//!
//! A chunk changed with its span — its lead and its tokens — left as it was
//! (new gids after a quantize or a cold load, a record attached, palette maps
//! replaced, a window re-cut at the same length) leaves every other entry
//! describing its chunk at its position, so the buffer marks that entry alone.
//! A changed span moves the position of every chunk after it, so the buffer is
//! marked stale from it. Nothing here serialises or uploads: the next sync
//! re-serialises what was marked, under the arena table it resolves, before
//! anything reads the buffer. An entry changed in place takes its pin onto the
//! chunk as it now stands at once, and every entry past a stale mark lets go
//! of its pin with the mark, for the sync to take afresh, so the ground an edit
//! drops goes back as soon as nothing else holds it.
//!
//! The writer's lengths are the one change that marks nothing. The decode
//! kernel advances its writer entry's length on the device itself, and a commit
//! made outside it is recorded as a fill (`note_fill_from`) the sync brings the
//! writer region up to; a length below the writer boundary is history, and
//! changes like any other span.

use super::*;

impl SequenceState {
    /// Change chunk `blk` in place through `edit`, marking the cached decode
    /// buffer by what changed: that entry alone, or every entry from it on when
    /// the chunk's span changed. `None`, with nothing marked, when there is no
    /// such chunk.
    pub(crate) fn edit_chunk<R>(
        &mut self,
        blk: usize,
        edit: impl FnOnce(&mut ChunkWindow) -> R,
    ) -> Option<R> {
        let cw = self.chunks.get_mut(blk)?;
        let span = cw.span();
        let out = edit(cw);
        if cw.span() == span {
            self.gpu_chunks.mark_entry_stale(blk, cw);
        } else {
            self.gpu_chunks.mark_stale_from(blk);
        }
        Some(out)
    }

    /// Set the token count of chunk `blk`, a length the device keeps when the
    /// chunk is the writer's: at or above the writer boundary nothing is marked,
    /// and the caller records the commit as a fill
    /// ([`Self::note_fill_from`], [`Self::mark_decode_writer_stale`]) if the
    /// device did not make it. Below the boundary the chunk is history, and the
    /// change is an edit like any other ([`Self::edit_chunk`]). A length left
    /// as it was changes nothing and marks nothing.
    pub(crate) fn set_writer_usage(&mut self, blk: usize, usage: u32) {
        if self.chunks.get(blk).is_none_or(|cw| cw.usage == usage) {
            return;
        }
        if blk < self.writer_start_idx {
            self.edit_chunk(blk, |cw| cw.usage = usage);
        } else if let Some(cw) = self.chunks.get_mut(blk) {
            cw.usage = usage;
        }
    }

    /// Replace the full per-head GID vector AND the per-block palette/scale
    /// metadata at block `blk`.
    ///
    /// `gids` must have length `GIDS_PER_HEAD * n_kv_head`.
    /// `k_pal` / `v_pal` must each be `n_kv_head × (head_dim/4)` bytes (or empty
    /// for identity routing).
    /// `k_scale` / `v_scale` must each be `n_kv_head × N_PALETTE` f32 values
    /// (or empty for unity scale = no outer scaling).
    ///
    /// Pal/scale **must** be passed explicitly — they describe how to interpret
    /// the bytes stored at `gids`, so they have to track every gid mutation.
    /// Callers that want to preserve existing semantics should read the chunk's
    /// current values first and pass them through.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn set_block_gids(
        &mut self,
        blk: usize,
        gids: HeadGids,
        k_pal: Arc<Vec<u8>>,
        v_pal: Arc<Vec<u8>>,
        k_scale: Arc<Vec<f32>>,
        v_scale: Arc<Vec<f32>>,
        k_fmt: Arc<Vec<u8>>,
        v_fmt: Arc<Vec<u8>>,
    ) {
        self.edit_chunk(blk, |cw| {
            cw.gids = gids;
            cw.k_pal = k_pal;
            cw.v_pal = v_pal;
            cw.k_scale = k_scale;
            cw.v_scale = v_scale;
            // The format tags travel with the gids and MUST be replaced with
            // them. A cold-load or elevate re-points this window at chunks in
            // whatever formats were persisted; leaving the window's previous
            // tags in place (the active R16/F16 a freshly-allocated writer
            // window carries) would make every reader decode those chunks as
            // raw floats. The pal/scale fields above have the same lifecycle
            // for the same reason.
            cw.k_fmt = k_fmt;
            cw.v_fmt = v_fmt;
            // Any GID mutation (defrag remap, cold-load reinjection) invalidates
            // the resident record's per-palette pointers. Drop it so the host
            // serializer falls back to per-forward scratch heads rather than
            // emitting a stale `kvheads_ptr`.
            cw.meta = None;
        });
    }
}
