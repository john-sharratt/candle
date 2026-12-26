//! Chunks laid open for rows still to be computed (`docs/knots_and_twigs.md` §3.5).

use super::tail::sealed_chunk;
use super::*;

impl ChunkedKvBacking {
    /// Fresh chunks that take writes, holding `tokens` tokens one after another, every
    /// chunk but the last full. What they hold is not set until it is written, so
    /// nothing may read them before: they are laid in a slot, whole or in slices, for
    /// a prefill that writes there.
    pub fn open_chunks(&self, tokens: usize) -> Result<SealedSequence> {
        let elems_per_chunk = self.inner.elems_per_chunk();
        let mut chunks = Vec::with_capacity(tokens.div_ceil(CHUNK_SIZE));
        for at in (0..tokens).step_by(CHUNK_SIZE) {
            let held = CHUNK_SIZE.min(tokens - at);
            let window = self.alloc_block_chunks(held as u32, 0)?;
            chunks.push(sealed_chunk(&window, elems_per_chunk));
        }
        Ok(SealedSequence {
            chunks,
            token_count: tokens,
            chunk_size: CHUNK_SIZE,
            location: self.inner.storage.default_location(),
        })
    }
}
