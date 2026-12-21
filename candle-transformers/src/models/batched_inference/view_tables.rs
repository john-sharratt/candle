//! A replaced view's decode slot buffers, carried to the view that replaces it.
//!
//! A reprojection frees the view a turn decodes on and carves a new one from
//! the rebuilt parent. Freed with [`BatchedInferenceSession::free_sequence_keeping_tables`]
//! instead of [`BatchedInferenceSession::free_sequence`], the old view leaves
//! each layer's decode buffer with the chunk list it serialises, and
//! [`BatchedInferenceSession::create_view_replacing`] gives them to the new
//! view as it borrows, each marked stale from the first chunk the lists do not
//! serialise alike, the old view's windows taken wherever they are still the
//! parent's (`candle_nn::kv_cache::DecodeTable`). The new view's first sync
//! then extends every layer's table from there instead of serialising it
//! whole.

use super::*;
use candle_nn::kv_cache::DecodeTable;

/// A freed sequence's decode slot buffer on every layer, for the sequence
/// that takes its place. Dropped, it releases them and the chunks they hold.
pub struct DecodeTables(Vec<Option<DecodeTable>>);

impl DecodeTables {
    /// Each layer's table, in layer order.
    pub(super) fn into_layers(self) -> Vec<Option<DecodeTable>> {
        self.0
    }
}

impl BatchedInferenceSession {
    /// [`Self::free_sequence`], keeping each layer's decode slot buffer for
    /// [`Self::create_view_replacing`].
    pub fn free_sequence_keeping_tables(&mut self, idx: usize) -> Result<DecodeTables> {
        self.reserved.remove(&idx);
        if idx >= self.sequences.len() {
            candle::bail!("invalid sequence index {}", idx);
        }
        let freed = self
            .backings
            .iter()
            .map(|backing| backing.free_sequence_keeping_table(idx))
            .collect::<Result<Vec<_>>>()?;
        let (tables, chunks): (Vec<_>, Vec<_>) = freed.into_iter().unzip();
        layer_parallel::drop_all(chunks);
        self.sequences[idx] = None;
        Ok(DecodeTables(tables))
    }
}
