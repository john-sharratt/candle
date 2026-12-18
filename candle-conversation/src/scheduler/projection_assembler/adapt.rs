//! The reading adapter at splice (`docs/kv_reading_adapter.md` §3.3).
//!
//! A placed section's chunks reach a reader's slot from storage. Where the
//! engine carries an adapter that reads the slot's substrate, each adapted
//! layer's chunks are spliced as copies whose V went through `I + B·A`; K and
//! every layer the adapter leaves base are the stored chunks, shared. Only a
//! reader's projection places through here: a seal builds its slot on its own
//! path and splices base, so stored K/V stays what the base model writes.

use std::sync::Arc;

use candle_nn::kv_cache::{adapt_sealed_values, SealedSequence};
use candle_transformers::models::batched_inference::BatchedInferenceSession;

use crate::error::ConversationError;
use crate::reading_adapter::ReadingAdapter;

/// `sealed`'s layers as `adapter` has a reader see them: an adapted copy of
/// each layer it adapts, the stored sequence of every other.
pub(super) fn adapted(
    session: &BatchedInferenceSession,
    adapter: &ReadingAdapter,
    sealed: &Arc<Vec<SealedSequence>>,
) -> Result<Arc<Vec<SealedSequence>>, ConversationError> {
    let layers = sealed
        .iter()
        .enumerate()
        .map(|(l, seq)| match (adapter.layer(l), session.backing(l)) {
            (Some(layer), Some(backing)) => {
                adapt_sealed_values(backing, seq, layer).map_err(ConversationError::Model)
            }
            _ => Ok(seq.clone()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Arc::new(layers))
}
