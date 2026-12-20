//! A capture's K or V read back to the host
//! ([`SchedulerRequest::ReadCaptureValues`]): what the reading adapter's fit
//! compares, one slot's section tokens against another's
//! (`docs/kv_reading_adapter.md` §5).
//!
//! A described slot's capture holds its chunks on every layer past its seal, so
//! the K/V is read from the chunks the slot's last forward attended — the corpus
//! the chunks came from is never touched. One KV layer and side is read per
//! request, so a reader holds one layer of a long prompt at a time.

use candle_nn::kv_cache::{ChunkValues, KvSide};

use super::*;

/// A capture's K or V on one KV layer, each chunk `[head][token][dim]` over
/// its window, in the slot's chunk order.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureValues {
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub chunks: Vec<ChunkValues>,
}

impl Scheduler {
    /// The `side` of `capture`'s chunks on KV layer `layer` — an index into
    /// the slot's backings, as [`ChunkLayout`]'s per-layer formats count them.
    pub(super) fn read_capture_values(
        &self,
        capture: u64,
        layer: usize,
        side: KvSide,
    ) -> Result<CaptureValues, ConversationError> {
        let cap = self
            .captures
            .get(&capture)
            .ok_or_else(|| ConversationError::Channel(format!("no capture {capture}")))?;
        let backings = self.session.backings();
        let (Some(backing), Some(sealed)) = (backings.get(layer), cap.layers.get(layer)) else {
            return Err(ConversationError::Channel(format!(
                "capture {capture} has no KV layer {layer} (of {})",
                cap.layers.len()
            )));
        };
        Ok(CaptureValues {
            n_kv_head: backing.n_kv_head(),
            head_dim: backing.head_dim(),
            chunks: backing
                .read_sealed_values(sealed, side)
                .map_err(ConversationError::Model)?,
        })
    }
}
