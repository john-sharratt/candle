//! A capture's co-stored Q read back to the host
//! ([`SchedulerRequest::ReadCaptureQueries`]): the reader's queries the
//! reading adapter's attention-space measure scores placed keys with
//! (`docs/kv_reading_adapter.md` §5.4).
//!
//! Only chunks whose K is still R16 kept their Q; a described slot's turn is
//! described before its gap converts it, so the reader's own rows have it.

use candle_nn::kv_cache::ChunkValues;

use super::*;

/// A capture's Q on one KV layer: each chunk that kept it `[head][token][dim]`
/// over its window, in the slot's chunk order.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureQueries {
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub chunks: Vec<Option<ChunkValues>>,
}

impl Scheduler {
    /// The Q of `capture`'s chunks on KV layer `layer`.
    pub(super) fn read_capture_queries(
        &self,
        capture: u64,
        layer: usize,
    ) -> Result<CaptureQueries, ConversationError> {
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
        Ok(CaptureQueries {
            n_kv_head: backing.n_kv_head(),
            head_dim: backing.head_dim(),
            chunks: backing
                .read_sealed_queries(sealed)
                .map_err(ConversationError::Model)?,
        })
    }
}
