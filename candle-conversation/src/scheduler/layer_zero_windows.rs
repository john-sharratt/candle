//! The first KV layer's K of token windows, each run from an empty recurrent
//! state ([`SchedulerRequest::LayerZeroWindows`]): the pass a limited prefill
//! of the first KV layer makes, one window at a time — what a placed
//! section's first rows read behind the tokens just ahead of it alone
//! (`docs/kv_placed_unmask.md` §11).

use std::time::Instant;

use candle_nn::kv_cache::ChunkValues;

use super::projection_assembler::fresh_layer_zero;
use super::*;

impl Scheduler {
    /// Each of `windows` run on a scratch sequence of its own through the
    /// layers up to and including the first attention layer: per window, its
    /// first KV layer's K, each chunk `[head][token][dim]` in order; and the
    /// milliseconds the passes took together.
    pub(super) fn layer_zero_windows(
        &mut self,
        windows: &[Vec<u32>],
    ) -> Result<(Vec<Vec<ChunkValues>>, u64), ConversationError> {
        let first = self.model.model_core_properties().capture_first;
        if !self.model.carries_recurrent_state() || first == 0 {
            return Err(ConversationError::Channel(
                "this model's first KV layer has no recurrent block below it".to_string(),
            ));
        }
        let pass = self.prefill_pass_budget();
        let began = Instant::now();
        let mut out = Vec::with_capacity(windows.len());
        for tokens in windows {
            out.push(fresh_layer_zero(
                &mut self.session,
                &mut self.model,
                tokens,
                &[],
                first + 1,
                pass,
            )?);
        }
        Ok((out, began.elapsed().as_millis() as u64))
    }
}
