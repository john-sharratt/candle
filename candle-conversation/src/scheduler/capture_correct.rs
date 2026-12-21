//! A capture copied, and one of its layers replaced with a float copy that
//! has chosen chunks' K or V written over it
//! ([`SchedulerRequest::ForkCapture`], [`SchedulerRequest::CorrectCaptureLayer`]):
//! the reading adapter's trial (`docs/kv_reading_adapter.md` §9) — a slot's
//! placed sections corrected on the host and given to another slot by a
//! transplant, so it reads what a kernel applying the same correction reads.
//!
//! A fork shares its source's chunks. A corrected layer holds float bands of
//! its own, made by the backing's copy ([`ChunkedKvBacking::float_copy_with`]),
//! which never writes a band the corpus holds; the source is left as it was.

use candle_nn::kv_cache::ChunkWrite;

use super::transplant::SlotCapture;
use super::*;

impl Scheduler {
    /// A new capture holding what `capture` holds: its id.
    pub(super) fn fork_capture(&mut self, capture: u64) -> Result<u64, ConversationError> {
        let cap = self
            .captures
            .get(&capture)
            .ok_or_else(|| ConversationError::Channel(format!("no capture {capture}")))?;
        let fork = SlotCapture {
            layers: cap.layers.clone(),
            pages: cap.pages.clone(),
        };
        self.last_capture += 1;
        self.captures.insert(self.last_capture, fork);
        Ok(self.last_capture)
    }

    /// Replace KV layer `layer` of `capture` with its float copy, `writes`
    /// laid over it: how many writes were refused, each onto a chunk the copy
    /// could not convert, whose bands are still another reader's.
    pub(super) fn correct_capture_layer(
        &mut self,
        capture: u64,
        layer: usize,
        writes: &[ChunkWrite],
    ) -> Result<usize, ConversationError> {
        let backings = self.session.backings();
        let backing = backings.get(layer).ok_or_else(|| {
            ConversationError::Channel(format!("no KV layer {layer} (of {})", backings.len()))
        })?;
        let cap = self
            .captures
            .get_mut(&capture)
            .ok_or_else(|| ConversationError::Channel(format!("no capture {capture}")))?;
        let sealed = cap.layers.get(layer).ok_or_else(|| {
            ConversationError::Channel(format!("capture {capture} has no KV layer {layer}"))
        })?;
        let (copy, refused) = backing
            .float_copy_with(sealed, writes)
            .map_err(ConversationError::Model)?;
        cap.layers[layer] = copy;
        Ok(refused)
    }
}
