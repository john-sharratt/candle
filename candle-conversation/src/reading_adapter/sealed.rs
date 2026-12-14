//! A projection's sealed side: what a reader text reads through the placed
//! sections as production places them (`docs/kv_reading_adapter.md` §5.1).
//!
//! The tenant opens the [`Sequence`] and its selection the way its own turns
//! are projected. Here the prompt is laid out, the reader text is submitted as
//! the turn and decoded for one token, and the slot is described at the turn's
//! end — its chunks on every layer held as a capture until this side is
//! dropped. The user half the slot prefilled is read back from the sealed
//! turn, so the fresh side prefills exactly the same ids.

use std::sync::Arc;

use anyhow::Context;

use super::pair::ReadingPair;
use crate::projection::{SelectionState, TurnIndex};
use crate::stencil::TriggerRegistry;
use crate::{ConversationEngine, PromptDump, SamplingConfig, Sequence, SlotLayout, TurnOptions};

/// The sealed side of one projection, its slot's capture held.
pub struct SealedSide<'a> {
    engine: &'a ConversationEngine,
    pub dump: PromptDump,
    pub layout: SlotLayout,
    /// The ids the turn's user half prefilled.
    pub user_half: Vec<u32>,
}

impl<'a> SealedSide<'a> {
    /// Submit `reader` on `sequence` under `selection` and hold the slot that
    /// read it.
    pub fn run(
        engine: &'a ConversationEngine,
        sequence: &mut Sequence,
        selection: SelectionState,
        reader: &str,
    ) -> anyhow::Result<Self> {
        let dump = sequence
            .prompt_dump_with(&selection)
            .context("the sequence lays out no prompt")?;
        let options = TurnOptions {
            max_tokens: Some(1),
            sampling: Some(SamplingConfig::argmax()),
            selection,
            triggers: Arc::new(TriggerRegistry::new()),
            ..Default::default()
        };
        let described = engine
            .describe_at_seal(sequence.id())
            .map_err(|e| anyhow::anyhow!("describing the sealed slot: {e}"))?;
        let handle = sequence
            .submit_turn_with_options(reader, options)
            .map_err(|e| anyhow::anyhow!("submitting the reader text: {e}"))?;
        let response = match handle.wait() {
            Ok(r) => r,
            Err(e) => {
                // A turn that failed after its seal still made a capture.
                if let Ok(Ok(layout)) = described.try_recv() {
                    engine.release_capture(layout.capture);
                }
                anyhow::bail!("the sealed prefill: {e}");
            }
        };
        let layout = described
            .recv()
            .context("the sealed slot's description")?
            .map_err(|e| anyhow::anyhow!("describing the sealed slot: {e}"))?;
        let mut side = Self {
            engine,
            dump,
            layout,
            user_half: Vec::new(),
        };
        sequence
            .finish_turn(handle, &response)
            .map_err(|e| anyhow::anyhow!("sealing the reader's turn: {e}"))?;
        let index = response
            .seal
            .as_ref()
            .and_then(|s| s.turn_index)
            .context("the reader's turn was not sealed")?;
        let turn = engine
            .conversation()
            .read()
            .token_ids_of(sequence.timeline_id(), TurnIndex(index));
        side.user_half = turn[..response.stats.turn_prefill_tokens.min(turn.len())].to_vec();
        Ok(side)
    }

    /// The fresh side of this projection, matched against it.
    pub fn pair(&self) -> anyhow::Result<ReadingPair<'_>> {
        ReadingPair::new(self.engine, &self.dump, &self.layout, &self.user_half)
    }
}

/// The sealed slot's capture is released with its side.
impl Drop for SealedSide<'_> {
    fn drop(&mut self) {
        self.engine.release_capture(self.layout.capture);
    }
}
