//! A section's K or V read back to the host as its residence stores it
//! ([`SchedulerRequest::ReadSectionValues`]): the K/V a placed section brings
//! to every slot that borrows it, before anything one slot does to its own
//! copy — the stored rows a correction of the first KV layer starts from
//! (`docs/kv_placed_unmask.md` §11).

use candle_nn::kv_cache::KvSide;

use super::*;

impl Scheduler {
    /// `section`'s `side` on KV layer `layer`, each chunk that holds rows
    /// `[head][token][dim]` over its window, as the corpus holds it: lifted
    /// into the hot tier first
    /// as a projection lifts it, since a turn that placed it may have ended
    /// and let it go.
    pub(super) fn read_section_values(
        &mut self,
        conversation: &Conversation,
        section: SectionId,
        layer: usize,
        side: KvSide,
    ) -> Result<CaptureValues, ConversationError> {
        self.elevate_projection_working_set(conversation, &[section], &[], "read_section_values");
        let sealed = conversation
            .read()
            .section_sealed_of(section)
            .ok_or_else(|| {
                ConversationError::Channel(format!("section {} is not hot", section.raw()))
            })?;
        let backings = self.session.backings();
        let (Some(backing), Some(stored)) = (backings.get(layer), sealed.get(layer)) else {
            return Err(ConversationError::Channel(format!(
                "section {} has no KV layer {layer} (of {})",
                section.raw(),
                sealed.len()
            )));
        };
        // A chunk holding no rows — the empty writer a seal ends on — carries
        // nothing to read and is not always readable, so only those with rows
        // are read.
        let held = SealedSequence {
            chunks: stored
                .chunks
                .iter()
                .filter(|c| c.token_count > 0)
                .cloned()
                .collect(),
            ..stored.clone()
        };
        Ok(CaptureValues {
            n_kv_head: backing.n_kv_head(),
            head_dim: backing.head_dim(),
            chunks: backing
                .read_sealed_values(&held, side)
                .map_err(ConversationError::Model)?,
        })
    }
}
