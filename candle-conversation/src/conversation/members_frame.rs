//! The frame a collection's members are addressed behind
//! (`docs/placed_section_layout.md` §3.5g).
//!
//! A member's address is its tokens and the chain of everything it is sealed
//! behind, the prompt ahead of its collection first. Read off the prompt as it
//! stands, every edit ahead of the knowledge base — a persona's wording, a new
//! section, a slot's size — gave every file a new address, and every member
//! sealed the whole knowledge base again.
//!
//! So the prompt's part of the address is recorded once, as the one hash its
//! chain ends on (a chain is its running hash: [`ContentChain::resumed`]), in a
//! keyed object of the substrate that replicates as the files' own records do.
//! Every member is addressed behind the recorded frame from then on, whatever
//! the prompt becomes. A member is still computed behind the prompt as it
//! stands — its K/V attends the live prompt and its recurrence starts from the
//! live prompt's state — so what the frame fixes is the address alone: the
//! files sealed behind an older prompt are read behind a newer one, as a
//! placed section is read at positions it was not sealed at.
//!
//! The first address asked after on a substrate with no frame records the
//! chain of the prompt as it stands — the chain every member was addressed by
//! before the frame existed, so recording it readdresses nothing. Retiring the
//! record is how the knowledge base is deliberately sealed again behind the
//! prompt of its day.

use serde_json::json;

use super::prefix_state::chain_of;
use super::Sequence;
use crate::persistence::content_hash::ContentHash;
use crate::persistence::record::CustomObjectPayload;
use crate::persistence::SharedSubstrate;
use crate::projection::PrefixItem;

/// Where each collection's frame is kept: one keyed object per collection.
const MEMBERS_FRAME_PREFIX: &str = "members_frame/";

/// The key `collection`'s frame is kept under.
fn frame_key(collection: &str) -> String {
    format!("{MEMBERS_FRAME_PREFIX}{collection}")
}

/// The frame recorded for `collection`, when one is.
pub fn members_frame_of(shared: &SharedSubstrate, collection: &str) -> Option<ContentHash> {
    let object = shared.custom_object(&frame_key(collection))?;
    serde_json::from_value(object.blob.get("chain")?.clone()).ok()
}

/// The object `chain` is recorded as, the frame of `collection`.
fn frame_object(collection: &str, chain: ContentHash) -> CustomObjectPayload {
    CustomObjectPayload::new(frame_key(collection), json!({ "chain": chain }))
}

impl Sequence {
    /// The chain `collection`'s members are addressed behind: its recorded
    /// frame, or — on a substrate with none — the chain of `prompt`, the
    /// prompt ahead of the collection as it stands, recorded now.
    pub(super) fn members_frame(&self, collection: &str, prompt: &[PrefixItem]) -> ContentHash {
        let shared = self.substrate.shared();
        if let Some(frame) = members_frame_of(&shared, collection) {
            return frame;
        }
        let chain = chain_of(&self.substrate, prompt).0;
        match shared.put_custom_object(frame_object(collection, chain)) {
            Ok(()) => tracing::info!(
                collection,
                frame = ?chain,
                "members frame recorded: the collection's members are addressed behind the \
                 prompt as it stands now, whatever it becomes"
            ),
            Err(e) => tracing::warn!(
                collection,
                "members frame not recorded ({e}): its members are addressed behind the \
                 prompt as it stands until it is"
            ),
        }
        chain
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::persistence::content_hash::ContentChain;
    use crate::persistence::streams::StreamId;
    use crate::persistence::Admit;
    use crate::projection::{Conversation, SectionId};

    /// **A frame is recorded as its chain and read back as it was**, under
    /// its collection's own key.
    #[test]
    fn a_frame_is_read_back_as_recorded() {
        let dir = tempfile::tempdir().unwrap();
        let shared = SharedSubstrate::open_in(dir.path(), Admit::Unbound).unwrap();
        assert_eq!(members_frame_of(&shared, "files"), None);
        let chain = ContentHash {
            lo: 0x0123_4567_89ab_cdef,
            hi: 0xfedc_ba98_7654_3210,
        };
        shared
            .put_custom_object(frame_object("files", chain))
            .unwrap();
        assert_eq!(members_frame_of(&shared, "files"), Some(chain));
        assert_eq!(members_frame_of(&shared, "journal"), None);
        assert_eq!(frame_key("files"), "members_frame/files");
    }

    /// A section holding each of `tokens`, restored into `conversation`'s
    /// substrate.
    fn sections(conversation: &Conversation, tokens: &[&[u32]]) -> Vec<SectionId> {
        tokens
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let id = SectionId::new(500 + i as u32);
                conversation.update(|s| {
                    s.restore_section(
                        id,
                        StreamId(u64::from(id.raw())),
                        t.len(),
                        Vec::new(),
                        Vec::new(),
                        Arc::new(t.to_vec()),
                    )
                });
                id
            })
            .collect()
    }

    /// **The frame recorded first is the prompt's own chain**, so a member is
    /// addressed exactly as before the frame: the prompt, then what follows it.
    #[test]
    fn the_first_frame_is_the_prompts_own_chain() {
        let conversation = Conversation::new();
        let ids = sections(&conversation, &[&[1, 2, 3], &[4, 5]]);
        let prompt = vec![
            PrefixItem::Section(ids[0]),
            PrefixItem::Hole(576),
            PrefixItem::Section(ids[1]),
        ];
        let (chain, _) = chain_of(&conversation, &prompt);
        let mut after = prompt.clone();
        after.push(PrefixItem::Hole(1_000));
        let whole = chain_of(&conversation, &after).0;
        let mut resumed = ContentChain::resumed(chain);
        resumed.push_hole(1_000);
        assert_eq!(resumed.prefix(), whole);
    }
}
