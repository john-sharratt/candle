//! What a conversation reads in its prompt's view slots (`docs/perception_view.md` §2).
//!
//! The schema puts a blank in every spot, and the prompt is sealed around the blanks.
//! [`Sequence::hold_view`] takes what the world says now and holds a sealed section for
//! each spot that says something ([`ViewSpots`]); once they are sealed
//! ([`HeldView::settled`]), [`Sequence::read_view`] has the conversation read them in
//! the blanks' places from its next turn on. A spot nothing fills reads its blank. What
//! stays as it was is held on and not prefilled, and what is swapped out is let go of.
//! A slot that is kept reads what was sealed for it last, and its new text from the turn
//! after that is sealed ([`ViewSpots::stand`]).
//!
//! The three are apart because only the middle one waits, and it borrows nothing of the
//! conversation.

use std::sync::Arc;

use super::view_spots::{HeldSpot, Seals, SpotSpec};
use super::{Sequence, ViewSpots};
use crate::error::ConversationError;
use crate::files::KNOWLEDGE_BAND;
use crate::persistence::content_hash::{hash_tokens, section_stream_id};
use crate::persistence::streams::ContentAddress;
use crate::projection::{
    prefix_before_section, Builder, DecodePriority, PrefixItem, SectionId, ViewSlot,
    MEMBER_KV_LEVEL,
};
use crate::token_buffer::TokenBuffer;

/// What one spot says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpotText {
    /// The one line that says where the spot belongs, read live with the knots of the
    /// other spots of its slot.
    pub knot: Option<String>,
    pub text: String,
}

impl SpotText {
    /// The spot as the prompt holds it: its knot on a line of its own, then its text.
    fn whole(&self) -> String {
        format!("{}{}", self.knot_line(), self.text)
    }

    fn knot_line(&self) -> String {
        self.knot
            .as_ref()
            .map(|k| format!("{k}\n"))
            .unwrap_or_default()
    }
}

/// What fills one slot: its spots in order, `None` for one with nothing in it. A slot
/// that is not given, and a spot past the ones given, read their blanks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotFill {
    pub slot: String,
    pub spots: Vec<Option<SpotText>>,
}

/// One spot that is filled.
#[derive(Clone)]
struct Filled {
    /// The blank whose place it takes.
    blank: SectionId,
    /// Its slot and its place there, for the log.
    name: String,
    says: SpotText,
    spot: Arc<HeldSpot>,
}

/// The filled spots of one conversation, each held while it is here.
#[derive(Clone, Default)]
pub(crate) struct ViewArea {
    filled: Vec<Filled>,
}

impl ViewArea {
    /// What says `says` in a spot of `slot`, when it is here.
    fn holding(&self, slot: &ViewSlot, says: &SpotText) -> Option<&Arc<HeldSpot>> {
        self.filled
            .iter()
            .find(|f| slot.blanks.contains(&f.blank) && f.says == *says)
            .map(|f| &f.spot)
    }

    /// Whether a spot is filled with `section`.
    fn reads(&self, section: SectionId) -> bool {
        self.filled.iter().any(|f| f.spot.section() == section)
    }

    /// Whether the prompt reads the same with either.
    fn same_as(&self, other: &ViewArea) -> bool {
        let stands = |a: &ViewArea| -> Vec<_> {
            let filled = a.filled.iter();
            filled.map(|f| (f.blank, f.spot.section())).collect()
        };
        stands(self) == stands(other)
    }

    /// `projection` with the filled spots in their blanks' places; itself with none.
    pub(super) fn over(&self, projection: Arc<Builder>) -> Arc<Builder> {
        if self.filled.is_empty() {
            return projection;
        }
        let mut filled = (*projection).clone();
        for f in &self.filled {
            if !filled.fill_spot(f.blank, f.spot.section(), &f.says.whole()) {
                tracing::error!(spot = %f.name, "the prompt has no such spot to fill");
            }
        }
        Arc::new(filled)
    }
}

/// A view held for a conversation, its new spots still being prefilled until
/// [`Self::settled`].
pub struct HeldView {
    area: ViewArea,
}

impl HeldView {
    /// Wait for every spot to be sealed. One that could not be is left out, and its
    /// blank is read.
    pub fn settled(mut self) -> Self {
        self.area.filled.retain(|f| match f.spot.wait() {
            Ok(()) => true,
            Err(e) => {
                tracing::error!(spot = %f.name, "the spot reads its blank: {e}");
                false
            }
        });
        self
    }

    /// How many spots are filled.
    pub fn filled(&self) -> usize {
        self.area.filled.len()
    }
}

/// The tokens of `says`, its knot's first and how many those are. Chat tags in it are
/// plain characters: it is what the world says, and what others in it may have written.
fn spot_tokens(
    tokenizer: &tokenizers::Tokenizer,
    says: &SpotText,
) -> crate::Result<(TokenBuffer, usize)> {
    let encode = |text: &str| {
        tokenizer
            .encode(text, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| ConversationError::Tokenizer(e.to_string()))
    };
    let mut ids = encode(&says.knot_line())?;
    let knot = ids.len();
    ids.extend(encode(&says.text)?);
    Ok((TokenBuffer::from(ids), knot))
}

/// A slot that is kept, as the conversation `of` seals its spots: at the knowledge
/// base's band, as nobody waits for them.
struct KeptSlot<'a> {
    of: &'a Sequence,
    store: &'a ViewSpots,
    slot: &'a ViewSlot,
    standing: &'a [SectionId],
}

impl Seals for KeptSlot<'_> {
    fn check(&self, at: usize, says: &SpotText) -> Result<(), String> {
        let (tokens, _) =
            spot_tokens(&self.of.literal_tokenizer, says).map_err(|e| e.to_string())?;
        let (spots, most) = (self.slot.blanks.len(), self.slot.spot_tokens);
        if at >= spots {
            return Err(format!("the slot has {spots} spots"));
        }
        if tokens.len() > most {
            return Err(format!("{} tokens do not fit {most}", tokens.len()));
        }
        Ok(())
    }

    fn seal(
        &self,
        name: String,
        says: &SpotText,
        sealed: Option<ContentAddress>,
    ) -> crate::Result<(Arc<HeldSpot>, ContentAddress)> {
        let spec = self
            .of
            .spot_spec(self.slot, &name, says, self.standing, KNOWLEDGE_BAND)?;
        if let Some(address) = sealed {
            let substrate = &self.of.substrate;
            if hash_tokens(&spec.tokens) != address.section_hash
                || !substrate.section_stream_is_persisted(section_stream_id(address))
            {
                return Err(ConversationError::Other(
                    "the log does not hold it as it was recorded".into(),
                ));
            }
        }
        self.store.keep(spec, sealed)
    }
}

impl Sequence {
    /// The view slots of this conversation's prompt, in the order they stand.
    pub fn view_slots(&self) -> &[ViewSlot] {
        self.base_projection.views()
    }

    /// Whether `says` fits a spot of view slot `slot`.
    pub fn view_fits(&self, slot: &str, says: &SpotText) -> bool {
        let prompt = &self.base_projection.schema().system_prompt;
        let tokens = spot_tokens(&self.literal_tokenizer, says).map(|(tokens, _)| tokens.len());
        matches!((prompt.view_named(slot), tokens), (Some(s), Ok(n)) if n <= s.spot_tokens)
    }

    /// Hold what `area` says for this conversation, starting the prefill of what nobody
    /// holds. Returns at once.
    ///
    /// A spot is sealed behind the prompt before its slot as every conversation has it:
    /// blanks in the slots before it, and in the ranges before it the members `standing`
    /// names, the stand-ins a journal is sealed behind (`docs/placed_section_layout.md`
    /// §3.5j). So whoever reads the same text in the same slot reads one section,
    /// whichever spot it stands in: its keys are rotated where it is placed, as a
    /// knowledge-base member's are (§3.1b).
    ///
    /// A spot whose text does not fit it reads its blank, which is an error in the log:
    /// what follows a slot stands where it stands.
    ///
    /// A slot that is kept reads what stands in it for `scope`, those who share its text
    /// ([`ViewSpots::stand`]).
    pub fn hold_view(
        &self,
        store: &ViewSpots,
        scope: &str,
        standing: &[String],
        area: &[SlotFill],
    ) -> crate::Result<HeldView> {
        let base = &self.base_projection;
        let standing: Vec<SectionId> = standing
            .iter()
            .filter_map(|member| {
                let id = base.id_for_system_section(member);
                if id.is_none() {
                    tracing::warn!(member, "no such member to seal a view behind");
                }
                id
            })
            .collect();
        let mut held = ViewArea::default();
        for fill in area {
            let slot = base
                .schema()
                .system_prompt
                .view_named(&fill.slot)
                .ok_or_else(|| {
                    ConversationError::Other(format!("the prompt has no view {:?}", fill.slot))
                })?;
            if fill.spots.len() > slot.blanks.len() {
                return Err(ConversationError::Other(format!(
                    "view {:?} has {} spots, and {} were given",
                    fill.slot,
                    slot.blanks.len(),
                    fill.spots.len()
                )));
            }
            if slot.kept {
                let seals = KeptSlot {
                    of: self,
                    store,
                    slot,
                    standing: &standing,
                };
                let stands = store.stand(scope, &slot.name, &fill.spots, &seals);
                let stands = slot.blanks.iter().zip(stands).enumerate();
                held.filled
                    .extend(stands.filter_map(|(at, (&blank, stands))| {
                        stands.map(|(says, spot)| Filled {
                            blank,
                            name: format!("{}/{at}", slot.name),
                            says,
                            spot,
                        })
                    }));
                continue;
            }
            for (at, (&blank, says)) in slot.blanks.iter().zip(&fill.spots).enumerate() {
                let Some(says) = says else { continue };
                let name = format!("{}/{at}", slot.name);
                let spot = match self.view.holding(slot, says) {
                    Some(same) => Ok(Arc::clone(same)),
                    None => self
                        .hold_spot(store, slot, &name, says, &standing)
                        .map(Arc::new),
                };
                match spot {
                    // A prompt names a section once.
                    Ok(spot) if held.reads(spot.section()) => {
                        tracing::warn!(spot = %name, "it says what another spot says, and reads its blank")
                    }
                    Ok(spot) => held.filled.push(Filled {
                        blank,
                        name,
                        says: says.clone(),
                        spot,
                    }),
                    Err(e) => tracing::error!(spot = %name, "the spot reads its blank: {e}"),
                }
            }
        }
        Ok(HeldView { area: held })
    }

    fn hold_spot(
        &self,
        store: &ViewSpots,
        slot: &ViewSlot,
        name: &str,
        says: &SpotText,
        standing: &[SectionId],
    ) -> crate::Result<HeldSpot> {
        store.hold(self.spot_spec(slot, name, says, standing, self.band())?)
    }

    /// `says` as it is sealed for a spot of `slot`, at `band`.
    fn spot_spec(
        &self,
        slot: &ViewSlot,
        name: &str,
        says: &SpotText,
        standing: &[SectionId],
        band: DecodePriority,
    ) -> crate::Result<SpotSpec> {
        let (tokens, knot) = spot_tokens(&self.literal_tokenizer, says)?;
        if tokens.len() > slot.spot_tokens {
            return Err(ConversationError::Other(format!(
                "{} tokens do not fit a spot of {}",
                tokens.len(),
                slot.spot_tokens
            )));
        }
        let prompt = &self.base_projection.schema().system_prompt;
        Ok(SpotSpec {
            name: name.to_string(),
            tokens,
            behind: self.before_slot(slot, standing)?,
            // The prompt's: one state kept for every spot of the slot.
            recurrence: prompt.recurrent(self.before_slot(slot, &[])?, |s| self.section_tokens(s)),
            level: MEMBER_KV_LEVEL,
            band,
            knot: (knot > 0).then_some(knot),
        })
    }

    /// The prompt before `slot`, as its schema lays it down.
    fn before_slot(
        &self,
        slot: &ViewSlot,
        standing: &[SectionId],
    ) -> crate::Result<Vec<PrefixItem>> {
        prefix_before_section(
            &self.base_projection.schema().system_prompt.items,
            slot.blanks[0],
            self.native_context(),
            standing,
            |s| self.section_tokens(s),
        )
        .ok_or_else(|| ConversationError::Other("the prompt does not hold the slot".into()))
    }

    /// Read `view` from the next turn on, in place of what this conversation read: what
    /// it no longer reads is let go of. Refused while a turn runs, which may be reading
    /// it.
    pub fn read_view(&mut self, view: HeldView) -> crate::Result<()> {
        if self.turn_in_flight {
            return Err(ConversationError::Other(
                "a view is not changed under a turn".into(),
            ));
        }
        if self.view.same_as(&view.area) {
            return Ok(());
        }
        // Let go of once the projection names none of it.
        let _was = std::mem::replace(&mut self.view, view.area);
        self.rebuild_projection();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;
    use tokenizers::Tokenizer;

    use super::*;

    fn says(knot: Option<&str>, text: &str) -> SpotText {
        SpotText {
            knot: knot.map(str::to_string),
            text: text.into(),
        }
    }

    fn words() -> Tokenizer {
        let vocab = ["?", "map", "3", "north", "gate", "open"]
            .iter()
            .enumerate()
            .map(|(i, w)| (w.to_string(), i as u32))
            .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("?".into())
            .build()
            .unwrap();
        let mut t = Tokenizer::new(model);
        t.with_pre_tokenizer(Some(WhitespaceSplit));
        t
    }

    /// **A knot is the spot's first line**, and a spot without one is its text.
    #[test]
    fn a_knot_is_the_first_line() {
        assert_eq!(says(Some("map 3"), "gate open").whole(), "map 3\ngate open");
        assert_eq!(says(None, "gate open").whole(), "gate open");
    }

    /// **The knot's tokens stand first and are counted apart**, whatever the text after
    /// them begins with.
    #[test]
    fn a_knots_tokens_are_counted_apart() {
        let t = words();
        let (ids, knot) = spot_tokens(&t, &says(Some("map 3 north"), "gate open")).unwrap();
        assert_eq!((&ids[..], knot), (&[1, 2, 3, 4, 5][..], 3));
        let (ids, knot) = spot_tokens(&t, &says(None, "gate open")).unwrap();
        assert_eq!((&ids[..], knot), (&[4, 5][..], 0));
    }
}
