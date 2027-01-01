//! Twigs read after the range has opened, and a run lost made again
//! (`docs/knots_and_twigs.md` §3.7).
//!
//! **A range that settles opens on its knots.** Then a second run reads the whole of it
//! with its twigs, from the left, a few sections a step while a turn decodes on it. What
//! it has read takes the place of the knots a group at a time, and when it has read every
//! section it is the slot's run: what enters later is read on from it, whole.
//!
//! **The run that settles carries its own state from the prompt on.** Every row it reads
//! enters on the state all the live rows before it leave, as in a range read whole before
//! its turn began. A state made again from the end of the run of knots and some rows
//! before a place stands near the right one and not on it, and a range settled so read
//! worse than its knots did.

use super::super::*;
use super::build::{sealed_of, Placed, Unmade};
use super::chain::{Chain, HeadKey};
use super::prefill::Lane;
use super::runs::{Laid, Run};
use super::store::PlacedHeads;
use super::times::ReadTimes;
use super::HeadRead;

/// The live tokens read again ahead of what enters a range whose run is lost, on from the
/// state of the prompt's end.
const LOST_RUN_UP: usize = 1536;

/// The live tokens that settle before the turn is laid out again with them.
pub(super) const GROUP: usize = 2048;

/// Tells what the run that settles reads of a section from what the first run read.
const SETTLED: u64 = 0x5e77_1ed0_0000_0001;

/// Where among `tokens`, the live tokens of sections in order, the ones to be read again
/// ahead of the `to`th begin: the last whose sum is `least`, or the first.
fn run_up(tokens: &[usize], to: usize, least: usize) -> usize {
    let (mut from, mut sum) = (to, 0);
    while from > 0 && sum < least {
        from -= 1;
        sum += tokens[from];
    }
    from
}

impl Scheduler {
    /// Have the range of a turn that decodes settled, where it has sections read without
    /// their twigs and nothing of it is being read.
    pub(super) fn settle_next(&mut self) {
        let slots: Vec<SequenceId> = self
            .turn_views
            .iter()
            .filter(|(v, _)| self.decodes_live(**v))
            .map(|(_, view)| view.parent_id)
            .collect();
        for slot in slots {
            if !self.head_runs.ride.settles_on(slot) {
                continue;
            }
            match self.settling_lane(slot) {
                Ok(Some(lane)) => {
                    self.head_runs.ride.settle(slot, lane);
                    return;
                }
                Ok(None) => self.head_runs.ride.rest(slot),
                Err(e) => {
                    self.head_runs.ride.rest(slot);
                    self.report_unmade(slot, 0, e);
                }
            }
        }
    }

    /// The sections `slot`'s range places now, each with the head it has.
    fn placed_now(
        &self,
        slot: SequenceId,
        conversation: &Conversation,
        read: HeadRead,
    ) -> Vec<Placed> {
        let Some(state) = self.slot_projection_state.get(&slot) else {
            return Vec::new();
        };
        self.placed_sections(
            slot,
            conversation,
            &state.applied_segments,
            &state.heads,
            read,
        )
    }

    /// What reads `slot`'s range whole, on a run of its own from the prompt on. `None`
    /// with nothing to settle, or where every head it would read is held already: the slot
    /// then has them.
    fn settling_lane(&mut self, slot: SequenceId) -> Result<Option<Lane>, Unmade> {
        let Some(conversation) = self.slot_conversations.get(&slot).cloned() else {
            return Ok(None);
        };
        let Some(root) = self.head_root(slot, &conversation).cloned() else {
            return Ok(None);
        };
        if root.read.opening() == root.read {
            return Ok(None);
        }
        let mut sections = self.placed_now(slot, &conversation, root.read);
        // A head is kept where it was read whole.
        for p in &mut sections {
            p.held = p.held.filter(|&k| self.section_heads.whole(k));
        }
        if sections.iter().all(|p| p.held.is_some()) {
            return Ok(None);
        }
        let mut chain = Chain::new(root.key ^ SETTLED);
        let keys: Vec<HeadKey> = sections
            .iter()
            .map(|p| chain.read(p.stream, p.held))
            .collect();
        if keys.iter().all(|&k| self.section_heads.holds(k)) {
            let heads = sections.iter().map(|p| p.id).zip(keys).collect();
            self.give_heads(slot, heads);
            return Ok(None);
        }
        let mut run = self.new_run(&conversation, &root)?;
        run.chain = Chain::new(root.key ^ SETTLED);
        Ok(Some(Lane {
            run,
            conversation,
            read_as: root.read.whole(),
            sections,
            heads: PlacedHeads::default(),
            read: 0,
            trunk: None,
            times: ReadTimes::default(),
        }))
    }

    /// `slot` has `heads` for the sections its range still places, and its turns are laid
    /// out with them.
    pub(super) fn give_heads(&mut self, slot: SequenceId, heads: PlacedHeads) {
        let Some(state) = self.slot_projection_state.get_mut(&slot) else {
            return;
        };
        let mut given = false;
        for (id, new) in heads {
            if let Some(had) = state.heads.get_mut(&id).filter(|had| **had != new) {
                *had = new;
                given = true;
            }
        }
        if given {
            state.heads_asked = Some(Instant::now());
            self.lay_out_again(slot);
        }
    }

    /// The sections `slot`'s range places that `lane` has not among its own: what entered
    /// while it was read, each with the head it was given.
    pub(super) fn entered_since(&self, slot: SequenceId, lane: &Lane) -> Vec<Placed> {
        let mut now = self.placed_now(slot, &lane.conversation, lane.read_as);
        now.retain(|p| lane.sections.iter().all(|had| had.stream != p.stream));
        now
    }

    /// Lay `sections`, every one's head held, on `run` as they stand in the store: a run
    /// lost is laid again and not read again. Its state is still what it was.
    pub(super) fn lay_held(
        &mut self,
        run: &mut Run,
        conversation: &Conversation,
        read_as: HeadRead,
        sections: &[(Placed, HeadKey)],
    ) -> Result<(), Unmade> {
        let ids: Vec<SectionId> = sections.iter().map(|(p, _)| p.id).collect();
        self.bring_hot(conversation, &ids)?;
        let mut pages: Vec<Vec<u8>> = Vec::new();
        for (p, key) in sections {
            let stored = sealed_of(conversation, p.id)?;
            let layers = self.head_layers(*key, &stored, read_as)?;
            let spans = self.section_heads.spans(*key);
            pages.extend(self.index_pages(conversation, p, &spans, read_as.bodies())?);
            let tokens = layers.first().map_or(0, |l| l.token_count);
            let blocks = layers.first().map_or(0, |l| l.chunks.len());
            if tokens > 0 {
                self.session.inject_sealed_at_tail(run.seq.0, &layers)?;
            }
            run.chain.read(p.stream, Some(*key));
            run.laid.push(Laid {
                stream: p.stream,
                blocks,
                tokens,
            });
        }
        let keyed: Vec<(&[u8], PieceKey)> = pages
            .iter()
            .map(|p| (p.as_slice(), PieceKey::of(p)))
            .collect();
        self.model.push_positional_states(run.seq.0, &keyed)?;
        self.close_run(run.seq)
    }

    /// How many of the sections whose heads are `held` a run made again lays as they are:
    /// the rest of them are read for their state.
    pub(super) fn lay_until(&self, held: &[HeadKey]) -> usize {
        let live: Vec<usize> = held
            .iter()
            .map(|&k| self.section_heads.live_tokens(k))
            .collect();
        run_up(&live, held.len(), LOST_RUN_UP)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The rows read again are the last whose tokens are enough**, and all of them
    /// where there are not.
    #[test]
    fn the_run_up_is_the_last_rows_that_are_enough() {
        let tokens = [100, 300, 200, 400, 50];
        assert_eq!(run_up(&tokens, 4, 500), 2);
        assert_eq!(run_up(&tokens, 4, 601), 1);
        assert_eq!(run_up(&tokens, 2, 9000), 0);
        assert_eq!(run_up(&tokens, 0, 500), 0);
        assert_eq!(run_up(&tokens, 5, 0), 5);
    }
}
