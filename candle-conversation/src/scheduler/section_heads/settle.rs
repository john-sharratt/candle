//! Twigs read after the range has opened, and a run made again from its last rows
//! (`docs/knots_and_twigs.md` §3.7).
//!
//! **A range that settles opens on its knots.** Its twigs are read a few sections at a
//! time while a turn decodes on it, from the left, where what stays longest stands.
//!
//! **The state at a place is made again from the live rows before it.** A section is read
//! on from the state every live row ahead of it leaves, and a run holds the one at its
//! end alone. The recurrence forgets: a run cut back to some rows before the place, still
//! holding the state of its end, and read on over them stands near the state it had
//! there. On the 35B, 768 tokens of them bring the rows after within 18% of the run's own,
//! where rows as they were sealed lie 54% away.
//!
//! So nothing is held for it. The rows read again on the way are the store's still: only
//! the state they leave is wanted.

use super::super::*;
use super::build::{sealed_of, HeadRoot, Placed, Unmade};
use super::chain::{Chain, HeadKey};
use super::overlay::widths;
use super::prefill::Lane;
use super::runs::{Laid, Run};
use super::store::PlacedHeads;
use super::times::ReadTimes;
use super::HeadRead;
use crate::persistence::streams::StreamId;

/// The live tokens read again ahead of a place, on from the state of the run's end.
const RUN_UP: usize = 768;

/// The live tokens read again ahead of a place where the run is lost, on from the state
/// of the prompt's end, which lies further from it.
const LOST_RUN_UP: usize = 1536;

/// The live tokens of the sections settled together.
const GROUP: usize = 2048;

/// Tells what is read of a settled section from the same behind the same.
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
    /// Have the next sections of a range settled, where a turn decodes on one that has
    /// some to settle and nothing of it is being read.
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
                Ok(Some((lane, from))) => {
                    self.head_runs.ride.settle(slot, lane, from);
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

    /// What reads the next sections of `slot`'s range with their twigs: its run forked,
    /// cut back to some live rows before them, or one laid as far from the heads held where
    /// the slot has none. With it, how many of the lane's sections are those rows. `None`
    /// with nothing to settle.
    fn settling_lane(&mut self, slot: SequenceId) -> Result<Option<(Lane, usize)>, Unmade> {
        let Some(conversation) = self.slot_conversations.get(&slot).cloned() else {
            return Ok(None);
        };
        let Some(root) = self.head_root(slot, &conversation).cloned() else {
            return Ok(None);
        };
        if root.read.opening() == root.read {
            return Ok(None);
        }
        let run = self.head_runs.of(slot).map(Run::shared);
        let segments = self
            .slot_projection_state
            .get(&slot)
            .map(|s| s.applied_segments.clone())
            .unwrap_or_default();
        let was = self.heads_of(slot);
        let placed = self.placed_sections(slot, &conversation, &segments, &was, root.read);
        let order: Vec<StreamId> = match &run {
            Some(run) => run.laid.iter().map(|l| l.stream).collect(),
            None => placed.iter().map(|p| p.stream).collect(),
        };
        let placed: HashMap<StreamId, Placed> = placed.into_iter().map(|p| (p.stream, p)).collect();
        // The sections of the run that the range still places, from its front.
        let on: Vec<Option<(&Placed, HeadKey)>> = order
            .iter()
            .map(|s| placed.get(s).and_then(|p| Some((p, p.held?))))
            .collect();
        let mut group: Vec<Placed> = Vec::new();
        let (mut first, mut tokens) = (0, 0);
        for (i, at) in on.iter().enumerate() {
            let next = match at {
                Some((p, key)) if !self.section_heads.settled(*key) => self
                    .live_tokens_of(&conversation, &root, p)?
                    .filter(|&n| n > self.section_heads.live_tokens(*key))
                    .map(|n| (p, n)),
                _ => None,
            };
            let Some((p, n)) = next else {
                // Its header is all there is to read of it.
                if let Some((_, key)) = at {
                    self.section_heads.settle(*key);
                }
                match group.is_empty() {
                    true => continue,
                    false => break,
                }
            };
            if !group.is_empty() && tokens + n > GROUP {
                break;
            }
            if group.is_empty() {
                first = i;
            }
            tokens += n;
            group.push(Placed {
                held: None,
                ..(*p).clone()
            });
        }
        if group.is_empty() {
            return Ok(None);
        }
        let live: Vec<usize> = on
            .iter()
            .map(|at| at.map_or(0, |(_, key)| self.section_heads.live_tokens(key)))
            .collect();
        // Not across a section that has left: its rows are no longer to be had.
        let whole = on[..first]
            .iter()
            .rposition(Option::is_none)
            .map_or(0, |i| i + 1);
        let least = match run {
            Some(_) => RUN_UP,
            None => LOST_RUN_UP,
        };
        let from = run_up(&live, first, least).max(whole);
        let again: Vec<Placed> = on[from..first]
            .iter()
            .flatten()
            .map(|(p, _)| (*p).clone())
            .collect();
        // Its chain is all that stands before it: the same sections settled behind
        // others are other heads.
        let mut chain = Chain::new(root.key ^ SETTLED);
        for (&stream, at) in order[..from].iter().zip(&on) {
            chain.read(stream, at.map(|(_, key)| key));
        }
        let lost = run.is_none();
        let mut fork = match run {
            Some(run) => self.fork_run(run)?,
            None => self.new_run(&conversation, &root)?,
        };
        let stands = match lost {
            false => self.cut_back(&mut fork, from),
            true => {
                let before: Vec<(Placed, HeadKey)> = on[..from]
                    .iter()
                    .flatten()
                    .map(|&(p, key)| (p.clone(), key))
                    .collect();
                self.lay_held(&mut fork, &conversation, root.read, &before)
            }
        };
        if let Err(e) = stands {
            self.release_runs(Some(fork));
            return Err(e);
        }
        fork.chain = chain;
        let read_again = again.len();
        let lane = Lane {
            run: fork,
            conversation,
            read_as: root.read.settling(),
            sections: again.into_iter().chain(group).collect(),
            heads: PlacedHeads::default(),
            read: 0,
            trunk: None,
            times: ReadTimes::default(),
        };
        Ok(Some((lane, read_again)))
    }

    /// The live tokens of section `p` read as `root` has it once settled; `None` when it
    /// is not on the card.
    fn live_tokens_of(
        &self,
        conversation: &Conversation,
        root: &HeadRoot,
        p: &Placed,
    ) -> Result<Option<usize>, Unmade> {
        let Ok(stored) = sealed_of(conversation, p.id) else {
            return Ok(None);
        };
        let shape = stored.first().map(widths).unwrap_or_default();
        let ids = conversation.read().section_tokens_of(p.id);
        let spans = root.read.settling().spans(&shape, p.head, || {
            ids.iter()
                .map(|&t| self.tokenizer.id_to_token(t).unwrap_or_default())
                .collect()
        });
        Ok(Some(spans.iter().map(|s| s.len()).sum()))
    }

    /// Leave on `run` its first `keep` sections, the state of its end with them.
    fn cut_back(&mut self, run: &mut Run, keep: usize) -> Result<(), Unmade> {
        let (block, position) = run.laid[..keep]
            .iter()
            .fold(run.prompt, |(b, p), l| (b + l.blocks, p + l.tokens));
        self.close_run(run.seq)?;
        let seq = run.seq.0;
        let blocks = self.session.sequence_block_count(seq).unwrap_or(0);
        let end = self.session.sequence_position(seq).unwrap_or(0);
        self.cut_run(seq, block..blocks, position..end)?;
        run.laid.truncate(keep);
        Ok(())
    }

    /// `heads`, settled on a fork, are what `slot`'s run holds of their sections from now
    /// on, when it is not being read on: what is read next reads them.
    pub(super) fn settle_run(
        &mut self,
        slot: SequenceId,
        lane: &Lane,
        from: usize,
    ) -> Result<(), Unmade> {
        let Some(mut run) = self.head_runs.take(slot) else {
            return Ok(());
        };
        let put = self.put_settled(&mut run, lane, from);
        match put {
            Ok(()) => {
                let old = self.head_runs.keep(slot, run);
                self.release_runs(old);
                Ok(())
            }
            Err(e) => {
                self.release_runs(Some(run));
                Err(e)
            }
        }
    }

    fn put_settled(&mut self, run: &mut Run, lane: &Lane, from: usize) -> Result<(), Unmade> {
        self.close_run(run.seq)?;
        for p in &lane.sections[from.min(lane.read)..lane.read] {
            let Some(key) = lane.heads.get(&p.id) else {
                continue;
            };
            let Some(i) = run.laid.iter().position(|l| l.stream == p.stream) else {
                continue;
            };
            let at = run.prompt.0 + run.laid[..i].iter().map(|l| l.blocks).sum::<usize>();
            let stored = sealed_of(&lane.conversation, p.id)?;
            let layers = self.head_layers(*key, &stored, lane.read_as)?;
            let put = self
                .session
                .splice_sealed(run.seq.0, at, at + run.laid[i].blocks, &layers)?
                .range;
            run.laid[i].blocks = put.1 - put.0;
        }
        Ok(())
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
            pages.extend(self.index_pages(p, &spans, read_as.bodies())?);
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

    /// How many of `placed`, the heads of the first `held` of them held, a run made again
    /// lays as they are: the rest are read, those before `held` for their state.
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
        assert_eq!(run_up(&tokens, 4, 600), 2);
        assert_eq!(run_up(&tokens, 4, 601), 1);
        assert_eq!(run_up(&tokens, 2, 9000), 0);
        assert_eq!(run_up(&tokens, 0, 500), 0);
        assert_eq!(run_up(&tokens, 5, 0), 5);
    }
}
