//! Heads read as passengers of a decode step.
//!
//! A section that enters while its turn decodes has its head read on the
//! slot's run, and read on its own that is a forward no turn decodes in: on
//! BlackWorld (2026-12-26) about 137 ms a layout, once a second, a sixth of a
//! conversation's decode. The rows are a prompt's like any other, so they ride
//! the next step's wave behind the verify blocks, as a static run does
//! (`stencil_wave`), and the layout that brings the section waits for them one
//! step.
//!
//! - [`Scheduler::board_heads`] takes what a drain's layouts bring aboard, and
//!   queues those layouts again;
//! - the step carries the rows (`decode_step`) and says whether it ran them
//!   ([`Scheduler::heads_rode`], [`Scheduler::heads_refused`]);
//! - [`Scheduler::land_heads`] keeps them at the next drain, and the layouts
//!   find every head held.
//!
//! **A layout waits for one ride, never two.** What enters while its heads ride
//! is read when it is laid out, so a turn whose range keeps moving is still laid
//! out every other step. A ride the step refuses is not offered again: its
//! layouts read their own.
//!
//! The rows cross every layer the step does, so a run's layers above the heads'
//! hold them live until they land, and the stored section's own after, as a
//! pass of its own lays them.

use std::ops::Range;
use std::time::Instant;

use super::super::*;
use super::build::{sealed_of, HeadFrom, Placed, Unmade};
use super::overlay::leading;
use super::prefill::{Lane, Riding};
use super::store::PlacedHeads;
use crate::projection::ProjectionSegment;

/// The most tokens of heads one step carries: about four sections' headers. A
/// range that brings more is an opening's, or a selection's made anew, and is
/// read on its own.
const RIDE_TOKENS: usize = 1024;

/// One slot's rows aboard.
struct Passenger {
    slot: SequenceId,
    /// The view whose layout waits for them.
    view: SequenceId,
    lane: Lane,
    riding: Vec<Riding>,
    /// The run's first block the rows take.
    first: usize,
    ids: Vec<u32>,
}

/// The heads aboard, and the layouts that wait for no more.
#[derive(Default)]
pub(in super::super) struct HeadRide {
    aboard: Vec<Passenger>,
    /// A step's wave wrote them.
    rode: bool,
    /// Views whose heads have ridden, or were refused: laid out at once.
    through: Vec<SequenceId>,
}

/// Which layout waits for heads to ride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Layout {
    /// A step's change to the range (`section_relayout`).
    Range,
    /// A reprojection whole.
    Whole,
}

impl HeadRide {
    /// The tokens aboard.
    fn tokens(&self) -> usize {
        self.aboard.iter().map(|p| p.ids.len()).sum()
    }

    /// The runs aboard, to be let go of.
    pub(super) fn take_runs(&mut self) -> Vec<super::runs::Run> {
        self.rode = false;
        std::mem::take(&mut self.aboard)
            .into_iter()
            .map(|p| p.lane.run)
            .collect()
    }
}

impl Scheduler {
    /// The views whose heads have ridden, or were refused, since this was last
    /// asked: laid out at this drain, whatever else their ranges bring.
    pub(in super::super) fn heads_through(&mut self) -> Vec<SequenceId> {
        std::mem::take(&mut self.head_runs.ride.through)
    }

    /// Take aboard the heads `views`' layouts bring, each of a turn that decodes
    /// live and has a run to read on; the views left are to be laid out now.
    /// Those that wait are queued again, for the `layout` they were queued for.
    ///
    /// **A turn's first reprojection waits for nothing**: it is what the reply's
    /// second token is decoded on, the prompt having just been read
    /// (`run/decode_loop.rs`).
    pub(in super::super) fn board_heads(
        &mut self,
        views: Vec<SequenceId>,
        through: &[SequenceId],
        layout: Layout,
    ) -> Vec<SequenceId> {
        let mut now = Vec::with_capacity(views.len());
        let mut room = RIDE_TOKENS.saturating_sub(self.head_runs.ride.tokens());
        for view in views {
            let waits = !through.contains(&view)
                && !self.head_runs.ride.rode
                && self.active_decodes.get(&view).is_some_and(|d| {
                    !d.finished && d.recorded_reply.is_none() && d.generated_tokens.len() > 1
                });
            match waits.then(|| self.passenger(view, &mut room)).flatten() {
                Some(p) => {
                    self.head_runs.ride.aboard.push(p);
                    let queue = match layout {
                        Layout::Range => &mut self.pending_relayouts,
                        Layout::Whole => &mut self.pending_reprojections,
                    };
                    Self::queue_reprojection(queue, view);
                }
                None => now.push(view),
            }
        }
        now
    }

    /// What `view`'s layout brings, ready to ride, taking its tokens from
    /// `room`. `None` when it brings nothing, has no run, or does not fit whole.
    fn passenger(&mut self, view: SequenceId, room: &mut usize) -> Option<Passenger> {
        let (slot, conversation, segments) = self.relayout_ask(view)?;
        let (level, sections) = self.entering(slot, &conversation, &segments)?;
        let ids: Vec<_> = sections.iter().map(|p: &Placed| p.id).collect();
        self.bring_hot(&conversation, &ids).ok()?;
        let run = self.head_runs.take(slot)?;
        let mut lane = Lane {
            run,
            conversation,
            level,
            sections,
            heads: PlacedHeads::default(),
            read: 0,
            restart: None,
        };
        let mut left = *room;
        let mut riding = self.board(&mut lane, &mut left, false).unwrap_or_default();
        // A KV compaction may run before they land, and it reaches no holder
        // here: the stored layers are read again then.
        for r in &mut riding {
            r.stored = Arc::default();
        }
        let first = (lane.read == lane.sections.len())
            .then(|| self.run_ready(lane.run.seq))
            .and_then(|ready| ready.ok());
        let Some(first) = first else {
            let old = self.head_runs.keep(slot, lane.run);
            self.release_runs(old);
            return None;
        };
        *room = left;
        Some(Passenger {
            slot,
            view,
            lane,
            ids: riding
                .iter()
                .flat_map(|r| r.ids[..r.tokens].iter().copied())
                .collect(),
            riding,
            first,
        })
    }

    /// The sequences aboard and each one's tokens, for a step to carry behind
    /// its own rows; none for a step of an adapted turn, whose wave runs one
    /// adapter through every row.
    pub(in super::super) fn heads_aboard(&self, adapted: bool) -> (Vec<usize>, Vec<Vec<u32>>) {
        let ride = &self.head_runs.ride;
        if ride.rode || adapted {
            return (Vec::new(), Vec::new());
        }
        ride.aboard
            .iter()
            .map(|p| (p.lane.run.seq.0, p.ids.clone()))
            .unzip()
    }

    /// The step's wave wrote the rows aboard.
    pub(in super::super) fn heads_rode(&mut self) {
        let rows: Vec<(SequenceId, usize)> = self
            .head_runs
            .ride
            .aboard
            .iter()
            .map(|p| (p.lane.run.seq, p.ids.len()))
            .collect();
        for (seq, n) in rows {
            if let Err(e) = self.session.advance_sequence(seq.0, n) {
                tracing::error!(
                    target: "candle_conversation::scheduler::section_heads",
                    seq = seq.0,
                    "a run did not take the rows a step wrote on it, its heads are read again: {e}"
                );
                self.heads_refused(false);
                return;
            }
        }
        self.head_runs.ride.rode = true;
    }

    /// The step that carried the heads did not run: they leave it, and their
    /// layouts read their own. `intact` when the step was taken back whole; a
    /// run whose rows may be half written is let go of.
    pub(in super::super) fn heads_refused(&mut self, intact: bool) {
        self.head_runs.ride.rode = false;
        for p in std::mem::take(&mut self.head_runs.ride.aboard) {
            self.head_runs.ride.through.push(p.view);
            let old = match intact {
                true => self.head_runs.keep(p.slot, p.lane.run),
                false => Some(p.lane.run),
            };
            self.release_runs(old);
        }
    }

    /// Take `slot`'s heads off the ride before the step, its run its slot's
    /// again: a layout that comes meanwhile reads on it.
    ///
    /// **A run aboard is not a run lost.** A reprojection whole can fall between
    /// the drain that boarded a slot's heads and the step that would carry them,
    /// and with no run to read on it read every head of the range again, 80
    /// sections in 1.7 s (BlackWorld, 2026-12-26).
    pub(super) fn recall_heads(&mut self, slot: SequenceId) {
        let ride = &mut self.head_runs.ride;
        if ride.rode {
            return;
        }
        let Some(i) = ride.aboard.iter().position(|p| p.slot == slot) else {
            return;
        };
        let p = ride.aboard.remove(i);
        let old = self.head_runs.keep(slot, p.lane.run);
        self.release_runs(old);
    }

    /// Keep the heads the last step carried, so the layouts that wait for them
    /// find them held. Heads no step will carry — every turn they are for has
    /// ended — leave.
    pub(in super::super) fn land_heads(&mut self) {
        let ride = &self.head_runs.ride;
        if ride.aboard.is_empty() {
            return;
        }
        if !ride.rode {
            let decodes = |p: &Passenger| {
                self.active_decodes
                    .get(&p.view)
                    .is_some_and(|d| !d.finished)
            };
            if !ride.aboard.iter().any(decodes) {
                self.heads_refused(true);
            }
            return;
        }
        self.head_runs.ride.rode = false;
        for p in std::mem::take(&mut self.head_runs.ride.aboard) {
            self.head_runs.ride.through.push(p.view);
            self.land(p);
        }
    }

    fn land(&mut self, p: Passenger) {
        let Passenger {
            slot,
            mut lane,
            riding,
            first,
            ids,
            ..
        } = p;
        let began = Instant::now();
        let (kv_layers, _) = self.head_layers();
        let read = lane.sections.len();
        let kept = self
            .run_ready(lane.run.seq)
            .and_then(|_| self.lay_stored(&lane, &riding, first, kv_layers))
            .and_then(|()| {
                self.keep_read(&mut lane, riding, first, kv_layers)
                    .map_err(Unmade::into_error)
            });
        let times = self.head_runs.times.take();
        if let Err(e) = kept {
            tracing::error!(
                target: "candle_conversation::scheduler::section_heads",
                slot = slot.0,
                "heads a step read were not kept, their layout reads its own: {e}"
            );
            self.release_runs(Some(lane.run));
            return;
        }
        // A slot retired while its heads rode has no layout to read them.
        let Some(state) = self.slot_projection_state.get_mut(&slot) else {
            self.release_runs(Some(lane.run));
            return;
        };
        state.heads.extend(lane.heads);
        state.heads_asked = Some(Instant::now());
        tracing::info!(
            target: "candle_conversation::scheduler::section_heads",
            slot = slot.0,
            read,
            tokens = ids.len(),
            run = lane.run.chain.streams().len(),
            ms = began.elapsed().as_millis() as u64,
            split = %times,
            "section heads rode a step"
        );
        let old = self.head_runs.keep(slot, lane.run);
        self.release_runs(old);
    }

    /// Give `lane`'s run the stored rows of the layers above the heads' in
    /// place of what the step wrote there.
    fn lay_stored(
        &self,
        lane: &Lane,
        riding: &[Riding],
        first: usize,
        kv_layers: usize,
    ) -> Result<(), ConversationError> {
        let seq = lane.run.seq.0;
        let mut at = first;
        for r in riding {
            let blocks: Range<usize> = at..at + r.chunks;
            at = blocks.end;
            // Read again: a compaction since it boarded may have moved them.
            let stored = sealed_of(&lane.conversation, r.placed.id)?;
            for (backing, rows) in self
                .session
                .backings()
                .iter()
                .zip(stored.iter())
                .skip(kv_layers)
            {
                backing
                    .splice_sequence_blocks(
                        seq,
                        blocks.start,
                        blocks.end,
                        &leading(rows, r.chunks, r.tokens),
                    )
                    .map_err(ConversationError::Model)?;
            }
        }
        Ok(())
    }

    /// Close `seq`'s last chunk, so what comes next starts one of its own; the
    /// blocks it holds.
    fn run_ready(&mut self, seq: SequenceId) -> Result<usize, ConversationError> {
        self.session
            .trim_empty_tail_chunks(seq.0)
            .and_then(|_| self.session.seal_writer_boundary(seq.0))
            .map_err(ConversationError::Model)?;
        Ok(self.session.sequence_block_count(seq.0).unwrap_or(0))
    }

    /// The seal level and the sections `segments` brings to `slot`'s run whose
    /// heads are not held; `None` for a slot with no run or nothing to read, and
    /// for heads that each start from the prompt's state, which are read apart.
    pub(super) fn entering(
        &self,
        slot: SequenceId,
        conversation: &Conversation,
        segments: &[ProjectionSegment],
    ) -> Option<(u8, Vec<Placed>)> {
        let (level, read_as) = self
            .head_roots
            .iter()
            .find(|(s, _)| s.is(conversation))
            .filter(|(_, r)| r.from == HeadFrom::Carried)
            .map(|(_, r)| (r.level, r.read))?;
        if !self.head_runs.reads_on(slot) {
            return None;
        }
        let was = self.heads_of(slot);
        let entered: Vec<Placed> = self
            .placed_sections(slot, conversation, segments, &was, read_as)
            .into_iter()
            .filter(|p| p.held.is_none())
            .collect();
        (!entered.is_empty()).then_some((level, entered))
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests_fixtures::tests::make_test_scheduler;
    use super::super::chain::Chain;
    use super::super::runs::Run;
    use super::*;

    const VIEW: SequenceId = SequenceId(40);
    const SLOT: SequenceId = SequenceId(41);

    /// A scheduler with one passenger of `ids` aboard for [`VIEW`], and the
    /// sequence of its run.
    fn aboard(ids: &[u32]) -> (Scheduler, usize) {
        let (mut s, _tx) = make_test_scheduler();
        let seq = s.session.create_sequence().expect("a sequence");
        s.head_runs.ride.aboard.push(Passenger {
            slot: SLOT,
            view: VIEW,
            lane: Lane {
                run: Run {
                    seq: SequenceId(seq),
                    chain: Chain::new(7),
                },
                conversation: Conversation::new(),
                level: 5,
                sections: Vec::new(),
                heads: PlacedHeads::default(),
                read: 0,
                restart: None,
            },
            riding: Vec::new(),
            first: 0,
            ids: ids.to_vec(),
        });
        (s, seq)
    }

    /// **A step carries what is aboard, once**: its run and its tokens, not
    /// beside an adapted turn, and not again once a wave wrote them — which
    /// moves the run past them.
    #[test]
    fn a_step_carries_what_is_aboard_once() {
        let (mut s, seq) = aboard(&[3, 1, 4]);
        assert_eq!(s.heads_aboard(false), (vec![seq], vec![vec![3, 1, 4]]));
        assert_eq!(s.heads_aboard(true), (vec![], vec![]));
        s.heads_rode();
        assert_eq!(s.heads_aboard(false), (vec![], vec![]));
        assert_eq!(s.session.sequence_offset(seq).unwrap(), 3);
    }

    /// **A layout waits for one ride**: refused, its run goes back to its slot
    /// and the layout is due at once, and only the first time it is asked.
    #[test]
    fn a_refused_ride_leaves_its_layout_due() {
        let (mut s, _) = aboard(&[3, 1, 4]);
        s.heads_refused(true);
        assert!(s.head_runs.reads_on(SLOT), "the run is the slot's again");
        let through = s.heads_through();
        assert_eq!(through, [VIEW]);
        assert_eq!(s.board_heads(vec![VIEW], &through, Layout::Range), [VIEW]);
        assert!(s.head_runs.ride.through.is_empty());
        assert!(s.pending_relayouts.is_empty());
    }

    /// A run whose rows may be half written is no slot's to read on.
    #[test]
    fn a_run_half_written_is_let_go_of() {
        let (mut s, _) = aboard(&[3, 1, 4]);
        s.heads_refused(false);
        assert!(!s.head_runs.reads_on(SLOT));
        assert_eq!(s.head_runs.ride.through, [VIEW]);
    }

    /// **Heads no step will carry leave**: the turn they are for has ended, and
    /// its run waits with its slot for the next question.
    #[test]
    fn heads_of_an_ended_turn_leave() {
        let (mut s, _) = aboard(&[3, 1, 4]);
        s.land_heads();
        assert!(s.head_runs.ride.aboard.is_empty());
        assert!(s.head_runs.reads_on(SLOT));
    }

    /// **A layout that comes before the step has the run back**, and nothing of
    /// that slot rides.
    #[test]
    fn a_layout_before_the_step_has_its_run_back() {
        let (mut s, _) = aboard(&[3, 1, 4]);
        s.recall_heads(SequenceId(7));
        assert_eq!(s.head_runs.ride.aboard.len(), 1, "another slot's stay");
        s.recall_heads(SLOT);
        assert!(s.head_runs.reads_on(SLOT));
        assert_eq!(s.heads_aboard(false), (vec![], vec![]));
    }

    /// Heads that rode for a slot retired meanwhile keep no run for it.
    #[test]
    fn heads_that_rode_for_a_retired_slot_keep_no_run() {
        let (mut s, _) = aboard(&[3, 1, 4]);
        s.heads_rode();
        s.land_heads();
        assert!(s.head_runs.ride.aboard.is_empty() && !s.head_runs.ride.rode);
        assert!(!s.head_runs.reads_on(SLOT));
    }
}
